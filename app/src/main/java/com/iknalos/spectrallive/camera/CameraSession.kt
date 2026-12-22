package com.iknalos.spectrallive.camera

import com.iknalos.spectrallive.genicam.NodeMap
import com.iknalos.spectrallive.usb.DeviceInfo
import com.iknalos.spectrallive.usb.Pfnc
import com.iknalos.spectrallive.usb.RawFrame
import com.iknalos.spectrallive.usb.U3vDevice
import com.iknalos.spectrallive.usb.U3vException
import com.iknalos.spectrallive.usb.U3vStream
import com.iknalos.spectrallive.usb.UsbLink
import com.iknalos.spectrallive.usb.unpackTo12
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock
import kotlin.math.abs
import kotlin.math.log10
import kotlin.math.pow

/**
 * One frame as 12-bit counts (0..4095), full sensor, row-major. Reference-counted so the pixel
 * buffer can be reused once nobody looks at it any more ([acquire]/[release]).
 */
class Frame internal constructor(
    val width: Int,
    val height: Int,
    val pixels: ShortArray,
    val exposureUs: Double,
    val gainDb: Double,
    val pixelFormat: String,
    val blockId: Long,
    val timeMs: Long,
    /** settings changed just before this frame: it may still be at the old exposure */
    val settling: Boolean,
    private val pool: ((ShortArray) -> Unit)?,
) {
    private val refs = AtomicInteger(1)

    /**
     * Takes one more reference, unless the frame was already given back (count 0, buffer back in
     * the pool and maybe already holding a newer picture): then false and nothing changes.
     */
    fun tryAcquire(): Boolean {
        while (true) {
            val n = refs.get()
            if (n <= 0) return false
            if (refs.compareAndSet(n, n + 1)) return true
        }
    }

    fun acquire(): Frame { check(tryAcquire()) { "frame ${blockId} was already released" }; return this }

    /** Gives one reference back; the last one returns the buffer to the pool (exactly once). */
    fun release() {
        while (true) {
            val n = refs.get()
            if (n <= 0) return                      // released too often: never pool the buffer twice
            if (refs.compareAndSet(n, n - 1)) { if (n == 1) pool?.invoke(pixels); return }
        }
    }

    fun at(y: Int, x: Int): Int = pixels[y * width + x].toInt() and 0xFFFF

    companion object {
        /** a frame not tied to a camera (saved pictures, tests) */
        fun standalone(width: Int, height: Int, pixels: ShortArray, exposureUs: Double, gainDb: Double, format: String = "Mono12") =
            Frame(width, height, pixels, exposureUs, gainDb, format, 0, System.currentTimeMillis(), false, null)
    }
}

/** What the camera was set to, read back from the camera itself. */
data class CameraSettings(
    val pixelFormat: String = "",
    val exposureUs: Double = Double.NaN,
    val exposureMinUs: Double = Double.NaN,
    val exposureMaxUs: Double = Double.NaN,
    val exposureAuto: String = "",
    val gainDb: Double = Double.NaN,
    val gainAuto: String = "",
    val binningH: String = "",
    val binningV: String = "",
    val width: Int = 0,
    val height: Int = 0,
    val offsetX: Int = 0,
    val offsetY: Int = 0,
    val blackLevel: String = "",
    val gamma: String = "",
    val frameRate: String = "",
    val temperature: String = "",
    /** settings the camera refused or doesn't have; shown to the user, never silently ignored */
    val problems: List<String> = emptyList(),
) {
    val gainFactor: Double get() = if (gainDb.isNaN()) Double.NaN else 10.0.pow(gainDb / 20.0)
}

/**
 * A connected USB3 Vision camera: open → [configure] → [start] streaming → frames via [latest].
 * Configure applies exactly the user's set-up and leaves every other camera setting as it is:
 *  - full sensor (offsets 0, width/height max), binning factor 1, binning modes Average
 *  - pixel format Mono12 (12-bit; Mono12p if the camera has no Mono12)
 *  - exposure auto Off, exposure as typed by the user
 *  - gain auto Off, gain 0 dB (= x1, no multiplication)
 *  - black level only if the loaded model asks for one
 */
/** Shown when the camera no longer answers at all (only unplugging it resets it). */
const val NOT_ANSWERING = "The camera stopped answering. Unplug it and plug it back in."

class CameraSession(private val link: UsbLink, private val log: (String) -> Unit) {

    val device = U3vDevice(link, log)
    private val stream = U3vStream(device, link, log)
    lateinit var nodes: NodeMap; private set
    lateinit var xml: ByteArray; private set
    val info: DeviceInfo? get() = device.info
    val usbSpeed: String? get() = link.speedName

    /**
     * The settings as one snapshot with a generation number. Every change bumps the generation
     * (once before writing, once after reading back), and each frame takes its exposure label and
     * its "settling" flag from the same snapshot, so a frame is never labelled with settings it
     * was not taken with.
     */
    private class Applied(val settings: CameraSettings, val gen: Long)
    @Volatile private var applied = Applied(CameraSettings(), 0)
    val settings: CameraSettings get() = applied.settings
    private fun bump(newSettings: CameraSettings = applied.settings) { applied = Applied(newSettings, applied.gen + 1) }
    @Volatile var streaming = false; private set
    @Volatile var lastError: String? = null; private set
    @Volatile var fps = 0.0; private set
    val framesOk get() = stream.framesOk
    val framesBad get() = stream.framesBad
    val lastStreamProblem get() = stream.lastProblem
    /** reads kept waiting on the image pipe, e.g. "32 x 256 KB" ("" when not streaming) */
    val readPlan get() = stream.readPlan

    private val latestRef = AtomicReference<Frame?>(null)
    private val pool = ArrayBlockingQueue<ShortArray>(4)
    private var thread: Thread? = null
    private var reader: Thread? = null
    /** newest picture read but not yet unpacked (older ones are dropped, never queued up) */
    private val handoff = ArrayBlockingQueue<RawFrame>(1)
    /** empty image buffers for the stream to read into */
    private val spare = ArrayBlockingQueue<ByteArray>(3)
    @Volatile var dropped = 0L; private set
    /** pictures that could not be unpacked (skipped) */
    @Volatile var unpackErrors = 0L; private set
    /**
     * Guards configure/start/stop/restart. A ReentrantLock, so the reader thread can wait for it
     * without ever blocking a stop() that is waiting for the reader (it polls [runGen] meanwhile).
     */
    private val lock = ReentrantLock()
    /** bumped on every start and stop: a reader or unpacker from an older run sees it and ends */
    @Volatile private var runGen = 0L
    /** stuck-stream clock starts here: after AcquisitionStart and after each restart */
    @Volatile private var quietFrom = 0L
    /** the camera's black level before the app first changed it (null while unchanged) */
    private var cameraBlack: Double? = null

    fun open() {
        xml = device.bootstrap()
        nodes = NodeMap(xml, device)
        log("Camera description: ${nodes.nodeNames.size} features (${nodes.vendorName} ${nodes.modelName})")
    }

    // ------------------------------------------------------------------ configure

    private fun has(n: String) = nodes.has(n)

    private inline fun attempt(problems: MutableList<String>, what: String, block: () -> Unit) {
        try { block() } catch (e: Exception) {
            val m = "$what: ${e.message}"
            problems += m
            log(m)
        }
    }

    /**
     * USB bandwidth limit the app sets, in bytes per second, or null to leave the camera's own.
     * The dart then reads its sensor more slowly (fewer pictures per second at short exposures),
     * so its tiny buffer fills more slowly and a hiccup on the USB link no longer overflows it
     * ("payload data discarded"). Pixel values do not change. Applied by [configure].
     */
    @Volatile var usbLimitBps: Long? = null
    private var limitLogged = false

    /**
     * The camera's USB bandwidth limit: null leaves the camera's own setting, a negative value turns
     * the limit off (the camera sends each picture as fast as the link allows), a positive one is
     * the limit in bytes per second, kept inside the camera's range and on its step.
     */
    private fun writeUsbLimit(problems: MutableList<String>) {
        val want = usbLimitBps ?: return
        if (!has("DeviceLinkThroughputLimit")) { problems += "USB bandwidth limit: the camera has none"; return }
        attempt(problems, "USB bandwidth limit") {
            val modeNode = has("DeviceLinkThroughputLimitMode")
            if (want < 0) {
                if (!modeNode) throw IllegalStateException("the camera cannot turn its limit off")
                if (nodes.getEnum("DeviceLinkThroughputLimitMode") != "Off") nodes.setEnum("DeviceLinkThroughputLimitMode", "Off")
                log("USB bandwidth limit off (the camera sends as fast as the link allows)")
                return@attempt
            }
            if (modeNode && nodes.getEnum("DeviceLinkThroughputLimitMode") != "On")
                nodes.setEnum("DeviceLinkThroughputLimitMode", "On")
            val v = onStep(want, nodes.intMin("DeviceLinkThroughputLimit"), nodes.intMax("DeviceLinkThroughputLimit"),
                nodes.intInc("DeviceLinkThroughputLimit"))
            if (nodes.getInt("DeviceLinkThroughputLimit") != v) nodes.setInt("DeviceLinkThroughputLimit", v)
            log("USB bandwidth limit %.2f MB/s".format(v / 1e6))
        }
    }

    /** the camera's temperature now, or null when it has none or is busy (never waits for the lock) */
    fun temperatureNow(): String? {
        if (!lock.tryLock()) return null
        try {
            val n = listOf("DeviceTemperature", "TemperatureAbs").firstOrNull { has(it) } ?: return null
            return "%.1f °C".format(nodes.getFloat(n))
        } catch (_: Exception) {
            return null
        } finally {
            lock.unlock()
        }
    }

    /** the camera's bandwidth limit as it is now, for the log: "On, 163.00 MB/s (at most 163.84)" */
    fun usbLimitNow(): String = try {
        val mode = if (has("DeviceLinkThroughputLimitMode")) nodes.getEnum("DeviceLinkThroughputLimitMode") else "?"
        if (!has("DeviceLinkThroughputLimit")) "none" else "%s, %.2f MB/s (camera allows %.2f to %.2f)".format(mode,
            nodes.getInt("DeviceLinkThroughputLimit") / 1e6, nodes.intMin("DeviceLinkThroughputLimit") / 1e6,
            nodes.intMax("DeviceLinkThroughputLimit") / 1e6)
    } catch (e: Exception) { "unknown (${e.message})" }

    fun configure(exposureUs: Double, blackLevel: Double?): CameraSettings = lock.withLock {
        val problems = ArrayList<String>()
        val wasStreaming = streaming
        if (wasStreaming) stopInternal()
        // unlock parameters that only change while not streaming
        if (has("TLParamsLocked")) attempt(problems, "Unlock settings") { nodes.setInt("TLParamsLocked", 0) }
        if (has("AcquisitionStop")) try { nodes.execute("AcquisitionStop") } catch (_: Exception) { }

        // binning: factor 1 (the 9x9 filter mosaic must stay pixel for pixel), mode Average
        for (dir in listOf("Horizontal", "Vertical")) {
            val f = "Binning$dir"
            if (has(f) && nodes.isAvailable(f)) attempt(problems, "Binning $dir 1") {
                if (nodes.getInt(f) != 1L) nodes.setInt(f, 1)
            }
            val m = "Binning${dir}Mode"
            if (has(m) && nodes.isAvailable(m)) attempt(problems, "Binning $dir mode Average") {
                if (nodes.getEnum(m) != "Average") nodes.setEnum(m, "Average")
            }
        }
        // whole sensor: the models know filter positions by sensor pixel
        attempt(problems, "Full sensor") {
            if (has("OffsetX") && nodes.isWritable("OffsetX") && nodes.getInt("OffsetX") != 0L) nodes.setInt("OffsetX", 0)
            if (has("OffsetY") && nodes.isWritable("OffsetY") && nodes.getInt("OffsetY") != 0L) nodes.setInt("OffsetY", 0)
            if (has("Width") && nodes.isWritable("Width")) {
                val wMax = nodes.intMax("Width")
                if (nodes.getInt("Width") != wMax) nodes.setInt("Width", wMax)
            }
            if (has("Height") && nodes.isWritable("Height")) {
                val hMax = nodes.intMax("Height")
                if (nodes.getInt("Height") != hMax) nodes.setInt("Height", hMax)
            }
        }
        // 12-bit
        attempt(problems, "Pixel format 12-bit") {
            val entries = nodes.enumEntries("PixelFormat")
            val want = listOf("Mono12", "Mono12p", "Mono12Packed").firstOrNull { it in entries }
                ?: throw IllegalStateException("the camera offers no 12-bit format (has ${entries.joinToString()})")
            if (nodes.getEnum("PixelFormat") != want) nodes.setEnum("PixelFormat", want)
        }
        if (!limitLogged) { limitLogged = true; log("USB bandwidth limit as the camera had it: ${usbLimitNow()}") }
        writeUsbLimit(problems)
        if (has("AcquisitionMode")) attempt(problems, "Continuous acquisition") {
            if (nodes.getEnum("AcquisitionMode") != "Continuous") nodes.setEnum("AcquisitionMode", "Continuous")
        }
        // auto off, then fixed values
        if (has("ExposureAuto")) attempt(problems, "Exposure auto Off") {
            if (nodes.getEnum("ExposureAuto") != "Off") nodes.setEnum("ExposureAuto", "Off")
        }
        attempt(problems, "Exposure") { writeExposure(exposureUs) }
        if (has("GainAuto")) attempt(problems, "Gain auto Off") {
            if (nodes.getEnum("GainAuto") != "Off") nodes.setEnum("GainAuto", "Off")
        }
        attempt(problems, "Gain x1 (0 dB)") { writeGainOne() }
        // a model with a black level sets it; a model without one gets the camera's own level back
        // (the one it had before this app first changed it), not the previous model's
        val wantBlack = blackLevel ?: cameraBlack
        if (wantBlack != null) attempt(problems, "Black level $wantBlack") {
            if (has("BlackLevelSelector") && "All" in nodes.enumEntries("BlackLevelSelector")) nodes.setEnum("BlackLevelSelector", "All")
            if (cameraBlack == null) cameraBlack = when {
                has("BlackLevel") -> nodes.getFloat("BlackLevel")
                has("BlackLevelRaw") -> nodes.getInt("BlackLevelRaw").toDouble()
                else -> null
            }
            when {
                has("BlackLevel") -> nodes.setFloat("BlackLevel", wantBlack)
                has("BlackLevelRaw") -> nodes.setInt("BlackLevelRaw", wantBlack.toLong())
                else -> throw IllegalStateException("no black level setting")
            }
            if (blackLevel == null) cameraBlack = null
        }
        bump(readBack(problems))
        if (wasStreaming) startInternal()
        settings
    }

    private fun exposureNode(): String? = listOf("ExposureTime", "ExposureTimeAbs").firstOrNull { has(it) && nodes.isAvailable(it) }

    private fun writeExposure(us: Double) {
        val n = exposureNode()
        if (n != null) {
            val lo = try { nodes.floatMin(n) } catch (_: Exception) { 1.0 }
            val hi = try { nodes.floatMax(n) } catch (_: Exception) { 1e7 }
            val v = us.coerceIn(lo, hi)
            if (v != us) log("Exposure ${us} µs is outside ${lo}..${hi} µs; using $v")
            bump()
            nodes.setFloat(n, v)
        } else if (has("ExposureTimeRaw")) {
            bump()
            nodes.setInt("ExposureTimeRaw", us.toLong())
        } else throw IllegalStateException("the camera has no exposure setting")
    }

    private fun writeGainOne() {
        if (has("GainSelector")) {
            val e = nodes.enumEntries("GainSelector")
            if ("All" in e && nodes.getEnum("GainSelector") != "All") nodes.setEnum("GainSelector", "All")
        }
        when {
            has("Gain") -> nodes.setFloat("Gain", 0.0)
            has("GainAbs") -> nodes.setFloat("GainAbs", 0.0)
            has("GainRaw") -> nodes.setInt("GainRaw", nodes.intMin("GainRaw"))
            else -> throw IllegalStateException("the camera has no gain setting")
        }
        bump()
    }

    /** Changes only the exposure (works while streaming). Returns the exposure the camera reports. */
    fun setExposure(us: Double): CameraSettings = lock.withLock {
        val problems = ArrayList<String>()
        attempt(problems, "Exposure") { writeExposure(us) }
        bump(readBack(problems + settings.problems.filterNot { it.startsWith("Exposure:") }))
        settings
    }

    private fun readBack(problems: List<String>): CameraSettings {
        fun txt(n: String) = if (has(n)) nodes.describe(n) else ""
        fun dbl(n: String) = try { if (has(n)) nodes.getFloat(n) else Double.NaN } catch (_: Exception) { Double.NaN }
        fun int(n: String) = try { if (has(n)) nodes.getInt(n).toInt() else 0 } catch (_: Exception) { 0 }
        val en = exposureNode()
        val expo = if (en != null) dbl(en) else if (has("ExposureTimeRaw")) int("ExposureTimeRaw").toDouble() else Double.NaN
        val gainDb = when {
            has("Gain") -> dbl("Gain")
            has("GainAbs") -> dbl("GainAbs")
            else -> Double.NaN
        }
        fun binning(dir: String): String {
            val f = if (has("Binning$dir")) txt("Binning$dir") else "1"
            val m = if (has("Binning${dir}Mode")) txt("Binning${dir}Mode") else "-"
            return "$f, $m"
        }
        return CameraSettings(
            pixelFormat = txt("PixelFormat"),
            exposureUs = expo,
            exposureMinUs = if (en != null) try { nodes.floatMin(en) } catch (_: Exception) { Double.NaN } else Double.NaN,
            exposureMaxUs = if (en != null) try { nodes.floatMax(en) } catch (_: Exception) { Double.NaN } else Double.NaN,
            exposureAuto = txt("ExposureAuto"),
            gainDb = gainDb,
            gainAuto = txt("GainAuto"),
            binningH = binning("Horizontal"),
            binningV = binning("Vertical"),
            width = int("Width"),
            height = int("Height"),
            offsetX = int("OffsetX"),
            offsetY = int("OffsetY"),
            blackLevel = listOf("BlackLevel", "BlackLevelRaw").firstOrNull { has(it) }?.let { txt(it) } ?: "",
            gamma = if (has("Gamma")) txt("Gamma") else "",
            frameRate = listOf("ResultingFrameRate", "AcquisitionResultingFrameRate", "ResultingFrameRateAbs").firstOrNull { has(it) }?.let { txt(it) } ?: "",
            temperature = listOf("DeviceTemperature", "TemperatureAbs").firstOrNull { has(it) }?.let { txt(it) } ?: "",
            problems = problems,
        )
    }

    /** Every feature the app cares about, as text, for the diagnostics page. */
    /**
     * The settings that matter for a reading, as text, read from the camera. Stops at [untilMs]
     * (wall clock) and at the first one the camera does not answer: on a camera that stopped
     * answering every further read would only wait out its own timeouts.
     */
    fun describeAll(untilMs: Long = Long.MAX_VALUE): List<Pair<String, String>> {
        val out = ArrayList<Pair<String, String>>()
        for (name in DESCRIBED) {
            if (!has(name)) continue
            if (System.currentTimeMillis() > untilMs) { out += "…" to "(stopped: time limit)"; break }
            val v = nodes.describe(name)
            out += name to v
            if (v.startsWith("(error:") && "did not answer" in v) { out += "…" to "(stopped: the camera did not answer)"; break }
        }
        return out
    }

    private val DESCRIBED = listOf(
        "DeviceVendorName", "DeviceModelName", "DeviceSerialNumber", "DeviceFirmwareVersion", "DeviceLinkSpeed",
        "Width", "Height", "OffsetX", "OffsetY", "BinningHorizontal", "BinningHorizontalMode", "BinningVertical",
        "BinningVerticalMode", "PixelFormat", "ExposureMode", "ExposureAuto", "ExposureTime", "GainAuto", "GainSelector",
        "Gain", "BlackLevelSelector", "BlackLevel", "Gamma", "DefectPixelCorrectionMode", "AcquisitionMode",
        "AcquisitionFrameRateEnable", "AcquisitionFrameRate", "ResultingFrameRate", "PayloadSize", "TLParamsLocked",
        "DeviceLinkThroughputLimitMode", "DeviceLinkThroughputLimit",
        "DeviceTemperature",
    )

    // ------------------------------------------------------------------ streaming

    fun start() = lock.withLock { startInternal() }
    fun stop() = lock.withLock { stopInternal() }

    private fun startInternal() {
        if (streaming) return
        val gen = ++runGen
        cameraNotAnswering = false
        restartFailures = 0
        stream.disable()
        stream.drain()
        stream.configure()
        handoff.clear()
        spare.clear()
        // buffers ready before the first picture (a 10 MB allocation between reads is a pause too)
        repeat(3) { spare.offer(ByteArray(stream.payloadBytes)) }
        if (has("TLParamsLocked")) try { nodes.setInt("TLParamsLocked", 1) } catch (e: Exception) { log("Lock settings: ${e.message}") }
        enableStream()
        freeStuckReads()
        // many reads waiting on the image pipe from now on, before the camera sends anything
        stream.startReading()
        streaming = true
        lastError = null
        quietFrom = System.currentTimeMillis()
        // one thread only takes finished USB reads and queues them again; another unpacks. The
        // camera's buffer holds under a millisecond of picture, so reads must always be waiting:
        // [U3vStream.startReading] keeps dozens queued. Both threads run before the camera starts.
        val r = Thread({ readLoop(gen) }, "camera-usb")
        r.priority = Thread.MAX_PRIORITY
        val t = Thread({ processLoop(gen) }, "camera-unpack")
        t.priority = Thread.MAX_PRIORITY - 1
        reader = r
        thread = t
        r.start()
        t.start()
        try {
            nodes.execute("AcquisitionStart")
        } catch (e: Exception) {
            streaming = false
            runGen++
            reader?.join(3000); reader = null
            thread?.join(3000); thread = null
            stream.disable()
            stream.stopReading()
            throw e
        }
        quietFrom = System.currentTimeMillis()      // a slow AcquisitionStart is not a stuck stream
        log("Streaming started")
    }

    private fun stopInternal() {
        if (!streaming) return
        val answering = !cameraNotAnswering
        // 1. the camera stops sending while the reader still takes the reads (as pylon/GenTL do:
        //    acquisition off first, host side after). Cancelling the reads first left the camera
        //    sending into a pipe with no read waiting.
        // a failed image pipe first gets halted, so the camera drops the cut picture instead of
        // holding AcquisitionStop until it could send it
        if (answering && stream.pipeStuck) link.haltStream()
        if (answering) try { if (has("AcquisitionStop")) nodes.execute("AcquisitionStop") } catch (e: Exception) { log("Stop: ${e.message}") }
        // 2. the threads end (an older run's threads see the new generation and end too)
        streaming = false
        runGen++
        reader?.join(3000)
        reader = null
        thread?.join(3000)
        thread = null
        // 3. stream off with the reads still waiting, then the reads cancelled
        if (answering) stream.disable()
        stream.stopReading()
        handoff.clear()
        if (dropped > 0) log("$dropped pictures skipped while the phone was still unpacking the one before")
        if (!answering) {
            // nothing gets through to it; each try would only wait out its timeouts
            log("Streaming stopped (the camera was not answering)")
            return
        }
        try { if (has("TLParamsLocked")) nodes.setInt("TLParamsLocked", 0) } catch (_: Exception) { }
        stream.drain()
        log("Streaming stopped")
    }

    /** stream restarts after the pictures stopped (see [restartStream]) */
    @Volatile var restarts = 0; private set
    /** when the last whole picture came in (0 before the first) */
    @Volatile var lastFrameAt = 0L; private set
    /**
     * The camera stopped answering its control pipe. The reader then asks it once every 10 s
     * whether it answers again; unplugging it is the sure way back.
     */
    @Volatile var cameraNotAnswering = false; private set
    @Volatile private var restartFailures = 0
    val streamHealth: String get() = stream.health()
    val readerState: String get() = reader?.let { if (it.isAlive) it.state.name else "ended" } ?: "not running"

    /** how long without a picture means the stream is stuck (long exposures take longer per picture) */
    private fun quietLimitMs(): Long {
        val e = settings.exposureUs
        return if (e.isNaN()) 2500L else maxOf(2500L, (e * 3 / 1000).toLong() + 1000L)
    }

    /** the longest pause inside one picture: a second, or the exposure and a second if that is longer */
    private fun frameGapMs(): Int {
        val e = settings.exposureUs
        return if (e.isNaN()) 1000 else (e / 1000 + 1000).toLong().coerceIn(1000L, 61_000L).toInt()
    }

    private fun nap(ms: Long) { try { Thread.sleep(ms) } catch (_: InterruptedException) { } }

    /**
     * Reads that never came back after a cancel still hold part of the phone's USB memory (16 MB
     * on most phones). Queueing a new set on top could use it all up, and then even the camera's
     * control requests fail ("sending failed") as if the camera were frozen. Reopening the USB
     * connection gives that memory back.
     */
    private fun freeStuckReads() {
        val n = link.abandonedReads
        if (n <= 0) return
        log("  $n USB reads did not come back after being cancelled; USB connection reopened: ${yesNo(link.reopen())}")
        device.recoverControl()
    }

    /** The USB reader thread runs before everything else on the phone: it only takes reads and queues them again. */
    private fun raiseReaderPriority() {
        for (p in intArrayOf(-19, -16, -8)) {
            try {
                android.os.Process.setThreadPriority(p)
                log("USB reader thread priority $p")
                return
            } catch (_: Throwable) { }
        }
    }

    /**
     * Reads pictures from USB without pause, open-ended until [stop]; hands each one over and goes
     * straight back to reading. If the pictures stop (a failed pipe, or silence), the stream is
     * restarted by itself, with growing pauses between tries while it keeps failing.
     */
    private fun readLoop(gen: Long) {
        raiseReaderPriority()
        dropped = 0
        lastFrameAt = 0L
        var misses = 0
        var lastGood = 0L
        var nextRestartAt = 0L
        var backoff = 2000L
        var lastProbe = 0L
        var lastLogged: String? = null
        var repeats = 0
        var reopenTried = false
        var crashes = 0
        fun live() = streaming && gen == runGen
        fun tryRestart(why: String) {
            val ok = restartStream(gen, why)
            val now = System.currentTimeMillis()
            // after a restart give the camera at least the stuck-stream time to send a picture; after a
            // failed one wait past U3vDevice's not-answering window, so the next try really asks it
            nextRestartAt = now + if (ok) maxOf(backoff, quietLimitMs()) else maxOf(backoff, U3vDevice.SILENT_MS + 1000)
            backoff = (backoff * 2).coerceAtMost(10_000L)
        }
        while (live()) try {
            if (cameraNotAnswering) {
                fps = 0.0
                val now = System.currentTimeMillis()
                if (now - lastProbe >= 10_000) {
                    lastProbe = now
                    if (!reopenTried) {
                        // what unplugging does on the phone's side, once: it frees every USB read and
                        // buffer the phone still held for the camera
                        reopenTried = true
                        stream.stopReading()
                        log("USB connection reopened: ${yesNo(link.reopen())}")
                        device.recoverControl()
                    }
                    if (device.probe()) {
                        log("The camera answers again")
                        cameraNotAnswering = false
                        reopenTried = false
                        restartFailures = 0
                        lastError = null
                        nextRestartAt = 0L
                        tryRestart("the camera answers again")
                    }
                }
                nap(200)
                continue
            }
            if (!stream.reading) {
                // the last restart failed: try again when the pause is over
                if (System.currentTimeMillis() >= nextRestartAt) tryRestart("trying again") else nap(100)
                continue
            }
            val raw = try {
                stream.readFrame(500, frameGapMs())
            } catch (e: Throwable) {
                val msg = e.message ?: e.toString()
                lastError = msg
                // the same failure over and over is logged once, with a count, so the log keeps its history
                if (msg == lastLogged) repeats++ else {
                    if (repeats > 0) log("  (the same $repeats more times)")
                    log("Image reader: $e")
                    lastLogged = msg; repeats = 0
                }
                nap(if (e is Error) 200 else 20)
                null
            }
            if (raw == null) {
                misses++
                val now = System.currentTimeMillis()
                val quiet = now - maxOf(lastGood, quietFrom)
                if (quiet > 2000) fps = 0.0
                if (misses == 10 && lastError == null) lastError = stream.lastProblem ?: "No pictures from the camera"
                if (stream.pipeStuck || quiet > quietLimitMs()) {
                    if (now >= nextRestartAt) tryRestart(if (stream.pipeStuck) "the image pipe failed" else "no picture for %.1f s".format(quiet / 1000.0))
                    else if (stream.pipeStuck) nap(20)
                }
                continue
            }
            if (repeats > 0) { log("  (the same $repeats more times)"); repeats = 0 }
            lastLogged = null
            misses = 0
            backoff = 2000L
            lastGood = System.currentTimeMillis()
            lastFrameAt = lastGood
            lastError = null
            // take the filled buffer, give the stream an empty one: the next read starts now
            val filled = stream.exchangePayload(spare.poll() ?: ByteArray(stream.payloadBytes))
            val own = RawFrame(raw.blockId, raw.pixelFormat, raw.width, raw.height, raw.offsetX, raw.offsetY,
                raw.timestamp, filled, raw.validBytes, raw.status)
            while (!handoff.offer(own)) {
                // the unpacker is still busy with an older picture: drop that one, keep the newest
                handoff.poll()?.let { old -> dropped++; recycle(old.data) }
            }
        } catch (t: Throwable) {
            // nothing may end this thread but stop(): an uncaught error here would close the app
            if (++crashes <= 3) log("USB reader error (kept running): $t\n" + t.stackTraceToString().lines().take(6).joinToString("\n"))
            if (t is OutOfMemoryError) { spare.clear(); pool.clear() }
            nap(50)
        }
    }

    /**
     * Starts the image stream again without closing the camera: acquisition and stream off while
     * the reads are still waiting, reads cancelled, the stream pipe's halt cleared (only if it
     * failed), leftovers drained, then everything back on. Returns true if it restarted.
     *
     * Runs on the reader thread, and never waits for the lock while a newer run exists: stop() and
     * configure() hold the lock while they wait for this thread to end.
     */
    private fun restartStream(gen: Long, why: String): Boolean {
        while (!lock.tryLock(50, TimeUnit.MILLISECONDS)) if (!streaming || gen != runGen) return false
        try {
            if (!streaming || gen != runGen || cameraNotAnswering) return false
            restarts++
            val halted = stream.pipeStuck
            log("Restarting the image stream ($why; ${stream.health()})")
            lastError = "Restarting the camera stream ($why)"
            try {
                if (halted) {
                    // read before anything is changed: did the camera halt its own image pipe?
                    log("  pipes at the cut, before any reset: ${link.pipeStatus().ifEmpty { "status unknown" }}")
                    // The camera still owes the rest of the cut picture, and it held AcquisitionStop
                    // until it could send it: the real dart stopped answering like this. Halting its
                    // image pipe first makes it drop that picture (USB3 Vision); the reads are still
                    // waiting, so the phone's side sees the halt as well.
                    log("  image pipe halted on the camera: ${yesNo(link.haltStream())}")
                }
                // throws if the camera does not answer even after the resets
                val level = stopAcquisitionRecovering(halted)
                stream.disable()
                stream.stopReading()
                if (level < 3) freeStuckReads()
                // both sides of the image pipe back to a clean start (halt cleared, sequence 0)
                val reset = if (halted || level > 0) link.resetStreamPipe() else null
                if (level >= 2) {
                    // after a configuration reset: stream sizes written again, settings read back so
                    // pictures keep carrying the exposure and gain the camera really uses
                    stream.configure()
                    bump(readBack(settings.problems))
                }
                stream.drain()
                enableStream()
                stream.startReading()
                nodes.execute("AcquisitionStart")
                quietFrom = System.currentTimeMillis()
                restartFailures = 0
                lastError = null
                log("  stream restarted" + (reset?.let { " (image pipe reset: ${yesNo(it)})" } ?: ""))
                return true
            } catch (e: Exception) {
                stream.stopReading()
                // only a camera that takes nothing at all counts towards "not answering"; a refusal
                // (busy, locked) or a phone problem is tried again with growing pauses
                val silent = (e.message ?: "").contains("did not answer")
                if (silent) restartFailures++
                log("  restart failed: ${e.message}")
                if (silent && restartFailures >= 2) {
                    cameraNotAnswering = true
                    lastError = NOT_ANSWERING
                    log("The camera stopped answering: it needs to be unplugged and plugged in again")
                } else lastError = "The camera stream could not restart: ${e.message}"
                return false
            }
        } finally {
            lock.unlock()
        }
    }

    private fun yesNo(b: Boolean) = if (b) "yes" else "no"

    /**
     * Stream on. A camera whose image pipe is still halted refuses it ("stream endpoint halted":
     * the real dart did, after the app had halted the pipe to drop a cut picture): the halt is then
     * cleared on the camera with CLEAR_FEATURE(ENDPOINT_HALT) and stream on is sent again.
     */
    private fun enableStream() {
        try {
            stream.enable()
        } catch (e: U3vException) {
            if ("halted" !in (e.message ?: "")) throw e
            log("  stream on refused (image pipe still halted); halt cleared on the camera: ${yesNo(link.clearStreamHalt())}")
            stream.enable()
        }
    }

    private fun notAnswering(e: Exception) = (e.message ?: "").contains("did not answer")

    /**
     * AcquisitionStop, with resets while the camera does not take it: (1) image pipe halted (if
     * not done already) and control pipe reset, one more try; (2) the USB configuration reset, one
     * more try; (3) the USB connection reopened, one more try. Returns the level that worked
     * (0 = none needed); throws if nothing got through.
     */
    private fun stopAcquisitionRecovering(imageHalted: Boolean): Int {
        if (!has("AcquisitionStop")) return 0
        try { nodes.execute("AcquisitionStop"); return 0 } catch (e: Exception) {
            if (!notAnswering(e)) throw e
            log("  AcquisitionStop: ${e.message}")
        }
        log("  pipes: ${link.pipeStatus().ifEmpty { "status unknown" }}")
        if (!imageHalted) log("  image pipe halted on the camera: ${yesNo(link.haltStream())}")
        log("  control pipe reset: ${yesNo(device.recoverControl())}")
        try { nodes.execute("AcquisitionStop"); return 1 } catch (e: Exception) {
            if (!notAnswering(e)) throw e
            log("  AcquisitionStop: ${e.message}")
        }
        stream.stopReading()
        log("  USB configuration reset: ${yesNo(link.resetConfiguration())}")
        device.recoverControl()
        log("  pipes: ${link.pipeStatus().ifEmpty { "status unknown" }}")
        try { nodes.execute("AcquisitionStop"); return 2 } catch (e: Exception) {
            if (!notAnswering(e)) throw e
            log("  AcquisitionStop: ${e.message}")
        }
        // (3) the phone's side from scratch, as unplugging does: frees every read and buffer the
        // phone's USB driver still held (a full USB memory fails every request like a frozen camera)
        log("  USB connection reopened: ${yesNo(link.reopen())}")
        device.recoverControl()
        log("  pipes: ${link.pipeStatus().ifEmpty { "status unknown" }}")
        nodes.execute("AcquisitionStop")
        return 3
    }

    private fun recycle(buf: ByteArray) {
        if (buf.size == stream.payloadBytes) spare.offer(buf)
    }

    private fun processLoop(gen: Long) {
        val times = ArrayDeque<Long>()
        var seenGen = -1L
        var settleLeft = 0
        while (streaming && gen == runGen) {
            val raw = try { handoff.poll(200, TimeUnit.MILLISECONDS) } catch (_: InterruptedException) { null } ?: continue
            try { process(raw, times, seenGen, settleLeft).let { (g, s) -> seenGen = g; settleLeft = s } }
            catch (t: Throwable) {
                // one picture that cannot be unpacked must not close the app (an uncaught error on
                // this thread would): skip it and carry on with the next
                unpackErrors++
                lastError = "A picture could not be unpacked: $t"
                if (unpackErrors <= 3) log("Unpack error (picture skipped): $t\n" + t.stackTraceToString().lines().take(6).joinToString("\n"))
                if (t is OutOfMemoryError) pool.clear()
            }
            finally { recycle(raw.data) }
        }
        latestRef.getAndSet(null)?.release()
    }

    /** Unpacks one picture and publishes it; returns the settings generation seen and frames left to settle. */
    private fun process(raw: RawFrame, times: ArrayDeque<Long>, seenGenIn: Long, settleIn: Int): Pair<Long, Int> {
        var seenGen = seenGenIn
        var settleLeft = settleIn
        run {
            val n = raw.width * raw.height
            if (n <= 0) return seenGen to settleLeft
            var buf = pool.poll()
            if (buf == null || buf.size != n) buf = ShortArray(n)
            if (!unpackTo12(raw.pixelFormat, raw.data, raw.validBytes, raw.width, raw.height, buf)) {
                lastError = "The camera sends ${Pfnc.name(raw.pixelFormat)}, which the app cannot read"
                return seenGen to settleLeft
            }
            val a = applied
            if (a.gen != seenGen) { seenGen = a.gen; settleLeft = 3 }
            val settle = settleLeft > 0
            if (settle) settleLeft--
            val s = a.settings
            val f = Frame(raw.width, raw.height, buf, s.exposureUs, if (s.gainDb.isNaN()) 0.0 else s.gainDb,
                Pfnc.name(raw.pixelFormat), raw.blockId, System.currentTimeMillis(), settle) { b -> pool.offer(b) }
            latestRef.getAndSet(f)?.release()
            val now = System.currentTimeMillis()
            times.addLast(now)
            while (times.size > 1 && now - times.first() > 2000) times.removeFirst()
            fps = if (times.size >= 2) (times.size - 1) * 1000.0 / (now - times.first()).coerceAtLeast(1) else 0.0
        }
        return seenGen to settleLeft
    }

    /** block id of the newest frame (-1 if none), to see whether a new one came without taking it */
    val latestBlock: Long get() = latestRef.get()?.blockId ?: -1L

    /** The newest frame, acquired for the caller (call [Frame.release] when done), or null. */
    fun latest(): Frame? {
        while (true) {
            val f = latestRef.get() ?: return null
            // the unpacker may replace and give back this frame between the two lines: a frame whose
            // count already reached 0 must not come back to life (its buffer is in the pool)
            if (!f.tryAcquire()) continue
            if (latestRef.get() === f) return f
            f.release()          // replaced meanwhile; try the newer one
        }
    }

    fun close() {
        try { stop() } catch (_: Exception) { }
        link.close()
    }

    companion object {
        /** gain in dB -> multiplicative factor */
        fun gainFactor(db: Double) = 10.0.pow(db / 20.0)
        fun gainDb(factor: Double) = 20.0 * log10(factor)
        fun nearlyEqual(a: Double, b: Double, rel: Double = 1e-4) = abs(a - b) <= rel * maxOf(abs(a), abs(b), 1.0)
    }
}

/**
 * [v] kept inside [min]..[max] and on the camera's step [inc] counted from [min], rounded down so it
 * never passes the value asked for (a camera refuses a value off its step).
 */
internal fun onStep(v: Long, min: Long, max: Long, inc: Long): Long {
    if (inc <= 1L || max < min) return v.coerceIn(min, maxOf(min, max))
    val span = max - min
    if (span < 0) return v.coerceIn(min, max)          // overflow: a node without real limits
    val top = min + span / inc * inc
    val c = v.coerceIn(min, top)
    return min + (c - min) / inc * inc
}
