package com.iknalos.spectrallive.camera

import com.iknalos.spectrallive.genicam.NodeMap
import com.iknalos.spectrallive.usb.DeviceInfo
import com.iknalos.spectrallive.usb.Pfnc
import com.iknalos.spectrallive.usb.RawFrame
import com.iknalos.spectrallive.usb.U3vDevice
import com.iknalos.spectrallive.usb.U3vStream
import com.iknalos.spectrallive.usb.UsbLink
import com.iknalos.spectrallive.usb.unpackTo12
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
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
    fun acquire(): Frame { refs.incrementAndGet(); return this }
    fun release() { if (refs.decrementAndGet() == 0) pool?.invoke(pixels) }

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
    private val lock = Any()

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

    fun configure(exposureUs: Double, blackLevel: Double?): CameraSettings = synchronized(lock) {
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
        if (blackLevel != null) attempt(problems, "Black level ${blackLevel}") {
            if (has("BlackLevelSelector") && "All" in nodes.enumEntries("BlackLevelSelector")) nodes.setEnum("BlackLevelSelector", "All")
            when {
                has("BlackLevel") -> nodes.setFloat("BlackLevel", blackLevel)
                has("BlackLevelRaw") -> nodes.setInt("BlackLevelRaw", blackLevel.toLong())
                else -> throw IllegalStateException("no black level setting")
            }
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
    fun setExposure(us: Double): CameraSettings = synchronized(lock) {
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
    fun describeAll(): List<Pair<String, String>> = listOf(
        "DeviceVendorName", "DeviceModelName", "DeviceSerialNumber", "DeviceFirmwareVersion", "DeviceLinkSpeed",
        "Width", "Height", "OffsetX", "OffsetY", "BinningHorizontal", "BinningHorizontalMode", "BinningVertical",
        "BinningVerticalMode", "PixelFormat", "ExposureMode", "ExposureAuto", "ExposureTime", "GainAuto", "GainSelector",
        "Gain", "BlackLevelSelector", "BlackLevel", "Gamma", "DefectPixelCorrectionMode", "AcquisitionMode",
        "AcquisitionFrameRateEnable", "AcquisitionFrameRate", "ResultingFrameRate", "PayloadSize", "TLParamsLocked",
        "DeviceTemperature",
    ).filter { has(it) }.map { it to nodes.describe(it) }

    // ------------------------------------------------------------------ streaming

    fun start() = synchronized(lock) { startInternal() }
    fun stop() = synchronized(lock) { stopInternal() }

    private fun startInternal() {
        if (streaming) return
        stream.disable()
        stream.drain()
        stream.configure()
        handoff.clear()
        spare.clear()
        // buffers ready before the first picture (a 10 MB allocation between reads is a pause too)
        repeat(3) { spare.offer(ByteArray(stream.payloadBytes)) }
        if (has("TLParamsLocked")) try { nodes.setInt("TLParamsLocked", 1) } catch (e: Exception) { log("Lock settings: ${e.message}") }
        stream.enable()
        // many reads waiting on the image pipe from now on, before the camera sends anything
        stream.startReading()
        streaming = true
        lastError = null
        // one thread only takes finished USB reads and queues them again; another unpacks. The
        // camera's buffer holds under a millisecond of picture, so reads must always be waiting:
        // [U3vStream.startReading] keeps dozens queued. Both threads run before the camera starts.
        val r = Thread({ readLoop() }, "camera-usb")
        r.priority = Thread.MAX_PRIORITY
        val t = Thread({ processLoop() }, "camera-unpack")
        t.priority = Thread.MAX_PRIORITY - 1
        reader = r
        thread = t
        r.start()
        t.start()
        try {
            nodes.execute("AcquisitionStart")
        } catch (e: Exception) {
            streaming = false
            reader?.join(3000); reader = null
            thread?.join(3000); thread = null
            stream.stopReading()
            stream.disable()
            throw e
        }
        log("Streaming started")
    }

    private fun stopInternal() {
        if (!streaming) return
        streaming = false
        reader?.join(3000)
        reader = null
        thread?.join(3000)
        thread = null
        stream.stopReading()
        handoff.clear()
        if (dropped > 0) log("$dropped pictures skipped while the phone was still unpacking the one before")
        if (cameraNotAnswering) {
            // nothing gets through to it; each try would only wait out its timeouts
            log("Streaming stopped (the camera was not answering)")
            return
        }
        try { if (has("AcquisitionStop")) nodes.execute("AcquisitionStop") } catch (e: Exception) { log("Stop: ${e.message}") }
        stream.disable()
        try { if (has("TLParamsLocked")) nodes.setInt("TLParamsLocked", 0) } catch (_: Exception) { }
        stream.drain()
        log("Streaming stopped")
    }

    /** stream restarts after the pictures stopped (see [restartStream]) */
    @Volatile var restarts = 0; private set
    /** when the last whole picture came in (0 before the first) */
    @Volatile var lastFrameAt = 0L; private set
    /** the camera stopped answering its control pipe: only unplugging it brings it back */
    @Volatile var cameraNotAnswering = false; private set
    private var restartFailures = 0
    val streamHealth: String get() = stream.health()
    val readerState: String get() = reader?.let { if (it.isAlive) it.state.name else "ended" } ?: "not running"

    /** how long without a picture means the stream is stuck (long exposures take longer per picture) */
    private fun quietLimitMs(): Long {
        val e = settings.exposureUs
        return if (e.isNaN()) 2500L else maxOf(2500L, (e * 3 / 1000).toLong() + 1000L)
    }

    private fun nap(ms: Long) { try { Thread.sleep(ms) } catch (_: InterruptedException) { } }

    /**
     * Reads pictures from USB without pause, open-ended until [stop]; hands each one over and goes
     * straight back to reading. If the pictures stop (a failed pipe, or silence), the stream is
     * restarted by itself, with growing pauses between tries while it keeps failing.
     */
    private fun readLoop() {
        dropped = 0
        lastFrameAt = 0L
        restartFailures = 0
        cameraNotAnswering = false
        var misses = 0
        var lastGood = System.currentTimeMillis()
        var nextRestartAt = 0L
        var backoff = 2000L
        var lastLogged: String? = null
        var repeats = 0
        fun tryRestart(why: String) {
            restartStream(why)
            nextRestartAt = System.currentTimeMillis() + backoff
            backoff = (backoff * 2).coerceAtMost(10_000L)
        }
        while (streaming) {
            if (cameraNotAnswering) { fps = 0.0; nap(200); continue }
            if (!stream.reading) {
                // the last restart failed: try again when the pause is over
                if (System.currentTimeMillis() >= nextRestartAt) tryRestart("trying again") else nap(100)
                continue
            }
            val raw = try {
                stream.readFrame(2000)
            } catch (e: Throwable) {
                val msg = e.message ?: e.toString()
                lastError = msg
                // the same failure over and over is logged once, with a count, so the log keeps its history
                if (msg == lastLogged) repeats++ else {
                    if (repeats > 0) log("  (the same ${repeats} more times)")
                    log("Image reader: $e")
                    lastLogged = msg; repeats = 0
                }
                nap(if (e is Error) 200 else 20)
                null
            }
            if (raw == null) {
                misses++
                val now = System.currentTimeMillis()
                val quiet = now - lastGood
                if (quiet > 2000) fps = 0.0
                if (misses == 5 && lastError == null) lastError = stream.lastProblem ?: "No pictures from the camera"
                if (stream.pipeStuck || quiet > quietLimitMs()) {
                    if (now >= nextRestartAt) tryRestart(if (stream.pipeStuck) "the image pipe failed" else "no picture for %.1f s".format(quiet / 1000.0))
                    else if (stream.pipeStuck) nap(20)
                }
                continue
            }
            if (repeats > 0) { log("  (the same ${repeats} more times)"); repeats = 0 }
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
        }
    }

    /**
     * Starts the image stream again without closing the camera: reads cancelled, acquisition and
     * stream off, the stream pipe's halt cleared (only if it failed), leftovers drained, then
     * everything back on. A camera that no longer answers is left alone after two tries: going on
     * only keeps it busy, and unplugging it is the one thing that brings it back.
     */
    private fun restartStream(why: String) {
        synchronized(lock) {
            if (!streaming || cameraNotAnswering) return
            restarts++
            val halted = stream.pipeStuck
            log("Restarting the image stream ($why; ${stream.health()})")
            lastError = "Restarting the camera stream ($why)"
            try {
                stream.stopReading()
                // throws if the camera does not answer: then nothing else would get through either
                if (has("AcquisitionStop")) nodes.execute("AcquisitionStop")
                stream.disable()
                val cleared = if (halted) link.clearStreamHalt() else null
                stream.drain()
                stream.enable()
                stream.startReading()
                nodes.execute("AcquisitionStart")
                restartFailures = 0
                lastError = null
                log("  stream restarted" + (cleared?.let { " (halt cleared: ${if (it) "yes" else "no"})" } ?: ""))
            } catch (e: Exception) {
                restartFailures++
                stream.stopReading()
                log("  restart failed: ${e.message}")
                if (restartFailures >= 2) {
                    cameraNotAnswering = true
                    lastError = NOT_ANSWERING
                    log("The camera stopped answering: it needs to be unplugged and plugged in again")
                } else lastError = "The camera stream could not restart: ${e.message}"
            }
        }
    }

    private fun recycle(buf: ByteArray) {
        if (buf.size == stream.payloadBytes) spare.offer(buf)
    }

    private fun processLoop() {
        val times = ArrayDeque<Long>()
        var seenGen = -1L
        var settleLeft = 0
        while (streaming) {
            val raw = try { handoff.poll(200, TimeUnit.MILLISECONDS) } catch (_: InterruptedException) { null } ?: continue
            try { process(raw, times, seenGen, settleLeft).let { (g, s) -> seenGen = g; settleLeft = s } }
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

    /** The newest frame, acquired for the caller (call [Frame.release] when done), or null. */
    fun latest(): Frame? {
        while (true) {
            val f = latestRef.get() ?: return null
            f.acquire()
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
