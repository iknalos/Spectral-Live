package com.iknalos.spectrallive

import android.app.Application
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Bitmap
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbManager
import android.net.Uri
import android.os.Build
import android.provider.OpenableColumns
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.core.content.ContextCompat
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.iknalos.spectrallive.camera.CameraSession
import com.iknalos.spectrallive.camera.CameraSettings
import com.iknalos.spectrallive.camera.Frame
import com.iknalos.spectrallive.camera.NOT_ANSWERING
import com.iknalos.spectrallive.io.CrashRecord
import com.iknalos.spectrallive.io.PhoneHealth
import com.iknalos.spectrallive.io.Pictures
import com.iknalos.spectrallive.io.ReadingsLog
import com.iknalos.spectrallive.io.Storage
import com.iknalos.spectrallive.model.ModelException
import com.iknalos.spectrallive.model.ModelPackage
import com.iknalos.spectrallive.model.OnnxEngine
import com.iknalos.spectrallive.model.ProbabilityEngine
import com.iknalos.spectrallive.model.SelfTest
import com.iknalos.spectrallive.model.SelfTester
import com.iknalos.spectrallive.spectral.Box
import com.iknalos.spectrallive.spectral.InputKind
import com.iknalos.spectrallive.spectral.LiveReader
import com.iknalos.spectrallive.spectral.Reading
import com.iknalos.spectrallive.spectral.RefCapture
import com.iknalos.spectrallive.spectral.ReferenceStore
import com.iknalos.spectrallive.spectral.Shot
import com.iknalos.spectrallive.spectral.State
import com.iknalos.spectrallive.spectral.Which
import com.iknalos.spectrallive.update.UpdateInfo
import com.iknalos.spectrallive.update.Updater
import com.iknalos.spectrallive.usb.AndroidUsbLink
import com.iknalos.spectrallive.usb.U3vUsb
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.ceil

enum class Conn { NONE, NO_PERMISSION, OPENING, NEEDS_EXPOSURE, STARTING, STREAMING, ERROR }

/** What the live picture shows. */
class PreviewImage(
    val bitmap: ImageBitmap,
    val crop: Box,
    val brightest: Int,
    val saturatedPixels: Int,
    val sensorWidth: Int,
    val sensorHeight: Int,
    /** brightest pixel and saturated pixels inside the model's box (null without a model) */
    val boxBrightest: Int? = null,
    val boxSaturated: Int? = null,
)

/** A TIFF opened to test the model without the camera. */
class LoadedPicture(val name: String, val pic: Pictures.Picture, val exposureUs: Double?, val gainDb: Double?)

data class RefUi(
    val dark: String = "",
    val ref: String = "",
    val capturing: Which? = null,
    val got: Int = 0,
    val need: Int = 10,
)

sealed class UpdateState {
    data object Idle : UpdateState()
    data object Checking : UpdateState()
    data object UpToDate : UpdateState()
    data class Available(val info: UpdateInfo) : UpdateState()
    data class Downloading(val info: UpdateInfo, val progress: Float) : UpdateState()
    data class Ready(val info: UpdateInfo, val apk: File) : UpdateState()
    data class Failed(val message: String) : UpdateState()
}

enum class ExposureFor { CAMERA, PICTURE }

/** The loaded model: package + ONNX engine + references + reader, swapped as one. */
private class Brain(val pkg: ModelPackage, val engine: ProbabilityEngine, val refs: ReferenceStore, val reader: LiveReader)

class AppModel(app: Application) : AndroidViewModel(app) {

    private val ctx: Context get() = getApplication()
    private val prefs = app.getSharedPreferences("spectral_live", Context.MODE_PRIVATE)
    private val usb = app.getSystemService(UsbManager::class.java)

    // ------------------------------------------------------------------ log (diagnostics)
    private val logLines = ArrayDeque<String>()
    private val clock = SimpleDateFormat("HH:mm:ss.SSS", Locale.US)

    fun log(msg: String) {
        val line = synchronized(clock) { clock.format(Date()) } + "  " + msg
        synchronized(logLines) {
            logLines.addLast(line)
            while (logLines.size > 600) logLines.removeFirst()
        }
        android.util.Log.i("SpectralLive", msg)
    }

    fun logText(): String = synchronized(logLines) { logLines.joinToString("\n") }

    // ------------------------------------------------------------------ camera state
    var conn by mutableStateOf(Conn.NONE); private set
    var connText by mutableStateOf("No camera"); private set
    var cameraName by mutableStateOf<String?>(null); private set
    var settings by mutableStateOf(CameraSettings()); private set
    var fps by mutableStateOf(0.0); private set
    var streamProblem by mutableStateOf<String?>(null); private set
    var framesOk by mutableStateOf(0L); private set
    var framesBad by mutableStateOf(0L); private set
    var usbSpeed by mutableStateOf<String?>(null); private set
    var exposureRange by mutableStateOf<Pair<Double, Double>?>(null); private set

    @Volatile private var session: CameraSession? = null
    private var device: UsbDevice? = null
    @Volatile private var requestedExposure = Double.NaN
    private val camExec = Executors.newSingleThreadExecutor { Thread(it, "camera-control") }
    private val cam = camExec.asCoroutineDispatcher()

    // exposure prompt
    var exposureDialog by mutableStateOf<ExposureFor?>(null); private set

    // live picture
    var preview by mutableStateOf<PreviewImage?>(null); private set
    var wholeSensor by mutableStateOf(false)

    // model
    var model by mutableStateOf<ModelPackage?>(null); private set
    var selfTest by mutableStateOf<SelfTest?>(null); private set
    var modelBusy by mutableStateOf<String?>(null); private set
    var savedModels by mutableStateOf<List<File>>(emptyList()); private set
    @Volatile private var brain: Brain? = null
    private val brainLock = Any()

    // readings
    var reading by mutableStateOf<Reading?>(null); private set
    val recent = mutableStateListOf<Reading>()
    val readingsLog = ReadingsLog()
    var logCount by mutableStateOf(0); private set
    var refUi by mutableStateOf(RefUi()); private set
    @Volatile private var capture: RefCapture? = null

    // picture test mode
    var picture by mutableStateOf<LoadedPicture?>(null); private set
    private var pendingPicture: LoadedPicture? = null

    // messages
    var message by mutableStateOf<String?>(null)
    var alert by mutableStateOf<Pair<String, String>?>(null)

    // updates
    var update by mutableStateOf<UpdateState>(UpdateState.Idle); private set

    private val modelsDir get() = File(ctx.filesDir, "models").apply { mkdirs() }

    // ------------------------------------------------------------------ USB events
    private val permissionAction = "${app.packageName}.USB_PERMISSION"

    private val usbReceiver = object : BroadcastReceiver() {
        override fun onReceive(c: Context, intent: Intent) {
            val d = intent.usbDevice() ?: return
            when (intent.action) {
                permissionAction -> {
                    if (intent.getBooleanExtra(UsbManager.EXTRA_PERMISSION_GRANTED, false) || usb.hasPermission(d)) connect(d)
                    else setConn(Conn.ERROR, "Access to the camera was refused. Tap the status to ask again.")
                }
                UsbManager.ACTION_USB_DEVICE_ATTACHED -> if (U3vUsb.isU3vCamera(d)) onAttached(d)
                UsbManager.ACTION_USB_DEVICE_DETACHED -> onDetached(d)
            }
        }
    }

    init {
        val f = IntentFilter().apply {
            addAction(permissionAction)
            addAction(UsbManager.ACTION_USB_DEVICE_ATTACHED)
            addAction(UsbManager.ACTION_USB_DEVICE_DETACHED)
        }
        ContextCompat.registerReceiver(app, usbReceiver, f, ContextCompat.RECEIVER_NOT_EXPORTED)
        log("Spectral Live build ${BuildConfig.VERSION_CODE} (${BuildConfig.VERSION_NAME}), Android ${Build.VERSION.RELEASE}, ${Build.MANUFACTURER} ${Build.MODEL}")
        // if the app closes because of an error, the next start shows why (the log itself lives in memory)
        CrashRecord.install(app, "build ${BuildConfig.VERSION_CODE}") { logText() }
        CrashRecord.lastExit(app)?.let { log("Last time the app ended: $it") }
        CrashRecord.takeLast(app)?.let { rec -> rec.lines().forEach { log("  | $it") } }
        refreshSavedModels()
        prefs.getString("model", null)?.let { name ->
            val file = File(modelsDir, name)
            if (file.isFile) viewModelScope.launch(Dispatchers.IO) { openModelFile(file, quiet = true) }
        }
        viewModelScope.launch(Dispatchers.Default) { previewLoop() }
        viewModelScope.launch(Dispatchers.Default) { readLoop() }
        viewModelScope.launch(Dispatchers.Default) { healthLoop() }
        checkForUpdates(manual = false)
    }

    private fun Intent.usbDevice(): UsbDevice? =
        if (Build.VERSION.SDK_INT >= 33) getParcelableExtra(UsbManager.EXTRA_DEVICE, UsbDevice::class.java)
        else @Suppress("DEPRECATION") getParcelableExtra(UsbManager.EXTRA_DEVICE)

    private fun setConn(c: Conn, text: String) {
        conn = c
        connText = text
    }

    /** the USB bandwidth limit chosen: null = the camera's own setting, negative = off, else bytes per second */
    private fun usbLimit(): Long? = prefs.getInt("usb_limit_mbps", 0).let { mb ->
        when { mb > 0 -> mb * 1_000_000L; mb < 0 -> -1L; else -> null }
    }

    /**
     * Sets the camera's USB bandwidth limit in MB/s (0 = leave the camera's own, -1 = limit off) and
     * applies it now if the camera streams. For testing from a computer:
     * adb shell am start -n com.iknalos.spectrallive/.MainActivity --ei usb_limit_mbps 80
     */
    fun setUsbLimit(mbps: Int) {
        val mb = if (mbps < 0) -1 else mbps.coerceAtMost(1000)
        prefs.edit().putInt("usb_limit_mbps", mb).apply()
        log("USB bandwidth limit chosen: " + when { mb > 0 -> "$mb MB/s"; mb < 0 -> "off"; else -> "the camera's own" })
        val s = session ?: return
        s.usbLimitBps = usbLimit()
        if (!s.streaming || !requestedExposure.isFinite()) return
        viewModelScope.launch(cam) {
            try {
                val st = s.configure(requestedExposure, brain?.pkg?.blackLevel)
                withContext(Dispatchers.Main) { settings = st }
                log("Camera now: ${st.frameRate.ifEmpty { "?" }} pictures per second")
            } catch (e: Exception) {
                log("USB bandwidth limit not applied: ${e.message}")
            }
        }
    }

    /** From MainActivity: opened by plugging in the camera, or with a model (.zip) / picture (.tiff) from another app. */
    fun onIntent(intent: Intent?) {
        if (intent?.hasExtra("usb_limit_mbps") == true) setUsbLimit(intent.getIntExtra("usb_limit_mbps", 0))
        when (intent?.action) {
            UsbManager.ACTION_USB_DEVICE_ATTACHED -> intent.usbDevice()?.let { if (U3vUsb.isU3vCamera(it)) onAttached(it) }
            Intent.ACTION_VIEW, Intent.ACTION_SEND -> {
                val uri = intent.data ?: if (Build.VERSION.SDK_INT >= 33) intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
                else @Suppress("DEPRECATION") intent.getParcelableExtra(Intent.EXTRA_STREAM)
                if (uri == null) return
                val type = (intent.type ?: ctx.contentResolver.getType(uri) ?: "").lowercase()
                val name = (displayName(uri) ?: uri.lastPathSegment ?: "").lowercase()
                when {
                    type.contains("tif") || name.endsWith(".tif") || name.endsWith(".tiff") -> openPicture(uri)
                    else -> loadModel(uri)
                }
            }
        }
    }

    /** Looks for a USB3 Vision camera and connects (asks Android for access first if needed). */
    /** the app asked Android for access to the plugged-in camera: automatic scans do not ask again */
    private var permissionAsked = false
    /** the user pressed Disconnect: no automatic reconnect until the camera is plugged in again or they tap */
    private var userDisconnected = false
    /** a connect is running (main thread only) */
    private var connecting = false

    /** A camera was plugged in: a fresh start for asking and connecting. */
    private fun onAttached(d: UsbDevice) {
        permissionAsked = false
        userDisconnected = false
        scanForCamera(d, auto = true)
    }

    /** The screen came back: reconnect only if nothing stops it (never re-ask a refused permission). */
    fun onResumed() = scanForCamera(auto = true)

    /**
     * Looks for a USB3 Vision camera and connects (asks Android for access first if needed).
     * [auto] scans (screen resumed, camera plugged in) respect Disconnect and do not ask for access
     * twice; a tap ([auto] false) always tries.
     */
    fun scanForCamera(hint: UsbDevice? = null, auto: Boolean = false) {
        if (session != null || connecting || conn == Conn.OPENING) return
        if (!auto) { userDisconnected = false; permissionAsked = false }
        if (auto && userDisconnected) return
        val d = hint?.takeIf { U3vUsb.isU3vCamera(it) } ?: U3vUsb.cameras(usb).firstOrNull()
        if (d == null) {
            if (conn != Conn.ERROR) setConn(Conn.NONE, "No camera")
            return
        }
        if (usb.hasPermission(d)) { connect(d); return }
        if (auto && permissionAsked) {
            // the permission dialog closing resumes the screen: asking again here would bring it straight back
            if (conn != Conn.ERROR) setConn(Conn.NO_PERMISSION, "Allow access to the camera (tap to ask)")
            return
        }
        permissionAsked = true
        setConn(Conn.NO_PERMISSION, "Allow access to the camera")
        val pi = PendingIntent.getBroadcast(
            ctx, 0, Intent(permissionAction).setPackage(ctx.packageName),
            PendingIntent.FLAG_MUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        usb.requestPermission(d, pi)
    }

    private fun connect(d: UsbDevice) {
        // the permission answer and a resumed screen can both get here: one connect at a time
        if (session != null || connecting) return
        connecting = true
        device = d
        cameraName = U3vUsb.label(d)
        setConn(Conn.OPENING, "Reading the camera…")
        log("Connecting to ${U3vUsb.label(d)} (${d.deviceName})")
        viewModelScope.launch(cam) {
            var link: AndroidUsbLink? = null
            try {
                link = AndroidUsbLink(usb, d)
                val s = CameraSession(link, ::log)
                s.usbLimitBps = usbLimit()
                s.open()
                val range = try {
                    val n = listOf("ExposureTime", "ExposureTimeAbs").firstOrNull { s.nodes.has(it) }
                    if (n != null) s.nodes.floatMin(n) to s.nodes.floatMax(n) else null
                } catch (_: Exception) { null }
                val kept = withContext(Dispatchers.Main) {
                    connecting = false
                    // unplugged, or Disconnect pressed, while it was being read: do not bring it back
                    if (device?.deviceName != d.deviceName || session != null) false else {
                        session = s
                        usbSpeed = s.usbSpeed
                        exposureRange = range
                        s.info?.let { cameraName = listOf(it.manufacturer, it.model).filter { x -> x.isNotBlank() }.joinToString(" ").ifBlank { cameraName } }
                        setConn(Conn.NEEDS_EXPOSURE, "Enter the exposure")
                        exposureDialog = ExposureFor.CAMERA
                        true
                    }
                }
                if (!kept) {
                    log("Connection dropped: the camera went away while it was being read")
                    try { s.close() } catch (_: Exception) { }
                }
            } catch (e: Exception) {
                log("Connect failed: ${e.message}")
                try { link?.close() } catch (_: Exception) { }
                // "sending failed": the camera takes nothing at all, which only unplugging it fixes
                val stuck = (e.message ?: "").contains("sending failed")
                withContext(Dispatchers.Main) {
                    connecting = false
                    if (device?.deviceName == d.deviceName)
                        setConn(Conn.ERROR, if (stuck) NOT_ANSWERING else "Camera did not answer: ${e.message}. Tap to try again.")
                }
            }
        }
    }

    private fun onDetached(d: UsbDevice) {
        permissionAsked = false
        userDisconnected = false
        if (device?.deviceName != d.deviceName) return
        log("Camera unplugged")
        closeCamera()
        setConn(Conn.NONE, "Camera unplugged")
    }

    private fun closeCamera() {
        val s = session
        session = null
        device = null
        pausedInBackground = false
        capture = null
        if (exposureDialog == ExposureFor.CAMERA) exposureDialog = null
        preview = null
        fps = 0.0
        if (s != null) viewModelScope.launch(cam) { try { s.close() } catch (_: Exception) { } }
        refUi = refUi.copy(capturing = null, got = 0)
    }

    fun disconnect() {
        userDisconnected = true
        closeCamera()
        setConn(Conn.NONE, "Disconnected (unplug and plug in to connect again)")
    }

    // ------------------------------------------------------------------ background
    /** streaming was paused because the app went out of sight */
    private var pausedInBackground = false

    /**
     * The app went out of sight (another app, screen off). Without a foreground service Android may
     * freeze it, and a frozen reader lets the camera overflow; so the stream pauses cleanly and
     * comes back with the app.
     */
    fun onAppHidden() {
        val s = session ?: return
        if (!s.streaming) return
        pausedInBackground = true
        log("Paused while the app is out of sight")
        viewModelScope.launch(cam) { try { s.stop() } catch (e: Exception) { log("Pause: ${e.message}") } }
    }

    fun onAppShown() {
        if (!pausedInBackground) return
        pausedInBackground = false
        val s = session ?: return
        viewModelScope.launch(cam) {
            try {
                s.start()
                log("Resumed")
            } catch (e: Exception) {
                log("Resume failed: ${e.message}")
                withContext(Dispatchers.Main) {
                    if (session === s) {
                        closeCamera()
                        val stuck = (e.message ?: "").contains("sending failed")
                        setConn(Conn.ERROR, if (stuck) NOT_ANSWERING else "The camera would not start again: ${e.message}. Tap to try again.")
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------ exposure
    fun defaultExposure(): Double =
        prefs.getFloat("exposure_us", Float.NaN).toDouble().takeIf { it.isFinite() } ?: model?.exposureUs ?: 18000.0

    fun askExposure() {
        if (session != null) exposureDialog = ExposureFor.CAMERA
    }

    fun dismissExposure() {
        if (exposureDialog == ExposureFor.PICTURE) pendingPicture = null
        exposureDialog = null
    }

    /** Parses the user's text; returns an error to show, or null when it was applied. */
    fun submitExposure(text: String, gainText: String? = null): String? {
        val us = parseNumber(text) ?: return "Type the exposure in microseconds, e.g. 18000"
        if (exposureDialog == ExposureFor.PICTURE) {
            val g = if (gainText.isNullOrBlank()) model?.gainDb ?: 0.0 else parseNumber(gainText, allowNegative = true)
                ?: return "Type the gain in dB, e.g. 0"
            if (us <= 0) return "The exposure must be more than 0 µs"
            val p = pendingPicture ?: return null
            pendingPicture = null
            exposureDialog = null
            showPicture(LoadedPicture(p.name, p.pic, us, g))
            return null
        }
        val range = exposureRange
        if (range != null && (us < range.first - 1e-6 || us > range.second + 1e-6))
            return "This camera takes %,.0f to %,.0f µs".format(range.first, range.second)
        if (us <= 0 || us > 60_000_000) return "The exposure must be between 1 and 60,000,000 µs"
        prefs.edit().putFloat("exposure_us", us.toFloat()).apply()
        exposureDialog = null
        applyExposure(us)
        return null
    }

    private fun parseNumber(t: String, allowNegative: Boolean = false): Double? {
        val v = t.replace(",", "").replace("_", "").replace(" ", "").trim().toDoubleOrNull() ?: return null
        if (!v.isFinite() || (!allowNegative && v < 0)) return null
        return v
    }

    private fun applyExposure(us: Double) {
        val s = session ?: return
        requestedExposure = us
        val first = !s.streaming
        if (first) setConn(Conn.STARTING, "Starting the camera…")
        viewModelScope.launch(cam) {
            try {
                val st = if (first) {
                    val r = s.configure(us, brain?.pkg?.blackLevel)
                    s.start()
                    r
                } else s.setExposure(us)
                brain?.reader?.clear()
                withContext(Dispatchers.Main) {
                    settings = st
                    if (session === s) setConn(Conn.STREAMING, "Connected")
                    if (st.exposureUs.isFinite() && abs(st.exposureUs - us) > maxOf(1.0, us * 1e-3))
                        message = "The camera set %,.0f µs (asked for %,.0f µs)".format(st.exposureUs, us)
                    refreshRefUi()
                }
                if (st.problems.isNotEmpty()) log("Settings not applied: ${st.problems.joinToString("; ")}")
            } catch (e: Exception) {
                log("Start failed: ${e.message}")
                withContext(Dispatchers.Main) {
                    if (first) {
                        // close the half-started camera, so tapping the status connects again from scratch
                        if (session === s) closeCamera()
                        val stuck = (e.message ?: "").contains("sending failed")
                        setConn(Conn.ERROR, if (stuck) NOT_ANSWERING else "The camera would not start: ${e.message}. Tap to try again.")
                    } else message = "Exposure not changed: ${e.message}"
                }
            }
        }
    }

    // ------------------------------------------------------------------ loops
    private fun Frame.shot(): Shot {
        val e = if (exposureUs.isFinite() && exposureUs > 0) exposureUs else requestedExposure
        return Shot(pixels, width, height, e, gainDb, settling)
    }

    private val health = PhoneHealth(app)

    /** Every 30 s while the camera streams: how hard the phone works, and how the camera is doing. */
    private suspend fun healthLoop() {
        while (viewModelScope.isActive) {
            delay(30_000)
            try {
                val line = health.line()
                val s = session
                // the phone's line goes in as an argument: its own "%" signs are not format codes
                if (s != null && s.streaming)
                    log("Phone: %s | camera %.1f fps, %s, %d received, %d broken, %d restarts, %d skipped while unpacking | %s"
                        .format(line, s.fps, s.temperatureNow() ?: "temperature unknown", s.framesOk, s.framesBad,
                            s.restarts, s.dropped, s.streamHealth))
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                log("Phone health line failed: $e")
            }
        }
    }

    private suspend fun previewLoop() {
        var lastBlock = -1L
        var lastStatus = 0L
        while (viewModelScope.isActive) {
            val s = session
            val now = System.currentTimeMillis()
            if (s != null && now - lastStatus > 500) {
                lastStatus = now
                val f = s.fps
                val p = s.lastError
                val ok = s.framesOk
                val bad = s.framesBad
                withContext(Dispatchers.Main) {
                    fps = f; streamProblem = p; framesOk = ok; framesBad = bad
                }
            }
            if (picture != null || s == null || !s.streaming) { delay(150); continue }
            // show every picture the camera sends (14 a second): look for a new one often, never sleep
            // a fixed time after drawing one
            if (s.latestBlock == lastBlock) { delay(8); continue }
            val f = s.latest()
            if (f == null) { delay(20); continue }
            try {
                if (f.blockId != lastBlock) {
                    lastBlock = f.blockId
                    val img = makePreview(f.pixels, f.width, f.height)
                    withContext(Dispatchers.Main) { if (session === s && picture == null) preview = img }
                    previewErrors.ok()
                }
            } catch (e: Throwable) {
                if (e is CancellationException) throw e
                previewErrors.fail("Preview: $e")
            } finally {
                f.release()
            }
        }
    }

    /** Logs a failure that repeats once, with a count when it changes or stops, so the log keeps its history. */
    private inner class RepeatLog {
        private var last: String? = null
        private var repeats = 0
        fun fail(msg: String) {
            if (msg == last) { repeats++; return }
            flush(); log(msg); last = msg
        }
        fun ok() { flush(); last = null }
        private fun flush() { if (repeats > 0) log("  (the same $repeats more times)"); repeats = 0 }
    }
    private val previewErrors = RepeatLog()
    private val readErrors = RepeatLog()

    /** Why this picture cannot be read with model [p] (too small for its boxes), or null. */
    private fun sizeProblem(p: ModelPackage, shot: Shot): String? =
        if (shot.width < p.region.x1 || shot.height < p.region.y1 || shot.width < p.box.x1 || shot.height < p.box.y1)
            "The picture is ${shot.width}×${shot.height} pixels, but this model reads pixels up to " +
                "${maxOf(p.region.x1, p.box.x1)}×${maxOf(p.region.y1, p.box.y1)}. Use the full sensor."
        else null

    private fun makePreview(px: ShortArray, w: Int, h: Int): PreviewImage {
        val pkg = brain?.pkg
        val crop = if (wholeSensor || pkg == null || pkg.region.x1 > w || pkg.region.y1 > h) Box(0, h, 0, w) else pkg.region
        val cw = crop.x1 - crop.x0
        val step = maxOf(1, ceil(cw / 720.0).toInt())
        val d = Pictures.display(px, w, h, crop, step, pkg?.saturation ?: 4095)
        val bmp = Bitmap.createBitmap(d.argb, d.width, d.height, Bitmap.Config.ARGB_8888)
        val box = pkg?.box?.takeIf { it.x1 <= w && it.y1 <= h }?.let { Pictures.boxStats(px, w, h, it, pkg.saturation) }
        return PreviewImage(bmp.asImageBitmap(), d.crop, d.brightest, d.saturatedPixels, w, h, box?.first, box?.second)
    }

    private suspend fun readLoop() {
        var lastBlock = -1L
        var lastRead = 0L
        var lastNewFrame = System.currentTimeMillis()
        var stale = false
        while (viewModelScope.isActive) {
            val s = session
            val b = brain
            if (s == null || !s.streaming || b == null || picture != null) { delay(150); lastNewFrame = System.currentTimeMillis(); continue }
            val cap = capture
            val interval = (b.pkg.checks.intervalS * 1000).toLong().coerceIn(100, 10_000)
            val now = System.currentTimeMillis()
            if (s.latestBlock != lastBlock) lastNewFrame = now
            else if (!stale && now - lastNewFrame > 2 * interval + 1000) {
                // no new pictures: the last answer must not stay on screen as if it were current
                stale = true
                synchronized(brainLock) { if (brain === b) b.reader.clear() }
                withContext(Dispatchers.Main) {
                    if (brain === b && picture == null) reading = Reading(State.SETTLING, "No new pictures from the camera…")
                }
            }
            if (cap == null && now - lastRead < interval) { delay(30); continue }
            val f = s.latest()
            if (f == null || f.blockId == lastBlock) { f?.release(); delay(30); continue }
            lastBlock = f.blockId
            stale = false
            try {
                val shot = f.shot()
                val tooSmall = sizeProblem(b.pkg, shot)
                if (cap != null) {
                    if (tooSmall != null) {
                        withContext(Dispatchers.Main) { if (capture === cap) { cancelCapture(); alert = "Picture not taken" to tooSmall } }
                    } else feedCapture(cap, b, shot)
                } else {
                    lastRead = now
                    val r = if (tooSmall != null) Reading(State.ERROR, tooSmall) else readShot(b, shot)
                    withContext(Dispatchers.Main) { if (brain === b && picture == null) publish(r, b) }
                }
                readErrors.ok()
            } catch (e: Throwable) {
                if (e is CancellationException) throw e
                readErrors.fail("Reading failed: ${e.message ?: e.toString()}")
                withContext(Dispatchers.Main) { if (brain === b) reading = Reading(State.ERROR, "Reading failed: ${e.message}") }
            } finally {
                f.release()
            }
        }
    }

    private fun readShot(b: Brain, shot: Shot): Reading {
        sizeProblem(b.pkg, shot)?.let { return Reading(State.ERROR, it) }
        synchronized(brainLock) {
            if (brain !== b) return Reading(State.SETTLING, "Model changed…")
            return b.reader.read(shot)
        }
    }

    private fun publish(r: Reading, b: Brain) {
        reading = r
        recent.add(0, r)
        while (recent.size > 30) recent.removeAt(recent.size - 1)
        readingsLog.add(r, b.pkg::display)
        logCount = readingsLog.size
    }

    private suspend fun feedCapture(cap: RefCapture, b: Brain, shot: Shot) {
        val entry = synchronized(brainLock) { if (brain === b && capture === cap) cap.add(shot) else null }
        withContext(Dispatchers.Main) { if (capture === cap) refUi = refUi.copy(got = cap.got) }
        if (entry == null) return
        if (capture !== cap) return            // cancelled while the last frame was being added
        b.refs.add(entry)
        b.reader.clear()
        capture = null
        val what = if (cap.which == Which.DARK) "Dark" else b.pkg.referenceName.replaceFirstChar { it.uppercase() }
        log("$what picture taken at %,.0f µs (${cap.got} frames)${entry.warn?.let { ": $it" } ?: ""}".format(entry.exposureUs))
        withContext(Dispatchers.Main) {
            refreshRefUi()
            if (entry.warn != null) alert = "$what picture: please check" to entry.warn
            else message = "$what picture taken (${cap.got} frames averaged)"
        }
    }

    // ------------------------------------------------------------------ references
    fun startCapture(which: Which) {
        val b = brain ?: return
        if (session?.streaming != true) { message = "Connect the camera first"; return }
        capture = RefCapture(which, 10, b.pkg)
        refUi = refUi.copy(capturing = which, got = 0, need = 10)
    }

    fun cancelCapture() {
        capture = null
        refUi = refUi.copy(capturing = null, got = 0)
    }

    fun resetReferences() {
        val b = brain ?: return
        b.refs.reset()
        b.reader.clear()
        refreshRefUi()
        message = "Using the model's own training pictures again"
    }

    private fun refreshRefUi() {
        val b = brain ?: run { refUi = RefUi(); return }
        val e = if (requestedExposure.isFinite()) settings.exposureUs.takeIf { it.isFinite() } ?: requestedExposure else b.pkg.exposureUs
        val g = settings.gainDb.takeIf { it.isFinite() } ?: 0.0
        fun describe(w: Which): String {
            val (entry, other) = b.refs.pick(w, e, g) ?: return "none yet"
            return entry.from + (if (other) " · taken at %,.0f µs, gain %.1f dB".format(entry.exposureUs, entry.gainDb) else "")
        }
        refUi = refUi.copy(dark = describe(Which.DARK), ref = describe(Which.REF), capturing = capture?.which, got = capture?.got ?: 0)
    }

    // ------------------------------------------------------------------ models
    fun refreshSavedModels() {
        savedModels = modelsDir.listFiles { f -> f.isFile && f.name.endsWith(".zip", ignoreCase = true) }
            ?.sortedByDescending { it.lastModified() } ?: emptyList()
    }

    /** one model load at a time; a newer request makes older unfinished ones give up */
    private val modelMutex = Mutex()
    private val modelGen = AtomicLong(0)

    /** Model chosen with the system file picker: copied into the app, checked, then used. */
    fun loadModel(uri: Uri) {
        val gen = modelGen.incrementAndGet()
        viewModelScope.launch(Dispatchers.IO) {
            withContext(Dispatchers.Main) { modelBusy = "Loading the model…" }
            val name = displayName(uri)?.let(::safeName) ?: "model_${Storage.stamp()}.zip"
            val tmp = File(modelsDir, ".incoming_$gen")
            val target = File(modelsDir, if (name.endsWith(".zip", true)) name else "$name.zip")
            val previous = File(modelsDir, ".previous_$gen")
            try {
                ctx.contentResolver.openInputStream(uri)?.use { inp -> tmp.outputStream().use { inp.copyTo(it, 1 shl 16) } }
                    ?: throw IllegalStateException("cannot open the file")
                ModelPackage.read(tmp.inputStream().buffered(), name)   // refuse wrong files before keeping them
                // a saved package of the same name is kept aside until the new one has passed its checks
                val hadPrevious = target.exists() && target.renameTo(previous)
                if (target.exists()) target.delete()
                if (!tmp.renameTo(target)) { tmp.copyTo(target, overwrite = true); tmp.delete() }
                val ok = openModelFile(target, quiet = false, gen = gen)
                if (ok == false) {
                    // a package the phone cannot use (refused self-test, broken model.onnx) is not kept under Saved
                    target.delete()
                    if (hadPrevious) previous.renameTo(target)
                } else previous.delete()
            } catch (e: Throwable) {
                tmp.delete()
                if (previous.exists() && (!target.exists() || target.delete())) previous.renameTo(target)
                if (e is kotlinx.coroutines.CancellationException) throw e
                val why = if (e is OutOfMemoryError) "the file is too big for the phone's memory" else (e.message ?: e.toString())
                log("Model not loaded: $why")
                withContext(Dispatchers.Main) {
                    modelBusy = null
                    alert = "Model not loaded" to why
                }
            }
            withContext(Dispatchers.Main) { refreshSavedModels() }
        }
    }

    fun useSavedModel(file: File) {
        val gen = modelGen.incrementAndGet()
        viewModelScope.launch(Dispatchers.IO) { openModelFile(file, quiet = false, gen = gen) }
    }

    fun deleteSavedModel(file: File) {
        if (model?.fileName == file.name) { message = "This model is in use; load another one first"; return }
        file.delete()
        refreshSavedModels()
    }

    /** Opens, checks and uses a saved package. True if it is now the model, false if refused, null if overtaken. */
    private suspend fun openModelFile(file: File, quiet: Boolean, gen: Long = modelGen.get()): Boolean? = modelMutex.withLock {
        if (gen != modelGen.get()) return@withLock null      // a newer model was asked for meanwhile
        withContext(Dispatchers.Main) { modelBusy = "Checking ${file.name}…" }
        var engine: OnnxEngine? = null
        try {
            val pkg = file.inputStream().buffered().use { ModelPackage.read(it, file.name) }
            val eng = OnnxEngine(pkg)
            engine = eng
            val st = try { SelfTester.run(pkg, eng) } catch (e: Exception) { SelfTest(false, "The self-test could not run: ${e.message}") }
            // MODEL_FORMAT.md: a package whose self-test does not reproduce on the phone is refused,
            // since its readings would not be the PC's
            if (!st.passed) throw ModelException("Refused: ${st.text}")
            if (gen != modelGen.get()) { eng.close(); engine = null; withContext(Dispatchers.Main) { modelBusy = null }; return@withLock null }
            val refs = ReferenceStore(pkg)
            val b = Brain(pkg, eng, refs, LiveReader(pkg, eng, refs))
            val old: Brain?
            synchronized(brainLock) {
                old = brain
                brain = b
                capture = null
            }
            engine = null                       // owned by the brain now
            old?.engine?.close()
            file.setLastModified(System.currentTimeMillis())
            prefs.edit().putString("model", file.name).apply()
            log("Model ${pkg.name}: ${pkg.classes.size} classes, input ${pkg.inputKind.id}, ${pkg.nTiles} tiles. ${st.text}")
            withContext(Dispatchers.Main) {
                model = pkg
                selfTest = st
                reading = null
                recent.clear()
                readingsLog.clear()
                logCount = 0
                wholeSensor = false
                modelBusy = null
                refreshRefUi()
                refreshSavedModels()
                if (!quiet) message = "Model loaded: ${pkg.name}"
                picture?.let { showPicture(it) }
            }
            // a different black level (or none after one) needs the camera set up again
            val s = session
            if (pkg.blackLevel != old?.pkg?.blackLevel && s != null && s.streaming && requestedExposure.isFinite()) {
                withContext(cam) {
                    try {
                        val st2 = s.configure(requestedExposure, pkg.blackLevel)
                        withContext(Dispatchers.Main) { settings = st2 }
                    } catch (e: Exception) { log("Black level: ${e.message}") }
                }
            }
            true
        } catch (e: Throwable) {
            engine?.close()
            if (e is kotlinx.coroutines.CancellationException) throw e
            val why = if (e is OutOfMemoryError) "the file is too big for the phone's memory" else (e.message ?: e.toString())
            log("Model ${file.name} not opened: $why")
            withContext(Dispatchers.Main) {
                modelBusy = null
                if (!quiet) alert = "Model not loaded" to why
            }
            false
        }
    }

    private fun displayName(uri: Uri): String? = try {
        ctx.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }
    } catch (_: Exception) { uri.lastPathSegment }

    private fun safeName(n: String) = n.substringAfterLast('/').replace(Regex("[^A-Za-z0-9._ -]"), "_").take(120).ifBlank { "model.zip" }

    // ------------------------------------------------------------------ picture test mode
    fun openPicture(uri: Uri) {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val name = displayName(uri) ?: "picture.tiff"
                val size = try {
                    ctx.contentResolver.query(uri, arrayOf(OpenableColumns.SIZE), null, null, null)?.use { c ->
                        if (c.moveToFirst() && !c.isNull(0)) c.getLong(0) else -1L
                    } ?: -1L
                } catch (_: Exception) { -1L }
                if (size > 200L shl 20) throw IllegalStateException("the file is ${size shr 20} MB; pictures up to 200 MB can be opened")
                val bytes = ctx.contentResolver.openInputStream(uri)?.use { it.readBytes() } ?: throw IllegalStateException("cannot open the file")
                val pic = Pictures.readTiff(bytes)
                // pictures saved by this app carry their exposure and gain
                val meta = pic.description?.let { d -> try { JSONObject(d) } catch (_: Exception) { null } }
                val e = meta?.optDouble("exposure_us", Double.NaN)?.takeIf { it.isFinite() && it > 0 }
                val g = meta?.optDouble("gain_db", Double.NaN)?.takeIf { it.isFinite() }
                log("Picture $name: ${pic.width}×${pic.height}, ${pic.note}" + (e?.let { ", exposure %,.0f µs".format(it) } ?: ""))
                withContext(Dispatchers.Main) {
                    if (e != null) showPicture(LoadedPicture(name, pic, e, g ?: 0.0))
                    else {
                        pendingPicture = LoadedPicture(name, pic, null, null)
                        exposureDialog = ExposureFor.PICTURE
                    }
                }
            } catch (e: Throwable) {
                if (e is kotlinx.coroutines.CancellationException) throw e
                val why = if (e is OutOfMemoryError) "the picture is too big for the phone's memory" else (e.message ?: e.toString())
                withContext(Dispatchers.Main) { alert = "Picture not opened" to why }
            }
        }
    }

    private val pictureGen = AtomicLong(0)

    private fun showPicture(p: LoadedPicture) {
        picture = p
        val gen = pictureGen.incrementAndGet()
        viewModelScope.launch(Dispatchers.Default) {
            val img = try { makePreview(p.pic.px, p.pic.width, p.pic.height) } catch (e: Exception) { null }
            val b = brain
            val r = if (b == null) null else try {
                val fresh = LiveReader(b.pkg, b.engine, b.refs)   // one picture: no history, no lock
                val shot = Shot(p.pic.px, p.pic.width, p.pic.height, p.exposureUs ?: b.pkg.exposureUs, p.gainDb ?: b.pkg.gainDb)
                val raw = if (shot.width < b.pkg.region.x1 || shot.height < b.pkg.region.y1) readShot(b, shot)
                else synchronized(brainLock) { if (brain === b) fresh.read(shot) else Reading(State.SETTLING, "Model changed…") }
                if (raw.state == State.READING || raw.state == State.IDENTIFIED)
                    raw.copy(state = State.IDENTIFIED, text = "One picture: the model's answer for it (no readings to agree with).")
                else raw
            } catch (e: Exception) { Reading(State.ERROR, "Reading failed: ${e.message}") }
            withContext(Dispatchers.Main) {
                // only the newest request shows (whole-sensor toggles and model changes can overtake)
                if (picture === p && gen == pictureGen.get()) {
                    preview = img
                    reading = r
                }
            }
        }
    }

    fun closePicture() {
        picture = null
        preview = null
        reading = recent.firstOrNull()
    }

    fun setWholeSensorView(v: Boolean) {
        wholeSensor = v
        picture?.let { showPicture(it) }
    }

    // ------------------------------------------------------------------ saving
    fun savePicture() {
        val s = session
        if (s == null || !s.streaming) { message = "Connect the camera first"; return }
        val f = s.latest() ?: run { message = "No picture from the camera yet"; return }
        val r = reading
        val pkg = brain?.pkg
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val meta = JSONObject().apply {
                    put("app", "Spectral Live ${BuildConfig.VERSION_NAME}")
                    put("time", SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssXXX", Locale.US).format(Date(f.timeMs)))
                    put("camera", cameraName ?: "")
                    s.info?.let { put("serial", it.serial) }
                    put("exposure_us", f.shot().exposureUs)
                    put("gain_db", f.gainDb)
                    put("pixel_format", f.pixelFormat)
                    put("saved_as", "16-bit, 12-bit counts x16 (pylon style)")
                    put("binning", "H ${settings.binningH}; V ${settings.binningV}")
                    if (pkg != null) put("model", pkg.name)
                    if (r != null && r.top != null && pkg != null) {
                        put("answer", pkg.display(r.top))
                        r.confidence?.let { put("confidence", it) }
                        put("state", r.state.name.lowercase())
                    }
                }
                val name = "SL_${Storage.stamp(f.timeMs)}_${"%.0f".format(Locale.US, f.shot().exposureUs)}us.tiff"
                val saved = Storage.savePicture(ctx, name, "image/tiff") { out ->
                    Pictures.writeTiff16(out, f.pixels, f.width, f.height, meta.toString())
                }
                log("Saved ${saved.where}")
                withContext(Dispatchers.Main) { message = "Saved ${saved.where}" }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) { alert = "Picture not saved" to (e.message ?: e.toString()) }
            } finally {
                f.release()
            }
        }
    }

    fun saveReadings() {
        if (readingsLog.size == 0) { message = "No readings yet"; return }
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val saved = Storage.saveDocument(ctx, "readings_${Storage.stamp()}.csv", "text/csv") { readingsLog.write(it) }
                withContext(Dispatchers.Main) { message = "Saved ${saved.where}" }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) { alert = "Readings not saved" to (e.message ?: e.toString()) }
            }
        }
    }

    /** Everything needed to fix a problem with a camera the app was never tried on. */
    fun diagnosticsText(cameraSettings: String? = null): String = buildString {
        appendLine("Spectral Live build ${BuildConfig.VERSION_CODE} (${BuildConfig.VERSION_NAME})")
        appendLine("Phone: ${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}")
        try { appendLine("Phone now: ${health.line()}") } catch (_: Throwable) { }
        appendLine("Connection: $conn — $connText")
        val s = session
        if (s != null) {
            appendLine("USB: ${s.usbSpeed ?: "?"}; bandwidth limit chosen: ${usbLimit()?.let { if (it < 0) "off" else "${it / 1_000_000} MB/s" } ?: "the camera's own"}")
            s.info?.let { i ->
                appendLine("Camera: ${i.manufacturer} ${i.model}${if (i.family.isNotEmpty()) " (${i.family})" else ""}, serial ${i.serial}, version ${i.deviceVersion}")
                appendLine("GenCP ${i.genCpVersion}, U3V ${i.u3vVersion}, max command ${i.maxCommandBytes} B, max reply ${i.maxAckBytes} B, stream channels ${i.streamChannels}, capability 0x%X".format(i.capability))
                appendLine("Camera description: ${i.xmlFile} (${i.xmlBytes} bytes)")
            }
            appendLine("Frames received ${s.framesOk}, broken ${s.framesBad}, skipped while unpacking ${s.dropped}, could not unpack ${s.unpackErrors}, ${"%.1f".format(s.fps)} fps")
            if (s.readPlan.isNotEmpty()) appendLine("USB reads waiting: ${s.readPlan}")
            val ago = if (s.lastFrameAt == 0L) "never" else "%.1f s ago".format((System.currentTimeMillis() - s.lastFrameAt) / 1000.0)
            appendLine("Last picture $ago; stream restarts ${s.restarts}; reader ${s.readerState}")
            appendLine("Image pipe: ${s.streamHealth}")
            s.lastError?.let { appendLine("Shown problem: $it") }
            s.lastStreamProblem?.let { appendLine("Last stream problem: $it") }
            appendLine("Control transactions ${s.device.transactions}, retries ${s.device.retries}")
            appendLine()
            appendLine("Settings read back from the camera:")
            append(cameraSettings ?: "  (not read)\n")
            if (settings.problems.isNotEmpty()) {
                appendLine("Not applied:")
                settings.problems.forEach { appendLine("  $it") }
            }
        } else {
            val all = usb.deviceList.values
            appendLine("USB devices: " + if (all.isEmpty()) "none" else all.joinToString { "${U3vUsb.label(it)} [${"%04x:%04x".format(it.vendorId, it.productId)}, class ${it.deviceClass}, ${it.interfaceCount} interfaces]" })
        }
        brain?.pkg?.let { p ->
            appendLine()
            appendLine("Model: ${p.name} (${p.fileName}), ${p.classes.joinToString { c -> p.display(c) }}, input ${p.inputKind.id}, ${p.estimatorName}")
            selfTest?.let { appendLine("Self-test: ${it.text}") }
        }
        appendLine()
        appendLine("Log:")
        append(logText())
    }

    /**
     * The camera's settings for Diagnostics, read on the camera thread with a time limit: a camera
     * that stopped answering (or a camera thread that is busy) must never hold Diagnostics up.
     */
    private val settingsReadBusy = java.util.concurrent.atomic.AtomicBoolean(false)

    private suspend fun readCameraSettings(): String? {
        val s = session ?: return null
        if (s.cameraNotAnswering) return "  (not read: the camera stopped answering)\n"
        // one read at a time: Refresh and Save must not pile reads up on the camera thread
        if (!settingsReadBusy.compareAndSet(false, true)) return "  (not read: an earlier read is still waiting for the camera)\n"
        val until = System.currentTimeMillis() + 3500
        val job = CoroutineScope(cam).async {
            try {
                buildString {
                    try { s.describeAll(until).forEach { (k, v) -> appendLine("  $k = $v") } } catch (e: Exception) { appendLine("  (could not read: ${e.message})") }
                }
            } finally { settingsReadBusy.set(false) }
        }
        return withTimeoutOrNull(4000) { job.await() } ?: "  (not read: the camera did not answer within 4 s)\n"
    }

    suspend fun loadDiagnostics(): String = diagnosticsText(readCameraSettings())

    fun saveDiagnostics() {
        val s = session
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val stamp = Storage.stamp()
                val text = diagnosticsText(readCameraSettings())
                val where = ArrayList<String>()
                where += Storage.saveDocument(ctx, "spectral_live_diagnostics_$stamp.txt", "text/plain") { it.write(text.toByteArray()) }.where
                if (s != null && s.info != null) {
                    val xml = s.xml
                    where += Storage.saveDocument(ctx, "camera_description_$stamp.xml", "text/xml") { it.write(xml) }.where
                }
                withContext(Dispatchers.Main) { message = "Saved " + where.joinToString(" and ") }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) { alert = "Diagnostics not saved" to (e.message ?: e.toString()) }
            }
        }
    }

    // ------------------------------------------------------------------ updates
    fun checkForUpdates(manual: Boolean) {
        if (update is UpdateState.Checking || update is UpdateState.Downloading) return
        update = UpdateState.Checking
        viewModelScope.launch(Dispatchers.IO) {
            val next = try {
                val c = Updater.check()
                val info = c.info
                when {
                    info == null -> UpdateState.UpToDate
                    info.build > Updater.installedBuild(ctx) -> UpdateState.Available(info)
                    else -> UpdateState.UpToDate
                }
            } catch (e: Exception) {
                if (manual) UpdateState.Failed("Could not check for updates: ${e.message}") else UpdateState.Idle
            }
            withContext(Dispatchers.Main) {
                update = next
                if (manual && next is UpdateState.UpToDate) message = "This is the newest build (${BuildConfig.VERSION_CODE})"
            }
        }
    }

    fun downloadUpdate() {
        val info = (update as? UpdateState.Available)?.info ?: return
        update = UpdateState.Downloading(info, 0f)
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val apk = Updater.download(ctx, info) { p -> viewModelScope.launch(Dispatchers.Main) { if (update is UpdateState.Downloading) update = UpdateState.Downloading(info, p) } }
                withContext(Dispatchers.Main) { update = UpdateState.Ready(info, apk); installUpdate() }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) { update = UpdateState.Failed(e.message ?: "Download failed") }
            }
        }
    }

    fun installUpdate() {
        val r = update as? UpdateState.Ready ?: return
        if (!Updater.canInstall(ctx)) {
            Updater.openInstallPermission(ctx)
            message = "Allow installs from Spectral Live, then tap Install again"
            return
        }
        Updater.install(ctx, r.apk)
    }

    fun dismissUpdate() { update = UpdateState.Idle }

    // ------------------------------------------------------------------
    val inputNeedsReference: Boolean get() = model?.inputKind == InputKind.RATIO_REF

    override fun onCleared() {
        try { ctx.unregisterReceiver(usbReceiver) } catch (_: Exception) { }
        val s = session
        session = null
        // closing waits for threads and talks to the camera: never on the main thread
        if (s != null) Thread({ try { s.close() } catch (_: Exception) { } }, "camera-close").start()
        synchronized(brainLock) { brain?.engine?.close(); brain = null }
        camExec.shutdown()
    }
}

