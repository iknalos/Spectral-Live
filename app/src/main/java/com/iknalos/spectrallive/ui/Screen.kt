@file:OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)

package com.iknalos.spectrallive.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.MoreVert
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import com.iknalos.spectrallive.AppModel
import com.iknalos.spectrallive.BuildConfig
import com.iknalos.spectrallive.Conn
import com.iknalos.spectrallive.ExposureFor
import com.iknalos.spectrallive.UpdateState
import com.iknalos.spectrallive.camera.CameraSession
import com.iknalos.spectrallive.model.ModelPackage
import com.iknalos.spectrallive.spectral.InputKind
import com.iknalos.spectrallive.spectral.Reading
import com.iknalos.spectrallive.spectral.State
import com.iknalos.spectrallive.spectral.Which
import com.iknalos.spectrallive.spectral.distText
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs

// ---------------------------------------------------------------------- formatting

private fun us(v: Double) = if (v.isFinite()) "%,.0f µs".format(v) else "–"
private fun pct(v: Double) = "%.1f %%".format(v * 100)
private fun plainNumber(v: Double) = if (v == Math.floor(v) && abs(v) < 1e12) "%.0f".format(Locale.US, v) else "%s".format(Locale.US, v)
private fun gainText(db: Double): String = when {
    db.isNaN() -> "–"
    abs(db) < 0.005 -> "×1 (0 dB)"
    else -> "×%.3f (%.2f dB)".format(CameraSession.gainFactor(db), db)
}
private val hms = SimpleDateFormat("HH:mm:ss", Locale.US)

private fun inputText(k: InputKind) = when (k) {
    InputKind.RAW -> "raw counts (scaled to the training exposure and gain)"
    InputKind.RATIO_REF -> "ratio to the reference picture"
    InputKind.BG_SHAPE -> "box ÷ the background beside the glass (shape)"
}

// ---------------------------------------------------------------------- app

@Composable
fun SpectralApp(vm: AppModel) {
    val snack = remember { SnackbarHostState() }
    LaunchedEffect(vm.message) {
        val m = vm.message ?: return@LaunchedEffect
        snack.showSnackbar(m)
        vm.message = null
    }
    val pickModel = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { it?.let(vm::loadModel) }
    val pickPicture = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { it?.let(vm::openPicture) }
    var showDiag by remember { mutableStateOf(false) }
    var showAbout by remember { mutableStateOf(false) }
    var showModels by remember { mutableStateOf(false) }
    var confirmCapture by remember { mutableStateOf<Which?>(null) }
    val loadModel = { pickModel.launch(arrayOf("*/*")) }
    val openPicture = { pickPicture.launch(arrayOf("image/tiff", "image/*", "application/octet-stream")) }

    Scaffold(
        containerColor = Palette.bg,
        topBar = {
            TopBar(vm, onLoadModel = loadModel, onPicture = openPicture, onDiag = { showDiag = true }, onAbout = { showAbout = true })
        },
        snackbarHost = { SnackbarHost(snack) },
    ) { pad ->
        BoxWithConstraints(Modifier.padding(pad).fillMaxSize()) {
            val wide = maxWidth > 760.dp
            if (wide) {
                Row(Modifier.fillMaxSize().padding(horizontal = 12.dp), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    Column(Modifier.weight(1.1f).fillMaxSize().verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Spacer(Modifier.height(0.dp))
                        UpdateBanner(vm)
                        PreviewCard(vm, openPicture)
                        CameraCard(vm)
                        Spacer(Modifier.height(12.dp))
                    }
                    Column(Modifier.weight(1f).fillMaxSize().verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Spacer(Modifier.height(0.dp))
                        AnswerCard(vm, loadModel)
                        ReferencesCard(vm) { confirmCapture = it }
                        ModelCard(vm, loadModel) { showModels = true }
                        ReadingsCard(vm)
                        Spacer(Modifier.height(12.dp))
                    }
                }
            } else {
                Column(
                    Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 12.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Spacer(Modifier.height(0.dp))
                    UpdateBanner(vm)
                    PreviewCard(vm, openPicture)
                    AnswerCard(vm, loadModel)
                    CameraCard(vm)
                    ReferencesCard(vm) { confirmCapture = it }
                    ModelCard(vm, loadModel) { showModels = true }
                    ReadingsCard(vm)
                    Spacer(Modifier.height(16.dp))
                }
            }
        }
    }

    vm.exposureDialog?.let { ExposureDialog(vm, it) }
    confirmCapture?.let { which -> CaptureDialog(vm, which, onDone = { confirmCapture = null }) }
    vm.alert?.let { (title, text) ->
        AlertDialog(
            onDismissRequest = { vm.alert = null },
            title = { Text(title) },
            text = { Text(text) },
            confirmButton = { TextButton(onClick = { vm.alert = null }) { Text("OK") } },
        )
    }
    if (showDiag) DiagnosticsDialog(vm) { showDiag = false }
    if (showAbout) AboutDialog(vm) { showAbout = false }
    if (showModels) SavedModelsDialog(vm, loadModel) { showModels = false }
}

// ---------------------------------------------------------------------- top bar + status

@Composable
private fun TopBar(vm: AppModel, onLoadModel: () -> Unit, onPicture: () -> Unit, onDiag: () -> Unit, onAbout: () -> Unit) {
    var menu by remember { mutableStateOf(false) }
    TopAppBar(
        colors = TopAppBarDefaults.topAppBarColors(containerColor = Palette.bg),
        title = {
            Column {
                Text("Spectral Live", fontWeight = FontWeight.SemiBold, fontSize = 20.sp)
                Text(
                    vm.model?.name ?: "No model loaded",
                    color = Palette.muted, fontSize = 12.sp, maxLines = 1, overflow = TextOverflow.Ellipsis,
                )
            }
        },
        actions = {
            StatusChip(vm)
            Box {
                IconButton(onClick = { menu = true }) { Icon(Icons.Filled.MoreVert, "Menu") }
                DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                    DropdownMenuItem(text = { Text("Load model…") }, onClick = { menu = false; onLoadModel() })
                    DropdownMenuItem(text = { Text("Test a saved picture…") }, onClick = { menu = false; onPicture() })
                    DropdownMenuItem(text = { Text("Diagnostics") }, onClick = { menu = false; onDiag() })
                    DropdownMenuItem(text = { Text("Check for updates") }, onClick = { menu = false; vm.checkForUpdates(manual = true) })
                    DropdownMenuItem(text = { Text("About") }, onClick = { menu = false; onAbout() })
                }
            }
        },
    )
}

@Composable
private fun StatusChip(vm: AppModel) {
    val streaming = vm.conn == Conn.STREAMING
    val color = when {
        streaming && vm.streamProblem == null -> Palette.green
        streaming -> Palette.amber
        vm.conn == Conn.ERROR -> Palette.red
        vm.conn == Conn.NONE -> Palette.grey
        else -> Palette.amber
    }
    val label = when {
        streaming && vm.streamProblem == null -> "%.1f fps".format(vm.fps)
        streaming -> "No pictures"
        vm.conn == Conn.NONE -> "No camera"
        vm.conn == Conn.ERROR -> "Error"
        vm.conn == Conn.NO_PERMISSION -> "Allow"
        vm.conn == Conn.NEEDS_EXPOSURE -> "Exposure?"
        else -> "Connecting"
    }
    Surface(
        shape = RoundedCornerShape(50),
        color = color.copy(alpha = 0.16f),
        modifier = Modifier
            .border(1.dp, color.copy(alpha = 0.55f), RoundedCornerShape(50))
            .clip(RoundedCornerShape(50))
            .clickable {
                when (vm.conn) {
                    Conn.NONE, Conn.ERROR, Conn.NO_PERMISSION -> vm.scanForCamera()
                    Conn.NEEDS_EXPOSURE, Conn.STREAMING -> vm.askExposure()
                    else -> {}
                }
            },
    ) {
        Row(Modifier.padding(horizontal = 10.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
            Icon(CameraIcon, contentDescription = "Camera ${vm.connText}", tint = color, modifier = Modifier.size(18.dp))
            Spacer(Modifier.width(6.dp))
            Box(Modifier.size(8.dp).clip(CircleShape).background(color))
            Spacer(Modifier.width(6.dp))
            Text(label, color = Palette.text, fontSize = 13.sp, fontWeight = FontWeight.Medium)
        }
    }
}

@Composable
private fun UpdateBanner(vm: AppModel) {
    val u = vm.update
    val (text, action, onAction) = when (u) {
        is UpdateState.Available -> Triple("Build ${u.info.build} is available (you have ${BuildConfig.VERSION_CODE}).", "Update", vm::downloadUpdate)
        is UpdateState.Downloading -> Triple("Downloading build ${u.info.build}…", null, null)
        is UpdateState.Ready -> Triple("Build ${u.info.build} downloaded.", "Install", vm::installUpdate)
        is UpdateState.Failed -> Triple(u.message, "OK", vm::dismissUpdate)
        else -> return
    }
    SectionCard {
        Text(text, color = Palette.text)
        if (u is UpdateState.Downloading) {
            Spacer(Modifier.height(8.dp))
            if (u.progress >= 0) LinearProgressIndicator(progress = { u.progress }, modifier = Modifier.fillMaxWidth())
            else LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
        }
        if (action != null && onAction != null) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
                if (u is UpdateState.Available) TextButton(onClick = vm::dismissUpdate) { Text("Later") }
                Button(onClick = { onAction() }) { Text(action) }
            }
        }
    }
}

// ---------------------------------------------------------------------- live picture

@Composable
private fun PreviewCard(vm: AppModel, openPicture: () -> Unit) {
    SectionCard(padding = 0.dp) {
        val pic = vm.picture
        if (pic != null) {
            Row(
                Modifier.fillMaxWidth().background(Palette.cardHigh).padding(horizontal = 12.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(Modifier.weight(1f)) {
                    Text("Testing a saved picture", fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
                    Text(
                        "${pic.name} · ${us(pic.exposureUs ?: Double.NaN)} · gain ${gainText(pic.gainDb ?: Double.NaN)}",
                        color = Palette.muted, fontSize = 12.sp, maxLines = 1, overflow = TextOverflow.Ellipsis,
                    )
                }
                TextButton(onClick = vm::closePicture) { Text("Back to live") }
            }
        }
        val p = vm.preview
        if (p != null) {
            val model = vm.model
            val r = vm.reading
            Box(Modifier.fillMaxWidth().aspectRatio(p.bitmap.width.toFloat() / p.bitmap.height)) {
                Image(
                    p.bitmap, contentDescription = "Live picture", modifier = Modifier.fillMaxSize(),
                    contentScale = ContentScale.FillBounds, filterQuality = FilterQuality.Low,
                )
                if (model != null) Canvas(Modifier.fillMaxSize()) {
                    val cw = (p.crop.x1 - p.crop.x0).toFloat()
                    val ch = (p.crop.y1 - p.crop.y0).toFloat()
                    val sx = size.width / cw
                    val sy = size.height / ch
                    fun rect(y0: Int, y1: Int, x0: Int, x1: Int, c: Color, dashed: Boolean) {
                        drawRect(
                            c, topLeft = Offset((x0 - p.crop.x0) * sx, (y0 - p.crop.y0) * sy),
                            size = Size((x1 - x0) * sx, (y1 - y0) * sy),
                            style = Stroke(width = 2.dp.toPx(), pathEffect = if (dashed) PathEffect.dashPathEffect(floatArrayOf(14f, 10f)) else null),
                        )
                    }
                    model.bg?.let { rect(it.y0, it.y1, it.x0, it.x1, Palette.amber, true) }
                    rect(model.box.y0, model.box.y1, model.box.x0, model.box.x1, Palette.cyan, false)
                    val sY = r?.surfaceY
                    val ms = model.checks.minStep
                    val surfX = model.surfX
                    if (sY != null && sY > 0 && surfX != null && (ms == null || (r.surfaceStep ?: 0.0) >= ms)) {
                        val y = (sY - p.crop.y0) * sy
                        drawLine(
                            Palette.green, Offset((surfX[0] - p.crop.x0) * sx, y), Offset((surfX[1] - p.crop.x0) * sx, y),
                            strokeWidth = 2.dp.toPx(), pathEffect = PathEffect.dashPathEffect(floatArrayOf(6f, 6f)),
                        )
                    }
                }
            }
            Column(Modifier.padding(horizontal = 12.dp, vertical = 8.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    FilterChip(selected = !vm.wholeSensor, onClick = { vm.setWholeSensorView(false) }, enabled = model != null,
                        label = { Text("Model area") })
                    FilterChip(selected = vm.wholeSensor || model == null, onClick = { vm.setWholeSensorView(true) },
                        label = { Text("Whole sensor") })
                }
                val full = model?.saturation ?: 4095
                val bs = p.boxSaturated
                if (bs != null && p.boxBrightest != null) {
                    // what exposure must get right: the model's box (glass reflections elsewhere don't matter)
                    // each saturated pixel costs its tile; a few are skipped like on the PC, many mean too much light
                    val many = model != null && bs > model.nTiles / 20
                    Text(
                        "This picture, model box: brightest %,d of %,d · ".format(p.boxBrightest, full) + when {
                            bs == 0 -> "no saturated pixels"
                            many -> "%,d saturated pixels: lower the exposure".format(bs)
                            else -> "%,d saturated pixels (their tiles are skipped)".format(bs)
                        },
                        color = when { bs == 0 -> Palette.text; many -> Palette.red; else -> Palette.amber }, fontSize = 13.sp,
                    )
                    val rest = p.saturatedPixels
                    if (rest > 0) Text("This picture, shown area: %,d saturated pixels (reflections outside the box are fine)".format(rest),
                        color = Palette.muted, fontSize = 12.sp)
                } else {
                    val sat = p.saturatedPixels
                    Text(
                        "This picture: brightest %,d of %,d · ".format(p.brightest, full) + if (sat == 0) "no saturated pixels" else "%,d saturated pixels".format(sat),
                        color = if (sat > 0) Palette.amber else Palette.muted, fontSize = 13.sp,
                    )
                }
                if (model != null) Text(
                    "Cyan: the model's box · amber dashes: background beside the glass · green dashes: glass edge",
                    color = Palette.muted, fontSize = 12.sp,
                )
            }
        } else {
            Placeholder(vm, openPicture)
        }
    }
}

@Composable
private fun Placeholder(vm: AppModel, openPicture: () -> Unit) {
    Column(
        Modifier.fillMaxWidth().heightIn(min = 220.dp).padding(20.dp),
        horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.Center,
    ) {
        val busy = vm.conn == Conn.OPENING || vm.conn == Conn.STARTING || (vm.conn == Conn.STREAMING && vm.picture == null)
        if (busy) CircularProgressIndicator(Modifier.size(40.dp))
        else Icon(CameraIcon, null, tint = if (vm.conn == Conn.ERROR) Palette.red else Palette.grey, modifier = Modifier.size(56.dp))
        Spacer(Modifier.height(12.dp))
        val text = when (vm.conn) {
            Conn.NONE -> "Plug the camera into the phone's USB-C port with the USB 3 cable."
            Conn.NO_PERMISSION -> "Allow Spectral Live to use the camera when Android asks."
            Conn.OPENING -> "Reading the camera's description…"
            Conn.NEEDS_EXPOSURE -> "Enter the exposure to start the camera."
            Conn.STARTING -> "Starting the camera…"
            Conn.STREAMING -> vm.streamProblem ?: "Waiting for the first picture…"
            Conn.ERROR -> vm.connText
        }
        Text(text, color = Palette.text, fontSize = 15.sp)
        Spacer(Modifier.height(12.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            when (vm.conn) {
                Conn.NONE, Conn.ERROR, Conn.NO_PERMISSION -> FilledTonalButton(onClick = { vm.scanForCamera() }) { Text("Connect") }
                Conn.NEEDS_EXPOSURE -> Button(onClick = vm::askExposure) { Text("Enter exposure") }
                else -> {}
            }
            if (vm.conn != Conn.STREAMING) OutlinedButton(onClick = openPicture) { Text("Test a saved picture") }
        }
    }
}

// ---------------------------------------------------------------------- answer

private fun look(r: Reading, m: ModelPackage): Pair<String, Color> {
    val top = r.top?.let(m::display)
    return when (r.state) {
        State.IDENTIFIED -> (top ?: "–") to Palette.green
        State.READING -> "Reading…" to Palette.blue
        State.SETTLING -> "Settling…" to Palette.muted
        State.DARK -> "Too dark" to Palette.red
        State.NO_GLASS -> "No glass" to Palette.red
        State.SATURATED -> "Saturated" to Palette.red
        State.NO_REFERENCE -> "References needed" to Palette.amber
        State.UNCHECKED -> "${top ?: "–"} (not checked)" to Palette.amber
        State.REFERENCE_SAMPLE -> "${m.referenceName.replaceFirstChar { it.uppercase() }} glass" to Palette.blue
        State.CONFLICT -> "Model and curve disagree" to Palette.amber
        State.NEW_BACKGROUND -> "Likely ${top ?: "–"}" to Palette.amber
        State.UNLIKE -> "Not a trained sample" to Palette.amber
        State.ERROR -> "Problem" to Palette.red
    }
}

@Composable
private fun AnswerCard(vm: AppModel, loadModel: () -> Unit) {
    val m = vm.model
    SectionCard {
        if (vm.modelBusy != null) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                CircularProgressIndicator(Modifier.size(22.dp), strokeWidth = 2.dp)
                Spacer(Modifier.width(10.dp))
                Text(vm.modelBusy ?: "")
            }
            return@SectionCard
        }
        if (m == null) {
            CardTitle("Answer")
            Text("No model loaded. Load a model package (.zip) exported on the PC with tools/export_model.py.", color = Palette.text)
            Spacer(Modifier.height(10.dp))
            Button(onClick = loadModel) { Text("Load model") }
            return@SectionCard
        }
        val r = vm.reading
        if (r == null) {
            CardTitle("Answer")
            Text(
                if (vm.conn == Conn.STREAMING || vm.picture != null) "Reading…" else "Connect the camera to start reading.",
                color = Palette.muted,
            )
            return@SectionCard
        }
        val (title, color) = look(r, m)
        Row(verticalAlignment = Alignment.CenterVertically) {
            if (r.state == State.IDENTIFIED) Icon(Icons.Filled.CheckCircle, null, tint = color, modifier = Modifier.size(30.dp))
            else if (color == Palette.amber || color == Palette.red) Icon(Icons.Filled.Warning, null, tint = color, modifier = Modifier.size(28.dp))
            if (color != Palette.blue && color != Palette.muted) Spacer(Modifier.width(10.dp))
            Text(title, color = color, fontSize = 30.sp, fontWeight = FontWeight.Bold, lineHeight = 34.sp)
        }
        if (r.state == State.READING && r.top != null) Text("Likely answer: ${m.display(r.top)}", color = Palette.text, fontSize = 16.sp)
        Spacer(Modifier.height(4.dp))
        Text(r.text, color = Palette.muted, fontSize = 14.sp)

        r.confidence?.let { c ->
            Spacer(Modifier.height(12.dp))
            Row(verticalAlignment = Alignment.Bottom) {
                Text(pct(c), fontSize = 26.sp, fontWeight = FontWeight.SemiBold, color = Palette.text)
                Spacer(Modifier.width(8.dp))
                Text("confidence (probability for the answer)", color = Palette.muted, fontSize = 13.sp, modifier = Modifier.padding(bottom = 4.dp))
            }
            if (r.agreeNeed > 0 && vm.picture == null) Text("${r.agree} of ${r.agreeNeed} readings in a row agree", color = Palette.muted, fontSize = 13.sp)
        }
        if (r.probs.isNotEmpty()) {
            Spacer(Modifier.height(10.dp))
            Text("Confidence per answer", color = Palette.muted, fontSize = 12.sp)
            r.classes.indices.sortedByDescending { r.probs[it] }.forEach { i ->
                ProbBar(m.display(r.classes[i]), r.probs[i], if (r.classes[i] == r.top) color.takeIf { it != Palette.muted } ?: Palette.blue else Palette.grey)
            }
        }
        if (r.warnings.isNotEmpty()) {
            Spacer(Modifier.height(8.dp))
            r.warnings.forEach { Text("• $it", color = Palette.amber, fontSize = 13.sp) }
        }
        var details by remember { mutableStateOf(false) }
        TextButton(onClick = { details = !details }, contentPadding = ButtonDefaults.TextButtonContentPadding) {
            Text(if (details) "Hide details" else "Details")
        }
        if (details) ReadingDetails(r, m)
    }
}

@Composable
private fun ProbBar(name: String, p: Double, color: Color) {
    Row(Modifier.fillMaxWidth().padding(vertical = 3.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(name, Modifier.width(110.dp), maxLines = 1, overflow = TextOverflow.Ellipsis, fontSize = 14.sp)
        Box(Modifier.weight(1f).height(10.dp).clip(RoundedCornerShape(5.dp)).background(Palette.line)) {
            Box(Modifier.fillMaxWidth(p.toFloat().coerceIn(0f, 1f)).height(10.dp).clip(RoundedCornerShape(5.dp)).background(color))
        }
        Text(pct(p), Modifier.width(64.dp).padding(start = 8.dp), fontSize = 13.sp, color = Palette.muted)
    }
}

@Composable
private fun ReadingDetails(r: Reading, m: ModelPackage) {
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        r.light?.let { KV("Light beside the glass", "×%.2f of training".format(it) + (r.lightSet?.let { s -> " ($s)" } ?: "")) }
        r.surfaceY?.let { y -> if (y > 0) KV("Glass edge", "row %,d".format(y)) }
        if (r.tiles > 0) KV("Tiles in the box", "%,d · %,d saturated".format(r.tiles, r.saturatedTiles))
        if (r.usedTiles > 0) KV("Tiles read by the model", "%,d · %,d with a low top probability".format(r.usedTiles, r.unsureTiles))
        if (r.nearest != null && r.dist != null) KV("Nearest learned curve", "${r.nearest}, ${distText(r.dist)} away")
        if (m.inputKind == InputKind.BG_SHAPE && r.shapeNearest != null && r.shapeDist != null)
            KV("Nearest curve shape", "${r.shapeNearest}, ${distText(r.shapeDist)} away")
        r.meanConfidence?.let { if (r.agree > 1) KV("Mean confidence of agreeing readings", pct(it)) }
        r.refText?.let { KV("References", it) }
        KV("Exposure · gain", "${us(r.exposureUs)} · ${gainText(r.gainDb)}")
        r.predictMs?.let { KV("Model time", "%.0f ms".format(it)) }
        KV("Time", hms.format(Date(r.timeMs)))
        Text("Curve distances are typical multipliers (×1.000 = identical).", color = Palette.muted, fontSize = 12.sp)
    }
}

// ---------------------------------------------------------------------- camera

@Composable
private fun CameraCard(vm: AppModel) {
    if (vm.cameraCardHidden()) return
    val s = vm.settings
    SectionCard {
        Row(verticalAlignment = Alignment.CenterVertically) {
            CardTitle(vm.cameraName ?: "Camera", Modifier.weight(1f))
            if (vm.conn == Conn.STREAMING) TextButton(onClick = vm::disconnect) { Text("Disconnect") }
        }
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text("Exposure", color = Palette.muted, fontSize = 13.sp)
                Text(if (s.exposureUs.isFinite()) us(s.exposureUs) else "not set", fontSize = 22.sp, fontWeight = FontWeight.SemiBold)
            }
            Button(onClick = vm::askExposure, enabled = vm.conn == Conn.STREAMING || vm.conn == Conn.NEEDS_EXPOSURE) {
                Text(if (vm.conn == Conn.NEEDS_EXPOSURE) "Set & start" else "Change")
            }
        }
        Spacer(Modifier.height(6.dp))
        if (vm.conn == Conn.STREAMING) {
            KV("Gain", gainText(s.gainDb) + (if (s.gainAuto.isNotEmpty()) " · auto ${s.gainAuto}" else ""))
            KV("Pixel format", if (s.pixelFormat.startsWith("Mono12")) "${s.pixelFormat} (12-bit)" else s.pixelFormat.ifEmpty { "–" })
            KV("Exposure auto", s.exposureAuto.ifEmpty { "–" })
            KV("Binning", "horizontal ${s.binningH} · vertical ${s.binningV}")
            KV("Picture", "%,d × %,d pixels".format(s.width, s.height) + if (s.offsetX != 0 || s.offsetY != 0) " at ${s.offsetX}, ${s.offsetY}" else "")
            if (s.blackLevel.isNotEmpty()) KV("Black level", s.blackLevel + " (unchanged)")
            KV("Frames", "%.1f fps".format(vm.fps) + (vm.usbSpeed?.let { " · $it" } ?: "") +
                " · %,d received".format(vm.framesOk) + if (vm.framesBad > 0) ", %,d broken".format(vm.framesBad) else "")
            if (s.temperature.isNotEmpty()) KV("Camera temperature", s.temperature)
            vm.streamProblem?.let { Text(it, color = Palette.amber, fontSize = 13.sp) }
            val m = vm.model
            if (m != null && s.exposureUs.isFinite() && abs(s.exposureUs - m.exposureUs) > 0.5) {
                Text(
                    "The model learned at ${us(m.exposureUs)}; readings are scaled to ${us(s.exposureUs)}." +
                        if (m.inputKind == InputKind.RATIO_REF) " Take the dark and ${m.referenceName} pictures at this exposure." else "",
                    color = Palette.muted, fontSize = 12.sp,
                )
            }
            if (s.problems.isNotEmpty()) {
                Spacer(Modifier.height(4.dp))
                Text("Not applied:", color = Palette.red, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
                s.problems.forEach { Text("• $it", color = Palette.red, fontSize = 13.sp) }
            }
        }
    }
}

/** the camera card is only shown once a camera has been found */
private fun AppModel.cameraCardHidden() = conn == Conn.NONE || conn == Conn.ERROR || conn == Conn.NO_PERMISSION || conn == Conn.OPENING

// ---------------------------------------------------------------------- references

@Composable
private fun ReferencesCard(vm: AppModel, onTake: (Which) -> Unit) {
    val m = vm.model ?: return
    val ref = vm.refUi
    val refName = m.referenceName.replaceFirstChar { it.uppercase() }
    SectionCard {
        CardTitle("References")
        KV("Dark", ref.dark)
        if (vm.inputNeedsReference) KV(refName, ref.ref)
        if (ref.capturing != null) {
            Spacer(Modifier.height(8.dp))
            val what = if (ref.capturing == Which.DARK) "Dark" else refName
            Text("$what picture: ${ref.got} of ${ref.need} frames", fontSize = 14.sp)
            LinearProgressIndicator(progress = { ref.got / ref.need.toFloat() }, modifier = Modifier.fillMaxWidth().padding(vertical = 6.dp))
            TextButton(onClick = vm::cancelCapture) { Text("Cancel") }
        } else {
            Spacer(Modifier.height(8.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                val live = vm.conn == Conn.STREAMING
                FilledTonalButton(onClick = { onTake(Which.DARK) }, enabled = live) { Text("Take dark") }
                if (vm.inputNeedsReference) FilledTonalButton(onClick = { onTake(Which.REF) }, enabled = live) { Text("Take $refName") }
                OutlinedButton(onClick = vm::resetReferences) { Text("Training ones") }
            }
        }
        Text(
            if (vm.inputNeedsReference) "This model divides by a $refName picture: take a dark and a $refName picture with your set-up."
            else "A dark picture taken at your exposure makes readings exact (cover the lens).",
            color = Palette.muted, fontSize = 12.sp,
        )
    }
}

@Composable
private fun CaptureDialog(vm: AppModel, which: Which, onDone: () -> Unit) {
    val name = vm.model?.referenceName ?: "reference"
    AlertDialog(
        onDismissRequest = onDone,
        title = { Text(if (which == Which.DARK) "Take a dark picture" else "Take a $name picture") },
        text = {
            Text(
                if (which == Which.DARK) "Cover the lens completely (cap on, or a dark cloth), then tap Take. 10 frames are averaged at the current exposure."
                else "Put the $name glass in its place, with the same light and background as the samples, then tap Take. 10 frames are averaged."
            )
        },
        confirmButton = { Button(onClick = { vm.startCapture(which); onDone() }) { Text("Take") } },
        dismissButton = { TextButton(onClick = onDone) { Text("Cancel") } },
    )
}

// ---------------------------------------------------------------------- model

@Composable
private fun ModelCard(vm: AppModel, loadModel: () -> Unit, showSaved: () -> Unit) {
    val m = vm.model
    SectionCard {
        CardTitle("Model")
        if (m == null) {
            Text("Copy a model package (.zip) to the phone, then tap Load model, or open the .zip from the Files app.", color = Palette.muted, fontSize = 14.sp)
        } else {
            KV("Name", m.name)
            KV("Answers", m.classes.joinToString(" · ") { m.display(it) })
            KV("Input", inputText(m.inputKind))
            if (m.estimatorName.isNotEmpty()) KV("Classifier", m.estimatorName)
            KV("Trained at", "${us(m.exposureUs)}, gain ${gainText(m.gainDb)}")
            m.validation?.let { v ->
                if (v.has("accuracy")) KV("Accuracy (tiles named right)", pct(v.getDouble("accuracy")) + (v.optString("how").takeIf { it.isNotEmpty() }?.let { " · $it" } ?: ""))
                if (v.has("confidence")) KV("Confidence (probability for the true answer)", pct(v.getDouble("confidence")))
            }
            vm.selfTest?.let { st ->
                Row(verticalAlignment = Alignment.Top, modifier = Modifier.padding(top = 4.dp)) {
                    Icon(
                        if (st.passed) Icons.Filled.CheckCircle else Icons.Filled.Warning, null,
                        tint = if (st.passed) Palette.green else Palette.red, modifier = Modifier.size(18.dp).padding(top = 2.dp),
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(st.text, color = if (st.passed) Palette.muted else Palette.red, fontSize = 13.sp)
                }
            }
            if (abs(m.gainDb) > 0.005 && m.inputKind == InputKind.RAW) Text(
                "The model learned at gain %.2f dB; the camera runs at ×1 (0 dB), so the app scales the counts by ×%.3f to match.".format(
                    m.gainDb, CameraSession.gainFactor(m.gainDb)),
                color = Palette.muted, fontSize = 12.sp, modifier = Modifier.padding(top = 4.dp),
            )
        }
        if (m != null || vm.savedModels.isNotEmpty()) {
            Spacer(Modifier.height(8.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                if (m != null) Button(onClick = loadModel) { Text("Load another") }
                if (vm.savedModels.isNotEmpty()) OutlinedButton(onClick = showSaved) { Text("Saved (${vm.savedModels.size})") }
            }
        }
    }
}

@Composable
private fun SavedModelsDialog(vm: AppModel, loadModel: () -> Unit, onDone: () -> Unit) {
    AlertDialog(
        onDismissRequest = onDone,
        title = { Text("Saved models") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                vm.savedModels.forEach { f ->
                    val current = vm.model?.fileName == f.name
                    Row(
                        Modifier.fillMaxWidth().clip(RoundedCornerShape(8.dp))
                            .clickable(enabled = !current) { vm.useSavedModel(f); onDone() }
                            .padding(vertical = 8.dp, horizontal = 4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(Modifier.weight(1f)) {
                            Text(f.name, fontSize = 14.sp, color = if (current) Palette.green else Palette.text)
                            Text("%,d KB".format(f.length() / 1024) + if (current) " · in use" else "", fontSize = 12.sp, color = Palette.muted)
                        }
                        if (!current) IconButton(onClick = { vm.deleteSavedModel(f) }) { Icon(Icons.Filled.Delete, "Delete ${f.name}", tint = Palette.muted) }
                    }
                    HorizontalDivider(color = Palette.line)
                }
            }
        },
        confirmButton = { TextButton(onClick = { onDone(); loadModel() }) { Text("Load new…") } },
        dismissButton = { TextButton(onClick = onDone) { Text("Close") } },
    )
}

// ---------------------------------------------------------------------- readings

@Composable
private fun ReadingsCard(vm: AppModel) {
    val m = vm.model ?: return
    SectionCard {
        Row(verticalAlignment = Alignment.CenterVertically) {
            CardTitle("Readings", Modifier.weight(1f))
            TextButton(onClick = vm::saveReadings, enabled = vm.logCount > 0) { Text("Save CSV (%,d)".format(vm.logCount)) }
        }
        if (vm.recent.isEmpty()) Text("No readings yet.", color = Palette.muted, fontSize = 14.sp)
        vm.recent.take(8).forEach { r ->
            val (title, color) = look(r, m)
            Row(Modifier.fillMaxWidth().padding(vertical = 3.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(hms.format(Date(r.timeMs)), color = Palette.muted, fontSize = 13.sp, fontFamily = FontFamily.Monospace, modifier = Modifier.width(74.dp))
                Text(title, color = color, fontSize = 14.sp, modifier = Modifier.weight(1f), maxLines = 1, overflow = TextOverflow.Ellipsis)
                r.confidence?.let { Text(pct(it), color = Palette.muted, fontSize = 13.sp) }
            }
        }
        Spacer(Modifier.height(8.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FilledTonalButton(onClick = vm::savePicture, enabled = vm.conn == Conn.STREAMING) { Text("Save picture") }
        }
        Text("Pictures are saved as 16-bit TIFF like pylon (12-bit counts ×16) in Pictures/SpectralLive.", color = Palette.muted, fontSize = 12.sp)
    }
}

// ---------------------------------------------------------------------- dialogs

@Composable
private fun ExposureDialog(vm: AppModel, mode: ExposureFor) {
    val m = vm.model
    var text by remember { mutableStateOf(plainNumber(if (mode == ExposureFor.PICTURE) m?.exposureUs ?: 18000.0 else vm.defaultExposure())) }
    var gain by remember { mutableStateOf(plainNumber(m?.gainDb ?: 0.0)) }
    var err by remember { mutableStateOf<String?>(null) }
    val range = vm.exposureRange
    AlertDialog(
        onDismissRequest = vm::dismissExposure,
        title = { Text(if (mode == ExposureFor.CAMERA) "Exposure" else "This picture's settings") },
        text = {
            Column {
                Text(
                    if (mode == ExposureFor.CAMERA) "Exposure auto is off: the camera uses exactly this exposure. Gain stays ×1 (0 dB), 12-bit, binning Average."
                    else "The picture does not say how it was taken. Enter the exposure and gain used in pylon.",
                    color = Palette.muted, fontSize = 14.sp,
                )
                Spacer(Modifier.height(12.dp))
                OutlinedTextField(
                    value = text, onValueChange = { text = it; err = null },
                    label = { Text("Exposure (µs)") }, singleLine = true, isError = err != null,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                    supportingText = {
                        Text(err ?: if (mode == ExposureFor.CAMERA && range != null) "This camera: %,.0f to %,.0f µs".format(range.first, range.second) else "Microseconds, e.g. 18000")
                    },
                )
                if (mode == ExposureFor.PICTURE) OutlinedTextField(
                    value = gain, onValueChange = { gain = it; err = null },
                    label = { Text("Gain (dB)") }, singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                    supportingText = { Text("pylon \"Gain\" on this camera is in dB") },
                )
                if (m != null) Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    FilterChip(selected = false, onClick = { text = plainNumber(m.exposureUs); err = null }, label = { Text("Model: ${us(m.exposureUs)}") })
                    m.sets.map { it.exposureUs }.distinct().filter { abs(it - m.exposureUs) > 0.5 }.forEach { e ->
                        FilterChip(selected = false, onClick = { text = plainNumber(e); err = null }, label = { Text(us(e)) })
                    }
                }
            }
        },
        confirmButton = {
            Button(onClick = { err = vm.submitExposure(text, gain) }) {
                Text(if (mode == ExposureFor.CAMERA && vm.conn == Conn.NEEDS_EXPOSURE) "Start" else "Set")
            }
        },
        dismissButton = { TextButton(onClick = vm::dismissExposure) { Text("Cancel") } },
    )
}

@Composable
private fun DiagnosticsDialog(vm: AppModel, onDone: () -> Unit) {
    var text by remember { mutableStateOf("Reading…") }
    var refresh by remember { mutableIntStateOf(0) }
    LaunchedEffect(refresh) { text = try { vm.loadDiagnostics() } catch (e: Exception) { "Could not read: ${e.message}" } }
    Dialog(onDismissRequest = onDone, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Surface(Modifier.fillMaxSize().padding(12.dp), shape = RoundedCornerShape(16.dp), color = Palette.card) {
            Column(Modifier.padding(16.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("Diagnostics", fontSize = 20.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                    IconButton(onClick = { refresh++ }) { Icon(Icons.Filled.Refresh, "Refresh") }
                    IconButton(onClick = onDone) { Icon(Icons.Filled.Close, "Close") }
                }
                Text(
                    "If the camera misbehaves, tap Save and send the two files from Download/SpectralLive (settings, log and the camera's own description).",
                    color = Palette.muted, fontSize = 13.sp,
                )
                Spacer(Modifier.height(8.dp))
                Box(Modifier.weight(1f).fillMaxWidth().clip(RoundedCornerShape(8.dp)).background(Palette.bg).padding(8.dp)) {
                    Text(
                        text, fontFamily = FontFamily.Monospace, fontSize = 11.sp, lineHeight = 14.sp, color = Palette.text,
                        modifier = Modifier.verticalScroll(rememberScrollState()).horizontalScroll(rememberScrollState()),
                    )
                }
                Spacer(Modifier.height(8.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(onClick = vm::saveDiagnostics) { Text("Save") }
                    OutlinedButton(onClick = onDone) { Text("Close") }
                }
            }
        }
    }
}

@Composable
private fun AboutDialog(vm: AppModel, onDone: () -> Unit) {
    AlertDialog(
        onDismissRequest = onDone,
        title = { Text("Spectral Live") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Text("Build ${BuildConfig.VERSION_CODE} (${BuildConfig.VERSION_NAME})", fontWeight = FontWeight.SemiBold)
                Spacer(Modifier.height(8.dp))
                Text(
                    "Live identification with a USB3 Vision spectral camera (Basler dart) on the phone, like the PC live pages for the oils and wines. " +
                        "The app talks to the camera itself over USB (no pylon on the phone) and runs your exported model on the phone.",
                    fontSize = 14.sp,
                )
                Spacer(Modifier.height(8.dp))
                Text(
                    "Camera set-up applied on connect: exposure as you type it (auto off), gain ×1 (0 dB, auto off), Mono12 (12-bit), " +
                        "binning modes Average with factor 1, full sensor. Every other camera setting stays as it is.",
                    fontSize = 14.sp, color = Palette.muted,
                )
                Spacer(Modifier.height(8.dp))
                Text("Updates come from github.com/iknalos/Spectral-Live releases.", fontSize = 13.sp, color = Palette.muted)
            }
        },
        confirmButton = { TextButton(onClick = onDone) { Text("Close") } },
        dismissButton = { TextButton(onClick = { onDone(); vm.checkForUpdates(manual = true) }) { Text("Check for updates") } },
    )
}

// ---------------------------------------------------------------------- building blocks

@Composable
private fun SectionCard(padding: androidx.compose.ui.unit.Dp = 14.dp, content: @Composable ColumnScope.() -> Unit) {
    Card(
        modifier = Modifier.fillMaxWidth().widthIn(max = 900.dp),
        shape = RoundedCornerShape(16.dp),
        colors = CardDefaults.cardColors(containerColor = Palette.card),
        border = androidx.compose.foundation.BorderStroke(1.dp, Palette.line),
    ) {
        Column(Modifier.padding(padding), content = content)
    }
}

@Composable
private fun CardTitle(text: String, modifier: Modifier = Modifier) {
    Text(text, modifier = modifier.padding(bottom = 6.dp), fontSize = 16.sp, fontWeight = FontWeight.SemiBold, color = Palette.text)
}

@Composable
private fun KV(k: String, v: String) {
    Row(Modifier.fillMaxWidth().padding(vertical = 2.dp)) {
        Text(k, color = Palette.muted, fontSize = 13.sp, modifier = Modifier.weight(0.42f))
        Text(v, color = Palette.text, fontSize = 13.sp, modifier = Modifier.weight(0.58f))
    }
}
