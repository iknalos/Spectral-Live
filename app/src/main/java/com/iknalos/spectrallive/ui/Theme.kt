package com.iknalos.spectrallive.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.addPathNodes
import androidx.compose.ui.unit.dp

object Palette {
    val bg = Color(0xFF0D1117)
    val card = Color(0xFF161B22)
    val cardHigh = Color(0xFF1C2330)
    val line = Color(0xFF30363D)
    val text = Color(0xFFE6EDF3)
    val muted = Color(0xFF8B949E)
    val green = Color(0xFF3FB950)
    val amber = Color(0xFFD29922)
    val red = Color(0xFFF85149)
    val blue = Color(0xFF58A6FF)
    val cyan = Color(0xFF39D0D8)
    val grey = Color(0xFF6E7681)
}

private val scheme = darkColorScheme(
    primary = Palette.blue,
    onPrimary = Color(0xFF04111F),
    primaryContainer = Color(0xFF12324F),
    onPrimaryContainer = Palette.text,
    secondary = Palette.cyan,
    secondaryContainer = Color(0xFF173238),
    onSecondaryContainer = Palette.text,
    background = Palette.bg,
    onBackground = Palette.text,
    surface = Palette.card,
    onSurface = Palette.text,
    surfaceVariant = Palette.cardHigh,
    onSurfaceVariant = Palette.muted,
    surfaceContainer = Palette.card,
    surfaceContainerHigh = Palette.cardHigh,
    surfaceContainerHighest = Color(0xFF232B38),
    outline = Palette.line,
    outlineVariant = Palette.line,
    error = Palette.red,
)

@Composable
fun SpectralTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = scheme, content = content)
}

/** Material "photo camera" outline (Apache 2.0), drawn here because icons-core has no camera. */
val CameraIcon: ImageVector by lazy {
    ImageVector.Builder("camera", 24.dp, 24.dp, 24f, 24f).addPath(
        pathData = addPathNodes(
            "M12 15.2a3.2 3.2 0 1 0 0-6.4 3.2 3.2 0 0 0 0 6.4zM9 2L7.17 4H4c-1.1 0-2 .9-2 2v12c0 1.1.9 2 2 2h16" +
                "c1.1 0 2-.9 2-2V6c0-1.1-.9-2-2-2h-3.17L15 2H9zm3 15c-2.76 0-5-2.24-5-5s2.24-5 5-5 5 2.24 5 5-2.24 5-5 5z"
        ),
        fill = SolidColor(Color.Black),
    ).build()
}
