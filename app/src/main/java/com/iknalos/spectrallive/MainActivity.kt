package com.iknalos.spectrallive

import android.content.Intent
import android.graphics.Color
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import com.iknalos.spectrallive.ui.SpectralApp
import com.iknalos.spectrallive.ui.SpectralTheme

class MainActivity : ComponentActivity() {
    private val vm: AppModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
        )
        super.onCreate(savedInstanceState)
        // live work: keep the screen on while the app is open
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        vm.onIntent(intent)
        setContent { SpectralTheme { SpectralApp(vm) } }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        vm.onIntent(intent)
    }

    override fun onResume() {
        super.onResume()
        vm.onResumed()
    }

    override fun onStart() {
        super.onStart()
        vm.onAppShown()
    }

    override fun onStop() {
        super.onStop()
        // a rotation recreates the screen in a moment: keep streaming through it
        if (!isChangingConfigurations) vm.onAppHidden()
    }
}
