package com.iknalos.spectrallive

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.iknalos.spectrallive.model.ModelPackage
import com.iknalos.spectrallive.model.OnnxEngine
import com.iknalos.spectrallive.model.SelfTester
import com.iknalos.spectrallive.spectral.LiveReader
import com.iknalos.spectrallive.spectral.ReferenceStore
import com.iknalos.spectrallive.spectral.Shot
import com.iknalos.spectrallive.spectral.State
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * ONNX Runtime for Android on a real Android system (CI emulator): the synthetic packages from
 * tools/make_test_models.py (random numbers, no real data) must give the PC's probabilities,
 * including the tree models that need double kernels and the ai.onnx.ml operators.
 */
@RunWith(AndroidJUnit4::class)
class OnDeviceTest {

    @Test
    fun syntheticModelsMatchThePcOnAndroid() {
        val assets = InstrumentationRegistry.getInstrumentation().context.assets
        val names = assets.list("")!!.filter { it.startsWith("synthetic_") && it.endsWith(".zip") }.sorted()
        assertTrue("no synthetic packages in the test APK", names.size >= 3)
        for (n in names) {
            val pkg = assets.open(n).use { ModelPackage.read(it, n) }
            OnnxEngine(pkg).use { engine ->
                val st = SelfTester.run(pkg, engine)
                assertTrue("$n: ${st.text}", st.passed)
                val w = 400
                val px = ShortArray(w * 400) { i -> (if (i / w >= 180) 1500 else 1000).toShort() }
                val r = LiveReader(pkg, engine, ReferenceStore(pkg)).read(Shot(px, w, 400, 18000.0, 0.0))
                assertNotEquals("$n: ${r.text}", State.ERROR, r.state)
                assertTrue("$n gave no answer: ${r.state} ${r.text}", r.top != null)
            }
        }
    }
}
