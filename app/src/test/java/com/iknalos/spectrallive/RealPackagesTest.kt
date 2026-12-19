package com.iknalos.spectrallive

import com.iknalos.spectrallive.model.ModelPackage
import com.iknalos.spectrallive.model.OnnxEngine
import com.iknalos.spectrallive.model.SelfTester
import com.iknalos.spectrallive.spectral.LiveReader
import com.iknalos.spectrallive.spectral.ReferenceStore
import com.iknalos.spectrallive.spectral.Shot
import com.iknalos.spectrallive.spectral.State
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Checks real exported model packages with the app's own code (parsing, rows, ONNX, reader).
 * Models are the user's data and never in the repo: runs only when the folder is given, e.g.
 *   SPECTRAL_MODELS=C:\...\exported_models gradle :app:testDebugUnitTest
 * Optionally SPECTRAL_MODELS_ONLY=both__bg_shape__xgb,ratio_ref__lda to limit it.
 */
class RealPackagesTest {

    @Test
    fun everyExportedPackageMatchesThePc() {
        val dir = System.getenv("SPECTRAL_MODELS")?.let(::File)
        assumeTrue("SPECTRAL_MODELS not set: skipped", dir != null && dir.isDirectory)
        val only = System.getenv("SPECTRAL_MODELS_ONLY")?.split(',')?.map { it.trim() }?.filter { it.isNotEmpty() }
        val zips = dir!!.listFiles { f -> f.name.endsWith(".zip") }!!.sortedBy { it.name }
            .filter { only == null || it.nameWithoutExtension in only }
        assertTrue("no packages in $dir", zips.isNotEmpty())
        val failures = ArrayList<String>()
        for (z in zips) {
            try {
                val t0 = System.nanoTime()
                val pkg = ModelPackage.read(z)
                OnnxEngine(pkg).use { engine ->
                    val st = SelfTester.run(pkg, engine)
                    // a full-size frame through the whole reader: geometry, references, ONNX on every box tile
                    val px = ShortArray(2592 * 1944) { i -> (if (i / 2592 > 1200) 2600 else 1700).toShort() }
                    val r = LiveReader(pkg, engine, ReferenceStore(pkg)).read(Shot(px, 2592, 1944, pkg.exposureUs, 0.0))
                    val ms = (System.nanoTime() - t0) / 1e6
                    println("%-28s %-10s %s | frame: %s%s | %.0f ms".format(z.nameWithoutExtension, pkg.inputKind.id,
                        if (st.passed) "self-test OK" else "SELF-TEST FAILED", r.state, r.predictMs?.let { " (model %.0f ms)".format(it) } ?: "", ms))
                    if (!st.passed) failures += "${z.name}: ${st.text}"
                    if (r.state == State.ERROR) failures += "${z.name}: reader error ${r.text}"
                }
            } catch (e: Throwable) {
                failures += "${z.name}: ${e.javaClass.simpleName}: ${e.message}"
            }
        }
        assertTrue(failures.joinToString("\n"), failures.isEmpty())
    }

    /**
     * Real pictures through the app's TIFF reader + reader + lock rule (5 readings of the same
     * picture), like the live page would see them. SPECTRAL_PICTURES = folder with the 17 Nov
     * TIFFs (T_1.tiff ... W_P1.tiff); SPECTRAL_MODELS as above.
     */
    @Test
    fun realPicturesGiveTheLivePagesAnswers() {
        val models = System.getenv("SPECTRAL_MODELS")?.let(::File)
        val pics = System.getenv("SPECTRAL_PICTURES")?.let(::File)
        assumeTrue("SPECTRAL_MODELS / SPECTRAL_PICTURES not set: skipped", models?.isDirectory == true && pics?.isDirectory == true)
        // picture, exposure (µs), expected class key; gain 1 dB like every 17 Nov picture
        val cases = listOf(
            Triple("T_1", 18000.0, "T"), Triple("G_2", 18000.0, "G"), Triple("P1", 18000.0, "P"),
            Triple("W_T2", 1800.0, "T"), Triple("W_G1", 1800.0, "G"),
        )
        val failures = ArrayList<String>()
        for (m in listOf("both__bg_shape__xgb", "both__ratio_ref__lda", "both__raw__xgb", "ratio_ref__lda")) {
            val z = File(models, "$m.zip")
            if (!z.isFile) continue
            val pkg = ModelPackage.read(z)
            OnnxEngine(pkg).use { engine ->
                for ((name, e, want) in cases) {
                    if (name.startsWith("W_") && pkg.sets.none { it.exposureUs == e }) continue   // black-only model
                    val f = File(pics, "$name.tiff")
                    if (!f.isFile) continue
                    val pic = com.iknalos.spectrallive.io.Pictures.readTiff(f.readBytes())
                    val reader = LiveReader(pkg, engine, ReferenceStore(pkg))
                    var r = reader.read(Shot(pic.px, pic.width, pic.height, e, 1.0))
                    repeat(pkg.checks.agreeN - 1) { r = reader.read(Shot(pic.px, pic.width, pic.height, e, 1.0)) }
                    val ok = if (want == pkg.referenceKey) r.state == State.REFERENCE_SAMPLE || r.top == want
                    else r.state == State.IDENTIFIED && r.top == want
                    println("%-22s %-6s → %-17s %-6s confidence %s  %s".format(m, name, r.state, r.top ?: "-",
                        r.confidence?.let { "%.3f".format(it) } ?: "-", if (ok) "OK" else "WRONG: ${r.text}"))
                    if (!ok) failures += "$m $name: ${r.state} ${r.top} ${r.text}"
                }
            }
        }
        assertTrue(failures.joinToString("\n"), failures.isEmpty())
    }
}
