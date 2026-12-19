package com.iknalos.spectrallive

import com.iknalos.spectrallive.io.ReadingsLog
import com.iknalos.spectrallive.model.ModelPackage
import com.iknalos.spectrallive.model.ProbabilityEngine
import com.iknalos.spectrallive.spectral.LiveReader
import com.iknalos.spectrallive.spectral.RefCapture
import com.iknalos.spectrallive.spectral.ReferenceStore
import com.iknalos.spectrallive.spectral.Shot
import com.iknalos.spectrallive.spectral.State
import com.iknalos.spectrallive.spectral.Which
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The reading loop's decisions on synthetic pictures (no real data): dark, no glass, saturated,
 * agreement lock, reset when the sample moves, raw-count scaling for exposure and gain.
 */
class LiveReaderTest {

    private val json = """{
      "format": "spectral-live-model", "format_version": 1, "name": "synthetic",
      "classes": ["T", "G", "P"], "display_names": {"P": "Paraffin glass"},
      "estimator": {"kind": "test", "name": "fixed"},
      "onnx": {"file": "model.onnx", "input": "X", "output": "probabilities", "n_features": 81},
      "input": {"kind": "raw", "name": "raw counts", "reference_name": "paraffin"},
      "camera": {"pixel_format": "Mono12", "bits": 12, "saturation": 4095, "exposure_us": 18000, "gain_db": 1.0, "black_level": null},
      "geometry": {"tile": 9, "origin": [0, 0], "region": [0, 360, 0, 360], "box": [180, 360, 90, 270], "bg": [0, 90, 0, 360],
                   "surface_x": [90, 270], "surface_y": [100, 260]},
      "checks": {"min_step": 0.08, "min_light": 0.30, "match_ok": null, "shape_ok": null, "agree_n": 3, "lock_conf": 0.8,
                 "moved": 0.03, "min_tiles": 10, "reading_interval_s": 0.4},
      "references": {"light_min": 1000, "reference_key": "P", "sets": []}
    }"""

    private val pkg = ModelPackage(JSONObject(json), ByteArray(0), null, emptyMap(), "synthetic.zip")

    /** answers T with 0.9 and remembers the rows it was given */
    private class Fixed(val p: FloatArray = floatArrayOf(0.9f, 0.06f, 0.04f)) : ProbabilityEngine {
        var lastRows: FloatArray? = null
        override fun predict(rows: FloatArray, n: Int, f: Int): FloatArray {
            lastRows = rows
            return FloatArray(n * p.size) { p[it % p.size] }
        }
        override fun close() {}
    }

    private val W = 400
    private val H = 400

    /** background [bg] everywhere, [liquid] below row [edge] */
    private fun picture(bg: Int, liquid: Int, edge: Int = 180) = ShortArray(W * H) { i -> (if (i / W >= edge) liquid else bg).toShort() }

    private fun shot(px: ShortArray, e: Double = 18000.0, g: Double = 0.0) = Shot(px, W, H, e, g)

    @Test
    fun lockAfterAgreeingReadings() {
        val engine = Fixed()
        val r = LiveReader(pkg, engine, ReferenceStore(pkg))
        val px = picture(2000, 3000)
        val a = r.read(shot(px))
        assertEquals(State.READING, a.state)
        assertEquals("T", a.top)
        assertEquals(0.9, a.confidence!!, 1e-6)
        assertEquals(400, a.tiles)
        assertEquals(400, a.usedTiles)
        assertTrue(a.warnings.any { it.contains("dark") })
        assertEquals(State.READING, r.read(shot(px)).state)
        val c = r.read(shot(px))
        assertEquals(State.IDENTIFIED, c.state)
        assertEquals(3, c.agree)
        // the glass edge was found where the brightness steps
        assertTrue("edge at ${c.surfaceY}", c.surfaceY!! in 170..190)
        // light beside the glass: 2000 counts at 0 dB = 2244 at the training 1 dB ... ÷ light_min is not set per set, so no ratio
        assertNull(c.light)
    }

    @Test
    fun rawCountsAreScaledToTrainingExposureAndGain() {
        val engine = Fixed()
        val r = LiveReader(pkg, engine, ReferenceStore(pkg))
        r.read(shot(picture(2000, 3000), e = 9000.0, g = 0.0))
        // k = (18000 / 9000) / 10^((0 - 1) / 20) = 2 x 1.1220 (no dark yet: dark = 0)
        val k = 2.0 * Math.pow(10.0, 1.0 / 20.0)
        assertEquals(3000 * k, engine.lastRows!![0].toDouble(), 1e-2)
    }

    @Test
    fun stopsForDarkNoGlassAndSaturation() {
        val r = LiveReader(pkg, Fixed(), ReferenceStore(pkg))
        assertEquals(State.DARK, r.read(shot(picture(10, 15))).state)
        assertEquals(State.NO_GLASS, r.read(shot(picture(2000, 2000))).state)
        assertEquals(State.SATURATED, r.read(shot(picture(2000, 4095))).state)
        assertEquals(State.SETTLING, r.read(Shot(picture(2000, 3000), W, H, 18000.0, 0.0, settling = true)).state)
    }

    @Test
    fun movingTheSampleRestartsAgreement() {
        val r = LiveReader(pkg, Fixed(), ReferenceStore(pkg))
        val px = picture(2000, 3000)
        r.read(shot(px)); r.read(shot(px))
        assertEquals(State.IDENTIFIED, r.read(shot(px)).state)
        val moved = r.read(shot(picture(2000, 3400)))      // box level up 13 %: something moved
        assertEquals(State.READING, moved.state)
        assertEquals(1, moved.agree)
    }

    @Test
    fun lowConfidenceNeverLocks() {
        val r = LiveReader(pkg, Fixed(floatArrayOf(0.5f, 0.3f, 0.2f)), ReferenceStore(pkg))
        val px = picture(2000, 3000)
        repeat(5) { assertEquals(State.READING, r.read(shot(px)).state) }
    }

    @Test
    fun darkCaptureAveragesAndWarnsWhenLit() {
        val cap = RefCapture(Which.DARK, 3, pkg)
        assertNull(cap.add(shot(picture(20, 22))))
        assertNull(cap.add(shot(picture(20, 24))))
        val e = cap.add(shot(picture(20, 26)))
        assertNotNull(e)
        assertEquals(24f, e!!.tiles[0], 1e-4f)
        assertNull(e.warn)
        val lit = RefCapture(Which.DARK, 1, pkg).add(shot(picture(2000, 3000)))!!
        assertNotNull(lit.warn)
        // a dark taken on the phone is then used (dark warning gone, counts minus dark)
        val refs = ReferenceStore(pkg)
        refs.add(e)
        val engine = Fixed()
        val reading = LiveReader(pkg, engine, refs).read(shot(picture(2000, 3000)))
        assertTrue(reading.warnings.isEmpty())
        val k = Math.pow(10.0, 1.0 / 20.0)
        assertEquals(24 + (3000 - 24) * k, engine.lastRows!![0].toDouble(), 1e-2)
    }

    @Test
    fun csvRowHasNoSurprises() {
        val r = LiveReader(pkg, Fixed(), ReferenceStore(pkg)).read(shot(picture(2000, 3000)))
        val row = ReadingsLog.row(r, pkg::display)
        val cols = ReadingsLog.HEADER.split(",").size
        assertTrue(row.startsWith("20"))
        assertTrue(row.contains(",reading,\"T\",0.9000,1,3,18000.0,0.000,"))
        assertTrue(row.split(",").size >= cols)
    }
}
