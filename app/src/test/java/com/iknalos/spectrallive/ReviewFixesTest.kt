package com.iknalos.spectrallive

import com.iknalos.spectrallive.camera.Frame
import com.iknalos.spectrallive.model.ModelPackage
import com.iknalos.spectrallive.model.ProbabilityEngine
import com.iknalos.spectrallive.model.SelfTester
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Fixes from the code review: frame buffers handed out once, a self-test that cannot pass on NaN. */
class ReviewFixesTest {

    @Test
    fun aFrameGivenBackIsNeverRevivedOrPooledTwice() {
        val pooled = ArrayList<ShortArray>()
        val px = ShortArray(4)
        val f = Frame(2, 2, px, 1000.0, 0.0, "Mono12", 1, 0, false) { pooled += it }
        assertTrue(f.tryAcquire())          // a viewer takes it: 2 references
        f.release()                         // the unpacker replaces it: 1
        f.release()                         // the viewer is done: 0, back to the pool
        assertEquals(1, pooled.size)
        // what latest() used to do between reading the frame and taking it: it must not come back
        assertFalse(f.tryAcquire())
        f.release()                         // one release too many must not pool it again
        assertEquals(1, pooled.size)
    }

    private val json = """{
      "format": "spectral-live-model", "format_version": 1, "name": "synthetic",
      "classes": ["T", "G", "P"],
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

    private fun selftest(): JSONObject {
        val row = JSONArray().apply { repeat(81) { put(100.0) } }
        return JSONObject().put("model", JSONObject()
            .put("rows", JSONArray().put(row))
            .put("probabilities", JSONArray().put(JSONArray().put(0.9).put(0.06).put(0.04)))
            .put("atol", 1e-4))
    }

    private class Answers(val p: FloatArray) : ProbabilityEngine {
        override fun predict(rows: FloatArray, n: Int, f: Int) = FloatArray(n * p.size) { p[it % p.size] }
        override fun close() {}
    }

    @Test
    fun selfTestPassesOnlyOnTheSameNumbers() {
        val pkg = ModelPackage(JSONObject(json), ByteArray(0), selftest(), emptyMap(), "synthetic.zip")
        assertTrue(SelfTester.run(pkg, Answers(floatArrayOf(0.9f, 0.06f, 0.04f))).passed)
        assertFalse(SelfTester.run(pkg, Answers(floatArrayOf(0.5f, 0.3f, 0.2f))).passed)
        // NaN used to pass: max(worst, NaN) is NaN, and NaN > atol is false
        val nan = SelfTester.run(pkg, Answers(floatArrayOf(Float.NaN, 0.06f, 0.04f)))
        assertFalse(nan.text, nan.passed)
    }
}
