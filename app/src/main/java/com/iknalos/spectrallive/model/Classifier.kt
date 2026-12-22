package com.iknalos.spectrallive.model

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.iknalos.spectrallive.spectral.Features
import com.iknalos.spectrallive.spectral.TileSet
import org.json.JSONArray
import org.json.JSONObject
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.max

/** Turns model rows into class probabilities. */
interface ProbabilityEngine : AutoCloseable {
    /** [rows] = n x f floats; returns n x classes probabilities */
    fun predict(rows: FloatArray, n: Int, f: Int): FloatArray
}

/** The package's model.onnx run by ONNX Runtime on the phone's CPU. */
class OnnxEngine(pkg: ModelPackage) : ProbabilityEngine {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName = pkg.inputName
    private val outputName = pkg.outputName
    private val nClasses = pkg.classes.size

    init {
        session = OrtSession.SessionOptions().use { opts ->
            opts.setIntraOpNumThreads(4)
            // idle worker threads sleep instead of spinning on the CPU between readings: same
            // answers, less heat, and the CPU stays free for the camera's USB reader
            try { opts.addConfigEntry("session.intra_op.allow_spinning", "0") } catch (_: Exception) { }
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            env.createSession(pkg.onnx, opts)
        }
        try {
            if (inputName !in session.inputNames) throw ModelException("model.onnx has no input '$inputName' (has ${session.inputNames})")
            if (outputName !in session.outputNames) throw ModelException("model.onnx has no output '$outputName' (has ${session.outputNames})")
        } catch (e: Exception) {
            session.close()                 // a refused model must not keep its native memory
            throw e
        }
    }

    override fun predict(rows: FloatArray, n: Int, f: Int): FloatArray {
        val out = FloatArray(n * nClasses)
        val batch = 4096
        var start = 0
        while (start < n) {
            val m = minOf(batch, n - start)
            val buf = FloatBuffer.wrap(rows, start * f, m * f).slice()
            OnnxTensor.createTensor(env, buf, longArrayOf(m.toLong(), f.toLong())).use { t ->
                session.run(mapOf(inputName to t), setOf(outputName)).use { res ->
                    val v = res.get(outputName).orElseThrow { ModelException("model.onnx gave no '$outputName'") }
                    val tensor = v as? OnnxTensor ?: throw ModelException("'$outputName' is not a tensor")
                    val fb = tensor.floatBuffer
                    if (fb.remaining() != m * nClasses)
                        throw ModelException("model.onnx gave ${fb.remaining()} numbers for $m rows x $nClasses classes")
                    fb.get(out, start * nClasses, m * nClasses)
                }
            }
            start += m
        }
        return out
    }

    override fun close() {
        session.close()
    }
}

data class SelfTest(val passed: Boolean, val text: String)

/**
 * The package's selftest.json, run on the phone: the same rows must give the same probabilities
 * as on the PC, and the phone must build the same rows from the same tiles.
 */
object SelfTester {
    fun run(pkg: ModelPackage, engine: ProbabilityEngine): SelfTest {
        val st = pkg.selftest ?: return SelfTest(false, "The package has no self-test, so the phone cannot confirm it matches the PC.")
        val notes = ArrayList<String>()
        var ok = true
        st.optJSONObject("model")?.let { m ->
            val rows = m.getJSONArray("rows")
            val probs = m.getJSONArray("probabilities")
            val atol = m.optDouble("atol", 1e-4)
            val n = rows.length()
            val f = pkg.nFeatures
            val x = FloatArray(n * f)
            for (i in 0 until n) { val r = rows.getJSONArray(i); for (k in 0 until f) x[i * f + k] = r.getDouble(k).toFloat() }
            val p = engine.predict(x, n, f)
            var worst = 0.0
            val c = pkg.classes.size
            for (i in 0 until n) { val r = probs.getJSONArray(i); for (k in 0 until c) worst = max(worst, abs(p[i * c + k] - r.getDouble(k))) }
            // NaN anywhere stays NaN in max() and fails here (NaN > atol would be false)
            if (!(worst <= atol)) { ok = false; notes += "probabilities differ from the PC by up to %.2g (allowed %.0g)".format(worst, atol) }
            else notes += "$n rows give the PC's probabilities (largest difference %.1g)".format(worst)
        }
        st.optJSONObject("features")?.let { fj ->
            val r = checkFeatures(pkg, fj)
            if (r != null) { ok = false; notes += r } else notes += "the phone builds the same rows from the same tiles"
        }
        return SelfTest(ok, (if (ok) "Matches the PC: " else "Does NOT match the PC: ") + notes.joinToString("; ") + ".")
    }

    private fun mat(a: JSONArray, f: Int): FloatArray {
        val out = FloatArray(a.length() * f)
        for (i in 0 until a.length()) {
            val r = a.getJSONArray(i)
            for (k in 0 until f) out[i * f + k] = if (r.isNull(k)) Float.NaN else r.getDouble(k).toFloat()
        }
        return out
    }

    /** null when it matches, else what differs */
    fun checkFeatures(pkg: ModelPackage, fj: JSONObject): String? {
        val f = pkg.nFeatures
        val kind = com.iknalos.spectrallive.spectral.InputKind.of(fj.getString("kind"))
        val tilesA = fj.getJSONArray("tiles")
        val n = tilesA.length()
        val t = TileSet(n, f, mat(tilesA, f), fj.getJSONArray("ok").bools())
        val dark = mat(fj.getJSONArray("dark"), f)
        val sig = fj.optJSONArray("sig")?.let { mat(it, f) }
        val sigOk = fj.optJSONArray("sig_ok")?.bools()
        val beside = fj.optJSONArray("beside")?.floats()
        val rows = Features.rows(kind, t, fj.getDouble("exposure_us"), fj.getDouble("gain_db"), pkg.exposureUs, pkg.gainDb,
            dark, sig, sigOk, beside)
        val want = mat(fj.getJSONArray("rows"), f)
        val wantOk = fj.getJSONArray("rows_ok").bools()
        val rtol = fj.optDouble("rtol", 1e-5)
        for (i in 0 until n) {
            if (rows.ok[i] != wantOk[i]) return "row $i usable=${rows.ok[i]} on the phone but ${wantOk[i]} on the PC"
            if (!wantOk[i]) continue
            for (k in 0 until f) {
                val a = rows.x[i * f + k].toDouble()
                val b = want[i * f + k].toDouble()
                if (a.isNaN() && b.isNaN()) continue
                // a NaN on one side only is a mismatch (the plain comparison would let it through)
                if (a.isNaN() != b.isNaN() || !(abs(a - b) <= rtol * max(abs(b), 1.0) + 1e-6)) return "row $i value $k is $a on the phone but $b on the PC"
            }
        }
        return null
    }
}
