package com.iknalos.spectrallive.spectral

/** The model's input rows for one frame (twooil.rows), flattened n x f, and which rows are usable. */
class Rows(val n: Int, val f: Int, val x: FloatArray, val ok: BooleanArray) {
    fun usable() = ok.count { it }

    /** the usable rows only, packed for the model */
    fun packed(): Pair<FloatArray, IntArray> {
        val idx = (0 until n).filter { ok[it] }.toIntArray()
        val out = FloatArray(idx.size * f)
        for ((j, i) in idx.withIndex()) System.arraycopy(x, i * f, out, j * f, f)
        return out to idx
    }
}

enum class InputKind(val id: String) {
    RAW("raw"), RATIO_REF("ratio_ref"), BG_SHAPE("bg_shape");

    companion object {
        fun of(id: String): InputKind = entries.firstOrNull { it.id == id }
            ?: throw IllegalArgumentException("This app version doesn't know the model input '$id'")
    }
}

object Features {
    /**
     * raw:       dark + (t - dark) * k, k = (E0 / exposure) / gain factor (t as it is when k == 1)
     * ratio_ref: (t - dark) / sig
     * bg_shape:  (t - dark) / beside per filter, then each row / its own mean
     */
    fun rows(
        kind: InputKind, t: TileSet, exposureUs: Double, gainDb: Double, e0: Double, g0: Double,
        dark: FloatArray, sig: FloatArray? = null, sigOk: BooleanArray? = null, beside: FloatArray? = null,
    ): Rows {
        val n = t.n
        val f = t.f
        val x = FloatArray(n * f)
        val ok = BooleanArray(n)
        when (kind) {
            InputKind.RAW -> {
                val k = (e0 / exposureUs) / Spectral.gainFactor(gainDb, g0)
                if (k == 1.0) System.arraycopy(t.v, 0, x, 0, n * f)
                else {
                    val kf = k.toFloat()
                    for (i in 0 until n * f) x[i] = dark[i] + (t.v[i] - dark[i]) * kf
                }
                for (i in 0 until n) ok[i] = t.ok[i]
            }
            InputKind.RATIO_REF -> {
                requireNotNull(sig) { "ratio_ref needs the reference signal" }
                requireNotNull(sigOk)
                for (i in 0 until n * f) x[i] = (t.v[i] - dark[i]) / sig[i]
                for (i in 0 until n) ok[i] = t.ok[i] && sigOk[i]
            }
            InputKind.BG_SHAPE -> {
                val good = beside != null && beside.all { it.isFinite() && it > 0f }
                if (!good) {
                    x.fill(Float.NaN)
                    return Rows(n, f, x, ok)
                }
                for (i in 0 until n) {
                    var sum = 0.0
                    val o = i * f
                    for (k in 0 until f) {
                        val v = (t.v[o + k] - dark[o + k]) / beside!![k]
                        x[o + k] = v
                        sum += v
                    }
                    val m = (sum / f).toFloat()
                    var finite = true
                    for (k in 0 until f) {
                        val v = x[o + k] / m
                        x[o + k] = v
                        if (!v.isFinite()) finite = false
                    }
                    ok[i] = t.ok[i] && m > 0f && finite
                }
            }
        }
        return Rows(n, f, x, ok)
    }
}
