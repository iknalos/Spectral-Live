package com.iknalos.spectrallive.spectral

import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt

/** A sensor-pixel box: rows y0..y1, columns x0..x1 (end exclusive, like numpy slices). */
data class Box(val y0: Int, val y1: Int, val x0: Int, val x1: Int) {
    companion object {
        fun of(a: List<Int>) = Box(a[0], a[1], a[2], a[3])
    }
}

/**
 * The 9 x 9 filter mosaic (the same maths as twooil.py): a tile corner at sensor (oy, ox);
 * a box uses the whole tiles inside it; every tile row holds one pixel behind each of the 81 filters.
 */
class Grid(val tile: Int = 9, val oy: Int, val ox: Int, val saturation: Int = 4095) {
    val f = tile * tile

    /** first/last+1 tile row and column inside [b] (twooil._grid) */
    fun span(b: Box): IntArray = intArrayOf(
        -Math.floorDiv(-(b.y0 - oy), tile), Math.floorDiv(b.y1 - oy, tile),
        -Math.floorDiv(-(b.x0 - ox), tile), Math.floorDiv(b.x1 - ox, tile),
    )

    /** the sensor pixels actually used for [b] (snapped to whole tiles), as y0, y1, x0, x1 */
    fun snapped(b: Box): Box {
        val s = span(b)
        return Box(oy + tile * s[0], oy + tile * s[1], ox + tile * s[2], ox + tile * s[3])
    }

    fun tileCount(b: Box): Int {
        val s = span(b)
        return max(0, s[1] - s[0]) * max(0, s[3] - s[2])
    }

    /** N x 81 values (row-major tiles, row-major pixels inside a tile) + usable mask (no saturated pixel). */
    fun tiles(px: ShortArray, width: Int, height: Int, b: Box): TileSet {
        val s = span(b)
        val ny = max(0, s[1] - s[0])
        val nx = max(0, s[3] - s[2])
        val y0 = oy + tile * s[0]
        val x0 = ox + tile * s[2]
        if (y0 < 0 || x0 < 0 || y0 + tile * ny > height || x0 + tile * nx > width)
            throw IllegalArgumentException("The picture (${width}x$height) does not cover the box $b")
        val n = ny * nx
        val v = FloatArray(n * f)
        val ok = BooleanArray(n) { true }
        for (i in 0 until ny) for (j in 0 until nx) {
            val r = i * nx + j
            var good = true
            var k = r * f
            for (dy in 0 until tile) {
                val row = (y0 + tile * i + dy) * width + x0 + tile * j
                for (dx in 0 until tile) {
                    val p = px[row + dx].toInt() and 0xFFFF
                    if (p >= saturation) good = false
                    v[k++] = p.toFloat()
                }
            }
            ok[r] = good
        }
        return TileSet(n, f, v, ok, ny, nx)
    }
}

/** n rows of f values each, flattened; ok[i] = row i is usable. */
class TileSet(val n: Int, val f: Int, val v: FloatArray, val ok: BooleanArray, val ny: Int = 0, val nx: Int = 0) {
    fun usable() = ok.count { it }
    fun row(i: Int): FloatArray = v.copyOfRange(i * f, (i + 1) * f)
}

object Spectral {

    /** numpy-style median (mean of the two middle values for an even count); NaN when empty */
    fun median(a: DoubleArray, count: Int = a.size): Double {
        if (count == 0) return Double.NaN
        val s = a.copyOf(count)
        s.sort()
        return if (count % 2 == 1) s[count / 2] else (s[count / 2 - 1] + s[count / 2]) / 2.0
    }

    fun median(a: FloatArray): Double = median(DoubleArray(a.size) { a[it].toDouble() })

    /** median count of the box [b] (pixels below saturation); NaN if 1000 or fewer such pixels (twooil.bg_level) */
    fun bgLevel(px: ShortArray, width: Int, height: Int, b: Box, saturation: Int = 4095): Double {
        val hist = IntArray(65536)
        var count = 0
        val y1 = minOf(b.y1, height)
        val x1 = minOf(b.x1, width)
        for (y in maxOf(b.y0, 0) until y1) {
            val row = y * width
            for (x in maxOf(b.x0, 0) until x1) {
                val p = px[row + x].toInt() and 0xFFFF
                if (p < saturation) { hist[p]++; count++ }
            }
        }
        if (count <= 1000) return Double.NaN
        return histMedian(hist, count)
    }

    private fun histMedian(hist: IntArray, count: Int): Double {
        fun kth(k: Int): Int {           // 0-based
            var c = 0
            for (v in hist.indices) { c += hist[v]; if (c > k) return v }
            return hist.size - 1
        }
        return if (count % 2 == 1) kth(count / 2).toDouble() else (kth(count / 2 - 1) + kth(count / 2)) / 2.0
    }

    /**
     * The oil surface (twooil.surface): biggest brightness step between tile rows, median over the
     * tile columns whose centre lies in [surfX], rows of [region], step mid-rows inside [surfY].
     * Returns (y, step / level).
     */
    fun surface(px: ShortArray, width: Int, height: Int, grid: Grid, region: Box, surfX: IntArray, surfY: IntArray): Pair<Int, Double> {
        val s = grid.span(region)
        val a0 = s[0]; val b0 = s[1]; val c0 = s[2]; val d0 = s[3]
        val t = grid.tile
        val cols = (c0 until d0).filter { val xc = grid.ox + t * it + 4; xc >= surfX[0] && xc <= surfX[1] }
        if (cols.isEmpty() || b0 - a0 < 2) return 0 to 0.0
        val rows = b0 - a0
        val m = Array(rows) { DoubleArray(cols.size) }
        for (i in 0 until rows) {
            val yTop = grid.oy + t * (a0 + i)
            if (yTop < 0 || yTop + t > height) continue
            for ((ci, c) in cols.withIndex()) {
                val xLeft = grid.ox + t * c
                if (xLeft < 0 || xLeft + t > width) continue
                var sum = 0L
                for (dy in 0 until t) {
                    val row = (yTop + dy) * width + xLeft
                    for (dx in 0 until t) sum += px[row + dx].toInt() and 0xFFFF
                }
                m[i][ci] = sum.toDouble() / (t * t)
            }
        }
        val med = DoubleArray(rows) { median(m[it]) }
        // np.convolve(med, ones(3)/3, mode='same'): zero beyond the ends
        val p = DoubleArray(rows) { i ->
            ((if (i > 0) med[i - 1] else 0.0) + med[i] + (if (i + 1 < rows) med[i + 1] else 0.0)) / 3.0
        }
        var bestJ = -1
        var best = -1.0
        var bestMid = 0.0
        for (i in 0 until rows - 1) {
            val ya = grid.oy + t * (a0 + i) + 4
            val yb = grid.oy + t * (a0 + i + 1) + 4
            val mid = (ya + yb) / 2.0
            if (mid < surfY[0] || mid > surfY[1]) continue
            val d = abs(p[i + 1] - p[i])
            if (d > best) { best = d; bestJ = i; bestMid = mid }
        }
        if (bestJ < 0) return 0 to 0.0
        val lvl = median(p)
        return bestMid.toInt() to (if (lvl > 0) best / lvl else 0.0)
    }

    /**
     * The background beside the glass per filter (twooil.beside_curve): median over the usable
     * tiles of the bg box of (counts - darkBg); all NaN if fewer than 20 usable tiles.
     */
    fun besideCurve(px: ShortArray, width: Int, height: Int, grid: Grid, bg: Box, darkBg: FloatArray): FloatArray {
        val ts = grid.tiles(px, width, height, bg)
        val f = ts.f
        val good = (0 until ts.n).filter { ts.ok[it] }
        if (good.size < 20) return FloatArray(f) { Float.NaN }
        val col = DoubleArray(good.size)
        return FloatArray(f) { k ->
            for ((gi, r) in good.withIndex()) col[gi] = (ts.v[r * f + k] - darkBg[k]).toDouble()
            median(col, good.size).toFloat()
        }
    }

    /** counts at gain [db] ÷ counts at gain [db0] (both dB) */
    fun gainFactor(db: Double, db0: Double): Double = 10.0.pow((db - db0) / 20.0)

    /** RMS of log(a / b) over the filters: 0.01 = curves 1% apart (twooil.curve_dist) */
    fun curveDist(a: FloatArray, b: FloatArray): Double {
        var s = 0.0
        for (i in a.indices) {
            val r = ln(max(a[i].toDouble(), 1e-6) / max(b[i].toDouble(), 1e-6))
            s += r * r
        }
        return sqrt(s / a.size)
    }

    fun normalized(a: FloatArray): FloatArray {
        val m = a.average().toFloat()
        return FloatArray(a.size) { a[it] / m }
    }

    /** per-filter median over the usable rows of (tiles - dark) */
    fun medianCurve(t: TileSet, dark: FloatArray?): FloatArray {
        val good = (0 until t.n).filter { t.ok[it] }
        val col = DoubleArray(good.size)
        return FloatArray(t.f) { k ->
            for ((gi, r) in good.withIndex()) col[gi] = (t.v[r * t.f + k] - (dark?.get(r * t.f + k) ?: 0f)).toDouble()
            median(col, good.size).toFloat()
        }
    }

    /** median over all values of the usable rows */
    fun level(t: TileSet): Double {
        val good = (0 until t.n).filter { t.ok[it] }
        if (good.isEmpty()) return Double.NaN
        val hist = IntArray(65536)
        var c = 0
        for (r in good) for (k in 0 until t.f) { hist[t.v[r * t.f + k].toInt().coerceIn(0, 65535)]++; c++ }
        return histMedian(hist, c)
    }
}
