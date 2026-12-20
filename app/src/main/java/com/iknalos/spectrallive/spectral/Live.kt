package com.iknalos.spectrallive.spectral

import com.iknalos.spectrallive.model.ModelPackage
import com.iknalos.spectrallive.model.ProbabilityEngine
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max

/** The pixels the reader needs from a frame. */
class Shot(val px: ShortArray, val width: Int, val height: Int, val exposureUs: Double, val gainDb: Double, val settling: Boolean = false)

enum class Which { DARK, REF }

/** A dark or reference (e.g. paraffin) picture of the model's box: averaged tiles at one exposure + gain. */
class RefEntry(
    val which: Which,
    val tiles: FloatArray,
    val ok: BooleanArray,
    val exposureUs: Double,
    val gainDb: Double,
    val live: Boolean,
    val from: String,
    val warn: String?,
    val timeMs: Long = System.currentTimeMillis(),
)

class RefSignal(val dark: FloatArray, val sig: FloatArray, val sigOk: BooleanArray, val text: String, val scaled: Boolean, val warnings: List<String>)

/** Dark and reference pictures: the package's training ones plus any taken on the phone (newest wins). */
class ReferenceStore(private val pkg: ModelPackage) {
    val dark = ArrayList<RefEntry>()
    val ref = ArrayList<RefEntry>()

    init { reset() }

    /** back to only the package's own references */
    fun reset() = synchronized(this) {
        dark.clear(); ref.clear()
        val f = pkg.nFeatures
        for (s in pkg.sets) {
            s.dark?.let { dark += RefEntry(Which.DARK, it, BooleanArray(it.size / f) { true }, s.exposureUs, s.gainDb, false, "training dark (${s.label})", null, 0) }
            s.ref?.let { ref += RefEntry(Which.REF, it, s.refOk ?: BooleanArray(it.size / f) { true }, s.exposureUs, s.gainDb, false, "training ${pkg.referenceName} (${s.label})", null, 0) }
        }
    }

    fun add(e: RefEntry) = synchronized(this) {
        val l = if (e.which == Which.DARK) dark else ref
        l += e
        // keep the 12 newest pictures taken on the phone (the package's own training ones always stay)
        while (l.count { it.live } > 12) l.removeAt(l.indexOfFirst { it.live })
    }

    fun hasLive(which: Which) = synchronized(this) { (if (which == Which.DARK) dark else ref).any { it.live } }

    /** (entry, true if taken at other settings): exact settings first, then the newest live one, then the nearest exposure */
    fun pick(which: Which, e: Double, g: Double): Pair<RefEntry, Boolean>? = synchronized(this) {
        val l = if (which == Which.DARK) dark else ref
        if (l.isEmpty()) return null
        l.lastOrNull { abs(it.exposureUs - e) < 0.5 && abs(it.gainDb - g) < 0.01 }?.let { return it to false }
        l.lastOrNull { it.live }?.let { return it to true }
        return l.minByOrNull { abs(ln(it.exposureUs / e)) }!! to true
    }

    /** dark, reference signal (ref - its dark) scaled to exposure e and gain g, usable mask */
    fun signal(e: Double, g: Double): RefSignal? {
        val (d, dOther) = pick(Which.DARK, e, g) ?: return null
        val (p, pOther) = pick(Which.REF, e, g) ?: return null
        val (dp, _) = pick(Which.DARK, p.exposureUs, p.gainDb) ?: return null
        val k = ((e / p.exposureUs) * Spectral.gainFactor(g, p.gainDb)).toFloat()
        val f = pkg.nFeatures
        val n = p.tiles.size / f
        val sig = FloatArray(p.tiles.size) { (p.tiles[it] - dp.tiles[it]) * k }
        val ok = BooleanArray(n) { i -> p.ok[i] && (0 until f).all { sig[i * f + it] > 0f } }
        val text = buildString {
            append("dark: ").append(d.from)
            if (dOther) append(" (taken at %,.0f µs)".format(d.exposureUs))
            append(" · ${pkg.referenceName}: ").append(p.from)
            if (pOther) append(" (scaled from %,.0f µs)".format(p.exposureUs))
        }
        return RefSignal(d.tiles, sig, ok, text, pOther, listOfNotNull(d.warn, p.warn))
    }
}

enum class State {
    DARK, NO_GLASS, SATURATED, NO_REFERENCE, SETTLING, UNCHECKED, REFERENCE_SAMPLE, CONFLICT, IDENTIFIED, READING,
    NEW_BACKGROUND, UNLIKE, ERROR
}

/** One reading of one frame (what the PC live app's _predict produced). */
data class Reading(
    val state: State,
    val text: String,
    val timeMs: Long = System.currentTimeMillis(),
    val exposureUs: Double = Double.NaN,
    val gainDb: Double = Double.NaN,
    /** light beside the glass ÷ the training light (x1.00 = the same) */
    val light: Double? = null,
    val lightSet: String? = null,
    val surfaceY: Int? = null,
    val surfaceStep: Double? = null,
    val tiles: Int = 0,
    val saturatedTiles: Int = 0,
    val top: String? = null,
    val confidence: Double? = null,
    val classes: List<String> = emptyList(),
    val probs: List<Double> = emptyList(),
    val usedTiles: Int = 0,
    val unsureTiles: Int = 0,
    val predictMs: Double? = null,
    val agree: Int = 0,
    val agreeNeed: Int = 0,
    val meanConfidence: Double? = null,
    val nearest: String? = null,
    val nearestClass: String? = null,
    val dist: Double? = null,
    val shapeNearest: String? = null,
    val shapeDist: Double? = null,
    val refText: String? = null,
    val warnings: List<String> = emptyList(),
)

/** "x1.07": a curve distance (RMS of log ratios) as a typical multiplier, never a percent */
fun distText(d: Double): String = "×%.3f".format(exp(d))

/**
 * Port of the PC live app's reading loop: checks (dark, glass, saturation, curve match vs the
 * pictures the model learned), the model's mean tile probability, and the lock rule
 * (agree_n readings in a row with the same answer and mean confidence >= lock_conf).
 */
class LiveReader(private val pkg: ModelPackage, private val engine: ProbabilityEngine, val refs: ReferenceStore) {
    private val history = ArrayDeque<Reading>()
    private var place: Double? = null
    private val c = pkg.checks
    private val zeros81 = FloatArray(pkg.nFeatures)
    private val zerosBox by lazy { FloatArray(pkg.nTiles * pkg.nFeatures) }

    fun clear() = synchronized(this) { history.clear(); place = null }

    fun recent(): List<Reading> = synchronized(this) { history.toList().asReversed() }

    private fun name(cls: String) = pkg.display(cls)

    private fun curveLabel(set: String, cls: String): String {
        val s = pkg.sets.firstOrNull { it.name == set }?.label ?: set
        val c = if (cls == pkg.referenceKey) pkg.referenceName else name(cls)
        return if (pkg.sets.size > 1) "$c ($s)" else c
    }

    fun read(shot: Shot): Reading = synchronized(this) {
        val e = shot.exposureUs
        val g = shot.gainDb
        val k = (pkg.exposureUs / e) / Spectral.gainFactor(g, pkg.gainDb)
        if (shot.settling) return Reading(State.SETTLING, "Camera settings just changed…", exposureUs = e, gainDb = g)
        val t = pkg.grid.tiles(shot.px, shot.width, shot.height, pkg.box)
        val sat = t.n - t.usable()
        val bgl = pkg.bg?.let { Spectral.bgLevel(shot.px, shot.width, shot.height, it, pkg.saturation) } ?: Double.NaN
        val light18 = if (bgl.isFinite()) bgl * k else null
        var light: Double? = null
        var lightSet: String? = null
        if (light18 != null) {
            pkg.sets.filter { it.light18k.isFinite() && it.light18k > 0 }
                .minByOrNull { abs(ln(max(light18, 1e-6) / it.light18k)) }
                ?.let { lightSet = it.label; light = light18 / it.light18k }
        }
        val (sy, step) = if (pkg.surfX != null && pkg.surfY != null)
            Spectral.surface(shot.px, shot.width, shot.height, pkg.grid, pkg.region, pkg.surfX, pkg.surfY) else (null to null)
        val base = Reading(State.READING, "", exposureUs = e, gainDb = g, light = light, lightSet = lightSet,
            surfaceY = sy, surfaceStep = step, tiles = t.n, saturatedTiles = sat)

        val stop: Pair<State, String>? = when {
            c.minLight != null && light18 != null && pkg.lightMin != null && light18 < c.minLight * pkg.lightMin ->
                State.DARK to "The picture is dark (lens covered or light off)."
            c.minStep != null && step != null && step < c.minStep -> State.NO_GLASS to "No glass found. Put the glass in its place."
            t.usable() < c.minTiles -> State.SATURATED to "The model's box is saturated: lower the exposure."
            else -> null
        }
        if (stop != null) {
            history.clear(); place = null
            return base.copy(state = stop.first, text = stop.second)
        }

        val level = Spectral.level(t) * k
        val moved = place?.let { abs(level / it - 1) > c.moved } ?: false

        // match check: this picture's curve (box ÷ beside the glass) vs the pictures the model learned
        val dkPick = refs.pick(Which.DARK, e, g)
        val dk = dkPick?.first?.tiles ?: zerosBox
        val beside = pkg.bg?.let { Spectral.besideCurve(shot.px, shot.width, shot.height, pkg.grid, it, pkg.darkBg ?: zeros81) }
        val curvesKnown = pkg.sets.any { it.curves.isNotEmpty() } && c.matchOk != null
        var nearestKey: Pair<String, String>? = null
        var dist: Double? = null
        var shapeKey: Pair<String, String>? = null
        var shapeDist: Double? = null
        if (curvesKnown && beside != null && beside.all { it.isFinite() && it > 0f }) {
            val med = Spectral.medianCurve(t, dk)
            val curve = FloatArray(med.size) { med[it] / beside[it] }
            val cn = Spectral.normalized(curve)
            for (s in pkg.sets) for ((cls, v) in s.curves) {
                val d = Spectral.curveDist(curve, v)
                if (dist == null || d < dist) { dist = d; nearestKey = s.name to cls }
                val sd = Spectral.curveDist(cn, Spectral.normalized(v))
                if (shapeDist == null || sd < shapeDist) { shapeDist = sd; shapeKey = s.name to cls }
            }
        }
        var r = base.copy(
            nearest = nearestKey?.let { curveLabel(it.first, it.second) }, nearestClass = nearestKey?.second, dist = dist,
            shapeNearest = shapeKey?.let { curveLabel(it.first, it.second) }, shapeDist = shapeDist,
        )

        val dark: FloatArray
        var sig: FloatArray? = null
        var sigOk: BooleanArray? = null
        if (pkg.inputKind == InputKind.RATIO_REF) {
            val s = refs.signal(e, g)
                ?: return r.copy(state = State.NO_REFERENCE, text = "Take a dark picture (cover the lens) and a ${pkg.referenceName} picture first.")
            dark = s.dark; sig = s.sig; sigOk = s.sigOk
            r = r.copy(refText = s.text, warnings = s.warnings)
        } else {
            dark = dk
            if (dkPick == null) r = r.copy(warnings = listOf("No dark picture yet: take one (cover the lens) for exact readings."))
        }
        val rows = Features.rows(pkg.inputKind, t, e, g, pkg.exposureUs, pkg.gainDb, dark, sig, sigOk, beside)
        if (rows.usable() < c.minTiles)
            return r.copy(state = State.SATURATED, text = "Too few usable tiles (saturated, or the ${pkg.referenceName} reference is saturated).")
        val (x, idx) = rows.packed()
        val t0 = System.nanoTime()
        val p = engine.predict(x, idx.size, rows.f)
        val ms = (System.nanoTime() - t0) / 1e6
        val nc = pkg.classes.size
        val mean = DoubleArray(nc)
        var unsure = 0
        for (i in idx.indices) {
            var best = 0f
            for (j in 0 until nc) { val v = p[i * nc + j]; mean[j] += v.toDouble(); if (v > best) best = v }
            if (best < 0.6f) unsure++
        }
        val used = idx.size.toDouble()
        for (q in 0 until nc) mean[q] = mean[q] / used
        val j = mean.indices.maxByOrNull { mean[it] }!!
        val top = pkg.classes[j]
        r = r.copy(top = top, confidence = mean[j], classes = pkg.classes, probs = mean.toList(), usedTiles = idx.size,
            unsureTiles = unsure, predictMs = ms)

        if (moved) history.clear()
        place = if (place == null || moved) level else 0.8 * place!! + 0.2 * level
        val need = c.agreeN
        val last = history.toList().takeLast(need - 1) + r
        val agree = last.count { it.top == top }
        val mconf = last.filter { it.top == top }.mapNotNull { it.confidence }.average()
        r = r.copy(agree = agree, agreeNeed = need, meanConfidence = mconf)
        val (st, text) = decide(r, agree, mconf, nearestKey, shapeKey, curvesKnown)
        r = r.copy(state = st, text = text)
        history.addLast(r)
        while (history.size > 40) history.removeFirst()
        return r
    }

    private fun decide(r: Reading, agree: Int, mconf: Double, nearest: Pair<String, String>?, shape: Pair<String, String>?, curvesKnown: Boolean): Pair<State, String> {
        val top = r.top!!
        val need = c.agreeN
        fun agreed() = if (agree >= need && mconf >= c.lockConf) State.IDENTIFIED to "$agree readings in a row agree."
        else State.READING to "Reading… $agree of $need readings agree."
        if (!curvesKnown) return agreed()
        if (nearest == null) return State.UNCHECKED to
            "The area beside the glass is saturated, so the match check cannot run (lower the exposure to check the answer)."
        val d = r.dist!!
        if (d <= c.matchOk!!) {
            return when {
                nearest.second == pkg.referenceKey -> State.REFERENCE_SAMPLE to
                    "This looks like the ${pkg.referenceName} glass (curve ${distText(d)} from ${r.nearest}), not a sample."
                nearest.second != top -> State.CONFLICT to "The model says ${name(top)} but the curve is closest to ${r.nearest}."
                else -> agreed()
            }
        }
        if (pkg.inputKind == InputKind.BG_SHAPE && c.shapeOk != null && shape != null && r.shapeDist!! <= c.shapeOk &&
            shape.second != pkg.referenceKey) {
            return if (shape.second != top) State.CONFLICT to
                "Background not seen in training: the model says ${name(top)} but the curve shape is closest to ${r.shapeNearest}."
            else State.NEW_BACKGROUND to
                "Background not seen in training: answer from the curve shape only (closest shape ${r.shapeNearest}, ${distText(r.shapeDist)}; $agree of $need readings agree). A likely answer, not a confirmed one."
        }
        return State.UNLIKE to
            "The curve is ${distText(d)} away from every picture this model learned (nearest: ${r.nearest}). Not a trained sample, or the set-up differs (background, light, glass position)."
    }
}

/**
 * Averages [n] frames of the model's box into a dark or reference picture (restarts if the
 * exposure or gain changes; skips frames taken while settings were changing).
 */
class RefCapture(val which: Which, val n: Int = 10, private val pkg: ModelPackage) {
    private var sum: DoubleArray? = null
    private var ok: BooleanArray? = null
    private var e = Double.NaN
    private var g = Double.NaN
    var got = 0; private set
    private var lastShot: Shot? = null

    /** returns the finished entry after the n-th frame, else null */
    fun add(shot: Shot): RefEntry? {
        if (shot.settling) return null
        if (got > 0 && (abs(shot.exposureUs - e) > 0.5 || abs(shot.gainDb - g) > 0.01)) { sum = null; ok = null; got = 0 }
        val t = pkg.grid.tiles(shot.px, shot.width, shot.height, pkg.box)
        if (sum == null) { sum = DoubleArray(t.v.size); ok = BooleanArray(t.n) { true }; e = shot.exposureUs; g = shot.gainDb }
        val s = sum!!
        for (i in t.v.indices) s[i] = s[i] + t.v[i].toDouble()
        for (i in 0 until t.n) ok!![i] = ok!![i] && t.ok[i]
        got++
        lastShot = shot
        if (got < n) return null
        val tiles = FloatArray(s.size) { (s[it] / got).toFloat() }
        return RefEntry(which, tiles, ok!!, e, g, true, "taken on the phone ${clock()} ($got frames)", warning(tiles, ok!!, shot))
    }

    private fun clock() = java.text.SimpleDateFormat("HH:mm:ss", java.util.Locale.US).format(java.util.Date())

    private fun warning(tiles: FloatArray, ok: BooleanArray, shot: Shot): String? {
        val k = (pkg.exposureUs / shot.exposureUs) / Spectral.gainFactor(shot.gainDb, pkg.gainDb)
        val bgl = pkg.bg?.let { Spectral.bgLevel(shot.px, shot.width, shot.height, it, pkg.saturation) } ?: Double.NaN
        val lm = pkg.lightMin
        var w: String? = null
        if (which == Which.DARK) {
            if (lm != null && (bgl.isNaN() || bgl * k / lm > 0.05)) w = "There is light beside the glass: was the lens covered?"
            return w
        }
        if (pkg.surfX != null && pkg.surfY != null && pkg.checks.minStep != null) {
            val (_, step) = Spectral.surface(shot.px, shot.width, shot.height, pkg.grid, pkg.region, pkg.surfX, pkg.surfY)
            if (step < pkg.checks.minStep) w = "No glass found while taking the ${pkg.referenceName} picture."
        }
        val refCurves = pkg.sets.mapNotNull { it.curves[pkg.referenceKey] }
        if (w == null && refCurves.isNotEmpty() && pkg.bg != null && ok.any { it }) {
            val beside = Spectral.besideCurve(shot.px, shot.width, shot.height, pkg.grid, pkg.bg, pkg.darkBg ?: FloatArray(pkg.nFeatures))
            if (beside.all { it.isFinite() && it > 0f }) {
                val med = Spectral.medianCurve(TileSet(ok.size, pkg.nFeatures, tiles, ok), null)
                val curve = FloatArray(med.size) { med[it] / beside[it] }
                val d = refCurves.minOf { Spectral.curveDist(curve, it) }
                if (d > 0.05) w = "This ${pkg.referenceName} reads ${distText(d)} away from the training ${pkg.referenceName} pictures: is it the ${pkg.referenceName} glass, or a new background?"
            }
        }
        val satCount = ok.count { !it }
        if (satCount > ok.size / 5) w = "$satCount of ${ok.size} ${pkg.referenceName} tiles are saturated: lower the exposure."
        return w
    }
}
