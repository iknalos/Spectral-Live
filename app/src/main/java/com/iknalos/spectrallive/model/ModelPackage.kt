package com.iknalos.spectrallive.model

import com.iknalos.spectrallive.spectral.Box
import com.iknalos.spectrallive.spectral.Grid
import com.iknalos.spectrallive.spectral.InputKind
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.ZipInputStream

class ModelException(msg: String) : IOException(msg)

/** One reference set the model was trained with (e.g. "black background"): dark + reference tiles + curves. */
class RefSet(
    val name: String,
    val label: String,
    val exposureUs: Double,
    val gainDb: Double,
    val light18k: Double,
    val dark: FloatArray?,          // n x f
    val ref: FloatArray?,           // n x f
    val refOk: BooleanArray?,
    val curves: Map<String, FloatArray>,
)

class Checks(
    val minStep: Double?,
    val minLight: Double?,
    val matchOk: Double?,
    val shapeOk: Double?,
    val agreeN: Int,
    val lockConf: Double,
    val moved: Double,
    val minTiles: Int,
    val intervalS: Double,
)

/**
 * A model package (.zip, see docs/MODEL_FORMAT.md): the ONNX classifier + how to make its rows
 * from a camera frame + the checks of the PC live app. Loaded fully into memory.
 */
class ModelPackage(
    val json: JSONObject,
    val onnx: ByteArray,
    val selftest: JSONObject?,
    private val files: Map<String, ByteArray>,
    val fileName: String,
) {
    val name: String = json.optString("name", fileName)
    val created: String = json.optString("created", "")
    val classes: List<String> = json.getJSONArray("classes").strings()
    val displayNames: Map<String, String> = json.optJSONObject("display_names")?.let { o -> o.keys().asSequence().associateWith { o.getString(it) } } ?: emptyMap()
    val estimatorName: String = json.optJSONObject("estimator")?.optString("name") ?: ""
    val estimatorKind: String = json.optJSONObject("estimator")?.optString("kind") ?: ""

    private val onnxInfo = json.getJSONObject("onnx")
    val inputName: String = onnxInfo.optString("input", "X")
    val outputName: String = onnxInfo.optString("output", "probabilities")
    val nFeatures: Int = onnxInfo.optInt("n_features", 81)

    private val input = json.getJSONObject("input")
    val inputKind: InputKind = InputKind.of(input.getString("kind"))
    val inputLabel: String = input.optString("name", inputKind.id)
    val referenceName: String = input.optString("reference_name", "reference").ifBlank { "reference" }

    private val cam = json.getJSONObject("camera")
    val pixelFormat: String = cam.optString("pixel_format", "Mono12")
    val saturation: Int = cam.optInt("saturation", 4095)
    val exposureUs: Double = cam.getDouble("exposure_us")
    val gainDb: Double = cam.optDouble("gain_db", 0.0)
    val blackLevel: Double? = if (cam.isNull("black_level") || !cam.has("black_level")) null else cam.getDouble("black_level")

    private val geo = json.getJSONObject("geometry")
    val grid: Grid = geo.getJSONArray("origin").ints().let { Grid(geo.optInt("tile", 9), it[0], it[1], saturation) }
    val region: Box = Box.of(geo.getJSONArray("region").ints())
    val box: Box = Box.of(geo.getJSONArray("box").ints())
    val bg: Box? = geo.optJSONArray("bg")?.let { Box.of(it.ints()) }
    val surfX: IntArray? = geo.optJSONArray("surface_x")?.ints()?.toIntArray()
    val surfY: IntArray? = geo.optJSONArray("surface_y")?.ints()?.toIntArray()

    val checks: Checks = json.optJSONObject("checks").let { c ->
        fun d(k: String, def: Double?): Double? = if (c == null || !c.has(k)) def else if (c.isNull(k)) null else c.getDouble(k)
        Checks(
            minStep = d("min_step", null), minLight = d("min_light", null), matchOk = d("match_ok", null),
            shapeOk = d("shape_ok", null), agreeN = c?.optInt("agree_n", 5) ?: 5, lockConf = c?.optDouble("lock_conf", 0.8) ?: 0.8,
            moved = c?.optDouble("moved", 0.03) ?: 0.03, minTiles = c?.optInt("min_tiles", 100) ?: 100,
            intervalS = c?.optDouble("reading_interval_s", 0.4) ?: 0.4,
        )
    }

    val nTiles: Int = grid.tileCount(box)

    private val refs = json.optJSONObject("references")
    val darkBg: FloatArray? = refs?.optString("dark_bg")?.takeIf { it.isNotEmpty() }?.let { npyFloats(it, nFeatures) }
    val lightMin: Double? = refs?.let { if (it.has("light_min") && !it.isNull("light_min")) it.getDouble("light_min") else null }
    val referenceKey: String = refs?.optString("reference_key", "P")?.ifBlank { "P" } ?: "P"
    val sets: List<RefSet> = refs?.optJSONArray("sets")?.let { arr ->
        (0 until arr.length()).map { i ->
            val s = arr.getJSONObject(i)
            val curves = s.optJSONObject("curves")?.let { c ->
                c.keys().asSequence().associateWith { k -> c.getJSONArray(k).floats() }
            } ?: emptyMap()
            RefSet(
                name = s.getString("name"),
                label = s.optString("label", s.getString("name")),
                exposureUs = s.getDouble("exposure_us"),
                gainDb = s.optDouble("gain_db", gainDb),
                light18k = s.optDouble("light18k", Double.NaN),
                dark = s.optString("dark").takeIf { it.isNotEmpty() }?.let { npyFloats(it, nTiles * nFeatures) },
                ref = s.optString("ref").takeIf { it.isNotEmpty() }?.let { npyFloats(it, nTiles * nFeatures) },
                refOk = s.optString("ref_ok").takeIf { it.isNotEmpty() }?.let { npyBools(it, nTiles) },
                curves = curves,
            )
        }
    } ?: emptyList()

    /** validation numbers from training, e.g. accuracy / confidence */
    val validation: JSONObject? = json.optJSONObject("validation")

    fun display(cls: String): String = displayNames[cls] ?: cls

    init {
        if (json.optString("format") != "spectral-live-model")
            throw ModelException("This file is not a Spectral Live model (model.json format is '${json.optString("format")}')")
        if (json.optInt("format_version", 0) > 1)
            throw ModelException("This model needs a newer app (format ${json.optInt("format_version")}); update the app")
        if (classes.size < 2) throw ModelException("The model lists fewer than two classes")
        if (nFeatures != grid.f) throw ModelException("The model expects $nFeatures values per tile but the grid gives ${grid.f}")
        if (nTiles <= 0) throw ModelException("The model's box holds no whole tiles")
    }

    private fun npyFloats(path: String, expect: Int): FloatArray {
        val b = files[path] ?: throw ModelException("The package is missing $path")
        val a = Npy.read(b)
        val out = a.floats ?: throw ModelException("$path is not a float array")
        if (out.size != expect) throw ModelException("$path has ${out.size} values, expected $expect")
        return out
    }

    private fun npyBools(path: String, expect: Int): BooleanArray {
        val b = files[path] ?: throw ModelException("The package is missing $path")
        val a = Npy.read(b)
        val out = a.bools ?: a.floats?.let { f -> BooleanArray(f.size) { f[it] != 0f } } ?: throw ModelException("$path is not a mask")
        if (out.size != expect) throw ModelException("$path has ${out.size} values, expected $expect")
        return out
    }

    companion object {
        fun read(stream: InputStream, fileName: String): ModelPackage {
            val files = HashMap<String, ByteArray>()
            ZipInputStream(stream).use { zip ->
                while (true) {
                    val e = zip.nextEntry ?: break
                    if (e.isDirectory) continue
                    val name = e.name.replace('\\', '/').removePrefix("./")
                    val out = ByteArrayOutputStream()
                    val buf = ByteArray(64 * 1024)
                    var total = 0L
                    while (true) {
                        val n = zip.read(buf)
                        if (n < 0) break
                        total += n
                        if (total > 200L shl 20) throw ModelException("$name inside the package is too big (over 200 MB)")
                        out.write(buf, 0, n)
                    }
                    files[name] = out.toByteArray()
                }
            }
            // allow the files to sit in one top folder inside the zip
            val prefix = files.keys.firstOrNull { it.endsWith("model.json") }?.removeSuffix("model.json")
                ?: throw ModelException("$fileName is not a model package (no model.json inside)")
            val f = files.mapKeys { it.key.removePrefix(prefix) }
            val json = JSONObject(String(f["model.json"]!!, Charsets.UTF_8))
            if (json.optString("format") != "spectral-live-model")
                throw ModelException("$fileName is not a Spectral Live model (model.json format '${json.optString("format")}')")
            if (json.optInt("format_version", 0) > 1)
                throw ModelException("This model needs a newer app (format ${json.optInt("format_version")}); update the app")
            val onnxFile = json.optJSONObject("onnx")?.optString("file", "model.onnx") ?: "model.onnx"
            val onnx = f[onnxFile] ?: throw ModelException("The package is missing $onnxFile")
            val st = json.optString("selftest", "selftest.json").let { f[it] }?.let { JSONObject(String(it, Charsets.UTF_8)) }
            return ModelPackage(json, onnx, st, f, fileName)
        }

        fun read(file: File): ModelPackage = file.inputStream().buffered().use { read(it, file.name) }
        fun read(bytes: ByteArray, fileName: String): ModelPackage = read(ByteArrayInputStream(bytes), fileName)
    }
}

fun JSONArray.strings(): List<String> = (0 until length()).map { getString(it) }
fun JSONArray.ints(): List<Int> = (0 until length()).map { getInt(it) }
fun JSONArray.floats(): FloatArray = FloatArray(length()) { if (isNull(it)) Float.NaN else getDouble(it).toFloat() }
fun JSONArray.bools(): BooleanArray = BooleanArray(length()) { getBoolean(it) }

/** Minimal NumPy .npy reader: little-endian float32/float64/bool/uint8/int16/uint16/int32, C order. */
class Npy(val shape: IntArray, val floats: FloatArray?, val bools: BooleanArray?) {
    companion object {
        fun read(b: ByteArray): Npy {
            if (b.size < 10 || b[0] != 0x93.toByte() || String(b, 1, 5, Charsets.US_ASCII) != "NUMPY")
                throw ModelException("not a .npy file")
            val major = b[6].toInt()
            val hlen: Int
            val start: Int
            if (major == 1) {
                hlen = (b[8].toInt() and 0xFF) or ((b[9].toInt() and 0xFF) shl 8); start = 10
            } else {
                hlen = ByteBuffer.wrap(b, 8, 4).order(ByteOrder.LITTLE_ENDIAN).int; start = 12
            }
            val header = String(b, start, hlen, Charsets.US_ASCII)
            val descr = Regex("'descr':\\s*'([^']+)'").find(header)?.groupValues?.get(1) ?: throw ModelException("npy: no dtype")
            if (Regex("'fortran_order':\\s*True").containsMatchIn(header)) throw ModelException("npy: Fortran order not supported")
            val shape = Regex("'shape':\\s*\\(([^)]*)\\)").find(header)?.groupValues?.get(1)
                ?.split(',')?.map { it.trim() }?.filter { it.isNotEmpty() }?.map { it.toInt() }?.toIntArray() ?: intArrayOf()
            val count = shape.fold(1) { a, v -> a * v }
            val data = ByteBuffer.wrap(b, start + hlen, b.size - start - hlen).order(ByteOrder.LITTLE_ENDIAN)
            return when (descr) {
                "<f4" -> Npy(shape, FloatArray(count) { data.float }, null)
                "<f8" -> Npy(shape, FloatArray(count) { data.double.toFloat() }, null)
                "|b1", "|u1" -> Npy(shape, null, BooleanArray(count) { data.get().toInt() != 0 })
                "<i2" -> Npy(shape, FloatArray(count) { data.short.toFloat() }, null)
                "<u2" -> Npy(shape, FloatArray(count) { (data.short.toInt() and 0xFFFF).toFloat() }, null)
                "<i4" -> Npy(shape, FloatArray(count) { data.int.toFloat() }, null)
                else -> throw ModelException("npy dtype $descr not supported")
            }
        }
    }
}
