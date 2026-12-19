package com.iknalos.spectrallive.io

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import com.iknalos.spectrallive.spectral.Reading
import java.io.File
import java.io.OutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Where the app saves files the user wants to keep: pictures in Pictures/SpectralLive,
 * readings and diagnostics in Download/SpectralLive (Android 10+, no permission needed).
 * On Android 9 the files go to the app's own folder on the phone storage instead.
 */
object Storage {
    const val FOLDER = "SpectralLive"

    class Saved(val uri: Uri?, val where: String)

    fun stamp(t: Long = System.currentTimeMillis()): String = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date(t))

    fun savePicture(context: Context, name: String, mime: String, write: (OutputStream) -> Unit): Saved =
        save(context, name, mime, Environment.DIRECTORY_PICTURES, picture = true, write)

    fun saveDocument(context: Context, name: String, mime: String, write: (OutputStream) -> Unit): Saved =
        save(context, name, mime, Environment.DIRECTORY_DOWNLOADS, picture = false, write)

    private fun save(context: Context, name: String, mime: String, dir: String, picture: Boolean, write: (OutputStream) -> Unit): Saved {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, name)
                put(MediaStore.MediaColumns.MIME_TYPE, mime)
                put(MediaStore.MediaColumns.RELATIVE_PATH, "$dir/$FOLDER")
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
            val collection = if (picture) MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
            else MediaStore.Downloads.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
            val r = context.contentResolver
            val uri = r.insert(collection, values) ?: throw IllegalStateException("Android refused to create $name")
            try {
                // flush the buffer before the stream closes: without it anything under 64 KB (the
                // Diagnostics text) was lost and bigger files lost their last part
                r.openOutputStream(uri)?.use { raw -> raw.buffered(1 shl 16).let { b -> write(b); b.flush() } }
                    ?: throw IllegalStateException("cannot write $name")
                values.clear()
                values.put(MediaStore.MediaColumns.IS_PENDING, 0)
                r.update(uri, values, null, null)
            } catch (e: Exception) {
                r.delete(uri, null, null)
                throw e
            }
            return Saved(uri, "$dir/$FOLDER/$name")
        }
        val folder = File(context.getExternalFilesDir(dir), FOLDER).apply { mkdirs() }
        val f = File(folder, name)
        f.outputStream().buffered(1 shl 16).use(write)
        return Saved(Uri.fromFile(f), f.absolutePath)
    }
}

/** Every reading since the model was loaded, for "Save readings (CSV)". */
class ReadingsLog(private val cap: Int = 20000) {
    private val rows = ArrayDeque<String>()
    val size get() = synchronized(this) { rows.size }

    fun add(r: Reading, displayName: (String) -> String) = synchronized(this) {
        rows.addLast(row(r, displayName))
        while (rows.size > cap) rows.removeFirst()
    }

    fun clear() = synchronized(this) { rows.clear() }

    fun write(out: OutputStream) {
        val copy = synchronized(this) { rows.toList() }
        val w = out.bufferedWriter()
        w.write(HEADER); w.write("\n")
        for (r in copy) { w.write(r); w.write("\n") }
        w.flush()
    }

    companion object {
        const val HEADER = "time,state,answer,confidence,agree,agree_needed,exposure_us,gain_db,light_x_training,usable_tiles," +
            "box_tiles,saturated_tiles,nearest_curve,curve_distance_x,text"

        private val time = SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.US)

        private fun q(s: String?): String = if (s == null) "" else "\"" + s.replace("\"", "\"\"") + "\""
        private fun d(v: Double?, fmt: String) = if (v == null || v.isNaN()) "" else fmt.format(Locale.US, v)

        fun row(r: Reading, displayName: (String) -> String): String = listOf(
            synchronized(time) { time.format(Date(r.timeMs)) },
            r.state.name.lowercase(),
            q(r.top?.let(displayName)),
            d(r.confidence, "%.4f"),
            if (r.agreeNeed > 0) r.agree.toString() else "",
            if (r.agreeNeed > 0) r.agreeNeed.toString() else "",
            d(r.exposureUs, "%.1f"),
            d(r.gainDb, "%.3f"),
            d(r.light, "%.4f"),
            if (r.usedTiles > 0) r.usedTiles.toString() else "",
            if (r.tiles > 0) r.tiles.toString() else "",
            if (r.tiles > 0) r.saturatedTiles.toString() else "",
            q(r.nearest),
            d(r.dist?.let { kotlin.math.exp(it) }, "%.4f"),
            q(r.text),
        ).joinToString(",")
    }
}
