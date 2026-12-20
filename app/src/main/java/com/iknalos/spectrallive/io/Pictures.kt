package com.iknalos.spectrallive.io

import com.iknalos.spectrallive.spectral.Box
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** A downsampled 8-bit view of part of the sensor, for the screen only (the model always reads raw counts). */
class DisplayImage(
    val width: Int, val height: Int, val argb: IntArray, val crop: Box, val step: Int,
    /** brightest pixel in the crop (12-bit count) and how many pixels are saturated */
    val brightest: Int, val saturatedPixels: Int,
)

object Pictures {
    /**
     * Block-averages [crop] by [step] pixels, auto levels (99.5th percentile of the unsaturated
     * blocks = white), saturated blocks white. Same look as the PC live page.
     */
    fun display(px: ShortArray, width: Int, height: Int, crop: Box, step: Int, saturation: Int = 4095): DisplayImage {
        val y0 = crop.y0.coerceIn(0, height)
        val y1 = crop.y1.coerceIn(y0, height)
        val x0 = crop.x0.coerceIn(0, width)
        val x1 = crop.x1.coerceIn(x0, width)
        val w = (x1 - x0) / step
        val h = (y1 - y0) / step
        val mean = IntArray(w * h)
        val sat = BooleanArray(w * h)
        val hist = IntArray(saturation + 2)
        var unsat = 0
        var brightest = 0
        var satPx = 0
        val area = step * step
        for (by in 0 until h) for (bx in 0 until w) {
            var sum = 0
            var mx = 0
            for (dy in 0 until step) {
                val row = (y0 + by * step + dy) * width + x0 + bx * step
                for (dx in 0 until step) {
                    val v = px[row + dx].toInt() and 0xFFFF
                    sum += v
                    if (v > mx) mx = v
                    if (v >= saturation) satPx++
                }
            }
            val i = by * w + bx
            mean[i] = sum / area
            if (mx > brightest) brightest = mx
            if (mx >= saturation) sat[i] = true
            else { hist[mean[i].coerceAtMost(saturation)]++; unsat++ }
        }
        var top = saturation
        if (unsat > 0) {
            val target = (unsat * 0.995).toInt()
            var c = 0
            for (v in hist.indices) { c += hist[v]; if (c > target) { top = v; break } }
        }
        val scale = 255.0 / top.coerceAtLeast(1)
        val out = IntArray(w * h) { i ->
            val g = if (sat[i]) 255 else (mean[i] * scale).toInt().coerceIn(0, 255)
            (0xFF shl 24) or (g shl 16) or (g shl 8) or g
        }
        return DisplayImage(w, h, out, Box(y0, y0 + h * step, x0, x0 + w * step), step, brightest, satPx)
    }

    /** brightest pixel and saturated-pixel count inside [b] (the model's box): what exposure should keep unsaturated */
    fun boxStats(px: ShortArray, width: Int, height: Int, b: Box, saturation: Int = 4095): Pair<Int, Int> {
        var top = 0
        var sat = 0
        for (y in b.y0.coerceIn(0, height) until b.y1.coerceIn(0, height)) {
            val row = y * width
            for (x in b.x0.coerceIn(0, width) until b.x1.coerceIn(0, width)) {
                val v = px[row + x].toInt() and 0xFFFF
                if (v > top) top = v
                if (v >= saturation) sat++
            }
        }
        return top to sat
    }

    /**
     * Writes a 16-bit grayscale TIFF with the 12-bit counts multiplied by 16, the way pylon saves
     * 12-bit pictures, so the PC tools read them unchanged (twooil.read12 divides by 16 again).
     * [description] goes into the TIFF ImageDescription tag (JSON with exposure, gain, ...).
     */
    fun writeTiff16(out: OutputStream, px: ShortArray, width: Int, height: Int, description: String) {
        val desc = (description + "\u0000").toByteArray(Charsets.UTF_8)
        val nTags = 11
        val ifdOffset = 8
        val ifdSize = 2 + nTags * 12 + 4
        val descOffset = ifdOffset + ifdSize
        val resOffset = descOffset + desc.size + (desc.size and 1)
        val dataOffset = resOffset + 16
        val dataBytes = width * height * 2
        val head = ByteBuffer.allocate(dataOffset).order(ByteOrder.LITTLE_ENDIAN)
        head.put('I'.code.toByte()).put('I'.code.toByte()).putShort(42).putInt(ifdOffset)
        head.putShort(nTags.toShort())
        fun tag(id: Int, type: Int, count: Int, value: Int) {
            head.putShort(id.toShort()).putShort(type.toShort()).putInt(count)
            if (type == 3 && count == 1) head.putShort(value.toShort()).putShort(0) else head.putInt(value)
        }
        tag(256, 4, 1, width)                 // ImageWidth
        tag(257, 4, 1, height)                // ImageLength
        tag(258, 3, 1, 16)                    // BitsPerSample
        tag(259, 3, 1, 1)                     // Compression: none
        tag(262, 3, 1, 1)                     // Photometric: black is zero
        tag(270, 2, desc.size, descOffset)    // ImageDescription
        tag(273, 4, 1, dataOffset)            // StripOffsets
        tag(277, 3, 1, 1)                     // SamplesPerPixel
        tag(278, 4, 1, height)                // RowsPerStrip
        tag(279, 4, 1, dataBytes)             // StripByteCounts
        tag(282, 5, 1, resOffset)             // XResolution (rational)
        head.putInt(0)                        // no next IFD
        head.put(desc)
        if (desc.size and 1 == 1) head.put(0)
        head.putInt(72).putInt(1).putInt(72).putInt(1)
        out.write(head.array())
        val row = ByteBuffer.allocate(width * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (y in 0 until height) {
            row.clear()
            val o = y * width
            for (x in 0 until width) row.putShort(((px[o + x].toInt() and 0x0FFF) shl 4).toShort())
            out.write(row.array())
        }
        out.flush()
    }

    /** A grayscale picture read from a TIFF, as 12-bit counts. */
    class Picture(val width: Int, val height: Int, val px: ShortArray, val description: String?, val note: String)

    /**
     * Reads an uncompressed grayscale TIFF (8 or 16 bit, strips, either byte order: what pylon and
     * this app save) to 12-bit counts with the PC tools' rule (twooil.read12): 16-bit with the low
     * 4 bits all zero = pylon's x16 → divide by 16; 8-bit → x16; anything else as is.
     */
    fun readTiff(bytes: ByteArray): Picture {
        if (bytes.size < 8) throw IllegalArgumentException("not a TIFF file")
        val order = when {
            bytes[0] == 'I'.code.toByte() && bytes[1] == 'I'.code.toByte() -> ByteOrder.LITTLE_ENDIAN
            bytes[0] == 'M'.code.toByte() && bytes[1] == 'M'.code.toByte() -> ByteOrder.BIG_ENDIAN
            else -> throw IllegalArgumentException("not a TIFF file")
        }
        val b = ByteBuffer.wrap(bytes).order(order)
        if (b.getShort(2).toInt() != 42) throw IllegalArgumentException("not a classic TIFF (BigTIFF is not supported)")
        val ifd = b.getInt(4)
        val n = b.getShort(ifd).toInt() and 0xFFFF
        val tags = HashMap<Int, IntArray>()
        var desc: String? = null
        for (i in 0 until n) {
            val e = ifd + 2 + i * 12
            val id = b.getShort(e).toInt() and 0xFFFF
            val type = b.getShort(e + 2).toInt() and 0xFFFF
            val count = b.getInt(e + 4)
            val size = when (type) { 1, 2, 6, 7 -> 1; 3, 8 -> 2; 4, 9, 11 -> 4; 5, 10, 12 -> 8; else -> 1 }
            val total = size.toLong() * count
            val at = if (total <= 4) e + 8 else b.getInt(e + 8)
            if (id == 270 && type == 2) {
                desc = String(bytes, at, (count - 1).coerceAtLeast(0), Charsets.UTF_8).trimEnd('\u0000')
                continue
            }
            if (type != 3 && type != 4) continue
            if (count > 1_000_000) continue
            tags[id] = IntArray(count) { k -> if (type == 3) b.getShort(at + 2 * k).toInt() and 0xFFFF else b.getInt(at + 4 * k) }
        }
        fun one(id: Int, def: Int? = null) = tags[id]?.get(0) ?: def ?: throw IllegalArgumentException("TIFF tag $id missing")
        val w = one(256)
        val h = one(257)
        val bits = one(258, 1)
        val spp = one(277, 1)
        val comp = one(259, 1)
        if (comp != 1) throw IllegalArgumentException("compressed TIFF (method $comp) is not supported; save it uncompressed")
        if (bits != 8 && bits != 16) throw IllegalArgumentException("$bits-bit TIFF is not supported (8 or 16 bit only)")
        if (w <= 0 || h <= 0 || w.toLong() * h > 32_000_000) throw IllegalArgumentException("picture size ${w}x$h is not supported (at most 32 megapixels)")
        val offs = tags[273] ?: throw IllegalArgumentException("TIFF has no strips (tiled TIFF is not supported)")
        val counts = tags[279]
        val bpp = bits / 8 * spp
        val raw = ByteArray(w * h * bpp)
        var pos = 0
        for (s in offs.indices) {
            val len = minOf(counts?.getOrNull(s) ?: (raw.size - pos), raw.size - pos, bytes.size - offs[s])
            if (len <= 0) break
            System.arraycopy(bytes, offs[s], raw, pos, len)
            pos += len
        }
        if (pos < raw.size) throw IllegalArgumentException("TIFF is shorter than its picture size")
        val px = ShortArray(w * h)
        val rb = ByteBuffer.wrap(raw).order(order)
        var low4 = 0
        for (i in 0 until w * h) {
            val v = if (bits == 16) rb.getShort(i * bpp).toInt() and 0xFFFF else (raw[i * bpp].toInt() and 0xFF)
            px[i] = v.toShort()
            low4 = low4 or v
        }
        val note: String
        if (bits == 16 && low4 and 15 == 0) {
            for (i in px.indices) px[i] = ((px[i].toInt() and 0xFFFF) shr 4).toShort()
            note = "16-bit x16 (pylon style) → 12-bit"
        } else if (bits == 8) {
            for (i in px.indices) px[i] = ((px[i].toInt() and 0xFF) * 16).toShort()
            note = "8-bit → x16"
        } else note = "16-bit counts used as they are"
        if (spp > 1) return Picture(w, h, px, desc, "$note (first channel of $spp)")
        return Picture(w, h, px, desc, note)
    }
}
