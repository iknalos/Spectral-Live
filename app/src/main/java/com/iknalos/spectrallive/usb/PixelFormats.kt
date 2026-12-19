package com.iknalos.spectrallive.usb

/** GenICam PFNC pixel format codes the app understands, and unpacking to 12-bit counts. */
object Pfnc {
    const val MONO8 = 0x01080001
    const val MONO10 = 0x01100003
    const val MONO12 = 0x01100005
    const val MONO16 = 0x01100007
    const val MONO10P = 0x010A0046
    const val MONO12P = 0x010C0047
    const val MONO12_PACKED = 0x010C0006

    fun name(pf: Int): String = when (pf) {
        MONO8 -> "Mono8"
        MONO10 -> "Mono10"
        MONO12 -> "Mono12"
        MONO16 -> "Mono16"
        MONO10P -> "Mono10p"
        MONO12P -> "Mono12p"
        MONO12_PACKED -> "Mono12Packed"
        else -> "0x%08X".format(pf)
    }
}

/** bits per pixel from the PFNC code (bits 16-23) */
fun bitsPerPixel(pf: Int): Int = (pf ushr 16) and 0xFF

/**
 * Unpacks [raw] into 12-bit counts (0..4095), row by row, into [out] (width*height).
 * Mono8 is scaled x16 (the models learned 12-bit); Mono10 x4; Mono16 /16.
 * Returns false for a format it cannot unpack.
 */
fun unpackTo12(pf: Int, raw: ByteArray, validBytes: Int, width: Int, height: Int, out: ShortArray): Boolean {
    val n = width * height
    when (pf) {
        Pfnc.MONO12, Pfnc.MONO10, Pfnc.MONO16 -> {
            val shift = when (pf) { Pfnc.MONO10 -> 2; Pfnc.MONO16 -> -4; else -> 0 }
            val count = minOf(n, validBytes / 2)
            var j = 0
            for (i in 0 until count) {
                var v = (raw[j].toInt() and 0xFF) or ((raw[j + 1].toInt() and 0xFF) shl 8)
                v = if (shift >= 0) v shl shift else v ushr -shift
                out[i] = (v and 0x0FFF).toShort()
                j += 2
            }
            return true
        }
        Pfnc.MONO8 -> {
            val count = minOf(n, validBytes)
            for (i in 0 until count) out[i] = ((raw[i].toInt() and 0xFF) shl 4).toShort()
            return true
        }
        Pfnc.MONO12P -> {
            // two pixels in three bytes, LSB first: p0 = b0 | (b1 & 0x0F) << 8, p1 = b1 >> 4 | b2 << 4
            var i = 0
            var j = 0
            while (i + 1 < n && j + 2 < validBytes) {
                val b0 = raw[j].toInt() and 0xFF
                val b1 = raw[j + 1].toInt() and 0xFF
                val b2 = raw[j + 2].toInt() and 0xFF
                out[i] = (b0 or ((b1 and 0x0F) shl 8)).toShort()
                out[i + 1] = ((b1 ushr 4) or (b2 shl 4)).toShort()
                i += 2; j += 3
            }
            if (i < n && j + 1 < validBytes) out[i] = ((raw[j].toInt() and 0xFF) or ((raw[j + 1].toInt() and 0x0F) shl 8)).toShort()
            return true
        }
        Pfnc.MONO12_PACKED -> {
            // GigE layout: p0 = b0 << 4 | b1 & 0x0F, p1 = b2 << 4 | b1 >> 4
            var i = 0
            var j = 0
            while (i + 1 < n && j + 2 < validBytes) {
                val b0 = raw[j].toInt() and 0xFF
                val b1 = raw[j + 1].toInt() and 0xFF
                val b2 = raw[j + 2].toInt() and 0xFF
                out[i] = ((b0 shl 4) or (b1 and 0x0F)).toShort()
                out[i + 1] = ((b2 shl 4) or (b1 ushr 4)).toShort()
                i += 2; j += 3
            }
            return true
        }
        Pfnc.MONO10P -> {
            // four pixels in five bytes, LSB first; scaled x4 to 12-bit
            var i = 0
            var bit = 0L
            var acc = 0L
            var j = 0
            while (i < n) {
                while (bit < 10 && j < validBytes) { acc = acc or ((raw[j].toLong() and 0xFF) shl bit.toInt()); bit += 8; j++ }
                if (bit < 10) break
                out[i++] = (((acc and 0x3FF).toInt()) shl 2).toShort()
                acc = acc ushr 10; bit -= 10
            }
            return true
        }
        else -> return false
    }
}
