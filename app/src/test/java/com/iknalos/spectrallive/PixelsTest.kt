package com.iknalos.spectrallive

import com.iknalos.spectrallive.io.Pictures
import com.iknalos.spectrallive.spectral.Box
import com.iknalos.spectrallive.usb.Pfnc
import com.iknalos.spectrallive.usb.unpackTo12
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.random.Random

class PixelsTest {
    private val w = 10
    private val h = 3
    private val values = IntArray(w * h) { Random(it).nextInt(4096) }.also { it[0] = 0; it[1] = 4095 }

    @Test
    fun mono12() {
        val raw = ByteBuffer.allocate(w * h * 2).order(ByteOrder.LITTLE_ENDIAN).apply { values.forEach { putShort(it.toShort()) } }.array()
        val out = ShortArray(w * h)
        assertTrue(unpackTo12(Pfnc.MONO12, raw, raw.size, w, h, out))
        assertArrayEquals(values, out.map { it.toInt() }.toIntArray())
    }

    @Test
    fun mono12p() {
        // PFNC: p0 = b0 | (b1 & 15) << 8 ; p1 = (b1 >> 4) | b2 << 4
        val raw = ByteArray(w * h * 3 / 2)
        for (i in 0 until w * h step 2) {
            val a = values[i]; val b = values[i + 1]; val o = i / 2 * 3
            raw[o] = a.toByte(); raw[o + 1] = ((a shr 8) or ((b and 15) shl 4)).toByte(); raw[o + 2] = (b shr 4).toByte()
        }
        val out = ShortArray(w * h)
        assertTrue(unpackTo12(Pfnc.MONO12P, raw, raw.size, w, h, out))
        assertArrayEquals(values, out.map { it.toInt() }.toIntArray())
    }

    @Test
    fun mono12Packed() {
        // GigE Vision: b0 = p0 >> 4, b1 = (p0 & 15) | (p1 & 15) << 4, b2 = p1 >> 4
        val raw = ByteArray(w * h * 3 / 2)
        for (i in 0 until w * h step 2) {
            val a = values[i]; val b = values[i + 1]; val o = i / 2 * 3
            raw[o] = (a shr 4).toByte(); raw[o + 1] = ((a and 15) or ((b and 15) shl 4)).toByte(); raw[o + 2] = (b shr 4).toByte()
        }
        val out = ShortArray(w * h)
        assertTrue(unpackTo12(Pfnc.MONO12_PACKED, raw, raw.size, w, h, out))
        assertArrayEquals(values, out.map { it.toInt() }.toIntArray())
    }

    @Test
    fun tiffRoundTripIsPylonStyle() {
        val px = ShortArray(w * h) { values[it].toShort() }
        val out = ByteArrayOutputStream()
        Pictures.writeTiff16(out, px, w, h, """{"exposure_us":18000.0,"gain_db":0.0}""")
        val bytes = out.toByteArray()
        // stored x16 like pylon: the first pixel of the strip is value[0] * 16
        val strip = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val dataOffset = bytes.size - w * h * 2
        assertEquals(values[1] * 16, strip.getShort(dataOffset + 2).toInt() and 0xFFFF)
        val back = Pictures.readTiff(bytes)
        assertEquals(w, back.width)
        assertEquals(h, back.height)
        assertArrayEquals(px, back.px)
        assertTrue(back.description!!.contains("\"exposure_us\":18000.0"))
        assertTrue(back.note.contains("x16"))
    }

    /** a minimal big-endian 8-bit TIFF in two strips, the way other programs may save */
    @Test
    fun readsBigEndian8BitStrips() {
        val ww = 4; val hh = 2
        val data = byteArrayOf(0, 1, 2, 3, 10, 20, 30, (255).toByte())
        val ifd = 8
        val n = 8
        val dataAt = ifd + 2 + n * 12 + 4
        val b = ByteBuffer.allocate(dataAt + data.size + 16).order(ByteOrder.BIG_ENDIAN)
        b.put('M'.code.toByte()).put('M'.code.toByte()).putShort(42).putInt(ifd).putShort(n.toShort())
        fun tag(id: Int, type: Int, count: Int, v: Int) { b.putShort(id.toShort()).putShort(type.toShort()).putInt(count); if (type == 3 && count == 1) b.putShort(v.toShort()).putShort(0) else b.putInt(v) }
        tag(256, 3, 1, ww); tag(257, 3, 1, hh); tag(258, 3, 1, 8); tag(259, 3, 1, 1); tag(262, 3, 1, 1)
        val offsArr = dataAt + data.size
        tag(273, 4, 2, offsArr)                    // two strip offsets, stored out of line
        tag(278, 3, 1, 1)
        tag(279, 4, 2, offsArr + 8)                // two strip byte counts
        b.putInt(0)
        b.put(data)
        b.putInt(dataAt).putInt(dataAt + 4).putInt(4).putInt(4)
        val pic = Pictures.readTiff(b.array())
        assertEquals(data.map { (it.toInt() and 0xFF) * 16 }, pic.px.map { it.toInt() })
    }

    @Test
    fun displayMarksSaturationAndBrightest() {
        val ww = 12; val hh = 6
        val px = ShortArray(ww * hh) { 1000 }
        px[3] = 4095; px[4] = 4095
        px[20] = 3000
        val d = Pictures.display(px, ww, hh, Box(0, hh, 0, ww), 2, 4095)
        assertEquals(6, d.width)
        assertEquals(3, d.height)
        assertEquals(2, d.saturatedPixels)
        assertEquals(4095, d.brightest)
        assertEquals(0xFFFFFFFF.toInt(), d.argb[1])        // the block with a saturated pixel is white
        assertEquals(0xFFFFFFFF.toInt(), d.argb[2])
    }
}
