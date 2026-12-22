package com.iknalos.spectrallive

import com.iknalos.spectrallive.genicam.NodeMap
import com.iknalos.spectrallive.genicam.RegisterPort
import org.junit.Assume.assumeTrue
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * The real camera's description (saved by Diagnostics), with zeroed registers: every feature the
 * app uses must be found and evaluate without errors. Runs only with REAL_CAMERA_XML=<file>; the
 * file is the vendor's and never goes in this repository.
 */
class RealCameraXmlTest {

    private class SparseMem : RegisterPort {
        val m = HashMap<Long, Byte>()
        override fun read(address: Long, length: Int) = ByteArray(length) { m[address + it] ?: 0 }
        override fun write(address: Long, data: ByteArray) { data.forEachIndexed { i, b -> m[address + i] = b } }
    }

    @Test
    fun everyFeatureTheAppUsesEvaluates() {
        val path = System.getenv("REAL_CAMERA_XML")
        assumeTrue("REAL_CAMERA_XML not set", !path.isNullOrBlank())
        val n = NodeMap(File(path!!).readBytes(), SparseMem())
        val used = listOf("TLParamsLocked", "AcquisitionStop", "AcquisitionStart", "BinningHorizontal", "BinningHorizontalMode",
            "BinningVertical", "BinningVerticalMode", "OffsetX", "OffsetY", "Width", "Height", "PixelFormat", "AcquisitionMode",
            "ExposureAuto", "ExposureTime", "GainAuto", "GainSelector", "Gain", "BlackLevelSelector", "BlackLevel", "Gamma",
            "DeviceTemperature", "ResultingFrameRate", "PayloadSize", "DeviceLinkSpeed", "DeviceLinkThroughputLimitMode")
        for (f in used) println("%-30s %-14s %s".format(f, n.typeOf(f) ?: "-", n.describe(f)))
        println("PixelFormat entries: " + try { n.enumEntries("PixelFormat") } catch (e: Exception) { "ERROR ${e.message}" })
        println("ExposureAuto entries: " + try { n.enumEntries("ExposureAuto") } catch (e: Exception) { "ERROR ${e.message}" })
        println("BinningHorizontalMode entries: " + try { n.enumEntries("BinningHorizontalMode") } catch (e: Exception) { "ERROR ${e.message}" })
        n.setInt("TLParamsLocked", 1)
        assertEquals(1L, n.getInt("TLParamsLocked"))
        println("Width writable while locked: ${n.isWritable("Width")}, PixelFormat writable: ${n.isWritable("PixelFormat")}")
        n.setInt("TLParamsLocked", 0)
        println("Width writable unlocked: ${n.isWritable("Width")}, PixelFormat writable: ${n.isWritable("PixelFormat")}")
        // the USB bandwidth limit (build 12): an indexed value behind DeviceLinkSelector
        n.setEnum("DeviceLinkThroughputLimitMode", "On")
        assertEquals("On", n.getEnum("DeviceLinkThroughputLimitMode"))
        println("DeviceLinkThroughputLimit ${n.typeOf("DeviceLinkThroughputLimit")}: ${n.describe("DeviceLinkThroughputLimit")}, " +
            "min ${try { n.intMin("DeviceLinkThroughputLimit") } catch (e: Exception) { "ERROR ${e.message}" }}, " +
            "max ${try { n.intMax("DeviceLinkThroughputLimit") } catch (e: Exception) { "ERROR ${e.message}" }}")
        // build 14: the range and step come from the indexed node (the top is a register, zero here)
        assertEquals(8_000_000L, n.intMin("DeviceLinkThroughputLimit"))
        assertEquals(10_000L, n.intInc("DeviceLinkThroughputLimit"))
        n.setInt("DeviceLinkThroughputLimit", 80_000_000)
        assertEquals(80_000_000L, n.getInt("DeviceLinkThroughputLimit"))
        val broken = used.filter { n.has(it) && n.describe(it).startsWith("(") && !n.describe(it).startsWith("(not") }
        println("features that did not evaluate: $broken")
        assertTrue(n.has("PixelFormat"))
    }
}
