package com.iknalos.spectrallive

import com.iknalos.spectrallive.camera.CameraSession
import com.iknalos.spectrallive.camera.Frame
import com.iknalos.spectrallive.camera.onStep
import com.iknalos.spectrallive.genicam.NodeMap
import com.iknalos.spectrallive.genicam.RegisterPort
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Collections

/**
 * Build 14: the camera's USB bandwidth limit kept on its range and step (an indexed value whose
 * range sits one node further), the limit turned off, the camera's temperature, and the pipes'
 * state read at a cut before anything resets them.
 */
class BuildFourteenTest {

    private fun waitFrame(s: CameraSession, after: Long, ms: Long): Frame {
        val until = System.currentTimeMillis() + ms
        while (System.currentTimeMillis() < until) {
            val f = s.latest()
            if (f != null && f.blockId > after && !f.settling) return f
            f?.release()
            Thread.sleep(5)
        }
        throw AssertionError("no frame after $after (stream problem: ${s.lastStreamProblem}, error: ${s.lastError})")
    }

    private fun session(cam: FakeU3vCamera, log: MutableList<String>, limit: Long?): CameraSession {
        val s = CameraSession(cam) { log += it }
        s.open()
        s.usbLimitBps = limit
        s.configure(18000.0, null)
        s.start()
        return s
    }

    private class Mem : RegisterPort {
        val m = ByteArray(0x100)
        override fun read(address: Long, length: Int) = m.copyOfRange(address.toInt(), address.toInt() + length)
        override fun write(address: Long, data: ByteArray) { data.copyInto(m, address.toInt()) }
    }

    @Test
    fun indexedIntegerTakesItsRangeAndStepFromTheIndexedNode() {
        val xml = """<?xml version="1.0"?>
<RegisterDescription ModelName="T" VendorName="V">
  <Integer Name="Sel"><Value>0</Value><Min>0</Min><Max>1</Max></Integer>
  <Integer Name="Limit"><pIndex>Sel</pIndex><pValueIndexed Index="0">Inner</pValueIndexed><ValueDefault>0</ValueDefault></Integer>
  <Integer Name="Inner"><pValue>Reg</pValue><Min>8000000</Min><pMax>MaxReg</pMax><Inc>10000</Inc></Integer>
  <IntReg Name="Reg"><Address>0x00</Address><Length>4</Length><AccessMode>RW</AccessMode><Endianess>LittleEndian</Endianess></IntReg>
  <IntReg Name="MaxReg"><Address>0x04</Address><Length>4</Length><AccessMode>RO</AccessMode><Endianess>LittleEndian</Endianess></IntReg>
</RegisterDescription>"""
        val mem = Mem()
        java.nio.ByteBuffer.wrap(mem.m).order(java.nio.ByteOrder.LITTLE_ENDIAN).putInt(4, 163_412_345)
        val n = NodeMap(xml.toByteArray(), mem)
        assertEquals(8_000_000L, n.intMin("Limit"))
        assertEquals(163_412_345L, n.intMax("Limit"))
        assertEquals(10_000L, n.intInc("Limit"))
    }

    @Test
    fun valuesAreKeptOnTheCamerasStep() {
        val min = 8_000_000L; val max = 163_412_345L; val inc = 10_000L
        assertEquals(163_410_000L, onStep(165_000_000L, min, max, inc))     // above the top: the last value on the step
        assertEquals(163_410_000L, onStep(1_000_000_000L, min, max, inc))
        assertEquals(80_000_000L, onStep(80_000_000L, min, max, inc))
        assertEquals(85_000_000L, onStep(85_005_000L, min, max, inc))       // between steps: rounded down
        assertEquals(min, onStep(1L, min, max, inc))
        assertEquals(42L, onStep(42L, Long.MIN_VALUE, Long.MAX_VALUE, 1L))  // a node without limits
        assertEquals(42L, onStep(42L, Long.MIN_VALUE, Long.MAX_VALUE, 10L))
    }

    @Test
    fun limitAboveTheCamerasTopIsWrittenOnItsStepNotRefused() {
        val cam = FakeU3vCamera(sensorWidth = 256, sensorHeight = 200)
        val log = Collections.synchronizedList(ArrayList<String>())
        val s = session(cam, log, 400_000_000L)
        try {
            waitFrame(s, after = 1, ms = 5000).release()
            assertEquals(163_410_000L, cam.u32(FakeU3vCamera.R_TLLIMIT))
            assertEquals(1L, cam.u32(FakeU3vCamera.R_TLMODE))
            assertTrue("refused: ${cam.refusedLimits}", cam.refusedLimits.isEmpty())
            assertTrue(log.toString(), log.any { it == "USB bandwidth limit 163.41 MB/s" })
            assertTrue(log.toString(), log.any { it.startsWith("USB bandwidth limit as the camera had it: On, 163.00 MB/s (camera allows 8.00 to 163.41)") })
            assertTrue(log.toString(), log.none { "refused" in it })
        } finally { s.stop() }
    }

    @Test
    fun limitCanBeTurnedOff() {
        val cam = FakeU3vCamera(sensorWidth = 256, sensorHeight = 200)
        val log = Collections.synchronizedList(ArrayList<String>())
        val s = session(cam, log, -1L)
        try {
            waitFrame(s, after = 1, ms = 5000).release()
            assertEquals(0L, cam.u32(FakeU3vCamera.R_TLMODE))
            assertTrue(log.toString(), log.any { it.startsWith("USB bandwidth limit off") })
            // and back on
            s.usbLimitBps = 80_000_000L
            s.configure(18000.0, null)
            assertEquals(1L, cam.u32(FakeU3vCamera.R_TLMODE))
            assertEquals(80_000_000L, cam.u32(FakeU3vCamera.R_TLLIMIT))
        } finally { s.stop() }
    }

    @Test
    fun noLimitChosenLeavesTheCamerasOwn() {
        val cam = FakeU3vCamera(sensorWidth = 256, sensorHeight = 200)
        val log = Collections.synchronizedList(ArrayList<String>())
        val s = session(cam, log, null)
        try {
            waitFrame(s, after = 1, ms = 5000).release()
            assertEquals(1L, cam.u32(FakeU3vCamera.R_TLMODE))
            assertEquals(163_000_000L, cam.u32(FakeU3vCamera.R_TLLIMIT))
        } finally { s.stop() }
    }

    @Test
    fun temperatureIsReadWhileStreaming() {
        val cam = FakeU3vCamera(sensorWidth = 256, sensorHeight = 200)
        val log = Collections.synchronizedList(ArrayList<String>())
        val s = session(cam, log, null)
        try {
            waitFrame(s, after = 1, ms = 5000).release()
            assertEquals("41.5 °C", s.temperatureNow())
        } finally { s.stop() }
    }

    @Test
    fun pipesAreReadAtACutBeforeAnythingResetsThem() {
        val cam = FakeU3vCamera(sensorWidth = 256, sensorHeight = 200, haltAtFrame = 3)
        val log = Collections.synchronizedList(ArrayList<String>())
        val s = session(cam, log, null)
        try { waitFrame(s, after = 5, ms = 15_000).release() } finally { s.stop() }
        val i = log.indexOfFirst { it.startsWith("  pipes at the cut, before any reset: ") }
        assertTrue(log.toString(), i >= 0)
        assertTrue(log[i], "image HALTED" in log[i])
        // read before the app halts the pipe itself
        val haltedByApp = log.indexOfFirst { it.startsWith("  image pipe halted on the camera") }
        assertTrue(log.toString(), haltedByApp > i)
    }
}
