package com.iknalos.spectrallive

import com.iknalos.spectrallive.camera.CameraSession
import com.iknalos.spectrallive.camera.Frame
import com.iknalos.spectrallive.usb.UsbLink
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** The whole camera path against the fake USB3 Vision camera: bootstrap → configure → stream. */
class CameraSessionTest {

    private fun waitFrame(s: CameraSession, after: Long = -1, ms: Long = 5000, ok: (Frame) -> Boolean = { true }): Frame {
        val until = System.currentTimeMillis() + ms
        while (System.currentTimeMillis() < until) {
            val f = s.latest()
            if (f != null && f.blockId > after && !f.settling && ok(f)) return f
            f?.release()
            Thread.sleep(5)
        }
        throw AssertionError("no frame (stream problem: ${s.lastStreamProblem}, error: ${s.lastError})")
    }

    private fun check(f: Frame, cam: FakeU3vCamera) {
        val n = f.blockId - 1           // fake's frame counter
        for ((x, y) in listOf(0 to 0, 1 to 0, f.width - 1 to 0, 5 to 7, f.width - 1 to f.height - 1, f.width / 2 to f.height / 3))
            assertEquals("pixel $x,$y", FakeU3vCamera.pixel(x, y, n), f.at(y, x))
        assertEquals(cam.sensorWidth, f.width)
        assertEquals(cam.sensorHeight, f.height)
    }

    @Test
    fun bootstrapReadsInfoAndZippedXml() {
        val cam = FakeU3vCamera()
        val s = CameraSession(cam) { }
        s.open()
        val info = s.info!!
        assertEquals("Basler", info.manufacturer)
        assertEquals("daA2500-14um", info.model)
        assertEquals("dart", info.family)          // capability bit 8 set: the family name is read
        assertEquals("40012345", info.serial)
        assertEquals("1.0", info.u3vVersion)
        assertEquals(1024, info.maxAckBytes)
        assertEquals("Basler_daA2500-14um.xml", info.xmlFile)
        assertTrue(s.nodes.has("ExposureTime"))
        assertEquals("daA2500-14um", s.nodes.getString("DeviceModelName"))
        assertTrue("refusals: ${cam.refusals}", cam.refusals.isEmpty())
    }

    @Test
    fun cameraWithoutFamilyNameIsNeverAskedForIt() {
        // the real dart: no family name in its capability, and no answer at all if asked for one
        val cam = FakeU3vCamera(capability = 0L, silentReads = setOf(0x84L, 0x184L))
        val log = ArrayList<String>()
        val s = CameraSession(cam) { log += it }
        s.open()
        val info = s.info!!
        assertEquals("daA2500-14um", info.model)
        assertEquals("", info.family)
        assertEquals("", info.userName)
        assertEquals("40012345", info.serial)
        assertEquals(0L, info.capability)
        assertTrue("asked for an optional name it does not have: ${cam.unanswered}", cam.unanswered.isEmpty())
        assertTrue(log.toString(), log.any { "family name no" in it })
        assertTrue(s.nodes.has("ExposureTime"))
    }

    @Test
    fun nameTheCameraNeverAnswersIsSkipped() {
        // a camera that claims a family name but never answers its register still connects
        val cam = FakeU3vCamera(silentReads = setOf(0x84L))
        val log = ArrayList<String>()
        val s = CameraSession(cam) { log += it }
        s.open()
        val info = s.info!!
        assertEquals("", info.family)
        assertEquals("40012345", info.serial)
        assertEquals(3, cam.unanswered.size)
        assertTrue(log.toString(), log.any { "did not give its family name" in it })
        assertTrue(s.nodes.has("ExposureTime"))
        assertTrue("refusals: ${cam.refusals}", cam.refusals.isEmpty())
    }

    @Test
    fun configureAppliesExactlyTheSetUp() {
        val cam = FakeU3vCamera()
        val s = CameraSession(cam) { }
        s.open()
        val st = s.configure(18000.0, null)
        assertTrue("problems: ${st.problems}", st.problems.isEmpty())
        assertEquals(FakeU3vCamera.MONO12, cam.pixelFormat)
        assertEquals("Mono12", st.pixelFormat)
        assertEquals(0.0, cam.gainDb, 0.0)
        assertEquals(0.0, st.gainDb, 0.0)
        assertEquals(18000L, cam.exposureRaw)
        assertEquals(18000.0, st.exposureUs, 1e-9)
        assertEquals(0L, cam.u32(FakeU3vCamera.R_EXPAUTO))
        assertEquals(0L, cam.u32(FakeU3vCamera.R_GAINAUTO))
        assertEquals("Off", st.exposureAuto)
        assertEquals("Off", st.gainAuto)
        // binning factor 1, both modes Average (bit fields in one register)
        assertEquals(0x0101L, cam.binModes)
        assertEquals("1, Average", st.binningH)
        assertEquals("1, Average", st.binningV)
        assertEquals(1L, cam.u32(FakeU3vCamera.R_BINH))
        // full sensor
        assertEquals(cam.sensorWidth, cam.width)
        assertEquals(cam.sensorHeight, cam.height)
        assertEquals(0L, cam.u32(FakeU3vCamera.R_OFFX))
        assertEquals(0L, cam.u32(FakeU3vCamera.R_OFFY))
        assertEquals(2L, cam.u32(FakeU3vCamera.R_ACQMODE))
        // everything else untouched
        assertEquals(0.7f, cam.gamma, 0f)
        assertEquals(21.0, st.exposureMinUs, 0.0)
        assertEquals(1_000_000.0, st.exposureMaxUs, 0.0)
        assertTrue("refusals: ${cam.refusals}", cam.refusals.isEmpty())
    }

    @Test
    fun streamsMono12FramesAndChangesExposureLive() {
        val cam = FakeU3vCamera()
        val s = CameraSession(cam) { }
        s.open()
        s.configure(18000.0, null)
        s.start()
        try {
            val f = waitFrame(s)
            check(f, cam)
            assertEquals(18000.0, f.exposureUs, 1e-9)
            assertEquals(0.0, f.gainDb, 0.0)
            assertEquals("Mono12", f.pixelFormat)
            val id = f.blockId
            f.release()
            // a second, newer frame
            val g = waitFrame(s, after = id)
            check(g, cam)
            g.release()
            // exposure while streaming: frames come with the new label, and once one has it, no
            // later settled frame carries the old one (labels follow the frames, never lag behind)
            val st = s.setExposure(2500.0)
            assertEquals(2500.0, st.exposureUs, 1e-9)
            assertEquals(2500L, cam.exposureRaw)
            val h = waitFrame(s, after = id + 1) { it.exposureUs == 2500.0 }
            val first = h.blockId
            h.release()
            repeat(5) {
                val k = waitFrame(s, after = first + it)
                assertEquals("frame ${k.blockId}", 2500.0, k.exposureUs, 1e-9)
                k.release()
            }
        } finally {
            s.stop()
        }
        assertFalse(cam.acquiring)
        assertTrue("stream errors: ${cam.streamErrors}", cam.streamErrors.isEmpty())
        assertTrue("refusals: ${cam.refusals}", cam.refusals.isEmpty())
        assertTrue(s.framesOk >= 3)
        assertEquals(0L, s.framesBad)
    }

    @Test
    fun bigFramesUseSeveralTransfersAndAFinalOne() {
        // 1024 x 1100 x 2 bytes = 2,252,800 B = 2 x 1 MiB + 155,648 B
        val cam = FakeU3vCamera(sensorWidth = 1024, sensorHeight = 1100)
        val s = CameraSession(cam) { }
        s.open()
        s.configure(18000.0, null)
        s.start()
        try {
            val f = waitFrame(s)
            check(f, cam)
            f.release()
        } finally {
            s.stop()
        }
        assertTrue("stream errors: ${cam.streamErrors}", cam.streamErrors.isEmpty())
    }

    /** A phone that refuses to queue USB reads above [limit] bytes (no kernel memory for them). */
    private class RefusesBigReads(val cam: FakeU3vCamera, val limit: Int) : UsbLink by cam {
        var refused = 0
        override fun streamOpen(size: Int, count: Int): Int =
            if (size > limit) { refused++; 0 } else cam.streamOpen(size, count)
    }

    /** A phone whose reads finish after at most [cap] bytes, whatever size was queued. */
    private class ReturnsLess(val cam: FakeU3vCamera, val cap: Int) : UsbLink by cam {
        override fun streamOpen(size: Int, count: Int): Int = cam.streamOpen(minOf(size, cap), count)
    }

    private fun streamsWith(link: UsbLink, cam: FakeU3vCamera, log: MutableList<String> = ArrayList()) {
        val s = CameraSession(link) { log += it }
        s.open()
        s.configure(18000.0, null)
        s.start()
        try {
            repeat(2) {
                val f = waitFrame(s, ms = 10_000)
                check(f, cam)
                f.release()
            }
        } finally {
            s.stop()
        }
        assertTrue("stream errors: ${cam.streamErrors}", cam.streamErrors.isEmpty())
        assertEquals("single reads while streaming", 0, cam.syncReadsWhileStreaming)
        assertTrue("reads waiting: ${cam.maxWaitingReads}", cam.maxWaitingReads >= 8)
    }

    @Test
    fun phoneThatRefusesBigReadsStillGetsFrames() {
        // 1024 x 1100 x 2 bytes: camera transfers of 1 MiB, read in pieces the phone accepts
        val cam = FakeU3vCamera(sensorWidth = 1024, sensorHeight = 1100)
        val link = RefusesBigReads(cam, 64 * 1024)
        val log = ArrayList<String>()
        streamsWith(link, cam, log)
        assertTrue("never refused", link.refused > 0)
        assertTrue(log.toString(), log.any { "USB reads waiting: 128 x 64 KB" in it })
    }

    @Test
    fun phoneThatReturnsLessThanAskedStillGetsFrames() {
        val cam = FakeU3vCamera(sensorWidth = 1024, sensorHeight = 1100)
        streamsWith(ReturnsLess(cam, 16 * 1024), cam)
    }

    @Test
    fun emptyPacketsAfterWholePacketTransfersAreSkipped() {
        // 1024 x 1100 x 2 = 2 x 1 MiB + 155,648 B: every transfer ends on a whole packet, each
        // followed by an empty packet, the last one just before the trailer
        val cam = FakeU3vCamera(sensorWidth = 1024, sensorHeight = 1100, zlpAfterFull = true)
        streamsWith(cam, cam)
    }

    @Test
    fun trailerArrivingWithTheLastImageBytesIsFound() {
        // 4096-byte alignment: the final transfer (157,696 B, whole packets) is padded to 159,744, so
        // the last read asks for more than the image and the trailer packet completes it
        val cam = FakeU3vCamera(sensorWidth = 1024, sensorHeight = 1101, alignShift = 12)
        val log = ArrayList<String>()
        streamsWith(cam, cam, log)
        assertTrue(log.toString(), log.none { it.startsWith("Broken picture") })
    }

    /** Streams until a frame after [afterBlock] arrives; returns the log. */
    private fun streamsPast(cam: FakeU3vCamera, afterBlock: Long): List<String> {
        val log = java.util.Collections.synchronizedList(ArrayList<String>())
        val s = CameraSession(cam) { log += it }
        s.open()
        s.configure(18000.0, null)
        s.start()
        try {
            val f = waitFrame(s, after = afterBlock, ms = 15_000)
            check(f, cam)
            f.release()
            assertTrue("restarts: ${s.restarts}", s.restarts >= 1)
        } finally {
            s.stop()
        }
        assertEquals("single reads while streaming", 0, cam.syncReadsWhileStreaming)
        return log
    }

    @Test
    fun haltedImagePipeRestartsByItself() {
        // mid-picture the pipe halts: Android then hands every queued read back empty, no reason
        val cam = FakeU3vCamera(haltAtFrame = 3)
        val log = streamsPast(cam, afterBlock = 5)
        assertTrue(log.toString(), log.any { it.startsWith("Restarting the image stream (the image pipe failed") })
        assertEquals(1, cam.haltsCleared)
    }

    @Test
    fun pictureCutShortRecoversAtTheNextPictureWithoutARestart() {
        // what the real dart does: 128 KB of a picture, empty packets, then the next picture's leader
        val cam = FakeU3vCamera(sensorWidth = 1024, sensorHeight = 1100, cutAtFrame = 2)
        val log = java.util.Collections.synchronizedList(ArrayList<String>())
        val s = CameraSession(cam) { log += it }
        s.open()
        s.configure(18000.0, null)
        s.start()
        try {
            val f = waitFrame(s, after = 4, ms = 10_000)
            check(f, cam)
            f.release()
            assertEquals("restarts", 0, s.restarts)
            assertEquals(1L, s.framesBad)
        } finally {
            s.stop()
        }
        assertTrue(log.toString(), log.any { "cut the picture short at 131072" in it && "empty reads" in it })
    }

    @Test
    fun frozenCameraIsReportedAndNothingWaitsOnIt() {
        val cam = FakeU3vCamera(freezeAtFrame = 3)
        val log = java.util.Collections.synchronizedList(ArrayList<String>())
        val s = CameraSession(cam) { log += it }
        s.open()
        s.configure(18000.0, null)
        s.start()
        val until = System.currentTimeMillis() + 20_000
        while (!s.cameraNotAnswering && System.currentTimeMillis() < until) Thread.sleep(50)
        assertTrue("never noticed: $log", s.cameraNotAnswering)
        assertEquals(com.iknalos.spectrallive.camera.NOT_ANSWERING, s.lastError)
        // Diagnostics and stopping must not wait out the frozen camera's timeouts
        val t0 = System.currentTimeMillis()
        s.describeAll(System.currentTimeMillis() + 3000)
        s.stop()
        assertTrue("took ${System.currentTimeMillis() - t0} ms", System.currentTimeMillis() - t0 < 2500)
        assertFalse(s.streaming)
    }

    @Test
    fun cameraOwingACutPictureNeverGetsAcquisitionStopBeforeTheHalt() {
        // the real dart's freeze: a cut picture, the pipe fails, and the camera would hold an
        // AcquisitionStop (then take nothing) until it could send the rest of that picture
        val cam = FakeU3vCamera(sensorWidth = 1024, sensorHeight = 1100, stuckStopAtFrame = 3)
        val log = streamsPast(cam, afterBlock = 6)
        assertEquals("AcquisitionStops held: $log", 0, cam.commandsHeld)
        assertTrue(log.toString(), log.any { it.contains("image pipe halted on the camera: yes") })
        assertTrue(log.toString(), log.any { it.contains("stream restarted (image pipe reset: yes)") })
        assertEquals(0, cam.configResets)
    }

    @Test
    fun cameraThatOnlyAConfigurationResetFreesStreamsAgain() {
        // halting the image pipe does not free this one: the control pipe reset, then the USB
        // configuration reset; streaming must come back without unplugging
        val cam = FakeU3vCamera(sensorWidth = 1024, sensorHeight = 1100, stuckStopAtFrame = 3, stuckNeedsConfigReset = true)
        val log = java.util.Collections.synchronizedList(ArrayList<String>())
        val s = CameraSession(cam) { log += it }
        s.open()
        s.configure(18000.0, null)
        s.start()
        try {
            val f = waitFrame(s, after = 6, ms = 20_000)
            check(f, cam)
            f.release()
            assertFalse(s.cameraNotAnswering)
            assertEquals(18000.0, f.exposureUs, 0.5)
        } finally {
            s.stop()
        }
        assertEquals(1, cam.configResets)
        assertTrue(log.toString(), log.any { it.contains("USB configuration reset: yes") })
        assertTrue(log.toString(), log.any { it.contains("pipes: control out ok") })
        assertEquals("single reads while streaming", 0, cam.syncReadsWhileStreaming)
    }

    @Test
    fun silentCameraRestartsByItself() {
        val cam = FakeU3vCamera(silentAtFrame = 3)
        val log = streamsPast(cam, afterBlock = 5)
        assertTrue(log.toString(), log.any { it.startsWith("Restarting the image stream (no picture for") })
    }

    @Test
    fun dartLockFlagIsADescriptionVariable() {
        // the dart's TLParamsLocked points to an Integer with its own <Value> ("nAF13"): writable
        val cam = FakeU3vCamera(dartLock = true)
        val s = CameraSession(cam) { }
        s.open()
        val st = s.configure(18000.0, null)
        assertTrue("problems: ${st.problems}", st.problems.isEmpty())
        assertEquals(FakeU3vCamera.MONO12, cam.pixelFormat)
        s.start()
        try {
            assertEquals(1L, s.nodes.getInt("TLParamsLocked"))
            assertFalse("Width must be locked while streaming", s.nodes.isWritable("Width"))
            waitFrame(s).release()
        } finally {
            s.stop()
        }
        assertEquals(0L, s.nodes.getInt("TLParamsLocked"))
        assertTrue(s.nodes.isWritable("Width"))
    }

    @Test
    fun restartAfterStopAndUnzippedXml() {
        val cam = FakeU3vCamera(zipped = false, pendingOnFile = false, maxAck = 512)
        val s = CameraSession(cam) { }
        s.open()
        assertEquals("description.xml", s.info!!.xmlFile)
        s.configure(1000.0, null)
        s.start()
        waitFrame(s).release()
        s.stop()
        // reconfigure while stopped (exposure + same set-up), start again
        val st = s.configure(4000.0, null)
        assertTrue(st.problems.isEmpty())
        s.start()
        val f = waitFrame(s)
        check(f, cam)
        assertEquals(4000.0, f.exposureUs, 1e-9)
        f.release()
        s.close()
        assertTrue(cam.closed)
        assertTrue("refusals: ${cam.refusals}", cam.refusals.isEmpty())
    }

    @Test
    fun blackLevelOnlyWhenTheModelAsks() {
        val cam = FakeU3vCamera()
        val s = CameraSession(cam) { }
        s.open()
        s.configure(18000.0, null)
        assertEquals(0.0, s.nodes.getFloat("BlackLevel"), 0.0)
        s.configure(18000.0, 12.0)
        assertEquals(12.0, s.nodes.getFloat("BlackLevel"), 0.0)
    }

    @Test
    fun describeAllNeverThrows() {
        val cam = FakeU3vCamera()
        val s = CameraSession(cam) { }
        s.open()
        s.configure(18000.0, null)
        val d = s.describeAll().toMap()
        assertEquals("Mono12", d["PixelFormat"])
        assertEquals("Average", d["BinningHorizontalMode"])
        assertNotNull(d["ExposureTime"])
        assertEquals("18000 us", d["ExposureTime"])
        assertEquals("0 dB", d["Gain"])
    }
}
