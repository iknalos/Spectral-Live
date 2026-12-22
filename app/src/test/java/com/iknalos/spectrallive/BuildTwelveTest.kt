package com.iknalos.spectrallive

import com.iknalos.spectrallive.camera.CameraSession
import com.iknalos.spectrallive.camera.Frame
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Collections

/**
 * Build 12: who cut a picture (phone or camera), the phone's side reopened when it is stuck,
 * long exposures, and nothing on the camera threads able to close the app.
 */
class BuildTwelveTest {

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

    private fun session(cam: FakeU3vCamera, log: MutableList<String>, exposureUs: Double = 18000.0): CameraSession {
        val s = CameraSession(cam) { log += it }
        s.open()
        s.configure(exposureUs, null)
        s.start()
        return s
    }

    @Test
    fun cutPictureWithReadsStillWaitingBlamesTheCameraSide() {
        val cam = FakeU3vCamera(sensorWidth = 1024, sensorHeight = 1100, cutAtFrame = 2)
        cam.backlogToReport = 2
        val log = Collections.synchronizedList(ArrayList<String>())
        val s = session(cam, log)
        try { waitFrame(s, after = 4, ms = 10_000).release() } finally { s.stop() }
        assertTrue(log.toString(), log.any { "cut the picture short" in it && "the camera or the USB link cut it, not the phone" in it })
    }

    @Test
    fun cutPictureWithEveryReadFullBlamesThePhone() {
        val cam = FakeU3vCamera(sensorWidth = 1024, sensorHeight = 1100, cutAtFrame = 2)
        cam.backlogToReport = 1000            // more than any read plan queues: every read was full
        val log = Collections.synchronizedList(ArrayList<String>())
        val s = session(cam, log)
        try { waitFrame(s, after = 4, ms = 10_000).release() } finally { s.stop() }
        assertTrue(log.toString(), log.any { "cut the picture short" in it && "phone fell behind" in it })
    }

    @Test
    fun readPlanSaysHowLongTheWaitingReadsLast() {
        val cam = FakeU3vCamera()
        val log = Collections.synchronizedList(ArrayList<String>())
        val s = session(cam, log)
        try { waitFrame(s, after = 1, ms = 5000).release() } finally { s.stop() }
        assertEquals(96, cam.maxWaitingReads)
        assertTrue(log.toString(), log.any { it.startsWith("USB reads waiting: 96 x 128 KB (12288 KB, 89 ms of picture)") })
    }

    @Test
    fun stuckPhoneSideIsFreedByReopeningTheConnectionNotByUnplugging() {
        // every request fails whatever is reset on the camera; only a new connection frees it
        val cam = FakeU3vCamera(sensorWidth = 256, sensorHeight = 200, hostStuckAtFrame = 3)
        val log = Collections.synchronizedList(ArrayList<String>())
        val s = session(cam, log)
        try {
            val f = waitFrame(s, after = 6, ms = 20_000)
            f.release()
            assertFalse("reported as not answering: $log", s.cameraNotAnswering)
        } finally {
            s.stop()
        }
        assertTrue(cam.reopens >= 1)
        assertTrue(log.toString(), log.any { it.contains("USB connection reopened: yes") })
        assertTrue(log.toString(), log.any { it.contains("stream restarted") })
    }

    @Test
    fun longExposureCameraThatSendsTheLeaderFirstStillGivesWholePictures() {
        // the leader 1.5 s before the image data: with a fixed 1 s limit inside a picture every
        // picture broke; the limit now follows the exposure (0.9 s + 1 s here)
        val cam = FakeU3vCamera(leaderLeadMs = 1500)
        val log = Collections.synchronizedList(ArrayList<String>())
        val s = session(cam, log, exposureUs = 900_000.0)
        try {
            val f = waitFrame(s, after = 1, ms = 15_000)
            assertEquals(900_000.0, f.exposureUs, 1e-6)
            f.release()
            assertEquals("broken: ${s.lastStreamProblem}", 0L, s.framesBad)
            assertEquals(0, s.restarts)
        } finally {
            s.stop()
        }
    }

    @Test
    fun aPictureHeaderWithAnImpossibleSizeIsRefusedNotUnpacked() {
        // the unpacker sizes its buffer from the header: a damaged one must never get there
        val cam = FakeU3vCamera(badHeaderAtFrame = 2)
        val log = Collections.synchronizedList(ArrayList<String>())
        val s = session(cam, log)
        try {
            waitFrame(s, after = 4, ms = 5000).release()
            assertEquals(1L, s.framesBad)
            assertEquals(0L, s.unpackErrors)
        } finally {
            s.stop()
        }
        assertTrue(log.toString(), log.any { "impossible size (100000x100000" in it })
    }

    @Test
    fun cameraThatRefusesStreamOnWhileHaltedIsClearedAndStreamsAgain() {
        // build 12 on the phone: the pipe failed, the app halted it to drop the cut picture, and
        // every restart then got "stream endpoint halted" for "stream on": streaming never resumed
        val cam = FakeU3vCamera(haltAtFrame = 3)
        val log = Collections.synchronizedList(ArrayList<String>())
        val s = session(cam, log)
        try {
            waitFrame(s, after = 6, ms = 15_000).release()
            assertEquals("restarts", 1, s.restarts)
        } finally {
            s.stop()
        }
        assertTrue(log.toString(), log.any { "stream on refused (image pipe still halted); halt cleared on the camera: yes" in it })
        assertTrue(log.toString(), log.none { "restart failed" in it })
    }
}
