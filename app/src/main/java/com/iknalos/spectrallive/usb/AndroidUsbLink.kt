package com.iknalos.spectrallive.usb

import android.hardware.usb.UsbConstants
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbDeviceConnection
import android.hardware.usb.UsbEndpoint
import android.hardware.usb.UsbInterface
import android.hardware.usb.UsbManager
import android.hardware.usb.UsbRequest
import java.nio.ByteBuffer
import java.util.concurrent.TimeoutException

/** USB3 Vision interface numbers (class Miscellaneous 0xEF, subclass 0x05) */
object U3vUsb {
    const val CLASS_MISC = 0xEF
    const val SUBCLASS_U3V = 0x05
    const val PROTOCOL_CONTROL = 0x00
    const val PROTOCOL_EVENT = 0x01
    const val PROTOCOL_STREAM = 0x02
    const val BASLER_VENDOR_ID = 0x2676

    fun controlInterface(d: UsbDevice): UsbInterface? = find(d, PROTOCOL_CONTROL)
    fun streamInterface(d: UsbDevice): UsbInterface? = find(d, PROTOCOL_STREAM)

    private fun find(d: UsbDevice, protocol: Int): UsbInterface? =
        (0 until d.interfaceCount).map { d.getInterface(it) }.firstOrNull {
            it.interfaceClass == CLASS_MISC && it.interfaceSubclass == SUBCLASS_U3V && it.interfaceProtocol == protocol
        }

    fun isU3vCamera(d: UsbDevice) = controlInterface(d) != null && streamInterface(d) != null

    fun cameras(m: UsbManager): List<UsbDevice> = m.deviceList.values.filter { isU3vCamera(it) }

    fun label(d: UsbDevice): String =
        listOfNotNull(d.manufacturerName, d.productName).joinToString(" ").ifBlank { "USB3 Vision camera" }
}

/** [UsbLink] over Android's USB host API. The phone must have been granted permission for [device]. */
class AndroidUsbLink(private val manager: UsbManager, val device: UsbDevice) : UsbLink {
    /** replaced by [reopen]; calls on a closed connection fail (-1) and are tried again by their callers */
    @Volatile private var conn: UsbDeviceConnection
    private val ctrlIf: UsbInterface
    private val streamIf: UsbInterface
    private val ctrlOut: UsbEndpoint
    private val ctrlIn: UsbEndpoint
    private val streamEp: UsbEndpoint

    init {
        ctrlIf = U3vUsb.controlInterface(device) ?: throw U3vException("Not a USB3 Vision camera (no control interface)")
        streamIf = U3vUsb.streamInterface(device) ?: throw U3vException("The camera has no image stream interface")
        fun bulk(i: UsbInterface, dir: Int): UsbEndpoint? = (0 until i.endpointCount).map { i.getEndpoint(it) }
            .firstOrNull { it.type == UsbConstants.USB_ENDPOINT_XFER_BULK && it.direction == dir }
        ctrlOut = bulk(ctrlIf, UsbConstants.USB_DIR_OUT) ?: throw U3vException("Camera control pipe (out) missing")
        ctrlIn = bulk(ctrlIf, UsbConstants.USB_DIR_IN) ?: throw U3vException("Camera control pipe (in) missing")
        streamEp = bulk(streamIf, UsbConstants.USB_DIR_IN) ?: throw U3vException("Camera image pipe missing")
        conn = manager.openDevice(device) ?: throw U3vException("Android would not open the camera (permission?)")
        if (!conn.claimInterface(ctrlIf, true)) { conn.close(); throw U3vException("Could not claim the camera's control interface") }
        if (!conn.claimInterface(streamIf, true)) { conn.close(); throw U3vException("Could not claim the camera's image interface") }
    }

    override fun controlOut(data: ByteArray, len: Int, timeoutMs: Int): Int =
        conn.bulkTransfer(ctrlOut, data, 0, len, timeoutMs)

    override fun controlIn(buf: ByteArray, len: Int, timeoutMs: Int): Int =
        conn.bulkTransfer(ctrlIn, buf, 0, len, timeoutMs.coerceAtLeast(1))

    override fun streamIn(buf: ByteArray, offset: Int, len: Int, timeoutMs: Int): Int =
        conn.bulkTransfer(streamEp, buf, offset, len, timeoutMs.coerceAtLeast(1))

    // ---- queued stream reads: many asynchronous requests always waiting on the image pipe.
    // A synchronous read leaves the pipe without a waiting read between calls; the dart's buffer
    // (about 128 KB, under a millisecond of picture) overflowed in those gaps and every picture broke.
    private val streamLock = Any()
    private var requests = HashSet<UsbRequest>()
    private var held: UsbRequest? = null      // handed to the caller, queued again on the next call
    private var waiting = 0
    override val streamReadsWaiting: Int get() = waiting

    // backlog: reads that were already finished when the app came to take them. While the app
    // keeps up, each read is still filling when it is asked for, and the wait for it is about a
    // millisecond (128 KB at 141 MB/s); a read taken at once was finished before the app got to it.
    private var readyRun = 0
    @Volatile private var backlogPeak = 0
    override fun takeStreamBacklogPeak(): Int = synchronized(streamLock) { val p = backlogPeak; backlogPeak = readyRun; p }

    @Volatile private var abandoned = 0
    override val abandonedReads: Int get() = abandoned
    /** the reads that never came back, kept referenced until the connection is reopened or closed */
    private val abandonedHeld = ArrayList<UsbRequest>()

    override fun streamOpen(size: Int, count: Int): Int = synchronized(streamLock) {
        closeRequests()
        var queued = 0
        while (queued < count) {
            val r = UsbRequest()
            if (!r.initialize(conn, streamEp)) { r.close(); break }
            val b = try { ByteBuffer.allocateDirect(size) } catch (_: OutOfMemoryError) { r.close(); break }
            r.clientData = b
            if (!r.queue(b)) { r.close(); break }
            requests += r
            queued++
        }
        waiting = queued
        queued
    }

    override fun streamNext(timeoutMs: Int): ByteBuffer? = synchronized(streamLock) {
        if (requests.isEmpty()) throw U3vException("The image reads are not running")
        held?.let { h -> held = null; requeue(h) }
        var r: UsbRequest
        val t0 = System.nanoTime()
        do {
            r = try {
                conn.requestWait(timeoutMs.coerceAtLeast(1).toLong())
            } catch (_: TimeoutException) {
                readyRun = 0
                return null
            } ?: throw U3vException("The camera's image pipe failed (unplugged?)")
            val ours = requests.contains(r)
            if (!ours) r.close()                                // left over from an earlier run
        } while (!ours)
        if (System.nanoTime() - t0 < READY_NS) {
            if (++readyRun > backlogPeak) backlogPeak = readyRun
        } else readyRun = 0
        waiting--
        held = r
        val b = r.clientData as ByteBuffer
        b.flip()                                                // position = bytes received → 0..limit
        b
    }

    private fun requeue(r: UsbRequest) {
        val b = r.clientData as ByteBuffer
        b.clear()
        if (r.queue(b)) { waiting++; return }
        requests.remove(r)
        r.close()
        if (waiting == 0) throw U3vException("The phone stopped taking USB reads from the camera")
    }

    override fun streamClose() = synchronized(streamLock) { closeRequests() }

    private fun closeRequests() {
        if (requests.isEmpty()) return
        held?.let { requests.remove(it); it.close() }
        held = null
        for (r in requests) try { r.cancel() } catch (_: Exception) { }
        val until = System.currentTimeMillis() + 1000
        while (waiting > 0 && System.currentTimeMillis() < until) {
            val r = try { conn.requestWait(100) } catch (_: TimeoutException) { continue } ?: break
            if (requests.remove(r)) waiting--
            r.close()
        }
        // reads that never came back stay allocated until the connection closes: closing them now
        // could let the kernel write into freed memory. They still count against the phone's USB
        // memory (16 MB on most phones), so the caller reopens the connection ([abandonedReads]).
        if (waiting > 0) { abandoned += waiting; abandonedHeld += requests }
        requests = HashSet()
        waiting = 0
        readyRun = 0
    }

    override fun reopen(): Boolean = synchronized(streamLock) {
        closeRequests()
        val old = conn
        try { old.releaseInterface(streamIf) } catch (_: Exception) { }
        try { old.releaseInterface(ctrlIf) } catch (_: Exception) { }
        // closing the connection makes the kernel take back every read it still held
        try { old.close() } catch (_: Exception) { }
        abandoned = 0
        abandonedHeld.clear()
        val c = try { manager.openDevice(device) } catch (_: Exception) { null } ?: return false
        if (!c.claimInterface(ctrlIf, true) || !c.claimInterface(streamIf, true)) {
            try { c.close() } catch (_: Exception) { }
            return false
        }
        conn = c
        true
    }

    private companion object {
        /** a read handed over faster than this was already finished (a waited-for one takes about 1 ms) */
        const val READY_NS = 150_000L
    }

    /** a standard endpoint request over endpoint 0: CLEAR_FEATURE (1) or SET_FEATURE (3) of ENDPOINT_HALT */
    private fun haltFeature(request: Int, ep: UsbEndpoint): Boolean =
        conn.controlTransfer(0x02, request, 0, ep.address, null, 0, 1000) >= 0

    override fun clearStreamHalt(): Boolean = haltFeature(0x01, streamEp)

    override fun haltStream(): Boolean = haltFeature(0x03, streamEp)

    // SET_INTERFACE resets the pipe on the phone's side; then CLEAR_FEATURE(ENDPOINT_HALT) every
    // time: the dart stayed halted after SET_INTERFACE alone and refused "stream on" with
    // "stream endpoint halted" (build 12 on the phone). Linux resets the phone's side of the pipe
    // after a CLEAR_FEATURE(HALT) sent through usbfs too.
    override fun resetStreamPipe(): Boolean = synchronized(streamLock) {
        closeRequests()
        val set = conn.setInterface(streamIf)
        val cleared = clearStreamHalt()
        set || cleared
    }

    override fun resetControlPipe(): Boolean =
        conn.setInterface(ctrlIf) || (haltFeature(0x01, ctrlOut) and haltFeature(0x01, ctrlIn))

    override fun resetConfiguration(): Boolean {
        synchronized(streamLock) { closeRequests() }
        // Linux refuses SET_CONFIGURATION while an interface is claimed; with the same configuration
        // it resets the device's pipes and interfaces without unplugging it
        try { conn.releaseInterface(streamIf) } catch (_: Exception) { }
        try { conn.releaseInterface(ctrlIf) } catch (_: Exception) { }
        val set = try { device.configurationCount > 0 && conn.setConfiguration(device.getConfiguration(0)) } catch (_: Exception) { false }
        val claimed = conn.claimInterface(ctrlIf, true) and conn.claimInterface(streamIf, true)
        return set && claimed
    }

    override fun pipeStatus(): String {
        fun status(ep: UsbEndpoint): String {
            val b = ByteArray(2)
            val n = conn.controlTransfer(0x82, 0x00, 0, ep.address, b, 2, 500)
            return if (n < 2) "no answer ($n)" else if (b[0].toInt() and 1 != 0) "HALTED" else "ok"
        }
        // the device's own status: bits 2 and 3 say whether it may put the link in U1 / U2 sleep
        val d = ByteArray(2)
        val n = conn.controlTransfer(0x80, 0x00, 0, 0, d, 2, 500)
        val dev = if (n < 2) "no answer ($n)" else {
            val b = d[0].toInt()
            "link sleep U1 ${if (b and 4 != 0) "on" else "off"}, U2 ${if (b and 8 != 0) "on" else "off"}"
        }
        return "camera $dev, control out ${status(ctrlOut)}, control in ${status(ctrlIn)}, image ${status(streamEp)}"
    }

    override val streamMaxPacket: Int get() = streamEp.maxPacketSize

    override val speedName: String?
        get() = when {
            streamEp.maxPacketSize >= 1024 -> "USB 3 (5 Gbps)"
            streamEp.maxPacketSize >= 512 -> "USB 2 (480 Mbps): slower, check the cable and phone port"
            else -> null
        }

    override fun close() {
        try { streamClose() } catch (_: Exception) { }
        try { conn.releaseInterface(streamIf) } catch (_: Exception) { }
        try { conn.releaseInterface(ctrlIf) } catch (_: Exception) { }
        conn.close()
    }
}
