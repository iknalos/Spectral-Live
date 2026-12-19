package com.iknalos.spectrallive.usb

import android.hardware.usb.UsbConstants
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbDeviceConnection
import android.hardware.usb.UsbEndpoint
import android.hardware.usb.UsbInterface
import android.hardware.usb.UsbManager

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
class AndroidUsbLink(manager: UsbManager, val device: UsbDevice) : UsbLink {
    private val conn: UsbDeviceConnection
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

    override fun clearStreamHalt(): Boolean {
        // standard CLEAR_FEATURE(ENDPOINT_HALT) to the stream endpoint
        val r = conn.controlTransfer(0x02, 0x01, 0, streamEp.address, null, 0, 1000)
        return r >= 0
    }

    override val streamMaxPacket: Int get() = streamEp.maxPacketSize

    override val speedName: String?
        get() = when {
            streamEp.maxPacketSize >= 1024 -> "USB 3 (5 Gbps)"
            streamEp.maxPacketSize >= 512 -> "USB 2 (480 Mbps): slower, check the cable and phone port"
            else -> null
        }

    override fun close() {
        try { conn.releaseInterface(streamIf) } catch (_: Exception) { }
        try { conn.releaseInterface(ctrlIf) } catch (_: Exception) { }
        conn.close()
    }
}
