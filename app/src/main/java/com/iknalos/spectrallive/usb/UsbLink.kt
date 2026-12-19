package com.iknalos.spectrallive.usb

/**
 * The three USB pipes a USB3 Vision camera uses. [AndroidUsbLink] talks to the real camera;
 * tests use an in-memory fake camera behind the same interface.
 */
interface UsbLink {
    /** Sends [len] bytes on the control OUT pipe; returns bytes sent or a negative number on error. */
    fun controlOut(data: ByteArray, len: Int, timeoutMs: Int): Int

    /** Reads one control acknowledge into [buf]; returns bytes read or a negative number (timeout/error). */
    fun controlIn(buf: ByteArray, len: Int, timeoutMs: Int): Int

    /** Reads up to [len] bytes from the stream pipe into [buf] at [offset]; negative on timeout/error. */
    fun streamIn(buf: ByteArray, offset: Int, len: Int, timeoutMs: Int): Int

    /** Clears a halt (stall) on the stream pipe; returns true if the camera accepted it. */
    fun clearStreamHalt(): Boolean

    /** Largest packet on the stream pipe (1024 on USB 3 SuperSpeed, 512 on USB 2). */
    val streamMaxPacket: Int

    /** "USB 3 (SuperSpeed)", "USB 2 (High Speed)" ... or null if unknown. */
    val speedName: String?

    fun close()
}
