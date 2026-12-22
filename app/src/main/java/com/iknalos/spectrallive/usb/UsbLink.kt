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

    /**
     * One read of up to [len] bytes from the stream pipe into [buf] at [offset]; negative on
     * timeout/error. Only for clearing leftovers while the stream is off: between two such reads no
     * read is waiting, and a streaming camera with a small buffer drops the picture in that gap.
     */
    fun streamIn(buf: ByteArray, offset: Int, len: Int, timeoutMs: Int): Int

    /**
     * Starts keeping [count] reads of [size] bytes waiting on the stream pipe all the time
     * (asynchronous USB requests), so the camera can always send. Returns how many the phone
     * accepted (0 if it refused reads this big; the caller then tries smaller ones).
     */
    fun streamOpen(size: Int, count: Int): Int

    /**
     * The next finished read, in order, as bytes from position 0 to limit. A read ends when it is
     * full or at the camera's short (or empty) packet. The buffer stays valid until the next call,
     * which queues that read again. Null on timeout; throws [U3vException] if the pipe failed.
     */
    fun streamNext(timeoutMs: Int): java.nio.ByteBuffer?

    /** Cancels the waiting reads (safe to call any time). */
    fun streamClose()

    /** reads waiting on the stream pipe right now (-1 if unknown), for Diagnostics */
    val streamReadsWaiting: Int get() = -1

    /**
     * The most finished reads the app found already full, one after the other, when it came to
     * take them, since the last call (then counting starts again). If it reaches the number of
     * reads queued, no read was left for the camera: the phone fell behind, not the camera or the
     * cable. 0 if unknown.
     */
    fun takeStreamBacklogPeak(): Int = 0

    /**
     * Stream reads that never came back after being cancelled: the phone's USB driver still holds
     * them, and with them part of its limited USB memory. [reopen] frees them.
     */
    val abandonedReads: Int get() = 0

    /**
     * Closes the USB connection and opens it again (interfaces claimed again): the phone's side
     * starts over as after unplugging, and every read its driver still held is freed. The camera
     * itself is not reset. True if it worked.
     */
    fun reopen(): Boolean = false

    /** Clears a halt (stall) on the stream pipe; returns true if the camera accepted it. */
    fun clearStreamHalt(): Boolean

    /**
     * SET_FEATURE(ENDPOINT_HALT) on the stream pipe: the camera stops sending and drops the
     * picture it was in the middle of (USB3 Vision). Send it while reads are still waiting, so the
     * phone sees the halt too. True if the camera took it.
     */
    fun haltStream(): Boolean = false

    /**
     * Resets the stream pipe on both sides (halt cleared, USB sequence numbers back to 0) with
     * SET_INTERFACE; falls back to [clearStreamHalt]. Call with no reads waiting.
     */
    fun resetStreamPipe(): Boolean = clearStreamHalt()

    /** The same reset for the two control pipes. True if it went through. */
    fun resetControlPipe(): Boolean = false

    /**
     * The strongest reset an app can do without unplugging: interfaces released, SET_CONFIGURATION
     * (the camera resets all its pipes), interfaces claimed again. Cancels the stream reads.
     */
    fun resetConfiguration(): Boolean = false

    /** GET_STATUS of each pipe, asked over USB endpoint 0, for the log: "control out ok, ..., image HALTED". */
    fun pipeStatus(): String = ""

    /** Largest packet on the stream pipe (1024 on USB 3 SuperSpeed, 512 on USB 2). */
    val streamMaxPacket: Int

    /** "USB 3 (SuperSpeed)", "USB 2 (High Speed)" ... or null if unknown. */
    val speedName: String?

    fun close()
}
