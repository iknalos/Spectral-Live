package com.iknalos.spectrallive.usb

import java.nio.ByteBuffer
import java.nio.ByteOrder

/** One image as it came over USB, before unpacking. */
class RawFrame(
    val blockId: Long,
    val pixelFormat: Int,
    val width: Int,
    val height: Int,
    val offsetX: Int,
    val offsetY: Int,
    val timestamp: Long,
    val data: ByteArray,
    val validBytes: Int,
    val status: Int,
)

/** How the image stream is cut into USB transfers (written to the camera's SIRM registers). */
data class StreamLayout(
    val payloadBytes: Long,
    val leaderBytes: Int,
    val trailerBytes: Int,
    val transferBytes: Int,
    val transferCount: Int,
    val final1Bytes: Int,
    val final2Bytes: Int,
    val alignment: Int,
)

/**
 * USB3 Vision streaming: configures the stream interface registers (SIRM) and reads frames as
 * leader → payload transfers → trailer, the way the standard lays them out.
 */
class U3vStream(
    private val dev: U3vDevice,
    private val link: UsbLink,
    private val log: (String) -> Unit = {},
    private val maxTransfer: Int = 1 shl 20,
) {
    companion object {
        const val LEADER_MAGIC = 0x4C563355     // "U3VL"
        const val TRAILER_MAGIC = 0x54563355    // "U3VT"
        const val SIRM_INFO = 0x00L
        const val SIRM_CONTROL = 0x04L
        const val SIRM_REQ_PAYLOAD = 0x08L
        const val SIRM_REQ_LEADER = 0x10L
        const val SIRM_REQ_TRAILER = 0x14L
        const val SIRM_MAX_LEADER = 0x18L
        const val SIRM_PAYLOAD_SIZE = 0x1CL
        const val SIRM_PAYLOAD_COUNT = 0x20L
        const val SIRM_TRANSFER1 = 0x24L
        const val SIRM_TRANSFER2 = 0x28L
        const val SIRM_MAX_TRAILER = 0x2CL
        /**
         * Reads kept waiting on the image pipe: size and count, most first (a phone that refuses
         * them gets fewer or smaller ones). 12 MB waiting holds about 89 ms of the dart's 141 MB/s,
         * so the phone may fall that far behind before the camera's own buffer (under 1 ms)
         * overflows. It stays under the 16 MB most phones allow for USB in all, so the control
         * pipe always has room.
         */
        val READ_PLANS = listOf(128 * 1024 to 96, 128 * 1024 to 64, 64 * 1024 to 128, 16 * 1024 to 256)
        /** the dart's data rate while it sends a picture, to say how long the waiting reads last */
        const val CAMERA_BYTES_PER_MS = 141_000.0
        /** fewer waiting reads than this is not enough to keep up: try a smaller size instead */
        const val MIN_WAITING = 8
        /**
         * Only empty reads for this long means the pipe failed. When the dart cuts a picture short it
         * sends empty packets until its next picture: the next leader ends that by itself, and a
         * restart in the middle of it can leave the camera not answering at all.
         */
        const val STUCK_MS = 500L
        const val STUCK_EMPTY_RUN = 64

        private fun align(v: Long, a: Int): Long = (v + a - 1) / a * a
    }

    /** size and number of the reads waiting on the image pipe while streaming ("" when stopped) */
    @Volatile var readPlan = ""; private set
    /** how many reads the phone accepted for the waiting queue (0 when stopped) */
    @Volatile var readsQueued = 0; private set
    /** most reads found already full at once since streaming started, in a good picture / in a broken one */
    @Volatile var backlogWorstGood = 0; private set
    @Volatile var backlogWorstBad = 0; private set
    @Volatile var reading = false; private set

    var layout: StreamLayout? = null; private set
    /** a leader that arrived where a trailer was expected, kept for the next picture */
    private var stashedLeader: ByteArray? = null
    private var payload = ByteArray(0)
    private var leader = ByteArray(0)
    private var trailer = ByteArray(0)

    @Volatile var framesOk = 0L; private set
    @Volatile var framesBad = 0L; private set
    @Volatile var lastProblem: String? = null; private set

    // health of the read queue, for Diagnostics and for noticing a stuck pipe
    @Volatile var readsDone = 0L; private set
    @Volatile var readsEmpty = 0L; private set
    @Volatile var quietSeconds = 0L; private set
    @Volatile var lastDataAt = 0L; private set
    private var emptyRun = 0
    private var emptySince = 0L
    /** empty reads in the picture being read (a cut-short picture) */
    private var emptiesInFrame = 0
    /**
     * Set when the pipe only gives empty reads: a USB read that fails (endpoint halted, transfer
     * error) comes back from Android as an empty read, with no reason. The caller restarts the stream.
     */
    @Volatile var pipeStuck = false; private set

    fun health(): String {
        val ago = if (lastDataAt == 0L) "never" else "${System.currentTimeMillis() - lastDataAt} ms ago"
        val w = link.streamReadsWaiting
        return "reads finished $readsDone, empty $readsEmpty, 1 s waits with nothing $quietSeconds, last data $ago" +
            (if (w >= 0 && reading) ", waiting now $w" else "") +
            (if (readsQueued > 0) ", most reads full at once: $backlogWorstGood of $readsQueued in good pictures, $backlogWorstBad in broken ones" else "")
    }

    /** One finished read from the queue, counted; null on timeout. Flags [pipeStuck] on a run of empty reads. */
    private fun next(timeoutMs: Int): ByteBuffer? {
        val c = link.streamNext(timeoutMs)
        if (c == null) { if (timeoutMs >= 1000) quietSeconds++; return null }
        c.order(ByteOrder.LITTLE_ENDIAN)
        readsDone++
        if (c.remaining() == 0) {
            readsEmpty++
            emptiesInFrame++
            val now = System.currentTimeMillis()
            if (emptyRun++ == 0) emptySince = now
            if (emptyRun >= STUCK_EMPTY_RUN && now - emptySince >= STUCK_MS) pipeStuck = true
        } else {
            emptyRun = 0
            lastDataAt = System.currentTimeMillis()
        }
        return c
    }

    private val sirm get() = dev.sirmAddress

    /** Stream off (safe to call any time). */
    fun disable() {
        try { dev.writeU32(sirm + SIRM_CONTROL, 0) } catch (e: Exception) { log("Stream off: ${e.message}") }
    }

    /** Reads whatever the camera still has queued from an earlier run, so the next frame starts clean. */
    fun drain() {
        stashedLeader = null
        val buf = ByteArray(64 * 1024)
        var total = 0
        val until = System.currentTimeMillis() + 1500
        while (System.currentTimeMillis() < until) {
            val n = link.streamIn(buf, 0, buf.size, 30)
            if (n <= 0) break
            total += n
        }
        if (total > 0) log("Discarded $total bytes left over in the camera")
    }

    /** Call after the image format is final (pixel format, size): sizes come from the camera. */
    fun configure(): StreamLayout {
        val info = dev.readU32(sirm + SIRM_INFO)
        val alignment = (1 shl ((info ushr 24) and 0xFF).toInt()).coerceIn(1, 1 shl 16)
        val reqPayload = dev.readU64(sirm + SIRM_REQ_PAYLOAD)
        val reqLeader = dev.readU32(sirm + SIRM_REQ_LEADER)
        val reqTrailer = dev.readU32(sirm + SIRM_REQ_TRAILER)
        if (reqPayload < 1) throw U3vException("The camera reports no image size")
        val maxT = (maxTransfer / alignment * alignment).coerceAtLeast(alignment)
        val leaderB = (if (reqLeader < 1) maxT.toLong() else align(reqLeader, alignment)).toInt()
        val trailerB = (if (reqTrailer < 1) maxT.toLong() else align(reqTrailer, alignment)).toInt()
        val tSize = minOf(reqPayload, maxT.toLong()).toInt()
        val tCount = (reqPayload / tSize).toInt()
        val final1 = align(reqPayload % tSize, alignment).toInt()
        val l = StreamLayout(reqPayload, leaderB, trailerB, tSize, tCount, final1, 0, alignment)
        dev.writeU32(sirm + SIRM_MAX_LEADER, leaderB.toLong())
        dev.writeU32(sirm + SIRM_MAX_TRAILER, trailerB.toLong())
        dev.writeU32(sirm + SIRM_PAYLOAD_SIZE, tSize.toLong())
        dev.writeU32(sirm + SIRM_PAYLOAD_COUNT, tCount.toLong())
        dev.writeU32(sirm + SIRM_TRANSFER1, final1.toLong())
        dev.writeU32(sirm + SIRM_TRANSFER2, 0)
        val packet = link.streamMaxPacket.coerceAtLeast(64)
        log("Stream: ${reqPayload / 1024} KB per frame = $tCount x ${tSize / 1024} KB + $final1 B; leader $leaderB B, trailer $trailerB B " +
            "(camera asks: payload $reqPayload B, leader $reqLeader B, trailer $reqTrailer B, alignment $alignment B, SI info 0x%08X; USB packet $packet B)".format(info))
        payload = ByteArray((tSize.toLong() * tCount + final1).toInt().coerceAtLeast(reqPayload.toInt()))
        // leader and trailer are read with whole USB packets: a read that is not whole packets fails
        // ("babble") if the camera sends more than it holds; a short packet still ends the read
        leader = ByteArray(align(leaderB.toLong(), packet).toInt())
        trailer = ByteArray(align(trailerB.toLong(), packet).toInt())
        traced = 0
        layout = l
        return l
    }

    fun enable() = dev.writeU32(sirm + SIRM_CONTROL, 1)

    /**
     * Queues many reads on the image pipe and keeps them queued until [stopReading]. Call before the
     * camera starts sending: from then on a read is always waiting, whatever the app is doing.
     */
    fun startReading() {
        stopReading()
        stashedLeader = null
        emptyRun = 0
        pipeStuck = false
        reading = false
        for ((size, count) in READ_PLANS) {
            val n = link.streamOpen(size, count)
            if (n >= MIN_WAITING || (n > 0 && size == READ_PLANS.last().first)) {
                reading = true
                readsQueued = n
                readPlan = "$n x ${size / 1024} KB"
                log("USB reads waiting: $readPlan (${n.toLong() * size / 1024} KB, %.0f ms of picture)".format(n.toLong() * size / CAMERA_BYTES_PER_MS) +
                    if (n < count) "; the phone took $n of $count" else "")
                return
            }
            link.streamClose()
            log("The phone refused USB reads of ${size / 1024} KB" + if (n > 0) " after $n" else "")
        }
        throw U3vException("The phone would not keep any USB reads waiting for the camera")
    }

    fun stopReading() {
        if (!reading) return
        reading = false
        readPlan = ""
        readsQueued = 0
        link.streamClose()
    }

    /**
     * Hands the image buffer of the frame just read to the caller and puts [next] (same size) in
     * its place, so the next read can start at once while the caller unpacks this one.
     */
    fun exchangePayload(next: ByteArray): ByteArray {
        require(next.size == payload.size) { "buffer of ${next.size} B, the stream needs ${payload.size} B" }
        val filled = payload
        payload = next
        return filled
    }

    val payloadBytes: Int get() = payload.size

    /** pictures traced into the log so far (the first few good and broken ones, for Diagnostics) */
    private var traced = 0
    private var goodTraced = 0
    private var trace: StringBuilder? = null
    private var runSize = -1
    private var runCount = 0

    /** notes one finished read in the trace: sizes run-length coded, odd small ones with their bytes */
    private fun traceChunk(c: ByteBuffer, m: Int, packet: Int) {
        val t = trace ?: return
        if (m in 1 until 64 && m % packet != 0) {
            flushRun(t)
            t.append(" $m [${hex(c, m)}]")
            return
        }
        if (m == runSize) { runCount++; return }
        flushRun(t)
        runSize = m; runCount = 1
    }

    private fun flushRun(t: StringBuilder) {
        if (runCount > 0) t.append(if (runCount > 1) " ${runSize}x$runCount" else " $runSize")
        runSize = -1; runCount = 0
    }

    private fun hex(b: ByteArray, n: Int): String =
        (0 until minOf(n, 16)).joinToString("") { "%02X".format(b[it]) } + if (n > 16) "…" else ""

    private fun hex(c: ByteBuffer, n: Int): String =
        (0 until minOf(n, 16)).joinToString("") { "%02X".format(c.get(it)) } + if (n > 16) "…" else ""

    /** Where a trailer for [m] bytes of read [c] starts (magic, and its size field reaching the end), or -1. */
    private fun findTrailer(c: ByteBuffer, m: Int): Int {
        for (p in maxOf(0, m - trailer.size)..(m - 12)) {
            if (c.getInt(p) == TRAILER_MAGIC && (c.getShort(p + 6).toInt() and 0xFFFF) == m - p) return p
        }
        return -1
    }

    /**
     * Reads the next whole frame (blocking up to about [timeoutMs]). Returns null on timeout or a
     * broken frame (counted in [framesBad], reason in [lastProblem]); the caller just tries again.
     * The returned frame's data array is reused by the next call: copy or unpack it first.
     *
     * Works on the finished reads of the queue ([startReading]): a read ends when full or at the
     * camera's short packet, so the leader and the trailer each come as a small read of their own,
     * unless the image ends on a whole packet: then the trailer finishes the last image read.
     * [gapMs]: the longest pause inside a picture before it counts as broken (longer than the
     * exposure, in case a camera sends the leader before it exposes).
     */
    fun readFrame(timeoutMs: Int, gapMs: Int = 1000): RawFrame? {
        val l = layout ?: throw IllegalStateException("stream not configured")
        if (!reading) throw IllegalStateException("startReading() first")
        if (pipeStuck) return null          // already reported; waiting for the stream to be restarted
        val packet = link.streamMaxPacket.coerceAtLeast(64)
        // 1. leader (skip anything else until one arrives: re-sync after a hiccup)
        val until = System.currentTimeMillis() + timeoutMs
        var n: Int
        var skipped = 0L
        val kept = stashedLeader
        if (kept != null) {
            // the previous picture ended with this picture's leader: use it
            stashedLeader = null
            n = minOf(kept.size, leader.size)
            kept.copyInto(leader, 0, 0, n)
        } else while (true) {
            val left = (until - System.currentTimeMillis()).toInt()
            if (left <= 0) return null
            val c = next(left) ?: return null
            if (pipeStuck) return bad("the image pipe failed: only empty USB reads (halted or a transfer error)")
            val m = c.remaining()
            if (m >= 12 && c.getInt(0) == LEADER_MAGIC) {
                n = minOf(m, leader.size)
                c.get(leader, 0, n)
                break
            }
            skipped += m
        }
        val lb = ByteBuffer.wrap(leader, 0, n).order(ByteOrder.LITTLE_ENDIAN)
        emptiesInFrame = 0
        link.takeStreamBacklogPeak()          // counting starts again with this picture
        val blockId = lb.getLong(8)
        val payloadType = if (n >= 20) lb.getShort(18).toInt() and 0xFFFF else 0
        trace = if (goodTraced < 2 || framesBad < 3)
            StringBuilder((if (skipped > 0) "skipped $skipped B; " else "") + "leader $n B [${hex(leader, n)}]; reads:") else null
        runSize = -1; runCount = 0
        val t0 = System.nanoTime()
        // still read the rest of a non-image block, so the next leader lines up
        val notImage = payloadType != 1 && payloadType != 0x4001
        val ts = if (n >= 28) lb.getLong(20) else 0L
        val pf = if (n >= 32) lb.getInt(28) else 0
        val w = if (n >= 36) lb.getInt(32) else 0
        val h = if (n >= 40) lb.getInt(36) else 0
        val ox = if (n >= 44) lb.getInt(40) else 0
        val oy = if (n >= 48) lb.getInt(44) else 0

        // 2. image data, read after read, until the trailer
        var got = 0
        var tn = 0
        while (true) {
            val c = next(gapMs)
                ?: return bad(if (got < l.payloadBytes) "image data stopped after $got of ${l.payloadBytes} bytes (nothing for %.1f s)".format(gapMs / 1000.0)
                              else "no trailer after the image (nothing for %.1f s)".format(gapMs / 1000.0))
            if (pipeStuck) return bad("the image pipe failed after $got of ${l.payloadBytes} image bytes: only empty USB reads for $STUCK_MS ms (halted or a transfer error)")
            val m = c.remaining()
            traceChunk(c, m, packet)
            if (m == 0) continue                                    // empty packet closing a transfer
            // the trailer ends a read with a short packet: alone, or after the last image bytes
            val tPos = if (m % packet != 0 && m >= 12) findTrailer(c, m) else -1
            val data = if (tPos >= 0) tPos else m
            if (data > 0) {
                if (tPos < 0 && m < packet && m >= 12 && c.getInt(0) == LEADER_MAGIC) {
                    // the next picture began before this one ended
                    stashedLeader = ByteArray(minOf(m, leader.size)).also { c.get(it) }
                    return bad("the camera cut the picture short at $got of ${l.payloadBytes} image bytes" +
                        (if (emptiesInFrame > 0) " (then $emptiesInFrame empty reads)" else "") + "; the next picture began")
                }
                if (got + data > payload.size)
                    return bad("no trailer after the image ($got of ${l.payloadBytes} image bytes, then $m bytes starting 0x%08X)".format(c.getInt(0)))
                c.get(payload, got, data)
                got += data
            }
            if (tPos >= 0) {
                tn = minOf(m - tPos, trailer.size)
                c.position(tPos)
                c.get(trailer, 0, tn)
                break
            }
        }
        val ms = (System.nanoTime() - t0) / 1_000_000
        trace?.let { t -> flushRun(t); t.append("; trailer $tn B [${hex(trailer, tn)}]; $ms ms") }

        // 3. trailer
        val tb = ByteBuffer.wrap(trailer).order(ByteOrder.LITTLE_ENDIAN)
        val status = if (tn >= 18) tb.getShort(16).toInt() and 0xFFFF else 0
        val valid = if (tn >= 28) tb.getLong(20) else got.toLong()
        if (tn < 16) return bad("trailer of only $tn bytes")
        if (tb.getLong(8) != blockId) return bad("trailer belongs to another frame")
        if (status != 0) return bad("camera flagged the frame: ${U3vDevice.statusName(status)} (status 0x%04X, $got of ${l.payloadBytes} image bytes, valid $valid, $emptiesInFrame empty reads)".format(status))
        if (notImage) return bad("payload type 0x%04X is not an image".format(payloadType))
        val expected = w.toLong() * h * bitsPerPixel(pf) / 8
        // a damaged header must never reach the unpacker (it sizes its buffer from it)
        if (w <= 0 || h <= 0 || bitsPerPixel(pf) <= 0 || expected > payload.size)
            return bad("the picture header gives an impossible size (${w}x$h, format 0x%08X, buffer ${payload.size} B)".format(pf))
        if (expected > 0 && got < expected) return bad("incomplete frame ($got of $expected bytes)")
        // the camera's own count of valid bytes: a picture it marks short must not be shown with old pixels in its tail
        if (expected > 0 && valid < expected) return bad("incomplete frame: the camera marked $valid of $expected bytes valid")
        framesOk++
        val peak = link.takeStreamBacklogPeak()
        if (peak > backlogWorstGood) backlogWorstGood = peak
        trace?.let { if (goodTraced < 2) { goodTraced++; traced++; log("Good picture $blockId (${w}x$h, $got B) read trace: $it") } }
        trace = null
        return RawFrame(blockId, pf, w, h, ox, oy, ts, payload, minOf(valid, got.toLong()).toInt(), status)
    }

    private var lastBadLog = 0L

    /**
     * Who cut the picture, from the reads the phone found already full: all of them full means no
     * read was left for the camera (the phone fell behind); reads still waiting means the camera
     * or the USB link cut it, not the app.
     */
    private fun backlogNote(): String {
        val q = readsQueued
        if (q <= 0) return ""
        val peak = link.takeStreamBacklogPeak()
        if (peak > backlogWorstBad) backlogWorstBad = peak
        return if (peak >= q - 1) " [phone fell behind: $peak of $q reads were already full, none was left for the camera]"
        else " [reads were waiting (at most $peak of $q full): the camera or the USB link cut it, not the phone]"
    }

    private fun bad(whyIn: String): RawFrame? {
        val why = whyIn + backlogNote()
        framesBad++
        lastProblem = why
        val now = System.currentTimeMillis()
        if (framesBad <= 3) {
            trace?.let { t -> flushRun(t) }
            log("Broken picture: $why")
            trace?.let { log("  read trace: $it"); traced++ }
            lastBadLog = now
        } else if (now - lastBadLog >= 2000) {
            // every later break is still in the log (at most one line every 2 s), not only the first three
            log("Broken picture ($framesBad so far, $framesOk good): $why")
            lastBadLog = now
        }
        trace = null
        return null
    }
}
