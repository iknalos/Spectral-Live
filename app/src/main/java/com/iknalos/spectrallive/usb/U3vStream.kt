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
        /** first size tried for one Android USB read (falls back to smaller ones if refused) */
        const val FIRST_READ = 256 * 1024
        const val MIN_READ = 16 * 1024

        private fun align(v: Long, a: Int): Long = (v + a - 1) / a * a
    }

    /** Size of one Android USB read on the stream pipe; drops if the phone refuses bigger ones. */
    @Volatile var readBytes = FIRST_READ; private set

    var layout: StreamLayout? = null; private set
    /** a leader that arrived where a trailer was expected, kept for the next picture */
    private var stashedLeader: ByteArray? = null
    private var payload = ByteArray(0)
    private var leader = ByteArray(0)
    private var trailer = ByteArray(0)

    @Volatile var framesOk = 0L; private set
    @Volatile var framesBad = 0L; private set
    @Volatile var lastProblem: String? = null; private set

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

    private fun traceRead(r: Int) {
        val t = trace ?: return
        if (r == runSize) { runCount++; return }
        flushRun(t)
        runSize = r; runCount = 1
    }

    private fun flushRun(t: StringBuilder) {
        if (runCount > 0) t.append(if (runCount > 1) " ${runSize}x$runCount" else " $runSize")
        runSize = -1; runCount = 0
    }

    private fun hex(b: ByteArray, n: Int): String =
        (0 until minOf(n, 16)).joinToString("") { "%02X".format(b[it]) } + if (n > 16) "…" else ""

    /**
     * Reads the next whole frame (blocking up to about [timeoutMs]). Returns null on timeout or a
     * broken frame (counted in [framesBad], reason in [lastProblem]); the caller just tries again.
     * The returned frame's data array is reused by the next call: copy or unpack it first.
     */
    fun readFrame(timeoutMs: Int): RawFrame? {
        val l = layout ?: throw IllegalStateException("stream not configured")
        // 1. leader (skip anything else until one arrives: re-sync after a hiccup)
        val until = System.currentTimeMillis() + timeoutMs
        var n: Int
        var lb: ByteBuffer
        while (true) {
            val left = (until - System.currentTimeMillis()).toInt()
            if (left <= 0) return null
            val kept = stashedLeader
            if (kept != null) {
                // the previous picture's trailer read got this picture's leader instead: use it
                stashedLeader = null
                n = minOf(kept.size, leader.size)
                kept.copyInto(leader, 0, 0, n)
            } else n = link.streamIn(leader, 0, minOf(leader.size, readBytes), left)
            if (n < 0) return null
            lb = ByteBuffer.wrap(leader, 0, n).order(ByteOrder.LITTLE_ENDIAN)
            if (n >= 12 && lb.getInt(0) == LEADER_MAGIC) break
        }
        val blockId = lb.getLong(8)
        val payloadType = if (n >= 20) lb.getShort(18).toInt() and 0xFFFF else 0
        trace = if (goodTraced < 2 || framesBad < 3) StringBuilder("leader $n B [${hex(leader, n)}]; image reads:") else null
        runSize = -1; runCount = 0
        // still read the rest of a non-image block, so the next leader lines up
        val notImage = payloadType != 1 && payloadType != 0x4001
        val ts = if (n >= 28) lb.getLong(20) else 0L
        val pf = if (n >= 32) lb.getInt(28) else 0
        val w = if (n >= 36) lb.getInt(32) else 0
        val h = if (n >= 40) lb.getInt(36) else 0
        val ox = if (n >= 44) lb.getInt(40) else 0
        val oy = if (n >= 48) lb.getInt(44) else 0

        // 2. payload. Each of the camera's transfers is read in pieces of at most [readBytes]: one
        // Android read of 1 MB needs a 1 MB block of kernel memory and fails on phones (the first
        // real test stopped "after 0 bytes"). A piece shorter than asked that is a whole number of
        // USB packets means the phone returned less, not that the image ended; a short packet
        // (not a whole number of packets) or an empty one ends the camera's transfer.
        var got = 0
        var trailerSeen = false
        var trailerLen = 0
        var ended = false
        val packet = link.streamMaxPacket.coerceAtLeast(64)
        val pieces = ArrayList<Int>(l.transferCount + 1)
        repeat(l.transferCount) { pieces += l.transferBytes }
        if (l.final1Bytes > 0) pieces += l.final1Bytes
        transfers@ for (size in pieces) {
            var inThis = 0
            var zlpSkipped = false
            while (inThis < size) {
                val want = minOf(size - inThis, readBytes, payload.size - got)
                if (want <= 0) break@transfers
                val t0 = System.nanoTime()
                val r = link.streamIn(payload, got, want, 1000)
                val ms = (System.nanoTime() - t0) / 1_000_000
                if (r < 0) {
                    if (ms < 200 && readBytes > MIN_READ) {
                        // refused at once (no memory for a read this big): retry the same piece smaller
                        readBytes = maxOf(MIN_READ, readBytes / 4 / packet * packet)
                        log("The phone refused a ${want / 1024} KB USB read; reading ${readBytes / 1024} KB at a time")
                        continue
                    }
                    return bad("image data stopped after $got bytes (a ${want / 1024} KB read failed after $ms ms)")
                }
                if (r in 12..trailer.size && ByteBuffer.wrap(payload, got, r).order(ByteOrder.LITTLE_ENDIAN).getInt(got) == TRAILER_MAGIC) {
                    // frame ended early: the trailer came instead of more data
                    System.arraycopy(payload, got, trailer, 0, r)
                    trailerSeen = true
                    trailerLen = r
                    break@transfers
                }
                traceRead(r)
                if (r == 0 && inThis == 0 && !zlpSkipped) { zlpSkipped = true; continue }   // empty packet closing the last transfer
                got += r
                inThis += r
                if (r == 0 || r % packet != 0) { ended = inThis < size; break }   // short packet: this transfer is over
            }
            if (ended) break                // the image data ended before the layout said
        }

        // The trailer can arrive in the same read as the last image bytes: when the image ends on a
        // whole USB packet and the read asked for more (the final transfer is padded up to the
        // camera's alignment), the camera's short trailer packet completes that read. Find it at the
        // end by its magic and its own size field.
        if (!trailerSeen && got >= 12) {
            for (pos in maxOf(0, got - trailer.size)..(got - 12)) {
                if (le32(payload, pos) == TRAILER_MAGIC && le16(payload, pos + 6) == got - pos) {
                    System.arraycopy(payload, pos, trailer, 0, got - pos)
                    trailerSeen = true
                    trailerLen = got - pos
                    got = pos
                    break
                }
            }
        }

        // 3. trailer (an empty packet may close the last image transfer first: skip a few)
        var status = 0
        var valid = got.toLong()
        var tn = trailerLen
        if (!trailerSeen) {
            var empties = 0
            while (true) {
                tn = link.streamIn(trailer, 0, minOf(trailer.size, readBytes), 1000)
                if (tn == 0 && empties++ < 3) continue
                break
            }
        }
        trace?.let { t -> flushRun(t); t.append("; trailer ${if (trailerSeen) "inside the image data" else "read"} $tn B" + if (tn > 0) " [${hex(trailer, tn)}]" else "") }
        if (tn < 12 || le32(trailer, 0) != TRAILER_MAGIC) {
            val then = when {
                tn < 0 -> "nothing within 1 s"
                tn == 0 -> "only empty packets"
                tn >= 12 && le32(trailer, 0) == LEADER_MAGIC -> {
                    stashedLeader = trailer.copyOf(tn)
                    "the next picture's leader"
                }
                tn >= 4 -> "$tn bytes starting 0x%08X".format(le32(trailer, 0))
                else -> "$tn bytes"
            }
            return bad("no trailer after the image ($got of ${l.payloadBytes} image bytes, then $then)")
        }
        val tb = ByteBuffer.wrap(trailer).order(ByteOrder.LITTLE_ENDIAN)
        status = tb.getShort(16).toInt() and 0xFFFF
        if (tn >= 28) valid = tb.getLong(20)
        if (tb.getLong(8) != blockId) return bad("trailer belongs to another frame")
        if (status != 0) return bad("camera flagged the frame: ${U3vDevice.statusName(status)}")
        if (notImage) return bad("payload type 0x%04X is not an image".format(payloadType))
        val expected = w.toLong() * h * bitsPerPixel(pf) / 8
        if (expected > 0 && got < expected) return bad("incomplete frame ($got of $expected bytes)")
        framesOk++
        trace?.let { if (goodTraced < 2) { goodTraced++; traced++; log("Good picture $blockId (${w}x$h, $got B) read trace: $it") } }
        trace = null
        return RawFrame(blockId, pf, w, h, ox, oy, ts, payload, minOf(valid, got.toLong()).toInt(), status)
    }

    private fun bad(why: String): RawFrame? {
        framesBad++
        lastProblem = why
        if (framesBad <= 3) {
            log("Broken picture: $why")
            trace?.let { log("  read trace: $it"); traced++ }
        }
        trace = null
        return null
    }

    private fun le32(b: ByteArray, at: Int): Int = ByteBuffer.wrap(b, at, 4).order(ByteOrder.LITTLE_ENDIAN).getInt(at)
    private fun le16(b: ByteArray, at: Int): Int = (ByteBuffer.wrap(b, at, 2).order(ByteOrder.LITTLE_ENDIAN).getShort(at).toInt()) and 0xFFFF
}
