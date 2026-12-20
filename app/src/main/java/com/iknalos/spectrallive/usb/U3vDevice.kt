package com.iknalos.spectrallive.usb

import com.iknalos.spectrallive.genicam.RegisterPort
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.ZipInputStream

class U3vException(msg: String) : IOException(msg)

/** What every USB3 Vision camera reports about itself (its bootstrap registers). */
data class DeviceInfo(
    val manufacturer: String,
    val model: String,
    val family: String,
    val deviceVersion: String,
    val manufacturerInfo: String,
    val serial: String,
    val userName: String,
    val genCpVersion: String,
    val u3vVersion: String,
    val maxCommandBytes: Int,
    val maxAckBytes: Int,
    val streamChannels: Int,
    val sirmAddress: Long,
    val manifestAddress: Long,
    val xmlFile: String,
    val xmlBytes: Int,
    /** ABRM Device Capability flags (bit 0 user defined name, bit 8 family name, ...) */
    val capability: Long = 0L,
)

/**
 * USB3 Vision control channel (GenCP over the control bulk pipes): register reads and writes, the
 * bootstrap registers (ABRM/SBRM), and the camera's GenICam XML from its manifest table.
 * All multi-byte fields are little-endian, as USB3 Vision requires.
 */
class U3vDevice(private val link: UsbLink, private val log: (String) -> Unit = {}) : RegisterPort {

    companion object {
        const val MAGIC_CMD = 0x43563355           // "U3VC"
        /** after a request the camera did not answer at all, further requests fail at once for this long */
        const val SILENT_MS = 3000L
        const val READMEM_CMD = 0x0800
        const val READMEM_ACK = 0x0801
        const val WRITEMEM_CMD = 0x0802
        const val WRITEMEM_ACK = 0x0803
        const val PENDING_ACK = 0x0805
        const val FLAG_REQUEST_ACK = 0x4000
        const val HEADER = 12

        // ABRM (technology agnostic bootstrap registers)
        const val ABRM_GENCP_VERSION = 0x0000L
        const val ABRM_MANUFACTURER = 0x0004L
        const val ABRM_MODEL = 0x0044L
        const val ABRM_FAMILY = 0x0084L
        const val ABRM_DEVICE_VERSION = 0x00C4L
        const val ABRM_MANUFACTURER_INFO = 0x0104L
        const val ABRM_SERIAL = 0x0144L
        const val ABRM_USER_NAME = 0x0184L
        const val ABRM_DEVICE_CAPABILITY = 0x01C4L
        const val ABRM_MAX_RESPONSE_MS = 0x01CCL

        // Device Capability bits (bit 0 = least significant). Family Name and User Defined Name are
        // optional registers: read them only when the camera says it has them. (The Basler dart did
        // not answer a read of the family name at all, so the first real connection failed there.)
        const val CAP_USER_NAME = 0
        const val CAP_FAMILY_NAME = 8
        const val ABRM_MANIFEST_ADDRESS = 0x01D0L
        const val ABRM_SBRM_ADDRESS = 0x01D8L

        // SBRM (USB3 Vision bootstrap registers), offsets from the SBRM address
        const val SBRM_U3V_VERSION = 0x0000L
        const val SBRM_MAX_CMD = 0x0014L
        const val SBRM_MAX_ACK = 0x0018L
        const val SBRM_STREAM_CHANNELS = 0x001CL
        const val SBRM_SIRM_ADDRESS = 0x0020L

        fun statusName(s: Int): String = when (s) {
            0x8001 -> "not implemented"
            0x8002 -> "invalid parameter"
            0x8003 -> "invalid address"
            0x8004 -> "write protected"
            0x8005 -> "bad alignment"
            0x8006 -> "access denied"
            0x8007 -> "busy"
            0x800B -> "message timeout"
            0x800E -> "invalid header"
            0x800F -> "wrong configuration"
            0xA001 -> "resend not supported"
            0xA002 -> "stream endpoint halted"
            0xA003 -> "payload size not aligned"
            0xA004 -> "stream registers inconsistent"
            0xA100 -> "data discarded"
            0xA101 -> "data overrun"
            else -> "error 0x%04X".format(s)
        }
    }

    private val lock = Any()
    private var requestId = 0
    // safe until the camera tells us its real limits (SBRM)
    var maxCmd = 256; private set
    var maxAck = 256; private set
    private var responseMs = 500
    var sbrmAddress = 0L; private set
    var sirmAddress = 0L; private set
    var info: DeviceInfo? = null; private set

    /** Total register traffic, for the diagnostics page. */
    @Volatile var transactions = 0L; private set
    @Volatile var retries = 0L; private set

    // ------------------------------------------------------------------ GenCP transactions

    private fun nextId(): Int {
        requestId = (requestId + 1) and 0xFFFF
        if (requestId == 0) requestId = 1
        return requestId
    }

    /**
     * Until when calls fail at once: after a transaction the camera would not take at all (every
     * try "sending failed", as the frozen dart did), further ones would each wait out their
     * timeouts (3 s apiece) and hold up the camera thread for minutes. A successful transaction
     * ends it; [probe] ignores it.
     */
    @Volatile private var silentUntil = 0L

    /** Reads answers still waiting on the control pipe (late answers to tries given up on); returns how many. */
    private fun drainAcks(): Int {
        val buf = ByteArray(maxAck.coerceAtLeast(64))
        var n = 0
        while (n < 16 && link.controlIn(buf, buf.size, 20) >= 0) n++
        return n
    }

    /**
     * After the image pipe was halted or the USB configuration reset: the control pipe reset, old
     * answers read, and the not-answering window ended, so the next request really asks the camera.
     */
    fun recoverControl(): Boolean = synchronized(lock) {
        val ok = link.resetControlPipe()
        drainAcks()
        silentUntil = 0L
        ok
    }

    /** Asks the camera one thing once (its GenCP version), ignoring the not-answering window: true if it answered. */
    fun probe(): Boolean = try {
        transact(READMEM_CMD, ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN).putLong(0).putShort(0).putShort(4).array(),
            READMEM_ACK, tries = 1, probe = true) { "reading 0x0 (4 bytes, is it answering?)" }
        true
    } catch (_: Exception) { false }

    /** One command + acknowledge exchange; returns the acknowledge's data part. */
    private fun transact(command: Int, scd: ByteArray, expectAck: Int, tries: Int = 3, probe: Boolean = false, what: () -> String): ByteArray = synchronized(lock) {
        if (!probe && System.currentTimeMillis() < silentUntil)
            throw U3vException("Camera did not answer ${what()}: it is not answering (no answer to the last request)")
        var lastError = "no answer"
        val ack = ByteArray(maxAck.coerceAtLeast(64))
        var pipeReset = false
        repeat(tries) { attempt ->
            if (attempt > 0) retries++
            if (lastError.startsWith("sending failed") && !pipeReset) {
                // the camera would not take the request: its control pipe may be halted, or an
                // answer to an earlier try may still be waiting to be read
                pipeReset = true
                val ok = link.resetControlPipe()
                val left = drainAcks()
                log("  control pipe reset: ${if (ok) "yes" else "no"}" + if (left > 0) ", $left old answers read" else "")
            }
            val id = nextId()
            val pkt = ByteBuffer.allocate(HEADER + scd.size).order(ByteOrder.LITTLE_ENDIAN)
            pkt.putInt(MAGIC_CMD)
            pkt.putShort(FLAG_REQUEST_ACK.toShort())
            pkt.putShort(command.toShort())
            pkt.putShort(scd.size.toShort())
            pkt.putShort(id.toShort())
            pkt.put(scd)
            val sent = link.controlOut(pkt.array(), pkt.capacity(), 1000)
            if (sent != pkt.capacity()) {
                lastError = "sending failed ($sent)"
                log("Try ${attempt + 1} of $tries, ${what()}: $lastError")
                return@repeat
            }
            transactions++
            var deadline = System.currentTimeMillis() + responseMs + 200
            val latest = System.currentTimeMillis() + 10_000        // PENDING_ACKs may not stretch one try further
            while (true) {
                val left = (deadline - System.currentTimeMillis()).toInt()
                if (left <= 0) { lastError = "no answer in time"; break }
                val n = link.controlIn(ack, ack.size, left)
                if (n < HEADER) {
                    lastError = if (n < 0) "no answer in time" else "short answer ($n bytes)"
                    if (n < 0) break else continue
                }
                val b = ByteBuffer.wrap(ack, 0, n).order(ByteOrder.LITTLE_ENDIAN)
                val magic = b.int
                val status = b.short.toInt() and 0xFFFF
                val cmd = b.short.toInt() and 0xFFFF
                val len = b.short.toInt() and 0xFFFF
                val ackId = b.short.toInt() and 0xFFFF
                if (magic != MAGIC_CMD) { lastError = "bad answer ($n bytes, prefix 0x%08X)".format(magic); continue }
                if (cmd == PENDING_ACK) {
                    // the camera needs longer: SCD = reserved(2) + timeout ms(2)
                    val extra = if (len >= 4 && n >= HEADER + 4) (ByteBuffer.wrap(ack, HEADER + 2, 2).order(ByteOrder.LITTLE_ENDIAN).short.toInt() and 0xFFFF) else 1000
                    deadline = minOf(System.currentTimeMillis() + extra + 100, latest)
                    continue
                }
                if (ackId != id || cmd != expectAck) {                 // stale answer from an earlier try
                    lastError = "only an answer to another request (id $ackId, command 0x%04X, status %s)"
                        .format(cmd, if (status == 0) "ok" else statusName(status))
                    continue
                }
                silentUntil = 0L                                  // it answers
                if (status != 0) throw U3vException("Camera refused ${what()}: ${statusName(status)}")
                if (n < HEADER + len) throw U3vException("Camera answer cut short for ${what()} ($n of ${HEADER + len} bytes)")
                return ack.copyOfRange(HEADER, HEADER + len)
            }
            log("Try ${attempt + 1} of $tries, ${what()}: $lastError")
        }
        // only a camera that would not even take the request: one that ignores a single request
        // (an optional register, as the dart does at 0x84) is still answering others
        if (lastError.startsWith("sending failed")) silentUntil = System.currentTimeMillis() + SILENT_MS
        throw U3vException("Camera did not answer ${what()}: $lastError")
    }

    override fun read(address: Long, length: Int): ByteArray {
        val out = ByteArray(length)
        var done = 0
        // whole 32-bit words per transaction (some cameras refuse unaligned reads); length field is 16-bit
        val chunk = ((maxAck - HEADER) / 4 * 4).coerceIn(4, 65532)
        while (done < length) {
            val n = minOf(chunk, length - done)
            val scd = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN)
                .putLong(address + done).putShort(0).putShort(n.toShort()).array()
            val data = transact(READMEM_CMD, scd, READMEM_ACK) { "reading 0x%X (%d bytes)".format(address + done, n) }
            if (data.size < n) throw U3vException("Camera returned ${data.size} of $n bytes at 0x%X".format(address + done))
            System.arraycopy(data, 0, out, done, n)
            done += n
        }
        return out
    }

    override fun write(address: Long, data: ByteArray) {
        var done = 0
        val chunk = (maxCmd - HEADER - 8).coerceAtLeast(4)
        while (done < data.size) {
            val n = minOf(chunk, data.size - done)
            val scd = ByteBuffer.allocate(8 + n).order(ByteOrder.LITTLE_ENDIAN).putLong(address + done)
            scd.put(data, done, n)
            transact(WRITEMEM_CMD, scd.array(), WRITEMEM_ACK) { "writing 0x%X (%d bytes)".format(address + done, n) }
            done += n
        }
    }

    fun readU32(address: Long): Long = ByteBuffer.wrap(read(address, 4)).order(ByteOrder.LITTLE_ENDIAN).int.toLong() and 0xFFFFFFFFL
    fun readU64(address: Long): Long = ByteBuffer.wrap(read(address, 8)).order(ByteOrder.LITTLE_ENDIAN).long
    fun writeU32(address: Long, v: Long) =
        write(address, ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v.toInt()).array())

    private fun readText(address: Long, len: Int = 64): String {
        val b = read(address, len)
        val end = b.indexOf(0).let { if (it < 0) b.size else it }
        return String(b, 0, end, Charsets.US_ASCII).trim()
    }

    /** A name the app only shows: if the camera will not give it, carry on without it. */
    private fun optionalText(address: Long, name: String): String = try {
        readText(address)
    } catch (e: U3vException) {
        log("Camera did not give its $name, carrying on without it (${e.message})")
        ""
    }

    private fun version(v: Long) = "${(v shr 16) and 0xFFFF}.${v and 0xFFFF}"

    // ------------------------------------------------------------------ bootstrap + XML

    /** Reads the bootstrap registers and the GenICam XML. Returns the XML (unzipped). */
    fun bootstrap(): ByteArray {
        val manufacturer = readText(ABRM_MANUFACTURER)
        val model = readText(ABRM_MODEL)
        log("Camera: $manufacturer $model")
        responseMs = readU32(ABRM_MAX_RESPONSE_MS).toInt().coerceIn(100, 10_000)
        // the names come before the big description read, each only if the camera has it
        val capability = readU64(ABRM_DEVICE_CAPABILITY)
        fun has(bit: Int) = (capability shr bit) and 1L == 1L
        log("Device capability 0x%016X (family name %s, user name %s)".format(capability,
            if (has(CAP_FAMILY_NAME)) "yes" else "no", if (has(CAP_USER_NAME)) "yes" else "no"))
        val family = if (has(CAP_FAMILY_NAME)) optionalText(ABRM_FAMILY, "family name") else ""
        val deviceVersion = optionalText(ABRM_DEVICE_VERSION, "device version")
        val manufacturerInfo = optionalText(ABRM_MANUFACTURER_INFO, "manufacturer info")
        val serial = optionalText(ABRM_SERIAL, "serial number")
        val userName = if (has(CAP_USER_NAME)) optionalText(ABRM_USER_NAME, "user name") else ""
        val genCp = version(readU32(ABRM_GENCP_VERSION))
        sbrmAddress = readU64(ABRM_SBRM_ADDRESS)
        val cmdMax = readU32(sbrmAddress + SBRM_MAX_CMD).toInt()
        val ackMax = readU32(sbrmAddress + SBRM_MAX_ACK).toInt()
        // the stream pipe's packets are what limit big reads in practice; 64 KB per transaction is plenty
        if (cmdMax >= 64) maxCmd = minOf(cmdMax, 65536)
        if (ackMax >= 64) maxAck = minOf(ackMax, 65536)
        sirmAddress = readU64(sbrmAddress + SBRM_SIRM_ADDRESS)
        val channels = readU32(sbrmAddress + SBRM_STREAM_CHANNELS).toInt()
        val manifest = readU64(ABRM_MANIFEST_ADDRESS)
        log("Max command $maxCmd B, max answer $maxAck B, response ${responseMs} ms, stream channels $channels")

        val (xml, fileName) = readXml(manifest)
        info = DeviceInfo(
            manufacturer = manufacturer,
            model = model,
            family = family,
            deviceVersion = deviceVersion,
            manufacturerInfo = manufacturerInfo,
            serial = serial,
            userName = userName,
            genCpVersion = genCp,
            u3vVersion = version(readU32(sbrmAddress + SBRM_U3V_VERSION)),
            maxCommandBytes = maxCmd,
            maxAckBytes = maxAck,
            streamChannels = channels,
            sirmAddress = sirmAddress,
            manifestAddress = manifest,
            xmlFile = fileName,
            xmlBytes = xml.size,
            capability = capability,
        )
        if (channels < 1 || sirmAddress == 0L) throw U3vException("The camera reports no image stream")
        return xml
    }

    private fun readXml(manifest: Long): Pair<ByteArray, String> {
        val count = readU64(manifest)
        if (count < 1 || count > 64) throw U3vException("The camera's file table looks wrong ($count entries)")
        // entries: 64 bytes each; prefer the newest XML (highest version)
        data class Entry(val version: Long, val type: Int, val address: Long, val size: Long)
        val entries = (0 until count.toInt()).map { i ->
            val e = ByteBuffer.wrap(read(manifest + 8 + 64L * i, 32)).order(ByteOrder.LITTLE_ENDIAN)
            val ver = e.int.toLong() and 0xFFFFFFFFL
            val schema = e.int.toLong() and 0xFFFFFFFFL
            Entry(ver, ((schema shr 10) and 0x1F).toInt(), e.long, e.long)
        }
        val entry = entries.filter { it.type == 0 || it.type == 1 }.maxByOrNull { it.version }
            ?: throw U3vException("The camera has no readable description file (types ${entries.map { it.type }})")
        if (entry.size <= 0 || entry.size > 32L shl 20) throw U3vException("Description file size looks wrong (${entry.size})")
        log("Reading the camera description (${entry.size / 1024} KB, ${if (entry.type == 1) "zip" else "xml"})")
        val raw = read(entry.address, entry.size.toInt())
        if (entry.type == 0) return raw to "description.xml"
        ZipInputStream(ByteArrayInputStream(raw)).use { zip ->
            while (true) {
                val ze = zip.nextEntry ?: break
                if (ze.isDirectory) continue
                val out = ByteArrayOutputStream()
                zip.copyTo(out)
                return out.toByteArray() to ze.name
            }
        }
        throw U3vException("The camera's zipped description is empty")
    }
}
