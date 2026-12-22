package com.iknalos.spectrallive

import com.iknalos.spectrallive.usb.UsbLink
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.ArrayDeque
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * An in-memory USB3 Vision camera, written from the standard's register map (GenCP ABRM,
 * U3V SBRM/SIRM, manifest table, leader/payload/trailer) independently of the app's driver,
 * so the driver's whole path runs on the PC: bootstrap, zipped XML, feature registers, streaming.
 *
 * Behaves strictly where a real camera would refuse: oversized reads, writes to locked
 * features, too-small stream buffers (USB babble), stream size changes while streaming.
 */
class FakeU3vCamera(
    val sensorWidth: Int = 64,
    val sensorHeight: Int = 48,
    private val maxCmd: Int = 1024,
    private val maxAck: Int = 1024,
    private val alignShift: Int = 3,
    private val zipped: Boolean = true,
    /** answer the first read of the XML file with a PENDING_ACK first */
    private val pendingOnFile: Boolean = true,
    /** ABRM Device Capability: bit 0 user defined name, bit 8 family name */
    private val capability: Long = (1L shl 8) or 1L,
    /** reads starting at these addresses get no answer at all (the real dart did this at 0x84) */
    private val silentReads: Set<Long> = emptySet(),
    /** like the real dart: TLParamsLocked points to a description variable (<Value>), not a register */
    private val dartLock: Boolean = false,
    /** send an empty packet (ZLP) after every image transfer that ends on a whole packet */
    private val zlpAfterFull: Boolean = false,
    /** once, right after this frame's leader: the image pipe halts; reads come back empty until the halt is cleared */
    private val haltAtFrame: Long = -1,
    /** once, at this frame: the camera goes silent (no halt) until acquisition is started again */
    private val silentAtFrame: Long = -1,
    /**
     * Like the real dart: at this frame (once) the picture is cut short after 128 KB, a run of
     * empty packets follows, then the next picture as usual.
     */
    private val cutAtFrame: Long = -1,
    /** at this frame the camera freezes: the image pipe halts and the control pipe takes nothing ("sending failed") */
    private val freezeAtFrame: Long = -1,
    /**
     * The real dart's freeze as its log shows it: once, at this frame, the picture is cut after
     * 128 KB and the image pipe fails; the camera still owes the rest of that picture, so an
     * AcquisitionStop gets no answer and then the control pipe takes nothing ("sending failed").
     * Halting the image pipe (SET_FEATURE) makes it drop the picture and answer.
     */
    private val stuckStopAtFrame: Long = -1,
    /** with [stuckStopAtFrame]: only a USB configuration reset frees it (halting the image pipe does not) */
    private val stuckNeedsConfigReset: Boolean = false,
    /**
     * Once, at this frame, the PHONE's side gets stuck (its USB memory used up by reads that never
     * came back): the image pipe fails and every request fails ("sending failed") whatever is
     * reset, until the connection is reopened ([reopen]).
     */
    private val hostStuckAtFrame: Long = -1,
    /** the image data starts this long after the leader (a camera that sends the leader before it exposes) */
    private val leaderLeadMs: Long = 0,
    /** at this frame the leader gives an impossible picture size (100000 x 100000) */
    private val badHeaderAtFrame: Long = -1,
) : UsbLink {

    /** what [takeStreamBacklogPeak] reports: reads the phone found already full (set by tests) */
    @Volatile var backlogToReport = 0
    override fun takeStreamBacklogPeak(): Int = backlogToReport

    /** the phone's side is stuck until [reopen] */
    @Volatile var hostStuck = false; private set
    private var hostStuckDone = false
    @Volatile var reopens = 0; private set
    private val delayMark = ByteArray(2)
    private var delayEnds = 0L

    companion object {
        const val SBRM = 0x1000L
        const val SIRM = 0x2000L
        const val MANIFEST = 0x3000L
        const val FILE = 0x10000L
        const val R_WIDTH = 0x8000L
        const val R_HEIGHT = 0x8004L
        const val R_OFFX = 0x8008L
        const val R_OFFY = 0x800CL
        const val R_WMAX = 0x8010L
        const val R_HMAX = 0x8014L
        const val R_BINH = 0x8018L
        const val R_BINV = 0x801CL
        const val R_BINMODES = 0x8020L       // bits 0-1 horizontal mode, bits 8-9 vertical mode (0 Sum, 1 Average)
        const val R_PIXFMT = 0x8028L
        const val R_ACQMODE = 0x802CL
        const val R_ACQSTART = 0x8030L
        const val R_ACQSTOP = 0x8034L
        const val R_EXPAUTO = 0x8038L
        const val R_EXPRAW = 0x803CL
        const val R_GAINAUTO = 0x8040L
        const val R_GAINSEL = 0x8044L
        const val R_GAIN = 0x8048L           // double
        const val R_TLLOCK = 0x8050L
        const val R_BLACK = 0x8054L          // float
        const val R_GAMMA = 0x8058L          // float, must stay untouched
        const val R_TLMODE = 0x8060L         // bandwidth limit mode: 0 Off, 1 On
        const val R_TLLIMIT = 0x8064L        // bandwidth limit, bytes per second
        const val R_TLMAX = 0x8068L          // the largest limit the camera takes (off its step, like the dart's)
        const val R_TEMP = 0x806CL           // float, degrees C
        const val TL_MIN = 8_000_000L
        const val TL_INC = 10_000L
        const val TL_MAX = 163_412_345L

        const val PACKET = 1024             // USB 3 bulk packet size
        const val MONO8 = 0x01080001
        const val MONO12 = 0x01100005
        const val MONO12P = 0x010C0047

        fun pixel(x: Int, y: Int, n: Long): Int = ((x * 31 + y * 17 + n * 5) % 4096).toInt()

        val XML = """<?xml version="1.0" encoding="utf-8"?>
<RegisterDescription ModelName="daA2500-14um" VendorName="Basler" SchemaMajorVersion="1" SchemaMinorVersion="1" SchemaSubMinorVersion="0">
  <Group Comment="image format">
    <Integer Name="Width"><pValue>WidthReg</pValue><Min>16</Min><pMax>WidthMax</pMax><Inc>8</Inc><pIsLocked>TLParamsLocked</pIsLocked></Integer>
    <IntReg Name="WidthReg"><Address>0x8000</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort><Sign>Unsigned</Sign><Endianess>LittleEndian</Endianess></IntReg>
    <Integer Name="Height"><pValue>HeightReg</pValue><Min>16</Min><pMax>HeightMax</pMax><pIsLocked>TLParamsLocked</pIsLocked></Integer>
    <IntReg Name="HeightReg"><Address>0x8004</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort></IntReg>
    <Integer Name="OffsetX"><pValue>OffsetXReg</pValue><Min>0</Min><Max>4096</Max><pIsLocked>TLParamsLocked</pIsLocked></Integer>
    <IntReg Name="OffsetXReg"><Address>0x8008</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort></IntReg>
    <Integer Name="OffsetY"><pValue>OffsetYReg</pValue><Min>0</Min><Max>4096</Max><pIsLocked>TLParamsLocked</pIsLocked></Integer>
    <IntReg Name="OffsetYReg"><Address>0x800C</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort></IntReg>
    <IntReg Name="WidthMax"><Address>0x8010</Address><Length>4</Length><AccessMode>RO</AccessMode><pPort>Device</pPort></IntReg>
    <IntReg Name="HeightMax"><Address>0x8014</Address><Length>4</Length><AccessMode>RO</AccessMode><pPort>Device</pPort></IntReg>
    <Integer Name="BinningHorizontal"><pValue>BinHReg</pValue><Min>1</Min><Max>4</Max><pIsLocked>TLParamsLocked</pIsLocked></Integer>
    <IntReg Name="BinHReg"><Address>0x8018</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort></IntReg>
    <Integer Name="BinningVertical"><pValue>BinVReg</pValue><Min>1</Min><Max>4</Max><pIsLocked>TLParamsLocked</pIsLocked></Integer>
    <IntReg Name="BinVReg"><Address>0x801C</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort></IntReg>
    <Enumeration Name="BinningHorizontalMode">
      <EnumEntry Name="Sum"><Value>0</Value></EnumEntry>
      <EnumEntry Name="Average"><Value>1</Value></EnumEntry>
      <pValue>BinHModeBits</pValue><pIsLocked>TLParamsLocked</pIsLocked>
    </Enumeration>
    <Enumeration Name="BinningVerticalMode">
      <EnumEntry Name="Sum"><Value>0</Value></EnumEntry>
      <EnumEntry Name="Average"><Value>1</Value></EnumEntry>
      <pValue>BinVModeBits</pValue><pIsLocked>TLParamsLocked</pIsLocked>
    </Enumeration>
    <StructReg Comment="binning modes">
      <Address>0x8020</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort><Endianess>LittleEndian</Endianess>
      <StructEntry Name="BinHModeBits"><LSB>0</LSB><MSB>1</MSB></StructEntry>
      <StructEntry Name="BinVModeBits"><LSB>8</LSB><MSB>9</MSB></StructEntry>
    </StructReg>
    <Enumeration Name="PixelFormat">
      <EnumEntry Name="Mono8"><Value>0x01080001</Value></EnumEntry>
      <EnumEntry Name="Mono12"><Value>0x01100005</Value></EnumEntry>
      <EnumEntry Name="Mono12p"><Value>0x010C0047</Value></EnumEntry>
      <pValue>PixelFormatReg</pValue><pIsLocked>TLParamsLocked</pIsLocked>
    </Enumeration>
    <IntReg Name="PixelFormatReg"><Address>0x8028</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort></IntReg>
  </Group>
  <Group Comment="acquisition">
    <Enumeration Name="AcquisitionMode">
      <EnumEntry Name="SingleFrame"><Value>0</Value></EnumEntry>
      <EnumEntry Name="Continuous"><Value>2</Value></EnumEntry>
      <pValue>AcqModeReg</pValue>
    </Enumeration>
    <IntReg Name="AcqModeReg"><Address>0x802C</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort></IntReg>
    <Command Name="AcquisitionStart"><pValue>AcqStartReg</pValue><CommandValue>1</CommandValue></Command>
    <IntReg Name="AcqStartReg"><Address>0x8030</Address><Length>4</Length><AccessMode>WO</AccessMode><pPort>Device</pPort></IntReg>
    <Command Name="AcquisitionStop"><pValue>AcqStopReg</pValue><CommandValue>1</CommandValue></Command>
    <IntReg Name="AcqStopReg"><Address>0x8034</Address><Length>4</Length><AccessMode>WO</AccessMode><pPort>Device</pPort></IntReg>
    <Integer Name="TLParamsLocked"><pValue>TLLockReg</pValue><Min>0</Min><Max>1</Max></Integer>
    <IntReg Name="TLLockReg"><Address>0x8050</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort></IntReg>
  </Group>
  <Group Comment="exposure and gain">
    <Enumeration Name="ExposureAuto">
      <EnumEntry Name="Off"><Value>0</Value></EnumEntry>
      <EnumEntry Name="Once"><Value>1</Value></EnumEntry>
      <EnumEntry Name="Continuous"><Value>2</Value></EnumEntry>
      <pValue>ExpAutoReg</pValue>
    </Enumeration>
    <IntReg Name="ExpAutoReg"><Address>0x8038</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort></IntReg>
    <Float Name="ExposureTime"><pValue>ExposureTimeConv</pValue><Min>21</Min><Max>1000000</Max><Unit>us</Unit><pIsLocked>ExposureLocked</pIsLocked></Float>
    <Converter Name="ExposureTimeConv"><FormulaTo>FROM</FormulaTo><FormulaFrom>TO</FormulaFrom><pValue>ExposureTimeRaw</pValue><Slope>Increasing</Slope></Converter>
    <IntReg Name="ExposureTimeRaw"><Address>0x803C</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort></IntReg>
    <IntSwissKnife Name="ExposureLocked"><pVariable Name="EA">ExposureAuto</pVariable><Formula>EA != 0</Formula></IntSwissKnife>
    <Enumeration Name="GainAuto">
      <EnumEntry Name="Off"><Value>0</Value></EnumEntry>
      <EnumEntry Name="Continuous"><Value>2</Value></EnumEntry>
      <pValue>GainAutoReg</pValue>
    </Enumeration>
    <IntReg Name="GainAutoReg"><Address>0x8040</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort></IntReg>
    <Enumeration Name="GainSelector">
      <EnumEntry Name="All"><Value>0</Value></EnumEntry>
      <pValue>GainSelReg</pValue>
    </Enumeration>
    <IntReg Name="GainSelReg"><Address>0x8044</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort></IntReg>
    <Float Name="Gain"><pValue>GainReg</pValue><Min>0</Min><Max>24</Max><Unit>dB</Unit><pIsLocked>GainLocked</pIsLocked></Float>
    <FloatReg Name="GainReg"><Address>0x8048</Address><Length>8</Length><AccessMode>RW</AccessMode><pPort>Device</pPort><Endianess>LittleEndian</Endianess></FloatReg>
    <IntSwissKnife Name="GainLocked"><pVariable Name="GA">GainAuto</pVariable><Formula>GA != 0</Formula></IntSwissKnife>
    <Float Name="BlackLevel"><pValue>BlackReg</pValue><Min>0</Min><Max>255</Max></Float>
    <FloatReg Name="BlackReg"><Address>0x8054</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort></FloatReg>
    <Float Name="Gamma"><pValue>GammaReg</pValue><Min>0.25</Min><Max>4</Max></Float>
    <FloatReg Name="GammaReg"><Address>0x8058</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort></FloatReg>
    <SwissKnife Name="ResultingFrameRate"><pVariable Name="E">ExposureTime</pVariable><Formula>1000000 / (E + 1000)</Formula><Unit>Hz</Unit></SwissKnife>
  </Group>
  <Group Comment="USB link: the limit is an indexed value with its range one node further, like the dart's">
    <Enumeration Name="DeviceLinkThroughputLimitMode">
      <EnumEntry Name="Off"><Value>0</Value></EnumEntry>
      <EnumEntry Name="On"><Value>1</Value></EnumEntry>
      <pValue>TlModeReg</pValue>
    </Enumeration>
    <IntReg Name="TlModeReg"><Address>0x8060</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort></IntReg>
    <Integer Name="LinkIndex"><Value>0</Value><Min>0</Min><Max>1</Max></Integer>
    <Integer Name="DeviceLinkThroughputLimit"><pIndex>LinkIndex</pIndex><pValueIndexed Index="0">TlLimit</pValueIndexed><ValueDefault>0</ValueDefault><Unit>Bps</Unit></Integer>
    <Integer Name="TlLimit"><pValue>TlLimitReg</pValue><Min>8000000</Min><pMax>TlLimitMax</pMax><Inc>10000</Inc></Integer>
    <IntReg Name="TlLimitReg"><Address>0x8064</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort></IntReg>
    <IntReg Name="TlLimitMax"><Address>0x8068</Address><Length>4</Length><AccessMode>RO</AccessMode><pPort>Device</pPort></IntReg>
    <Float Name="DeviceTemperature"><pValue>TempReg</pValue><Unit>C</Unit></Float>
    <FloatReg Name="TempReg"><Address>0x806C</Address><Length>4</Length><AccessMode>RO</AccessMode><pPort>Device</pPort></FloatReg>
  </Group>
  <StringReg Name="DeviceModelName"><Address>0x44</Address><Length>64</Length><AccessMode>RO</AccessMode><pPort>Device</pPort></StringReg>
  <StringReg Name="DeviceSerialNumber"><Address>0x144</Address><Length>64</Length><AccessMode>RO</AccessMode><pPort>Device</pPort></StringReg>
  <Port Name="Device"/>
</RegisterDescription>
"""
    }

    val mem = ByteArray(0x40000)
    private val bb = ByteBuffer.wrap(mem).order(ByteOrder.LITTLE_ENDIAN)
    private val acks = ArrayDeque<ByteArray>()
    private val stream = ArrayDeque<ByteArray>()
    private var pendingSent = false

    var acquiring = false; private set
    var frameNo = 0L; private set
    val refusals = ArrayList<String>()
    val streamErrors = ArrayList<String>()
    /** every read the camera left unanswered (an address from [silentReads]) */
    val unanswered = ArrayList<Long>()
    var writes = 0
    var closed = false; private set

    init {
        fun str(a: Long, s: String) { s.toByteArray().copyInto(mem, a.toInt()) }
        bb.putInt(0x0, 0x00010000)                          // GenCP 1.0
        str(0x04, "Basler")
        str(0x44, "daA2500-14um")
        str(0x84, "dart")
        str(0xC4, "fake 1.0")
        str(0x104, "test camera")
        str(0x144, "40012345")
        str(0x184, "")
        bb.putLong(0x1C4, capability)                       // device capability
        bb.putInt(0x1CC, 200)                               // max response ms
        bb.putLong(0x1D0, MANIFEST)
        bb.putLong(0x1D8, SBRM)
        bb.putInt((SBRM + 0x00).toInt(), 0x00010000)        // U3V 1.0
        bb.putInt((SBRM + 0x14).toInt(), maxCmd)
        bb.putInt((SBRM + 0x18).toInt(), maxAck)
        bb.putInt((SBRM + 0x1C).toInt(), 1)                 // one stream channel
        bb.putLong((SBRM + 0x20).toInt(), SIRM)
        bb.putInt((SIRM + 0x00).toInt(), alignShift shl 24) // SI info: payload alignment 2^shift
        // the description file
        val file = if (zipped) {
            val out = ByteArrayOutputStream()
            ZipOutputStream(out).use { z -> z.putNextEntry(ZipEntry("Basler_daA2500-14um.xml")); z.write(xmlText().toByteArray()); z.closeEntry() }
            out.toByteArray()
        } else xmlText().toByteArray()
        file.copyInto(mem, FILE.toInt())
        bb.putLong(MANIFEST.toInt(), 1)
        val e = (MANIFEST + 8).toInt()
        bb.putInt(e, 0x01020003)                            // file version 1.2.3
        bb.putInt(e + 4, ((if (zipped) 1 else 0) shl 10) or (1 shl 24))
        bb.putLong(e + 8, FILE)
        bb.putLong(e + 16, file.size.toLong())
        // power-on defaults that differ from what the app wants
        bb.putInt(R_WIDTH.toInt(), sensorWidth / 2)
        bb.putInt(R_HEIGHT.toInt(), sensorHeight / 2)
        bb.putInt(R_OFFX.toInt(), 8)
        bb.putInt(R_OFFY.toInt(), 8)
        bb.putInt(R_WMAX.toInt(), sensorWidth)
        bb.putInt(R_HMAX.toInt(), sensorHeight)
        bb.putInt(R_BINH.toInt(), 1)
        bb.putInt(R_BINV.toInt(), 1)
        bb.putInt(R_BINMODES.toInt(), 0x00000000)          // both Sum
        bb.putInt(R_PIXFMT.toInt(), MONO8)
        bb.putInt(R_ACQMODE.toInt(), 0)
        bb.putInt(R_EXPAUTO.toInt(), 2)                     // Continuous
        bb.putInt(R_EXPRAW.toInt(), 5000)
        bb.putInt(R_GAINAUTO.toInt(), 2)
        bb.putDouble(R_GAIN.toInt(), 6.0)
        bb.putFloat(R_BLACK.toInt(), 0f)
        bb.putFloat(R_GAMMA.toInt(), 0.7f)
        bb.putInt(R_TLMODE.toInt(), 1)
        bb.putInt(R_TLLIMIT.toInt(), 163_000_000)
        bb.putInt(R_TLMAX.toInt(), TL_MAX.toInt())
        bb.putFloat(R_TEMP.toInt(), 41.5f)
    }

    private fun xmlText(): String = if (!dartLock) XML else XML.replace(
        "<Integer Name=\"TLParamsLocked\"><pValue>TLLockReg</pValue><Min>0</Min><Max>1</Max></Integer>",
        "<Integer Name=\"TLParamsLocked\"><pValue>nAF13</pValue><Min>0</Min><Max>1</Max></Integer>" +
            "<Integer Name=\"nAF13\"><Value>0</Value></Integer>").also { require(it != XML) }

    /** bandwidth limits the camera refused */
    val refusedLimits: MutableList<Long> = java.util.Collections.synchronizedList(ArrayList())

    fun u32(a: Long) = bb.getInt(a.toInt()).toLong() and 0xFFFFFFFFL
    private fun siEnabled() = u32(SIRM + 4) and 1L == 1L
    val width get() = u32(R_WIDTH).toInt()
    val height get() = u32(R_HEIGHT).toInt()
    val pixelFormat get() = u32(R_PIXFMT).toInt()
    val gainDb get() = bb.getDouble(R_GAIN.toInt())
    val exposureRaw get() = u32(R_EXPRAW)
    val binModes get() = u32(R_BINMODES)
    val gamma get() = bb.getFloat(R_GAMMA.toInt())

    private fun payloadBytes(): Long {
        val px = width.toLong() * height
        return when (pixelFormat) {
            MONO8 -> px
            MONO12 -> px * 2
            MONO12P -> (px * 3 + 1) / 2
            else -> px * 2
        }
    }

    // ------------------------------------------------------------------ control pipe (GenCP)

    override fun controlOut(data: ByteArray, len: Int, timeoutMs: Int): Int {
        if (closed) return -1
        if (frozen) { Thread.sleep(30); return -1 }       // the real one waits out the timeout first
        if (hostStuck) { Thread.sleep(5); return -1 }     // the phone cannot even send it
        if (commandHeld) { Thread.sleep(30); return -1 }  // still busy with the held AcquisitionStop
        val b = ByteBuffer.wrap(data, 0, len).order(ByteOrder.LITTLE_ENDIAN)
        require(b.int == 0x43563355) { "bad command prefix" }
        val flags = b.short.toInt() and 0xFFFF
        val cmd = b.short.toInt() and 0xFFFF
        val scdLen = b.short.toInt() and 0xFFFF
        val id = b.short.toInt() and 0xFFFF
        require(flags and 0x4000 != 0) { "driver must request acknowledges" }
        require(len == 12 + scdLen) { "length field $scdLen does not match $len bytes" }
        if (len > maxCmd) { ack(0x8002, cmd + 1, id, ByteArray(0)); refusals += "command of $len bytes > max $maxCmd"; return len }
        when (cmd) {
            0x0800 -> {
                val addr = b.long
                b.short
                val count = b.short.toInt() and 0xFFFF
                if (addr in silentReads) { unanswered += addr; return len }
                if (12 + count > maxAck) { refusals += "read of $count bytes > max answer"; ack(0x8002, 0x0801, id, ByteArray(0)); return len }
                if (addr < 0 || addr + count > mem.size) { refusals += "read outside memory 0x%X".format(addr); ack(0x8003, 0x0801, id, ByteArray(0)); return len }
                if (pendingOnFile && !pendingSent && addr == FILE) {
                    pendingSent = true
                    val p = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putShort(0).putShort(300).array()
                    ack(0, 0x0805, id, p)
                }
                ack(0, 0x0801, id, mem.copyOfRange(addr.toInt(), (addr + count).toInt()))
            }
            0x0802 -> {
                val addr = b.long
                val n = scdLen - 8
                val payload = ByteArray(n).also { b.get(it) }
                if (addr == R_ACQSTOP && owing) {
                    // waits to finish the picture it can no longer send: no answer
                    commandHeld = true; heldId = id; commandsHeld++
                    return len
                }
                val status = write(addr, payload)
                if (status != 0) refusals += "write 0x%X refused 0x%04X".format(addr, status)
                ack(status, 0x0803, id, ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putShort(0).putShort(if (status == 0) n.toShort() else 0).array())
            }
            else -> ack(0x8001, cmd + 1, id, ByteArray(0))
        }
        return len
    }

    private fun ack(status: Int, cmd: Int, id: Int, scd: ByteArray) {
        val a = ByteBuffer.allocate(12 + scd.size).order(ByteOrder.LITTLE_ENDIAN)
        a.putInt(0x43563355).putShort(status.toShort()).putShort(cmd.toShort()).putShort(scd.size.toShort()).putShort(id.toShort()).put(scd)
        acks.addLast(a.array())
    }

    /** Applies a register write like the camera's firmware would; returns a GenCP status. */
    private fun write(addr: Long, data: ByteArray): Int {
        writes++
        if (addr + data.size > mem.size || addr < 0x1000 && addr != 0x184L) return 0x8004    // ABRM read-only (except the user name)
        val v = if (data.size >= 4) ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN).int.toLong() and 0xFFFFFFFFL else 0L
        val locked = u32(R_TLLOCK) != 0L
        when (addr) {
            R_WIDTH, R_HEIGHT, R_OFFX, R_OFFY, R_BINH, R_BINV, R_BINMODES, R_PIXFMT -> if (locked) return 0x8006
            R_WMAX, R_HMAX, R_TLMAX, R_TEMP -> return 0x8004
            // like the dart: a limit off its range or step is an invalid parameter
            R_TLLIMIT -> if (v < TL_MIN || v > TL_MAX || (v - TL_MIN) % TL_INC != 0L) { refusedLimits += v; return 0x8002 }
            R_EXPRAW -> if (u32(R_EXPAUTO) != 0L) return 0x8006
            R_GAIN -> if (u32(R_GAINAUTO) != 0L) return 0x8006
            R_ACQSTART -> { if (v == 1L) { acquiring = true; silent = false; stream.clear(); streamPos = 0 }; return 0 }
            R_ACQSTOP -> { if (v == 1L) acquiring = false; return 0 }
            SIRM + 0x18, SIRM + 0x1C, SIRM + 0x20, SIRM + 0x24, SIRM + 0x28, SIRM + 0x2C -> if (siEnabled()) return 0x800F
            // like the real dart: while its image pipe is halted, "stream on/off" is refused
            // (status 0xA002, stream endpoint halted) until CLEAR_FEATURE(ENDPOINT_HALT)
            SIRM + 0x04 -> { if (halted) return 0xA002; if (v and 1L == 0L) { stream.clear(); streamPos = 0 } }
        }
        if (addr == R_WIDTH && (v > sensorWidth || v % 8 != 0L)) return 0x8002
        data.copyInto(mem, addr.toInt())
        updateSirm()
        return 0
    }

    private fun updateSirm() {
        bb.putLong((SIRM + 0x08).toInt(), payloadBytes())   // required payload size
        bb.putInt((SIRM + 0x10).toInt(), 52)                // required leader size
        bb.putInt((SIRM + 0x14).toInt(), 32)                // required trailer size
    }

    override fun controlIn(buf: ByteArray, len: Int, timeoutMs: Int): Int {
        val a = acks.pollFirst() ?: return -1
        if (a.size > len) { refusals += "answer of ${a.size} bytes into a $len-byte buffer"; return -1 }
        a.copyInto(buf)
        return a.size
    }

    // ------------------------------------------------------------------ stream pipe

    private fun queueFrame() {
        val w = width
        val h = height
        val pf = pixelFormat
        val n = frameNo++
        if (n == silentAtFrame && !silenceDone) { silenceDone = true; silent = true; return }
        val img = ByteArray(payloadBytes().toInt())
        val ib = ByteBuffer.wrap(img).order(ByteOrder.LITTLE_ENDIAN)
        val ox = u32(R_OFFX).toInt()
        val oy = u32(R_OFFY).toInt()
        when (pf) {
            MONO8 -> for (y in 0 until h) for (x in 0 until w) img[y * w + x] = (pixel(x + ox, y + oy, n) shr 4).toByte()
            MONO12 -> for (y in 0 until h) for (x in 0 until w) ib.putShort((y * w + x) * 2, pixel(x + ox, y + oy, n).toShort())
            MONO12P -> {
                // PFNC Mono12p: two pixels in three bytes, least significant bits first
                var o = 0
                var i = 0
                val total = w * h
                while (i < total) {
                    val a = pixel((i % w) + ox, i / w + oy, n)
                    val b = if (i + 1 < total) pixel(((i + 1) % w) + ox, (i + 1) / w + oy, n) else 0
                    img[o] = (a and 0xFF).toByte()
                    if (o + 1 < img.size) img[o + 1] = (((a shr 8) and 0x0F) or ((b and 0x0F) shl 4)).toByte()
                    if (o + 2 < img.size) img[o + 2] = (b shr 4).toByte()
                    o += 3; i += 2
                }
            }
        }
        val blockId = n + 1
        val leader = ByteBuffer.allocate(52).order(ByteOrder.LITTLE_ENDIAN)
        leader.putInt(0x4C563355).putShort(0).putShort(52).putLong(blockId).putShort(0).putShort(1)
            .putLong(1_000_000L * n).putInt(pf).putInt(if (n == badHeaderAtFrame) 100_000 else w)
            .putInt(if (n == badHeaderAtFrame) 100_000 else h).putInt(ox).putInt(oy).putShort(0).putShort(0)
        stream.addLast(leader.array())
        if (n == hostStuckAtFrame && !hostStuckDone) { hostStuckDone = true; hostStuck = true; stream.addLast(haltMark) }
        if (leaderLeadMs > 0) stream.addLast(delayMark)
        if (n == haltAtFrame && !haltDone) { haltDone = true; stream.addLast(haltMark) }
        if (n == freezeAtFrame) { frozen = true; stream.addLast(haltMark) }
        if (n == stuckStopAtFrame && !stuckDone) {
            stuckDone = true
            owing = true
            stream.addLast(img.copyOfRange(0, minOf(img.size, 128 * 1024)))
            stream.addLast(haltMark)
            return
        }
        if (n == cutAtFrame && !cutDone) {
            cutDone = true
            val img0 = img.copyOfRange(0, minOf(img.size, 128 * 1024))
            stream.addLast(img0)
            repeat(200) { stream.addLast(ByteArray(0)) }
            return
        }
        val size = u32(SIRM + 0x1C).toInt()
        val count = u32(SIRM + 0x20).toInt()
        val final1 = u32(SIRM + 0x24).toInt()
        val final2 = u32(SIRM + 0x28).toInt()
        var pos = 0
        for (k in 0 until count) {
            if (pos >= img.size) break
            val m = minOf(size, img.size - pos)
            stream.addLast(img.copyOfRange(pos, pos + m)); pos += m
            if (zlpAfterFull && m % PACKET == 0) stream.addLast(ByteArray(0))
        }
        for (f in listOf(final1, final2)) {
            if (f <= 0 || pos >= img.size) continue
            val m = minOf(f, img.size - pos)
            stream.addLast(img.copyOfRange(pos, pos + m)); pos += m
            if (zlpAfterFull && m % PACKET == 0) stream.addLast(ByteArray(0))
        }
        if (pos < img.size) streamErrors += "stream layout holds $pos of ${img.size} bytes"
        val trailer = ByteBuffer.allocate(32).order(ByteOrder.LITTLE_ENDIAN)
        trailer.putInt(0x54563355).putShort(0).putShort(32).putLong(blockId).putShort(0).putShort(0)
            .putLong(pos.toLong()).putInt(h)
        stream.addLast(trailer.array())
    }

    override fun streamIn(buf: ByteArray, offset: Int, len: Int, timeoutMs: Int): Int {
        // the real dart's buffer overflows in the gap between two such reads while it streams
        if (siEnabled() && acquiring) syncReadsWhileStreaming++
        return take(buf, offset, len, timeoutMs, queued = false)
    }

    private val haltMark = ByteArray(1)
    private var haltDone = false
    private var cutDone = false
    /** frozen: nothing gets through any more (only unplugging would help) */
    @Volatile var frozen = false; private set
    private var silenceDone = false
    @Volatile private var halted = false
    @Volatile private var silent = false
    /** halts the driver cleared on the stream pipe */
    @Volatile var haltsCleared = 0; private set

    /** single synchronous reads made while the camera was streaming (the real dart drops pictures then) */
    @Volatile var syncReadsWhileStreaming = 0; private set
    /** most reads the driver ever kept waiting */
    @Volatile var maxWaitingReads = 0; private set
    private var reqSize = 0
    private var reqBuf = ByteArray(0)

    override fun streamOpen(size: Int, count: Int): Int {
        reqSize = size
        reqBuf = ByteArray(size)
        maxWaitingReads = maxOf(maxWaitingReads, count)
        return count
    }

    override fun streamNext(timeoutMs: Int): ByteBuffer? {
        check(reqSize > 0) { "streamNext without streamOpen" }
        if (closed) throw IllegalStateException("closed")
        val n = take(reqBuf, 0, reqSize, timeoutMs, queued = true)
        return if (n < 0) null else ByteBuffer.wrap(reqBuf, 0, n).slice()
    }

    override fun streamClose() { reqSize = 0 }

    private fun take(buf: ByteArray, offset: Int, len: Int, timeoutMs: Int, queued: Boolean): Int {
        if (closed) return -1
        // like a real camera, AcquisitionStop ends at the end of the picture being sent (SFNC):
        // what is already queued still goes out, no new picture starts
        if (!siEnabled() || (!acquiring && stream.isEmpty())) { Thread.sleep(minOf(timeoutMs, 5).toLong()); return -1 }
        // a halted pipe fails every read at once: Android hands a queued one back empty, with no reason
        if (halted) { Thread.sleep(0, 50_000); return if (queued) 0 else -1 }
        if (silent) { Thread.sleep(minOf(timeoutMs, 5).toLong()); return -1 }
        // Real USB bulk behaviour: a request takes whole 1024-byte packets from the camera's data and
        // may end inside one of the camera's transfers (the rest waits for the next request); a short
        // last packet ends the request; a request that is not a whole number of packets and is
        // smaller than what is coming gets "babble" (an error).
        if (stream.isEmpty() && acquiring) queueFrame()
        var n = 0
        var zlp = false
        while (n < len) {
            val c = stream.peekFirst() ?: break
            if (c === haltMark) { halted = true; stream.clear(); streamPos = 0; break }
            if (c === delayMark) {
                val now = System.currentTimeMillis()
                if (delayEnds == 0L) delayEnds = now + leaderLeadMs
                val left = delayEnds - now
                if (left > 0) {
                    if (n > 0) break
                    Thread.sleep(minOf(left, timeoutMs.toLong()))
                    if (System.currentTimeMillis() < delayEnds) return -1
                }
                stream.pollFirst(); delayEnds = 0L
                continue
            }
            if (c.isEmpty()) { stream.pollFirst(); streamPos = 0; zlp = true; break }   // empty packet ends the request
            if (streamPos == 0) {
                val maxLeader = u32(SIRM + 0x18).toInt()
                val maxTrailer = u32(SIRM + 0x2C).toInt()
                val magic = if (c.size >= 4) ByteBuffer.wrap(c).order(ByteOrder.LITTLE_ENDIAN).getInt(0) else 0
                if (magic == 0x4C563355 && c.size > maxLeader) streamErrors += "leader ${c.size} > max leader $maxLeader"
                if (magic == 0x54563355 && c.size > maxTrailer) streamErrors += "trailer ${c.size} > max trailer $maxTrailer"
            }
            val avail = c.size - streamPos
            val room = len - n
            if (avail > room && room % PACKET != 0) {
                streamErrors += "babble: $avail bytes coming into a $room-byte request"
                stream.pollFirst(); streamPos = 0
                return -1
            }
            val take = minOf(avail, room)
            System.arraycopy(c, streamPos, buf, offset + n, take)
            n += take
            streamPos += take
            reads++
            if (streamPos == c.size) {
                stream.pollFirst(); streamPos = 0
                if (c.size % PACKET != 0) break          // short packet: the request ends here
            }
        }
        Thread.sleep(0, 200_000)
        return if (n == 0 && !zlp) -1 else n
    }

    /** position inside the first queued stream transfer (partly read by an earlier request) */
    private var streamPos = 0
    /** stream pieces handed out, for tests */
    var reads = 0L; private set

    override fun clearStreamHalt(): Boolean {
        if (frozen || hostStuck) return false
        if (halted) { halted = false; haltsCleared++ }
        return true
    }

    private var stuckDone = false
    /** the camera still has to send the rest of a cut picture */
    @Volatile private var owing = false
    /** an AcquisitionStop it took but does not answer; nothing else gets in meanwhile */
    @Volatile private var commandHeld = false
    private var heldId = 0
    /** AcquisitionStops the camera held (the order the driver must avoid) */
    @Volatile var commandsHeld = 0; private set
    @Volatile var haltRequests = 0; private set
    @Volatile var configResets = 0; private set

    private fun releaseHeld() {
        owing = false
        if (commandHeld) {
            commandHeld = false
            acquiring = false
            ack(0, 0x0803, heldId, ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putShort(0).putShort(4).array())
        }
    }

    override fun haltStream(): Boolean {
        if (frozen || closed || hostStuck) return false
        haltRequests++
        halted = true; stream.clear(); streamPos = 0
        if (owing && !stuckNeedsConfigReset) releaseHeld()
        return true
    }

    /** SET_INTERFACE: resets the phone's side only; the real dart stayed halted after it (build 12 log) */
    override fun resetStreamPipe(): Boolean = !frozen && !closed && !hostStuck

    override fun resetControlPipe(): Boolean = !frozen && !closed && !hostStuck

    override fun resetConfiguration(): Boolean {
        if (frozen || closed || hostStuck) return false
        configResets++
        owing = false
        commandHeld = false
        acks.clear()
        halted = false
        acquiring = false
        stream.clear(); streamPos = 0
        bb.putInt((SIRM + 0x04).toInt(), 0)              // stream off
        reqSize = 0
        return true
    }

    override fun pipeStatus(): String =
        if (frozen || hostStuck) "control out no answer (-1), control in no answer (-1), image no answer (-1)"
        else "control out ok, control in ok, image ${if (halted) "HALTED" else "ok"}"
    override val streamMaxPacket = 1024
    override val speedName = "USB 3 (SuperSpeed, test)"
    override fun close() { closed = true }

    /** a new connection: the phone's side starts over; the camera keeps its state (still acquiring) */
    override fun reopen(): Boolean {
        if (closed || frozen) return false
        reopens++
        hostStuck = false
        halted = false
        acks.clear()
        stream.clear(); streamPos = 0
        reqSize = 0
        return true
    }
}
