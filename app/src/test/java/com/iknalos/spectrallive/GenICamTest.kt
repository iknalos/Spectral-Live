package com.iknalos.spectrallive

import com.iknalos.spectrallive.genicam.Formula
import com.iknalos.spectrallive.genicam.GenICamException
import com.iknalos.spectrallive.genicam.NodeMap
import com.iknalos.spectrallive.genicam.Num
import com.iknalos.spectrallive.genicam.RegisterPort
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class GenICamTest {

    private fun ev(s: String, vararg v: Pair<String, Num>) = Formula.eval(s, mapOf(*v))

    @Test
    fun formulaPrecedenceAndTypes() {
        assertEquals(Num.I(7), ev("1 + 2 * 3"))
        assertEquals(Num.I(9), ev("(1 + 2) * 3"))
        assertEquals(Num.I(3), ev("7 / 2"))                 // integer division truncates
        assertEquals(3.5, ev("7 / 2.0").toDouble(), 0.0)
        assertEquals(Num.I(1), ev("2 > 1 && 3 >= 3"))
        assertEquals(Num.I(0), ev("2 = 3"))
        assertEquals(Num.I(1), ev("2 <> 3"))
        assertEquals(Num.I(256), ev("2 ** 8"))
        assertEquals(Num.I(0x30), ev("0x10 | 0x20"))
        assertEquals(Num.I(16), ev("1 << 4"))
        assertEquals(Num.I(5), ev("1 ? 5 : 6"))
        assertEquals(Num.I(6), ev("0 ? 5 : 6"))
        assertEquals(Num.I(-4), ev("-(2 + 2)"))
        assertEquals(Num.I(42), ev("A * B", "A" to Num.I(6), "B" to Num.I(7)))
        assertEquals(2.0, ev("SQRT(4)").toDouble(), 1e-12)
        assertEquals(3.0, ev("ROUND(2.6)").toDouble(), 1e-12)
        assertEquals(Math.PI, ev("PI").toDouble(), 1e-12)
        assertEquals(1.0, ev("(TO > 0) ? 1.0 : 0.0", "TO" to Num.F(3.0)).toDouble(), 0.0)
    }

    private class Mem(size: Int = 0x1000) : RegisterPort {
        val m = ByteArray(size)
        override fun read(address: Long, length: Int) = m.copyOfRange(address.toInt(), address.toInt() + length)
        override fun write(address: Long, data: ByteArray) { data.copyInto(m, address.toInt()) }
    }

    private val xml = """<?xml version="1.0"?>
<RegisterDescription ModelName="T" VendorName="V">
  <Enumeration Name="Sel"><EnumEntry Name="A"><Value>0</Value></EnumEntry><EnumEntry Name="B"><Value>1</Value></EnumEntry><pValue>SelReg</pValue></Enumeration>
  <IntReg Name="SelReg"><Address>0x00</Address><Length>4</Length><AccessMode>RW</AccessMode></IntReg>
  <IntReg Name="Indexed"><Address>0x10</Address><pIndex Offset="4">Sel</pIndex><Length>4</Length><AccessMode>RW</AccessMode></IntReg>
  <MaskedIntReg Name="BigBits"><Address>0x20</Address><Length>4</Length><AccessMode>RW</AccessMode><LSB>31</LSB><MSB>24</MSB><Endianess>BigEndian</Endianess></MaskedIntReg>
  <IntReg Name="Signed16"><Address>0x30</Address><Length>2</Length><AccessMode>RW</AccessMode><Sign>Signed</Sign></IntReg>
  <SwissKnife Name="Calc"><pVariable Name="X">Indexed</pVariable><Expression Name="TWO">X * 2</Expression><Formula>TWO + 0.5</Formula></SwissKnife>
  <IntConverter Name="Scaled"><pValue>Signed16</pValue><FormulaTo>FROM * 10</FormulaTo><FormulaFrom>TO / 10</FormulaFrom></IntConverter>
  <Integer Name="Locked"><pValue>SelReg</pValue><pIsLocked>LockFlag</pIsLocked></Integer>
  <Integer Name="LockFlag"><Value>1</Value></Integer>
  <Integer Name="Avail"><pValue>SelReg</pValue><pIsAvailable>Never</pIsAvailable></Integer>
  <Integer Name="Never"><Value>0</Value></Integer>
  <Integer Name="ByIndex"><pIndex>Sel</pIndex><ValueIndexed Index="0">100</ValueIndexed><ValueIndexed Index="1">200</ValueIndexed></Integer>
  <Boolean Name="Flag"><pValue>FlagReg</pValue><OnValue>5</OnValue><OffValue>0</OffValue></Boolean>
  <IntReg Name="FlagReg"><Address>0x40</Address><Length>4</Length><AccessMode>RW</AccessMode></IntReg>
  <Integer Name="Loop"><pValue>Loop</pValue></Integer>
</RegisterDescription>"""

    @Test
    fun nodeTypes() {
        val mem = Mem()
        val n = NodeMap(xml.toByteArray(), mem)
        // pIndex selects the register
        n.setEnum("Sel", "B")
        n.setInt("Indexed", 77)
        assertEquals(77, mem.m[0x14].toInt())
        n.setEnum("Sel", "A")
        assertEquals(0L, n.getInt("Indexed"))
        n.setInt("Indexed", 3)
        assertEquals(6.5, n.getFloat("Calc"), 1e-12)
        // big-endian masked bits: bit 0 is the register's most significant bit (GenICam), so
        // LSB 31..MSB 24 is the least significant byte = the LAST byte in memory
        mem.m[0x21] = 0x55
        n.setInt("BigBits", 0xAB)
        assertEquals(0xAB.toByte(), mem.m[0x23])
        assertEquals(0x55.toByte(), mem.m[0x21])        // read-modify-write kept the rest
        assertEquals(0.toByte(), mem.m[0x20])
        assertEquals(0xABL, n.getInt("BigBits"))
        // signed + converter
        n.setInt("Scaled", -12)                          // FROM * 10 = -120 into a signed 16-bit register
        assertEquals(-120L, n.getInt("Signed16"))
        assertEquals(-12L, n.getInt("Scaled"))
        // locks, availability, indexed constants, booleans
        assertFalse(n.isWritable("Locked"))
        try { n.setInt("Locked", 1); fail("locked feature was written") } catch (_: GenICamException) { }
        assertFalse(n.isAvailable("Avail"))
        assertEquals(100L, n.getInt("ByIndex"))
        n.setEnum("Sel", "B")
        assertEquals(200L, n.getInt("ByIndex"))
        n.setBool("Flag", true)
        assertEquals(5, mem.m[0x40].toInt())
        assertTrue(n.getBool("Flag"))
        assertEquals(listOf("A", "B"), n.enumEntries("Sel"))
        // a broken description fails cleanly instead of overflowing the stack
        try { n.getInt("Loop"); fail("loop not detected") } catch (_: GenICamException) { }
        assertTrue(n.describe("Loop").startsWith("(error"))
        assertEquals("(not on this camera)", n.describe("Nope"))
    }

    @Test
    fun ownValueNodesAreVariables() {
        val x = """<?xml version="1.0"?>
<RegisterDescription ModelName="T" VendorName="V">
  <Integer Name="TLParamsLocked"><pValue>nAF13</pValue><Min>0</Min><Max>1</Max></Integer>
  <Integer Name="nAF13"><Value>0</Value></Integer>
  <Integer Name="Fixed"><Value>7</Value><ImposedAccessMode>RO</ImposedAccessMode></Integer>
  <Float Name="F"><Value>1.5</Value></Float>
</RegisterDescription>"""
        val n = NodeMap(x.toByteArray(), Mem())
        assertEquals(0L, n.getInt("TLParamsLocked"))
        n.setInt("TLParamsLocked", 1)
        assertEquals(1L, n.getInt("TLParamsLocked"))
        assertEquals(1L, n.getInt("nAF13"))
        n.setFloat("F", 2.25)
        assertEquals(2.25, n.getFloat("F"), 0.0)
        try { n.setInt("Fixed", 8); fail("a read-only value must stay constant") } catch (_: GenICamException) { }
        assertEquals(7L, n.getInt("Fixed"))
    }
}
