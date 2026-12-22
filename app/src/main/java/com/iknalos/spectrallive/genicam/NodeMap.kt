package com.iknalos.spectrallive.genicam

import org.w3c.dom.Element
import org.w3c.dom.Node
import java.io.ByteArrayInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.xml.parsers.DocumentBuilderFactory
import kotlin.math.roundToLong

/** Register access to the camera (USB3 Vision control channel, or a fake in tests). */
interface RegisterPort {
    fun read(address: Long, length: Int): ByteArray
    fun write(address: Long, data: ByteArray)
}

class GenICamException(msg: String, cause: Throwable? = null) : RuntimeException(msg, cause)

/**
 * The camera's GenICam description (the XML every USB3 Vision camera carries), evaluated over a
 * [RegisterPort]. Supports the node types real cameras use for their standard features:
 * Integer, IntReg, MaskedIntReg, StructReg/StructEntry, Float, FloatReg, Converter, IntConverter,
 * SwissKnife, IntSwissKnife, Enumeration, Command, Boolean, StringReg, String, plus pIndex
 * (selector-indexed registers), pAddress, pValueIndexed, pIsAvailable/pIsImplemented/pIsLocked.
 * Nothing is cached: every read goes to the camera, so values are always current.
 */
class NodeMap(xml: ByteArray, private val port: RegisterPort) {

    private val nodes = HashMap<String, GNode>()
    val modelName: String
    val vendorName: String
    val schemaVersion: String

    init {
        val f = DocumentBuilderFactory.newInstance()
        f.isNamespaceAware = false
        f.isIgnoringComments = true
        f.isExpandEntityReferences = false
        try { f.setFeature("http://apache.org/xml/features/disallow-doctype-decl", true) } catch (_: Exception) { }
        val doc = try {
            f.newDocumentBuilder().parse(ByteArrayInputStream(xml))
        } catch (e: Exception) {
            throw GenICamException("The camera's description (XML) could not be read: ${e.message}", e)
        }
        val root = doc.documentElement
        modelName = root.getAttribute("ModelName")
        vendorName = root.getAttribute("VendorName")
        schemaVersion = listOf("SchemaMajorVersion", "SchemaMinorVersion", "SchemaSubMinorVersion")
            .joinToString(".") { root.getAttribute(it).ifEmpty { "0" } }
        collect(root)
    }

    private fun collect(parent: Element) {
        var n = parent.firstChild
        while (n != null) {
            if (n is Element) {
                when (n.tagName) {
                    "Group" -> collect(n)
                    "StructReg" -> for (e in n.children("StructEntry")) {
                        val name = e.getAttribute("Name")
                        if (name.isNotEmpty()) nodes[name] = GNode(this, e, "StructEntry", name, structParent = n)
                    }
                    else -> {
                        val name = n.getAttribute("Name")
                        if (name.isNotEmpty()) nodes[name] = GNode(this, n, n.tagName, name)
                    }
                }
            }
            n = n.nextSibling
        }
    }

    // ------------------------------------------------------------------ public feature API

    val nodeNames: Set<String> get() = nodes.keys

    fun has(name: String) = nodes.containsKey(name)
    fun typeOf(name: String): String? = nodes[name]?.type

    internal fun node(name: String): GNode =
        nodes[name] ?: throw GenICamException("The camera has no feature '$name'")

    /** Implemented and currently available (exists, and its pIsImplemented/pIsAvailable say yes). */
    fun isAvailable(name: String): Boolean {
        val n = nodes[name] ?: return false
        return try { n.isImplemented() && n.isAvailable() } catch (_: Exception) { false }
    }

    fun isWritable(name: String): Boolean {
        val n = nodes[name] ?: return false
        return try { isAvailable(name) && !n.isLocked() && n.accessMode() != "RO" } catch (_: Exception) { false }
    }

    fun getInt(name: String): Long = guard(name) { node(name).getInt() }
    fun setInt(name: String, v: Long) = guard(name) { checkWrite(name); node(name).setInt(v) }
    fun getFloat(name: String): Double = guard(name) { node(name).getFloat() }
    fun setFloat(name: String, v: Double) = guard(name) { checkWrite(name); node(name).setFloat(v) }
    fun getBool(name: String): Boolean = guard(name) { node(name).getBool() }
    fun setBool(name: String, v: Boolean) = guard(name) { checkWrite(name); node(name).setBool(v) }
    fun getString(name: String): String = guard(name) { node(name).getString() }

    fun getEnum(name: String): String = guard(name) { node(name).getEnum() }
    fun setEnum(name: String, entry: String) = guard(name) { checkWrite(name); node(name).setEnum(entry) }

    /** Entries that are implemented and available right now. */
    fun enumEntries(name: String): List<String> = guard(name) { node(name).enumEntries(availableOnly = true).map { it.first } }

    fun execute(name: String) = guard(name) { checkWrite(name); node(name).execute() }

    fun intMin(name: String): Long = guard(name) { node(name).intMin() }
    fun intMax(name: String): Long = guard(name) { node(name).intMax() }
    fun intInc(name: String): Long = guard(name) { node(name).intInc() }
    fun floatMin(name: String): Double = guard(name) { node(name).floatMin() }
    fun floatMax(name: String): Double = guard(name) { node(name).floatMax() }
    fun unit(name: String): String = nodes[name]?.let { it.text("Unit") ?: it.pointerTarget("pValue")?.let { t -> nodes[t]?.text("Unit") } } ?: ""

    /** Value as display text, for the diagnostics page; never throws. */
    fun describe(name: String): String {
        val n = nodes[name] ?: return "(not on this camera)"
        return try {
            if (!n.isImplemented()) return "(not implemented)"
            if (!n.isAvailable()) return "(not available now)"
            when (n.type) {
                "Enumeration" -> n.getEnum()
                "Float", "FloatReg", "Converter", "SwissKnife" -> plain(n.getFloat()) + unit(name).let { if (it.isEmpty()) "" else " $it" }
                "Boolean" -> n.getBool().toString()
                "StringReg", "String" -> n.getString()
                "Command" -> "(command)"
                "Category" -> "(category)"
                else -> n.getInt().toString() + unit(name).let { if (it.isEmpty()) "" else " $it" }
            }
        } catch (e: Exception) {
            "(error: ${e.message})"
        }
    }

    /** 18000, 0.5, 13.94 — never "1.800e+04" */
    private fun plain(v: Double): String = when {
        !v.isFinite() -> v.toString()
        v == Math.rint(v) && kotlin.math.abs(v) < 1e15 -> "%.0f".format(java.util.Locale.US, v)
        else -> java.math.BigDecimal(v).round(java.math.MathContext(6)).stripTrailingZeros().toPlainString()
    }

    private fun checkWrite(name: String) {
        val n = node(name)
        if (!n.isImplemented()) throw GenICamException("'$name' is not implemented on this camera")
        if (!n.isAvailable()) throw GenICamException("'$name' is not available right now")
        if (n.isLocked()) throw GenICamException("'$name' is locked (the camera is streaming?)")
        if (n.accessMode() == "RO") throw GenICamException("'$name' is read-only")
    }

    private inline fun <T> guard(name: String, block: () -> T): T = try {
        block()
    } catch (e: GenICamException) {
        throw e
    } catch (e: Exception) {
        throw GenICamException("$name: ${e.message ?: e.javaClass.simpleName}", e)
    }

    // ------------------------------------------------------------------ registers

    internal fun readReg(address: Long, length: Int): ByteArray = port.read(address, length)
    internal fun writeReg(address: Long, data: ByteArray) = port.write(address, data)
}

internal fun Element.children(tag: String): List<Element> {
    val out = ArrayList<Element>()
    var n: Node? = firstChild
    while (n != null) {
        if (n is Element && n.tagName == tag) out += n
        n = n.nextSibling
    }
    return out
}

internal fun parseLongText(s: String): Long {
    val t = s.trim()
    return when {
        t.startsWith("0x") || t.startsWith("0X") -> java.lang.Long.parseUnsignedLong(t.substring(2), 16)
        t.startsWith("-0x") || t.startsWith("-0X") -> -java.lang.Long.parseUnsignedLong(t.substring(3), 16)
        else -> t.toBigDecimal().toLong()
    }
}

/** One GenICam node. Behaviour depends on [type] (the XML element name). */
internal class GNode(
    private val map: NodeMap,
    val el: Element,
    val type: String,
    val name: String,
    private val structParent: Element? = null,
) {
    private val depth = ThreadLocal.withInitial { 0 }

    /**
     * A node that holds its own <Value> (no pValue) is a variable of the description, not a camera
     * register: writing it keeps the new value here. The Basler dart's TLParamsLocked points to such
     * a node, which the app used to refuse as "a constant". Read-only ones (ImposedAccessMode RO) stay constant.
     */
    @Volatile private var local: Num? = null

    private fun ownValueNode(): Boolean = pointerTarget("pValue") == null && pointerTarget("pIndex") == null && text("Value") != null

    private fun storeLocal(v: Num) {
        if (text("ImposedAccessMode") == "RO") throw GenICamException("'$name' is a constant")
        local = v
    }

    private inline fun <T> deep(block: () -> T): T {
        val d = depth.get()
        if (d > 48) throw GenICamException("'$name' refers to itself (loop in the camera description)")
        depth.set(d + 1)
        try { return block() } finally { depth.set(d) }
    }

    fun text(tag: String): String? = el.children(tag).firstOrNull()?.textContent?.trim()
    fun pointerTarget(tag: String): String? = text(tag)?.takeIf { it.isNotEmpty() }

    /** register-level property: own element first, then the StructReg parent's */
    private fun regText(tag: String): String? = text(tag) ?: structParent?.children(tag)?.firstOrNull()?.textContent?.trim()
    private fun regEls(tag: String): List<Element> = el.children(tag) + (structParent?.children(tag) ?: emptyList())

    private fun ptrNode(tag: String): GNode? = pointerTarget(tag)?.let { map.node(it) }

    // ---- integer-valued property that may be a constant or a pointer: <Min>/<pMin> etc.
    private fun intProp(valueTag: String, ptrTag: String): Long? {
        text(valueTag)?.let { if (it.isNotEmpty()) return parseLongText(it) }
        ptrNode(ptrTag)?.let { return it.getInt() }
        return null
    }

    private fun floatProp(valueTag: String, ptrTag: String): Double? {
        text(valueTag)?.let { if (it.isNotEmpty()) return it.toDouble() }
        ptrNode(ptrTag)?.let { return it.getFloat() }
        return null
    }

    fun isImplemented(): Boolean = deep { ptrNode("pIsImplemented")?.let { it.getInt() != 0L } ?: true }
    fun isAvailable(): Boolean = deep { ptrNode("pIsAvailable")?.let { it.getInt() != 0L } ?: true }
    fun isLocked(): Boolean = deep { ptrNode("pIsLocked")?.let { it.getInt() != 0L } ?: false }

    fun accessMode(): String {
        text("ImposedAccessMode")?.let { return it }
        return when (type) {
            "SwissKnife", "IntSwissKnife" -> "RO"
            "IntReg", "MaskedIntReg", "FloatReg", "StringReg", "Register", "StructEntry" -> regText("AccessMode") ?: "RW"
            "Integer", "Float", "Enumeration", "Boolean", "Command", "Converter", "IntConverter" -> {
                val p = pointerTarget("pValue")
                if (p != null) (try { map.node(p).accessMode() } catch (_: Exception) { "RW" })
                else if (text("Value") != null) "RW" else "RW"
            }
            else -> "RW"
        }
    }

    private fun isFloatType() = type in setOf("Float", "FloatReg", "Converter", "SwissKnife")

    /** value for use inside a formula */
    fun num(): Num = if (isFloatType()) Num.F(getFloat()) else Num.I(getInt())

    // ------------------------------------------------------------------ address / length

    fun address(): Long = deep {
        var a = 0L
        for (e in regEls("Address")) a += parseLongText(e.textContent)
        for (e in regEls("pAddress")) a += map.node(e.textContent.trim()).getInt()
        for (e in regEls("IntSwissKnife")) a += inlineSwissKnife(e)
        for (e in regEls("pIndex")) {
            val idx = map.node(e.textContent.trim()).getInt()
            val off = e.getAttribute("Offset").takeIf { it.isNotEmpty() }?.let { parseLongText(it) }
                ?: e.getAttribute("pOffset").takeIf { it.isNotEmpty() }?.let { map.node(it).getInt() }
                ?: 1L
            a += idx * off
        }
        a
    }

    fun length(): Int = deep {
        (regText("Length")?.takeIf { it.isNotEmpty() }?.let { parseLongText(it) }
            ?: regEls("pLength").firstOrNull()?.let { map.node(it.textContent.trim()).getInt() }
            ?: throw GenICamException("'$name' has no register length")).toInt()
    }

    private fun littleEndian(): Boolean = (regText("Endianess") ?: "LittleEndian") != "BigEndian"
    private fun signed(): Boolean = (regText("Sign") ?: "Unsigned") == "Signed"

    private fun inlineSwissKnife(e: Element): Long {
        val vars = HashMap<String, Num>()
        for (v in e.children("pVariable")) vars[v.getAttribute("Name")] = map.node(v.textContent.trim()).num()
        val f = e.children("Formula").firstOrNull()?.textContent ?: return 0
        return Formula.parse(f).eval { vars[it] }.toLong()
    }

    private fun readRaw(): Long {
        val len = length()
        if (len !in 1..8) throw GenICamException("'$name' is $len bytes long; integers are 1-8")
        val b = map.readReg(address(), len)
        var v = 0L
        if (littleEndian()) for (i in len - 1 downTo 0) v = (v shl 8) or (b[i].toLong() and 0xFF)
        else for (i in 0 until len) v = (v shl 8) or (b[i].toLong() and 0xFF)
        return v
    }

    private fun writeRaw(v: Long) {
        val len = length()
        val b = ByteArray(len)
        for (i in 0 until len) {
            val byte = ((v ushr (8 * i)) and 0xFF).toByte()
            if (littleEndian()) b[i] = byte else b[len - 1 - i] = byte
        }
        map.writeReg(address(), b)
    }

    private fun signExtend(v: Long, bits: Int): Long =
        if (bits >= 64) v else (v shl (64 - bits)) shr (64 - bits)

    /** (lsb, msb) as bit positions counted from the least significant bit */
    private fun bitRange(): Pair<Int, Int> {
        val bits = length() * 8
        val bit = text("Bit")?.let { parseLongText(it).toInt() }
        var lsb = bit ?: text("LSB")?.let { parseLongText(it).toInt() } ?: 0
        var msb = bit ?: text("MSB")?.let { parseLongText(it).toInt() } ?: (bits - 1)
        if (!littleEndian()) { lsb = bits - 1 - lsb; msb = bits - 1 - msb }
        return if (lsb <= msb) lsb to msb else msb to lsb
    }

    // ------------------------------------------------------------------ integer

    fun getInt(): Long = deep {
        when (type) {
            "Integer" -> intValueOf()
            "IntReg" -> {
                val raw = readRaw()
                if (signed()) signExtend(raw, length() * 8) else raw
            }
            "MaskedIntReg", "StructEntry" -> {
                val (lsb, msb) = bitRange()
                val n = msb - lsb + 1
                val mask = if (n >= 64) -1L else (1L shl n) - 1
                val v = (readRaw() ushr lsb) and mask
                if (signed()) signExtend(v, n) else v
            }
            "IntSwissKnife", "SwissKnife" -> swissKnife().toLong()
            "IntConverter" -> converterFrom().toLong()
            "Converter" -> getFloat().roundToLong()
            "Enumeration", "Boolean" -> {
                local?.let { return@deep it.toLong() }
                text("Value")?.let { return@deep parseLongText(it) }
                ptrNode("pValue")?.getInt() ?: throw GenICamException("'$name' has no value")
            }
            "Float", "FloatReg" -> getFloat().roundToLong()
            "Command" -> ptrNode("pValue")?.getInt() ?: 0L
            "String", "StringReg" -> throw GenICamException("'$name' is text, not a number")
            else -> throw GenICamException("'$name' ($type) has no integer value")
        }
    }

    private fun intValueOf(): Long {
        local?.let { return it.toLong() }
        text("Value")?.let { if (it.isNotEmpty()) return parseLongText(it) }
        ptrNode("pValue")?.let { return it.getInt() }
        indexedValue()?.let { return it.toLong() }
        throw GenICamException("'$name' has no value")
    }

    /** <pIndex> + <ValueIndexed Index=..> / <pValueIndexed Index=..> + <ValueDefault>/<pValueDefault> */
    private fun indexedValue(): Num? {
        val idxName = pointerTarget("pIndex") ?: return null
        val idx = map.node(idxName).getInt()
        for (e in el.children("ValueIndexed")) if (parseLongText(e.getAttribute("Index")) == idx) {
            val t = e.textContent.trim()
            return if (t.contains('.') || t.contains('e') && !t.startsWith("0x")) Num.F(t.toDouble()) else Num.I(parseLongText(t))
        }
        for (e in el.children("pValueIndexed")) if (parseLongText(e.getAttribute("Index")) == idx)
            return map.node(e.textContent.trim()).num()
        text("ValueDefault")?.let { t -> return if (t.contains('.')) Num.F(t.toDouble()) else Num.I(parseLongText(t)) }
        ptrNode("pValueDefault")?.let { return it.num() }
        return null
    }

    private fun indexedTarget(): GNode? {
        val idxName = pointerTarget("pIndex") ?: return null
        val idx = map.node(idxName).getInt()
        for (e in el.children("pValueIndexed")) if (parseLongText(e.getAttribute("Index")) == idx)
            return map.node(e.textContent.trim())
        return ptrNode("pValueDefault")
    }

    fun setInt(v: Long): Unit = deep {
        when (type) {
            "Integer" -> {
                val p = ptrNode("pValue") ?: indexedTarget()
                if (p != null) p.setInt(v)
                else if (ownValueNode()) storeLocal(Num.I(v))
                else throw GenICamException("'$name' is a constant")
                for (c in el.children("pValueCopy")) map.node(c.textContent.trim()).setInt(v)
            }
            "IntReg" -> writeRaw(v)
            "MaskedIntReg", "StructEntry" -> {
                val (lsb, msb) = bitRange()
                val n = msb - lsb + 1
                val mask = if (n >= 64) -1L else (1L shl n) - 1
                val old = readRaw()
                writeRaw((old and (mask shl lsb).inv()) or ((v and mask) shl lsb))
            }
            "IntConverter" -> {
                val target = ptrNode("pValue") ?: throw GenICamException("'$name' has no pValue")
                target.setInt(converterTo(Num.I(v)).toLong())
            }
            "Converter", "Float", "FloatReg" -> setFloat(v.toDouble())
            "Enumeration", "Boolean" -> {
                val p = ptrNode("pValue")
                if (p != null) p.setInt(v)
                else if (ownValueNode()) storeLocal(Num.I(v))
                else throw GenICamException("'$name' is a constant")
            }
            else -> throw GenICamException("'$name' ($type) cannot be set to a number")
        }
    }

    fun intMin(): Long = deep {
        when (type) {
            "Integer" -> intProp("Min", "pMin") ?: (ptrNode("pValue") ?: indexedTarget())?.intMin() ?: Long.MIN_VALUE
            "IntReg", "MaskedIntReg", "StructEntry" -> if (signed()) {
                val bits = if (type == "IntReg") length() * 8 else bitRange().let { it.second - it.first + 1 }
                if (bits >= 64) Long.MIN_VALUE else -(1L shl (bits - 1))
            } else 0L
            "IntConverter" -> intProp("Min", "pMin") ?: Long.MIN_VALUE
            else -> floatMin().toLong()
        }
    }

    fun intMax(): Long = deep {
        when (type) {
            "Integer" -> intProp("Max", "pMax") ?: (ptrNode("pValue") ?: indexedTarget())?.intMax() ?: Long.MAX_VALUE
            "IntReg", "MaskedIntReg", "StructEntry" -> {
                val bits = if (type == "IntReg") length() * 8 else bitRange().let { it.second - it.first + 1 }
                if (signed()) (if (bits >= 64) Long.MAX_VALUE else (1L shl (bits - 1)) - 1)
                else (if (bits >= 63) Long.MAX_VALUE else (1L shl bits) - 1)
            }
            "IntConverter" -> intProp("Max", "pMax") ?: Long.MAX_VALUE
            else -> floatMax().toLong()
        }
    }

    fun intInc(): Long = deep {
        when (type) {
            "Integer" -> intProp("Inc", "pInc") ?: (ptrNode("pValue") ?: indexedTarget())?.let { if (it.type == "Integer") it.intInc() else 1L } ?: 1L
            else -> 1L
        }
    }

    // ------------------------------------------------------------------ float

    fun getFloat(): Double = deep {
        when (type) {
            "Float" -> {
                local?.let { return@deep it.toDouble() }
                text("Value")?.let { if (it.isNotEmpty()) return@deep it.toDouble() }
                ptrNode("pValue")?.let { return@deep it.getFloat() }
                indexedValue()?.let { return@deep it.toDouble() }
                throw GenICamException("'$name' has no value")
            }
            "FloatReg" -> {
                val len = length()
                val b = map.readReg(address(), len)
                val bb = ByteBuffer.wrap(b).order(if (littleEndian()) ByteOrder.LITTLE_ENDIAN else ByteOrder.BIG_ENDIAN)
                when (len) {
                    4 -> bb.float.toDouble()
                    8 -> bb.double
                    else -> throw GenICamException("'$name' is a $len-byte float register")
                }
            }
            "Converter" -> converterFrom().toDouble()
            "SwissKnife", "IntSwissKnife" -> swissKnife().toDouble()
            else -> getInt().toDouble()
        }
    }

    fun setFloat(v: Double): Unit = deep {
        when (type) {
            "Float" -> {
                val p = ptrNode("pValue") ?: indexedTarget()
                if (p != null) p.setFloat(v)
                else if (ownValueNode()) storeLocal(Num.F(v))
                else throw GenICamException("'$name' is a constant")
                for (c in el.children("pValueCopy")) map.node(c.textContent.trim()).setFloat(v)
            }
            "FloatReg" -> {
                val len = length()
                val bb = ByteBuffer.allocate(len).order(if (littleEndian()) ByteOrder.LITTLE_ENDIAN else ByteOrder.BIG_ENDIAN)
                when (len) {
                    4 -> bb.putFloat(v.toFloat())
                    8 -> bb.putDouble(v)
                    else -> throw GenICamException("'$name' is a $len-byte float register")
                }
                map.writeReg(address(), bb.array())
            }
            "Converter" -> {
                val target = ptrNode("pValue") ?: throw GenICamException("'$name' has no pValue")
                val r = converterTo(Num.F(v))
                if (target.isFloatType()) target.setFloat(r.toDouble())
                else target.setInt(if (r is Num.F) r.v.roundToLong() else r.toLong())
            }
            else -> setInt(v.roundToLong())
        }
    }

    fun floatMin(): Double = deep {
        when (type) {
            "Float" -> floatProp("Min", "pMin") ?: ptrNode("pValue")?.floatMin() ?: -Double.MAX_VALUE
            "Converter" -> floatProp("Min", "pMin") ?: converterRange().first
            "FloatReg" -> -Double.MAX_VALUE
            else -> intMin().toDouble()
        }
    }

    fun floatMax(): Double = deep {
        when (type) {
            "Float" -> floatProp("Max", "pMax") ?: ptrNode("pValue")?.floatMax() ?: Double.MAX_VALUE
            "Converter" -> floatProp("Max", "pMax") ?: converterRange().second
            "FloatReg" -> Double.MAX_VALUE
            else -> intMax().toDouble()
        }
    }

    private fun converterRange(): Pair<Double, Double> {
        val t = ptrNode("pValue") ?: return -Double.MAX_VALUE to Double.MAX_VALUE
        val lo = if (t.isFloatType()) Num.F(t.floatMin()) else Num.I(t.intMin())
        val hi = if (t.isFloatType()) Num.F(t.floatMax()) else Num.I(t.intMax())
        val a = converterFrom(lo).toDouble()
        val b = converterFrom(hi).toDouble()
        return minOf(a, b) to maxOf(a, b)
    }

    // ------------------------------------------------------------------ formulas

    private fun variables(): HashMap<String, Num> {
        val vars = HashMap<String, Num>()
        for (v in el.children("pVariable")) {
            val vn = v.getAttribute("Name")
            val target = v.textContent.trim()
            vars[vn] = resolveVariable(target)
        }
        for (c in el.children("Constant")) {
            val t = c.textContent.trim()
            vars[c.getAttribute("Name")] = if (t.contains('.') && !t.startsWith("0x")) Num.F(t.toDouble()) else Num.I(parseLongText(t))
        }
        return vars
    }

    /** "Node", or "Node.Value" / "Node.Min" / "Node.Max" / "Node.Inc" */
    private fun resolveVariable(target: String): Num {
        if (map.has(target)) return map.node(target).num()
        val dot = target.lastIndexOf('.')
        if (dot > 0) {
            val n = map.node(target.substring(0, dot))
            return when (target.substring(dot + 1).lowercase()) {
                "value" -> n.num()
                "min" -> if (n.isFloatType()) Num.F(n.floatMin()) else Num.I(n.intMin())
                "max" -> if (n.isFloatType()) Num.F(n.floatMax()) else Num.I(n.intMax())
                "inc" -> Num.I(n.intInc())
                else -> throw GenICamException("'$name' uses unknown variable $target")
            }
        }
        throw GenICamException("'$name' uses unknown node $target")
    }

    private fun evalWithExpressions(formula: String, vars: HashMap<String, Num>): Num {
        val exprs = el.children("Expression").associate { it.getAttribute("Name") to it.textContent }
        val cache = HashMap<String, Num>()
        lateinit var resolver: (String) -> Num?
        resolver = { n ->
            vars[n] ?: cache[n] ?: exprs[n]?.let { Formula.parse(it).eval(resolver).also { r -> cache[n] = r } }
            ?: vars.entries.firstOrNull { it.key.equals(n, ignoreCase = true) }?.value
        }
        return Formula.parse(formula).eval(resolver)
    }

    private fun swissKnife(): Num {
        val f = text("Formula") ?: throw GenICamException("'$name' has no formula")
        val r = evalWithExpressions(f, variables())
        return if (type == "IntSwissKnife") Num.I(r.toLong()) else Num.F(r.toDouble())
    }

    private fun converterFrom(toValue: Num? = null): Num {
        val f = text("FormulaFrom") ?: throw GenICamException("'$name' has no FormulaFrom")
        val vars = variables()
        vars["TO"] = toValue ?: (ptrNode("pValue")?.num() ?: throw GenICamException("'$name' has no pValue"))
        val r = evalWithExpressions(f, vars)
        return if (type == "IntConverter") Num.I(r.toLong()) else Num.F(r.toDouble())
    }

    private fun converterTo(from: Num): Num {
        val f = text("FormulaTo") ?: throw GenICamException("'$name' has no FormulaTo")
        val vars = variables()
        vars["FROM"] = from
        return evalWithExpressions(f, vars)
    }

    // ------------------------------------------------------------------ enumeration, boolean, command, string

    /** (entry name, value) pairs */
    fun enumEntries(availableOnly: Boolean): List<Pair<String, Long>> {
        if (type != "Enumeration") throw GenICamException("'$name' is not an enumeration")
        val out = ArrayList<Pair<String, Long>>()
        for (e in el.children("EnumEntry")) {
            val en = e.getAttribute("Name")
            val vt = e.children("Value").firstOrNull()?.textContent?.trim() ?: continue
            if (availableOnly) {
                val ok = listOf("pIsImplemented", "pIsAvailable").all { tag ->
                    val p = e.children(tag).firstOrNull()?.textContent?.trim()
                    p == null || (try { map.node(p).getInt() != 0L } catch (_: Exception) { true })
                }
                if (!ok) continue
            }
            out += en to parseLongText(vt)
        }
        return out
    }

    fun getEnum(): String {
        val v = getInt()
        return enumEntries(availableOnly = false).firstOrNull { it.second == v }?.first ?: "(value $v)"
    }

    fun setEnum(entry: String) {
        val all = enumEntries(availableOnly = false)
        val e = all.firstOrNull { it.first == entry }
            ?: throw GenICamException("'$name' has no entry '$entry' (has: ${all.joinToString { it.first }})")
        setInt(e.second)
    }

    fun getBool(): Boolean {
        val on = text("OnValue")?.let { parseLongText(it) } ?: 1L
        return getInt() == on
    }

    fun setBool(v: Boolean) {
        val on = text("OnValue")?.let { parseLongText(it) } ?: 1L
        val off = text("OffValue")?.let { parseLongText(it) } ?: 0L
        setInt(if (v) on else off)
    }

    fun execute() {
        if (type != "Command") throw GenICamException("'$name' is not a command")
        val target = ptrNode("pValue") ?: throw GenICamException("'$name' has no pValue")
        val cv = text("CommandValue")?.let { parseLongText(it) } ?: ptrNode("pCommandValue")?.getInt() ?: 1L
        target.setInt(cv)
    }

    fun getString(): String = when (type) {
        "String" -> text("Value") ?: ""
        "StringReg" -> {
            val b = map.readReg(address(), length())
            val end = b.indexOf(0).let { if (it < 0) b.size else it }
            String(b, 0, end, Charsets.UTF_8).trim()
        }
        else -> describeFallback()
    }

    private fun describeFallback(): String = try { getInt().toString() } catch (_: Exception) { "" }
}
