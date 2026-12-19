package com.iknalos.spectrallive.genicam

import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.asin
import kotlin.math.atan
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.pow
import kotlin.math.round
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan
import kotlin.math.truncate

/**
 * A number in a GenICam formula: integer (64-bit) or floating point. Integer operands keep integer
 * arithmetic (as IntSwissKnife expects, e.g. 7 / 2 = 3); anything with a float becomes float.
 */
sealed class Num {
    data class I(val v: Long) : Num()
    data class F(val v: Double) : Num()

    fun toLong(): Long = when (this) {
        is I -> v
        is F -> if (v.isNaN()) 0L else v.toLong()
    }

    fun toDouble(): Double = when (this) {
        is I -> v.toDouble()
        is F -> v
    }

    fun truthy(): Boolean = when (this) {
        is I -> v != 0L
        is F -> v != 0.0
    }
}

class FormulaException(msg: String) : RuntimeException(msg)

/**
 * GenICam formula language (SwissKnife, Converter FormulaTo/FormulaFrom): operators
 * `?: || && | ^ & = <> < > <= >= << >> + - * / % ** ~` and unary minus/plus, functions
 * SIN COS TAN ASIN ACOS ATAN ABS EXP LN LG SQRT TRUNC ROUND FLOOR CEIL SGN NEG,
 * constants PI and E, decimal/hex/float literals, variables (letters, digits, '_' and '.').
 * Precedence follows the GenICam standard (and Aravis): unary binds tighter than `**`.
 */
class Formula private constructor(val text: String, private val root: Expr) {

    /** Evaluates with [vars] resolving variable names (exact match first, then case-insensitive). */
    fun eval(vars: (String) -> Num?): Num = root.eval(vars)

    fun variables(): Set<String> = mutableSetOf<String>().also { root.collectVars(it) }

    companion object {
        fun parse(text: String): Formula {
            val tokens = tokenize(text)
            val p = Parser(tokens, text)
            val e = p.parseTernary()
            if (!p.atEnd()) throw FormulaException("Unexpected '${p.peek().text}' in formula: $text")
            return Formula(text, e)
        }

        /** Convenience: evaluate a formula with a fixed variable map. */
        fun eval(text: String, vars: Map<String, Num> = emptyMap()): Num =
            parse(text).eval { vars[it] }

        private enum class T { NUM_I, NUM_F, IDENT, OP, LPAR, RPAR, COMMA, END }
        private data class Tok(val t: T, val text: String, val l: Long = 0, val d: Double = 0.0)

        private val OPS3 = listOf("**", "<<", ">>", "<=", ">=", "<>", "&&", "||", "==", "!=")

        private fun tokenize(s: String): List<Tok> {
            val out = ArrayList<Tok>()
            var i = 0
            while (i < s.length) {
                val c = s[i]
                when {
                    c.isWhitespace() -> i++
                    c.isDigit() || (c == '.' && i + 1 < s.length && s[i + 1].isDigit()) -> {
                        // hex integer
                        if (c == '0' && i + 1 < s.length && (s[i + 1] == 'x' || s[i + 1] == 'X')) {
                            var j = i + 2
                            while (j < s.length && (s[j].isDigit() || s[j].lowercaseChar() in 'a'..'f')) j++
                            val hex = s.substring(i + 2, j)
                            if (hex.isEmpty()) throw FormulaException("Bad hex number in formula: $s")
                            out += Tok(T.NUM_I, s.substring(i, j), l = java.lang.Long.parseUnsignedLong(hex, 16))
                            i = j
                        } else {
                            var j = i
                            var isFloat = false
                            while (j < s.length && s[j].isDigit()) j++
                            if (j < s.length && s[j] == '.') {
                                isFloat = true; j++
                                while (j < s.length && s[j].isDigit()) j++
                            }
                            if (j < s.length && (s[j] == 'e' || s[j] == 'E')) {
                                var k = j + 1
                                if (k < s.length && (s[k] == '+' || s[k] == '-')) k++
                                if (k < s.length && s[k].isDigit()) {
                                    isFloat = true
                                    j = k
                                    while (j < s.length && s[j].isDigit()) j++
                                }
                            }
                            val txt = s.substring(i, j)
                            out += if (isFloat) Tok(T.NUM_F, txt, d = txt.toDouble())
                            else Tok(T.NUM_I, txt, l = txt.toBigInteger().toLong())
                            i = j
                        }
                    }
                    c.isLetter() || c == '_' -> {
                        var j = i + 1
                        while (j < s.length && (s[j].isLetterOrDigit() || s[j] == '_' || s[j] == '.')) j++
                        out += Tok(T.IDENT, s.substring(i, j))
                        i = j
                    }
                    c == '(' -> { out += Tok(T.LPAR, "("); i++ }
                    c == ')' -> { out += Tok(T.RPAR, ")"); i++ }
                    c == ',' -> { out += Tok(T.COMMA, ","); i++ }
                    else -> {
                        val two = if (i + 1 < s.length) s.substring(i, i + 2) else ""
                        if (two in OPS3) {
                            out += Tok(T.OP, two); i += 2
                        } else if (c in "+-*/%&|^~?:=<>!") {
                            out += Tok(T.OP, c.toString()); i++
                        } else throw FormulaException("Unexpected character '$c' in formula: $s")
                    }
                }
            }
            out += Tok(T.END, "")
            return out
        }

        private class Parser(val toks: List<Tok>, val src: String) {
            var p = 0
            fun peek() = toks[p]
            fun atEnd() = toks[p].t == T.END
            fun isOp(vararg ops: String) = toks[p].t == T.OP && toks[p].text in ops
            fun next() = toks[p++]

            fun parseTernary(): Expr {
                val cond = parseBinary(0)
                if (isOp("?")) {
                    next()
                    val a = parseTernary()
                    if (!isOp(":")) throw FormulaException("Missing ':' in formula: $src")
                    next()
                    val b = parseTernary()
                    return Expr.Ternary(cond, a, b)
                }
                return cond
            }

            // levels from loosest to tightest
            val levels: List<Set<String>> = listOf(
                setOf("||"), setOf("&&"), setOf("|"), setOf("^"), setOf("&"),
                setOf("=", "==", "<>", "!="), setOf("<", ">", "<=", ">="), setOf("<<", ">>"),
                setOf("+", "-"), setOf("*", "/", "%"),
            )

            fun parseBinary(level: Int): Expr {
                if (level == levels.size) return parsePower()
                var left = parseBinary(level + 1)
                while (toks[p].t == T.OP && toks[p].text in levels[level]) {
                    val op = next().text
                    val right = parseBinary(level + 1)
                    left = Expr.Bin(op, left, right)
                }
                return left
            }

            fun parsePower(): Expr {
                val base = parseUnary()
                if (isOp("**")) {
                    next()
                    val exp = parsePowerRhs()
                    return Expr.Bin("**", base, exp)
                }
                return base
            }

            // right-associative: 2**3**2 = 2**(3**2)
            fun parsePowerRhs(): Expr = parsePower()

            fun parseUnary(): Expr {
                if (isOp("-")) { next(); return Expr.Un("-", parseUnary()) }
                if (isOp("+")) { next(); return parseUnary() }
                if (isOp("~")) { next(); return Expr.Un("~", parseUnary()) }
                if (isOp("!")) { next(); return Expr.Un("!", parseUnary()) }
                return parsePrimary()
            }

            fun parsePrimary(): Expr {
                val t = next()
                return when (t.t) {
                    T.NUM_I -> Expr.Lit(Num.I(t.l))
                    T.NUM_F -> Expr.Lit(Num.F(t.d))
                    T.LPAR -> {
                        val e = parseTernary()
                        if (toks[p].t != T.RPAR) throw FormulaException("Missing ')' in formula: $src")
                        next(); e
                    }
                    T.IDENT -> {
                        if (toks[p].t == T.LPAR) {
                            next()
                            val args = ArrayList<Expr>()
                            if (toks[p].t != T.RPAR) {
                                args += parseTernary()
                                while (toks[p].t == T.COMMA) { next(); args += parseTernary() }
                            }
                            if (toks[p].t != T.RPAR) throw FormulaException("Missing ')' after ${t.text}( in formula: $src")
                            next()
                            Expr.Fn(t.text.uppercase(), args)
                        } else Expr.Var(t.text)
                    }
                    else -> throw FormulaException("Unexpected '${t.text}' in formula: $src")
                }
            }
        }
    }

    sealed class Expr {
        abstract fun eval(vars: (String) -> Num?): Num
        open fun collectVars(out: MutableSet<String>) {}

        class Lit(val n: Num) : Expr() {
            override fun eval(vars: (String) -> Num?) = n
        }

        class Var(val name: String) : Expr() {
            override fun eval(vars: (String) -> Num?): Num =
                vars(name) ?: when (name.uppercase()) {
                    "PI" -> Num.F(Math.PI)
                    "E" -> Num.F(Math.E)
                    "TRUE" -> Num.I(1)
                    "FALSE" -> Num.I(0)
                    else -> throw FormulaException("Unknown variable '$name'")
                }

            override fun collectVars(out: MutableSet<String>) { out += name }
        }

        class Ternary(val c: Expr, val a: Expr, val b: Expr) : Expr() {
            override fun eval(vars: (String) -> Num?) = if (c.eval(vars).truthy()) a.eval(vars) else b.eval(vars)
            override fun collectVars(out: MutableSet<String>) { c.collectVars(out); a.collectVars(out); b.collectVars(out) }
        }

        class Un(val op: String, val e: Expr) : Expr() {
            override fun eval(vars: (String) -> Num?): Num {
                val v = e.eval(vars)
                return when (op) {
                    "-" -> if (v is Num.I) Num.I(-v.v) else Num.F(-v.toDouble())
                    "~" -> Num.I(v.toLong().inv())
                    "!" -> Num.I(if (v.truthy()) 0 else 1)
                    else -> throw FormulaException("Bad unary $op")
                }
            }

            override fun collectVars(out: MutableSet<String>) = e.collectVars(out)
        }

        class Bin(val op: String, val a: Expr, val b: Expr) : Expr() {
            override fun collectVars(out: MutableSet<String>) { a.collectVars(out); b.collectVars(out) }

            override fun eval(vars: (String) -> Num?): Num {
                // short-circuit logic
                if (op == "&&") return Num.I(if (a.eval(vars).truthy() && b.eval(vars).truthy()) 1 else 0)
                if (op == "||") return Num.I(if (a.eval(vars).truthy() || b.eval(vars).truthy()) 1 else 0)
                val x = a.eval(vars)
                val y = b.eval(vars)
                val ints = x is Num.I && y is Num.I
                fun bool(v: Boolean) = Num.I(if (v) 1 else 0)
                return when (op) {
                    "+" -> if (ints) Num.I(x.toLong() + y.toLong()) else Num.F(x.toDouble() + y.toDouble())
                    "-" -> if (ints) Num.I(x.toLong() - y.toLong()) else Num.F(x.toDouble() - y.toDouble())
                    "*" -> if (ints) Num.I(x.toLong() * y.toLong()) else Num.F(x.toDouble() * y.toDouble())
                    "/" -> if (ints) {
                        val d = y.toLong()
                        if (d == 0L) throw FormulaException("Division by zero")
                        Num.I(x.toLong() / d)
                    } else Num.F(x.toDouble() / y.toDouble())
                    "%" -> if (ints) {
                        val d = y.toLong()
                        if (d == 0L) throw FormulaException("Division by zero")
                        Num.I(x.toLong() % d)
                    } else Num.F(x.toDouble() % y.toDouble())
                    "**" -> {
                        if (ints && y.toLong() >= 0) {
                            var r = 1L
                            val base = x.toLong()
                            repeat(y.toLong().coerceAtMost(64).toInt()) { r *= base }
                            Num.I(r)
                        } else Num.F(x.toDouble().pow(y.toDouble()))
                    }
                    "&" -> Num.I(x.toLong() and y.toLong())
                    "|" -> Num.I(x.toLong() or y.toLong())
                    "^" -> Num.I(x.toLong() xor y.toLong())
                    "<<" -> Num.I(x.toLong() shl y.toLong().toInt())
                    ">>" -> Num.I(x.toLong() shr y.toLong().toInt())
                    "=", "==" -> bool(if (ints) x.toLong() == y.toLong() else x.toDouble() == y.toDouble())
                    "<>", "!=" -> bool(if (ints) x.toLong() != y.toLong() else x.toDouble() != y.toDouble())
                    "<" -> bool(if (ints) x.toLong() < y.toLong() else x.toDouble() < y.toDouble())
                    ">" -> bool(if (ints) x.toLong() > y.toLong() else x.toDouble() > y.toDouble())
                    "<=" -> bool(if (ints) x.toLong() <= y.toLong() else x.toDouble() <= y.toDouble())
                    ">=" -> bool(if (ints) x.toLong() >= y.toLong() else x.toDouble() >= y.toDouble())
                    else -> throw FormulaException("Bad operator $op")
                }
            }
        }

        class Fn(val name: String, val args: List<Expr>) : Expr() {
            override fun collectVars(out: MutableSet<String>) = args.forEach { it.collectVars(out) }

            override fun eval(vars: (String) -> Num?): Num {
                if (args.isEmpty()) throw FormulaException("$name() needs an argument")
                val v = args[0].eval(vars)
                val d = v.toDouble()
                return when (name) {
                    "SIN" -> Num.F(sin(d))
                    "COS" -> Num.F(cos(d))
                    "TAN" -> Num.F(tan(d))
                    "ASIN" -> Num.F(asin(d))
                    "ACOS" -> Num.F(acos(d))
                    "ATAN" -> Num.F(atan(d))
                    "ABS" -> if (v is Num.I) Num.I(abs(v.v)) else Num.F(abs(d))
                    "EXP" -> Num.F(exp(d))
                    "LN" -> Num.F(ln(d))
                    "LG" -> Num.F(log10(d))
                    "SQRT" -> Num.F(sqrt(d))
                    "TRUNC" -> if (v is Num.I) v else Num.F(truncate(d))
                    "FLOOR" -> if (v is Num.I) v else Num.F(floor(d))
                    "CEIL" -> if (v is Num.I) v else Num.F(ceil(d))
                    "ROUND" -> {
                        if (args.size >= 2) {
                            val digits = args[1].eval(vars).toLong().toInt()
                            val f = 10.0.pow(digits)
                            Num.F(round(d * f) / f)
                        } else if (v is Num.I) v else Num.F(Math.round(d).toDouble())
                    }
                    "SGN" -> Num.I(if (d > 0) 1 else if (d < 0) -1 else 0)
                    "NEG" -> if (v is Num.I) Num.I(-v.v) else Num.F(-d)
                    else -> throw FormulaException("Unknown function $name")
                }
            }
        }
    }
}
