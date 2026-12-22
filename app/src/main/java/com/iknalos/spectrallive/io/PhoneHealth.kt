package com.iknalos.spectrallive.io

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.PowerManager
import android.os.SystemClock
import android.system.Os
import android.system.OsConstants
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * How hard the phone is working while it streams: the app's CPU use, the phone's heat status,
 * battery temperature and memory. Logged every 30 s, so a log shows whether the phone was
 * overloaded or hot when pictures broke.
 */
class PhoneHealth(private val ctx: Context) {
    private var lastTicks = cpuTicks()
    private var lastAt = SystemClock.elapsedRealtime()
    private val hz = try { Os.sysconf(OsConstants._SC_CLK_TCK).takeIf { it > 0 } ?: 100L } catch (_: Throwable) { 100L }

    /** CPU time of this app in clock ticks (user + system, all threads), from /proc/self/stat */
    private fun cpuTicks(): Long = try {
        val stat = File("/proc/self/stat").readText()
        // fields after the command name (which may hold spaces) start after the last ')'
        val f = stat.substring(stat.lastIndexOf(')') + 2).split(' ')
        f[11].toLong() + f[12].toLong()          // utime, stime (fields 14 and 15 of the whole line)
    } catch (_: Throwable) { -1L }

    fun line(): String {
        val parts = ArrayList<String>()
        val ticks = cpuTicks()
        val now = SystemClock.elapsedRealtime()
        if (ticks >= 0 && lastTicks >= 0 && now > lastAt) {
            val pct = (ticks - lastTicks) * 1000.0 / hz / (now - lastAt) * 100.0
            parts += "app CPU %.0f %% of one core (%d cores)".format(pct, Runtime.getRuntime().availableProcessors())
        }
        lastTicks = ticks; lastAt = now
        if (Build.VERSION.SDK_INT >= 29) {
            val pm = ctx.getSystemService(PowerManager::class.java)
            parts += "heat " + when (pm?.currentThermalStatus) {
                PowerManager.THERMAL_STATUS_NONE -> "normal"
                PowerManager.THERMAL_STATUS_LIGHT -> "LIGHT (phone warm)"
                PowerManager.THERMAL_STATUS_MODERATE -> "MODERATE (phone slowing down)"
                PowerManager.THERMAL_STATUS_SEVERE -> "SEVERE (phone throttled)"
                PowerManager.THERMAL_STATUS_CRITICAL -> "CRITICAL"
                PowerManager.THERMAL_STATUS_EMERGENCY -> "EMERGENCY"
                PowerManager.THERMAL_STATUS_SHUTDOWN -> "SHUTDOWN"
                else -> "unknown"
            }
        }
        try {
            val b = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            if (b != null) {
                val t = b.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
                val level = b.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
                val scale = b.getIntExtra(BatteryManager.EXTRA_SCALE, 100)
                val plugged = b.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) != 0
                if (t != Int.MIN_VALUE) parts += "battery %.1f °C".format(t / 10.0)
                if (level >= 0 && scale > 0) parts += "${level * 100 / scale} %" + if (plugged) " charging" else ""
            }
        } catch (_: Throwable) { }
        val rt = Runtime.getRuntime()
        parts += "memory %d of %d MB (+%d MB native)".format((rt.totalMemory() - rt.freeMemory()) shr 20, rt.maxMemory() shr 20,
            Debug.getNativeHeapAllocatedSize() shr 20)
        return parts.joinToString(", ")
    }
}

/**
 * Keeps a record when the app closes because of an error: the error and the last log lines go to
 * a file, which the next start puts at the top of the log (and so into Diagnostics). Android's own
 * record of how the app last ended (crash, out of memory, killed, ...) is logged too.
 */
object CrashRecord {
    private fun file(ctx: Context) = File(ctx.filesDir, "last_crash.txt")
    private val clock = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)

    fun install(ctx: Context, build: String, logText: () -> String) {
        val app = ctx.applicationContext
        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { t, e ->
            try {
                file(app).writeText(buildString {
                    appendLine("The app closed because of an error at ${synchronized(clock) { clock.format(Date()) }} ($build), thread ${t.name}:")
                    appendLine(e.stackTraceToString().lines().take(30).joinToString("\n"))
                    appendLine("Log before it:")
                    append(logText().lines().takeLast(60).joinToString("\n"))
                })
            } catch (_: Throwable) { }
            previous?.uncaughtException(t, e)
        }
    }

    /** The record of the last crash (then moved aside, so it is shown once), or null. */
    fun takeLast(ctx: Context): String? {
        val f = file(ctx)
        if (!f.isFile) return null
        return try { f.readText() } catch (_: Throwable) { null }.also {
            f.renameTo(File(ctx.filesDir, "previous_crash.txt"))
        }
    }

    /** How Android says the app ended last time, e.g. "CRASH at 2026-12-22 14:03:11", or null. */
    fun lastExit(ctx: Context): String? {
        if (Build.VERSION.SDK_INT < 30) return null
        return try {
            val am = ctx.getSystemService(ActivityManager::class.java) ?: return null
            val r = am.getHistoricalProcessExitReasons(ctx.packageName, 0, 1).firstOrNull() ?: return null
            val why = when (r.reason) {
                ApplicationExitInfo.REASON_CRASH -> "CRASH (an error in the app)"
                ApplicationExitInfo.REASON_CRASH_NATIVE -> "CRASH in native code"
                ApplicationExitInfo.REASON_ANR -> "NOT RESPONDING (Android closed it)"
                ApplicationExitInfo.REASON_LOW_MEMORY -> "closed by Android for memory"
                ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE -> "closed by Android for using too much"
                ApplicationExitInfo.REASON_EXIT_SELF -> "closed itself"
                ApplicationExitInfo.REASON_SIGNALED -> "killed (signal ${r.status})"
                ApplicationExitInfo.REASON_USER_REQUESTED -> "closed by the user"
                ApplicationExitInfo.REASON_USER_STOPPED -> "force-stopped by the user"
                ApplicationExitInfo.REASON_PACKAGE_UPDATED -> "updated"
                ApplicationExitInfo.REASON_PERMISSION_CHANGE -> "a permission changed"
                ApplicationExitInfo.REASON_DEPENDENCY_DIED -> "something it depends on stopped"
                ApplicationExitInfo.REASON_INITIALIZATION_FAILURE -> "failed to start"
                else -> "reason ${r.reason}"
            }
            "$why at ${synchronized(clock) { clock.format(Date(r.timestamp)) }}" + (r.description?.let { " ($it)" } ?: "")
        } catch (_: Throwable) { null }
    }
}
