package dev.kroma.open

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import org.json.JSONObject
import kotlin.concurrent.thread

/**
 * How a picture was made, for the viewer's information panel: the time it took and the battery's temperature over it
 * (at the start, at the end, the average). The battery is read every 2 seconds from the sticky battery intent: no
 * permission, and the NPU's own sensor is not readable on every phone. One run at a time: [start] at a picture's start,
 * [take] when it is delivered.
 */
object GenStats {
    @Volatile private var t0 = 0L
    @Volatile private var gen = 0
    private val temps = ArrayList<Float>()

    private fun battery(ctx: Context): Float? =
        ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1)
            ?.takeIf { it > 0 }?.let { it / 10f }

    fun start(ctx: Context) {
        val app = ctx.applicationContext
        val g = ++gen
        t0 = System.currentTimeMillis()
        synchronized(temps) { temps.clear(); battery(app)?.let { temps.add(it) } }
        thread(isDaemon = true, name = "genstats") {
            while (gen == g) {
                try { Thread.sleep(2000) } catch (_: InterruptedException) { return@thread }
                if (gen != g) break
                battery(app)?.let { synchronized(temps) { temps.add(it) } }
            }
        }
    }

    /** The run ended without a picture delivered (a song, stopped, failed, refused): the sampling stops. */
    fun stop() { gen++; t0 = 0L }

    /** The numbers so far, as the picture's "gen" entry; null when no run was started. The sampling stops. */
    fun take(ctx: Context): JSONObject? {
        if (t0 == 0L) return null
        gen++
        val end = battery(ctx.applicationContext)
        val all = synchronized(temps) { ArrayList(temps).also { l -> end?.let { l.add(it) } } }
        return JSONObject().apply {
            put("seconds", (System.currentTimeMillis() - t0) / 1000.0)
            if (all.isNotEmpty()) {
                put("battery_start_c", all.first().toDouble()); put("battery_end_c", all.last().toDouble())
                put("battery_avg_c", Math.round(all.average() * 10) / 10.0)
            }
        }.also { t0 = 0L }
    }
}
