package dev.kroma.open

import android.app.Dialog
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.view.GestureDetector
import android.view.Gravity
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView

/* The result picture on the whole screen: two fingers to enlarge, one to move, a double tap to switch between the fit and 3x. */

/** [onSwipe] (-1 / +1) is called for a sideways flick while the picture is at its fitted size. */
internal class ZoomView(ctx: Context, private val onSwipe: (Int) -> Unit) : View(ctx) {
    private var bmp: Bitmap? = null
    private val m = Matrix()
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private var fit = 1f                 // the scale at which the whole picture fits
    private var scale = 1f
    private var dx = 0f; private var dy = 0f
    /** a single tap (the information panel shows and hides with it) */
    var onTap: (() -> Unit)? = null
    /** true while enlarged past the fitted size (the panel steps aside then) */
    var onZoomed: ((Boolean) -> Unit)? = null
    private var zoomed = false

    fun show(b: Bitmap) { bmp = b; reset(); invalidate() }

    private fun reset() {
        val b = bmp ?: return
        if (width == 0 || height == 0) return
        fit = minOf(width.toFloat() / b.width, height.toFloat() / b.height)
        scale = fit; dx = 0f; dy = 0f; clamp()
        if (zoomed) { zoomed = false; onZoomed?.invoke(false) }
    }

    /** the picture centred where it is smaller than the view, and never pulled off an edge where it is larger */
    private fun clamp() {
        val b = bmp ?: return
        val w = b.width * scale; val h = b.height * scale
        dx = if (w <= width) (width - w) / 2 else dx.coerceIn(width - w, 0f)
        dy = if (h <= height) (height - h) / 2 else dy.coerceIn(height - h, 0f)
    }

    private fun zoomTo(to: Float, fx: Float, fy: Float) {
        val s = to.coerceIn(fit, fit * MAX_ZOOM)
        // the point under the fingers stays under them
        dx = fx - (fx - dx) * s / scale; dy = fy - (fy - dy) * s / scale; scale = s
        clamp(); invalidate()
        (scale > fit * 1.05f).let { z -> if (z != zoomed) { zoomed = z; onZoomed?.invoke(z) } }
    }

    private val pinch = ScaleGestureDetector(ctx, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        override fun onScale(d: ScaleGestureDetector): Boolean { zoomTo(scale * d.scaleFactor, d.focusX, d.focusY); return true }
    })
    private val taps = GestureDetector(ctx, object : GestureDetector.SimpleOnGestureListener() {
        override fun onDown(e: MotionEvent) = true
        override fun onSingleTapConfirmed(e: MotionEvent): Boolean { onTap?.invoke(); return true }
        override fun onDoubleTap(e: MotionEvent): Boolean { zoomTo(if (scale > fit * 1.05f) fit else fit * 3, e.x, e.y); return true }
        override fun onScroll(a: MotionEvent?, b: MotionEvent, sx: Float, sy: Float): Boolean {
            if (!pinch.isInProgress) { dx -= sx; dy -= sy; clamp(); invalidate() }
            return true
        }
        override fun onFling(a: MotionEvent?, b: MotionEvent, vx: Float, vy: Float): Boolean {
            if (a == null || scale > fit * 1.05f || pinch.isInProgress) return true
            val mx = b.x - a.x; val my = b.y - a.y
            // sideways or up and down, the same: towards the left or the top is the next picture
            if (Math.abs(mx) > width / 6 && Math.abs(mx) > Math.abs(my)) onSwipe(if (mx < 0) 1 else -1)
            else if (Math.abs(my) > height / 8 && Math.abs(my) > Math.abs(mx)) onSwipe(if (my < 0) 1 else -1)
            return true
        }
    })

    @android.annotation.SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean { pinch.onTouchEvent(e); taps.onTouchEvent(e); return true }
    override fun onSizeChanged(w: Int, h: Int, ow: Int, oh: Int) { reset() }
    override fun onDraw(c: Canvas) {
        val b = bmp ?: return
        m.setScale(scale, scale); m.postTranslate(dx, dy)
        c.drawBitmap(b, m, paint)
    }

    private companion object { const val MAX_ZOOM = 12f }
}

/**
 * The viewer's information panel: the picture's settings and, for pictures made since it was added (GenStats), the time it
 * took and the battery's temperature over it. The prompt is left out: it is long and on the main screen already.
 */
internal fun pictureInfo(meta: String?): String {
    val m = meta?.let { runCatching { org.json.JSONObject(it) }.getOrNull() } ?: return tr(R.string.no_information_for_this_picture)
    val out = ArrayList<String>()
    // a fine-tune's picture: its family alone (pictures made before 0.11.3 carry the built-in model's full name there)
    (if (m.optString("finetune").isNotEmpty() && m.optString("model_id").isNotEmpty()) ModelKind.family(m.optString("model_id")) else m.optString("model"))
        .takeIf { it.isNotEmpty() }?.let { out.add(it) }
    // a fine-tune brought in: the model line alone reads the same as the built-in model's (its weight format is the fine-tune's)
    m.optString("finetune").takeIf { it.isNotEmpty() }?.let { out.add(tr(R.string.info_finetune_s).format(it)) }
    val size = if (m.has("width")) "${m.optInt("width")}×${m.optInt("height")}" else null
    val steps = if (m.has("steps")) tr(R.string.info_d_steps).format(m.optInt("steps")) else null
    listOfNotNull(size, steps, m.optString("sampler").takeIf { it.isNotEmpty() }?.let { s -> s + (m.optString("scheduler").takeIf { it.isNotEmpty() }?.let { " · $it" } ?: "") },
        if (m.has("cfg")) "CFG %.1f".format(m.optDouble("cfg")) else null).takeIf { it.isNotEmpty() }?.let { out.add(it.joinToString(" · ")) }
    if (m.has("seed")) out.add(tr(R.string.info_seed_d).format(m.optLong("seed")))
    // the LoRAs on one line, each with its strength as the 0..1 number the LoRA cards use (80% -> 0.8): one a line pushed the
    // picture smaller with every LoRA. A long name is cut, and past about two lines the rest is counted (+n)
    m.optJSONArray("loras")?.let { a ->
        val ls = (0 until a.length()).mapNotNull { a.optJSONObject(it) }.map { l -> val n = l.optString("name")
            (if (n.length > 28) n.take(27) + "…" else n) + " " + java.math.BigDecimal(l.optInt("pct")).movePointLeft(2).stripTrailingZeros().toPlainString() }
        if (ls.isNotEmpty()) { val shown = ArrayList<String>(); var len = 0
            for (x in ls) { if (shown.isNotEmpty() && len + x.length > 80) break; shown.add(x); len += x.length + 3 }
            out.add("LoRA  " + shown.joinToString(" · ") + if (shown.size < ls.size) "  +${ls.size - shown.size}" else "") } }
    m.optJSONObject("gen")?.let { g ->
        val sec = g.optDouble("seconds", -1.0)
        if (sec >= 0) { val t = Math.round(sec * 10); val s = t / 10; out.add(tr(R.string.info_made_in_s).format(if (s >= 60) "${s / 60}:%02d.%d".format(s % 60, t % 10) else "$s.${t % 10}s")) }
        if (g.has("battery_start_c")) {
            val a = g.optDouble("battery_start_c"); val b = g.optDouble("battery_end_c")
            out.add(tr(R.string.info_battery).format(a, b, b - a, g.optDouble("battery_avg_c")))
        }
    }
    return out.joinToString("\n")
}

/**
 * The picture on screen, full size. It shows only what the main screen shows unblurred ([MainActivity.lastBitmap] is null for a
 * blurred or discarded one). The buttons: take this picture's settings back to the screen, share it, close.
 */
internal fun MainActivity.openViewer() {
    val first = lastBitmap ?: return
    val dlg = Dialog(this, android.R.style.Theme_Material_NoActionBar_Fullscreen)
    lateinit var zoom: ZoomView
    lateinit var use: View
    lateinit var shareBtn: View
    lateinit var delBtn: View
    // the information panel: a band of its own between the picture and the buttons, never over the picture (the picture fits
    // the space left, which costs a square picture nothing on a tall screen). A tap folds it away and gives the picture the room
    var infoWanted = true
    val info = TextView(this).apply {
        setTextColor(Color.argb(230, 255, 255, 255)); textSize = 12.5f; setLineSpacing(0f, 1.15f); setPadding(px(14), px(6), px(14), px(2))
    }
    fun sync() {
        use.visibility = if (lastMeta != null && !running) View.VISIBLE else View.GONE; shareBtn.isEnabled = lastFile != null && !running; delBtn.isEnabled = shareBtn.isEnabled
        // where in this session's pictures it is, when there is more than one to page through
        info.text = (if (shots.size > 1) "${shotAt + 1} / ${shots.size}\n" else "") + pictureInfo(lastMeta)
    }
    zoom = ZoomView(this) { step ->
        val before = lastBitmap
        showShot(shotAt + step)
        val now = lastBitmap
        if (now != null && now !== before) { zoom.show(now); sync() }
    }
    use = primary(tr(R.string.use_these_settings)) { lastMeta?.let { dlg.dismiss(); applyPictureMeta(it) } }
    shareBtn = button(tr(R.string.share)) { shareLast() }
    // the same delete as the foot bar's (asked first unless "don't ask again"); the picture before it comes up, or the viewer closes
    delBtn = button(tr(R.string.delete)) { trashShown { lastBitmap?.let { zoom.show(it); sync() } ?: dlg.dismiss() } }
    zoom.onTap = { infoWanted = !infoWanted; info.visibility = if (infoWanted) View.VISIBLE else View.GONE }
    // enlarged: the panel steps aside (it comes back as it was when the picture is fitted again)
    zoom.onZoomed = { z -> info.visibility = if (infoWanted && !z) View.VISIBLE else View.GONE }
    val bar = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER; setPadding(px(10), px(8), px(10), px(12))
        listOf(use, shareBtn, delBtn, button(tr(R.string.close)) { dlg.dismiss() }).forEachIndexed { i, v ->
            v.setPadding(px(6), px(6), px(6), px(6)); (v as android.widget.Button).fitOneLine(15f)
            addView(v, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, if (i == 0) 1.6f else 1f).apply { if (i > 0) marginStart = px(8) }) }
    }
    val root = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL; setBackgroundColor(Color.BLACK); fitsSystemWindows = true
        addView(FrameLayout(this@openViewer).apply { addView(zoom) }, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f))
        addView(info)
        addView(bar)
    }
    dlg.setContentView(root)
    zoom.show(first); sync()
    dlg.show()
}
