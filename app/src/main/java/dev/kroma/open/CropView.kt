package dev.kroma.open

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.view.MotionEvent
import android.view.View

/**
 * A start or reference picture cut with the finger: a frame over it, moved by dragging inside, sized by dragging a corner or an edge.
 * [ratio] (width / height, 0 = free) holds the frame's shape. [box] is in picture pixels.
 */
class CropView(ctx: Context, private val pic: Bitmap) : View(ctx) {
    val box = RectF(0f, 0f, pic.width.toFloat(), pic.height.toFloat())
    var ratio = 0f
        set(v) { field = v; if (v > 0f) fitRatio(); invalidate() }
    private val shown = RectF()
    private val dim = Paint().apply { color = Color.argb(150, 0, 0, 0) }
    private val line = Paint().apply { color = Color.WHITE; style = Paint.Style.STROKE; isAntiAlias = true }
    private val grid = Paint().apply { color = Color.argb(110, 255, 255, 255); strokeWidth = 1f }
    private val knob = Paint().apply { color = Color.WHITE; isAntiAlias = true }
    private val d = resources.displayMetrics.density

    /** the frame to [ratio], as large as fits around its middle */
    private fun fitRatio() {
        val cx = box.centerX(); val cy = box.centerY()
        var w = box.width(); var h = w / ratio
        if (h > pic.height) { h = pic.height.toFloat(); w = h * ratio }
        if (w > pic.width) { w = pic.width.toFloat(); h = w / ratio }
        if (h < box.height() && box.height() * ratio <= pic.width) { h = box.height(); w = h * ratio }
        box.set(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2); keepIn()
    }
    private fun keepIn() {
        val dx = when { box.left < 0 -> -box.left; box.right > pic.width -> pic.width - box.right; else -> 0f }
        val dy = when { box.top < 0 -> -box.top; box.bottom > pic.height -> pic.height - box.bottom; else -> 0f }
        box.offset(dx, dy)
        box.intersect(0f, 0f, pic.width.toFloat(), pic.height.toFloat())
    }

    override fun onMeasure(w: Int, h: Int) {
        val width = MeasureSpec.getSize(w)
        setMeasuredDimension(width, minOf((width.toFloat() * pic.height / pic.width).toInt(), (resources.displayMetrics.heightPixels * 0.6f).toInt()))
    }
    override fun onDraw(c: Canvas) {
        val k = minOf(width.toFloat() / pic.width, height.toFloat() / pic.height)
        val w = pic.width * k; val h = pic.height * k
        shown.set((width - w) / 2, (height - h) / 2, (width + w) / 2, (height + h) / 2)
        c.drawBitmap(pic, null, shown, null)
        val r = RectF(shown.left + box.left * k, shown.top + box.top * k, shown.left + box.right * k, shown.top + box.bottom * k)
        // outside the frame darkened
        val p = Path().apply { addRect(shown, Path.Direction.CW); addRect(r, Path.Direction.CCW) }; c.drawPath(p, dim)
        for (i in 1..2) { val x = r.left + r.width() * i / 3; val y = r.top + r.height() * i / 3
            c.drawLine(x, r.top, x, r.bottom, grid); c.drawLine(r.left, y, r.right, y, grid) }
        line.strokeWidth = 2 * d; c.drawRect(r, line)
        for (x in floatArrayOf(r.left, r.right)) for (y in floatArrayOf(r.top, r.bottom)) c.drawCircle(x, y, 7 * d, knob)
    }

    // what the finger holds: the corners/edges it is near (left, top, right, bottom), or the whole frame
    private var gl = false; private var gt = false; private var gr = false; private var gb = false; private var move = false
    private var lx = 0f; private var ly = 0f
    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        parent?.requestDisallowInterceptTouchEvent(true)
        val k = pic.width / shown.width()
        val x = (e.x - shown.left) * k; val y = (e.y - shown.top) * k
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val reach = 28 * d * k
                gl = kotlin.math.abs(x - box.left) < reach; gr = !gl && kotlin.math.abs(x - box.right) < reach
                gt = kotlin.math.abs(y - box.top) < reach; gb = !gt && kotlin.math.abs(y - box.bottom) < reach
                val inY = y > box.top - reach && y < box.bottom + reach; val inX = x > box.left - reach && x < box.right + reach
                if (!inY) { gl = false; gr = false }; if (!inX) { gt = false; gb = false }
                move = !(gl || gr || gt || gb) && box.contains(x, y)
                lx = x; ly = y
            }
            MotionEvent.ACTION_MOVE -> {
                val dx = x - lx; val dy = y - ly; lx = x; ly = y
                val min = maxOf(pic.width, pic.height) / 12f
                if (move) { box.offset(dx, dy); keepIn() }
                else {
                    if (gl) box.left = (box.left + dx).coerceIn(0f, box.right - min)
                    if (gr) box.right = (box.right + dx).coerceIn(box.left + min, pic.width.toFloat())
                    if (gt) box.top = (box.top + dy).coerceIn(0f, box.bottom - min)
                    if (gb) box.bottom = (box.bottom + dy).coerceIn(box.top + min, pic.height.toFloat())
                    if (ratio > 0f) {   // the shape held: the side moved leads, the other follows from the fixed corner
                        val sideW = gl || gr; val sideH = gt || gb
                        if (sideW && !sideH || (sideW && kotlin.math.abs(dx) >= kotlin.math.abs(dy))) {
                            val h = box.width() / ratio; if (gt) box.top = box.bottom - h else box.bottom = box.top + h
                        } else { val w = box.height() * ratio; if (gl) box.left = box.right - w else box.right = box.left + w }
                        if (box.left < 0 || box.top < 0 || box.right > pic.width || box.bottom > pic.height) fitRatio()
                    }
                }
                invalidate()
            }
        }
        return true
    }

    /** the picture cut to the frame */
    fun cropped(): Bitmap {
        val l = box.left.toInt().coerceIn(0, pic.width - 1); val t = box.top.toInt().coerceIn(0, pic.height - 1)
        val w = box.width().toInt().coerceIn(1, pic.width - l); val h = box.height().toInt().coerceIn(1, pic.height - t)
        return Bitmap.createBitmap(pic, l, t, w, h)
    }
    val whole get() = box.left <= 0.5f && box.top <= 0.5f && box.right >= pic.width - 0.5f && box.bottom >= pic.height - 0.5f
}
