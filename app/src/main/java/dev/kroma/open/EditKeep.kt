package dev.kroma.open

import android.graphics.Bitmap

/**
 * Klein editing, "changed part only": an edit redraws the whole picture, and the parts the prompt did not mention come back a little
 * different (texture, small shifts). This keeps the reference's own pixels there: where the edit differs from the reference by more
 * than a small amount (after a blur, so noise and texture do not count) its pixels are taken, with a soft edge; everywhere else the
 * reference's. When most of the picture changed (a restyle, a new scene), there is nothing to keep and the edit is returned whole.
 */
object EditKeep {
    /** the edit [gen] with the unchanged parts from [ref] (cropped to [gen]'s shape from its middle); [gen] itself when it does not apply */
    fun onto(ref: Bitmap, gen: Bitmap, log: (String) -> Unit = {}): Bitmap {
        val w = gen.width; val h = gen.height
        // the reference to the edit's size: cover and crop the middle, as the reference was read
        val s = maxOf(w.toFloat() / ref.width, h.toFloat() / ref.height)
        val sw = Math.round(ref.width * s).coerceAtLeast(w); val sh = Math.round(ref.height * s).coerceAtLeast(h)
        val scaled = Bitmap.createScaledBitmap(ref, sw, sh, true)
        val r = Bitmap.createBitmap(scaled, (sw - w) / 2, (sh - h) / 2, w, h).also { if (it !== scaled) scaled.recycle() }
        val a = IntArray(w * h); val b = IntArray(w * h); r.getPixels(a, 0, w, 0, 0, w, h); gen.getPixels(b, 0, w, 0, 0, w, h); r.recycle()
        // how far each pixel moved: the largest of the three channels, 0..1
        val d = FloatArray(w * h)
        for (i in d.indices) { val p = a[i]; val q = b[i]
            val dr = kotlin.math.abs((p shr 16 and 255) - (q shr 16 and 255)); val dg = kotlin.math.abs((p shr 8 and 255) - (q shr 8 and 255)); val db = kotlin.math.abs((p and 255) - (q and 255))
            d[i] = maxOf(dr, maxOf(dg, db)) / 255f }
        val rad = maxOf(2, maxOf(w, h) / 128)
        blur(d, w, h, rad); blur(d, w, h, rad)
        // changed: from 0.07 (nothing) to 0.17 (all), then widened and softened so an edited thing takes its edge with it
        for (i in d.indices) { val t = ((d[i] - 0.07f) / 0.10f).coerceIn(0f, 1f); d[i] = t * t * (3 - 2 * t) }
        blur(d, w, h, rad * 2); for (i in d.indices) d[i] = (d[i] * 2f).coerceAtMost(1f)
        blur(d, w, h, rad)
        val cover = d.sum() / d.size
        if (cover > 0.85f) { log("edit keep: ${(cover * 100).toInt()}% changed, the edit kept whole"); return gen }
        val o = IntArray(w * h)
        for (i in o.indices) { val m = d[i]; val p = a[i]; val q = b[i]
            fun mix(sh: Int) = Math.round((p shr sh and 255) * (1 - m) + (q shr sh and 255) * m)
            o[i] = (255 shl 24) or (mix(16) shl 16) or (mix(8) shl 8) or mix(0) }
        log("edit keep: ${(cover * 100).toInt()}% of the picture from the edit, the rest from the reference")
        return Bitmap.createBitmap(o, w, h, Bitmap.Config.ARGB_8888)
    }

    /** [ref] (or [mask], at [ref]'s shape) to [w]x[h]: cover and crop the middle, as the reference was read */
    private fun fit(b: Bitmap, w: Int, h: Int): Bitmap {
        val s = maxOf(w.toFloat() / b.width, h.toFloat() / b.height)
        val sw = Math.round(b.width * s).coerceAtLeast(w); val sh = Math.round(b.height * s).coerceAtLeast(h)
        val scaled = Bitmap.createScaledBitmap(b, sw, sh, true)
        return Bitmap.createBitmap(scaled, (sw - w) / 2, (sh - h) / 2, w, h).also { if (it !== scaled) scaled.recycle() }
    }

    /** the edit [gen] only where [mask] (painted on [ref], white = may change) says, [ref]'s own pixels everywhere else, the
     *  border softened so the two meet without a seam */
    fun masked(ref: Bitmap, gen: Bitmap, mask: Bitmap, log: (String) -> Unit = {}): Bitmap {
        val w = gen.width; val h = gen.height
        val r = fit(ref, w, h); val m = fit(mask, w, h)
        val a = IntArray(w * h); val b = IntArray(w * h); val mp = IntArray(w * h)
        r.getPixels(a, 0, w, 0, 0, w, h); gen.getPixels(b, 0, w, 0, 0, w, h); m.getPixels(mp, 0, w, 0, 0, w, h); r.recycle(); m.recycle()
        val d = FloatArray(w * h) { (mp[it] shr 16 and 255) / 255f }
        val rad = maxOf(2, maxOf(w, h) / 160)
        blur(d, w, h, rad); blur(d, w, h, rad)
        val o = IntArray(w * h)
        for (i in o.indices) { val k = d[i]; val p = a[i]; val q = b[i]
            fun mix(sh: Int) = Math.round((p shr sh and 255) * (1 - k) + (q shr sh and 255) * k)
            o[i] = (255 shl 24) or (mix(16) shl 16) or (mix(8) shl 8) or mix(0) }
        log("edit mask: ${(d.sum() * 100 / d.size).toInt()}% of the picture from the edit, the rest from the first picture")
        return Bitmap.createBitmap(o, w, h, Bitmap.Config.ARGB_8888)
    }

    /** a box blur of radius [r] across and then down, in place */
    private fun blur(v: FloatArray, w: Int, h: Int, r: Int) {
        val line = FloatArray(maxOf(w, h)); val n = 2 * r + 1
        for (y in 0 until h) { var s = 0f; val o = y * w
            for (x in -r..r) s += v[o + x.coerceIn(0, w - 1)]
            for (x in 0 until w) { line[x] = s / n; s += v[o + (x + r + 1).coerceAtMost(w - 1)] - v[o + (x - r).coerceAtLeast(0)] }
            System.arraycopy(line, 0, v, o, w) }
        for (x in 0 until w) { var s = 0f
            for (y in -r..r) s += v[y.coerceIn(0, h - 1) * w + x]
            for (y in 0 until h) { line[y] = s / n; s += v[(y + r + 1).coerceAtMost(h - 1) * w + x] - v[(y - r).coerceAtLeast(0) * w + x] }
            for (y in 0 until h) v[y * w + x] = line[y] }
    }
}
