package dev.kroma.open

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import java.io.File
import java.nio.FloatBuffer

/**
 * Tap to select, for the inpaint mask: the thing under the finger, as a mask the size of the picture.
 *
 * With MobileSAM (sam/encoder.onnx + sam/decoder.onnx, Qualcomm AI Hub's float export, Apache 2.0; about 50 MB, fetched with the models)
 * the picture is read once (about a second or two on the CPU) and each tap is then a few milliseconds: it finds the object, a person,
 * a cat, a sign. Without those files, a colour fill instead: the area around the tap whose colour stays close to it (good on flat
 * colours, rougher on photographs).
 */
class PointSelect(root: File, private val pic: Bitmap) : AutoCloseable {
    private val dir = File(root, "sam")
    val usesModel = File(dir, "encoder.onnx").isFile && File(dir, "decoder.onnx").isFile
    private var env: OrtEnvironment? = null; private var dec: OrtSession? = null; private var emb: OnnxTensor? = null
    private val scale = 1024f / maxOf(pic.width, pic.height)

    /** reads the picture (the model's encoder): slow, call it off the main thread; false when it could not, the colour fill then */
    fun prepare(log: (String) -> Unit = {}): Boolean {
        if (!usesModel) return false
        return runCatching {
            val t0 = System.currentTimeMillis()
            val e = OrtEnvironment.getEnvironment(); env = e
            val opts = { OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) } }
            // the 1024 x 1024 input, 0..1 RGB, the picture at its top left (its longer side 1024), the rest black
            val sw = Math.round(pic.width * scale).coerceIn(1, 1024); val sh = Math.round(pic.height * scale).coerceIn(1, 1024)
            val small = Bitmap.createScaledBitmap(pic, sw, sh, true)
            val px = IntArray(sw * sh); small.getPixels(px, 0, sw, 0, 0, sw, sh); if (small !== pic) small.recycle()
            val x = FloatArray(3 * 1024 * 1024)
            for (y in 0 until sh) for (xx in 0 until sw) { val p = px[y * sw + xx]; val o = y * 1024 + xx
                x[o] = (p shr 16 and 255) / 255f; x[1024 * 1024 + o] = (p shr 8 and 255) / 255f; x[2 * 1024 * 1024 + o] = (p and 255) / 255f }
            e.createSession(File(dir, "encoder.onnx").absolutePath, opts()).use { enc ->
                OnnxTensor.createTensor(e, FloatBuffer.wrap(x), longArrayOf(1, 3, 1024, 1024)).use { t ->
                    enc.run(mapOf("image" to t)).use { r ->
                        val v = r[0] as OnnxTensor; val fb = v.floatBuffer; val copy = FloatArray(fb.remaining()); fb.get(copy)
                        emb = OnnxTensor.createTensor(e, FloatBuffer.wrap(copy), longArrayOf(1, 256, 64, 64)) } } }
            dec = e.createSession(File(dir, "decoder.onnx").absolutePath, opts())
            log("point select: picture read in ${System.currentTimeMillis() - t0} ms")
            true
        }.getOrElse { log("point select: the model failed (${it.message}), colour fill instead"); close(); false }
    }

    /** the selection at picture pixel ([x], [y]): true where selected */
    /** the colour fill even with the model in (the person's choice: a flat-coloured area, a part of a thing the model takes whole) */
    @Volatile var colourOnly = false
    fun select(x: Int, y: Int): BooleanArray = (if (dec != null && !colourOnly) runCatching { bySam(x, y) }.getOrNull() else null) ?: byColour(x, y)

    private fun bySam(x: Int, y: Int): BooleanArray {
        val e = env!!; val w = pic.width; val h = pic.height
        val pts = OnnxTensor.createTensor(e, FloatBuffer.wrap(floatArrayOf(x * scale, y * scale)), longArrayOf(1, 1, 2))
        val lab = OnnxTensor.createTensor(e, FloatBuffer.wrap(floatArrayOf(1f)), longArrayOf(1, 1))
        val m = FloatArray(256 * 256)
        pts.use { p -> lab.use { l -> dec!!.run(mapOf("image_embeddings" to emb!!, "point_coords" to p, "point_labels" to l)).use { r ->
            (r[0] as OnnxTensor).floatBuffer.get(m) } } }
        // the 256 x 256 logits cover the 1024 square (the picture at its top left): sampled bilinearly at each picture pixel, above 0 selected
        val out = BooleanArray(w * h); val k = scale / 4f
        for (py in 0 until h) { val fy = ((py + 0.5f) * k - 0.5f).coerceIn(0f, 255f); val y0 = fy.toInt(); val y1 = minOf(y0 + 1, 255); val ty = fy - y0
            for (px in 0 until w) { val fx = ((px + 0.5f) * k - 0.5f).coerceIn(0f, 255f); val x0 = fx.toInt(); val x1 = minOf(x0 + 1, 255); val tx = fx - x0
                val v = (m[y0 * 256 + x0] * (1 - tx) + m[y0 * 256 + x1] * tx) * (1 - ty) + (m[y1 * 256 + x0] * (1 - tx) + m[y1 * 256 + x1] * tx) * ty
                out[py * w + px] = v > 0f } }
        return out
    }

    /** the colour fill: from the tap outwards while a pixel stays within reach of the colour under the finger (averaged over a few pixels) */
    private fun byColour(x: Int, y: Int): BooleanArray {
        val w = pic.width; val h = pic.height
        val px = IntArray(w * h); pic.getPixels(px, 0, w, 0, 0, w, h)
        var sr = 0; var sg = 0; var sb = 0; var n = 0
        for (dy in -2..2) for (dx in -2..2) { val xx = (x + dx).coerceIn(0, w - 1); val yy = (y + dy).coerceIn(0, h - 1); val p = px[yy * w + xx]
            sr += p shr 16 and 255; sg += p shr 8 and 255; sb += p and 255; n++ }
        sr /= n; sg /= n; sb /= n
        val tol = 42 * 42
        fun near(p: Int): Boolean { val dr = (p shr 16 and 255) - sr; val dg = (p shr 8 and 255) - sg; val db = (p and 255) - sb
            return 2 * dr * dr + 4 * dg * dg + 3 * db * db <= 9 * tol }
        val out = BooleanArray(w * h); val stack = IntArray(w * h); var top = 0
        val s0 = y.coerceIn(0, h - 1) * w + x.coerceIn(0, w - 1); out[s0] = true; stack[top++] = s0
        while (top > 0) { val i = stack[--top]; val cx = i % w; val cy = i / w
            if (cx > 0 && !out[i - 1] && near(px[i - 1])) { out[i - 1] = true; stack[top++] = i - 1 }
            if (cx < w - 1 && !out[i + 1] && near(px[i + 1])) { out[i + 1] = true; stack[top++] = i + 1 }
            if (cy > 0 && !out[i - w] && near(px[i - w])) { out[i - w] = true; stack[top++] = i - w }
            if (cy < h - 1 && !out[i + w] && near(px[i + w])) { out[i + w] = true; stack[top++] = i + w } }
        return out
    }

    override fun close() { runCatching { emb?.close() }; runCatching { dec?.close() }; emb = null; dec = null }
}
