package dev.kroma.open

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Krea 2 edit: what the reference pictures add to a Krea 2 run, as ComfyUI's Krea 2 edit does it.
 *
 *  text   : the prompt with each picture in it (<|vision_start|> the picture's vision rows <|vision_end|>), encoded with the
 *           pictures (Qwen3-VL's vision tower, krea/vis: merged rows in place of the picture, DeepStack features added after
 *           layers 0..2, MRoPE positions) -> the 12 tapped states, as for a plain prompt
 *  blocks : each picture's latent (the same VAE encoder as img2img) as extra rows after the picture being made, RoPE (k, y, x)
 *           for picture k, and time 0's modulation for those rows ([Engine.K2.stepEdit])
 *
 * Files: krea/vis/vis.onnx (the vision tower: patches, pos, rot -> merged, ds) and krea/vis/pos_embed.f16 (its 48 x 48 position
 * table [2304 x 1024]).
 */
object KreaEdit {
    private const val VIS_START = 151652; private const val VIS_END = 151653
    private const val GROUND_PX = 384          // the pictures go to the vision tower at most this long (ComfyUI's grounding size)
    const val REF_AREA = 768 * 768              // all reference latents together: keeps the rows under the fast attention's bound
    private const val PATCH = 16; private const val MERGE = 2; private const val HID = 1024; private const val OUT = 2560

    fun present(root: File) = File(root, "krea/vis/vis.onnx").isFile && File(root, "krea/vis/pos_embed.f16").isFile

    /** one picture through the vision tower: merged [M x 2560], ds [3 x M x 2560], and its merged grid (rows, cols) */
    class Vis(val merged: FloatArray, val ds: FloatArray, val mh: Int, val mw: Int) { val m get() = mh * mw }

    // ---------------------------------------------------------------- the picture for the vision tower
    /** RGB 0..1, planar [3 x h x w] */
    private fun planes(b: Bitmap): FloatArray {
        val w = b.width; val h = b.height; val px = IntArray(w * h); b.getPixels(px, 0, w, 0, 0, w, h)
        val o = FloatArray(3 * w * h)
        for (i in 0 until w * h) { val p = px[i]; o[i] = ((p shr 16) and 255) / 255f; o[w * h + i] = ((p shr 8) and 255) / 255f; o[2 * w * h + i] = (p and 255) / 255f }
        return o
    }
    /** torch's "area" resize (adaptive average pooling) of planar [3 x h x w] to [3 x oh x ow] */
    private fun area(src: FloatArray, h: Int, w: Int, oh: Int, ow: Int): FloatArray {
        val o = FloatArray(3 * oh * ow)
        for (c in 0 until 3) for (y in 0 until oh) {
            val y0 = (y * h) / oh; val y1 = ((y + 1) * h + oh - 1) / oh
            for (x in 0 until ow) {
                val x0 = (x * w) / ow; val x1 = ((x + 1) * w + ow - 1) / ow
                var s = 0f; for (yy in y0 until y1) for (xx in x0 until x1) s += src[(c * h + yy) * w + xx]
                o[(c * oh + y) * ow + x] = s / ((y1 - y0) * (x1 - x0))
            }
        }
        return o
    }
    /** torch's bilinear resize, align_corners false */
    private fun bilinear(src: FloatArray, h: Int, w: Int, oh: Int, ow: Int): FloatArray {
        val o = FloatArray(3 * oh * ow); val sy = h.toFloat() / oh; val sx = w.toFloat() / ow
        for (y in 0 until oh) {
            val fy = maxOf(0f, (y + 0.5f) * sy - 0.5f); val y0 = minOf(fy.toInt(), h - 1); val y1 = minOf(y0 + 1, h - 1); val dy = fy - y0
            for (x in 0 until ow) {
                val fx = maxOf(0f, (x + 0.5f) * sx - 0.5f); val x0 = minOf(fx.toInt(), w - 1); val x1 = minOf(x0 + 1, w - 1); val dx = fx - x0
                for (c in 0 until 3) { val b = c * h * w
                    val v = (src[b + y0 * w + x0] * (1 - dx) + src[b + y0 * w + x1] * dx) * (1 - dy) + (src[b + y1 * w + x0] * (1 - dx) + src[b + y1 * w + x1] * dx) * dy
                    o[(c * oh + y) * ow + x] = v }
            }
        }
        return o
    }

    /** the picture -> patches [N x 1536] in the vision tower's order (2 x 2 merge blocks, 16 x 16 px, the frame twice), and the
     *  patch grid (rows, cols). As process_qwen2vl_images with Qwen3-VL's settings (patch 16, mean = std = 0.5). */
    private fun patches(b: Bitmap): Triple<FloatArray, Int, Int> {
        var h = b.height; var w = b.width; var img = planes(b)
        if (maxOf(h, w) > GROUND_PX) { val s = GROUND_PX.toDouble() / maxOf(h, w)
            val nh = Math.round(h * s).toInt(); val nw = Math.round(w * s).toInt(); img = area(img, h, w, nh, nw); h = nh; w = nw }
        val f = PATCH * MERGE
        var hb = Math.round(h.toFloat() / f) * f; var wb = Math.round(w.toFloat() / f) * f
        if (hb * wb < 3136) { val beta = Math.sqrt(3136.0 / (h * w)); hb = Math.ceil(h * beta / f).toInt() * f; wb = Math.ceil(w * beta / f).toInt() * f }
        val r = bilinear(img, h, w, hb, wb)
        for (i in r.indices) r[i] = (r[i] - 0.5f) / 0.5f
        val gh = hb / PATCH; val gw = wb / PATCH; val n = gh * gw; val out = FloatArray(n * 1536)
        var row = 0
        for (bh in 0 until gh / MERGE) for (bw in 0 until gw / MERGE) for (mh in 0 until MERGE) for (mw in 0 until MERGE) {
            val py = (bh * MERGE + mh) * PATCH; val pxl = (bw * MERGE + mw) * PATCH; var col = 0
            for (c in 0 until 3) for (tp in 0 until 2) for (ph in 0 until PATCH) for (pw in 0 until PATCH)
                out[row * 1536 + col++] = r[(c * hb + py + ph) * wb + pxl + pw]
            row++
        }
        return Triple(out, gh, gw)
    }

    private fun half(h: Int): Float {
        val e = (h shr 10) and 0x1F; val m = h and 0x3FF; val sg = if (h and 0x8000 != 0) -1f else 1f
        return sg * when (e) { 0 -> m * 5.9604645e-8f; 31 -> if (m == 0) Float.POSITIVE_INFINITY else Float.NaN; else -> Math.scalb((1024 + m).toFloat(), e - 25) }
    }
    @Volatile private var posTab: FloatArray? = null
    private fun posTable(root: File): FloatArray = posTab ?: synchronized(this) {
        posTab ?: run {
            val b = ByteBuffer.wrap(File(root, "krea/vis/pos_embed.f16").readBytes()).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
            FloatArray(b.limit()) { half(b.get(it).toInt() and 0xFFFF) }.also { require(it.size == 2304 * HID) { "pos_embed.f16: ${it.size} values" }; posTab = it }
        }
    }
    /** pos [N x 1024] (the 48 x 48 table, bilinear to the grid) and rot [N x 32] (row and column angles), in the patches' order */
    private fun tables(root: File, gh: Int, gw: Int): Pair<FloatArray, FloatArray> {
        val tab = posTable(root); val side = 48
        fun lin(n: Int) = FloatArray(n) { if (n == 1) 0f else it * (side - 1).toFloat() / (n - 1) }
        val hs = lin(gh); val ws = lin(gw)
        val inv = FloatArray(16) { (1.0 / Math.pow(10000.0, 2.0 * it / 32)).toFloat() }
        val n = gh * gw; val pos = FloatArray(n * HID); val rot = FloatArray(n * 32); var row = 0
        for (bh in 0 until gh / MERGE) for (bw in 0 until gw / MERGE) for (mh in 0 until MERGE) for (mw in 0 until MERGE) {
            val i = bh * MERGE + mh; val j = bw * MERGE + mw
            val hf = hs[i].toInt(); val wf = ws[j].toInt(); val hc = minOf(hf + 1, side - 1); val wc = minOf(wf + 1, side - 1)
            val dh = hs[i] - hf; val dw = ws[j] - wf
            val w00 = (1 - dh) * (1 - dw); val w01 = (1 - dh) * dw; val w10 = dh * (1 - dw); val w11 = dh * dw
            val a = (hf * side + wf) * HID; val bq = (hf * side + wc) * HID; val cq = (hc * side + wf) * HID; val d = (hc * side + wc) * HID
            for (k in 0 until HID) pos[row * HID + k] = w00 * tab[a + k] + w01 * tab[bq + k] + w10 * tab[cq + k] + w11 * tab[d + k]
            for (k in 0 until 16) { rot[row * 32 + k] = i * inv[k]; rot[row * 32 + 16 + k] = j * inv[k] }
            row++
        }
        return pos to rot
    }

    /** the vision tower on the DSP (FP16 / 8s INT8), falling back to ONNX Runtime on the CPU */
    fun vision(root: File, pics: List<Bitmap>, log: (String) -> Unit): List<Vis> {
        val t0 = System.currentTimeMillis()
        val visOnnx = File(root, "krea/vis/vis.onnx")
        if (visOnnx.isFile) {
            val out = ArrayList<Vis>(pics.size)
            var ok = true
            for (b in pics) {
                val (p, gh, gw) = patches(b); val (pos, rot) = tables(root, gh, gw); val n = gh * gw; val m = n / 4
                val merged = FloatArray(m * 2560); val ds = FloatArray(3 * m * 2560)
                if (!Engine.k2Vis(visOnnx, p, pos, rot, n, merged, ds)) { ok = false; break }
                out += Vis(merged, ds, gh / MERGE, gw / MERGE).also { log("  reference ${b.width}x${b.height} -> vision ${gh}x$gw patches, ${it.m} rows") }
            }
            if (ok) return out.also { log("  vision tower ${(System.currentTimeMillis() - t0) / 1000.0}s") }
        }
        val env = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(6); setMemoryPatternOptimization(false); setCPUArenaAllocator(false) }
        return env.createSession(visOnnx.absolutePath, opts).use { s ->
            pics.map { b ->
                val (p, gh, gw) = patches(b); val (pos, rot) = tables(root, gh, gw); val n = gh * gw
                fun t(a: FloatArray, vararg sh: Long) = OnnxTensor.createTensor(env, FloatBuffer.wrap(a), sh)
                t(p, n.toLong(), 1536).use { tp -> t(pos, n.toLong(), HID.toLong()).use { tq -> t(rot, n.toLong(), 32).use { tr ->
                    s.run(mapOf("patches" to tp, "pos" to tq, "rot" to tr)).use { r ->
                        fun fl(o: Any) = (o as OnnxTensor).floatBuffer.let { fb -> FloatArray(fb.remaining()).also { fb.get(it) } }
                        Vis(fl(r[0]), fl(r[1]), gh / MERGE, gw / MERGE).also { log("  reference ${b.width}x${b.height} -> vision ${gh}x$gw patches, ${it.m} rows") }
                    } } } }
            }
        }.also { log("  vision tower ${(System.currentTimeMillis() - t0) / 1000.0}s") }
    }

    // ---------------------------------------------------------------- the prompt with the pictures
    /** ids with -1 for every vision row (the pictures before the prompt, as ComfyUI's template puts them), and the 3 x n MRoPE
     *  positions as qwen2vl_mrope_position_ids: text in order, a picture's rows (start, start + row, start + col), the text after
     *  it continuing from start + its longer side */
    fun idsAndPos(prefix: IntArray, body: IntArray, suffix: IntArray, vis: List<Vis>): Pair<IntArray, IntArray> {
        val ids = ArrayList<Int>(); prefix.forEach { ids.add(it) }
        val spans = ArrayList<IntArray>()            // start, m, mh, mw
        for (v in vis) { ids.add(VIS_START); spans.add(intArrayOf(ids.size, v.m, v.mh, v.mw)); repeat(v.m) { ids.add(-1) }; ids.add(VIS_END) }
        body.forEach { ids.add(it) }; suffix.forEach { ids.add(it) }
        val n = ids.size; val pos = IntArray(3 * n) { it % n }      // no picture: every axis counts the tokens
        var offset = 0; var first = true
        for ((start, m, mh, mw) in spans) {
            if (first) { for (a in 0 until 3) for (i in 0 until start) pos[a * n + i] = i; first = false }
            val end = start + m; val lenMax = maxOf(mh, mw); val next = lenMax + start
            for (a in 0 until 3) for (i in end until n) pos[a * n + i] = next + offset + (i - end)
            for (i in 0 until m) { pos[i + start] = start + offset; pos[n + start + i] = start + offset + i / mw; pos[2 * n + start + i] = start + offset + i % mw }
            offset += lenMax - m
        }
        return ids.toIntArray() to pos
    }

    /** the reference pictures' latent sizes: each keeps its shape, all together about [REF_AREA], sides a multiple of 16 */
    fun refSize(b: Bitmap, count: Int): Pair<Int, Int> {
        val area = REF_AREA.toDouble() / count; val k = Math.sqrt(area / (b.width.toDouble() * b.height))
        fun r(v: Double) = maxOf(64, (Math.round(v / 16) * 16).toInt())
        return r(b.width * k) to r(b.height * k)
    }
}
