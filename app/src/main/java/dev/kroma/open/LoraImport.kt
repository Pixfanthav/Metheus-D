package dev.kroma.open

import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** The LoRAs chosen for a picture, for the engine's exact bake: a file of "<folder>\t<strength>" lines, in the order they go in. */
object LoraSet {
    fun write(f: File, libs: List<Pair<File, Float>>): File {
        val text = libs.joinToString("") { "${it.first.absolutePath}\t${it.second}\n" }
        if (runCatching { f.readText() }.getOrNull() != text) { f.parentFile?.mkdirs(); f.writeText(text) }
        return f
    }
    fun dirs(f: File): List<File> = runCatching { f.readLines().mapNotNull { l -> l.substringBefore('\t').takeIf { it.isNotEmpty() }?.let { File(it) } } }.getOrDefault(emptyList())
    /** what the set is: its lines and when each folder last changed */
    fun tag(f: File): String = runCatching { f.readText() }.getOrDefault("") + dirs(f).joinToString("|") { "${File(it, "info.json").lastModified()}" }
}

/**
 * A Krea 2 LoRA as people share it (one .safetensors) -> the per-Linear fp16 files the generator reads:
 *   <key>.A.f16 [rank,in] and <key>.B.f16 [out,rank], key like blocks.3.attn.wq or txtfusion.layerwise_blocks.0.mlp.up,
 * with alpha/rank folded into B. Done on the phone, so nothing has to be prepared on a PC.
 *
 * Accepts ComfyUI-native keys (diffusion_model.blocks.N.attn.wq.lora_A.weight), diffusers/peft ones
 * (transformer.transformer_blocks.N.attn.to_q.lora_A.weight, with or without ".default") and kohya ones
 * (lora_unet_blocks_3_attn_wq.lora_down.weight). Everything goes in exactly, for the engine to bake (kengine's bake_set):
 * a pair at its own rank (a full-rank one too), a LoKr as its two Kronecker factors (<key>.lokr.f32), a DoRA magnitude
 * (<key>.dora.f32), LoHa via exact Khatri-Rao decomposition, and the text path's RMSNorm scales and projector as small pairs.
 *
 * A safetensors file is an 8-byte little-endian header length, a JSON header (name -> dtype, shape, data_offsets)
 * and the raw tensors; each tensor is read on its own, so a large file never has to fit in memory.
 */
object LoraImport {
    /** [adaln]: Anima's modulation Linears, kept for bundles that compute the modulations on the CPU ([Adaln]); others leave them out. */
    class Result(val pairs: Int, val skipped: Int, val adaln: Int = 0)

    private val ATTN = listOf("to_q" to "wq", "to_k" to "wk", "to_v" to "wv", "to_gate" to "gate", "to_out.0" to "wo")
    private val FF = listOf("ff.up" to "mlp.up", "ff.gate" to "mlp.gate", "ff.down" to "mlp.down")
    // text-path Linears are (in, out). Some merged or extracted LoRAs store these transposed; if any non-square one
    // is, none of the file's text extras is trusted (a square one cannot be told apart).
    private val TEXT_IO = mapOf("txtmlp.1" to (2560 to 6144), "txtmlp.3" to (6144 to 6144), "txtfusion.projector" to (12 to 1))
    private val KOHYA_TEXT = Regex("^lora_(?:unet|transformer)_(txtmlp)_(\\d)$")
    private val KOHYA_PROJ = Regex("^lora_(?:unet|transformer)_txtfusion_(projector)$")
    private val KOHYA = Regex("^lora_(?:unet|transformer)_(?:(txtfusion)_(layerwise_blocks|refiner_blocks)_|)(?:blocks_)?(\\d+)_(attn|mlp)_(\\w+)$")
    private val PREFIX = Regex("^(?:(?:base_model\\.model|model\\.diffusion_model|diffusion_model|transformer|unet|net)\\.)+")
    private fun stripPrefixes(k: String): String = PREFIX.replaceFirst(k, "")
    private fun stripKohya(k: String): String = stripPrefixes(k).removePrefix("lora_unet_").removePrefix("lora_transformer_")
    /** the Linears outside the blocks and the text path, by kohya, diffusers and the checkpoint's own names */
    private val OUTER = mapOf("first" to "first", "img_in" to "first", "last_linear" to "last.linear", "last.linear" to "last.linear",
        "final_layer.linear" to "last.linear", "tmlp_0" to "tmlp.0", "tmlp.0" to "tmlp.0", "time_embed.linear_1" to "tmlp.0",
        "tmlp_2" to "tmlp.2", "tmlp.2" to "tmlp.2", "time_embed.linear_2" to "tmlp.2", "tproj_1" to "tproj.1", "tproj.1" to "tproj.1", "time_mod_proj" to "tproj.1")
    /** their (in, out): the first and last layers (first.onnx / last.onnx) and the timestep path (tpath.bf16) */
    val OUTER_IO = mapOf("first" to (64 to 6144), "last.linear" to (6144 to 64), "tmlp.0" to (256 to 6144), "tmlp.2" to (6144 to 6144), "tproj.1" to (6144 to 36864))
    private val DOWN = Regex("(.*)\\.(lora_A|lora_down|lora\\.down)(?:\\.([^.]+))?\\.weight$")

    /** diffusers / peft / kohya names -> the checkpoint's own (blocks.N.attn.wq, txtfusion.*.mlp.up, ...). */
    fun native(key: String): String {
        val k0 = stripPrefixes(key)
        KOHYA_TEXT.find(k0)?.let { return "txtmlp." + it.groupValues[2] }
        OUTER[k0.removePrefix("lora_unet_").removePrefix("lora_transformer_")]?.let { return it }
        OUTER[k0]?.let { return it }
        if (KOHYA_PROJ.containsMatchIn(k0)) return "txtfusion.projector"
        KOHYA.find(k0)?.let { m ->
            val (tf, grp, n, sub, ln) = m.destructured
            return (if (tf.isNotEmpty()) "txtfusion.$grp.$n" else "blocks.$n") + ".$sub.$ln"
        }
        var k = k0
        k = k.replace("transformer_blocks.", "blocks.").replace("text_fusion.", "txtfusion.")
        k = k.replace("txt_in.linear_1", "txtmlp.1").replace("txt_in.linear_2", "txtmlp.3")
        for ((a, b) in ATTN) if (k.endsWith(".attn.$a")) return k.dropLast(a.length) + b
        for ((a, b) in FF) if (k.endsWith(".$a")) return k.dropLast(a.length) + b
        return k
    }

    /** IEEE float -> half, round to nearest even (what numpy's astype(float16) does). */
    fun half(f: Float): Short {
        val x = java.lang.Float.floatToRawIntBits(f); val sign = (x ushr 16) and 0x8000
        val exp = (x ushr 23) and 0xFF; var man = x and 0x7FFFFF
        if (exp == 255) return (sign or 0x7C00 or (if (man != 0) 0x200 else 0)).toShort()
        val e = exp - 127 + 15
        if (e >= 31) return (sign or 0x7C00).toShort()
        if (e <= 0) {
            if (e < -10) return sign.toShort()
            man = man or 0x800000; val shift = 14 - e
            var h = man ushr shift; val rem = man and ((1 shl shift) - 1); val halfway = 1 shl (shift - 1)
            if (rem > halfway || (rem == halfway && (h and 1) == 1)) h++
            return (sign or h).toShort()
        }
        var h = (e shl 10) or (man ushr 13); val rem = man and 0x1FFF
        if (rem > 0x1000 || (rem == 0x1000 && (h and 1) == 1)) h++          // a carry runs into the exponent, which is right
        return (sign or h).toShort()
    }

    private fun unhalf(h: Short): Float {
        val x = h.toInt() and 0xFFFF; val sign = (x and 0x8000) shl 16; val e = (x ushr 10) and 0x1F; val m = x and 0x3FF
        return when {
            e == 0 -> if (m == 0) java.lang.Float.intBitsToFloat(sign) else (if (sign != 0) -1f else 1f) * m * Math.scalb(1f, -24)
            e == 31 -> java.lang.Float.intBitsToFloat(sign or 0x7F800000 or (m shl 13))
            else -> java.lang.Float.intBitsToFloat(sign or ((e - 15 + 127) shl 23) or (m shl 13))
        }
    }

    /** fp8 bytes to floats, exactly: e4m3fn (bias 7, no inf, 0x7F / 0xFF NaN) or e5m2 (bias 15, IEEE-like). Some LoRAs are
     *  uploaded in fp8 to halve the file; ComfyUI widens them on load, and so does this */
    private fun fp8Lut(e4m3: Boolean) = FloatArray(256) { b ->
        val sg = b shr 7; val e = if (e4m3) (b shr 3) and 15 else (b shr 2) and 31; val m = if (e4m3) b and 7 else b and 3
        val mb = if (e4m3) 3 else 2; val bias = if (e4m3) 7 else 15
        var v = if (e != 0) Math.scalb(1f + m.toFloat() / (1 shl mb), e - bias) else Math.scalb(m.toFloat() / (1 shl mb), 1 - bias)
        if (if (e4m3) (b and 127) == 127 else e == 31) v = if (e4m3 || m != 0) Float.NaN else Float.POSITIVE_INFINITY
        if (sg == 1) -v else v
    }
    private class T(val dtype: String, val shape: IntArray, val a: Long, val b: Long)

    /** The tensors of a safetensors file by name, read one at a time. */
    private class Reader(val raf: RandomAccessFile) {
        val ts = HashMap<String, T>(); private val base0: Long
        var meta: JSONObject? = null                                   // the file's own __metadata__, for [infoOf]
        init {
            val lenB = ByteArray(8); raf.readFully(lenB)
            val n = ByteBuffer.wrap(lenB).order(ByteOrder.LITTLE_ENDIAN).long
            require(n in 2..(100L shl 20)) { "not a safetensors file" }
            val hb = ByteArray(n.toInt()); raf.readFully(hb)
            val hdr = JSONObject(String(hb, Charsets.UTF_8)); base0 = 8 + n
            meta = hdr.optJSONObject("__metadata__")
            for (k in hdr.keys()) {
                if (k == "__metadata__") continue
                val o = hdr.getJSONObject(k); val sh = o.getJSONArray("shape"); val off = o.getJSONArray("data_offsets")
                ts[k] = T(o.getString("dtype"), IntArray(sh.length()) { sh.getInt(it) }, off.getLong(0), off.getLong(1))
            }
        }
        fun read(t: T): FloatArray {
            val bytes = ByteArray((t.b - t.a).toInt()); raf.seek(base0 + t.a); raf.readFully(bytes)
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            return when (t.dtype) {
                "F32" -> FloatArray(bytes.size / 4) { bb.getFloat(it * 4) }
                "F16" -> FloatArray(bytes.size / 2) { unhalf(bb.getShort(it * 2)) }
                "BF16" -> FloatArray(bytes.size / 2) { java.lang.Float.intBitsToFloat((bb.getShort(it * 2).toInt() and 0xFFFF) shl 16) }
                "F64" -> FloatArray(bytes.size / 8) { bb.getDouble(it * 8).toFloat() }
                "F8_E4M3", "F8_E5M2" -> { val lut = fp8Lut(t.dtype == "F8_E4M3"); FloatArray(bytes.size) { lut[bytes[it].toInt() and 0xFF] } }
                else -> error("tensor type ${t.dtype} is not supported")
            }
        }
        /** a tensor straight into an fp16 file, a million values at a time: a full-rank pair (2560 x 6912 floats) is too big to
         *  hold as a FloatArray beside its bytes */
        fun toHalf(t: T, f: File, scale: Float = 1f) {
            val es = when (t.dtype) { "F32" -> 4; "F16", "BF16" -> 2; "F64" -> 8; "F8_E4M3", "F8_E5M2" -> 1; else -> error("tensor type ${t.dtype} is not supported") }
            val lut = if (es == 1) fp8Lut(t.dtype == "F8_E4M3") else null
            val n = (t.b - t.a) / es; val chunk = 1 shl 20
            raf.seek(base0 + t.a)
            f.outputStream().buffered(1 shl 20).use { os ->
                val inb = ByteArray(chunk * es); val ob = ByteBuffer.allocate(chunk * 2).order(ByteOrder.LITTLE_ENDIAN); var done = 0L
                while (done < n) {
                    val c = minOf(chunk.toLong(), n - done).toInt(); raf.readFully(inb, 0, c * es)
                    val bb = ByteBuffer.wrap(inb, 0, c * es).order(ByteOrder.LITTLE_ENDIAN); ob.clear()
                    for (i in 0 until c) {
                        val v = when (es) { 4 -> bb.getFloat(i * 4); 8 -> bb.getDouble(i * 8).toFloat(); 1 -> lut!![inb[i].toInt() and 0xFF]
                            else -> if (t.dtype == "F16") unhalf(bb.getShort(i * 2)) else java.lang.Float.intBitsToFloat((bb.getShort(i * 2).toInt() and 0xFFFF) shl 16) }
                        ob.putShort(half(v * scale))
                    }
                    os.write(ob.array(), 0, c * 2); done += c
                }
            }
        }
        /** what diffusers (peft) writes instead of .alpha tensors: lora_alpha, r, use_rslora, alpha_pattern, under "<component>." names */
        private val peft: Map<String, Any?>? by lazy {
            val o = meta?.optString("lora_adapter_metadata")?.takeIf { it.isNotEmpty() }?.let { runCatching { JSONObject(it) }.getOrNull() } ?: return@lazy null
            val pre = o.keys().asSequence().firstOrNull { it.endsWith("lora_alpha") }?.removeSuffix("lora_alpha") ?: return@lazy null
            mapOf("alpha" to o.optDouble(pre + "lora_alpha", Double.NaN), "rs" to o.optBoolean(pre + "use_rslora", false), "pat" to o.optJSONObject(pre + "alpha_pattern"))
        }
        private val kohyaRs: Boolean by lazy {
            // a JSON object of strings ({"rs_lora": "True", "dropout": ...}): the rs_lora value itself, not any "true" in the text
            val s = meta?.optString("ss_network_args").orEmpty()
            val v = runCatching { JSONObject(s).let { o -> o.keys().asSequence().firstOrNull { it.equals("rs_lora", true) }?.let { o.optString(it) } } }.getOrNull()
                ?: Regex("rs_lora\\s*[=:]\\s*\"?(\\w+)", RegexOption.IGNORE_CASE).find(s)?.groupValues?.get(1)
            v != null && (v.equals("true", true) || v == "1")
        }
        /** alpha / rank for a pair: its own .alpha tensor (kohya, ComfyUI), else the peft metadata's (alpha / sqrt(rank) with
         *  use_rslora: a pix LoRA at r 64, alpha 128 once went in at 1/16 of its strength), else 1 */
        fun scale(base: String, alpha: String?, r: Int): Float {
            alpha?.let { val a = read(ts[it]!!)[0]; return (if (kohyaRs || peft?.get("rs") == true) a / Math.sqrt(r.toDouble()) else a / r.toDouble()).toFloat() }
            val p = peft ?: return 1f
            var a = p["alpha"] as Double
            (p["pat"] as JSONObject?)?.let { pat -> pat.keys().asSequence().firstOrNull { Regex("(.*\\.)?($it)$").matches(base) }?.let { a = pat.getDouble(it) } }
            if (a.isNaN()) return 1f
            return (if (p["rs"] == true) a / Math.sqrt(r.toDouble()) else a / r).toFloat()
        }
        /** base name -> (down, up, alpha) of every plain LoRA pair in the file. */
        fun pairs(): LinkedHashMap<String, Triple<String, String, String?>> {
            val pairs = LinkedHashMap<String, Triple<String, String, String?>>()
            for (k in ts.keys) {
                val m = DOWN.matchEntire(k) ?: continue
                val base = m.groupValues[1]; val kind = m.groupValues[2]; val ad = m.groupValues[3]
                val adSuf = if (ad.isEmpty()) "" else ".$ad"
                val upKind = when (kind) { "lora_A" -> "lora_B"; "lora_down" -> "lora_up"; else -> "lora.up" }
                val up = listOf("$base.$upKind$adSuf.weight", "$base.lora_B$adSuf.weight", "$base.lora_up$adSuf.weight", "$base.lora_B.weight", "$base.lora_up.weight")
                    .firstOrNull { it in ts } ?: continue
                pairs[base] = Triple(k, up, "$base.alpha".takeIf { it in ts })
            }
            return pairs
        }
        /** base names of every 2D LoHa (Hadamard) adapter in the file. */
        fun hadaBases(): List<String> = ts.keys.filter { it.endsWith(".hada_w1_a") }.map { it.removeSuffix(".hada_w1_a") }
        /** base names of every 2D LoKr (Kronecker) adapter in the file. */
        fun lokrBases(): List<String> = ts.keys.filter { it.endsWith(".lokr_w1") || it.endsWith(".lokr_w1_a") }.map { it.substringBeforeLast('.') }.distinct()
    }
    private fun write(f: File, a: FloatArray, scale: Float = 1f) {
        val bb = ByteBuffer.allocate(a.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        if (scale == 1f) for (v in a) bb.putShort(half(v)) else for (v in a) bb.putShort(half(v * scale))
        f.writeBytes(bb.array())
    }

    private fun writeF32(f: File, head: IntArray, vararg parts: FloatArray) {
        val bb = ByteBuffer.allocate(head.size * 4 + parts.sumOf { it.size } * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in head) bb.putInt(v); for (p in parts) for (v in p) bb.putFloat(v)
        f.writeBytes(bb.array())
    }
    /** a DoRA magnitude beside the change of [name]: on the output axis when it has a value per output row (else on the input axis) */
    private fun putDora(rd: Reader, base: String, name: String, out: File, outD: Int): Boolean {
        val t = rd.ts["$base.dora_scale"] ?: return false
        val v = rd.read(t); writeF32(File(out, "$name.dora.f32"), intArrayOf(if (t.shape[0] == outD) 0 else 1, v.size), v); return true
    }
    /** Slice an output-axis DoRA magnitude for a fused Linear split along output rows. */
    private fun putDoraSplitRows(rd: Reader, base: String, names: List<String>, rowCounts: List<Int>, out: File) {
        val t = rd.ts["$base.dora_scale"] ?: return
        val oTot = rowCounts.sum()
        if (t.shape.isEmpty() || t.shape[0] != oTot) return
        val v = rd.read(t); if (v.size != oTot) return
        var r0 = 0
        for (idx in names.indices) {
            val n = rowCounts[idx]
            writeF32(File(out, "${names[idx]}.dora.f32"), intArrayOf(0, n), v.copyOfRange(r0, r0 + n))
            r0 += n
        }
    }
    /** Exact Khatri-Rao decomposition of a 2D LoHa ((w1_a @ w1_b) * (w2_a @ w2_b)) * scale -> (A [R x i], B [o x R], scale), R = r1 * r2.
     *  Returns null if tensors are missing, 4D (hada_t1), shape mismatches (o, i), or R > maxR. */
    private fun readHada(rd: Reader, base: String, o: Int, i: Int, maxR: Int = 512): Triple<FloatArray, FloatArray, Float>? {
        val ts = rd.ts
        if ("$base.hada_t1" in ts || "$base.hada_t2" in ts) return null
        val t1a = ts["$base.hada_w1_a"] ?: return null; val t1b = ts["$base.hada_w1_b"] ?: return null
        val t2a = ts["$base.hada_w2_a"] ?: return null; val t2b = ts["$base.hada_w2_b"] ?: return null
        if (t1a.shape.size != 2 || t1b.shape.size != 2 || t2a.shape.size != 2 || t2b.shape.size != 2) return null
        val r1 = t1a.shape[1]; val r2 = t2a.shape[1]
        if (t1a.shape[0] != o || t1b.shape[0] != r1 || t1b.shape[1] != i || t2a.shape[0] != o || t2b.shape[0] != r2 || t2b.shape[1] != i) return null
        val R = r1 * r2; if (R < 1 || R > maxR) return null
        val a1 = rd.read(t1a); val b1 = rd.read(t1b); val a2 = rd.read(t2a); val b2 = rd.read(t2b)
        val aEff = FloatArray(R * i); val bEff = FloatArray(o * R)
        for (p in 0 until r1) for (q in 0 until r2) {
            val r = p * r2 + q
            for (c in 0 until i) aEff[r * i + c] = b1[p * i + c] * b2[q * i + c]
            for (y in 0 until o) bEff[y * R + r] = a1[y * r1 + p] * a2[y * r2 + q]
        }
        val sc = rd.scale(base, "$base.alpha".takeIf { it in ts }, r1)
        return Triple(aEff, bEff, sc)
    }
    /** a LoKr ([base].lokr_w1 or _w1_a _w1_b, times lokr_w2 or _w2_a _w2_b) as its two factors, alpha / dim in w1, for the
     *  change kron(w1, w2) of an [o] x [i] Linear; false when it is not one or does not fit */
    private fun readLokr(rd: Reader, base: String, o: Int, i: Int): Pair<Triple<FloatArray, Int, Int>, Triple<FloatArray, Int, Int>>? {
        val ts = rd.ts; fun t(n: String) = ts["$base.$n"]
        var dim: Int? = null
        fun mat(full: String): Triple<FloatArray, Int, Int>? {
            t(full)?.let { if (it.shape.size == 2) return Triple(rd.read(it), it.shape[0], it.shape[1]) }
            val a = t(full + "_a") ?: return null; val b = t(full + "_b") ?: return null
            if (a.shape.size != 2 || b.shape.size != 2 || a.shape[1] != b.shape[0]) return null
            dim = b.shape[0]
            val av = rd.read(a); val bv = rd.read(b); val m = a.shape[0]; val r = a.shape[1]; val n = b.shape[1]; val c = FloatArray(m * n)
            for (y in 0 until m) for (k in 0 until r) { val f = av[y * r + k]; if (f != 0f) for (x in 0 until n) c[y * n + x] += f * bv[k * n + x] }
            return Triple(c, m, n)
        }
        val w1 = mat("lokr_w1") ?: return null; val w2 = mat("lokr_w2") ?: return null
        if (w1.second * w2.second != o || w1.third * w2.third != i) return null
        val s = t("alpha")?.let { al -> dim?.let { rd.read(al)[0] / it } } ?: 1f
        return Triple(FloatArray(w1.first.size) { w1.first[it] * s }, w1.second, w1.third) to w2
    }
    private fun putLokr(rd: Reader, base: String, name: String, out: File, o: Int, i: Int): Boolean {
        val (w1, w2) = readLokr(rd, base, o, i) ?: return false
        writeF32(File(out, "$name.lokr.f32"), intArrayOf(w1.second, w1.third, w2.second, w2.third), w1.first, w2.first)
        return true
    }
    /** Split a fused LoKr along output rows into parts of sizes [rowCounts] (each must be a multiple of w2.rows), writing one .lokr.f32 per part. */
    private fun putLokrSplitRows(rd: Reader, base: String, names: List<String>, rowCounts: List<Int>, out: File, i: Int): Int {
        val oTot = rowCounts.sum()
        val (w1, w2) = readLokr(rd, base, oTot, i) ?: return 0
        if (rowCounts.any { it % w2.second != 0 }) return 0
        var r0 = 0; var cnt = 0
        for (idx in names.indices) {
            val fo = rowCounts[idx] / w2.second
            val sub = w1.first.copyOfRange(r0 * w1.third, (r0 + fo) * w1.third)
            writeF32(File(out, "${names[idx]}.lokr.f32"), intArrayOf(fo, w1.third, w2.second, w2.third), sub, w2.first)
            r0 += fo; cnt++
        }
        return cnt
    }
    /** Split a fused LoKr along input columns into parts of sizes [colCounts] (each must be a multiple of w2.cols), writing one .lokr.f32 per part. */
    private fun putLokrSplitCols(rd: Reader, base: String, names: List<String>, colCounts: List<Int>, out: File, o: Int): Int {
        val iTot = colCounts.sum()
        val (w1, w2) = readLokr(rd, base, o, iTot) ?: return 0
        if (colCounts.any { it % w2.third != 0 }) return 0
        var c0 = 0; var cnt = 0
        for (idx in names.indices) {
            val fi = colCounts[idx] / w2.third
            val sub = FloatArray(w1.second * fi)
            for (y in 0 until w1.second) System.arraycopy(w1.first, y * w1.third + c0, sub, y * fi, fi)
            writeF32(File(out, "${names[idx]}.lokr.f32"), intArrayOf(w1.second, fi, w2.second, w2.third), sub, w2.first)
            c0 += fi; cnt++
        }
        return cnt
    }
    /** Diagnostic summary of a safetensors LoRA file for error logs (never throws). */
    fun diagnose(src: File, target: String? = null): String = runCatching {
        RandomAccessFile(src, "r").use { raf ->
            val rd = Reader(raf); val ts = rd.ts
            val kinds = ArrayList<String>()
            if (ts.keys.any { ".lora_down" in it }) kinds.add("lora_down")
            if (ts.keys.any { ".lora_A" in it }) kinds.add("lora_A")
            if (ts.keys.any { ".lokr_" in it }) kinds.add("lokr")
            if (ts.keys.any { ".hada_" in it }) kinds.add("hada")
            if (ts.keys.any { ".dora_scale" in it }) kinds.add("dora")
            if (ts.keys.any { it.endsWith(".diff") }) kinds.add("diff")
            val sample = ts.entries.take(3).joinToString(", ") { (k, t) -> "$k(${t.dtype}${t.shape.contentToString()})" }
            // the layers' own names, up to 6 different ones: the first tensors are mostly one layer's down / up / alpha, which
            // shows a single name, and an unknown layout is told by how its layers are named
            val layers = ts.keys.map { it.substringBefore(".lora").substringBefore(".lokr_").substringBefore(".hada_").substringBefore(".alpha").substringBefore(".dora_scale") }
                .distinct().take(6).joinToString(", ")
            "detected=${runCatching { detect(src) }.getOrNull()} target=$target tensors=${ts.size} kinds=$kinds sample=[$sample] layers=[$layers]"
        }
    }.getOrElse { "diag_err=${it.message}" }

    /** the text path's (in, out) by name: txtfusion's blocks, the projector and txtmlp; an RMSNorm scale as a (1, n) Linear */
    fun textIO(key: String): Pair<Int, Int>? = when {
        key.endsWith("qnorm.scale") || key.endsWith("knorm.scale") -> 1 to 128
        key.endsWith("prenorm.scale") || key.endsWith("postnorm.scale") || key == "txtmlp.0.scale" -> 1 to 2560
        !key.startsWith("txtfusion.") -> TEXT_IO[key]
        key.endsWith("mlp.down") -> 6912 to 2560
        key.endsWith("mlp.gate") || key.endsWith("mlp.up") -> 2560 to 6912
        key.endsWith(".attn.wq") || key.endsWith(".attn.wk") || key.endsWith(".attn.wv") || key.endsWith(".attn.gate") || key.endsWith(".attn.wo") -> 2560 to 2560
        else -> TEXT_IO[key]
    }
    /** a folder (or a set of them) changes the text path in a way txt2.onnx's LoRA inputs cannot carry, or only at a large cost:
     *  a LoKr, a DoRA magnitude, an RMSNorm scale or a rank above 256 -- so the text path is baked instead */
    fun textNeedsBake(dirs: List<File>): Boolean = dirs.any { d ->
        (d.listFiles { f -> f.name.startsWith("txtfusion.") || f.name.startsWith("txtmlp.") } ?: emptyArray()).any { f ->
            f.name.endsWith(".lokr.f32") || f.name.endsWith(".dora.f32") || f.name.endsWith(".scale.A.f16") ||
                (f.name.endsWith(".A.f16") && textIO(f.name.removeSuffix(".A.f16"))?.let { f.length() / 2 / it.first > 256 } == true) } }
    /** a change to the timestep path (computed on the CPU from tpath.bf16 instead of the step tables) */
    fun hasTime(dirs: List<File>): Boolean = dirs.any { d -> d.list { _, n -> n.startsWith("tmlp.") || n.startsWith("tproj.") }?.isNotEmpty() == true }
    /** a change to first.onnx / last.onnx */
    fun hasOuter(dirs: List<File>, prefix: String): Boolean = dirs.any { d -> d.list { _, n -> n.startsWith(prefix) }?.isNotEmpty() == true }
    /** any change to Krea's 28 blocks (else there is nothing to bake into them) */
    fun hasBlocks(dirs: List<File>): Boolean = dirs.any { d -> d.list { _, n -> n.startsWith("blocks.") || n.startsWith("layers.") || n.startsWith("kb.") }?.isNotEmpty() == true }   // layers.: MOSS-Image

    /** The Linears of a Krea 2 block that take an adapter, with (in, out). */
    val KREA_IO = mapOf("attn.wq" to (6144 to 6144), "attn.wk" to (6144 to 1536), "attn.wv" to (6144 to 1536), "attn.gate" to (6144 to 6144), "attn.wo" to (6144 to 6144),
        "mlp.gate" to (6144 to 16384), "mlp.up" to (6144 to 16384), "mlp.down" to (16384 to 6144))

    /**
     * What a trainer wrote into the file, for the app's info sheet: a title, the rank and alpha, the trigger words (the most
     * common tags of ss_tag_frequency), who trained it and when. Everything is optional: plenty of files carry nothing.
     */
    fun infoOf(src: File): JSONObject = RandomAccessFile(src, "r").use { raf ->
        val o = JSONObject(); val m = Reader(raf).meta ?: return@use o
        fun str(vararg k: String) = k.firstNotNullOfOrNull { kk -> m.optString(kk).takeIf { v -> v.isNotEmpty() } }
        str("ss_output_name", "modelspec.title", "name")?.let { o.put("title", it) }
        str("ss_network_dim")?.toIntOrNull()?.let { o.put("rank", it) }
        str("ss_network_alpha")?.toFloatOrNull()?.let { o.put("alpha", it) }
        str("ss_base_model_version", "modelspec.architecture")?.let { o.put("base", it) }
        str("modelspec.date", "ss_training_finished_at")?.let { o.put("date", it.take(10)) }
        runCatching { JSONObject(m.optString("software")).optString("name") }.getOrNull()?.takeIf { it.isNotEmpty() }?.let { o.put("by", it) }
        runCatching { o.put("steps", JSONObject(m.optString("training_info")).optInt("step")) }
        // ss_tag_frequency: {folder: {tag: count}} -- the most used tags are what the LoRA answers to
        runCatching {
            val tf = JSONObject(m.optString("ss_tag_frequency")); val all = HashMap<String, Int>()
            for (f in tf.keys()) { val g = tf.getJSONObject(f); for (t in g.keys()) all[t] = (all[t] ?: 0) + g.getInt(t) }
            val top = all.entries.sortedByDescending { it.value }.map { it.key.take(40) }.filter { it.isNotBlank() }.take(8)
            if (top.isNotEmpty()) o.put("triggers", org.json.JSONArray(top))
        }
        o
    }

    /** the largest rank among a converted folder's pairs (A [rank x in]) */
    fun rankOf(dir: File, anima: Boolean): Int =
        (dir.listFiles { f -> f.name.endsWith(".A.f16") } ?: emptyArray()).maxOfOrNull { f ->
            val n = f.name.removeSuffix(".A.f16"); val inD = inDim(n, anima) ?: return@maxOfOrNull 0
            (f.length() / 2 / inD).toInt() } ?: 0

    /**
     * Which model a LoRA file is for, from its tensor names and sizes: "sdxl", "klein", "klein9", "moss", "anima", "krea", or null.
     * The app converts a picked file for the model it is made for, whichever model the main screen happens to show.
     */
    fun detect(src: File): String? = RandomAccessFile(src, "r").use { raf ->
        val rd = Reader(raf); val ts = rd.ts
        val bases = ts.keys.map { it.replace(Regex("\\.(lora_(?:A|B|down|up)(?:\\.[^.]+)?\\.weight|lora\\.(?:down|up)(?:\\.[^.]+)?\\.weight|lokr_\\w+|hada_\\w+|dora_scale|alpha)$"), "") }.toSet()
        // SDXL (kohya's SGM keys, diffusers/PEFT down_blocks/mid_block/up_blocks with transformer_blocks)
        if (bases.any { SDXL_KEY.containsMatchIn(stripPrefixes(it)) }) return@use "sdxl"
        var anima = 0; var krea = 0; var moss = 0; var klein = 0
        val kb = ArrayList<String>()
        for (b in bases) {
            val kc = kleinCanon(b)
            if (KLEIN_KEY.matches(kc) && KLEIN_ONLY.containsMatchIn(kc)) { klein++; kb.add(b); continue }
            if (MOSS_KEY.matches(stripKohya(b))) { moss++; continue }
            if (animaSlot(b) != null) { anima++; continue }
            // a file may touch only the text path (txtfusion.*), which has the same Linear names as a block
            val k = native(b); if ((k.startsWith("blocks.") || k.startsWith("txtfusion.")) && k.split(".").takeLast(2).joinToString(".") in KREA_IO) krea++
        }
        // FLUX.2 Klein 4B (width 3072) or 9B (4096): a 9B LoRA used to go to lora/klein, where the 9B never looks. No 4B
        // Linear has a side of 4096 (3072, 9216, 12288, 7680), every 9B block Linear has one (for LoKr check w1 * w2 product too)
        fun has4096(b: String): Boolean {
            if (ts.entries.any { (n, t) -> n.startsWith("$b.") && t.shape.contains(4096) }) return true
            val w1r = ts["$b.lokr_w1"]?.shape?.getOrNull(0) ?: ts["$b.lokr_w1_a"]?.shape?.getOrNull(0) ?: 0
            val w2r = ts["$b.lokr_w2"]?.shape?.getOrNull(0) ?: ts["$b.lokr_w2_a"]?.shape?.getOrNull(0) ?: 0
            val w1c = ts["$b.lokr_w1"]?.shape?.getOrNull(1) ?: ts["$b.lokr_w1_b"]?.shape?.getOrNull(1) ?: 0
            val w2c = ts["$b.lokr_w2"]?.shape?.getOrNull(1) ?: ts["$b.lokr_w2_b"]?.shape?.getOrNull(1) ?: 0
            return w1r * w2r == 4096 || w1c * w2c == 4096
        }
        val k9 = klein > 0 && kb.any { has4096(it) }
        when { k9 -> "klein9"; klein > 0 -> "klein"; moss > 0 && moss >= anima && moss >= krea -> "moss"; anima > 0 && anima >= krea -> "anima"; krea > 0 -> "krea"; else -> null }
    }

    // other models' LoRAs, recognised only to be turned away (detect)
    private val SDXL_KEY = Regex("^(lora_unet_|unet\\.|base_model\\.model\\.)?(input_blocks|middle_block|output_blocks|down_blocks|mid_block|up_blocks)[._].*transformer_blocks")
    // ---------------------------------------------------------------- FLUX.2 Klein
    /** names only FLUX.2 Klein has: its fused / added projections and its own block names (a diffusers Krea LoRA shares "transformer_blocks.N.attn.to_q") */
    private val KLEIN_ONLY = Regex("to_qkv_mlp_proj|linear1|linear2|ff[.]linear_in|ff[.]linear_out|ff_context|add_[qkv]_proj|to_add_out|img_attn|txt_attn|img_mlp|txt_mlp|^single_|^double_blocks|single_transformer_blocks|(^|[.])single_blocks")
    private val KLEIN_KEY = Regex("^((?:transformer_blocks|single_transformer_blocks|double_blocks|single_blocks)[.]([0-9]+)[.]([a-z_0-9.]+))$")
    private val KLEIN_KOHYA_BLK = Regex("^(single_transformer_blocks|transformer_blocks|double_blocks|single_blocks)_(\\d+)_(.+)$")
    private val KLEIN_KOHYA_TAIL = mapOf(
        "img_attn_qkv" to "img_attn.qkv", "img_attn_proj" to "img_attn.proj",
        "txt_attn_qkv" to "txt_attn.qkv", "txt_attn_proj" to "txt_attn.proj",
        "img_mlp_0" to "img_mlp.0", "img_mlp_2" to "img_mlp.2",
        "txt_mlp_0" to "txt_mlp.0", "txt_mlp_2" to "txt_mlp.2",
        "linear1" to "linear1", "linear2" to "linear2",
        "attn_to_q" to "attn.to_q", "attn_to_k" to "attn.to_k", "attn_to_v" to "attn.to_v", "attn_to_out_0" to "attn.to_out.0",
        "attn_add_q_proj" to "attn.add_q_proj", "attn_add_k_proj" to "attn.add_k_proj", "attn_add_v_proj" to "attn.add_v_proj", "attn_to_add_out" to "attn.to_add_out",
        "ff_linear_in" to "ff.linear_in", "ff_linear_out" to "ff.linear_out",
        "ff_context_linear_in" to "ff_context.linear_in", "ff_context_linear_out" to "ff_context.linear_out",
        "attn_to_qkv_mlp_proj" to "attn.to_qkv_mlp_proj", "attn_to_out" to "attn.to_out"
    )
    private val KLEIN_OUTER = mapOf(
        "x_embedder" to "x_embedder", "img_in" to "x_embedder",
        "context_embedder" to "context_embedder", "txt_in" to "context_embedder",
        "time_guidance_embed.timestep_embedder.linear_1" to "time_guidance_embed.timestep_embedder.linear_1",
        "time_guidance_embed_timestep_embedder_linear_1" to "time_guidance_embed.timestep_embedder.linear_1",
        "time_in.in_layer" to "time_guidance_embed.timestep_embedder.linear_1", "time_in_in_layer" to "time_guidance_embed.timestep_embedder.linear_1",
        "time_guidance_embed.timestep_embedder.linear_2" to "time_guidance_embed.timestep_embedder.linear_2",
        "time_guidance_embed_timestep_embedder_linear_2" to "time_guidance_embed.timestep_embedder.linear_2",
        "time_in.out_layer" to "time_guidance_embed.timestep_embedder.linear_2", "time_in_out_layer" to "time_guidance_embed.timestep_embedder.linear_2",
        "double_stream_modulation_img.linear" to "double_stream_modulation_img.linear", "double_stream_modulation_img_linear" to "double_stream_modulation_img.linear",
        "double_stream_modulation_img.lin" to "double_stream_modulation_img.linear", "double_stream_modulation_img_lin" to "double_stream_modulation_img.linear",
        "double_stream_modulation_txt.linear" to "double_stream_modulation_txt.linear", "double_stream_modulation_txt_linear" to "double_stream_modulation_txt.linear",
        "double_stream_modulation_txt.lin" to "double_stream_modulation_txt.linear", "double_stream_modulation_txt_lin" to "double_stream_modulation_txt.linear",
        "single_stream_modulation.linear" to "single_stream_modulation.linear", "single_stream_modulation_linear" to "single_stream_modulation.linear",
        "single_stream_modulation.lin" to "single_stream_modulation.linear", "single_stream_modulation_lin" to "single_stream_modulation.linear",
        "norm_out.linear" to "norm_out.linear", "norm_out_linear" to "norm_out.linear",
        "proj_out" to "proj_out", "final_layer.linear" to "proj_out", "final_layer_linear" to "proj_out"
    )
    private fun kleinCanon(base: String): String {
        val s = stripKohya(base)
        if ('.' in s) return s
        KLEIN_KOHYA_BLK.matchEntire(s)?.let { m ->
            val tail = KLEIN_KOHYA_TAIL[m.groupValues[3]] ?: m.groupValues[3]
            return "${m.groupValues[1]}.${m.groupValues[2]}.$tail"
        }
        return s
    }
    /** plain pairs, LoKr, LoHa and DoRA under the names the engine reads: kb.d<i>.<0 text, 1 image>.<q k v o g u d>, kb.s<i>.<...>; the fused Linears cut by rows or columns */
    fun convertKlein(src: File, out: File): Result = RandomAccessFile(src, "r").use { raf ->
        val rd = Reader(raf); val ts = rd.ts; out.mkdirs(); var done = 0; var skipped = 0
        // the width from the file's own fused Linears (4B 3072, 9B 4096); without them, from any side of 4096 or LoKr w1*w2 product
        val lokr4096 = rd.lokrBases().any { b ->
            val w1r = ts["$b.lokr_w1"]?.shape?.getOrNull(0) ?: ts["$b.lokr_w1_a"]?.shape?.getOrNull(0) ?: 0
            val w2r = ts["$b.lokr_w2"]?.shape?.getOrNull(0) ?: ts["$b.lokr_w2_a"]?.shape?.getOrNull(0) ?: 0
            val w1c = ts["$b.lokr_w1"]?.shape?.getOrNull(1) ?: ts["$b.lokr_w1_b"]?.shape?.getOrNull(1) ?: 0
            val w2c = ts["$b.lokr_w2"]?.shape?.getOrNull(1) ?: ts["$b.lokr_w2_b"]?.shape?.getOrNull(1) ?: 0
            w1r * w2r == 4096 || w1c * w2c == 4096
        }
        val D = rd.pairs().entries.firstOrNull { val c = kleinCanon(it.key); c.endsWith("to_qkv_mlp_proj") || c.endsWith("linear1") || c.endsWith("attn.to_q") || c.endsWith("attn.qkv") }
            ?.let { ts[it.value.first]!!.shape.getOrNull(1) }
            ?: if (lokr4096 || ts.values.any { it.shape.contains(4096) }) 4096 else 3072
        val F = 3 * D
        fun put(n: String, a: FloatArray, b: FloatArray, sc: Float) { write(File(out, "$n.A.f16"), a); write(File(out, "$n.B.f16"), b, sc); done++ }
        fun expectedShape(single: Boolean, l: String): Pair<Int, Int>? = when {
            single && (l == "attn.to_qkv_mlp_proj" || l == "linear1") -> D to (3 * D + 2 * F)
            single && (l == "attn.to_out" || l == "linear2") -> (D + F) to D
            !single && (l == "img_attn.qkv" || l == "txt_attn.qkv") -> D to (3 * D)
            !single && (l == "ff.linear_in" || l == "ff_context.linear_in" || l == "img_mlp.0" || l == "txt_mlp.0") -> D to (2 * F)
            !single && (l == "ff.linear_out" || l == "ff_context.linear_out" || l == "img_mlp.2" || l == "txt_mlp.2") -> F to D
            !single && l in setOf("attn.to_q", "attn.add_q_proj", "attn.to_k", "attn.add_k_proj", "attn.to_v", "attn.add_v_proj", "attn.to_out.0", "attn.to_add_out", "img_attn.proj", "txt_attn.proj") -> D to D
            else -> null
        }
        fun emitAB(b0: String, single: Boolean, i: String, l: String, K: Int, N: Int, r: Int, a: FloatArray, b: FloatArray, sc: Float): Boolean {
            fun rows(n0: Int, n: Int) = b.copyOfRange(n0 * r, (n0 + n) * r)
            fun colsA(c0: Int, n: Int) = FloatArray(r * n) { a[(it / n) * K + c0 + it % n] }
            val pre = if (single) "kb.s$i" else "kb.d$i"
            when {
                single && (l == "attn.to_qkv_mlp_proj" || l == "linear1") && N == 3 * D + 2 * F -> {
                    val nms = listOf("$pre.q", "$pre.k", "$pre.v", "$pre.g", "$pre.u"); val sz = listOf(D, D, D, F, F)
                    put(nms[0], a, rows(0, D), sc); put(nms[1], a, rows(D, D), sc); put(nms[2], a, rows(2 * D, D), sc); put(nms[3], a, rows(3 * D, F), sc); put(nms[4], a, rows(3 * D + F, F), sc)
                    putDoraSplitRows(rd, b0, nms, sz, out); return true
                }
                single && (l == "attn.to_out" || l == "linear2") && K == D + F -> {
                    put("$pre.o", colsA(0, D), b, sc); put("$pre.d", colsA(D, F), b, sc)
                    putDora(rd, b0, "$pre.o", out, D); putDora(rd, b0, "$pre.d", out, D); return true
                }
                !single -> {
                    val s = if (l.startsWith("txt") || l.startsWith("ff_context") || "add" in l) 0 else 1; val ps = "$pre.$s"
                    when (l) {
                        "img_attn.qkv", "txt_attn.qkv" -> {
                            val nms = listOf("$ps.q", "$ps.k", "$ps.v")
                            put(nms[0], a, rows(0, D), sc); put(nms[1], a, rows(D, D), sc); put(nms[2], a, rows(2 * D, D), sc)
                            putDoraSplitRows(rd, b0, nms, listOf(D, D, D), out); return true
                        }
                        "attn.to_q", "attn.add_q_proj" -> { put("$ps.q", a, b, sc); putDora(rd, b0, "$ps.q", out, N); return true }
                        "attn.to_k", "attn.add_k_proj" -> { put("$ps.k", a, b, sc); putDora(rd, b0, "$ps.k", out, N); return true }
                        "attn.to_v", "attn.add_v_proj" -> { put("$ps.v", a, b, sc); putDora(rd, b0, "$ps.v", out, N); return true }
                        "attn.to_out.0", "attn.to_add_out", "img_attn.proj", "txt_attn.proj" -> { put("$ps.o", a, b, sc); putDora(rd, b0, "$ps.o", out, N); return true }
                        "ff.linear_in", "ff_context.linear_in", "img_mlp.0", "txt_mlp.0" -> {
                            val nms = listOf("$ps.g", "$ps.u")
                            put(nms[0], a, rows(0, F), sc); put(nms[1], a, rows(F, F), sc)
                            putDoraSplitRows(rd, b0, nms, listOf(F, F), out); return true
                        }
                        "ff.linear_out", "ff_context.linear_out", "img_mlp.2", "txt_mlp.2" -> { put("$ps.d", a, b, sc); putDora(rd, b0, "$ps.d", out, N); return true }
                        else -> return false
                    }
                }
                else -> return false
            }
        }
        // plain pairs
        for ((b0, p) in rd.pairs()) {
            KLEIN_OUTER[stripKohya(b0)]?.let { n ->
                val ta = ts[p.first]!!; val tb = ts[p.second]!!
                if (ta.shape.size != 2 || tb.shape.size != 2 || ta.shape[0] != tb.shape[1] || ta.shape[0] == 0) { skipped++; return@let true }
                put("outer.$n", rd.read(ta), rd.read(tb), rd.scale(b0, p.third, ta.shape[0])); return@let true } ?.let { continue }
            val m = KLEIN_KEY.matchEntire(kleinCanon(b0)) ?: run { skipped++; null } ?: continue
            val single = m.groupValues[1].startsWith("single"); val i = m.groupValues[2]; val l = m.groupValues[3]
            val ta = ts[p.first]!!; val tb = ts[p.second]!!
            if (ta.shape.size != 2 || tb.shape.size != 2 || ta.shape[0] != tb.shape[1] || ta.shape[0] == 0) { skipped++; continue }
            val exp = expectedShape(single, l)
            if (exp == null || ta.shape[1] != exp.first || tb.shape[0] != exp.second) { skipped++; continue }
            val r = ta.shape[0]
            if (!emitAB(b0, single, i, l, exp.first, exp.second, r, rd.read(ta), rd.read(tb), rd.scale(b0, p.third, r))) skipped++
        }
        // LoHa (exact Khatri-Rao)
        for (b0 in rd.hadaBases()) {
            val m = KLEIN_KEY.matchEntire(kleinCanon(b0)) ?: run { skipped++; null } ?: continue
            val single = m.groupValues[1].startsWith("single"); val i = m.groupValues[2]; val l = m.groupValues[3]
            val exp = expectedShape(single, l) ?: run { skipped++; null } ?: continue
            val hd = readHada(rd, b0, exp.second, exp.first) ?: run { skipped++; null } ?: continue
            val r = hd.first.size / exp.first
            if (!emitAB(b0, single, i, l, exp.first, exp.second, r, hd.first, hd.second, hd.third)) skipped++
        }
        // LoKr (Kronecker factors, splitting fused projections along rows or columns)
        for (b0 in rd.lokrBases()) {
            val m = KLEIN_KEY.matchEntire(kleinCanon(b0)) ?: run { skipped++; null } ?: continue
            val single = m.groupValues[1].startsWith("single"); val i = m.groupValues[2]; val l = m.groupValues[3]
            val exp = expectedShape(single, l) ?: run { skipped++; null } ?: continue
            val pre = if (single) "kb.s$i" else "kb.d$i"
            val added = when {
                single && (l == "attn.to_qkv_mlp_proj" || l == "linear1") -> {
                    val nms = listOf("$pre.q", "$pre.k", "$pre.v", "$pre.g", "$pre.u"); val sz = listOf(D, D, D, F, F)
                    putLokrSplitRows(rd, b0, nms, sz, out, D).also { if (it > 0) putDoraSplitRows(rd, b0, nms, sz, out) }
                }
                single && (l == "attn.to_out" || l == "linear2") -> {
                    putLokrSplitCols(rd, b0, listOf("$pre.o", "$pre.d"), listOf(D, F), out, D).also { if (it > 0) { putDora(rd, b0, "$pre.o", out, D); putDora(rd, b0, "$pre.d", out, D) } }
                }
                !single -> {
                    val s = if (l.startsWith("txt") || l.startsWith("ff_context") || "add" in l) 0 else 1; val ps = "$pre.$s"
                    when (l) {
                        "img_attn.qkv", "txt_attn.qkv" -> {
                            val nms = listOf("$ps.q", "$ps.k", "$ps.v")
                            putLokrSplitRows(rd, b0, nms, listOf(D, D, D), out, D).also { if (it > 0) putDoraSplitRows(rd, b0, nms, listOf(D, D, D), out) }
                        }
                        "ff.linear_in", "ff_context.linear_in", "img_mlp.0", "txt_mlp.0" -> {
                            val nms = listOf("$ps.g", "$ps.u")
                            putLokrSplitRows(rd, b0, nms, listOf(F, F), out, D).also { if (it > 0) putDoraSplitRows(rd, b0, nms, listOf(F, F), out) }
                        }
                        else -> {
                            val nm = when (l) {
                                "attn.to_q", "attn.add_q_proj" -> "$ps.q"; "attn.to_k", "attn.add_k_proj" -> "$ps.k"; "attn.to_v", "attn.add_v_proj" -> "$ps.v"
                                "attn.to_out.0", "attn.to_add_out", "img_attn.proj", "txt_attn.proj" -> "$ps.o"
                                "ff.linear_out", "ff_context.linear_out", "img_mlp.2", "txt_mlp.2" -> "$ps.d"
                                else -> null
                            }
                            if (nm != null && putLokr(rd, b0, nm, out, exp.second, exp.first)) { putDora(rd, b0, nm, out, exp.second); 1 } else 0
                        }
                    }
                }
                else -> 0
            }
            if (added > 0) done += added else skipped++
        }
        if (done == 0) { out.deleteRecursively(); error(UNSUPPORTED) }
        File(out, "info.json").writeText(infoOf(src).put("source", src.name).put("pairs", done).put("skipped", skipped).toString())
        Result(done, skipped)
    }

    private val MOSS_KEY = Regex("^(?:diffusion_model[.]|transformer[.])?layers[.]([0-9]+)[.]proj[.](q|k|v|qkv|o|ffn_gate|ffn_up|ffn_down|ffn_up_gate)$")

    // ---------------------------------------------------------------- Anima
    /** The ten Linears of an Anima block that take an adapter, by the generator's slot key, and their (in, out). */
    val ANIMA = linkedMapOf("self_attn.q_proj" to "sa_q", "self_attn.k_proj" to "sa_k", "self_attn.v_proj" to "sa_v", "self_attn.output_proj" to "sa_o",
        "cross_attn.q_proj" to "ca_q", "cross_attn.k_proj" to "ca_k", "cross_attn.v_proj" to "ca_v", "cross_attn.output_proj" to "ca_o",
        "mlp.layer1" to "mlp1", "mlp.layer2" to "mlp2")
    private val ANIMA_DIFF = mapOf(
        "attn1.to.q" to "sa_q", "attn1.to.k" to "sa_k", "attn1.to.v" to "sa_v", "attn1.to.out.0" to "sa_o",
        "attn2.to.q" to "ca_q", "attn2.to.k" to "ca_k", "attn2.to.v" to "ca_v", "attn2.to.out.0" to "ca_o",
        "ff.net.0.proj" to "mlp1", "ff.net.0" to "mlp1", "ff.net.2" to "mlp2"
    )
    val ANIMA_IO = mapOf("sa_q" to (2048 to 2048), "sa_k" to (2048 to 2048), "sa_v" to (2048 to 2048), "sa_o" to (2048 to 2048), "ca_q" to (2048 to 2048),
        "ca_k" to (1024 to 2048), "ca_v" to (1024 to 2048), "ca_o" to (2048 to 2048), "mlp1" to (2048 to 8192), "mlp2" to (8192 to 2048))
    const val ANIMA_RANK = 64
    /** a Krea 2 block matrix's in-dimension, by the name [convert] writes */
    val KREA_IN = mapOf("attn.wq" to 6144, "attn.wk" to 6144, "attn.wv" to 6144, "attn.gate" to 6144, "attn.wo" to 6144,
        "mlp.gate" to 6144, "mlp.up" to 6144, "mlp.down" to 16384)
    /** the in-dimension of a converted matrix by its file name without .A.f16: Anima "b<i>_<key>", Krea "blocks.<i>.<mat>" */
    private fun inDim(name: String, anima: Boolean) = when {
        name.startsWith("adaln_") -> if (name.endsWith(".1")) 2048 else if (name.endsWith(".2")) ADALN_MID else null   // [Adaln]
        anima -> ANIMA_IO[name.substringAfter('_')]?.first
        name.startsWith("txtfusion.") || name.startsWith("txtmlp.") -> textIO(name)?.first
        else -> KREA_IN[name.substringAfter("blocks.").substringAfter('.')]
    }
    private fun readF16(f: File): FloatArray {
        val b = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        return FloatArray(b.limit()) { unhalf(b.get(it)) }
    }

    /**
     * Several converted LoRAs as one folder, by putting their ranks side by side: A is the A's stacked ([r1 + r2, in]) and B the
     * B's with each one's strength folded in ([out, r1 + r2]), so a run with the one folder makes exactly the sum of the changes.
     * Anima's 64 slots cap the total (the ones that do not fit are left out, latest first); a Krea bake takes any rank.
     * Cached by [out]/tag.txt. Returns the number of matrices written, 0 when nothing matched.
     */
    fun mergeLoras(libs: List<Pair<File, Float>>, out: File, anima: Boolean, maxRank: Int): Int {
        val tag = libs.joinToString("|") { "${it.first.name}:${it.second}:${File(it.first, "info.json").lastModified()}" } + "|$maxRank"
        if (runCatching { File(out, "tag.txt").readText() }.getOrNull() == tag) return -1
        out.deleteRecursively(); out.mkdirs()
        val names = libs.flatMap { (d, _) -> (d.listFiles { f -> f.name.endsWith(".A.f16") } ?: emptyArray()).map { it.name.removeSuffix(".A.f16") } }.distinct()
        var written = 0
        for (n in names) {
            val inD = inDim(n, anima) ?: continue
            val cap = if (n.startsWith("adaln_")) Int.MAX_VALUE else maxRank   // the modulation Linears are not the generator's 64 slots
            val parts = ArrayList<Triple<FloatArray, FloatArray, Float>>(); var outD = 0; var total = 0
            for ((d, s) in libs) {
                val fa = File(d, "$n.A.f16"); val fb = File(d, "$n.B.f16")
                if (!fa.isFile || !fb.isFile) continue
                val r = (fa.length() / 2 / inD).toInt()
                if (r < 1 || fa.length() != r.toLong() * inD * 2 || fb.length() % (r * 2L) != 0L) continue
                val o = (fb.length() / 2 / r).toInt()
                if (outD == 0) outD = o else if (o != outD) continue
                if (total + r > cap) continue                          // no room left: this one is left out of this matrix
                parts.add(Triple(readF16(fa), readF16(fb), s)); total += r
            }
            if (parts.isEmpty() || outD == 0 || total == 0) continue
            val a = FloatArray(total * inD); val b = FloatArray(outD * total)
            var off = 0
            for ((pa, pb, s) in parts) {
                val r = pa.size / inD
                System.arraycopy(pa, 0, a, off * inD, r * inD)
                for (y in 0 until outD) for (k in 0 until r) b[y * total + off + k] = pb[y * r + k] * s
                off += r
            }
            write(File(out, "$n.A.f16"), a); write(File(out, "$n.B.f16"), b)
            written++
        }
        // the modulation Linears are merged like the rest above, so their strengths are already folded into B
        if (out.list { _, nm -> nm.startsWith("adaln_") }?.isNotEmpty() == true) File(out, "adaln_strength.txt").writeText("1.0\n")
        File(out, "info.json").writeText("{\"merged\": ${libs.size}}")
        File(out, "tag.txt").writeText(tag)
        return written
    }
    const val UNSUPPORTED = "unsupported LoRA format"
    private val ANIMA_ADALN = Regex("^(?:transformer_)?blocks[._](\\d+)[._]adaln_modulation_(self_attn|cross_attn|mlp)[._]([12])$")
    private const val ADALN_MID = 256
    private val ANIMA_KEY = Regex("^(?:transformer_)?blocks[._](\\d+)[._](.+)$")
    private fun animaSlot(base: String): Triple<String, Int, Int>? {
        val m = ANIMA_KEY.matchEntire(stripKohya(base)) ?: return null
        val mod = m.groupValues[2].replace('_', '.')
        val key = ANIMA.entries.firstOrNull { it.key.replace('_', '.') == mod }?.value ?: ANIMA_DIFF[mod] ?: return null
        return Triple("b${m.groupValues[1]}_$key", ANIMA_IO[key]!!.first, ANIMA_IO[key]!!.second)
    }

    /**
     * An Anima LoRA (ComfyUI, kohya, diffusers/PEFT, or bare blocks.* key names) -> b<i>_<key>.A.f16 [rank,in] and .B.f16 [out,rank], alpha/rank folded into B.
     *
     * Everything goes in exactly, for the engine's bake (kengine's bake_set), which has the base weights: a pair at any rank,
     * a LoKr as its two factors, a LoHa via exact Khatri-Rao decomposition, a DoRA magnitude beside the change.
     */
    fun convertAnima(src: File, out: File): Result = RandomAccessFile(src, "r").use { raf ->
        val rd = Reader(raf); val ts = rd.ts
        out.mkdirs()
        var done = 0; var skipped = 0; var extra = 0
        // plain pairs
        for ((b0, p) in rd.pairs()) {
            // an adaLN modulation Linear: no NPU slot, computed on the CPU ([Adaln]) by bundles that take the modulations as
            // inputs, so the pair is kept as it is, at any rank
            val am = ANIMA_ADALN.matchEntire(stripKohya(b0))
            if (am != null) {
                val (blk, kind, nth) = am.destructured
                val ta = ts[p.first]!!; val tb = ts[p.second]!!
                val ok = ta.shape.size == 2 && tb.shape.size == 2 && ta.shape[0] == tb.shape[1] &&
                    (if (nth == "1") ta.shape[1] == 2048 && tb.shape[0] == ADALN_MID else ta.shape[1] == ADALN_MID && tb.shape[0] == 3 * 2048)
                if (!ok) { skipped++; continue }
                val n = "adaln_b${blk}_$kind.$nth"
                write(File(out, "$n.A.f16"), rd.read(ta)); write(File(out, "$n.B.f16"), rd.read(tb), rd.scale(b0, p.third, ta.shape[0]))
                extra++; continue
            }
            val (name, i, o) = animaSlot(b0) ?: run { skipped++; null } ?: continue
            val ta = ts[p.first]!!; val tb = ts[p.second]!!
            if (ta.shape.size != 2 || tb.shape.size != 2 || ta.shape[0] != tb.shape[1] || ta.shape[1] != i || tb.shape[0] != o) { skipped++; continue }
            val r = ta.shape[0]; val scale = rd.scale(b0, p.third, r)
            rd.toHalf(ta, File(out, "$name.A.f16")); rd.toHalf(tb, File(out, "$name.B.f16"), scale); done++
            putDora(rd, b0, name, out, o)
        }
        // LoKr: w1 or w1_a w1_b, times w2 or w2_a w2_b, kept as the two factors
        for (b0 in rd.lokrBases()) {
            val (name, i, o) = animaSlot(b0) ?: run { skipped++; null } ?: continue
            if (!putLokr(rd, b0, name, out, o, i)) { skipped++; continue }
            putDora(rd, b0, name, out, o); done++
        }
        // LoHa (exact Khatri-Rao)
        for (b0 in rd.hadaBases()) {
            val am = ANIMA_ADALN.matchEntire(stripKohya(b0))
            if (am != null) {
                val (blk, kind, nth) = am.destructured
                val i = if (nth == "1") 2048 else ADALN_MID; val o = if (nth == "1") ADALN_MID else 3 * 2048
                val hd = readHada(rd, b0, o, i) ?: run { skipped++; null } ?: continue
                val n = "adaln_b${blk}_$kind.$nth"
                write(File(out, "$n.A.f16"), hd.first); write(File(out, "$n.B.f16"), hd.second, hd.third)
                extra++; continue
            }
            val (name, i, o) = animaSlot(b0) ?: run { skipped++; null } ?: continue
            val hd = readHada(rd, b0, o, i) ?: run { skipped++; null } ?: continue
            write(File(out, "$name.A.f16"), hd.first); write(File(out, "$name.B.f16"), hd.second, hd.third)
            putDora(rd, b0, name, out, o); done++
        }
        if (done == 0) { out.deleteRecursively(); error(if (skipped > 0) UNSUPPORTED else "no LoRA weights for Anima in this file") }
        File(out, "info.json").writeText(infoOf(src).put("source", src.name).put("pairs", done).put("skipped", skipped).put("rank", rankOf(out, true)).put("adaln", extra).toString())
        Result(done, skipped, extra)
    }

    /**
     * What the generator needs of a converted Anima LoRA beside the engine's set: where its modulation Linears are and at what strength
     * (<active>/adaln.txt, read by [Adaln]), noted once for a LoRA and a strength (tag.txt says which).
     */
    fun activateAnima(lib: File, active: File, strength: Float): File {
        val tag = "${lib.name}|${File(lib, "info.json").lastModified()}|$strength"
        if (runCatching { File(active, "tag.txt").readText() }.getOrNull() == tag) return active
        active.deleteRecursively(); active.mkdirs()
        // the generator reads them from the LoRA's own folder, at this strength ([Adaln])
        if (lib.list { _, n -> n.startsWith("adaln_") }?.isNotEmpty() == true) {
            // a merged folder ([mergeLoras]) already has the strengths in B, and keeps the modulation one beside its files
            val ms = runCatching { File(lib, "adaln_strength.txt").readText().trim().toFloat() }.getOrNull() ?: strength
            File(active, "adaln.txt").writeText("${lib.absolutePath}\n$ms")
        }
        File(active, "tag.txt").writeText(tag)
        return active
    }
}
