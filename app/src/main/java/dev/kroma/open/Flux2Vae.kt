package dev.kroma.open

import java.io.File

/**
 * FLUX.2's latent format (batch-normalised, 2 x 2 patches of the VAE's 32 channels): the decoder, the per-step preview and the
 * engine's row rule, for FLUX.2 Klein.
 */
object Flux2Vae {
    /** the release's latent step (batch-norm undone, 2 x 2 unpatchify: channel c * 4 + 2 py + px) and the DSP's decoder */
    fun decode(x0: FloatArray, gh: Int, gw: Int, vae: File): android.graphics.Bitmap {
        val bn = org.json.JSONObject(File(vae, "vae_bn.json").readText()); val mean = bn.getJSONArray("mean"); val std = bn.getJSONArray("std")
        val n = gh * gw; val H = 2 * gh; val W = 2 * gw; val z = FloatArray(32 * H * W)
        for (c in 0 until 128) { val mu = mean.getDouble(c).toFloat(); val sd = std.getDouble(c).toFloat(); val c32 = c / 4; val py = (c / 2) % 2; val px = c % 2
            for (i in 0 until n) { val y = i / gw; val x = i % gw; z[(c32 * H + 2 * y + py) * W + 2 * x + px] = x0[c * n + i] * sd + mu } }
        // the DSP's decoder, any size, when the bundle has it
        val tm = IntArray(32); Engine.vdecAny(vae, z, 32, H, W, tm)?.let { px -> Logs.add("  vae on the DSP: product ${tm[24] / 1000} (fill ${tm[29] / 1000}) norm ${tm[27] / 1000} add ${tm[28] / 1000} ms")
            return android.graphics.Bitmap.createBitmap(px, 8 * W, 8 * H, android.graphics.Bitmap.Config.ARGB_8888) }
        throw IllegalStateException("VAE on the DSP failed or its files (vdec.w) are missing")
    }
    /** FLUX.2's latent to RGB (ComfyUI's factors, in the model's batch-normalised space) */
    private val RGBF = floatArrayOf(
        0.0058f, 0.0113f, 0.0073f, 0.0495f, 0.0443f, 0.0836f, -0.0099f, 0.0096f, 0.0644f, 0.2144f, 0.3009f, 0.3652f,
        0.0166f, -0.0039f, -0.0054f, 0.0157f, 0.0103f, -0.0160f, -0.0398f, 0.0902f, -0.0235f, -0.0052f, 0.0095f, 0.0109f,
        -0.3527f, -0.2712f, -0.1666f, -0.0301f, -0.0356f, -0.0180f, -0.0107f, 0.0078f, 0.0013f, 0.0746f, 0.0090f, -0.0941f,
        0.0156f, 0.0169f, 0.0070f, -0.0034f, -0.0040f, -0.0114f, 0.0032f, 0.0181f, 0.0080f, -0.0939f, -0.0008f, 0.0186f,
        0.0018f, 0.0043f, 0.0104f, 0.0284f, 0.0056f, -0.0127f, -0.0024f, -0.0022f, -0.0030f, 0.1207f, -0.0026f, 0.0065f,
        0.0128f, 0.0101f, 0.0142f, 0.0137f, -0.0072f, -0.0007f, 0.0095f, 0.0092f, -0.0059f, 0.0000f, -0.0077f, -0.0049f,
        -0.0465f, -0.0204f, -0.0312f, 0.0095f, 0.0012f, -0.0066f, 0.0290f, -0.0034f, 0.0025f, 0.0220f, 0.0169f, -0.0048f,
        -0.0332f, -0.0457f, -0.0468f, -0.0085f, 0.0389f, 0.0609f, -0.0076f, 0.0003f, -0.0043f, -0.0111f, -0.0460f, -0.0614f)
    /** the live preview from a denoised estimate [128 x gh x gw]: per 32-channel latent cell, stretched to the picture's size */
    fun preview(x0: FloatArray, gh: Int, gw: Int): android.graphics.Bitmap {
        val n = gh * gw; val H = 2 * gh; val W = 2 * gw; val px = IntArray(H * W)
        fun u(f: Float) = ((f + 1f) * 127.5f).toInt().coerceIn(0, 255)
        for (i in 0 until n) for (py in 0..1) for (qx in 0..1) {
            var r = -0.0329f; var g = -0.0718f; var b = -0.0851f
            for (c in 0 until 32) { val v = x0[(c * 4 + 2 * py + qx) * n + i]; r += v * RGBF[c * 3]; g += v * RGBF[c * 3 + 1]; b += v * RGBF[c * 3 + 2] }
            px[(2 * (i / gw) + py) * W + 2 * (i % gw) + qx] = (0xFF shl 24) or (u(r) shl 16) or (u(g) shl 8) or u(b)
        }
        return android.graphics.Bitmap.createScaledBitmap(android.graphics.Bitmap.createBitmap(px, W, H, android.graphics.Bitmap.Config.ARGB_8888), 16 * gw, 16 * gh, true)
    }
    /** the rows the engine runs: its attention takes keys in chunks of the largest count of 32-row blocks up to 16 that divides
     *  the rows' blocks, and an odd chunk comes out wrong (4192 rows, 131 blocks: 80 % off) -- so the first length from n up
     *  whose chunk is even */
    fun rows(n: Int): Int {
        var l = (n + 63) / 64 * 64
        // a small even chunk fails too: 1088 rows (chunk 2) put one 32-row tile in three 10-17 % off; 1152 (chunk 12) is right.
        // And the softmax takes its blocks four at a time past the last one: 4032 rows (126 blocks, chunk 14) gave noise at 832x1216
        while (true) { val b = l / 32; val c = (16 downTo 1).first { b % it == 0 }; if (b % 4 == 0 && c >= 8) return l; l += 64 }
    }
}
