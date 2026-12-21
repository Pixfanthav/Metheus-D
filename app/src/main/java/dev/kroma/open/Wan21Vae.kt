package dev.kroma.open

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import java.io.File
import java.nio.FloatBuffer

/**
 * The Wan 2.1 latent format (the qwen_image VAE) Anima runs in: the per-step preview, img2img's encoder and the decoder.
 */
object Wan21Vae {
    // Wan 2.1 latent format (the qwen_image VAE)
    private val MEAN = floatArrayOf(-0.7571f,-0.7089f,-0.9113f,0.1075f,-0.1745f,0.9653f,-0.1517f,1.5508f,
        0.4134f,-0.0715f,0.5517f,-0.3632f,-0.1922f,-0.9497f,0.2503f,-0.2921f)
    private val STD = floatArrayOf(2.8184f,1.4541f,2.3275f,2.6558f,1.2196f,1.7708f,2.6052f,2.0743f,
        3.2687f,2.1526f,2.8652f,1.5579f,1.6382f,1.1253f,2.8251f,1.9160f)
    // latent -> RGB in one matrix product, for the per-step preview (a real decode takes ~a minute)
    private val RGBF = floatArrayOf(
        -0.1299f,-0.1692f, 0.2932f,  0.0671f, 0.0406f, 0.0442f,  0.3568f, 0.2548f, 0.1747f,  0.0372f, 0.2344f, 0.1420f,
         0.0313f, 0.0189f,-0.0328f,  0.0296f,-0.0956f,-0.0665f, -0.3477f,-0.4059f,-0.2925f,  0.0166f, 0.1902f, 0.1975f,
        -0.0412f, 0.0267f,-0.1364f, -0.1293f, 0.0740f, 0.1636f,  0.0680f, 0.3019f, 0.1128f,  0.0032f, 0.0581f, 0.0639f,
        -0.1251f, 0.0927f, 0.1699f,  0.0060f,-0.0633f, 0.0005f,  0.3477f, 0.2275f, 0.2950f,  0.1984f, 0.0913f, 0.1861f)
    private val RGBB = floatArrayOf(-0.1835f, -0.0868f, -0.3360f)

    fun preview(x0: FloatArray, lh: Int, lw: Int): Bitmap {
        val n = lh * lw
        val px = IntArray(n) { p ->
            var r = RGBB[0]; var g = RGBB[1]; var b = RGBB[2]
            for (c in 0 until 16) { val v = x0[c * n + p]; r += v * RGBF[c * 3]; g += v * RGBF[c * 3 + 1]; b += v * RGBF[c * 3 + 2] }
            fun u(f: Float) = ((f + 1f) * 127.5f).toInt().coerceIn(0, 255)
            (0xFF shl 24) or (u(r) shl 16) or (u(g) shl 8) or u(b)
        }
        return Bitmap.createScaledBitmap(Bitmap.createBitmap(px, lw, lh, Bitmap.Config.ARGB_8888), lw * 8, lh * 8, true)
    }

    /** Text rows a picture of this size can use: the T text rows plus its unused image rows, as far as the text encoder reaches (its length minus the 34-token template prefix). */
    fun textRows(T: Int, budget: Int, W: Int, H: Int) = T + budget - (W / 16) * (H / 16)

    /** whether img2img can run at this size: the encoder is one fixed-size NPU graph per size */
    fun canEncode(root: File, W: Int, H: Int) = W % 8 == 0 && H % 8 == 0 && maxOf(W, H) <= Engine.VDEC_WHOLE && File(root, "onnx/qvae/venc.w").isFile

    /**
     * img2img's start picture -> the model-space latent [16,H/8,W/8]: scaled to cover W x H and cut to it in the middle, -1..1,
     * the VAE encoder on the NPU (its mean), Wan21 process_in. Anima uses it.
     */
    fun encode(root: File, src: Bitmap, W: Int, H: Int): FloatArray {
        val k = maxOf(W.toFloat() / src.width, H.toFloat() / src.height)
        val sw = Math.round(src.width * k).coerceAtLeast(W); val sh = Math.round(src.height * k).coerceAtLeast(H)
        val sc = Bitmap.createScaledBitmap(src, sw, sh, true)
        val px = IntArray(W * H).also { sc.getPixels(it, 0, W, (sw - W) / 2, (sh - H) / 2, W, H) }
        if (sc !== src) sc.recycle()
        val img = FloatArray(3 * W * H)
        for (i in 0 until W * H) { val p = px[i]
            img[i] = ((p shr 16) and 255) / 127.5f - 1; img[W * H + i] = ((p shr 8) and 255) / 127.5f - 1; img[2 * W * H + i] = (p and 255) / 127.5f - 1 }
        val t0 = System.currentTimeMillis()
        val z = Engine.qenc(File(root, "onnx/qvae"), img, H, W) ?: throw IllegalStateException("VAE encoder on the DSP failed or its files are missing")
        val n = (H / 8) * (W / 8)
        for (c in 0 until 16) for (p in 0 until n) { val i = c * n + p; z[i] = (z[i] - MEAN[c]) / STD[c] }
        Logs.add("vae encode on the DSP ${System.currentTimeMillis() - t0}ms")
        return z
    }

    /**
     * Model-space latent [16,LH,LW] -> Wan21 process_out -> the VAE decoder -> bitmap.
     * On the DSP, any size (the files in onnx/qvae).
     */
    fun decode(root: File, x: FloatArray, LH: Int, LW: Int): Bitmap {
        val proc = FloatArray(x.size)
        for (c in 0 until 16) for (p in 0 until LH * LW) { val i = c * LH * LW + p; proc[i] = x[i] * STD[c] + MEAN[c] }
        val t0 = System.currentTimeMillis()
        // the DSP's decoder, any size, when it is there (the files in onnx/qvae)
        val tm = IntArray(32); Engine.vdecAny(File(root, "onnx/qvae"), proc, 16, LH, LW, tm, true)?.let { px -> Logs.add("vae on the DSP ${System.currentTimeMillis() - t0}ms: product ${tm[24] / 1000} (fill ${tm[29] / 1000}) norm ${tm[27] / 1000} add ${tm[28] / 1000} ms")
            return Bitmap.createBitmap(px, 8 * LW, 8 * LH, Bitmap.Config.ARGB_8888) }
        // ONNX Runtime on the CPU, when onnx/vae_decoder.onnx is present
        val onnx = File(root, "onnx/vae_decoder.onnx")
        if (onnx.isFile) {
            val env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(4); setMemoryPatternOptimization(false); setCPUArenaAllocator(false)
            }
            val rgb = env.createSession(onnx.absolutePath, opts).use { sess ->
                val inName = sess.inputNames.first()
                OnnxTensor.createTensor(env, FloatBuffer.wrap(proc), longArrayOf(1, 16, 1, LH.toLong(), LW.toLong())).use { t ->
                    sess.run(mapOf(inName to t)).use { res ->
                        val fb = (res[0] as OnnxTensor).floatBuffer
                        FloatArray(fb.remaining()).also { fb.get(it) }
                    }
                }
            }
            val ph = 8 * LH; val pw = 8 * LW; val n = ph * pw
            val px = IntArray(n) { i ->
                fun u(f: Float) = ((f.coerceIn(-1f, 1f) + 1f) * 127.5f + 0.5f).toInt().coerceIn(0, 255)
                (0xFF shl 24) or (u(rgb[i]) shl 16) or (u(rgb[n + i]) shl 8) or u(rgb[2 * n + i])
            }
            Logs.add("vae on CPU (ORT) ${System.currentTimeMillis() - t0}ms")
            return Bitmap.createBitmap(px, pw, ph, Bitmap.Config.ARGB_8888)
        }
        throw IllegalStateException("VAE decoder failed or its files (onnx/qvae or onnx/vae_decoder.onnx) are missing")
    }
}
