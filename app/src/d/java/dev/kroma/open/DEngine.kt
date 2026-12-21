package dev.kroma.open

import java.io.File

/**
 * Metheus-D's native engine bridge: the MediaTek APU (MDLA) through the device's own NeuronAdapter, opened at run time
 * (no vendor library in the APK), plus 8-thread ARM NEON CPU runners for the text encoder and the VAE decoder.
 */
object DEngine {
    val loaded: Boolean = runCatching { System.loadLibrary("kdengine") }.isSuccess

    fun hwInfo(): String = if (!loaded) "libkdengine not loaded" else runCatching { nHwInfo() }.getOrElse { "DEngine error: ${it.message}" }

    fun open(dir: File, wdir: String, blocks: Int, tokens: Int, ctxLen: Int): Long {
        if (!loaded || !File(dir, "embed.f16").exists()) return 0L
        return nOpen(dir.absolutePath, wdir, blocks, tokens, ctxLen)
    }

    fun step(h: Long, patches: FloatArray, ctx: FloatArray, cos: FloatArray, sin: FloatArray,
             kvalid: Int, mods: FloatArray, fmod: FloatArray, res: FloatArray): Int =
        nStep(h, patches, ctx, cos, sin, kvalid, mods, fmod, res)

    fun progress(h: Long): Int = if (h != 0L) nProgress(h) else 0
    fun close(h: Long) { if (h != 0L) nClose(h) }
    fun abort(v: Int) { if (loaded) nAbort(v) }

    fun kteOpen(dir: File): Long = if (!loaded || !File(dir, "kte_l0.w").exists()) 0L else nKteOpen(dir.absolutePath)
    fun kteEncode(h: Long, emb: String, ids: IntArray, out: FloatArray): Int = nKteEncode(h, emb, ids, out)
    fun kteClose(h: Long) { if (h != 0L) nKteClose(h) }

    fun vdec(dir: File, z: FloatArray, H: Int, W: Int, qwen: Boolean, px: IntArray): Int =
        if (!loaded || !File(dir, "vdec.w").isFile) -1 else nVdec(dir.absolutePath, z, H, W, if (qwen) 1 else 0, px)

    fun direct(bytes: Long): java.nio.ByteBuffer =
        (if (loaded) nDirect(bytes) else null)?.order(java.nio.ByteOrder.nativeOrder()) ?: throw OutOfMemoryError("native $bytes")
    fun freeDirect(b: java.nio.ByteBuffer) { if (loaded) nFreeDirect(b) }

    fun mossAux(f: File): Long = if (!loaded || !f.isFile) 0L else nMossAux(f.absolutePath)
    fun mossAuxClose(h: Long) { if (h != 0L) nMossAuxClose(h) }
    fun mossLinear(h: Long, woff: Long, boff: Long, n: Int, k: Int, x: FloatArray, m: Int, out: FloatArray): Int =
        nMossLinear(h, woff, boff, n, k, x, m, out)

    fun k2Open(dir: File, wdir: String, nb: Int, tokens: Int): Long =
        if (!loaded || !File(dir, "klein.txt").isFile) 0L else nK2Open(dir.absolutePath, wdir, nb, tokens)
    fun k2Step(h: Long, seq: java.nio.FloatBuffer, tvec: java.nio.FloatBuffer, cos: java.nio.FloatBuffer, sin: java.nio.FloatBuffer,
               ka: Int, kb: Int, ka2: Int, kb2: Int): Int = nK2Step(h, seq, tvec, cos, sin, ka, kb, ka2, kb2)
    fun k2Progress(h: Long): Int = if (h != 0L) nK2Progress(h) else 0
    fun k2Close(h: Long) { if (h != 0L) nK2Close(h) }

    @JvmStatic private external fun nHwInfo(): String
    @JvmStatic private external fun nOpen(dir: String, wdir: String, nb: Int, tokens: Int, ctx: Int): Long
    @JvmStatic private external fun nStep(h: Long, patches: FloatArray, ctx: FloatArray, cos: FloatArray, sin: FloatArray,
                                          kvalid: Int, mods: FloatArray, fmod: FloatArray, res: FloatArray): Int
    @JvmStatic private external fun nProgress(h: Long): Int
    @JvmStatic private external fun nClose(h: Long)
    @JvmStatic private external fun nAbort(v: Int)
    @JvmStatic private external fun nKteOpen(dir: String): Long
    @JvmStatic private external fun nKteEncode(h: Long, emb: String, ids: IntArray, out: FloatArray): Int
    @JvmStatic private external fun nKteClose(h: Long)
    @JvmStatic private external fun nVdec(dir: String, z: FloatArray, H: Int, W: Int, qw: Int, px: IntArray): Int
    @JvmStatic private external fun nDirect(bytes: Long): java.nio.ByteBuffer?
    @JvmStatic private external fun nFreeDirect(b: java.nio.ByteBuffer)
    @JvmStatic private external fun nMossAux(path: String): Long
    @JvmStatic private external fun nMossAuxClose(h: Long)
    @JvmStatic private external fun nMossLinear(h: Long, woff: Long, boff: Long, n: Int, k: Int, x: FloatArray, m: Int, out: FloatArray): Int
    @JvmStatic private external fun nK2Open(dir: String, wdir: String, nb: Int, tokens: Int): Long
    @JvmStatic private external fun nK2Step(h: Long, seq: java.nio.FloatBuffer, tvec: java.nio.FloatBuffer, cos: java.nio.FloatBuffer, sin: java.nio.FloatBuffer,
                                            ka: Int, kb: Int, ka2: Int, kb2: Int): Int
    @JvmStatic private external fun nK2Progress(h: Long): Int
    @JvmStatic private external fun nK2Close(h: Long)
}
