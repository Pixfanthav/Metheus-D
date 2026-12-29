package dev.kroma.open

import java.io.File

/**
 * Metheus-D's native engine bridge: the MediaTek APU (MDLA) through the device's own NeuronAdapter, opened at run time
 * (no vendor library in the APK), plus 8-thread ARM NEON CPU runners for the text encoder and the VAE decoder.
 */
object DEngine {
    val loaded: Boolean = runCatching { System.loadLibrary("kdengine") }.isSuccess

    fun hwInfo(): String = if (!loaded) "libkdengine not loaded" else runCatching { nHwInfo() }.getOrElse { "DEngine error: ${it.message}" }

    /** told once in a call that compiles the graphs of a new size (half a minute, then they are kept) */
    @Volatile var onMaking: (() -> Unit)? = null
    private inline fun <T> watched(run: () -> T): T {
        val tell = onMaking ?: return run()
        val done = java.util.concurrent.CountDownLatch(1)
        val t = Thread({ runCatching { while (!done.await(700, java.util.concurrent.TimeUnit.MILLISECONDS)) if (nMaking()) { tell(); break } } }, "d-making").apply { isDaemon = true; start() }
        try { return run() } finally { done.countDown(); t.join() }
    }

    fun open(dir: File, wdir: String, blocks: Int, tokens: Int, ctxLen: Int): Long {
        if (!loaded || !File(dir, "embed.f16").exists()) return 0L
        return watched { nOpen(dir.absolutePath, wdir, blocks, tokens, ctxLen) }
    }

    fun step(h: Long, patches: FloatArray, ctx: FloatArray, cos: FloatArray, sin: FloatArray,
             kvalid: Int, mods: FloatArray, fmod: FloatArray, res: FloatArray): Int =
        watched { nStep(h, patches, ctx, cos, sin, kvalid, mods, fmod, res) }

    /** what the library noted since the last call: the graphs a size runs by, and those that did not come out right */
    fun notes(): List<String> = if (!loaded) emptyList() else runCatching { nNotes().lines().filter { it.isNotBlank() } }.getOrDefault(emptyList())

    /** the LoRA set ([LoraSet]) added to the weights as each block is read; the Linears it changes, or a negative code */
    fun lora(h: Long, set: File): Int = if (h == 0L || !loaded) -4 else nLora(h, set.absolutePath)
    fun progress(h: Long): Int = if (h != 0L) nProgress(h) else 0
    fun close(h: Long) { if (h != 0L) nClose(h) }
    fun abort(v: Int) { if (loaded) nAbort(v) }

    fun kteOpen(dir: File): Long = if (!loaded || !File(dir, "kte_l0.w").exists()) 0L else nKteOpen(dir.absolutePath)
    fun kteEncode(h: Long, emb: String, ids: IntArray, out: FloatArray): Int = nKteEncode(h, emb, ids, out)
    fun kteClose(h: Long) { if (h != 0L) nKteClose(h) }

    fun vdec(dir: File, z: FloatArray, H: Int, W: Int, qwen: Boolean, px: IntArray): Int =
        if (!loaded || !File(dir, "vdec.w").isFile) -1 else watched { nVdec(dir.absolutePath, z, H, W, if (qwen) 1 else 0, px) }

    /** the VAE decoder on the MDLA (its own fallback is the CPU) or on the CPU only; read by the library at every tile */
    var vaeNpu = true
        set(v) { field = v; runCatching { android.system.Os.setenv("KD_VAE_MDLA", if (v) "1" else "0", true) } }
    /** the VAE's graphs and buffers let go (kept between a picture's tiles, and until the next model opens) */
    fun vdecDrop() { if (loaded) runCatching { nVdecDrop() } }
    /** what the library said about the last [n] tiles: where they ran, the time, the compile, why it fell back */
    fun vaeLines(n: Int): List<String> = runCatching {
        val p = Runtime.getRuntime().exec(arrayOf("logcat", "-d", "-t", "600", "--pid=${android.os.Process.myPid()}"))
        val l = p.inputStream.bufferedReader().readLines().filter { "vae mdla" in it || "vae cpu" in it || "vae verify" in it }.let { l -> l.takeLast(n + l.takeLast(n + 1).count { "vae verify" in it }) }.map { it.substring(it.indexOf("vae ")) }
        p.waitFor(); l }.getOrDefault(emptyList())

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
               ka: Int, kb: Int, ka2: Int, kb2: Int): Int = watched { nK2Step(h, seq, tvec, cos, sin, ka, kb, ka2, kb2) }
    fun k2Lora(h: Long, set: File): Int = if (h == 0L || !loaded) -4 else nK2Lora(h, set.absolutePath)
    fun k2Progress(h: Long): Int = if (h != 0L) nK2Progress(h) else 0
    fun k2Close(h: Long) { if (h != 0L) nK2Close(h) }

    @JvmStatic private external fun nHwInfo(): String
    @JvmStatic private external fun nOpen(dir: String, wdir: String, nb: Int, tokens: Int, ctx: Int): Long
    @JvmStatic private external fun nStep(h: Long, patches: FloatArray, ctx: FloatArray, cos: FloatArray, sin: FloatArray,
                                          kvalid: Int, mods: FloatArray, fmod: FloatArray, res: FloatArray): Int
    @JvmStatic private external fun nLora(h: Long, set: String): Int
    @JvmStatic private external fun nProgress(h: Long): Int
    @JvmStatic private external fun nClose(h: Long)
    @JvmStatic private external fun nAbort(v: Int)
    @JvmStatic private external fun nMaking(): Boolean
    @JvmStatic private external fun nNotes(): String
    @JvmStatic private external fun nKteOpen(dir: String): Long
    @JvmStatic private external fun nKteEncode(h: Long, emb: String, ids: IntArray, out: FloatArray): Int
    @JvmStatic private external fun nKteClose(h: Long)
    @JvmStatic private external fun nVdec(dir: String, z: FloatArray, H: Int, W: Int, qw: Int, px: IntArray): Int
    @JvmStatic private external fun nVdecDrop()
    @JvmStatic private external fun nVenc(dir: String, rgb: FloatArray, H: Int, W: Int, mean: FloatArray): Int
    /** FLUX.2's VAE encoder (fvenc.w in [dir]), the picture whole: rgb [3 x H x W] in -1..1, both in 16s -> mean [32 x H/8 x W/8]. 0 on the NPU, 1 on the CPU, below 0 not done */
    fun venc(dir: String, rgb: FloatArray, H: Int, W: Int, mean: FloatArray): Int = if (!loaded) -1 else watched { nVenc(dir, rgb, H, W, mean) }
    @JvmStatic private external fun nDirect(bytes: Long): java.nio.ByteBuffer?
    @JvmStatic private external fun nFreeDirect(b: java.nio.ByteBuffer)
    @JvmStatic private external fun nMossAux(path: String): Long
    @JvmStatic private external fun nMossAuxClose(h: Long)
    @JvmStatic private external fun nMossLinear(h: Long, woff: Long, boff: Long, n: Int, k: Int, x: FloatArray, m: Int, out: FloatArray): Int
    @JvmStatic private external fun nK2Open(dir: String, wdir: String, nb: Int, tokens: Int): Long
    @JvmStatic private external fun nK2Step(h: Long, seq: java.nio.FloatBuffer, tvec: java.nio.FloatBuffer, cos: java.nio.FloatBuffer, sin: java.nio.FloatBuffer,
                                            ka: Int, kb: Int, ka2: Int, kb2: Int): Int
    @JvmStatic private external fun nK2Lora(h: Long, set: String): Int
    @JvmStatic private external fun nK2Progress(h: Long): Int
    @JvmStatic private external fun nK2Close(h: Long)
}
