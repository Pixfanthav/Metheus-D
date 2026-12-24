package dev.kroma.open

import java.io.File

/**
 * Fine-tunes the user brings (extended mode): an Anima or Krea 2 checkpoint in .safetensors, converted on the phone into the
 * engine's files by kconv (engine/kconv, shipped as libkconv.so and run as its own process, so a bad file cannot take the app
 * down). Each one lives in <models>/custom/<name>/engine, beside the bundle's own engine/; the text encoder, the VAE and the
 * rest still come from the model's bundle. Which one draws is kept per model in [Advanced]; none means the bundle's own.
 */
object Custom {
    class Item(val name: String, val kind: String, val dir: File) { val engine get() = File(dir, "engine")
        /** an INT8 copy of the downloaded model made by the app ([convertBundleI8]): the same model at another precision, a basic
         *  feature, not a fine-tune -- chosen and used without the extended mode */
        val i8copy get() = File(dir, I8COPY).exists() }
    const val I8COPY = "i8copy"

    fun root(models: File) = File(models, "custom")
    /** what is left free when the size needed is known exactly (a download, an INT8 copy, a LoRA bake): the phone is not filled
     *  to its last byte (its settings, logs, pictures). A checkpoint import, whose size is estimated, keeps 1 GB. */
    const val SPARE = 512L shl 20
    /** bytes as whole GB rounded up, for "n GB needed" (rounded down it said "5 GB needed, 5 GB free") */
    fun gbUp(b: Long) = (b + (1L shl 30) - 1) shr 30
    /** room to bake LoRAs into a copy of [dir]'s [nb] blocks beside it (engine_lora, whose old copy is replaced): null when there is,
     *  else the reason */
    fun bakeRoom(dir: File, nb: Int): String? {
        val need = (0 until nb).sumOf { File(dir, "weights_b$it.f16").length() } + SPARE
        val free = android.os.StatFs(dir.absolutePath).availableBytes + (File(dir.parentFile, "engine_lora").takeIf { it.isDirectory }?.listFiles()?.sumOf { it.length() } ?: 0L)
        return if (free >= need) null else "no room to bake the LoRAs (${free shr 30}GB free, ${gbUp(need)}GB needed)"
    }
    const val UNFINISHED = ".converting"
    /** conversions the app started and did not finish (a folder the user put here is never one of them) */
    fun unfinished(models: File) = root(models).listFiles()?.filter { it.isDirectory && File(it, UNFINISHED).exists() && !File(it, "kind.txt").exists() } ?: emptyList()

    /** the converted ones (an unfinished conversion has no kind.txt and is not listed) */
    fun list(models: File, kind: String? = null): List<Item> =
        (root(models).listFiles()?.toList() ?: emptyList()).mapNotNull { d ->
            val k = runCatching { File(d, "kind.txt").readText().trim() }.getOrNull() ?: return@mapNotNull null
            Item(d.name, k, d).takeIf { kind == null || it.kind == kind }
        }.sortedBy { it.name.lowercase() }

    /** a fine-tune's own sampling settings, defaults.txt in its folder (key=value lines: sampler, scheduler, shift, cfg, steps) */
    fun defaults(models: File, name: String): Advanced.Defaults? {
        val f = File(root(models), "$name/defaults.txt"); if (!f.isFile) return null
        val m = runCatching { f.readLines().mapNotNull { l -> l.split('=', limit = 2).takeIf { it.size == 2 }?.let { it[0].trim() to it[1].trim() } }.toMap() }.getOrNull() ?: return null
        val b = if (name.contains("turbo", true)) Advanced.TURBO else Advanced.BASE
        return Advanced.Defaults(m["sampler"]?.takeIf { it in Advanced.SAMPLERS_MOSS } ?: b.sampler, m["scheduler"]?.takeIf { it in Advanced.SCHEDULERS } ?: b.scheduler,
            m["shift"]?.toFloatOrNull() ?: b.shift, m["cfg"]?.toFloatOrNull() ?: b.cfg, m["steps"]?.toIntOrNull() ?: b.steps)
    }
    fun writeDefaults(dir: File, d: Advanced.Defaults) = runCatching {
        File(dir, "defaults.txt").writeText("sampler=${d.sampler}\nscheduler=${d.scheduler}\nshift=${d.shift}\ncfg=${d.cfg}\nsteps=${d.steps}\n") }

    /** the engine folder that draws for [kind] ("anima" / "krea"): a chosen fine-tune in extended mode -- or in any mode when the
     *  built-in model is not on the phone (kept without it) -- else null (the bundle's) */
    fun engineDir(models: File, kind: String): File? {
        val n = Advanced.custom(kind).ifEmpty { return null }
        val m = list(models, kind).firstOrNull { it.name == n } ?: return null
        // the extended mode off: the built-in model, unless the one chosen is its INT8 copy (a basic feature)
        if (!Advanced.on && builtIn(models, kind) && !m.i8copy) return null
        return m.engine.takeIf { it.isDirectory }
    }

    /** a fine-tune draws [kind] (its own sampling, cfg, negative; "finetune" in the picture's record): the INT8 copy is the
     *  built-in model at another precision, not one */
    fun isFineTune(models: File, kind: String): Boolean {
        if (engineDir(models, kind) == null) return false
        return list(models, kind).none { it.name == Advanced.custom(kind) && it.i8copy }
    }

    /** the built-in model of [kind] is on the phone (SDXL keeps its UNet elsewhere than the DiT models' engine folder) */
    fun builtIn(models: File, kind: String) = if (kind == "sdxl") File(models, "sdxl_bundle/unet/unet.w").exists()
                                             else File(models, "${kind}_bundle/engine/weights_b0.f16").exists()

    /** the converted size of a checkpoint file of [bytes] stored as [srcFmt] (ModelSrc's names; unknown: 2 bytes a weight), in the
     *  chosen format: fp16 2 bytes a weight, Q8 17/16, Q4 9/16. An fp8 file grows to twice its size in fp16, an fp32 one halves */
    fun outBytes(bytes: Long, srcFmt: String = "") : Long {
        val inPer = when {
            srcFmt == "f32" -> 4.0; srcFmt == "fp8" -> 1.0
            srcFmt.startsWith("q8") -> 34.0 / 32; srcFmt == "q6_k" -> 210.0 / 256
            srcFmt.startsWith("q5") -> 176.0 / 256; srcFmt == "q4_0" || srcFmt == "q4_1" -> 18.0 / 32
            srcFmt.startsWith("q4") || srcFmt.startsWith("iq4") -> 144.0 / 256
            srcFmt.startsWith("q3") -> 110.0 / 256; srcFmt.startsWith("q2") -> 84.0 / 256
            else -> 2.0
        }
        val outPer = when (Advanced.convertFormat) { "q8", "i8" -> 17.0 / 16; "q4" -> 9.0 / 16; else -> 2.0 }
        return (bytes / inPer * outPer).toLong()
    }
    /** the downloaded models an INT8 copy can be made of: an fp16 bundle (no format.txt: not a Q8 / Q4 set) of a DiT the engine runs
     *  in INT8 (SDXL's UNet has no INT8 path) */
    val I8_KINDS = listOf("anima", "krea", "moss", "klein", "klein9", "zimage")
    /** kconv's name for a kind where it differs from the app's */
    fun kconvKind(kind: String) = if (kind == "zimage") "zimg" else kind
    fun i8Source(models: File, kind: String): File? = File(models, "${kind}_bundle/engine").takeIf {
        kind in I8_KINDS && File(it, "weights_b0.f16").isFile && !File(it, "format.txt").exists() }
    fun blockCount(engine: File) = engine.listFiles()?.count { Regex("weights_b\\d+\\.f16").matches(it.name) } ?: 0
    /** the INT8 copy's size: the blocks at a byte a weight and a 16th more for the scales (the fp16 blocks are 2 bytes a weight),
     *  and the engine's other files copied as they are */
    fun i8Bytes(engine: File): Long { val fs = engine.listFiles()?.filter { it.isFile } ?: return 0L
        val (blk, rest) = fs.partition { it.name.startsWith("weights_b") }
        return blk.sumOf { it.length() } / 32 * 17 + rest.filter { it.name != "format.txt" }.sumOf { it.length() } }

    /**
     * An INT8 (W8A8) copy of a downloaded model's blocks, made on the phone by kconv --f16-to-i8 (its own
     * process) into custom/[name]: the bundle stays as it is (its file sizes are what Models checks), the copy is a
     * fine-tune folder like an imported one, with the model's turbo settings. Same arithmetic as kconv's i8 output.
     * [progress] gets (blocks done, blocks); a failed or stopped conversion leaves nothing behind.
     */
    fun convertBundleI8(libDir: String, models: File, kind: String, name: String, stop: () -> Boolean, progress: (Int, Int) -> Unit) {
        val src = i8Source(models, kind) ?: throw IllegalStateException("no fp16 $kind")
        val nb = blockCount(src)
        val dir = File(root(models), name)
        require(!dir.exists()) { "$name exists" }
        var p: Process? = null
        fun end() { val q = p ?: return; q.destroy(); if (!q.waitFor(3, java.util.concurrent.TimeUnit.SECONDS)) { q.destroyForcibly(); q.waitFor(5, java.util.concurrent.TimeUnit.SECONDS) } }
        val tail = ArrayDeque<String>(); var done = 0
        try {
            val out = File(dir, "engine").apply { mkdirs() }
            File(dir, UNFINISHED).writeText("")
            // the engine's other files (embedders, final layer, klein.txt ...) as the bundle has them; only the blocks are converted
            src.listFiles()?.filter { it.isFile && !it.name.startsWith("weights_b") && it.name != "format.txt" }?.forEach { it.copyTo(File(out, it.name)) }
            progress(0, nb)
            val pr = ProcessBuilder(File(libDir, "libkconv.so").absolutePath, "--f16-to-i8", kconvKind(kind), src.absolutePath, out.absolutePath, "4").redirectErrorStream(true).start()
            p = pr
            val stopper = Thread { try { while (pr.isAlive) { if (stop()) { end(); break }; Thread.sleep(300) } } catch (_: InterruptedException) {} }.apply { isDaemon = true; start() }
            pr.inputStream.bufferedReader().forEachLine { l ->
                tail.addLast(l); if (tail.size > 4) tail.removeFirst()
                if (Regex(" b\\d+ (done|skip)").containsMatchIn(l)) progress(++done, nb)
            }
            val code = pr.waitFor(); stopper.join(1000)
            if (stop()) throw InterruptedException()
            if (code != 0 || done < nb || runCatching { File(out, "format.txt").readText().trim() }.getOrNull() != "i8")
                throw IllegalStateException(tail.joinToString(" / ").ifEmpty { "converter exit $code" })
            writeDefaults(dir, when (kind) { "krea" -> Advanced.KREA_TURBO; "moss" -> Advanced.MOSS_TURBO; "klein", "klein9" -> Advanced.KLEIN_TURBO; "zimage" -> Advanced.ZIMAGE_TURBO; else -> Advanced.TURBO })
            File(dir, I8COPY).writeText(""); File(dir, "kind.txt").writeText(kind); File(dir, UNFINISHED).delete()
        } catch (e: Throwable) { end(); dir.deleteRecursively(); throw e }
    }

    /** model files kconv reads */
    fun isModelFile(name: String) = name.endsWith(".safetensors", true) || name.endsWith(".gguf", true)

    /** a folder name from a file name: letters, digits, . _ - only, and not one in use */
    fun freeName(models: File, file: String): String {
        val base = file.substringBeforeLast('.').replace(Regex("[^\\p{L}\\p{N}._-]"), "_").trim('_').take(40).ifEmpty { "model" }
        var n = base; var i = 2
        while (File(root(models), n).exists()) n = "${base}_${i++}"
        return n
    }

    /**
     * Converts [src] (a path the converter process can open, or "-" for [input], a picked document's fd given as its stdin) into custom/[name].
     * [progress] gets (blocks done, blocks); the result is the kind ("anima" / "krea"), or an exception with the converter's last words.
     * A failed or stopped conversion leaves nothing behind.
     */
    fun convert(libDir: String, models: File, src: String, name: String, stop: () -> Boolean, input: android.os.ParcelFileDescriptor? = null, progress: (Int, Int) -> Unit): String {
        val fmt = Advanced.convertFormat
        val dir = File(root(models), name)
        require(!dir.exists()) { "$name exists" }           // never a folder that is already there (it is deleted on a failure)
        var p: Process? = null
        // the converter gone for good before its folder is deleted: asked first, then killed (it may sit in a read)
        fun end() { val q = p ?: return; q.destroy(); if (!q.waitFor(3, java.util.concurrent.TimeUnit.SECONDS)) { q.destroyForcibly(); q.waitFor(5, java.util.concurrent.TimeUnit.SECONDS) } }
        val tail = ArrayDeque<String>(); var nb = 0; var done = 0; var kind = "anima"; var other: String? = null
        try {
            val out = File(dir, "engine").apply { mkdirs() }
            // marks the folder as the app's own work in progress: only such folders are ever cleaned up as unfinished
            File(dir, UNFINISHED).writeText("")
            // SDXL: its text encoders' weights written over the built-in ones' copies (kconv, the bundle's te/clip_map.txt)
            val pb = ProcessBuilder(File(libDir, "libkconv.so").absolutePath, src, out.absolutePath, "4", fmt).redirectErrorStream(true)
                .apply { environment()["KX_TE"] = File(models, "sdxl_bundle/te").absolutePath }
            // a picked document: its fd put on our fd 0 for the moment kconv starts, which inherits it as its stdin
            // (ProcessBuilder takes no fd, and reopening it by a /proc path is refused)
            val pr = if (input == null) pb.start() else synchronized(Custom) {
                pb.redirectInput(ProcessBuilder.Redirect.INHERIT)
                val saved = android.system.Os.dup(java.io.FileDescriptor.`in`)
                try { android.system.Os.dup2(input.fileDescriptor, 0); pb.start() }
                finally { android.system.Os.dup2(saved, 0); android.system.Os.close(saved) }
            }
            p = pr
            val stopper = Thread { try { while (pr.isAlive) { if (stop()) { end(); break }; Thread.sleep(300) } } catch (_: InterruptedException) {} }.apply { isDaemon = true; start() }
            try { pr.inputStream.bufferedReader().forEachLine { l ->
                tail.addLast(l); if (tail.size > 4) tail.removeFirst()
                Regex("(\\d+) blocks").find(l)?.let { nb = it.groupValues[1].toInt(); if (l.startsWith("Krea")) kind = "krea" else if (l.startsWith("MOSS")) kind = "moss" else if (l.startsWith("FLUX.2 Klein")) kind = "klein" else if (l.startsWith("SDXL")) kind = "sdxl" else if (l.startsWith("Z-Image")) kind = "zimage"
                    val k = if (kind == "klein" && runCatching { File(out, "klein.txt").readText().trim().split(Regex("\\s+")).getOrNull(3) }.getOrNull() == "4096") "klein9" else kind
                    if (k !in Limits.MODELS) { other = k; end() } else progress(0, nb) }
                if (l.startsWith("block ") && l.contains("done")) progress(++done, nb)
            } } catch (e: java.io.IOException) { if (other == null) throw e }
            val code = pr.waitFor(); stopper.join(1000)
            if (stop()) throw InterruptedException()
            other?.let { throw IllegalStateException(tr(R.string.is_not_runnable_in_this, ModelKind.family(it))) }
            if (code != 0 || nb == 0 || done < nb) throw IllegalStateException(tail.joinToString(" / ").ifEmpty { "converter exit $code" })
            // a FLUX.2 Klein conversion: klein.txt ("klein nd ns kD") says the width, 4096 is the 9B
            if (kind == "klein") {   // unreadable: an error, not a 9B quietly recorded as the 4B
                val kd = File(out, "klein.txt").readText().trim().split(Regex("\\s+")).getOrNull(3)?.toIntOrNull() ?: throw IllegalStateException("klein.txt unreadable")
                if (kd == 4096) kind = "klein9" }
            if (kind !in Limits.MODELS) throw IllegalStateException(tr(R.string.is_not_runnable_in_this, ModelKind.family(kind)))
            File(dir, "kind.txt").writeText(kind); File(dir, UNFINISHED).delete()
            return kind
        } catch (e: Throwable) { end(); dir.deleteRecursively(); throw e }
    }
}
