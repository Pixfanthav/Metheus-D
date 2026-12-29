package dev.kroma.open

import java.io.File

/** What the engine prepares of a model for this device's NPU and keeps beside its weights: kd_anima_*, kd_klein_* and kd_vdec_* (.bin; .bad: that one did not come out right), their layout's number at the end */
object Prepared {
    /** the numbers this version's engine writes; a file of a lower one is never read again */
    val NOW = mapOf("kd_anima" to 8, "kd_klein" to 6, "kd_vdec" to 2)
    private val NAME = Regex("(kd_anima|kd_klein|kd_vdec)_.*_v(\\d+)\\.(bin|bad)(\\.part)?")
    fun isOne(name: String) = NAME.matches(name)
    fun old(name: String) = NAME.matchEntire(name)?.let { m -> (m.groupValues[2].toIntOrNull() ?: return@let false) < NOW[m.groupValues[1]]!! } == true

    /** the prepared files under [root], by the folder they are in */
    fun all(root: File): Map<File, List<File>> = root.walkTopDown().maxDepth(4).onEnter { it.name != "lora" }.filter { it.name.startsWith("kd_") && it.isFile && isOne(it.name) }.groupBy { it.parentFile!! }

    @Volatile private var done = false
    /** once a start of the app: the files an earlier version prepared are deleted. How many and how large */
    fun dropOld(root: File): Pair<Int, Long> { if (done) return 0 to 0L; done = true
        val l = all(root).values.flatten().filter { old(it.name) }; val b = l.sumOf { it.length() }; return l.count { it.delete() } to b }
}
