package dev.kroma.open

import kotlin.math.abs
import kotlin.math.roundToInt

/** The sizes the size slider steps through while the ratio is kept. No Android here: SizeLockTest runs it on a PC. */
object SizeLock {
    const val MIN = 256
    const val MAX = 4096
    /** how far a size's ratio may be from the kept one: sides are multiples of 64, so most sizes cannot match it exactly */
    const val SLACK = 0.03

    /**
     * Every size with sides in 64s whose width / height is within [SLACK] of [ratio] and whose area is at most [cap], smallest
     * first, both sides never shrinking along the list. [fits] is the model's own further rule (SDXL's). [keep] is a size that
     * belongs on the list as it is (the ratio's preset) when it passes the same rules.
     */
    fun sizes(ratio: Double, cap: Double, keep: Pair<Int, Int>? = null, fits: (Pair<Int, Int>) -> Boolean = { true }): List<Pair<Int, Int>> {
        fun error(s: Pair<Int, Int>) = abs(s.first.toDouble() / s.second / ratio - 1)
        fun ok(s: Pair<Int, Int>) = s.first in MIN..MAX && s.second in MIN..MAX && s.first % 64 == 0 && s.second % 64 == 0 &&
            s.first.toDouble() * s.second <= cap && fits(s)
        val found = ArrayList<Pair<Int, Int>>()
        // walk the longer side, so a step of the slider is one 64 on the side that changes fastest
        for (long in MIN..MAX step 64) {
            val short = (long * (if (ratio >= 1) 1 / ratio else ratio) / 64).roundToInt() * 64
            val s = if (ratio >= 1) long to short else short to long
            if (ok(s) && error(s) <= SLACK) found.add(s)
        }
        if (keep != null && ok(keep) && keep !in found) {
            // the preset replaces any found size it would sit out of order with
            found.removeAll { (it.first - keep.first).toLong() * (it.second - keep.second) < 0 || it.first == keep.first || it.second == keep.second }
            found.add(keep)
        }
        return found.sortedBy { it.first.toLong() * it.second }
    }

    /** the place in [list] of the size nearest [s] by area (0 for an empty list) */
    fun nearest(list: List<Pair<Int, Int>>, s: Pair<Int, Int>): Int {
        val a = s.first.toLong() * s.second
        return list.indices.minByOrNull { abs(list[it].first.toLong() * list[it].second - a) } ?: 0
    }
}
