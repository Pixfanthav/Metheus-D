package dev.kroma.open

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SizeLockTest {
    /** the app's ratio presets (MainActivity.RATIOS) */
    private val presets = listOf(1024 to 1024, 832 to 1216, 1216 to 832, 896 to 1152, 1152 to 896, 768 to 1344, 1344 to 768)
    private val caps = listOf(1024.0 * 1024, 1024.0 * 1536, 2048.0 * 2048)
    private fun sdxlFits(s: Pair<Int, Int>) = sdxlFit(s) == s

    @Test fun everySizeKeepsTheRulesAndTheRatio() {
        for (p in presets) for (cap in caps) {
            val r = p.first.toDouble() / p.second
            val list = SizeLock.sizes(r, cap, p)
            assertTrue("$p $cap has sizes to step through", list.size >= 5)
            for ((w, h) in list) {
                assertTrue(w % 64 == 0 && h % 64 == 0 && w >= 256 && h >= 256)
                assertTrue("$w x $h over $cap", w.toDouble() * h <= cap)
                assertTrue("$w x $h is off the ratio $r", Math.abs(w.toDouble() / h / r - 1) <= SizeLock.SLACK + 1e-9)
            }
            for (i in 1 until list.size) assertTrue("sides never shrink: ${list[i - 1]} -> ${list[i]}",
                list[i].first >= list[i - 1].first && list[i].second >= list[i - 1].second && list[i] != list[i - 1])
        }
    }

    @Test fun thePresetIsOnItsOwnList() {
        for (p in presets) {
            val list = SizeLock.sizes(p.first.toDouble() / p.second, 2048.0 * 2048, p)
            assertTrue("$p missing from $list", p in list)
            assertEquals(p, list[SizeLock.nearest(list, p)])
        }
    }

    @Test fun sdxlSizesAllPassItsOwnRule() {
        for (p in presets) {
            val list = SizeLock.sizes(p.first.toDouble() / p.second, 1024.0 * 1536, sdxlFit(p), ::sdxlFits)
            assertTrue(list.isNotEmpty())
            list.forEach { assertTrue("$it", sdxlFits(it)) }
        }
    }
}
