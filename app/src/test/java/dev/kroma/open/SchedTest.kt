package dev.kroma.open

import org.junit.Assert.assertEquals
import org.junit.Test

/** The simple schedule: every (1000 / steps)-th training timestep from the top, shifted. */
class SchedTest {
    @Test fun simpleTenStepsShift3() {
        val want = doubleArrayOf(1.0, 0.9642857142857144, 0.9230769230769231, 0.875, 0.8181818181818182, 0.75, 0.6666666666666667, 0.5625, 0.42857142857142866, 0.25, 0.0)
        val got = Sched.sigmas(10, 3.0)
        assertEquals(want.size, got.size)
        assertEquals(Sched.shifted(1.0 - 1e-4, 3.0), got[0], 1e-12)    // the first is moved under 1 on purpose (ER-SDE)
        for (i in 1 until want.size) assertEquals("[$i]", want[i], got[i], 1e-12)
    }
    @Test fun decreasingToZero() {
        for (steps in listOf(1, 3, 4, 7, 28, 50)) {
            val s = Sched.sigmas(steps, 5.0)
            assertEquals(0.0, s.last(), 0.0)
            for (i in 0 until steps) assert(s[i] > s[i + 1]) { "$steps: $i" }
        }
    }
}
