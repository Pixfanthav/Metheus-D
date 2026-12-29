package dev.kroma.open

import org.junit.Assert.*
import org.junit.Test

/** FLUX.2 Klein's schedule: the release's own is the default and unchanged; the shared ones and every sampler end at a finite picture */
class KleinSchedTest {
    @Test fun ownScheduleIsTheRelease() {
        for (n in listOf(1024, 4096, 6400)) for (steps in listOf(1, 4, 8, 25)) assertArrayEquals(KleinGen.sigmas(n, steps), KleinGen.schedule(n, steps, "euler", "klein", 7.5), 0.0)
        assertEquals("klein", Advanced.KLEIN_TURBO.scheduler); assertEquals("euler", Advanced.KLEIN_TURBO.sampler)
    }
    @Test fun sharedSchedules() { for (nm in Sched.NAMES) for (sm in Advanced.SAMPLERS) assertArrayEquals(Sched.forSampler(sm, 8, 7.5, nm), KleinGen.schedule(4096, 8, sm, nm, 7.5), 0.0) }
    /** with a model that always knows the picture, each sampler on each schedule has to land on it, from the start and from half way */
    @Test fun samplersLand() {
        val goal = FloatArray(64) { Math.sin(it * 0.7).toFloat() }
        for (nm in Advanced.SCHEDULERS_KLEIN) for (sm in Advanced.SAMPLERS) for (steps in listOf(4, 8)) {
            val sig = KleinGen.schedule(4096, steps, sm, nm, 7.5); val r = java.util.Random(1)
            assertEquals(0.0, sig.last(), 0.0); for (i in 1 until sig.size) assertTrue("$nm $sm falls", sig[i] < sig[i - 1])
            for (i0 in listOf(0, (sig.size - 1) / 2)) { val s = sig[i0].toFloat(); val x = FloatArray(64) { s * r.nextGaussian().toFloat() + (1 - s) * goal[it] }
                val fs = FlowSampler(sm, sig, i0, { FloatArray(64) { r.nextGaussian().toFloat() } }, 7.5)
                for (i in i0 until sig.size - 1) fs.step(x, goal.copyOf(), i)
                for (j in x.indices) assertEquals("$nm $sm $steps from $i0", goal[j], x[j], 0.02f) }
        }
    }
}
