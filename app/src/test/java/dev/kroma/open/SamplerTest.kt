package dev.kroma.open

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** [FlowSampler] against ComfyUI's sampler functions: the same fake model, sigmas and noise, so the numbers must agree. */
class SamplerTest {
    /** denoised = f(x, sigma); the same formula as the reference's */
    private fun fake(x: FloatArray, s: Double) = FloatArray(x.size) { (0.35 * x[it] + 0.2 * Math.sin(1.7 * x[it] + 3.0 * s) + 0.1).toFloat() }
    private fun noise(k: Int, n: Int) = FloatArray(n) { Math.sin(7.1 * k + 1.3 * it + 0.5).toFloat() }

    /** the app's schedule for the case: for a run that starts part way, the whole one with [SamplerRef.Case.start] as the first step */
    private fun appSigmas(c: SamplerRef.Case) = Sched.forSampler(c.sampler, c.steps, 3.0, "simple")

    @Test fun schedulesAreTheReferenceOnes() {
        for (c in SamplerRef.cases) {
            val s = appSigmas(c)
            assertEquals("${c.sampler} ${c.steps}: length", c.sig.size, s.size - c.start)
            for (i in c.sig.indices) assertEquals("${c.sampler} ${c.steps} sigma $i", c.sig[i], s[i + c.start], 1e-12)
        }
    }

    @Test fun sameAsComfyUI() {
        val wrong = ArrayList<String>()
        for (c in SamplerRef.cases) {
            val sig = appSigmas(c)
            var k = 0
            val x = FloatArray(SamplerRef.x0.size) { SamplerRef.x0[it].toFloat() }
            val sampler = FlowSampler(c.sampler, sig, c.start, { noise(k++, x.size) }, 3.0)
            for (i in c.start until sig.size - 1) sampler.step(x, fake(x, sig[i]), i)
            val worst = x.indices.maxOf { Math.abs(x[it] - c.out[it]) }
            if (worst > TOLERANCE) wrong.add("${c.sampler} ${c.steps} steps from ${c.start}: off by $worst")
        }
        assertTrue(wrong.joinToString("\n"), wrong.isEmpty())
    }

    @Test fun uniPcTakesOneStepMoreAndDropsTheSigmaBeforeTheLast() {
        val u = Sched.forSampler("uni_pc", 10, 3.0, "simple"); val s = Sched.sigmas(11, 3.0, "simple")
        assertEquals(11, u.size); assertEquals(0.0, u.last(), 0.0); assertEquals(s[9], u[9], 0.0)
    }

    private companion object { const val TOLERANCE = 2e-4 }     // the app keeps x in 32-bit floats
}
