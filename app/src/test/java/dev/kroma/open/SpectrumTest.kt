package dev.kroma.open

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SpectrumTest {
    private val rate = 48000
    private fun frames(samples: FloatArray, chunk: Int = 1000): List<IntArray> {
        val s = Spectrum(rate); val out = ArrayList<IntArray>(); var at = 0
        while (at < samples.size) { val n = minOf(chunk, samples.size - at)
            s.add(samples.copyOfRange(at, at + n), n) { f -> out.add(IntArray(f.size) { f[it].toInt() and 255 }) }; at += n }
        return out
    }
    private fun sine(hz: Double, amp: Double, seconds: Double) = FloatArray((rate * seconds).toInt()) { (amp * Math.sin(2 * Math.PI * hz * it / rate)).toFloat() }
    private fun loudest(f: IntArray) = f.indices.maxByOrNull { f[it] }!!

    @Test fun fftOfAnImpulseIsFlat() {
        val re = FloatArray(16).also { it[0] = 1f }; val im = FloatArray(16)
        Spectrum.fft(re, im)
        for (i in 0 until 16) { assertEquals(1f, re[i], 1e-5f); assertEquals(0f, im[i], 1e-5f) }
    }

    @Test fun aSecondGivesAboutThirtyFramesHoweverItIsFed() {
        val a = frames(sine(440.0, 0.5, 2.0), 1000); val b = frames(sine(440.0, 0.5, 2.0), 7)
        assertTrue("${a.size}", a.size in 58..61); assertEquals(a.size, b.size)
        for (i in a.indices) assertTrue(a[i].contentEquals(b[i]))
    }

    @Test fun silenceIsFlat() { assertTrue(frames(FloatArray(rate)).all { f -> f.all { it == 0 } }) }

    @Test fun aHigherToneLightsABarFurtherRight() {
        val at = listOf(100.0, 440.0, 1000.0, 4000.0, 10000.0).map { loudest(frames(sine(it, 0.5, 1.0))[10]) }
        assertTrue("$at", at.zipWithNext().all { (a, b) -> b > a })
        assertTrue("$at", at.first() < Spectrum.BARS / 4 && at.last() > Spectrum.BARS * 3 / 4)
    }

    @Test fun aQuieterToneIsAShorterBar() {
        val loud = frames(sine(1000.0, 0.5, 1.0))[10].maxOrNull()!!; val quiet = frames(sine(1000.0, 0.02, 1.0))[10].maxOrNull()!!
        assertTrue("$loud $quiet", loud > quiet + 60)
    }
}
