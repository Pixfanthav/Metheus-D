package dev.kroma.open

import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * The bars over the song's play bar, worked out from the song's own samples (the system's Visualizer would ask for the
 * microphone permission). Mono samples go in as they are decoded; every 1/[FPS] s a frame of [BARS] heights (0 .. 255) comes
 * out: a Hann-windowed FFT of [N] samples around that moment, its bins gathered into bands spaced evenly in log frequency.
 * No Android here: SpectrumTest runs it on a PC.
 */
class Spectrum(private val rate: Int) {
    private val hop = maxOf(1, rate / FPS)
    private val window = FloatArray(N) { (0.5 - 0.5 * cos(2 * Math.PI * it / (N - 1))).toFloat() }
    private val ring = FloatArray(N); private var filled = 0L
    private var next = (N / 2).toLong()                       // the sample count at which the next frame is taken
    private val re = FloatArray(N); private val im = FloatArray(N)
    /** each band's first bin and the one after its last */
    private val lo = IntArray(BARS); private val hi = IntArray(BARS)
    private val tilt = FloatArray(BARS)                       // dB added per band, so the quieter highs still show

    init {
        val top = minOf(TOP_HZ, rate / 2.0 * 0.95)
        fun edge(k: Int) = LOW_HZ * (top / LOW_HZ).pow(k.toDouble() / BARS)
        var from = maxOf(1, (edge(0) * N / rate).roundToInt())
        for (k in 0 until BARS) {
            val to = maxOf(from + 1, (edge(k + 1) * N / rate).roundToInt())          // the lowest bands are narrower than a bin: one each
            lo[k] = from; hi[k] = minOf(to, N / 2); from = to
            val mid = sqrt(edge(k) * edge(k + 1))
            tilt[k] = (TILT_DB * ln(mid / 1000.0) / ln(2.0)).toFloat()
        }
    }

    /** feed [count] mono samples (-1 .. 1); [out] gets each finished frame in order */
    fun add(samples: FloatArray, count: Int, out: (ByteArray) -> Unit) {
        for (i in 0 until count) {
            ring[(filled % N).toInt()] = samples[i]; filled++
            if (filled >= next) { out(frame()); next += hop }
        }
    }

    private fun frame(): ByteArray {
        val start = filled - N
        for (i in 0 until N) { val at = start + i; re[i] = if (at < 0) 0f else ring[(at % N).toInt()] * window[i]; im[i] = 0f }
        fft(re, im)
        return ByteArray(BARS) { k ->
            var peak = 0f
            for (b in lo[k] until maxOf(hi[k], lo[k] + 1).coerceAtMost(N / 2)) peak = maxOf(peak, re[b] * re[b] + im[b] * im[b])
            // a full-scale sine reads N / 4 through the Hann window: 0 dB
            val db = 10 * log10(peak / (N / 4f * (N / 4f)) + 1e-12f) + tilt[k]
            (((db - FLOOR_DB) / (CEIL_DB - FLOOR_DB)).coerceIn(0f, 1f) * 255).roundToInt().toByte()
        }
    }

    companion object {
        const val BARS = 56
        const val FPS = 30
        private const val N = 2048
        private const val LOW_HZ = 50.0
        private const val TOP_HZ = 15000.0
        private const val TILT_DB = 3.0
        private const val FLOOR_DB = -66f
        private const val CEIL_DB = -6f

        /** radix-2 FFT in place; the length is a power of two */
        fun fft(re: FloatArray, im: FloatArray) {
            val n = re.size
            var j = 0
            for (i in 1 until n) {
                var bit = n shr 1
                while (j and bit != 0) { j = j xor bit; bit = bit shr 1 }
                j = j or bit
                if (i < j) { var t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t }
            }
            var len = 2
            while (len <= n) {
                val ang = -2 * Math.PI / len; val wr = cos(ang); val wi = sin(ang)
                var s = 0
                while (s < n) {
                    var cr = 1.0; var ci = 0.0
                    for (k in 0 until len / 2) {
                        val a = s + k; val b = a + len / 2
                        val xr = (re[b] * cr - im[b] * ci).toFloat(); val xi = (re[b] * ci + im[b] * cr).toFloat()
                        re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi
                        val t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t
                    }
                    s += len
                }
                len = len shl 1
            }
        }
    }
}
