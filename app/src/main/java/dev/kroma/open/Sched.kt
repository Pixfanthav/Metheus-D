package dev.kroma.open

import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * The noise schedule of a shifted rectified-flow model (Anima). The model was trained on 1000 timesteps t = k / 1000, k = 1..1000,
 * with the sigma of t moved by the shift s: sigma(t) = s t / (1 + (s - 1) t).
 *
 * "simple": the steps take every (1000 / steps)-th of those timesteps from the top, k_i = 1000 - floor(i * 1000 / steps), then
 * the final sigma 0. A first sigma of exactly 1 is moved to sigma(1 - 1e-4): at 1 the data part of x is zero and ER-SDE's
 * lambda = sigma / (1 - sigma) is infinite.
 */
object Sched {
    val NAMES = listOf("simple")

    fun shifted(t: Double, shift: Double) = shift * t / (1.0 + (shift - 1.0) * t)

    fun sigmas(steps: Int, shift: Double = 3.0, @Suppress("UNUSED_PARAMETER") scheduler: String = "simple"): DoubleArray {
        val n = 1000
        val s = DoubleArray(steps + 1)                     // the last stays 0
        for (i in 0 until steps) {
            val k = n - Math.floorDiv(i.toLong() * n, steps.toLong()).toInt()
            s[i] = shifted(k.toDouble() / n, shift)
        }
        if (steps > 0 && s[0] >= 1.0) s[0] = shifted(1.0 - 1e-4, shift)
        return s
    }

    /** The schedule [sampler] runs on: the same for every sampler here. */
    fun forSampler(@Suppress("UNUSED_PARAMETER") sampler: String, steps: Int, shift: Double = 3.0, scheduler: String = "simple") =
        sigmas(steps, shift, scheduler)
}

/**
 * One step of a flow-matching sampler, from the model's denoised estimate D (the data the model predicts at sigma):
 *
 *  - "euler": the straight line from x through D, x' = D + (x - D) sigma' / sigma.
 *  - "er_sde" (the default): the extended reverse-time SDE solver of Cui et al., "Elucidating the Solution Space of Extended
 *    Reverse-Time SDE for Diffusion Models" (2023), in data prediction, up to third order, with the paper's noise scale function
 *    f(x) = x (e^(x^0.3) + 10). Written in the flow model's terms: alpha = 1 - sigma, lambda = sigma / alpha. A step from lambda_s to
 *    lambda_t (r = f(lambda_t) / f(lambda_s)):
 *      x' = (alpha_t / alpha_s) r x + alpha_t (1 - r) D
 *           + alpha_t (dl + f(lambda_t) I1) D'                     (second order; I1 = integral of 1 / f from lambda_t to lambda_s)
 *           + alpha_t (dl^2 / 2 + f(lambda_t) I2) D''              (third order; I2 = integral of (lambda - lambda_s) / f, the same span)
 *           + alpha_t sqrt(lambda_t^2 - lambda_s^2 r^2) z
 *    with dl = lambda_t - lambda_s and D', D'' the divided differences of D over the earlier steps' lambdas. The order grows by
 *    one a step from where the run starts, up to three. The last step (sigma' = 0) returns D.
 *
 * [sig] the sigmas (the last one 0), [i0] the first step that runs (img2img starts part way: no history before it), [noise]
 * fresh unit noise for the stochastic sampler.
 */
class FlowSampler(val name: String, private val sig: DoubleArray, private val i0: Int, private val noise: () -> FloatArray,
                  @Suppress("UNUSED_PARAMETER") shift: Double = 3.0) {
    private var prevD: FloatArray? = null          // D at the previous step
    private var prevD1: FloatArray? = null         // the first divided difference at the previous step
    private val lam = DoubleArray(sig.size) { val s = minOf(sig[it], 1.0 - 1e-6); s / (1.0 - s) }

    /** x at sig[i] -> x at sig[i + 1], given den (the denoised estimate at sig[i]) */
    fun step(x: FloatArray, den: FloatArray, i: Int) {
        val n = x.size
        if (sig[i + 1] == 0.0) { System.arraycopy(den, 0, x, 0, n); prevD = den; return }
        if (name == "euler") {
            val r = (sig[i + 1] / sig[i]).toFloat()
            for (j in 0 until n) x[j] = den[j] + (x[j] - den[j]) * r
            prevD = den; return
        }
        val ls = lam[i]; val lt = lam[i + 1]
        val aS = 1.0 - minOf(sig[i], 1.0 - 1e-6); val aT = 1.0 - sig[i + 1]
        val r = f(lt) / f(ls)
        val c0 = aT / aS * r; val c1 = aT * (1.0 - r)
        for (j in 0 until n) x[j] = (c0 * x[j] + c1 * den[j]).toFloat()

        val order = minOf(3, i - i0 + 1)
        var d1: FloatArray? = null
        val pd = prevD
        if (order >= 2 && pd != null) {
            val dl = lt - ls
            val (i1, i2) = integrals(ls, lt, order >= 3)          // lambda falls along the run: lt < ls
            val h1 = ls - lam[i - 1]
            d1 = FloatArray(n) { ((den[it] - pd[it]) / h1).toFloat() }
            val c2 = aT * (dl + f(lt) * i1)
            for (j in 0 until n) x[j] = (x[j] + c2 * d1[j]).toFloat()
            val pd1 = prevD1
            if (order >= 3 && pd1 != null) {
                val h2 = (ls - lam[i - 2]) / 2.0
                val c3 = aT * (dl * dl / 2.0 + f(lt) * i2)
                for (j in 0 until n) x[j] = (x[j] + c3 * ((d1[j] - pd1[j]) / h2)).toFloat()
            }
        }
        val v = lt * lt - ls * ls * r * r
        val amp = aT * sqrt(if (v.isNaN() || v < 0) 0.0 else v)
        if (amp > 0) { val z = noise(); for (j in 0 until n) x[j] = (x[j] + amp * z[j]).toFloat() }
        prevD1 = d1; prevD = den
    }

    private fun f(l: Double) = l * (exp(l.pow(0.3)) + 10.0)

    /** I1 = integral of 1 / f(l), I2 = integral of (l - ls) / f(l), from lt up to ls, by Simpson's rule */
    private fun integrals(ls: Double, lt: Double, second: Boolean): Pair<Double, Double> {
        val m = 200; val h = (ls - lt) / m
        var a = 0.0; var b = 0.0
        for (k in 0..m) {
            val l = lt + k * h; val w = if (k == 0 || k == m) 1.0 else if (k % 2 == 1) 4.0 else 2.0
            val g = 1.0 / f(l); a += w * g; if (second) b += w * (l - ls) * g
        }
        return a * h / 3.0 to b * h / 3.0
    }
}
