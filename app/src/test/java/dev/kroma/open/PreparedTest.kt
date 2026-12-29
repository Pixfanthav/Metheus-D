package dev.kroma.open

import java.io.File
import org.junit.Assert.*
import org.junit.Test

class PreparedTest {
    private val v020 = listOf("kd_anima_mdla51_l12048_fp16_t4096_c512_v5.bin", "kd_klein_d1_mdla51_l12048_k2_o3_fp16_m4096_d3072_v3.bin", "kd_klein_s_mdla51_l12048_k2_o3_fp16_l4160_d3072_v3.bin",
        "kd_vdec_flux2_g0_mdla51_l12048_o3_152x104_0123456789abcdef_v1.bin")
    private val now = listOf("kd_anima_mdla51_l12048_q_t4096_c512_a16_v8.bin", "kd_klein_mdla51_l12048_k2_r_q_m4096_a24_d3072_v6.bin", "kd_vdec_flux2_g0_mdla51_l12048_o3_72x72_0123456789abcdef_v2.bin")

    @Test fun oldAndNow() {
        for (n in v020) assertTrue(n, Prepared.old(n)); for (n in now) { assertFalse(n, Prepared.old(n)); assertTrue(Prepared.isOne(n)) }
        for (n in listOf("weights_b0.f16", "klein.txt", "vdec.w", "kd_notes.txt", "my_kd_anima_v1.bin", "kd_anima_x_v99.bin")) assertFalse(n, Prepared.old(n))
    }
    /** only an earlier version's files go, a fine-tune's folder is its own, nothing else is touched */
    @Test fun drop() {
        val r = File.createTempFile("kdprep", "").apply { delete(); mkdirs() }
        try {
            val dirs = listOf("klein_bundle/engine", "klein_bundle/vae", "custom/mine/engine").map { File(r, it).apply { mkdirs() } }
            for (d in dirs) { for (n in v020 + now + "weights_b0.f16") File(d, n).writeText("abc") }
            assertEquals(3, Prepared.all(r).size)
            val (n, b) = Prepared.dropOld(r); assertEquals(dirs.size * v020.size, n); assertEquals(3L * n, b)
            for (d in dirs) assertEquals((now + "weights_b0.f16").toSet(), d.list()!!.toSet())
        } finally { r.deleteRecursively() }
    }
    /** [Prepared.NOW] is what the engine's sources write */
    @Test fun sameAsTheEngine() {
        val c = File("src/d/cpp").takeIf { it.isDirectory } ?: File("app/src/d/cpp"); val s = c.listFiles()!!.filter { it.extension == "c" || it.extension == "inc" }.associate { it.name to it.readText() }
        val heads = Regex("kd_heads_open\\([^;]*\"(kd_\\w+)\", \"_v(\\d+)\\.bin\"").findAll(s.values.joinToString("\n")).map { it.groupValues[1] to it.groupValues[2].toInt() }.toList()
        assertEquals(setOf("kd_anima" to 8, "kd_klein" to 6), heads.toSet()); for ((k, v) in heads) assertEquals(v, Prepared.NOW[k])
        assertEquals(Prepared.NOW["kd_vdec"], Regex("define KD_VDEC_CACHE_VER (\\d+)").find(s["kd_vdec_mdla.inc"]!!)!!.groupValues[1].toInt())
    }
}
