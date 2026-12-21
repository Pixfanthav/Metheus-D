package dev.kroma.open

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class PngMetaTest {
    @Test fun a1111Full() {
        val j = """{"model":"Anima Turbo (for Hexagon v73 NPU, i8)","prompt":"a cat, 1girl","negative":"blurry","seed":42,"steps":10,
            "width":1024,"height":1024,"sampler":"er_sde","scheduler":"simple","cfg":1.0,"shift":3.0,
            "loras":[{"name":"style_v2.safetensors","pct":80}]}"""
        assertEquals("a cat, 1girl <lora:style_v2:0.80>\nNegative prompt: blurry\n" +
            "Steps: 10, Sampler: ER SDE, Schedule type: Simple, CFG scale: 1, Shift: 3.0, Seed: 42, Size: 1024x1024, " +
            "Model: Anima Turbo (for Hexagon v73 NPU i8), Version: Metheus 0.11.1", PngMeta.a1111(j, "0.11.1"))
    }
    @Test fun a1111Plain() {
        assertEquals("고양이\nSteps: 8, CFG scale: 4.5, Seed: 7, Size: 832x1216, Version: Metheus x",
            PngMeta.a1111("""{"prompt":"고양이","steps":8,"cfg":4.5,"seed":7,"width":832,"height":1216}""", "x"))
        assertNull(PngMeta.a1111("""{"seed":1}""", "x"))
    }
    @Test fun twoChunksReadBack() {
        // a minimal PNG: signature + IHDR (13 bytes of data) + IEND
        val ihdr = byteArrayOf(0, 0, 0, 13, 73, 72, 68, 82) + ByteArray(13) + ByteArray(4)
        val png = byteArrayOf(-119, 80, 78, 71, 13, 10, 26, 10) + ihdr + byteArrayOf(0, 0, 0, 0, 73, 69, 78, 68, 0, 0, 0, 0)
        val out = PngMeta.withText(PngMeta.withText(png, "{\"a\":1}"), "p\nSteps: 1", "parameters")
        assertEquals("{\"a\":1}", PngMeta.read(out))
        assertEquals("p\nSteps: 1", PngMeta.read(out, "parameters"))
    }
}
