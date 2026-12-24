package dev.kroma.open

import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** a DoRA in PEFT's format is refused with its reason, not drawn without its magnitude; a plain LoRA is read as before */
class PeftDoraTest {
    private fun file(vararg names: String) = File.createTempFile("peft", ".safetensors").apply { deleteOnExit()
        val h = names.withIndex().joinToString(",", "{", "}") { (i, n) -> "\"$n\":{\"dtype\":\"F16\",\"shape\":[2,2],\"data_offsets\":[${8 * i},${8 * i + 8}]}" }.toByteArray()
        writeBytes(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(h.size.toLong()).array() + h + ByteArray(8 * names.size)) }
    private val p = "transformer.transformer_blocks.0.attn.to_q"
    @Test fun refused() {
        val e = runCatching { LoraImport.detect(file("$p.lora_A.weight", "$p.lora_B.weight", "$p.lora_magnitude_vector")) }.exceptionOrNull()
        assertNotNull(e); assertTrue(e!!.message.orEmpty(), "DoRA" in e.message.orEmpty())
    }
    @Test fun plain() { assertTrue(runCatching { LoraImport.detect(file("$p.lora_A.weight", "$p.lora_B.weight")) }.isSuccess) }
}
