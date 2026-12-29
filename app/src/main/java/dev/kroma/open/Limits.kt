package dev.kroma.open

/** What this edition's engine cannot do, in one place: the Dimensity engine runs LoRAs as it goes (no baked copy).
 *  The screen hides these, and every other way in (presets, settings read from a picture, the local API, what an older version kept) is
 *  stopped here too. */
internal object Limits {
    const val LORA = true
    /** a LoRA baked into a copy of the weights: not here, so the choice is not shown */
    const val LORA_BAKE = false
    /** the image models it runs; a file of another one is refused before it is converted */
    val MODELS = setOf("anima", "klein")
    const val SIDE = 1024
    /** the pixels all reference pictures of an edit share: their rows join the picture's in every attention */
    const val REF_AREA = 768 * 768
}
