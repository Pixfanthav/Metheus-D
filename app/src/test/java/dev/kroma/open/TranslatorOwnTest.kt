package dev.kroma.open

import org.junit.Assert.assertEquals
import org.junit.Test

class TranslatorOwnTest {
    @Test fun ownWords() {
        fun own(l: String) = Translator.parse(java.io.File("src/main/assets/gloss/$l.tsv").readText())
        val none = emptyList<String>() to emptyMap<String, String>()
        fun g(l: String, s: String) = Translator.glossary(none, own(l), s).joinToString("; ") { it.second }
        assertEquals("dozing off; short bob hair; sunset; classroom", g("ko", "교실 창가에서 졸고 있는 안경 쓴 단발머리 여학생, 노을")); assertEquals("with crossed legs; dress shoes", g("ko", "다리 꼰 여자, 구두를 벗은"))
        assertEquals("alley", g("ko", "지나시다가 만난 고양이, 밤비니까 어두운 골목")); assertEquals("tank top", g("ko", "나시는 흰색")); assertEquals("crop top", g("zh", "露脐装女孩")); assertEquals("dimples", g("zh", "酒窩"))
        for (l in listOf("ko", "zh", "ja")) { val m = own(l); org.junit.Assert.assertTrue(l, m.size > 25); for ((k, v) in m) { org.junit.Assert.assertTrue(k, k.length > 1 && v.isNotBlank() && '|' !in v && k.trim() == k) } }
        val both = Translator.glossary(listOf("니트 모자", "니트") to mapOf("니트 모자" to "beanie", "니트" to "knit"), own("ko"), "니트 모자"); assertEquals(listOf("니트 모자" to "beanie"), both)
    }
}
