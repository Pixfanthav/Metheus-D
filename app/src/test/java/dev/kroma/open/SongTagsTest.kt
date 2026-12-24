package dev.kroma.open

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream

class SongTagsTest {
    private val sound = ByteArray(500) { (it * 7).toByte() }.also { it[0] = 0xFF.toByte(); it[1] = 0xFB.toByte() }
    private fun tagged(mp3: ByteArray, title: String, jpeg: ByteArray?) = ByteArrayOutputStream().also { SongTags.write(mp3, title, jpeg, it) }.toByteArray()

    @Test fun theSoundFollowsTheTagUnchanged() {
        val out = tagged(sound, "밤 산책", ByteArray(3000) { 5 })
        assertArrayEquals(sound, out.copyOfRange(SongTags.soundStart(out), out.size))
    }

    @Test fun taggingAgainReplacesTheTag() {
        val once = tagged(sound, "one", ByteArray(100)); val twice = tagged(once, "two", null)
        assertArrayEquals(tagged(sound, "two", null), twice)
    }

    @Test fun nothingToWriteLeavesTheFileAsItWas() { assertArrayEquals(sound, tagged(sound, "", null)) }

    @Test fun fileNames() {
        assertEquals("a b c", SongTags.fileName("a/b:c"))
        assertEquals("", SongTags.fileName("  ..  "))
        assertTrue(SongTags.fileName("가".repeat(200)).length == 60)
    }

    @Test fun autoTitle() {
        assertEquals("Under the streetlight", SongTags.autoTitle("pop", "[Verse]\nUnder the streetlight\nwe wait"))
        assertEquals("lo-fi, piano", SongTags.autoTitle("lo-fi, piano, rain", ""))
    }
}
