package dev.kroma.open

import java.io.ByteArrayOutputStream
import java.io.OutputStream

/** A song's title and album art as an ID3v2.3 tag, so other players show them. No Android here: SongTagsTest runs it on a PC. */
object SongTags {
    /** a title as a file name: without the characters file systems refuse, at most 60 characters; "" when nothing is left */
    fun fileName(title: String): String = title.replace(Regex("""[\\/:*?"<>|\p{Cntrl}]"""), " ").replace(Regex("\\s+"), " ")
        .trim().trim('.').trim().let { if (it.length <= 60) it else it.substring(0, if (Character.isHighSurrogate(it[59])) 59 else 60).trim() }

    /** the title a song gets when none was typed: the first sung line, else the start of the style, else "" */
    fun autoTitle(style: String, lyrics: String): String {
        val line = lyrics.lines().map { it.replace(Regex("""\[[^\]]*\]"""), "").trim() }.firstOrNull { l -> l.any { it.isLetter() } }
        return fileName((line ?: style.split(',').take(2).joinToString(", ")).take(40))
    }

    /** where the sound begins in [mp3]: after an ID3v2 tag it already carries */
    fun soundStart(mp3: ByteArray): Int {
        if (mp3.size < 10 || mp3[0] != 'I'.code.toByte() || mp3[1] != 'D'.code.toByte() || mp3[2] != '3'.code.toByte()) return 0
        var n = 0; for (i in 6..9) n = (n shl 7) or (mp3[i].toInt() and 0x7f)
        val footer = if (mp3[5].toInt() and 0x10 != 0) 10 else 0
        return minOf(mp3.size, 10 + n + footer)
    }

    private fun frame(id: String, body: ByteArray): ByteArray {
        val n = body.size                                    // v2.3 frame sizes are plain big-endian
        return id.toByteArray(Charsets.ISO_8859_1) + byteArrayOf((n ushr 24).toByte(), (n ushr 16).toByte(), (n ushr 8).toByte(), n.toByte(), 0, 0) + body
    }

    /** the tag alone; [jpeg] is the front cover */
    fun tag(title: String, jpeg: ByteArray?): ByteArray {
        val frames = ByteArrayOutputStream()
        if (title.isNotEmpty()) frames.write(frame("TIT2", byteArrayOf(1) + title.toByteArray(Charsets.UTF_16)))     // 1: UTF-16 with its BOM
        if (jpeg != null) frames.write(frame("APIC", byteArrayOf(0) + "image/jpeg".toByteArray(Charsets.ISO_8859_1) + byteArrayOf(0, 3, 0) + jpeg))
        if (frames.size() == 0) return ByteArray(0)
        val n = frames.size()                                // the header's size is 7 bits a byte
        return byteArrayOf('I'.code.toByte(), 'D'.code.toByte(), '3'.code.toByte(), 3, 0, 0,
            (n ushr 21 and 0x7f).toByte(), (n ushr 14 and 0x7f).toByte(), (n ushr 7 and 0x7f).toByte(), (n and 0x7f).toByte()) + frames.toByteArray()
    }

    /** [mp3] written to [out] with this tag in place of whatever tag it had */
    fun write(mp3: ByteArray, title: String, jpeg: ByteArray?, out: OutputStream) {
        out.write(tag(title, jpeg)); val from = soundStart(mp3); out.write(mp3, from, mp3.size - from)
    }
}
