package dev.kroma.open

import android.content.Context
import java.io.File

/**
 * Where finished pictures wait, picked in Settings:
 *  - kept (default): the app's own files, so a cleaner app, low storage or a start of the app does not take them (the last
 *    pictures of a batch made while the app was away were lost from the cache). Only the newest [max] stay; older ones go.
 *  - temporary: the cache, as before; what was never saved is gone when the app next starts.
 * Pictures put in the gallery or a file are listed in .saved.
 */
internal object Pictures {
    private fun prefs(ctx: Context) = ctx.getSharedPreferences("kroma", Context.MODE_PRIVATE)
    fun kept(ctx: Context) = prefs(ctx).getBoolean("pic_keep", true)
    fun max(ctx: Context) = prefs(ctx).getInt("pic_max", 50)
    const val MIN = 10; const val MAX = 200      // the kept count's slider (Settings)

    /** the album kept out of the phone's gallery (set in the album): Save puts pictures in the app's own files instead */
    fun albumPrivate(ctx: Context) = prefs(ctx).getBoolean("album_private", false)
    fun setAlbumPrivate(ctx: Context, on: Boolean) = prefs(ctx).edit().putBoolean("album_private", on).apply()
    fun albumDir(ctx: Context) = File(ctx.filesDir, "album").apply { mkdirs() }
    /** a name not taken in the private album */
    fun albumTarget(ctx: Context, name: String): File {
        val d = albumDir(ctx); val base = name.substringBeforeLast('.'); var t = File(d, name); var k = 2
        while (t.exists()) t = File(d, "${base}_${k++}.png"); return t
    }

    private fun keepDir(ctx: Context) = File(ctx.filesDir, "pictures")
    private fun tempDir(ctx: Context) = File(ctx.cacheDir, "pictures")
    fun dir(ctx: Context) = (if (kept(ctx)) keepDir(ctx) else tempDir(ctx)).apply { mkdirs() }
    private fun list(ctx: Context) = File(dir(ctx), ".saved")
    private val lock = Any()

    fun saved(ctx: Context): Set<String> = synchronized(lock) { runCatching { list(ctx).readLines().filter { it.isNotBlank() }.toSet() }.getOrDefault(emptySet()) }
    fun markSaved(ctx: Context, f: File) = synchronized(lock) { if (f.name !in saved(ctx)) runCatching { list(ctx).appendText(f.name + "\n") } }
    /** where a picture was saved (the gallery's entry, or the app album's file): the delete button takes that copy too */
    private fun uris(ctx: Context) = File(dir(ctx), ".uris")
    fun setSavedAt(ctx: Context, f: File, u: android.net.Uri) = synchronized(lock) { runCatching { uris(ctx).appendText(f.name + "\t" + u + "\n") } }
    fun savedAt(ctx: Context, f: File): android.net.Uri? = synchronized(lock) { runCatching { uris(ctx).readLines() }.getOrDefault(emptyList())
        .lastOrNull { it.startsWith(f.name + "\t") }?.substringAfter('\t')?.let(android.net.Uri::parse) }

    /** every picture, oldest first */
    fun all(ctx: Context): List<File> = (dir(ctx).listFiles { f -> f.isFile && f.name.endsWith(".png") } ?: emptyArray()).sortedBy { it.lastModified() }

    /** A start: the temporary pictures of the last session go; kept ones stay (and the cache's, from before the setting, move in). */
    fun onStart(ctx: Context) {
        if (kept(ctx)) { move(tempDir(ctx), keepDir(ctx)); trim(ctx) } else tempDir(ctx).deleteRecursively()
    }

    /** the setting changed: this session's pictures move along, the newest [max] of them when they become kept */
    fun setKept(ctx: Context, on: Boolean) {
        prefs(ctx).edit().putBoolean("pic_keep", on).apply()
        if (on) move(tempDir(ctx), keepDir(ctx)) else move(keepDir(ctx), tempDir(ctx))
        trim(ctx)
    }

    private fun move(from: File, to: File) = synchronized(lock) {
        val names = File(from, ".saved").takeIf { it.isFile }?.readLines()?.toSet() ?: emptySet()
        to.mkdirs()
        (from.listFiles() ?: return@synchronized).filter { it.isFile && it.name.endsWith(".png") }.forEach { f ->
            var t = File(to, f.name); var k = 2; while (t.exists()) t = File(to, "${f.nameWithoutExtension}_${k++}.png")
            if (!f.renameTo(t)) runCatching { f.copyTo(t); t.setLastModified(f.lastModified()); f.delete() }
            if (f.name in names) runCatching { File(to, ".saved").appendText(t.name + "\n") }
        }
        File(from, ".saved").delete()
    }

    /** kept pictures past the newest [max]: the oldest go. Returns what was deleted (the screen's lists drop them). */
    fun trim(ctx: Context): List<File> {
        if (!kept(ctx)) return emptyList()
        val all = all(ctx); val over = all.size - max(ctx)
        if (over <= 0) return emptyList()
        return all.take(over).also { delete(ctx, it) }
    }

    /** delete these pictures (and their names in .saved) */
    fun delete(ctx: Context, files: List<File>) = synchronized(lock) {
        files.forEach { it.delete() }
        val gone = files.map { it.name }.toSet()
        runCatching { list(ctx).writeText(saved(ctx).filter { it !in gone }.joinToString("") { it + "\n" }) }
    }
}
