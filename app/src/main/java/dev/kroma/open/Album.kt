package dev.kroma.open

import android.app.AlertDialog
import android.app.Dialog
import android.content.ContentUris
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Color
import android.net.Uri
import android.provider.MediaStore
import android.provider.DocumentsContract as DC
import android.util.Size
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.GridLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors

/**
 * The album: the pictures saved to the gallery folder ([Folders.pictures]: Pictures/Kroma or Pictures/Metheus). The app reads its own entries there without a permission (MediaStore gives an
 * app what it wrote), so a picture deleted in the gallery leaves the album too. What the album adds is kept in the app's files
 * (album.json, by file name): the model and LoRAs read once from each picture's settings, a star, and a category picked under a
 * finished picture or in the album ("none" until one is picked).
 */
object AlbumIndex {
    val CATS = listOf("none", "real", "anime", "3d", "other", "nsfw")
    private var file: File? = null
    private var o = JSONObject()
    @Synchronized fun load(ctx: Context) { if (file != null) return
        file = File(ctx.filesDir, "album.json"); o = runCatching { JSONObject(file!!.readText()) }.getOrDefault(JSONObject()) }
    @Synchronized private fun save() { runCatching { file?.writeText(o.toString()) } }
    @Synchronized private fun entry(name: String): JSONObject = o.optJSONObject(name) ?: JSONObject().also { o.put(name, it) }
    @Synchronized fun cat(name: String) = o.optJSONObject(name)?.optString("c", "none")?.ifEmpty { "none" } ?: "none"
    @Synchronized fun setCat(name: String, c: String) { entry(name).put("c", c); save() }
    @Synchronized fun fav(name: String) = o.optJSONObject(name)?.optBoolean("f") == true
    @Synchronized fun setFav(name: String, f: Boolean) { entry(name).put("f", f); save() }
    @Synchronized fun known(name: String) = o.optJSONObject(name)?.has("m") == true
    @Synchronized fun model(name: String) = o.optJSONObject(name)?.optString("m").orEmpty()
    @Synchronized fun loras(name: String): List<String> = o.optJSONObject(name)?.optJSONArray("l")?.let { a -> (0 until a.length()).map { a.getString(it) } } ?: emptyList()
    /** what a picture's settings say: its model (the name before its format) and its LoRAs */
    @Synchronized fun setInfo(name: String, meta: String?) {
        val j = meta?.let { runCatching { JSONObject(it) }.getOrNull() }
        val m = j?.optString("model").orEmpty().substringBefore(" ·").substringBefore(" (").trim()
        val l = j?.optJSONArray("loras")?.let { a -> (0 until a.length()).map { a.getJSONObject(it).optString("name") } }
            ?: listOfNotNull(j?.optString("lora")?.takeIf { it.isNotEmpty() })
        entry(name).put("m", m).put("l", JSONArray(l)); save()
    }
    /** a picture saved under another name (the gallery adds " (1)" when the name is taken) keeps what was set for it */
    @Synchronized fun rename(from: String, to: String) { if (from == to) return; o.optJSONObject(from)?.let { o.put(to, it); o.remove(from); save() } }
}

/**
 * The album's categories as the user set them: up to [MAX], the built-in ones deletable too, and ones of their own ("u:" and the
 * name). A category switched to hidden is kept out of the album's All (and its other filters); its own button still shows it.
 * A picture whose category was deleted reads as uncategorized (its mark stays, so the same name added again brings it back).
 */
internal object AlbumCats {
    const val MAX = 7
    private fun p(ctx: Context) = ctx.getSharedPreferences("kroma", Context.MODE_PRIVATE)
    fun list(ctx: Context): List<String> = p(ctx).getString("album_cats", null)
        ?.let { s -> runCatching { JSONArray(s).let { a -> (0 until a.length()).map { a.getString(it) } } }.getOrNull() } ?: AlbumIndex.CATS
    fun setList(ctx: Context, l: List<String>) = p(ctx).edit().putString("album_cats", JSONArray(l.take(MAX)).toString()).apply()
    fun hidden(ctx: Context): Set<String> = p(ctx).getStringSet("album_hidden", null)?.toSet() ?: emptySet()
    fun setHidden(ctx: Context, c: String, h: Boolean) = p(ctx).edit().putStringSet("album_hidden", if (h) hidden(ctx) + c else hidden(ctx) - c).apply()
    /** a picture's category as the album reads it: a deleted one is uncategorized */
    fun of(ctx: Context, name: String) = AlbumIndex.cat(name).let { if (it == "none" || it in list(ctx)) it else "none" }
}

/** the label of a category */
internal fun MainActivity.catLabel(c: String) = when {
    c == "real" -> tr(R.string.cat_real); c == "anime" -> tr(R.string.cat_anime); c == "3d" -> "3D"; c == "other" -> tr(R.string.cat_other); c == "nsfw" -> "NSFW"
    c.startsWith("u:") -> c.substring(2)
    else -> tr(R.string.cat_none) }
/** the categories a picture can be put in: uncategorized always (to take one off), then the album's */
internal fun MainActivity.cats() = listOf("none") + AlbumCats.list(this).filter { it != "none" }

/** the album's categories: hide each from All, delete, add one of the user's own (up to [AlbumCats.MAX]) */
private fun MainActivity.editCats(done: () -> Unit) {
    val box = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(px(20), px(16), px(20), px(4)) }
    lateinit var redraw: () -> Unit
    redraw = {
        box.removeAllViews()
        val l = AlbumCats.list(this); val hid = AlbumCats.hidden(this)
        box.addView(note(tr(R.string.album_cats_note, AlbumCats.MAX), 12.5f).apply { setPadding(0, 0, 0, px(10)) })
        for (c in l) box.addView(LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
            addView(toggle(catLabel(c), c in hid) { h -> AlbumCats.setHidden(this@editCats, c, h); Logs.add("album category ${if (h) "hidden" else "shown"}"); h }.view,
                LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
            addView(button("\u2715") { AlbumCats.setList(this@editCats, l - c); AlbumCats.setHidden(this@editCats, c, false); Logs.add("album category deleted"); redraw() }
                .apply { minWidth = 0; minimumWidth = 0; contentDescription = tr(R.string.delete); setPadding(px(16), px(8), px(16), px(8)) },
                LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { marginStart = px(8) })
        }, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { bottomMargin = px(8) })
        if (l.size < AlbumCats.MAX) {
            val et = field(android.widget.EditText(this)).apply { hint = tr(R.string.album_cat_new); setSingleLine(); filters = arrayOf(android.text.InputFilter.LengthFilter(12)) }
            box.addView(line(et, button(tr(R.string.album_cat_add)) {
                val n = et.text.toString().trim()
                // a built-in category deleted earlier comes back under its own name (its pictures with it)
                val id = AlbumIndex.CATS.firstOrNull { catLabel(it).equals(n, true) } ?: "u:$n"
                if (n.isNotEmpty() && id !in l) { AlbumCats.setList(this, l + id); Logs.add("album category added"); redraw() }
            }), LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { topMargin = px(4) })
        }
    }
    redraw()
    AlertDialog.Builder(this).setTitle(tr(R.string.album_cats_edit)).setView(ScrollView(this).apply { addView(box) })
        .setPositiveButton("OK", null).setOnDismissListener { done() }.show()
}

internal var albumRefresh: (() -> Unit)? = null
/** a favourite's mark: a red heart */
internal const val STAR = 0xFFFF4D5E.toInt()
internal const val REQ_ALBUM_DELETE = 61
internal const val REQ_ALBUM_TREE = 62

/**
 * The gallery folder, linked once (the system's folder picker, that one folder only): the app sees in it only
 * what this install saved (no photo permission is asked), so after a reinstall the earlier pictures were missing from the album.
 * With the folder linked they all show. Asked once when the album first opens; a button in the album asks again.
 */
internal object KromaTree {
    private fun p(ctx: Context) = ctx.getSharedPreferences("kroma", Context.MODE_PRIVATE)
    fun get(ctx: Context): Uri? = p(ctx).getString("kroma_tree", null)?.let(Uri::parse)
        ?.takeIf { u -> ctx.contentResolver.persistedUriPermissions.any { it.uri == u && it.isReadPermission } }
    fun set(ctx: Context, u: Uri) = p(ctx).edit().putString("kroma_tree", u.toString()).apply()
    fun asked(ctx: Context) = p(ctx).getBoolean("kroma_tree_asked", false)
    fun setAsked(ctx: Context) = p(ctx).edit().putBoolean("kroma_tree_asked", true).apply()
}

/** the system's folder picker, opened at the gallery folder */
internal fun MainActivity.pickKromaFolder() {
    val start = android.provider.DocumentsContract.buildDocumentUri("com.android.externalstorage.documents", "primary:" + Folders.pictures(this))
    @Suppress("DEPRECATION")
    runCatching { startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT_TREE).putExtra(android.provider.DocumentsContract.EXTRA_INITIAL_URI, start)
        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION or Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION), REQ_ALBUM_TREE) }
        .onFailure { Logs.add("album folder pick: ${it.message}") }
}

/** the folder picked: kept (read and write, so the album can delete there too), and the album fills again */
internal fun MainActivity.kromaFolderPicked(u: Uri) {
    runCatching { contentResolver.takePersistableUriPermission(u, Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION) }
        .onFailure { runCatching { contentResolver.takePersistableUriPermission(u, Intent.FLAG_GRANT_READ_URI_PERMISSION) } }
    KromaTree.set(this, u); Logs.add("album folder linked: ${if (u.toString().endsWith(Folders.name(this))) Folders.pictures(this) else "another folder"}")
    albumRefresh?.invoke()
}

/** asked once, the first time the album opens without the folder linked: bring the earlier pictures in, or not */
private fun MainActivity.askKromaFolder(force: Boolean) {
    if (KromaTree.get(this) != null || (!force && KromaTree.asked(this))) return
    KromaTree.setAsked(this)
    AlertDialog.Builder(this).setTitle(tr(R.string.album_old_title)).setMessage(tr(R.string.album_old_msg, Folders.name(this)))
        .setPositiveButton(tr(R.string.album_old_load)) { _, _ -> pickKromaFolder() }
        .setNegativeButton(tr(R.string.album_old_skip)) { _, _ -> Logs.add("album folder: not linked") }.show()
}

/** a picture in the gallery folder (a content uri), or in the app's private album ([file] set, a negative id) */
private class Pic(val id: Long, val uri: Uri, val name: String, val t: Long = 0, val file: File? = null, val doc: Boolean = false)

/** the app's pictures: the gallery folder and the private album (kept out of the gallery), newest first */
private fun MainActivity.albumPics(): List<Pic> {
    val out = ArrayList<Pic>()
    runCatching {
        contentResolver.query(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, arrayOf(MediaStore.Images.Media._ID, MediaStore.Images.Media.DISPLAY_NAME, MediaStore.Images.Media.DATE_ADDED, MediaStore.Images.Media.DATE_TAKEN),
            "${MediaStore.Images.Media.RELATIVE_PATH} LIKE ?", arrayOf(Folders.pictures(this) + "%"), "${MediaStore.Images.Media.DATE_ADDED} DESC")?.use { c ->
            while (c.moveToNext()) { val id = c.getLong(0); out.add(Pic(id, ContentUris.withAppendedId(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, id), c.getString(1) ?: "", c.getLong(3).takeIf { it > 0 } ?: (c.getLong(2) * 1000))) } }
    }.onFailure { Logs.add("album: ${it.message}") }
    // the linked folder's pictures this install did not save (the ones above are in it too: by name, those stay as they are)
    KromaTree.get(this)?.let { tree -> runCatching {
        val have = out.map { it.name }.toHashSet()
        contentResolver.query(DC.buildChildDocumentsUriUsingTree(tree, DC.getTreeDocumentId(tree)),
            arrayOf(DC.Document.COLUMN_DOCUMENT_ID, DC.Document.COLUMN_DISPLAY_NAME, DC.Document.COLUMN_LAST_MODIFIED, DC.Document.COLUMN_MIME_TYPE), null, null, null)?.use { c ->
            while (c.moveToNext()) { val name = c.getString(1) ?: continue
                if (c.getString(3)?.startsWith("image/") != true || name in have) continue
                val id = c.getString(0)
                out.add(Pic(-(1L shl 40) - (id.hashCode().toLong() and 0x7fffffffL), DC.buildDocumentUriUsingTree(tree, id), name, c.getLong(2), doc = true)) } }
    }.onFailure { Logs.add("album folder: ${it.message}") } }
    (Pictures.albumDir(this).listFiles { f -> f.isFile && f.name.endsWith(".png") } ?: emptyArray()).forEach { f ->
        out.add(Pic(-1L - (f.name.hashCode().toLong() and 0x7fffffffL), Uri.fromFile(f), f.name, f.lastModified(), f)) }
    return out.sortedByDescending { it.t }
}

/** a uri another app can open: the private album's files go through the app's FileProvider */
private fun MainActivity.shareable(u: Uri): Uri = if (u.scheme == "file") androidx.core.content.FileProvider.getUriForFile(this, "$packageName.share", File(u.path!!)) else u

/** what a move into the app album waits for: the system's answer to deleting the gallery's copies ([albumMoveInResult]) */
private var moveIn: ((Boolean) -> Unit)? = null
internal const val REQ_ALBUM_MOVE_IN = 63
internal fun MainActivity.albumMoveInResult(ok: Boolean) { val f = moveIn; moveIn = null; f?.invoke(ok) }

/**
 * The gallery folder's pictures moved into the app album, as one step: copied in, then the gallery's deleted (the system asks).
 * Only a yes there makes it a move ([done] true): a no deletes the copies just made, so nothing is doubled -- the copies used to
 * stay with the switch on, and each try made another set.
 */
private fun MainActivity.moveIntoPrivate(pics: List<Pic>, done: (Boolean) -> Unit) {
    val src = pics.filter { it.file == null }
    if (src.isEmpty()) { done(true); return }
    Thread {
        val made = ArrayList<Pair<Pic, File>>()
        for (p in src) runCatching { val t = Pictures.albumTarget(this, p.name)
            contentResolver.openInputStream(p.uri)?.use { i -> t.outputStream().use { o -> i.copyTo(o) } } ?: error("no stream")
            if (p.t > 0) t.setLastModified(p.t); made.add(p to t) }.onFailure { Logs.add("album move in: ${it.message}") }
        Logs.add("album: ${made.size} of ${src.size} copied into the private album")
        val (docs, media) = made.partition { it.first.doc }
        fun finish(ok: Boolean) {
            if (ok) { docs.forEach { runCatching { DC.deleteDocument(contentResolver, it.first.uri) } }; made.forEach { (p, t) -> AlbumIndex.rename(p.name, t.name) } }
            else made.forEach { it.second.delete() }
            Logs.add("album move in ${if (ok) "done" else "undone (the gallery's were kept)"}"); done(ok); albumRefresh?.invoke()
        }
        runOnUiThread {
            if (made.isEmpty()) { done(false); return@runOnUiThread }
            if (media.isEmpty()) { finish(true); return@runOnUiThread }
            moveIn = ::finish
            runCatching { startIntentSenderForResult(MediaStore.createDeleteRequest(contentResolver, media.map { it.first.uri }).intentSender, REQ_ALBUM_MOVE_IN, null, 0, 0, 0) }
                .onFailure { Logs.add("album move in: ${it.message}"); albumMoveInResult(false) }
        }
    }.start()
}
/** the app album's pictures back into the phone's gallery (the gallery folder), each deleted from the app once its copy is there */
private fun MainActivity.moveOutOfPrivate(pics: List<Pic>) {
    val src = pics.mapNotNull { it.file }
    if (src.isEmpty()) return
    Thread {
        val moved = src.count { f -> (exportGallery(f, f.lastModified()) != null).also { if (it) f.delete() } }
        Logs.add("album: $moved of ${src.size} moved back to the gallery")
        runOnUiThread { albumRefresh?.invoke() }
    }.start()
}
private fun MainActivity.metaOf(uri: Uri): String? = runCatching { contentResolver.openInputStream(uri)?.use { PngMeta.read(it.readBytes()) } }.getOrNull()

/** the system's confirmation, then the pictures are gone from the gallery (and the album) */
private fun MainActivity.askDelete(uris: List<Uri>) {
    if (uris.isEmpty()) return
    // the private album's files: the app's own, deleted here after a question (the system's request is for the gallery's)
    val (own, rest) = uris.partition { it.scheme == "file" }
    // the linked folder's: deleted through the folder's grant, after a question (the system's request takes only its own uris)
    val (docs, gallery) = rest.partition { android.provider.DocumentsContract.isDocumentUri(this, it) }
    if (docs.isNotEmpty() && own.isEmpty()) {
        AlertDialog.Builder(this).setTitle(tr(R.string.album_delete_private, docs.size))
            .setPositiveButton(tr(R.string.delete)) { _, _ -> val n = docs.count { runCatching { android.provider.DocumentsContract.deleteDocument(contentResolver, it) }.getOrDefault(false) }
                Logs.add("album: $n of ${docs.size} deleted in the linked folder"); askDelete(gallery); albumRefresh?.invoke() }
            .setNegativeButton(tr(R.string.cancel), null).show()
        return
    }
    if (own.isNotEmpty()) {
        AlertDialog.Builder(this).setTitle(tr(R.string.album_delete_private, own.size))
            .setPositiveButton(tr(R.string.delete)) { _, _ -> own.forEach { File(it.path!!).delete() }; Logs.add("album: ${own.size} private deleted"); askDelete(rest); albumRefresh?.invoke() }
            .setNegativeButton(tr(R.string.cancel), null).show()
        return
    }
    runCatching { val pi = MediaStore.createDeleteRequest(contentResolver, uris)
        startIntentSenderForResult(pi.intentSender, REQ_ALBUM_DELETE, null, 0, 0, 0) }.onFailure { Logs.add("album delete: ${it.message}") }
}
private fun MainActivity.sharePics(uris: List<Uri>) {
    if (uris.isEmpty()) return
    val us = uris.map { shareable(it) }
    val i = if (us.size == 1) Intent(Intent.ACTION_SEND).putExtra(Intent.EXTRA_STREAM, us[0])
            else Intent(Intent.ACTION_SEND_MULTIPLE).putParcelableArrayListExtra(Intent.EXTRA_STREAM, ArrayList(us))
    startActivity(Intent.createChooser(i.setType("image/png").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), null))
}

internal fun MainActivity.openAlbum() {
    AlbumIndex.load(this)
    val dlg = Dialog(this, android.R.style.Theme_Material_NoActionBar_Fullscreen)
    val pool = Executors.newFixedThreadPool(3)
    var pics = albumPics()
    var fav = false; var model = ""; var lora = ""; var cat = ""
    var shown = 60; val picked = LinkedHashSet<Long>()
    var hidden = AlbumCats.hidden(this)
    val cell = (resources.displayMetrics.widthPixels - px(24)) / 3

    val grid = GridLayout(this).apply { columnCount = 3 }
    val scroll = ScrollView(this)
    // the grid fills as it is scrolled (60 at a time, the next ones when the end comes near): a "more" button had to be pressed
    // again and again. A picture's cell keeps its check and heart, set again in place, so a selection does not rebuild the grid
    class Cell(val p: Pic, val box: FrameLayout, val check: View, val star: View)
    val cells = ArrayList<Cell>()
    var list = emptyList<Pic>()
    val empty = note(tr(R.string.album_empty)).apply { gravity = Gravity.CENTER; setPadding(px(16), px(40), px(16), px(40)) }
    val selBar = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; visibility = View.GONE; setPadding(px(8), px(6), px(8), px(10)) }
    val filters = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
    lateinit var fill: () -> Unit
    var oldBtnSync: () -> Unit = {}

    fun matches(p: Pic) = (!fav || AlbumIndex.fav(p.name)) && (model.isEmpty() || AlbumIndex.model(p.name) == model) &&
        (lora.isEmpty() || lora in AlbumIndex.loras(p.name)) &&
        AlbumCats.of(this, p.name).let { c -> if (cat.isEmpty()) c !in hidden else c == cat }

    fun buildFilters() {
        filters.removeAllViews()
        // a gap under each filter row: they touched each other (an extension named addView lost to the member one)
        fun gap(v: View) = filters.addView(v, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { bottomMargin = px(10) })
        gap(chips(listOf(tr(R.string.album_all), tr(R.string.album_favorites)), if (fav) 1 else 0, quiet = true) { fav = it == 1; shown = 60; fill() }.first)
        val ms = pics.map { AlbumIndex.model(it.name) }.filter { it.isNotEmpty() }.distinct().sorted()
        val ls = pics.flatMap { AlbumIndex.loras(it.name) }.filter { it.isNotEmpty() }.distinct().sorted()
        gap(dropdown(tr(R.string.album_model), listOf(tr(R.string.album_all)) + ms, ms.indexOf(model) + 1) { model = if (it == 0) "" else ms[it - 1]; shown = 60; fill() }.first)
        if (ls.isNotEmpty()) gap(dropdown("LoRA", listOf(tr(R.string.album_all)) + ls, ls.indexOf(lora) + 1) { lora = if (it == 0) "" else ls[it - 1]; shown = 60; fill() }.first)
        // the categories as the user set them (All and up to seven: two rows of four), and their editor under them
        val cs = AlbumCats.list(this); hidden = AlbumCats.hidden(this); if (cat.isNotEmpty() && cat !in cs) cat = ""
        gap(chips(listOf(tr(R.string.album_all)) + cs.map { catLabel(it) }, cs.indexOf(cat) + 1, quiet = true, perRow = 4, textSp = 12.5f) { cat = if (it == 0) "" else cs[it - 1]; shown = 60; fill() }.first)
        gap(button(tr(R.string.album_cats_edit)) { editCats { buildFilters(); fill() } }.apply { textSize = 13f; minHeight = px(40); minimumHeight = px(40) })
    }

    lateinit var marks: () -> Unit
    fun selBarSync() {
        selBar.removeAllViews()
        if (picked.isEmpty()) { selBar.visibility = View.GONE; return }
        selBar.visibility = View.VISIBLE
        val chosen = { pics.filter { it.id in picked }.map { it.uri } }
        // the picked pictures' category, all at once (a list of the categories; the album's filters follow at once)
        fun pickCat() { val cs = cats(); val names = pics.filter { it.id in picked }.map { it.name }
            val now = names.map { AlbumIndex.cat(it) }.distinct().singleOrNull()
            AlertDialog.Builder(this).setTitle(tr(R.string.album_category) + " · " + names.size)
                .setSingleChoiceItems(cs.map { catLabel(it) }.toTypedArray(), cs.indexOf(now)) { d, i ->
                    names.forEach { AlbumIndex.setCat(it, cs[i]) }; Logs.add("album category set for ${names.size}"); d.dismiss(); picked.clear(); fill(); marks() }
                .setNegativeButton(tr(R.string.cancel), null).show() }
        // two rows: what is done to the picked ones (delete, share, category), then the picking itself (all, cancel)
        // all of what the filters show, at once: a whole category or model can go in one step
        listOf(listOf(button(tr(R.string.album_delete_n, picked.size)) { askDelete(chosen()) },
                      button(tr(R.string.album_share_n, picked.size)) { sharePics(chosen()) },
                      button(tr(R.string.album_category)) { pickCat() }),
               listOf(button(tr(R.string.album_select_all)) { picked.addAll(list.map { it.id }); marks() },
                      button(tr(R.string.cancel)) { picked.clear(); marks() })).forEachIndexed { r, row ->
            selBar.addView(LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL
                row.forEachIndexed { i, v -> v.setPadding(px(6), px(6), px(6), px(6)); v.fitOneLine(14f)
                    addView(v, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { if (i > 0) marginStart = px(6) }) } },
                LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { if (r > 0) topMargin = px(6) }) }
    }
    marks = { for (c in cells) { val on = c.p.id in picked
        c.check.visibility = if (on) View.VISIBLE else View.GONE; c.star.visibility = if (!on && AlbumIndex.fav(c.p.name)) View.VISIBLE else View.GONE }
        selBarSync() }

    // held and slid: every picture from the one held to the one under the finger is picked (added to what was picked before)
    var anchor = -1; var base = emptySet<Long>()
    fun cellAt(rawX: Float, rawY: Float): Int { val at = IntArray(2); grid.getLocationOnScreen(at)
        val col = ((rawX - at[0]) / cell).toInt().coerceIn(0, 2); val row = ((rawY - at[1]) / cell).toInt().coerceAtLeast(0)
        return (row * 3 + col).coerceIn(0, cells.size - 1) }
    fun append(n: Int) {
        for (p in list.drop(cells.size).take(n)) {
            val iv = ImageView(this).apply { scaleType = ImageView.ScaleType.CENTER_CROP; setBackgroundColor(FIELD) }
            val check = CheckMark(this); val star = StarView(this)
            val box = FrameLayout(this).apply { setPadding(px(2), px(2), px(2), px(2)); addView(iv)
                addView(star, FrameLayout.LayoutParams(px(24), px(24), Gravity.TOP or Gravity.END).apply { setMargins(px(4), px(4), px(4), px(4)) })
                addView(check, FrameLayout.LayoutParams(px(28), px(28), Gravity.TOP or Gravity.END).apply { setMargins(px(4), px(4), px(4), px(4)) }) }
            val c = Cell(p, box, check, star); cells.add(c)
            box.setOnClickListener {
                if (picked.isNotEmpty()) { if (!picked.remove(p.id)) picked.add(p.id); marks() }
                else list.indexOf(p).let { i -> openAlbumPicture(list, i, dlg) { pics = albumPics(); fill() } } }
            box.setOnLongClickListener { v -> base = picked.toSet(); anchor = cells.indexOf(c); picked.add(p.id); marks()
                v.parent?.requestDisallowInterceptTouchEvent(true); v.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS); true }
            box.setOnTouchListener { _, e ->
                if (anchor < 0) return@setOnTouchListener false
                when (e.actionMasked) {
                    android.view.MotionEvent.ACTION_MOVE -> { val i = cellAt(e.rawX, e.rawY)
                        picked.clear(); picked.addAll(base); for (k in minOf(anchor, i)..maxOf(anchor, i)) picked.add(cells[k].p.id); marks()
                        // near the top or the foot of the view the list moves on with the finger
                        val at = IntArray(2); scroll.getLocationOnScreen(at); val y = e.rawY - at[1]
                        if (y > scroll.height - px(80)) scroll.scrollBy(0, px(24)) else if (y < px(80)) scroll.scrollBy(0, -px(24)) }
                    android.view.MotionEvent.ACTION_UP, android.view.MotionEvent.ACTION_CANCEL -> anchor = -1
                }
                true }
            grid.addView(box, GridLayout.LayoutParams().apply { width = cell; height = cell })
            pool.execute { runCatching { p.file?.let { thumbOf(it, cell) }
                ?: (if (p.doc) android.provider.DocumentsContract.getDocumentThumbnail(contentResolver, p.uri, android.graphics.Point(cell, cell), null) else null)
                ?: contentResolver.loadThumbnail(p.uri, Size(cell, cell), null) }.getOrNull()?.let { b -> runOnUiThread { iv.setImageBitmap(b) } } }
        }
        shown = cells.size; marks()
    }
    fill = {
        grid.removeAllViews(); cells.clear(); list = pics.filter(::matches)
        empty.visibility = if (list.isEmpty()) View.VISIBLE else View.GONE
        append(60)
    }
    scroll.setOnScrollChangeListener { v, _, y, _, _ ->
        val bottom = (v as ScrollView).getChildAt(0)?.bottom ?: 0
        if (cells.size < list.size && bottom - (y + v.height) < px(900)) append(60) }

    // the model and LoRAs of pictures not read yet: once, in the background; the filters follow when it is done
    pool.execute {
        var n = 0
        for (p in pics) if (!AlbumIndex.known(p.name)) { AlbumIndex.setInfo(p.name, metaOf(p.uri)); n++ }
        if (n > 0) runOnUiThread { if (dlg.isShowing) { buildFilters(); fill() } }
    }
    albumRefresh = { oldBtnSync(); pics = albumPics(); picked.retainAll(pics.map { it.id }.toSet()); buildFilters(); fill() }

    // kept out of the phone's gallery: Save puts new pictures in the app's own album; the gallery folder's pictures can move in
    // The switch changes only when the question is answered: turning it on with pictures in the gallery asks to move them in
    // (cancel leaves it off); turning it off with pictures in the app album asks whether they go back to the gallery or stay
    // (cancel leaves it on). It used to flip at the tap, with "later" read as yes, and off had no way back for the pictures
    lateinit var priv: Toggle
    fun setPriv(on: Boolean) { Pictures.setAlbumPrivate(this, on); priv.set(on); Logs.add("album private $on") }
    priv = toggle(tr(R.string.album_private), Pictures.albumPrivate(this)) { on ->
        val inGallery = pics.filter { it.file == null }; val inApp = pics.filter { it.file != null }
        when {
            on && inGallery.isNotEmpty() -> { AlertDialog.Builder(this).setMessage(tr(R.string.album_move_in2, inGallery.size))
                .setPositiveButton(tr(R.string.album_move)) { _, _ -> moveIntoPrivate(inGallery) { ok -> if (ok) setPriv(true) } }
                .setNegativeButton(tr(R.string.album_not_now), null).show(); !on }
            !on && inApp.isNotEmpty() -> { AlertDialog.Builder(this).setMessage(tr(R.string.album_move_out, inApp.size))
                .setPositiveButton(tr(R.string.album_move_back)) { _, _ -> setPriv(false); moveOutOfPrivate(inApp) }
                .setNeutralButton(tr(R.string.album_keep_in_app)) { _, _ -> setPriv(false) }
                .setNegativeButton(tr(R.string.cancel), null).show(); !on }
            else -> { Pictures.setAlbumPrivate(this, on); Logs.add("album private $on"); on }
        } }
    // the earlier pictures (the gallery folder's, from before this install): the folder linked once, offered while it is not
    val oldBtn = button(tr(R.string.album_old_button)) { askKromaFolder(true) }.apply { textSize = 13f; minHeight = px(40); minimumHeight = px(40)
        visibility = if (KromaTree.get(this@openAlbum) == null) View.VISIBLE else View.GONE }
    val privRow = column(priv.view, oldBtn,
        note(tr(R.string.album_private_note), 12f).apply { setPadding(px(6), px(2), px(6), px(10)) })
    val head = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL; setPadding(px(16), px(12), px(12), px(6))
        addView(text(tr(R.string.album), 22f, true), LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        addView(button(tr(R.string.close)) { dlg.dismiss() }.apply { minWidth = 0; minimumWidth = 0; minHeight = 0; minimumHeight = 0; textSize = 14f; setPadding(px(16), px(9), px(16), px(9)) }) }
    val body = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(px(10), 0, px(10), px(10))
        addView(privRow); addView(filters); addView(note(tr(R.string.album_note), 12f).apply { setPadding(px(6), px(4), px(6), px(6)) }); addView(empty); addView(grid) }
    dlg.setContentView(LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setBackgroundColor(BG); fitsSystemWindows = true
        addView(head); addView(scroll.apply { addView(body) }, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)); addView(selBar) })
    dlg.setOnDismissListener { albumRefresh = null; pool.shutdownNow() }
    oldBtnSync = { oldBtn.visibility = if (KromaTree.get(this) == null) View.VISIBLE else View.GONE }
    buildFilters(); fill(); dlg.show()
    askKromaFolder(false)
}

/**
 * one album picture on the whole screen: its settings back to the screen, share, star, category, delete. A swipe goes to the
 * next or previous picture of [list] (the album as filtered); the buttons follow the picture shown.
 */
private fun MainActivity.openAlbumPicture(list: List<Pic>, start: Int, album: Dialog, changed: () -> Unit) {
    val dlg = Dialog(this, android.R.style.Theme_Material_NoActionBar_Fullscreen)
    var at = start
    var meta: String? = null
    var load: (Int) -> Unit = {}
    val zoom = ZoomView(this) { step -> val n = at + step; if (n in list.indices) load(n) }
    val info = TextView(this).apply { setTextColor(Color.argb(230, 255, 255, 255)); textSize = 12.5f; setLineSpacing(0f, 1.15f); setPadding(px(14), px(6), px(14), px(2)) }
    val use = primary(tr(R.string.use_these_settings)) { meta?.let { m -> dlg.dismiss(); album.dismiss(); applyPictureMeta(m) } }.apply { visibility = View.GONE }
    val star = button("") {}
    fun name() = list[at].name
    fun starLook() { val f = AlbumIndex.fav(name()); star.text = if (f) "\u2665" else "\u2661"; star.setTextColor(if (f) STAR else INK); star.textSize = 20f }
    star.setOnClickListener { AlbumIndex.setFav(name(), !AlbumIndex.fav(name())); starLook(); changed() }
    val cs = cats()
    // no title in this narrow cell (the value alone, "Uncategorized" or the category's name): a long language pushed the value out
    val (catDd, catSet) = dropdown("", cs.map { catLabel(it) }, cs.indexOf(AlbumIndex.cat(name())).coerceAtLeast(0)) { AlbumIndex.setCat(name(), cs[it]); changed() }
    // the bars' labels on one line, smaller when long (Russian wrapped them and a two-line button was cut off by the baseline alignment)
    val shareBtn = button(tr(R.string.share)) { sharePics(listOf(list[at].uri)) }
    val delBtn = button(tr(R.string.delete)) { dlg.dismiss(); askDelete(listOf(list[at].uri)) }; val closeBtn = button(tr(R.string.close)) { dlg.dismiss() }
    listOf(use, shareBtn, delBtn, closeBtn).forEach { it.setPadding(px(8), px(6), px(8), px(6)); it.fitOneLine(15f) }
    val bar1 = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; isBaselineAligned = false; setPadding(px(10), px(6), px(10), px(4))
        listOf(use, shareBtn, star).forEachIndexed { i, v ->
            addView(v, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, if (i == 0) 1.6f else if (i == 2) 0.6f else 1f).apply { if (i > 0) marginStart = px(8) }) } }
    val bar2 = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; isBaselineAligned = false; setPadding(px(10), px(8), px(10), px(12))
        listOf(catDd, delBtn, closeBtn).forEachIndexed { i, v ->
            addView(v, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, if (i == 0) 1.6f else 1f).apply { if (i > 0) marginStart = px(8) }) } }
    dlg.setContentView(LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setBackgroundColor(Color.BLACK); fitsSystemWindows = true
        addView(FrameLayout(this@openAlbumPicture).apply { addView(zoom) }, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f))
        addView(info); addView(bar1); addView(bar2) })
    zoom.onTap = { info.visibility = if (info.visibility == View.VISIBLE) View.GONE else View.VISIBLE }
    load = { i ->
        at = i; meta = null; use.visibility = View.GONE; info.text = "${i + 1} / ${list.size}"
        starLook(); catSet(cs.indexOf(AlbumIndex.cat(name())).coerceAtLeast(0))
        val uri = list[i].uri
        Thread {
            val dm = resources.displayMetrics
            val b: Bitmap? = runCatching { android.graphics.ImageDecoder.decodeBitmap(android.graphics.ImageDecoder.createSource(contentResolver, uri)) { d, inf, _ ->
                val k = maxOf(1, minOf(inf.size.width / maxOf(1, dm.widthPixels), inf.size.height / maxOf(1, dm.heightPixels))); if (k > 1) d.setTargetSize(inf.size.width / k, inf.size.height / k)
                d.allocator = android.graphics.ImageDecoder.ALLOCATOR_SOFTWARE } }.getOrNull()
            val m = metaOf(uri)
            // a later swipe may have moved on while this one was decoding: only the picture still wanted is shown
            runOnUiThread { if (!dlg.isShowing || at != i) return@runOnUiThread
                b?.let { zoom.show(it) }; meta = m; info.text = "${i + 1} / ${list.size}\n" + pictureInfo(m); use.visibility = if (m != null && !running) View.VISIBLE else View.GONE }
        }.start()
    }
    dlg.show(); load(start)
}

/** a small copy of a private album picture for the grid (the gallery makes these for its own) */
private fun thumbOf(f: File, side: Int): Bitmap? {
    val o = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
    android.graphics.BitmapFactory.decodeFile(f.absolutePath, o)
    var k = 1; while (minOf(o.outWidth, o.outHeight) / (k * 2) >= side) k *= 2
    return android.graphics.BitmapFactory.decodeFile(f.absolutePath, android.graphics.BitmapFactory.Options().apply { inSampleSize = k })
}

/** a picked picture's mark: a bold white check in a filled accent circle, with a thin dark edge to show on any picture */
internal class CheckMark(ctx: Context) : View(ctx) {
    private val fill = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { style = android.graphics.Paint.Style.FILL }
    private val edge = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { color = 0x80000000.toInt(); style = android.graphics.Paint.Style.STROKE }
    private val tick = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; style = android.graphics.Paint.Style.STROKE
        strokeCap = android.graphics.Paint.Cap.SQUARE; strokeJoin = android.graphics.Paint.Join.MITER }
    override fun onDraw(c: android.graphics.Canvas) {
        val s = minOf(width, height).toFloat(); val cx = width / 2f; val cy = height / 2f
        fill.color = Look.accent; edge.strokeWidth = s * 0.05f; tick.strokeWidth = s * 0.14f
        c.drawCircle(cx, cy, s / 2 - edge.strokeWidth, fill); c.drawCircle(cx, cy, s / 2 - edge.strokeWidth, edge)
        fun x(v: Float) = cx + (v - 0.5f) * s
        fun y(v: Float) = cy + (v - 0.5f) * s
        c.drawPath(android.graphics.Path().apply { moveTo(x(0.27f), y(0.52f)); lineTo(x(0.43f), y(0.67f)); lineTo(x(0.74f), y(0.36f)) }, tick)
    }
}

/** a favourite's red heart with a thin dark edge, so it shows on a white picture too */
internal class StarView(ctx: Context) : View(ctx) {
    private val fill = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { color = STAR; style = android.graphics.Paint.Style.FILL }
    private val edge = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { color = 0x80000000.toInt(); style = android.graphics.Paint.Style.STROKE }
    override fun onDraw(c: android.graphics.Canvas) {
        val s = minOf(width, height).toFloat(); val ox = (width - s) / 2f; val oy = (height - s) / 2f
        // two lobes and a point, on a unit square
        fun x(v: Float) = ox + v * s
        fun y(v: Float) = oy + v * s
        val p = android.graphics.Path().apply {
            moveTo(x(0.5f), y(0.88f))
            cubicTo(x(0.12f), y(0.62f), x(0.02f), y(0.40f), x(0.10f), y(0.25f))
            cubicTo(x(0.20f), y(0.07f), x(0.44f), y(0.08f), x(0.5f), y(0.27f))
            cubicTo(x(0.56f), y(0.08f), x(0.80f), y(0.07f), x(0.90f), y(0.25f))
            cubicTo(x(0.98f), y(0.40f), x(0.88f), y(0.62f), x(0.5f), y(0.88f))
            close() }
        edge.strokeWidth = s * 0.07f
        c.drawPath(p, edge); c.drawPath(p, fill)
    }
}
