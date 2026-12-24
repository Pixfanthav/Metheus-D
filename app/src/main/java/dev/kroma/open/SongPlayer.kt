package dev.kroma.open

import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.media.MediaPlayer
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.TextView
import androidx.core.content.FileProvider
import java.io.File
import java.nio.ByteOrder
import kotlin.concurrent.thread

/* MainActivity: the songs YuE2 made -- the player (spectrum, play / pause, seek), what each song was made from, the list of
 * earlier ones and sharing. A song is <app folder>/music/<name>.mp3 with <name>.json beside it (from 0.10.0 on). */

internal fun songDir(modelsRoot: File) = File(modelsRoot.parentFile, "music")

/** a name that is not taken: the same seed twice must not replace the earlier song */
internal fun newSongFile(modelsRoot: File, seed: Long, title: String): File {
    val dir = songDir(modelsRoot).apply { mkdirs() }
    val base = SongTags.fileName(title).ifEmpty { "kroma_yue_$seed" }
    var f = File(dir, "$base.mp3"); var k = 2
    while (f.exists() || File(dir, "${f.nameWithoutExtension}.json").exists()) f = File(dir, "${base}_${k++}.mp3")
    return f
}

private fun artFile(song: File) = File(song.parentFile, song.nameWithoutExtension + ".jpg")

private fun inputsFile(song: File) = File(song.parentFile, song.nameWithoutExtension + ".json")

/** what the song was made from, kept beside it: the style, the lyrics ("" for one without words), the seed, the length chip */
internal fun saveSongInputs(song: File, prompt: String, seed: Long, lengthSeconds: Int, title: String) {
    val (style, lyrics) = Yue.split(prompt)
    runCatching {
        inputsFile(song).writeText(org.json.JSONObject().put("style", style).put("lyrics", if (lyrics.removePrefix("[Verse]").trim() == ",") "" else lyrics)
            .put("title", title).put("seed", seed).put("yue_seconds", lengthSeconds).put("app", Look.appName).put("ai_generated", true).toString())
    }.onFailure { Logs.add("song inputs not kept: ${it.message}") }
}

private fun songInputs(song: File) = runCatching { org.json.JSONObject(inputsFile(song).readText()) }.getOrNull()

/** the title, else what the song was before it had one: its style, else the file's name */
private fun songTitle(song: File): String {
    val o = songInputs(song)
    return o?.optString("title")?.takeIf { it.isNotEmpty() } ?: o?.optString("style")?.takeIf { it.isNotEmpty() } ?: song.nameWithoutExtension
}

private fun taggedCopy(song: File, out: java.io.OutputStream) =
    SongTags.write(song.readBytes(), songInputs(song)?.optString("title").orEmpty(), artFile(song).takeIf { it.isFile }?.readBytes(), out)

/**
 * The song's copy in Music/Kroma, with its title and art in it. [create] makes it (a new song); without it only the copy this
 * app made before is written again, so renaming a song does not leave a second one. The app's own file stays as it was made.
 */
internal fun MainActivity.exportSong(song: File, create: Boolean) {
    runCatching {
        val o = songInputs(song)
        val old = o?.optString("music_uri")?.takeIf { it.isNotEmpty() }?.let { android.net.Uri.parse(it) }
        if (old == null && !create) return
        val name = (SongTags.fileName(o?.optString("title").orEmpty()).ifEmpty { song.nameWithoutExtension }) + ".mp3"
        val values = android.content.ContentValues().apply { put(android.provider.MediaStore.Audio.Media.DISPLAY_NAME, name) }
        val uri = old ?: contentResolver.insert(android.provider.MediaStore.Audio.Media.EXTERNAL_CONTENT_URI, values.apply {
            put(android.provider.MediaStore.Audio.Media.MIME_TYPE, "audio/mpeg"); put(android.provider.MediaStore.Audio.Media.RELATIVE_PATH, Folders.music(this@exportSong)) }) ?: return
        contentResolver.openOutputStream(uri, "wt")?.use { taggedCopy(song, it) }
        if (old != null) runCatching { contentResolver.update(uri, values, null, null) }
        else if (o != null) inputsFile(song).writeText(o.put("music_uri", uri.toString()).toString())
    }.onFailure { Logs.add("song not put in Music: ${it.message}") }
}

private fun MainActivity.renameSong(song: File) {
    val et = field(android.widget.EditText(this).apply { setText(songInputs(song)?.optString("title").orEmpty()); setSingleLine(); hint = tr(R.string.song_title_hint) })
    AlertDialog.Builder(this).setTitle(tr(R.string.edit_title)).setView(column(et)).setPositiveButton("OK") { _, _ ->
        runCatching { inputsFile(song).writeText((songInputs(song) ?: org.json.JSONObject()).put("title", et.text.toString().trim().take(80)).toString()) }
        songs.onChange?.invoke()
        thread { exportSong(song, false) }
    }.setNegativeButton(tr(R.string.cancel), null).show()
}

private fun MainActivity.chooseArt(song: File) {
    prefs.edit().putString("art_for", song.absolutePath).apply()
    startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("image/*"), MainActivity.PICK_ART)
}

private fun MainActivity.artMenu(song: File) {
    if (!artFile(song).isFile) { chooseArt(song); return }
    AlertDialog.Builder(this).setTitle(tr(R.string.album_art)).setItems(arrayOf(tr(R.string.art_choose), tr(R.string.art_remove))) { _, i ->
        if (i == 0) chooseArt(song) else { artFile(song).delete(); songs.onChange?.invoke(); thread { exportSong(song, false) } }
    }.show()
}

/** the picked picture, cut square from its middle and scaled to at most 1000, kept beside the song it was picked for */
internal fun MainActivity.setSongArt(uri: android.net.Uri) {
    val song = prefs.getString("art_for", null)?.let { File(it) }?.takeIf { it.isFile } ?: return
    thread {
        runCatching {
            val src = android.graphics.ImageDecoder.createSource(contentResolver, uri)
            val full = android.graphics.ImageDecoder.decodeBitmap(src) { d, info, _ ->
                d.allocator = android.graphics.ImageDecoder.ALLOCATOR_SOFTWARE
                val small = minOf(info.size.width, info.size.height)
                if (small > 1000) d.setTargetSize(info.size.width * 1000 / small, info.size.height * 1000 / small)
            }
            val side = minOf(full.width, full.height)
            val square = android.graphics.Bitmap.createBitmap(full, (full.width - side) / 2, (full.height - side) / 2, side, side)
            artFile(song).outputStream().use { square.compress(android.graphics.Bitmap.CompressFormat.JPEG, 90, it) }
            exportSong(song, false)
        }.onFailure { Logs.add("album art not set: ${it.message}") }
        runOnUiThread { songs.onChange?.invoke() }
    }
}

internal fun mmss(ms: Int) = "%d:%02d".format(ms / 60000, ms / 1000 % 60)

/** The spectrum's frames of one song, filled while it is decoded (the bars show as far as it has come). */
internal class SpectrumData {
    @Volatile private var bytes = ByteArray(Spectrum.BARS * Spectrum.FPS * 60)
    @Volatile var frames = 0
        private set
    fun add(f: ByteArray) {
        if ((frames + 1) * Spectrum.BARS > bytes.size) bytes = bytes.copyOf(bytes.size * 2)
        System.arraycopy(f, 0, bytes, frames * Spectrum.BARS, Spectrum.BARS); frames++
    }
    fun height(frame: Int, bar: Int): Float { val b = bytes; return if (frame < 0 || frame >= frames) 0f else (b[frame * Spectrum.BARS + bar].toInt() and 255) / 255f }
    fun toBytes() = bytes.copyOf(frames * Spectrum.BARS)
    companion object {
        fun of(saved: ByteArray) = SpectrumData().also { d -> for (i in 0 until saved.size / Spectrum.BARS) d.add(saved.copyOfRange(i * Spectrum.BARS, (i + 1) * Spectrum.BARS)) }
    }
}

/** [mp3] decoded to the end and turned into spectrum frames; [wanted] false abandons it. Throws if the file cannot be decoded. */
private fun analyse(mp3: File, into: SpectrumData, wanted: () -> Boolean): Boolean {
    val ex = MediaExtractor(); var codec: MediaCodec? = null
    try {
        ex.setDataSource(mp3.absolutePath)
        val track = (0 until ex.trackCount).first { ex.getTrackFormat(it).getString(MediaFormat.KEY_MIME)!!.startsWith("audio/") }
        val format = ex.getTrackFormat(track); ex.selectTrack(track)
        val c = MediaCodec.createDecoderByType(format.getString(MediaFormat.KEY_MIME)!!).also { codec = it }
        c.configure(format, null, null, 0); c.start()
        var channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT); var floats = false
        var spectrum = Spectrum(format.getInteger(MediaFormat.KEY_SAMPLE_RATE))
        var mono = FloatArray(8192)
        val info = MediaCodec.BufferInfo(); var fed = false
        while (wanted()) {
            if (!fed) {
                val i = c.dequeueInputBuffer(5000)
                if (i >= 0) {
                    val n = ex.readSampleData(c.getInputBuffer(i)!!, 0)
                    if (n < 0) { c.queueInputBuffer(i, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM); fed = true }
                    else { c.queueInputBuffer(i, 0, n, ex.sampleTime, 0); ex.advance() }
                }
            }
            val o = c.dequeueOutputBuffer(info, 5000)
            if (o == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                val f = c.outputFormat; channels = f.getInteger(MediaFormat.KEY_CHANNEL_COUNT); spectrum = Spectrum(f.getInteger(MediaFormat.KEY_SAMPLE_RATE))
                floats = f.containsKey(MediaFormat.KEY_PCM_ENCODING) && f.getInteger(MediaFormat.KEY_PCM_ENCODING) == android.media.AudioFormat.ENCODING_PCM_FLOAT
            } else if (o >= 0) {
                val buf = c.getOutputBuffer(o)!!.order(ByteOrder.nativeOrder()); buf.position(info.offset); buf.limit(info.offset + info.size)
                val n = info.size / (if (floats) 4 else 2) / channels
                if (n > mono.size) mono = FloatArray(n)
                if (floats) { val s = buf.asFloatBuffer(); for (k in 0 until n) { var v = 0f; for (ch in 0 until channels) v += s.get(); mono[k] = v / channels } }
                else { val s = buf.asShortBuffer(); for (k in 0 until n) { var v = 0f; for (ch in 0 until channels) v += s.get() / 32768f; mono[k] = v / channels } }
                spectrum.add(mono, n) { into.add(it) }
                c.releaseOutputBuffer(o, false)
                if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) return true
            }
        }
        return false
    } finally {
        runCatching { codec?.stop() }; runCatching { codec?.release() }; ex.release()
    }
}

/** The bars: white, flat, on one floor. They jump up with the sound and fall back slowly, so they do not flicker. */
internal class SpectrumView(ctx: Context) : View(ctx) {
    private val shown = FloatArray(Spectrum.BARS)
    private val paint = Paint().apply { color = Look.ink }
    private var last = 0L
    /** the frame to head for ([data] null, or not playing: down to the floor); true while any bar still moves */
    fun frame(data: SpectrumData?, at: Int, playing: Boolean): Boolean {
        val now = android.os.SystemClock.uptimeMillis(); val fall = FALL_PER_SECOND * minOf(100L, now - last) / 1000f; last = now
        var moving = false
        for (i in shown.indices) {
            val want = if (playing && data != null) data.height(at, i) else if (data != null && at < data.frames) data.height(at, i) else 0f
            val v = maxOf(want, shown[i] - fall)
            if (Math.abs(v - shown[i]) > 0.002f) moving = true
            shown[i] = v
        }
        invalidate(); return moving || playing
    }
    override fun onDraw(c: Canvas) {
        val slot = width.toFloat() / shown.size; val gap = slot * 0.28f; val floor = 2f * resources.displayMetrics.density
        for (i in shown.indices) {
            val h = floor + shown[i] * (height - floor)
            c.drawRect(i * slot + gap / 2, height - h, (i + 1) * slot - gap / 2, height.toFloat(), paint)
        }
    }
    private companion object { const val FALL_PER_SECOND = 1.8f }
}

/** the round play / pause button, drawn (the text symbols look different on every phone) */
internal class PlayButton(ctx: Context, private val fill: Int) : View(ctx) {
    var playing = false
        set(v) { if (field != v) { field = v; invalidate() } }
    private val disc = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = fill }
    private val mark = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Look.onAccent }
    override fun onDraw(c: Canvas) {
        val cx = width / 2f; val cy = height / 2f; val r = minOf(cx, cy)
        c.drawCircle(cx, cy, r, disc)
        if (playing) { c.drawRect(cx - r * 0.30f, cy - r * 0.36f, cx - r * 0.08f, cy + r * 0.36f, mark); c.drawRect(cx + r * 0.08f, cy - r * 0.36f, cx + r * 0.30f, cy + r * 0.36f, mark) }
        else c.drawPath(Path().apply { moveTo(cx - r * 0.22f, cy - r * 0.38f); lineTo(cx + r * 0.40f, cy); lineTo(cx - r * 0.22f, cy + r * 0.38f); close() }, mark)
    }
}

/**
 * The player's state, which outlives the screen (a rebuilt screen gets new views on the same song): the loaded song, the
 * system player and the spectrum. All of it is used from the UI thread; only the decoding runs beside it.
 */
internal class Songs {
    var file: File? = null
    var player: MediaPlayer? = null
    var spectrum: SpectrumData? = null
    @Volatile var asked = 0                        // the newest load: an older decoding sees it is not wanted
    /** redraws the controls of the screen now up (null while none is) */
    var onChange: (() -> Unit)? = null

    /** stops the sound if there is any; the screen is told only then (this is called on every redraw of the picture screens) */
    fun pause() { if (playing) { runCatching { player?.pause() }; onChange?.invoke() } }
    val playing get() = runCatching { player?.isPlaying == true }.getOrDefault(false)
    val position get() = runCatching { player?.currentPosition ?: 0 }.getOrDefault(0)
    val duration get() = runCatching { player?.duration ?: 0 }.getOrDefault(0)
    fun release() { asked++; runCatching { player?.release() }; player = null; file = null; spectrum = null }
}

/** [f] put in the player, stopped at its start (nothing plays by itself) */
internal fun MainActivity.loadSong(f: File) {
    if (songs.file == f && songs.player != null) { songs.onChange?.invoke(); return }
    songs.release()
    val p = runCatching { MediaPlayer().apply { setDataSource(f.absolutePath); prepare() } }
        .onFailure { Logs.add("song not opened: ${it.message}") }.getOrNull() ?: run { songs.onChange?.invoke(); return }
    p.setOnCompletionListener { runCatching { it.seekTo(0) }; songs.onChange?.invoke() }
    songs.file = f; songs.player = p
    val mine = songs.asked
    // the spectrum: from the cache when this song was worked out before, else decoded now, showing as it comes
    val cache = File(File(cacheDir, "spectrum").apply { mkdirs() }, "${f.nameWithoutExtension}_${f.length()}_${f.lastModified()}_${Spectrum.BARS}.bin")
    val saved = runCatching { cache.takeIf { it.isFile }?.readBytes() }.getOrNull()
    if (saved != null) songs.spectrum = SpectrumData.of(saved)
    else {
        val data = SpectrumData(); songs.spectrum = data
        thread(name = "spectrum") {
            val t0 = System.currentTimeMillis()
            runCatching { analyse(f, data) { songs.asked == mine } }
                .onSuccess { done -> if (done) { Logs.add("song spectrum: ${data.frames / Spectrum.FPS}s of sound in ${(System.currentTimeMillis() - t0) / 1000.0}s"); runCatching { cache.writeBytes(data.toBytes()) } } }
                .onFailure { Logs.add("song spectrum not made: ${it.message}") }
        }
    }
    songs.onChange?.invoke()
}

/** The YuE2 screen's part for songs: the player of the loaded one (hidden while there is none) and the list of earlier ones. */
internal fun MainActivity.songPanel(): View {
    val bars = SpectrumView(this)
    val play = PlayButton(this, ACCENT).apply { isClickable = true; isFocusable = true; contentDescription = tr(R.string.play_the_song)
        foreground = ripple(android.graphics.drawable.ColorDrawable(Color.TRANSPARENT), 24) }
    val seek = SeekBar(this).apply {
        progressTintList = ColorStateList.valueOf(INK); thumbTintList = ColorStateList.valueOf(INK)
        progressBackgroundTintList = ColorStateList.valueOf(Look.trackOff); splitTrack = false }
    val time = note("", 12f)
    var dragging = false
    val title = note("", 13f).apply { maxLines = 2; ellipsize = android.text.TextUtils.TruncateAt.END }
    val art = android.widget.ImageView(this).apply { scaleType = android.widget.ImageView.ScaleType.CENTER_CROP
        setOnClickListener { songs.file?.let { artMenu(it) } } }
    var artShown = ""                                       // the art file and its time: decoded again only when it changes
    val rename = button(tr(R.string.edit_title)) { songs.file?.let { renameSong(it) } }
    val artButton = button(tr(R.string.album_art)) { songs.file?.let { artMenu(it) } }
    val share = button(tr(R.string.share_song)) { shareSong() }
    val use = button(tr(R.string.use_song_inputs)) { songs.file?.let { useSongInputs(it) } }
    val controls = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
        addView(play, LinearLayout.LayoutParams(px(46), px(46)))
        addView(seek, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginStart = px(4) })
        addView(time) }
    val player = card(art, title, bars.apply { minimumHeight = px(92) }, controls, row(rename, artButton), share, use)
    art.layoutParams = LinearLayout.LayoutParams(px(200), px(200)).apply { gravity = Gravity.CENTER_HORIZONTAL; bottomMargin = px(10) }
    bars.layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, px(92)).apply { bottomMargin = px(10) }
    val past = button(tr(R.string.past_songs)) { songList() }
    val box = stack(0, 10, arrayOf(player, past))
    // while a bar moves or the song plays the view is redrawn every screen frame; at rest it is left alone
    val tick = object : Runnable {
        override fun run() {
            if (!bars.isAttachedToWindow) return
            val playing = songs.playing
            val at = songs.position
            play.playing = playing
            if (!dragging) seek.progress = at
            time.text = mmss(if (dragging) seek.progress else at) + " / " + mmss(songs.duration)
            if (bars.frame(songs.spectrum, at * Spectrum.FPS / 1000, playing) && bars.isShown) bars.postOnAnimation(this)
            else if (songs.spectrum != null && bars.isShown) bars.postDelayed(this, 250)     // still being worked out, or paused
        }
    }
    fun redraw() {
        val f = songs.file
        player.visibility = if (f != null) View.VISIBLE else View.GONE
        past.visibility = if ((songDir(models.root).listFiles { x -> x.extension == "mp3" }?.size ?: 0) > 0) View.VISIBLE else View.GONE
        if (f != null) {
            title.text = songTitle(f)
            seek.max = songs.duration
            use.visibility = if (songInputs(f)?.has("style") == true) View.VISIBLE else View.GONE
            val a = artFile(f); val now = if (a.isFile) "${a.path}|${a.lastModified()}" else ""
            if (now != artShown) { artShown = now; art.setImageBitmap(if (now.isEmpty()) null else android.graphics.BitmapFactory.decodeFile(a.path)) }
            art.visibility = if (now.isEmpty()) View.GONE else View.VISIBLE
        }
        bars.removeCallbacks(tick); bars.post(tick)
    }
    play.setOnClickListener {
        val p = songs.player ?: return@setOnClickListener
        runCatching { if (p.isPlaying) p.pause() else p.start() }.onFailure { Logs.add("song not played: ${it.message}") }
        play.contentDescription = tr(if (songs.playing) R.string.pause_the_song else R.string.play_the_song)
        redraw()
    }
    seek.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
        override fun onProgressChanged(b: SeekBar?, v: Int, u: Boolean) { if (u) time.text = mmss(v) + " / " + mmss(songs.duration) }
        override fun onStartTrackingTouch(b: SeekBar?) { dragging = true }
        override fun onStopTrackingTouch(b: SeekBar?) { dragging = false; runCatching { songs.player?.seekTo(seek.progress.toLong(), MediaPlayer.SEEK_CLOSEST) }; redraw() }
    })
    bars.addOnAttachStateChangeListener(object : View.OnAttachStateChangeListener {
        override fun onViewAttachedToWindow(v: View) { redraw() }
        override fun onViewDetachedFromWindow(v: View) { bars.removeCallbacks(tick) }
    })
    songs.onChange = { redraw() }
    redraw()
    return box
}

/** the songs in the app's folder, the newest first; a tap puts one in the player */
private fun MainActivity.songList() {
    val files = songDir(models.root).listFiles { x -> x.extension == "mp3" }?.sortedByDescending { it.lastModified() } ?: emptyList()
    if (files.isEmpty()) return
    var dlg: AlertDialog? = null
    val list = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(px(14), px(8), px(14), px(14)) }
    val day = java.text.SimpleDateFormat("MM-dd HH:mm", java.util.Locale.US)
    val rows = files.map { f ->
        val label = songTitle(f)
        val sub = TextView(this).apply { text = day.format(java.util.Date(f.lastModified())); textSize = 12f; setTextColor(MUTED) }
        list.addView(LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; setPadding(px(14), px(10), px(14), px(10)); isClickable = true; isFocusable = true
            background = ripple(round(if (f == songs.file) FIELD else Color.TRANSPARENT, 12).apply { setStroke(px(1), FIELD) }, 12)
            addView(TextView(this@songList).apply { text = label; textSize = 15f; setTextColor(INK); maxLines = 2; ellipsize = android.text.TextUtils.TruncateAt.END })
            addView(sub)
            setOnClickListener { dlg?.dismiss(); loadSong(f) }
        }, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { topMargin = px(6) })
        f to sub
    }
    dlg = AlertDialog.Builder(this).setTitle(tr(R.string.past_songs)).setView(ScrollView(this).apply { addView(list) }).setNegativeButton(tr(R.string.close), null).show()
    dlg.window?.setBackgroundDrawable(round(CARD, 20))
    // the lengths, read off the UI thread (each file is opened)
    thread {
        for ((f, sub) in rows) {
            val ms = runCatching { MediaMetadataRetriever().let { r -> try { r.setDataSource(f.absolutePath); r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toInt() } finally { r.release() } } }.getOrNull() ?: continue
            runOnUiThread { sub.text = day.format(java.util.Date(f.lastModified())) + "  ·  " + mmss(ms) }
        }
    }
}

/** the song's style, lyrics and seed back in the boxes */
private fun MainActivity.useSongInputs(f: File) {
    if (running) return
    val o = songInputs(f)?.takeIf { it.has("style") } ?: run { status(tr(R.string.song_no_inputs)); return }
    prefs.edit().putString("yue_style", o.optString("style")).putString("lyrics", o.optString("lyrics")).putString("model", "yue")
        .putInt("yue_seconds", o.optInt("yue_seconds", 0)).putString("song_title", o.optString("title")).apply()
    if (o.has("seed")) pendingSeed = o.optLong("seed")
    route()
    status(tr(R.string.song_inputs_loaded))
}

/** the song to another app, as a copy in the cache (the one folder the app shares files from) */
private fun MainActivity.shareSong() {
    val f = songs.file ?: return
    runCatching {
        val dir = File(cacheDir, "share").apply { mkdirs() }
        dir.listFiles()?.forEach { it.delete() }                   // the earlier copies, made only for sharing
        val copy = File(dir, SongTags.fileName(songInputs(f)?.optString("title").orEmpty()).ifEmpty { f.nameWithoutExtension } + ".mp3")
        copy.outputStream().use { taggedCopy(f, it) }
        val uri = FileProvider.getUriForFile(this, "$packageName.share", copy)
        startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).setType("audio/mpeg").putExtra(Intent.EXTRA_STREAM, uri).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), tr(R.string.share_song)))
    }.onFailure { Logs.add("song not shared: ${it.message}") }
}
