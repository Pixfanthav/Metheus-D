package dev.kroma.open

import kotlin.math.roundToInt
import android.app.Activity
import android.app.AlertDialog
import android.content.ContentValues
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Typeface
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import androidx.core.content.FileProvider
import java.io.File
import kotlin.concurrent.thread

/** the fewest steps the slider offers */
private const val MIN_STEPS = 1

/**
 * One screen at a time, built in code: the first-run agreement, the model download for this phone's chip,
 * then generation, for whichever model is picked (Anima or FLUX.2 Klein 4B): prompt,
 * steps, seed, aspect ratio, repeat count, LoRAs, and a start picture where the model takes one.
 */
class MainActivity : Activity() {
    lateinit var models: Models
    val prefs by lazy { getSharedPreferences("kroma", MODE_PRIVATE) }
    /** debug builds only: the screens on a phone that cannot run the models (to look at the layout and the wording), as an 8 Gen 2 */
    internal val uiPreview by lazy { BuildConfig.DEBUG && Chip.detect() == null && prefs.getBoolean("ui_preview", false) }
    val chip by lazy { Chip.detect() ?: Chip.GEN2.takeIf { uiPreview } }
    @Volatile internal var running = false
    @Volatile internal var trSource: String? = null; @Volatile internal var trText: String? = null   // this run's prompt as written and as PLaMo translated it (Translator)
    @Volatile internal var stopRequested = false
    /** the step the picture being made is at (0 on), -1 before its first; and its steps: the stop button's choice */
    @Volatile internal var stepNow = -1
    @Volatile internal var stepsNow = 0
    internal var lastBitmap: Bitmap? = null
    internal var lastFile: File? = null                 // the picture on screen, as a PNG in the app's cache: what Share sends
    internal val pending = ArrayList<File>()            // finished pictures not in the gallery yet: Save puts them there
    internal val shots = ArrayList<Pair<File, String?>>() // this session's pictures (and their PNG text), paged under the picture
    internal var shotAt = -1                            // which of them is on screen
    internal lateinit var pager: LinearLayout; internal lateinit var pagerTv: TextView; internal lateinit var saveAllBtn: Button
    internal lateinit var saveBtn: Button
    internal lateinit var tempTv: TextView
    internal var graph: Graph.G? = null                 // the node graph on screen (extended mode), null on the plain screen
    internal var graphView: GraphView? = null           // its view: which node is at work, and the last picture in the Image node
    internal var afterRun: (() -> Unit)? = null         // run once after a generation that made pictures (the graph's upscale)
    // the seed of the latest picture, kept across launches: "Fixed" puts it in the seed box
    internal var lastSeed: Long? = null
        get() = field ?: prefs.getLong("last_seed", -1L).takeIf { it >= 0 }
    internal var reportTv: TextView? = null             // "Report this picture": shown under a finished picture
    internal var lastScore = -1f                        // the content filter's score for the picture on screen
    internal var loraBtn: Button? = null                // "LoRA: <name> · 80%" on the main screen; opens the LoRA list
    internal var graphImageNode = 0                     // the Start image node a picked picture goes to
    internal var imgStartBtn: Button? = null            // Anima: img2img's start picture; Klein: its references
    internal var denoiseBtn: View? = null               // and how much of it is redrawn
    /** the start picture(s) as small thumbnails under their button: what was picked is seen */
    internal var startThumbs: LinearLayout? = null
    /** fills [startThumbs] from the files the current model takes; hidden when there are none */
    internal fun startThumbsRefresh() {
        val box = startThumbs ?: return; box.removeAllViews()
        val files = imgRefs()
        val hh = if (files.size <= 1) px(280) else px(150)      // a single start picture is looked at, references are a row
        for (f in files) thumbOf(f, hh)?.let { b -> box.addView(ImageView(this).apply {
            setImageBitmap(b); adjustViewBounds = true; maxHeight = hh; maxWidth = if (files.size <= 1) px(520) else px(160); setPadding(0, 0, px(8), 0) }) }
        box.visibility = if (box.childCount > 0) View.VISIBLE else View.GONE
    }
    /** a small copy of a picture file (about [h] pixels high), decoded subsampled */
    internal fun thumbOf(f: File, h: Int): android.graphics.Bitmap? = runCatching {
        val o = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }; android.graphics.BitmapFactory.decodeFile(f.absolutePath, o)
        var s = 1; while (o.outHeight / (s * 2) >= h) s *= 2
        android.graphics.BitmapFactory.decodeFile(f.absolutePath, android.graphics.BitmapFactory.Options().apply { inSampleSize = s })
    }.getOrNull()
    /** a picked photo turned upright: a camera's JPEG keeps its rotation in EXIF, which BitmapFactory ignores (a portrait photo went
     *  in on its side once); rewritten in place as a JPEG only when it has one */
    internal fun upright(f: File) { runCatching {
        val r = android.media.ExifInterface(f.absolutePath).getAttributeInt(android.media.ExifInterface.TAG_ORIENTATION, android.media.ExifInterface.ORIENTATION_NORMAL)
        val m = android.graphics.Matrix()
        when (r) { android.media.ExifInterface.ORIENTATION_ROTATE_90 -> m.postRotate(90f); android.media.ExifInterface.ORIENTATION_ROTATE_180 -> m.postRotate(180f)
                   android.media.ExifInterface.ORIENTATION_ROTATE_270 -> m.postRotate(270f); android.media.ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.postScale(-1f, 1f)
                   android.media.ExifInterface.ORIENTATION_FLIP_VERTICAL -> m.postScale(1f, -1f)
                   android.media.ExifInterface.ORIENTATION_TRANSPOSE -> { m.postRotate(90f); m.postScale(-1f, 1f) }
                   android.media.ExifInterface.ORIENTATION_TRANSVERSE -> { m.postRotate(270f); m.postScale(-1f, 1f) }
                   else -> return }
        val b = android.graphics.BitmapFactory.decodeFile(f.absolutePath) ?: return
        val u = android.graphics.Bitmap.createBitmap(b, 0, 0, b.width, b.height, m, true); b.recycle()
        f.outputStream().use { o -> u.compress(android.graphics.Bitmap.CompressFormat.JPEG, 95, o) }; u.recycle()
        Logs.add("start image turned upright (EXIF $r)")
    }.onFailure { Logs.add("start image upright: ${it.message}") } }
    internal fun imgStart() = File(cacheDir, "img_start.img")
    /** Klein's reference pictures: the start image and up to two more (a multiple pick) */
    internal fun imgRefs() = listOf(imgStart(), File(cacheDir, "img_ref2.img"), File(cacheDir, "img_ref3.img")).filter { it.isFile }
    /** the start picture's button: img2img's start for Anima, the reference to edit for FLUX.2 Klein (KleinGen.Ref) */
    internal fun startLabel(): String = if (loraModel.startsWith("klein"))
        (if (imgStart().isFile) tr(R.string.reference_pictures_edit_d).format(imgRefs().size)
         else tr(R.string.reference_pictures_edit_none_up_to))
        else if (imgStart().isFile) tr(R.string.start_image_set)
        else tr(R.string.start_image_none_text_to_image)
    internal fun denoisePct() = prefs.getInt("denoise", 60)
    internal var maskBtn: Button? = null                // inpaint: the mask painted on the start picture
    internal var fitBtn: View? = null                   // cut the picture to the frame, or fit it in and draw the rest (outpaint)
    internal fun imgMask() = File(cacheDir, "img_mask.png")
    internal fun imgFit() = prefs.getBoolean("img_fit", false)
    internal var negEt: EditText? = null                // the extended mode's negative prompt box (shows the current model's negative)
    internal var loraModel = "anima"                    // the model the main screen shows, which is whose LoRAs are listed
    /** rebuilds the extended settings in place (set by the drawer): a model change must not leave the last model's sampler shown */
    internal var extRefill: (() -> Unit)? = null
    internal lateinit var memTv: TextView               // free memory, shown for the model whose speed depends on it
    internal var lastMeta: String? = null
    /** a seed for the seed box when the screen is next built (a picture's settings read back: MainSettings.applyPictureMeta) */
    internal var pendingSeed: Long? = null

    internal lateinit var statusTv: TextView
    internal lateinit var bar: ProgressBar
    /** one cell per block while a model is converted or a LoRA baked into the weights */
    internal lateinit var grid: BlockGrid
    internal lateinit var lockTv: TextView      // shown while generating: a locked screen puts the app on the slow cores
    internal lateinit var askTv: TextView       // after the first couple of pictures on a trial chip: offers to send the log
    internal lateinit var img: ImageView
    internal lateinit var goBtn: Button
    internal var extraBtns = listOf<Button>()
    /** What the system back gesture does on the current screen (null = leave the app). */
    internal var onBack: (() -> Unit)? = null
    @Deprecated("the simple back hook is enough for one activity") override fun onBackPressed() { onBack?.invoke() ?: super.onBackPressed() }

    override fun onSaveInstanceState(out: Bundle) {
        super.onSaveInstanceState(out)
        out.putStringArrayList("pending", synchronized(pending) { ArrayList(pending.map { it.absolutePath }) })
        lastFile?.let { out.putString("last", it.absolutePath) }
        lastMeta?.let { out.putString("last_meta", it) }      // the picture's settings: the viewer's information and "use these settings"
    }

    internal val dp get() = resources.displayMetrics.density
    internal fun px(v: Int) = (v * dp).toInt()

    override fun onCreate(savedInstanceState: Bundle?) {
        // the light look: its platform theme (the dialogs, the window behind the first frame) before anything is drawn
        Look.load(this); setTheme(Look.style)
        super.onCreate(savedInstanceState)
        // through decorView, which makes the window's decor first: window.insetsController before it exists threw (a NullPointerException
        // in PhoneWindow) and the app closed on every start once the light look was on
        if (Look.light && Build.VERSION.SDK_INT >= 30) window.decorView.windowInsetsController?.setSystemBarsAppearance(
            android.view.WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or android.view.WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS,
            android.view.WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or android.view.WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS)
        else if (Look.light) @Suppress("DEPRECATION") { window.decorView.systemUiVisibility = View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR or View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR }
        Logs.init(this); Lang.load(this); models = Models(this)
        LoraBrowse.apiKey = prefs.getString("civitai_key", null)
        // debug builds only: a files/no_filter marker turns the prompt and picture checks off
        Safety.off = BuildConfig.DEBUG && File(filesDir, "no_filter").exists()
        Advanced.init(this); Advanced.defaultsOf = { Custom.defaults(models.root, it) }
        // pictures of the last session that were never saved; not on a recreate (the light/dark switch), which is this session
        if (savedInstanceState == null) File(cacheDir, "pictures").deleteRecursively()
        // a recreate (the light/dark switch): the pictures not saved yet and the one on screen are this session's, kept by path
        else {
            savedInstanceState.getStringArrayList("pending")?.map(::File)?.filter { it.isFile }?.let { synchronized(pending) { pending.addAll(it) } }
            lastFile = savedInstanceState.getString("last")?.let(::File)?.takeIf { it.isFile }
            lastBitmap = lastFile?.let { runCatching { android.graphics.BitmapFactory.decodeFile(it.absolutePath) }.getOrNull() }
            lastMeta = savedInstanceState.getString("last_meta")?.takeIf { lastFile != null }
        }
        Thread.setDefaultUncaughtExceptionHandler { _, e -> Logs.add("CRASH ${e.stackTraceToString().take(4000)}"); android.os.Process.killProcess(android.os.Process.myPid()) }
        // only when not granted yet: asking again opened the system's permission screen over the app for a moment on every start (a flicker)
        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS) != android.content.pm.PackageManager.PERMISSION_GRANTED) requestPermissions(arrayOf(android.Manifest.permission.POST_NOTIFICATIONS), 1)
        route()
        // a recreate (the light/dark switch) keeps the launch intent: running the debug hooks again would repeat its test job
        if (savedInstanceState == null) Hooks.onStart?.invoke(this)
    }

    internal fun route() = when {
        !prefs.contains("lang") -> language()
        !prefs.getBoolean("agreed_terms_2", false) -> gate()
        chip == null -> unsupported()
        !models.ready(chip!!) && !prefs.getBoolean("setup_later", false) -> setup()
        else -> main()
    }

    // ---------------------------------------------------------------- small view helpers
    // the dark or the light set (Look), read each time a view is made: a switch recreates the activity
    internal val BG get() = Look.bg; internal val CARD get() = Look.card; internal val FIELD get() = Look.field
    internal val INK get() = Look.ink; internal val MUTED get() = Look.muted; internal val ACCENT get() = Look.accent   // the icon's orange
    internal fun round(color: Int, r: Int = 14) = android.graphics.drawable.GradientDrawable().apply { setColor(color); cornerRadius = px(r).toFloat() }
    internal fun stack(pad: Int, gap: Int, views: Array<out View>) = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL; setPadding(px(pad), px(pad), px(pad), px(pad))
        views.forEachIndexed { i, v -> addView(v, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { if (i < views.size - 1) bottomMargin = px(gap) }) }
    }
    internal fun column(vararg views: View) = stack(18, 14, views)
    /** A rounded panel that groups related controls. */
    internal fun card(vararg views: View) = stack(16, 10, views).apply { background = round(CARD, 18) }
    /** One scroll view for the app's life: a new screen replaces what is in it (making a new one each time blanked the window for a
     *  frame -- a flicker on every switch -- and threw the scroll position away). The same screen rebuilt keeps its place. */
    internal var rootScroll: ScrollView? = null
    internal var shownKind = ""
    /** set just before [show] by a screen that is rebuilt in place (the main one), so it keeps its scroll position */
    internal var nextKind = ""
    internal fun show(content: View) {
        val kind = nextKind; nextKind = ""
        val sv = rootScroll ?: ScrollView(this).apply { fitsSystemWindows = true; setBackgroundColor(BG) }.also { rootScroll = it; setContentView(it) }
        val y = if (kind.isNotEmpty() && kind == shownKind) sv.scrollY else 0; shownKind = kind
        sv.removeAllViews(); sv.addView(content)
        if (y > 0) sv.post { sv.scrollTo(0, y) }
    }
    internal fun text(s: String, size: Float = 15f, bold: Boolean = false) = TextView(this).apply {
        text = s; textSize = size; setTextColor(INK); if (bold) setTypeface(typeface, Typeface.BOLD); setLineSpacing(0f, 1.2f)
    }
    /** Secondary text: captions, hints, figures. */
    internal fun note(s: String, size: Float = 13f) = text(s, size).apply { setTextColor(MUTED) }
    internal fun styled(b: Button, fill: Int, ink: Int) = b.apply {
        isAllCaps = false; textSize = 15f; setTextColor(enabledInk(ink)); background = ripple(round(fill)); stateListAnimator = null
        minHeight = px(50); minimumHeight = px(50); setPadding(px(18), 0, px(18), 0)
    }
    /** The one main action of a screen. */
    internal fun primary(s: String, on: () -> Unit) = styled(Button(this), ACCENT, Look.onAccent).apply { text = s; setTypeface(typeface, Typeface.BOLD)
        // the main action also answers in the hand (the system's own touch setting decides whether it vibrates; no permission)
        setOnClickListener { it.performHapticFeedback(android.view.HapticFeedbackConstants.VIRTUAL_KEY); on() } }
    internal fun button(s: String, on: () -> Unit) = styled(Button(this), FIELD, INK).apply { text = s; setOnClickListener { on() } }
    internal fun field(e: EditText) = e.apply { background = round(FIELD, 12); setPadding(px(14), px(12), px(14), px(12)); setTextColor(INK); setHintTextColor(MUTED); textSize = 15f }
    internal fun check(s: String, on: Boolean = false) = CheckBox(this).apply { text = s; isChecked = on; setTextColor(INK); textSize = 15f; buttonTintList = android.content.res.ColorStateList.valueOf(ACCENT) }
    internal fun progress() = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
        progressTintList = android.content.res.ColorStateList.valueOf(ACCENT); progressBackgroundTintList = android.content.res.ColorStateList.valueOf(FIELD)
    }
    /** Views side by side: the first takes the room that is left, the rest keep their own width. */
    internal fun line(vararg views: View) = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
        views.forEachIndexed { i, v -> addView(v, LinearLayout.LayoutParams(if (i == 0) 0 else ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, if (i == 0) 1f else 0f).apply { if (i > 0) marginStart = px(10) }) }
    }
    /** One choice out of a few, as a row of equal chips (the platform dropdown does not follow the app's colours). Returns the row and a reader of the chosen index. */
    internal fun chips(labels: List<String>, start: Int, quiet: Boolean = false, perRow: Int = labels.size, textSp: Float = 14f, onPick: (Int) -> Unit = {}): Pair<LinearLayout, () -> Int> {
        var sel = start.coerceIn(0, maxOf(0, labels.size - 1))
        val views = ArrayList<TextView>()
        fun paint() = views.forEachIndexed { i, v ->
            // quiet: the choice is marked by an outline and the accent as ink, for a row that must not compete with the main button
            v.background = ripple(round(if (i == sel && !quiet) ACCENT else FIELD, 12).apply { if (i == sel && quiet) setStroke(px(1) + 1, ACCENT) }, 12)
            v.setTextColor(if (i != sel) INK else if (quiet) ACCENT else Look.onAccent)
            v.setTypeface(null, if (i == sel) Typeface.BOLD else Typeface.NORMAL)
        }
        // more labels than fit side by side go on further rows of the same width
        val per = perRow.coerceAtLeast(1); val rows = ArrayList<LinearLayout>()
        val box = LinearLayout(this).apply { orientation = if (labels.size > per) LinearLayout.VERTICAL else LinearLayout.HORIZONTAL }
        labels.forEachIndexed { i, s ->
            if (labels.size > per && i % per == 0) rows.add(LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }.also {
                box.addView(it, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { if (i > 0) topMargin = px(6) }) })
            val v = TextView(this).apply { text = s; textSize = textSp; gravity = Gravity.CENTER; setSingleLine(); setPadding(px(4), px(11), px(4), px(11))
                setOnClickListener { sel = i; paint(); onPick(i) } }
            views.add(v); (rows.lastOrNull() ?: box).addView(v, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { if (i % per > 0) marginStart = px(6) })
        }
        paint(); return box to { sel }
    }
    internal fun row(vararg views: View) = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
        dividerDrawable = android.graphics.drawable.GradientDrawable().apply { setSize(px(10), 1) }; showDividers = LinearLayout.SHOW_DIVIDER_MIDDLE
        views.forEach { v -> addView(v, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)) }
    }
    internal fun gb(n: Long) = if (n >= 1_000_000_000L) "%.1f GB".format(n / 1e9) else "%.0f MB".format(n / 1e6)
    internal fun asset(name: String) = assets.open(name).use { it.readBytes().toString(Charsets.UTF_8) }

    // ---------------------------------------------------------------- generation
    internal val RATIOS = listOf(Triple("1:1", 1024, 1024), Triple("2:3", 832, 1216), Triple("3:2", 1216, 832), Triple("3:4", 896, 1152),
        Triple("4:3", 1152, 896), Triple("9:16", 768, 1344), Triple("16:9", 1344, 768))
    internal var sizeW = 0; internal var sizeH = 0      // the two size sliders' (0 = not set yet: the ratio's size, sizeOf); free ratio, see curSize

    internal fun main() {
        onBack = null; graph = null; sizeW = prefs.getInt("size_w", 0); sizeH = prefs.getInt("size_h", 0)
        // no model on this phone yet (downloading was put off): the whole screen anyway, to look around, with a panel at the top that
        // says so and leads to the downloads; drawing says the same
        val noModels = !uiPreview && models.installed(chip!!).none { it.isModel }
        val noModelPanel = if (!noModels) null else card(
            note(tr(R.string.no_model_on_this_phone_yet)),
            primary(tr(R.string.download_models)) { setup() })
        val promptEt = EditText(this).apply { hint = tr(R.string.describe_the_picture_in_english); minLines = 4; gravity = Gravity.TOP
            setText(prefs.getString("prompt", "")); inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE }
        // the negative prompt (extended mode): the image models' CFG
        val negBox = negativeBox().takeIf { Advanced.on }
        // How long the prompt is, counted with the model's own tokenizer as it is typed. The limit is the text rows
        // of the chosen shape (the image rows a shape leaves unused carry text too, so it differs by ratio) less
        // the chat template's closing tokens: what is over it never reaches the picture.
        val lenTv = note("", 12f)
        // the prompt's own translation on demand, before a run: the English the model will get, editable; tapped again, the original back
        var trOrig: String? = null; var trBusy = false; var trSet = false
        val trBtn = android.widget.TextView(this).apply {
            textSize = 13f; setTextColor(ACCENT); setPadding(px(12), px(6), px(12), px(6)); visibility = View.GONE
            background = ripple(android.graphics.drawable.GradientDrawable().apply { cornerRadius = px(14).toFloat(); setStroke(px(1), ACCENT) }) }
        fun trLabel() { trBtn.text = if (trOrig != null) tr(R.string.original)
                        else tr(R.string.translate) }
        var limit = 123
        val counter = java.util.concurrent.Executors.newSingleThreadExecutor()
        var tok: QwenTok? = null
        fun count() { val text = promptEt.text.toString()
            counter.execute {
                val t = tok ?: runCatching { QwenTok(File(models.root, "tok")) }.getOrNull()?.also { tok = it } ?: return@execute
                val n = t.encode(text).size
                runOnUiThread { if (promptEt.text.toString() == text) {
                    lenTv.text = if (n <= limit) tr(R.string.length, n, limit)
                                 else tr(R.string.length_too_long_the_end, n, limit)
                    lenTv.setTextColor(if (n <= limit) MUTED else ACCENT) } }
            } }
        promptEt.addTextChangedListener(object : android.text.TextWatcher {
            override fun afterTextChanged(e: android.text.Editable?) { count()
                if (!trSet) trOrig = null   // typed over: the translation's original no longer applies
                trBtn.visibility = View.VISIBLE; trLabel() }
            override fun beforeTextChanged(c: CharSequence?, a: Int, b: Int, d: Int) {}
            override fun onTextChanged(c: CharSequence?, a: Int, b: Int, d: Int) {} })
        count()
        trBtn.setOnClickListener {
            if (trBusy || running) return@setOnClickListener
            trOrig?.let { o -> trSet = true; promptEt.setText(o); promptEt.setSelection(o.length); trSet = false; trOrig = null; trLabel(); return@setOnClickListener }
            val src = promptEt.text.toString(); val root = models.root
            if (src.isBlank()) { status(tr(R.string.write_a_prompt_first)); return@setOnClickListener }
            if (!Translator.present(root)) { status(tr(R.string.the_translation_model_is_not_installed)); return@setOnClickListener }
            // PLaMo takes Korean, Japanese, Chinese and Russian only: a Latin-letter prompt (German, Spanish, already English) used to end in "Error: translation"
            if (Translator.lang(src) == null) { status(tr(R.string.translation_only_from)); return@setOnClickListener }
            trBusy = true; trBtn.alpha = 0.5f; val model = prefs.getString("model", "") ?: ""
            status(tr(R.string.translating_the_prompt_plamo))
            Thread {
                val en = runCatching { Translator.translate(this, root, src, Logs::add)?.let { if (model == "anima") TagSnap.snap(root, it, Logs::add) else it } }.getOrNull()
                runOnUiThread { trBusy = false; trBtn.alpha = 1f
                    if (en == null) { status(tr(R.string.error) + "translation"); return@runOnUiThread }
                    if (promptEt.text.toString() != src) return@runOnUiThread   // typed over meanwhile
                    trSet = true; promptEt.setText(en); promptEt.setSelection(en.length); trSet = false; trOrig = src; trLabel(); trBtn.visibility = View.VISIBLE; status("") }
            }.start()
        }
        trLabel(); trBtn.visibility = View.VISIBLE
        val stepsTv = text("")
        // 1..16; advanced mode 1..50 (a fine-tune that is not a turbo model wants about 30). The slider's max is set again as the model changes
        // the slider starts at MIN_STEPS (for 2- and 3-step distilled LoRAs)
        fun stepCap(@Suppress("UNUSED_PARAMETER") id: String?) = (if (Advanced.on) 50 else 16) - MIN_STEPS
        val stepsSb = SeekBar(this).apply { max = stepCap(prefs.getString("model", "")); progress = (prefs.getInt("steps", if (prefs.getString("model", "") == "klein") 4 else 8) - MIN_STEPS).coerceIn(0, max)
            progressTintList = android.content.res.ColorStateList.valueOf(ACCENT); thumbTintList = android.content.res.ColorStateList.valueOf(ACCENT) }
        fun steps() = stepsSb.progress + MIN_STEPS
        var warmHook: (() -> Unit)? = null     // Anima's modulations computed ahead (AnimaGen.warmMods): set below, once the model is known
        fun stepLabel() { stepsTv.text = tr(R.string.steps, steps()) }
        stepsSb.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(b: SeekBar?, v: Int, u: Boolean) = stepLabel()
            override fun onStartTrackingTouch(b: SeekBar?) {}
            override fun onStopTrackingTouch(b: SeekBar?) { warmHook?.invoke() } }); stepLabel()
        val seedEt = EditText(this).apply { hint = tr(R.string.seed); inputType = InputType.TYPE_CLASS_NUMBER; setSingleLine() }
        // seed: the box as always (a number is used, empty = a new random seed every picture). "Fixed" puts the last picture's
        // seed in the box and lights up while the box holds one; pressed again it empties the box (random again).
        lateinit var seedBtn: Button
        fun seedLook() { val on = seedEt.text.isNotEmpty(); styled(seedBtn, if (on) ACCENT else FIELD, if (on) Look.onAccent else INK) }
        seedBtn = button(tr(R.string.fixed)) {
            if (seedEt.text.isNotEmpty()) seedEt.setText("") else lastSeed?.let { seedEt.setText(it.toString()) }
            seedLook() }
        // the box is kept (seed_box): the main screen is rebuilt after a model change, a conversion, settings -- a fixed seed stayed
        // fixed only until then and the next picture got a random one
        prefs.getString("seed_box", "")?.takeIf { it.isNotEmpty() }?.let { seedEt.setText(it) }
        seedEt.addTextChangedListener(object : android.text.TextWatcher {
            override fun afterTextChanged(e: android.text.Editable?) { prefs.edit().putString("seed_box", e?.toString() ?: "").apply(); seedLook() }
            override fun beforeTextChanged(a: CharSequence?, b: Int, c: Int, d: Int) {}
            override fun onTextChanged(a: CharSequence?, b: Int, c: Int, d: Int) {} })
        seedLook()
        val sizeTv = note("")
        // the size under the ratio: two sliders, the width and the height (64 .. 4096 in 64s), the ratio free; the area is kept under the
        // model's largest (sizeCap) by taking the other side down when one goes up. A ratio chip fills both
        // with its preset. Every picture model's size can be changed (Anima's RoPE table is computed)
        fun sizeBar() = SeekBar(this).apply { max = (4096 - 256) / 64
            progressTintList = android.content.res.ColorStateList.valueOf(ACCENT); thumbTintList = android.content.res.ColorStateList.valueOf(ACCENT) }
        val sizeSb = sizeBar(); val sizeSbH = sizeBar()
        var sizeMoved: (() -> Unit)? = null
        var sizeModel = "anima"     // the model whose cap the sliders keep to (set by refresh)
        // the ratio kept (the default): one slider over the sizes of that ratio (SizeLock); off: the width and the height apart. The
        // kept ratio is the one of the preset tapped last, or of the size on screen when the switch was turned on
        var locked = prefs.getBoolean("lock_ratio", true)
        var lockR = prefs.getFloat("lock_r", 0f).toDouble()
        var ratioNow: () -> Int = { 0 }
        var steps64: List<Pair<Int, Int>> = emptyList()
        fun keepRatio(w: Int, h: Int) { lockR = w.toDouble() / h; prefs.edit().putFloat("lock_r", lockR.toFloat()).apply() }
        fun syncSizeBars() {
            val (w, h) = curSize(sizeModel, ratioNow())
            if (locked) {
                if (lockR <= 0) keepRatio(w, h)
                val preset = sizeOf(sizeModel, ratioNow())
                steps64 = SizeLock.sizes(lockR, sizeCap(sizeModel), preset.takeIf { Math.abs(it.first.toDouble() / it.second / lockR - 1) < 0.001 }) { _ -> true }
                sizeSb.max = maxOf(0, steps64.size - 1); sizeSb.progress = SizeLock.nearest(steps64, w to h)
            } else { sizeSb.max = (4096 - 256) / 64; sizeSb.progress = (w - 256) / 64; sizeSbH.progress = (h - 256) / 64 }
        }
        fun sizeMoved2(widthMoved: Boolean, v: Int) {
            val cap = sizeCap(sizeModel); val cur = curSize(sizeModel, 0)
            var w = cur.first; var h = cur.second
            if (widthMoved) { w = 256 + v * 64; if (w.toDouble() * h > cap) h = ((cap / w) / 64).toInt() * 64 }
            else { h = 256 + v * 64; if (w.toDouble() * h > cap) w = ((cap / h) / 64).toInt() * 64 }
            sizeW = w.coerceAtLeast(256); sizeH = h.coerceAtLeast(256)
            syncSizeBars(); sizeMoved?.invoke()
        }
        for ((sb, isW) in listOf(sizeSb to true, sizeSbH to false)) sb.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(b: SeekBar?, v: Int, u: Boolean) { if (!u) return
                if (!locked) sizeMoved2(isW, v)
                else steps64.getOrNull(v)?.let { if (it.first != sizeW || it.second != sizeH) { sizeW = it.first; sizeH = it.second; sizeMoved?.invoke() } } }
            override fun onStartTrackingTouch(b: SeekBar?) {}
            override fun onStopTrackingTouch(b: SeekBar?) { prefs.edit().putInt("size_w", sizeW).putInt("size_h", sizeH).apply() } })
        // the models on this phone, always shown: with one it simply says which model draws
        val installed = (models.installed(chip!!).filter { it.isModel && ModelKind.of(it.id) != null } + listOfNotNull(
            Models.Pack("klein", "FLUX.2 Klein 4B", true, emptyList()).takeIf { KleinGen.present(models.root) && models.installed(chip!!).none { p -> p.id == "klein" } }))
            .ifEmpty { if (uiPreview || noModels) models.offered().filter { it.isModel && ModelKind.of(it.id) != null }.ifEmpty { listOf(Models.Pack("anima", "Anima Turbo", true, emptyList()), Models.Pack("klein", "FLUX.2 Klein 4B", true, emptyList())) }
                       else emptyList() }
        // the saved model when it can draw, else the first that can (a pack kept without its built-in model and no fine-tune cannot)
        var modelId = installed.firstOrNull { it.id == prefs.getString("model", "") && usable(it) }?.id ?: installed.firstOrNull { usable(it) }?.id ?: installed.first().id
        trSet = true; promptEt.setText(prefs.getString("prompt", "")); trSet = false
        // the first run, before any step count was chosen: the opened model's own usual one (the slider above was made before the model was known)
        stepsSb.max = stepCap(modelId)
        if (!prefs.contains("steps")) stepsSb.progress = ((when (modelId) { "anima" -> Advanced.TURBO.steps; else -> 4 }) - MIN_STEPS).coerceIn(0, stepsSb.max)
        // a second later (the steps of a newly chosen model are set by then), not while a picture is being made
        val warmRun = Runnable { if (modelId == "anima" && !running) AnimaGen.warmMods(models.root, steps(), Advanced.tuning("anima")) { Logs.add(it) } }
        warmHook = { stepsSb.removeCallbacks(warmRun); stepsSb.postDelayed(warmRun, 1000) }
        var ratioIdx = RATIOS.indexOfFirst { it.first == prefs.getString("ratio_name", "2:3") }.coerceAtLeast(0)
        // the size and the prompt limit both depend on the model as well as the ratio
        fun refresh() {
            sizeModel = modelId
            if (sizeScalable(modelId) && (sizeW <= 0 || sizeH <= 0)) { val p = sizeOf(modelId, ratioIdx); sizeW = p.first; sizeH = p.second }
            val (w, h) = curSize(modelId, ratioIdx)
            sizeSb.visibility = if (sizeScalable(modelId)) View.VISIBLE else View.GONE; sizeSbH.visibility = if (locked) View.GONE else sizeSb.visibility
            if (sizeScalable(modelId)) syncSizeBars()
            sizeTv.text = "$w×$h"
            limit = when (modelId) {   // the prompt's length limit, in characters
                "anima" -> AnimaGen.CTX - 12
                else -> 500
            }
            count()
            trBtn.visibility = View.VISIBLE
            if (this::memTv.isInitialized) memTv.visibility = if (modelId == "anima") View.VISIBLE else View.GONE
            val changed = loraModel != modelId
            loraModel = modelId; Advanced.kind = Advanced.kindOf(modelId); loraLabel()
            buttons()
            if (changed) { negEt?.let { e -> val n = Advanced.negative; if (e.text.toString() != n) e.setText(n) }; extRefill?.invoke() }
            if (changed) warmHook?.invoke()
        }
        val (ratioRow, ratioAt) = chips(RATIOS.map { it.first }, ratioIdx) { ratioIdx = it
            if (sizeScalable(modelId)) { val p = sizeOf(modelId, it); sizeW = p.first; sizeH = p.second; prefs.edit().putInt("size_w", sizeW).putInt("size_h", sizeH).apply(); keepRatio(p.first, p.second) }
            refresh() }
        ratioNow = { ratioIdx }
        sizeMoved = { refresh() }
        val lockSw = toggle(tr(R.string.opt_lock_ratio), locked) { want ->
            locked = want; prefs.edit().putBoolean("lock_ratio", want).apply()
            if (want) { val (w, h) = curSize(sizeModel, ratioIdx); keepRatio(w, h) }
            refresh(); want
        }.view
        syncSizeBars(); refresh()
        // the model: one button, the model and its version ("Krea 2 · Turbo"); a tap picks the model, then the version when it has
        // more than one. In extended mode a fine-tune brought in is one of the versions, and named in place of the built-in one.
        var modelIdx = installed.indexOfFirst { it.id == modelId }.coerceAtLeast(0)
        val modelBtn = button("") {}
        fun modelLabel() { val m = installed[modelIdx]
            val ci = Custom.list(models.root, m.id).firstOrNull { it.name == Advanced.custom(m.id) }
            // a fine-tune in extended mode (or with no built-in model); the INT8 copy in any mode, shown as the version at INT8
            val c = when { ci == null -> ""; ci.i8copy -> "${versionOf(m)}  ·  INT8"; Advanced.on || !models.hasBase(m.id) -> ci.name; else -> "" }
            val v = c.ifEmpty { versionOf(m) }; modelBtn.text = if (v.isEmpty()) familyOf(m) else familyOf(m) + "  ·  " + v }
        modelBtn.setOnClickListener {
            if (running) return@setOnClickListener
            modelPicker(installed) { i, custom ->
                modelIdx = i; modelId = installed[i].id
                // outside the extended mode only the INT8 copy is a choice: picking the built-in one leaves an extended-mode fine-tune chosen
                val i8 = { n: String -> Custom.list(models.root, modelId).any { it.name == n && it.i8copy } }
                if (Advanced.on || !models.hasBase(modelId) || i8(custom) || custom.isEmpty() && i8(Advanced.custom(modelId))) Advanced.setCustom(modelId, custom)
                prefs.edit().putString("model", modelId).apply()       // kept, so a redraw (the Wan buttons, settings) stays on it
                // the sampling settings are kept per model and per fine-tune: the defaults and the open panel follow the one just picked
                Advanced.kind = Advanced.kindOf(modelId)
                // the model's own usual step count
                val usual = Advanced.defaults().steps
                stepsSb.max = stepCap(modelId); stepsSb.progress = (usual - MIN_STEPS).coerceIn(0, stepsSb.max); prefs.edit().putInt("steps", stepsSb.progress + MIN_STEPS).apply()   // kept now: a restart before the next picture opens the model with its own steps, not the last model's
                modelLabel(); refresh(); extRefill?.invoke()
            }
        }
        modelLabel()
        // in extended mode a gear beside it: bringing fine-tunes in, deleting them
        val modelRow = if (!Advanced.on) modelBtn else line(modelBtn, styled(Button(this), FIELD, INK).apply {
            text = "\u2699"; textSize = 20f; minWidth = px(50); minimumWidth = px(50); setPadding(0, 0, 0, 0)
            setOnClickListener { if (!running) modelSettings() } })
        val modelAt = { modelIdx }
        refresh()
        // how many pictures one press makes: a stepper with the number in words, not a bare box
        var count = prefs.getInt("count", 1).coerceIn(1, 99)
        // how many pictures one press makes, typed in (1-99); beside it the presets (everything on screen in one)
        val countEt = field(EditText(this).apply { setText("$count"); inputType = InputType.TYPE_CLASS_NUMBER; setSingleLine(); gravity = Gravity.CENTER
            addTextChangedListener(object : android.text.TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
                override fun onTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
                override fun afterTextChanged(e: android.text.Editable?) { count = e.toString().toIntOrNull()?.coerceIn(1, 99) ?: 1; prefs.edit().putInt("count", count).apply() }
            }) })
        val countLabel = note(tr(R.string.pictures), 14f)
        val countRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
            addView(countLabel)
            addView(countEt, LinearLayout.LayoutParams(px(70), ViewGroup.LayoutParams.WRAP_CONTENT).apply { marginStart = px(8) })
            addView(button(tr(R.string.presets)) { if (!running) presets(promptEt) },
                LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginStart = px(10) }) }
        // a Kroma picture's settings back on the screen (also at the foot of the presets)
        val fromPicture = button(tr(R.string.read_from_a_picture)) { if (!running) pickPictureSettings() }
        statusTv = text("", 13f)          // no time estimate before a run: it differed by phone and heat, and read as a promise
        bar = progress().apply { visibility = View.INVISIBLE
            // the moving line while preparing (no step yet) stays teal, as in Metheus: it tells "getting ready" apart from the steps' accent
            indeterminateTintList = android.content.res.ColorStateList.valueOf(if (Look.light) Color.rgb(0x00, 0x96, 0x88) else Color.rgb(0x80, 0xCB, 0xC4)) }
        grid = BlockGrid(this, ACCENT, FIELD).apply { visibility = View.GONE; setPadding(0, px(6), 0, px(6)) }
        tempTv = note("", 12f).apply { gravity = Gravity.END; visibility = if (Advanced.on && Advanced.showHeat) View.VISIBLE else View.GONE; text = if (Advanced.on && Advanced.showHeat) heat() else "" }
        ticker.removeCallbacks(tick); ticker.post(tick)
        lockTv = note(tr(R.string.much_slower_if_the_screen)).apply { visibility = View.GONE }
        askTv = note(tr(R.string.sending_the_log_helps_even)).apply {
            visibility = View.GONE; setTextColor(ACCENT); setOnClickListener { visibility = View.GONE; bugReport() } }
        img = ImageView(this).apply { adjustViewBounds = true }
        reportTv = note(tr(R.string.report_this_picture), 12f).apply { visibility = View.GONE; paintFlags = paintFlags or android.graphics.Paint.UNDERLINE_TEXT_FLAG; setOnClickListener { reportPicture() } }
        goBtn = primary(tr(R.string.generate)) {
            if (!running && graph != null) { runGraph(); return@primary }
            if (running) { stopRequested = true
                // at once: chosen (the default, and always outside the extended mode), or still preparing (no step yet: the text, the
                // modulations, the engine opening), or a step that would end under half way (a stop there saves nothing, so finishing it is waiting for nothing)
                val blk = !Advanced.on || Advanced.stopBlock || stepNow < 0 || (stepNow + 1) * 2 < stepsNow; if (blk) Engine.abort(true)
                status(if (blk) tr(R.string.stopping_after_this_block) else tr(R.string.stopping_at_the_end_of_this))
                return@primary }
            val model = installed[modelAt().coerceIn(0, installed.size - 1)]
            if (noModels) { status(tr(R.string.no_model_on_this_phone_yet_2)); return@primary }
            if (!usable(model)) { status(tr(R.string.no_model_to_draw_with_bring)); return@primary }       // VAE and encoders only, and no fine-tune
            val prompt = promptEt.text.toString().trim()
            if (prompt.isEmpty()) { status(tr(R.string.write_a_prompt_first)); return@primary }
            Safety.refuse(prompt, modelId)?.let { Logs.add("prompt refused by the filter"); status(it); return@primary }
            if (ModelKind.of(model.id) == null) { status(tr(R.string.is_not_runnable_in_this, model.name)); return@primary }
            prefs.edit().putString("prompt", prompt).putInt("steps", steps()).putString("ratio_name", RATIOS[ratioAt()].first).putString("model", model.id).apply()
            val (w, h) = curSize(model.id, ratioAt())
            if (model.id == "anima" && !AnimaGen.accepts(File(models.root, "anima_bundle"), w, h)) { status(tr(R.string.ratio_not_available, model.name)); return@primary }
            val seed0 = seedEt.text.toString().toLongOrNull()
            generate(List(count) { Job(prompt, steps(), seed0?.plus(it), w, h, model.id, loraList(model.id)) })
        }
        saveBtn = button(tr(R.string.save)) { saveShown() }
        saveAllBtn = button("") { saveAll() }.apply { visibility = View.GONE }
        // more pictures than one: the arrows page through this session's pictures (swiping the picture does the same)
        pagerTv = note("", 13f).apply { gravity = Gravity.CENTER }
        pager = row(button("‹") { showShot(shotAt - 1) }, pagerTv, button("›") { showShot(shotAt + 1) }).apply { visibility = View.GONE }
        img.setOnTouchListener(object : View.OnTouchListener {
            var x0 = 0f
            override fun onTouch(v: View, e: android.view.MotionEvent): Boolean {
                when (e.actionMasked) {
                    android.view.MotionEvent.ACTION_DOWN -> x0 = e.x
                    android.view.MotionEvent.ACTION_UP -> { val dx = e.x - x0; if (Math.abs(dx) > px(60)) showShot(shotAt + if (dx < 0) 1 else -1) else v.performClick() }
                }
                return true
            }
        })
        img.setOnClickListener { openViewer() }
        loraBtn = button("") { if (!running) loraDialog(promptEt) }; loraLabel()
        // Krea 2 / Anima: a start picture (img2img) and how much of it is redrawn: the steps before that are skipped, the picture noised to where they end
        imgStartBtn = button(startLabel()) {
            if (running) return@button
            if (imgStart().isFile) { imgRefs().forEach { it.delete() }; imgMask().delete(); route() }
            else startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("image/*")
                .putExtra(Intent.EXTRA_ALLOW_MULTIPLE, loraModel.startsWith("klein")), PICK_IMG_START)
        }
        startThumbs = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; setPadding(0, px(4), 0, px(4)); visibility = View.GONE }
        maskBtn = button(if (imgMask().isFile) tr(R.string.mask_painted)
                         else tr(R.string.mask_none_the_whole_picture)) {
            if (!running) maskDialog() }
        fitBtn = chips(listOf(tr(R.string.mode_in), tr(R.string.mode_out)), if (imgFit()) 1 else 0, quiet = true) {
            if (!running) { prefs.edit().putBoolean("img_fit", it == 1).apply(); route() } }.first
        val strengths = listOf(30, 45, 60, 75, 90).let { if (denoisePct() in it) it else (it + denoisePct()).sorted() }     // a read-back or older value stays on the list
        denoiseBtn = dropdown(tr(R.string.change_title), strengths.map { strengthOf(it) }, strengths.indexOf(denoisePct())) {
            if (!running) { prefs.edit().putInt("denoise", strengths[it]).apply(); route() } }.first
        // Anima keeps as many of its parts loaded as the phone has memory for: the line says how much there is, and a tap
        // asks the system to drop other apps' background processes
        memTv = note("", 12f).apply { setOnClickListener { freeMemory() } }; showMemory()
        val ratioLine = line(note(tr(R.string.aspect_ratio)), sizeTv)
        val share = button(tr(R.string.share)) { shareLast() }
        val up = button(tr(R.string.upscale_2)) { upscale() }
        // the picture on screen as the next run's start image (img2img) or, for Klein, its reference: no trip through the gallery picker
        val reuse = button(tr(R.string.use_as_start)) {
            val f = lastFile ?: return@button
            if (runCatching { f.copyTo(imgStart(), overwrite = true); File(cacheDir, "img_ref2.img").delete(); File(cacheDir, "img_ref3.img").delete(); imgMask().delete() }.isSuccess) {
                loraLabel(); status(if (loraModel.startsWith("klein")) tr(R.string.this_picture_is_the_reference_now)
                                else tr(R.string.this_picture_is_the_start_image)) }
        }
        extraBtns = listOf(saveBtn, share, up, reuse); extraBtns.forEach { it.isEnabled = false }
        val saveRow = row(saveBtn, share); val upRow = row(up, reuse)
        pendingSeed?.let { seedEt.setText(it.toString()); pendingSeed = null; seedLook() }
        if (!models.has("upscale", chip!!)) up.visibility = View.GONE
        statusTv.setTextColor(MUTED); lastBitmap?.let { img.setImageBitmap(it) }; refresh()
        nextKind = "main"; show(column(*listOfNotNull(
            line(LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
                    addView(ImageView(this@MainActivity).apply { setImageDrawable(packageManager.getApplicationIcon(packageName)) }, LinearLayout.LayoutParams(px(34), px(34)).apply { marginEnd = px(10) })
                    val title = text(getString(R.string.app_name), 24f, true); addView(title)
                    // the advanced mode's badge beside the name, as long as the mode is on: its plate stands on the name's baseline
                    // (the row centres its children, which left the badge floating above the letters)
                    if (Advanced.on) Advanced.Badge(this@MainActivity).let { b ->
                        addView(b, LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                            marginStart = px(6); gravity = Gravity.TOP })
                        // after layout: the plate stands on the title's baseline. The row centres the title against the taller icon, so
                        // lining the badge up with the row's bottom (as before) left it below the letters; centring it on the capitals
                        // made it float over a mostly lower-case name
                        b.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
                            b.translationY = title.top + title.baseline - b.plateBottom() - b.top
                        }
                    } },
                button(tr(R.string.settings)) { settings() }),
            noModelPanel,
            // the prompt box with its length counter in the bottom-left corner
            *(if (nodeScreen) arrayOf(graphCard(installed.first { it.id == modelId }.id, promptEt.text.toString()), slimGo()) else arrayOf(
            card(*listOfNotNull(modelRow, android.widget.FrameLayout(this).apply {
                addView(field(promptEt).apply { setPadding(paddingLeft, paddingTop, paddingRight, px(34)) })
                addView(lenTv, android.widget.FrameLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.START or Gravity.BOTTOM).apply { leftMargin = px(14); bottomMargin = px(10) })
                addView(trBtn, android.widget.FrameLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.END or Gravity.BOTTOM).apply { rightMargin = px(10); bottomMargin = px(6) })
            }, negBox).toTypedArray()),
            card(stepsTv, stepsSb, line(field(seedEt), seedBtn), countRow, fromPicture, ratioLine, ratioRow, lockSw, sizeSb, sizeSbH, loraBtn!!, imgStartBtn!!, startThumbs!!, denoiseBtn!!, maskBtn!!, fitBtn!!))),
            *(if (nodeScreen) listOfNotNull(extendedDrawer()) else listOfNotNull(goBtn, memTv, if (Advanced.on && Advanced.showHeat) line(statusTv, tempTv) else statusTv, bar, grid, img, lockTv, askTv, reportTv!!, pager, saveRow, upRow, saveAllBtn, extendedDrawer().takeIf { Advanced.on })).toTypedArray()).toTypedArray()))
        if (!prefs.contains("auto_save")) askSaveMode()
    }

    /** node mode: the graph over the screen, Generate a thin line under it that also shows the progress, no other controls */
    internal val nodeScreen get() = Advanced.on && Advanced.nodeGraph
    internal fun status(s: String) = runOnUiThread {
        statusTv.text = s
        // the line under Generate is off the screen when the action was taken further up (reading a picture's settings): say it
        // over the screen then. Not during a run, whose progress changes all the time. Looked at after the next layout.
        val line = statusTv
        if (!running && !nodeScreen && s.isNotEmpty()) line.post { if (line.text.toString() == s && !line.getGlobalVisibleRect(android.graphics.Rect())) banner(s) }
        else hideBanner()
        if (nodeScreen && this::goBtn.isInitialized) {
            if (running) goBtn.text = if (s.isEmpty()) tr(R.string.stop) else tr(R.string.stop) + "  ·  " + s
            else if (s.isNotEmpty()) android.widget.Toast.makeText(this, s, android.widget.Toast.LENGTH_SHORT).show()
        }
    }
    internal fun shareLast() { lastFile?.let { FileProvider.getUriForFile(this, "$packageName.share", it) }?.let { u -> startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).setType("image/png").putExtra(Intent.EXTRA_STREAM, u).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), null)) } }
    /** Generate as one thin line (node mode) */
    internal fun slimGo() = goBtn.apply { minHeight = px(40); minimumHeight = px(40); textSize = 14f; setSingleLine(); ellipsize = android.text.TextUtils.TruncateAt.END }

    internal val ticker = android.os.Handler(android.os.Looper.getMainLooper())
    // the temperatures every 0.25 s while a picture is made; between runs, while the app is on screen, them and the free memory every 2 s
    // (both stayed at the run's last value, and the memory at what it was when the screen was built)
    @Volatile private var onScreen = false
    private var idleAt = 0L
    override fun onResume() { super.onResume(); onScreen = true }
    override fun onPause() { super.onPause(); onScreen = false }
    internal val tick = object : Runnable {
        override fun run() {
            val heatOn = Advanced.on && Advanced.showHeat && this@MainActivity::tempTv.isInitialized
            if (running && this@MainActivity::bar.isInitialized) {
                if (heatOn) tempTv.text = heat()
            } else if (onScreen && android.os.SystemClock.uptimeMillis() - idleAt >= 2000) {
                idleAt = android.os.SystemClock.uptimeMillis()
                if (heatOn) tempTv.text = heat()
                showMemory()
            }
            ticker.postDelayed(this, 250)
        }
    }
    /** Extended mode: the NPU's temperature (the hottest nspss thermal zone, where the phone has them readable) and the battery's. */
    // the NPU's zones (type nsp*) found once: walking every thermal zone's name each 0.25 s was most of this
    private val npuZones: List<File> by lazy { runCatching { File("/sys/class/thermal").listFiles()?.filter { z ->
        runCatching { File(z, "type").readText().trim() }.getOrNull()?.startsWith("nsp") == true }?.map { File(it, "temp") } }.getOrNull().orEmpty() }
    internal fun heat(): String {
        val npu = npuZones.mapNotNull { f -> runCatching { f.readText().trim().toInt() / 1000f }.getOrNull() }.maxOrNull()
        val bat = registerReceiver(null, android.content.IntentFilter(android.content.Intent.ACTION_BATTERY_CHANGED))?.getIntExtra(android.os.BatteryManager.EXTRA_TEMPERATURE, -1) ?: -1
        return listOfNotNull(npu?.let { "NPU %.0f°C".format(it) }, if (bat >= 0) tr(R.string.battery) + " %.0f°C".format(bat / 10f) else null).joinToString(" · ")
    }
    internal fun hhmm(sec: Long) = if (sec >= 60) tr(R.string.m_s, sec / 60, sec % 60) else tr(R.string.s, sec)
    /** A finished run's time to a tenth of a second (the running lines keep whole seconds: tenths there only flicker) */
    internal fun hhmm1(ms: Long): String { val t = (ms + 50) / 100; val sec = t / 10; val f = "%d.%d"
        return if (sec >= 60) tr(R.string.m_s, sec / 60, f.format(sec % 60, t % 10)) else tr(R.string.s, f.format(sec, t % 10)) }

    /** One picture to make. seed null = a random one. */
    data class Job(val prompt: String, val steps: Int, val seed: Long?, val w: Int, val h: Int, val model: String = "anima",
                   val loras: List<Pair<String, Int>> = emptyList())

    internal var loraRefill: (() -> Unit)? = null

    /** A picked .safetensors: copied into the cache, converted for the model on screen, and selected. */
    @Deprecated("the platform's simple result callback is enough for one picker")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        val uri = data?.data
        if (requestCode == PICK_MODEL && resultCode == RESULT_OK && uri != null) { importModel(uri); return }
        if (requestCode == PICK_GRAPH_IMAGE && resultCode == RESULT_OK && uri != null) {
            // a Start image node's picture: a copy in the app's files (the graph keeps its path)
            val g = graph; val n = g?.node(graphImageNode)
            if (n != null) runCatching {
                val f = File(filesDir, "graph_images/${n.id}_${System.currentTimeMillis()}.img").apply { parentFile?.mkdirs() }
                contentResolver.openInputStream(uri)?.use { i -> f.outputStream().use { o -> i.copyTo(o) } }; upright(f)
                n.p["path"]?.let { File(it) }?.takeIf { it.isFile && it.parentFile?.name == "graph_images" }?.delete()
                n.p["path"] = f.absolutePath; Graph.save(graphFile(), g)
            }.onFailure { Logs.add("graph image: ${it.message}") }
            route(); return
        }
        if (requestCode == PICK_META && resultCode == RESULT_OK && uri != null) {
            val png = runCatching { contentResolver.openInputStream(uri)?.use { it.readBytes() } }.getOrNull()
            val text = png?.let { PngMeta.read(it) }
            if (text == null) status(tr(R.string.no_kroma_settings_in_that_picture))
            else applyPictureMeta(text)
            return
        }
        if (requestCode == PICK_IMG_START && resultCode == RESULT_OK && (uri != null || data?.clipData != null)) {
            imgMask().delete()           // a mask belongs to the picture it was painted on
            // Klein takes up to three references (a multiple pick): the first in imgStart, the others after it (imgRefs)
            val uris = data?.clipData?.let { c -> (0 until c.itemCount).map { c.getItemAt(it).uri } } ?: listOfNotNull(uri)
            val dst = listOf(imgStart(), File(cacheDir, "img_ref2.img"), File(cacheDir, "img_ref3.img")); dst.forEach { it.delete() }
            for ((i, u) in uris.take(3).withIndex()) runCatching { contentResolver.openInputStream(u)?.use { inp -> dst[i].outputStream().use { o -> inp.copyTo(o) } }; upright(dst[i]) }
                .onFailure { Logs.add("start image ${i + 1}: ${it.message}") }
            Logs.add("start image(s) set: ${imgRefs().size}")
            route(); return
        }
        if (requestCode != PICK_LORA || resultCode != RESULT_OK || uri == null) return
        val shown = runCatching { contentResolver.query(uri, arrayOf(android.provider.OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c -> if (c.moveToFirst()) c.getString(0) else null } }.getOrNull() ?: "lora"
        val name = shown.substringBeforeLast('.').replace(Regex("[^\\p{L}\\p{N} ._-]"), "_").trim().take(40).ifEmpty { "lora" }
        status(tr(R.string.converting_the_lora))
        thread { importLora(name) { tmp -> contentResolver.openInputStream(uri)!!.use { i -> tmp.outputStream().use { o -> i.copyTo(o) } } } }
    }

    /** The last picture the filter blurred (never one it discarded), held in memory only: picture, file name, metadata. */
    @Volatile internal var blurred: Triple<Bitmap, String, String>? = null

    /** Whether pictures the filter flagged are shown as they are: a setting, and only in the edition that has it. */
    internal fun showsAdult() = BuildConfig.ADULT_OPTION && prefs.getBoolean("adult", false)

    internal fun availMb(): Long = android.app.ActivityManager.MemoryInfo().also { getSystemService(android.app.ActivityManager::class.java).getMemoryInfo(it) }.availMem shr 20
    internal fun showMemory() { if (this::memTv.isInitialized) memTv.text = tr(R.string.free_memory, "%.1f GB".format(availMb() / 1024.0)) + (if (BuildConfig.CLOSE_APPS) "  ·  " + tr(R.string.close_other_apps) else "") }

    /**
     * Asks the system to end the background processes of the other apps with a launcher icon. It is the most an ordinary app
     * may do (nothing running in the foreground or as a service is touched), and what it gives depends on the phone.
     */
    internal fun freeMemory() {
        if (running || !BuildConfig.CLOSE_APPS) return
        val before = availMb()
        thread {
            val am = getSystemService(android.app.ActivityManager::class.java)
            val pkgs = packageManager.queryIntentActivities(Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER), 0).map { it.activityInfo.packageName }.toSet() - packageName
            pkgs.forEach { runCatching { am.killBackgroundProcesses(it) } }
            Thread.sleep(1500)
            val after = availMb(); Logs.add("memory: ${pkgs.size} apps asked to stop, ${before}MB -> ${after}MB available")
            runOnUiThread { showMemory() }
            status(tr(R.string.memory_freed, "%.1f GB".format(before / 1024.0), "%.1f GB".format(after / 1024.0)) + "\n" + tr(R.string.more_memory_is_faster))
        }
    }

    internal val pagerReady get() = ::pager.isInitialized     /* for the files the activity is split into (isInitialized needs the class) */
    internal val saveBtnReady get() = ::saveBtn.isInitialized     /* for the files the activity is split into (isInitialized needs the class) */

    companion object {
        internal const val PICK_LORA = 41
        internal const val PICK_MODEL = 42
        internal const val PICK_META = 46
        internal const val PICK_IMG_START = 45
        internal const val PICK_GRAPH_IMAGE = 44
        const val REPO_URL = "https://github.com/Pixfanthav/Metheus"     // the public source repository
        // one name per chip: each chip's set is its own compiled model
        fun modelName(c: Chip, id: String = "anima", fmt: String = "fp16") = (ModelKind.of(id) ?: ModelKind.ANIMA).full + " (for ${c.npu} NPU, $fmt)"
    }
}
