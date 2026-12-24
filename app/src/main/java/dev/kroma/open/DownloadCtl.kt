package dev.kroma.open

import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import java.io.File

/**
 * The LoRA or fine-tune download under way, one at a time. Pause stops it and keeps the .part beside the file, so Resume (the
 * same download again, [LoraBrowse.download] with resume) carries on from there; Cancel stops it and deletes the .part.
 * The row with the two buttons sits under the status line and shows only while a download runs or is paused.
 */
internal object DlCtl {
    const val IDLE = 0; const val RUNNING = 1; const val PAUSED = 2
    @Volatile var state = IDLE
    /** asked by the download loop: Pause or Cancel pressed */
    @Volatile var stop = false
    @Volatile var cancel = false
    /** the partial file Cancel deletes */
    @Volatile var part: File? = null
    /** starts the paused download again */
    @Volatile var again: (() -> Unit)? = null
    /** what the stop that just ended the download should say, once; null when the download was not stopped from this row */
    @Volatile var note: Int? = null

    fun begin(part: File, again: () -> Unit) { stop = false; cancel = false; note = null; this.part = part; this.again = again; state = RUNNING }

    /** the download thread, after the download ended: [stopped] true when it ended by a stop (this row's or the Stop button's) */
    fun end(stopped: Boolean) {
        if (stopped && cancel) { part?.let { File(it.path + ".src").delete(); it.delete() }; note = R.string.download_canceled; state = IDLE }
        else if (stopped) { note = R.string.download_paused; state = PAUSED }
        else state = IDLE
        stop = false; cancel = false
        if (state == IDLE) { part = null; again = null }
    }

    /** the message for the stop that just happened, taken once */
    fun takeNote(): Int? = note.also { note = null }
}

/** a download's progress line */
internal const val DL_BLUE = 0xFF4A9BE8.toInt()

/** the Pause/Resume and Cancel row; rebuilt with the main screen, its look follows [DlCtl.state] */
internal fun MainActivity.downloadRow(): View {
    // small square icons beside the status (pause / resume, cancel), their words for screen readers: the words were wide in some languages
    fun small(b: Button) = b.apply { minWidth = 0; minimumWidth = 0; minHeight = 0; minimumHeight = 0; textSize = 15f; setPadding(px(12), px(6), px(12), px(6)) }
    val pauseB = small(button("\u275A\u275A") {
        when (DlCtl.state) {
            DlCtl.RUNNING -> { DlCtl.stop = true; if (running) stopRequested = true }
            DlCtl.PAUSED -> if (!running) DlCtl.again?.invoke()
        } })
    val cancelB = small(button("\u2715") {
        when (DlCtl.state) {
            DlCtl.RUNNING -> { DlCtl.cancel = true; DlCtl.stop = true; if (running) stopRequested = true }
            DlCtl.PAUSED -> { DlCtl.cancel = true; DlCtl.end(true); DlCtl.takeNote()?.let { status(tr(it)) }; showDownloadRow() }
        } })
    cancelB.contentDescription = tr(R.string.cancel)
    dlPause = pauseB
    return LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        addView(pauseB)
        addView(cancelB, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { marginStart = px(6) })
        dlRow = this; showDownloadRow()
    }
}

internal fun MainActivity.showDownloadRow() = runOnUiThread {
    dlRow?.visibility = if (DlCtl.state == DlCtl.IDLE) View.GONE else View.VISIBLE
    goRow?.visibility = if (DlCtl.state == DlCtl.RUNNING) View.GONE else View.VISIBLE
    dlPause?.let { it.text = if (DlCtl.state == DlCtl.PAUSED) "\u25B6\uFE0E" else "\u275A\u275A"
        it.contentDescription = tr(if (DlCtl.state == DlCtl.PAUSED) R.string.resume_download else R.string.pause) }
    // the line's colour says the stage: a download blue, converting and drawing the accent (preparing stays the system's moving line)
    if (barReady) bar.progressTintList = android.content.res.ColorStateList.valueOf(if (DlCtl.state == DlCtl.RUNNING) DL_BLUE else ACCENT)
}
