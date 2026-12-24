package dev.kroma.open

import android.app.AlertDialog
import android.graphics.Typeface
import java.io.File

/** a start or reference picture cut with the finger (CropView); the frame's shape free, the output picture's, or square */
internal fun MainActivity.cropDialog(f: File) {
    val o = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }; android.graphics.BitmapFactory.decodeFile(f.absolutePath, o)
    if (o.outWidth <= 0) return
    // read at most about 2048 a side: the models read references at about a megapixel
    var s = 1; while (maxOf(o.outWidth, o.outHeight) / (s * 2) >= 2048) s *= 2
    val pic = android.graphics.BitmapFactory.decodeFile(f.absolutePath, android.graphics.BitmapFactory.Options().apply { inSampleSize = s }) ?: return
    val cv = CropView(this, pic)
    val idx = RATIOS.indexOfFirst { it.first == prefs.getString("ratio_name", "2:3") }.coerceAtLeast(0)
    val (ow, oh) = curSize(loraModel, idx)
    val shapes = listOf(0f, ow.toFloat() / oh, 1f)
    val (row, _) = chips(listOf(tr(R.string.crop_free), tr(R.string.crop_output, ow, oh), "1:1"), 0, quiet = true) { cv.ratio = shapes[it] }
    val box = column(note(tr(R.string.crop_hint)), cv, row)
    val dlg = AlertDialog.Builder(this).setView(box)
        .setPositiveButton("OK") { _, _ ->
            if (!cv.whole) runCatching {
                val c = cv.cropped(); f.outputStream().use { c.compress(android.graphics.Bitmap.CompressFormat.PNG, 100, it) }
                if (f == imgStart()) imgMask().delete()      // a mask belongs to the picture it was painted on
                Logs.add("picture cropped to ${c.width}x${c.height}")
            }.onFailure { Logs.add("crop: ${it.message}") }
            pic.recycle(); route() }
        .setNegativeButton(tr(R.string.cancel)) { _, _ -> pic.recycle() }.show()
    dlg.window?.setBackgroundDrawable(round(CARD, 20))
    dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply { setTextColor(ACCENT); setTypeface(typeface, Typeface.BOLD) }
}
