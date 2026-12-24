package dev.kroma.open

import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.PopupWindow
import android.widget.ScrollView
import android.widget.Switch
import android.widget.TextView

/* MainActivity: the widgets that are more than a line each -- the touch ripple, an on/off switch and a dropdown. */

/** [content] with a ripple over it while it is touched. The shape of the ripple follows the content's. */
internal fun MainActivity.ripple(content: Drawable, radius: Int = 14): RippleDrawable {
    val mask = GradientDrawable().apply { setColor(Color.WHITE); cornerRadius = px(radius).toFloat() }
    return RippleDrawable(ColorStateList.valueOf(Look.touch), content, mask)
}

/** [ink] for a control that can be used, a faded one for one that cannot (a flat background looks the same either way). */
internal fun enabledInk(ink: Int) = ColorStateList(
    arrayOf(intArrayOf(-android.R.attr.state_enabled), intArrayOf()),
    intArrayOf(Color.argb(0x55, Color.red(ink), Color.green(ink), Color.blue(ink)), ink))

/**
 * An on/off setting as a row: the name on the left, the switch on the right. [onWant] gets what the user asked for and returns
 * what the setting is after it (a setting that asks for a confirmation first returns the old value and calls the returned setter
 * once confirmed).
 */
internal class Toggle(val view: Switch, val set: (Boolean) -> Unit)

internal fun MainActivity.toggle(label: String, on: Boolean, onWant: (Boolean) -> Boolean): Toggle {
    val sw = Switch(this)
    var quiet = false                                       // set from code: not a request
    val checked = intArrayOf(android.R.attr.state_checked)
    sw.apply {
        text = label; textSize = 15f; setTextColor(enabledInk(INK)); isChecked = on
        thumbTintList = ColorStateList(arrayOf(checked, intArrayOf()), intArrayOf(ACCENT, Look.switchOff))
        trackTintList = ColorStateList(arrayOf(checked, intArrayOf()), intArrayOf(Color.argb(0x80, Color.red(ACCENT), Color.green(ACCENT), Color.blue(ACCENT)), Look.trackOff))
        background = ripple(round(FIELD, 14)); minHeight = px(50); setPadding(px(18), px(8), px(14), px(8)); switchPadding = px(12)
    }
    fun set(v: Boolean) { quiet = true; sw.isChecked = v; quiet = false }
    sw.setOnCheckedChangeListener { _, v -> if (!quiet) { val now = onWant(v); if (now != v) set(now) } }
    return Toggle(sw) { set(it) }
}

/**
 * One choice out of many: a row that shows the chosen one and opens the list under it. [hints] is a second, smaller line for an
 * entry ("" for none). Returns the row and a setter for the shown choice.
 */
internal fun MainActivity.dropdown(title: String, labels: List<String>, start: Int, hints: List<String> = emptyList(), onPick: (Int) -> Unit): Pair<View, (Int) -> Unit> {
    var sel = start.coerceIn(0, maxOf(0, labels.size - 1))
    val value = TextView(this).apply { textSize = 15f; setTextColor(INK); gravity = Gravity.END; setSingleLine() }
    val head = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
        background = ripple(round(FIELD, 14)); minimumHeight = px(50); setPadding(px(18), px(6), px(16), px(6)); isClickable = true; isFocusable = true
        addView(TextView(this@dropdown).apply { text = title; textSize = 14f; setTextColor(MUTED) })
        addView(value, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginStart = px(12) })
        addView(TextView(this@dropdown).apply { text = "  ▾"; textSize = 15f; setTextColor(ACCENT) })
    }
    fun show(i: Int) { sel = i.coerceIn(0, maxOf(0, labels.size - 1)); value.text = labels.getOrElse(sel) { "" }; head.contentDescription = "$title: ${value.text}" }
    head.setOnClickListener {
        var pop: PopupWindow? = null
        val list = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(px(6), px(6), px(6), px(6)) }
        var chosen: View? = null
        labels.forEachIndexed { i, s ->
            val item = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL; setPadding(px(14), px(11), px(14), px(11)); isClickable = true; isFocusable = true
                background = ripple(round(if (i == sel) FIELD else Color.TRANSPARENT, 10), 10)
                addView(TextView(this@dropdown).apply { text = s; textSize = 15f; setTextColor(if (i == sel) ACCENT else INK) })
                hints.getOrNull(i)?.takeIf { it.isNotEmpty() }?.let { h -> addView(TextView(this@dropdown).apply { text = h; textSize = 12f; setTextColor(MUTED) }) }
                setOnClickListener { pop?.dismiss(); if (i != sel) { show(i); onPick(i) } }
            }
            if (i == sel) chosen = item
            list.addView(item, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
        }
        val scroll = ScrollView(this).apply { addView(list) }
        list.measure(View.MeasureSpec.makeMeasureSpec(head.width, View.MeasureSpec.EXACTLY), View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED))
        val most = (resources.displayMetrics.heightPixels * 0.5f).toInt()
        pop = PopupWindow(scroll, head.width, minOf(list.measuredHeight, most), true).apply {
            setBackgroundDrawable(round(CARD, 16).apply { setStroke(px(1), FIELD) }); elevation = px(8).toFloat()
        }
        pop?.showAsDropDown(head, 0, px(4))
        chosen?.let { c -> scroll.post { scroll.scrollTo(0, maxOf(0, c.top - px(40))) } }
    }
    show(sel)
    return head to { i: Int -> show(i) }
}

/** One line always: a label wider than its view (long languages) is drawn smaller, down to 10 sp, instead of wrapping or being cut;
 *  measured in bold so a chosen look fits too. Kept on later text changes (it measures at each layout). */
internal fun TextView.fitOneLine(maxSp: Float) {
    setSingleLine(); textSize = maxSp
    addOnLayoutChangeListener { _, l, _, r, _, _, _, _, _ ->
        val avail = r - l - paddingLeft - paddingRight; if (avail <= 0) return@addOnLayoutChangeListener
        val k = resources.displayMetrics.scaledDensity; val pt = android.graphics.Paint(paint).apply { typeface = android.graphics.Typeface.DEFAULT_BOLD }
        var sp = maxSp; while (sp > 10f && pt.apply { textSize = sp * k }.measureText(text.toString()) > avail) sp -= 0.5f
        if (kotlin.math.abs(textSize - sp * k) > 0.5f) post { textSize = sp }
    }
}
