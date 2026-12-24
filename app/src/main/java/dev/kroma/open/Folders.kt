package dev.kroma.open

import android.content.Context

/** The gallery folders the app saves into (Pictures/<name>, Music/<name>): this edition has always been called Metheus. */
internal object Folders {
    @Suppress("UNUSED_PARAMETER") fun decide(ctx: Context) {}
    /** the folder's name under Pictures/ and Music/ */
    @Suppress("UNUSED_PARAMETER") fun name(ctx: Context): String = "Metheus"
    fun pictures(ctx: Context) = "Pictures/" + name(ctx)
    fun music(ctx: Context) = "Music/" + name(ctx)
}
