package com.reveng26.xrcam

import android.app.Presentation
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.hardware.display.DisplayManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.Display
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.ImageView
import android.widget.LinearLayout

/**
 * Puts the SPD Copilot guide on the glasses' own screen.
 *
 * The Beam Pro treats the glasses as a second display, not a mirror of the phone, so an app only appears
 * there if it puts something there on purpose: Android's Presentation does exactly that. It shows the guide
 * pictures the laptop draws (GuideReceiver); the phone keeps the buttons. Black is see-through on the
 * glasses, so in "guide only" mode just the outlines, arrow and instruction float in view.
 *
 * The display can go away and come back (the glasses reconnect when their camera is switched on), so this
 * follows displays being added and removed.
 *
 * The glasses have two modes: 1920x1080 (one picture for both eyes) and 3840x1080 (side-by-side 3D: left
 * half to the left eye, right half to the right eye). The normal mode is asked for; if the glasses stay in
 * the wide mode the picture is shown twice, side by side, so each eye sees all of it.
 */
class GlassesScreen(private val context: Context) {

    companion object { private const val TAG = "GlassesScreen" }

    private val displays = context.getSystemService(Context.DISPLAY_SERVICE) as DisplayManager
    private val main = Handler(Looper.getMainLooper())
    private var presentation: GuidePresentation? = null
    private var last: Bitmap? = null

    var onChange: (showing: Boolean) -> Unit = {}

    private val listener = object : DisplayManager.DisplayListener {
        override fun onDisplayAdded(displayId: Int) = main.post { show() }.let {}
        override fun onDisplayRemoved(displayId: Int) {
            if (presentation?.display?.displayId == displayId) main.post { hide(); show() }
        }
        override fun onDisplayChanged(displayId: Int) {
            // A Presentation closes itself when its display changes size (the mode switch asked for below,
            // or the glasses going into / out of 3D mode): put the guide back.
            main.post {
                if (presentation?.isShowing != true) {
                    presentation = null
                    show()
                }
            }
        }
    }

    fun start() {
        displays.registerDisplayListener(listener, main)
        show()
    }

    fun stop() {
        displays.unregisterDisplayListener(listener)
        hide()
    }

    val showing: Boolean get() = presentation != null

    /** The newest guide picture (main thread). */
    fun show(picture: Bitmap) {
        last = picture
        presentation?.show(picture)
    }

    private fun show() {
        if (presentation != null) return
        val display = displays.getDisplays(DisplayManager.DISPLAY_CATEGORY_PRESENTATION).firstOrNull() ?: run {
            onChange(false)
            return
        }
        try {
            presentation = GuidePresentation(context, display).also { p ->
                p.show()
                last?.let { p.show(it) }
            }
            Log.d(TAG, "guide shown on display ${display.displayId} (${display.name})")
            onChange(true)
        } catch (e: WindowManager.InvalidDisplayException) {  // the display went away while we were opening it
            Log.w(TAG, "glasses display not usable: ${e.message}")
            presentation = null
            onChange(false)
        }
    }

    private fun hide() {
        try { presentation?.dismiss() } catch (_: Exception) {}
        presentation = null
        onChange(false)
    }

    private class GuidePresentation(context: Context, display: Display) : Presentation(context, display) {

        private val views = mutableListOf<ImageView>()

        override fun onCreate(savedInstanceState: Bundle?) {
            super.onCreate(savedInstanceState)
            // Ask for the normal mode (one picture for both eyes), at its fastest refresh rate.
            val normal = display.supportedModes.filter { it.physicalWidth <= 1920 }.maxByOrNull { it.refreshRate }
            if (normal != null && display.mode.modeId != normal.modeId) {
                window?.let { w -> w.attributes = w.attributes.apply { preferredDisplayModeId = normal.modeId } }
                Log.d(TAG, "asked the glasses for mode " + normal.physicalWidth + "x" + normal.physicalHeight)
            }
            val wide = display.mode.physicalWidth >= 3 * display.mode.physicalHeight  // still side-by-side 3D
            val row = LinearLayout(context).apply {
                orientation = LinearLayout.HORIZONTAL
                setBackgroundColor(Color.BLACK)
            }
            repeat(if (wide) 2 else 1) {
                val v = ImageView(context).apply {
                    scaleType = ImageView.ScaleType.FIT_CENTER
                    setBackgroundColor(Color.BLACK)
                }
                row.addView(v, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f))
                views.add(v)
            }
            setContentView(row, ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))
            window?.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            Log.d(TAG, "glasses screen " + display.mode.physicalWidth + "x" + display.mode.physicalHeight +
                ": " + views.size + " copy/copies of the guide")
        }

        fun show(picture: Bitmap) = views.forEach { it.setImageBitmap(picture) }
    }
}
