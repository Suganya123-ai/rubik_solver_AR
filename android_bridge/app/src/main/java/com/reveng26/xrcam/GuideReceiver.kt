package com.reveng26.xrcam

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Handler
import android.os.Looper
import android.util.Log
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Receives the guide - the glasses view drawn by SPD Copilot on the laptop - as JPEG pictures from
 * ws://<laptop>:8766/view, and hands each one (decoded) to [onPicture] on the main thread.
 *
 * [withCamera]: true = the camera picture with the guide on it; false = the guide only, on black (black is
 * see-through on the glasses, so only the outlines, arrow and instruction float in view).
 * Only the newest picture matters: while one is still being decoded, the next is skipped (never a queue).
 */
class GuideReceiver(
    private val address: String,
    private val onPicture: (Bitmap) -> Unit,
    private val onStatus: (String) -> Unit,
) {
    companion object { private const val TAG = "GuideReceiver" }

    var withCamera = false
        set(value) {
            if (field == value) return
            field = value
            socket?.close(1000, null)  // reconnects with the other kind of picture
        }

    private val main = Handler(Looper.getMainLooper())
    private val decoder = Executors.newSingleThreadExecutor()
    private val busy = AtomicBoolean(false)
    private val client = OkHttpClient.Builder()
        .connectTimeout(5, TimeUnit.SECONDS)
        .readTimeout(0, TimeUnit.SECONDS)
        .pingInterval(10, TimeUnit.SECONDS)
        .build()
    private var socket: WebSocket? = null
    @Volatile private var running = false
    private var pictures = 0
    private var windowStart = 0L

    fun start() {
        running = true
        connect()
    }

    fun stop() {
        running = false
        main.removeCallbacksAndMessages(null)
        socket?.close(1000, null)
        socket = null
        decoder.shutdown()
    }

    private fun connect() {
        if (!running) return
        val url = "ws://$address/view?camera=" + if (withCamera) "1" else "0"
        socket = client.newWebSocket(Request.Builder().url(url).build(), listener)
    }

    private val listener = object : WebSocketListener() {
        override fun onOpen(webSocket: WebSocket, response: Response) {
            windowStart = System.currentTimeMillis()
            pictures = 0
        }

        override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
            if (!busy.compareAndSet(false, true)) return  // still showing the last one: skip this
            val data = bytes.toByteArray()
            decoder.execute {
                try {
                    val bmp = BitmapFactory.decodeByteArray(data, 0, data.size)
                    if (bmp != null) main.post { onPicture(bmp) }
                } catch (e: Exception) {
                    Log.w(TAG, "bad picture", e)
                } finally {
                    busy.set(false)
                }
            }
            pictures++
            val now = System.currentTimeMillis()
            if (now - windowStart >= 3000) {
                onStatus("Guide %.0f pictures/s".format(pictures * 1000.0 / (now - windowStart)))
                windowStart = now
                pictures = 0
            }
        }

        override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
            Log.w(TAG, "guide connection failed: ${t.message}")
            main.postDelayed({ connect() }, 2000)
        }

        override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
            main.postDelayed({ connect() }, 300)
        }
    }
}
