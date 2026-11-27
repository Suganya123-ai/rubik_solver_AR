package com.reveng26.xrcam

import android.graphics.Bitmap
import android.graphics.Rect
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.PixelCopy
import android.view.Surface
import android.view.TextureView
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString.Companion.toByteString
import java.io.ByteArrayOutputStream
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * Sends the glasses' camera picture to SPD Copilot on the laptop: ws://<laptop>:8766/feed.
 *
 * The WHOLE view is sent (the whole tray mat has to be in it), shrunk to [width] pixels wide (the camera is
 * 2048x1512), as JPEG: 4-byte frame number + JPEG. One frame is in flight at a time: the laptop answers
 * when its app has taken the frame, and the answer carries the current instruction ({"text", "progress"}),
 * which the phone shows. So a slow network never builds a queue.
 *
 * Plain ws:// (the laptop app is not a web page; no certificate needed on the user's own network).
 */
class TrayUploader(
    private val picture: TextureView,
    private val address: String,
    /** The surface the decoder draws into (the picture at full size). */
    private val surface: () -> Surface?,
    private val onStatus: (String) -> Unit,
    private val onInstruction: (text: String, progress: String) -> Unit,
) {
    companion object {
        private const val TAG = "TrayUploader"
        private const val VIDEO_WIDTH = 2048
        private const val VIDEO_HEIGHT = 1512
        private const val QUALITY = 80
        private const val REPLY_TIMEOUT_MS = 2500L
        val WIDTHS = intArrayOf(960, 1280, 1600)
    }

    /** Width of the pictures sent: 960 (fastest), 1280 (default), 1600 (sharpest). */
    @Volatile var width = 1280

    private val main = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor()
    private var bitmap: Bitmap? = null
    @Volatile private var fastCopy = true
    private val client = OkHttpClient.Builder()
        .connectTimeout(5, TimeUnit.SECONDS)
        .pingInterval(10, TimeUnit.SECONDS)
        .build()
    private var socket: WebSocket? = null
    @Volatile private var running = false
    @Volatile private var waitingSince = 0L
    private var frameId = 0
    private var sent = 0
    private var windowStart = 0L
    private var lastRoundTrip = 0L
    private var lastKb = 0

    fun start() {
        running = true
        connect()
        main.postDelayed(watchdog, 1000)
    }

    fun stop() {
        running = false
        main.removeCallbacksAndMessages(null)
        socket?.close(1000, null)
        socket = null
        worker.shutdown()
    }

    private fun connect() {
        if (!running) return
        onStatus("Connecting to $address…")
        socket = client.newWebSocket(Request.Builder().url("ws://$address/feed").build(), listener)
    }

    private val listener = object : WebSocketListener() {
        override fun onOpen(webSocket: WebSocket, response: Response) {
            onStatus("Connected to the laptop")
            windowStart = System.currentTimeMillis()
            sent = 0
            sendNext()
        }

        override fun onMessage(webSocket: WebSocket, text: String) {  // the laptop took that frame
            try {
                val json = org.json.JSONObject(text)
                onInstruction(json.optString("text"), json.optString("progress"))
            } catch (_: Exception) { }
            lastRoundTrip = System.currentTimeMillis() - waitingSince
            waitingSince = 0
            sent++
            val now = System.currentTimeMillis()
            if (now - windowStart >= 2000) {
                onStatus("Sending %.0f frames/s · %d ms · %d KB · %d px".format(
                    sent * 1000.0 / (now - windowStart), lastRoundTrip, lastKb, width))
                windowStart = now
                sent = 0
            }
            sendNext()
        }

        override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
            Log.w(TAG, "connection failed: ${t.message}")
            onStatus("Can't reach $address (${t.message ?: t.javaClass.simpleName}) — retrying")
            waitingSince = 0
            main.postDelayed({ connect() }, 2000)
        }

        override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
            waitingSince = 0
            main.postDelayed({ connect() }, 2000)
        }
    }

    /** Grabs the whole current picture (on the main thread), then encodes and sends it off the main thread. */
    private fun sendNext() {
        if (!running) return
        main.post {
            if (!running) return@post
            if (!picture.isAvailable) {  // the decoder hasn't drawn anything yet
                main.postDelayed({ sendNext() }, 200)
                return@post
            }
            val w = width
            val h = w * VIDEO_HEIGHT / VIDEO_WIDTH
            val bmp = bitmap?.takeIf { it.width == w && it.height == h }
                ?: Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).also { bitmap?.recycle(); bitmap = it }
            val source = surface()
            if (source == null || !source.isValid || !fastCopy) {
                picture.getBitmap(bmp)
                encodeAndSend(bmp)
                return@post
            }
            try {  // copied and shrunk on the graphics chip, straight from the decoder's picture
                PixelCopy.request(source, Rect(0, 0, VIDEO_WIDTH, VIDEO_HEIGHT), bmp, { result ->
                    if (result != PixelCopy.SUCCESS) {
                        Log.w(TAG, "fast copy failed ($result), using the slow way")
                        fastCopy = false
                        picture.getBitmap(bmp)
                    }
                    encodeAndSend(bmp)
                }, main)
            } catch (e: Exception) {
                Log.w(TAG, "fast copy refused, using the slow way", e)
                fastCopy = false
                picture.getBitmap(bmp)
                encodeAndSend(bmp)
            }
        }
    }

    private fun encodeAndSend(bmp: Bitmap) {
        worker.execute {
            try {
                val out = ByteArrayOutputStream(160 * 1024)
                val id = ++frameId
                out.write(byteArrayOf((id ushr 24).toByte(), (id ushr 16).toByte(), (id ushr 8).toByte(), id.toByte()))
                bmp.compress(Bitmap.CompressFormat.JPEG, QUALITY, out)
                lastKb = out.size() / 1024
                waitingSince = System.currentTimeMillis()
                if (socket?.send(out.toByteArray().toByteString()) != true) waitingSince = 0
            } catch (e: Exception) {
                Log.w(TAG, "send failed", e)
                waitingSince = 0
            }
        }
    }

    /** If a reply never comes (a dropped packet), carry on with a fresh frame. */
    private val watchdog = object : Runnable {
        override fun run() {
            if (!running) return
            val since = waitingSince
            if (since != 0L && System.currentTimeMillis() - since > REPLY_TIMEOUT_MS) {
                waitingSince = 0
                sendNext()
            }
            main.postDelayed(this, 1000)
        }
    }
}
