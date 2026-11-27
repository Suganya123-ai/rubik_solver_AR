"""The glasses' own camera, through the Beam Pro ("SPD Copilot Bridge", android_bridge/).

    Beam Pro --ws://<laptop>:8766/feed-->  camera frames (4-byte frame number + JPEG)  -> BridgeSource
    Beam Pro <--ws://<laptop>:8766/feed--  one JSON reply per frame, once the app has taken it:
                                           {"id", "text": the current instruction, "progress": "3/12"}
    Beam Pro <--ws://<laptop>:8766/view--  the glasses view as JPEG pictures (?camera=1 with the camera
                                           picture, ?camera=0 guide only: black is see-through on the lenses)
    http://<laptop>:8766/                  "SPD Copilot bridge is running" (check from the phone's browser)

The XREAL glasses can't be read by the Mac (no video interface); on the Beam Pro their camera can be switched
on with XREAL's libraries, as in the cube tutor. One frame is in flight at a time: the phone sends the next one
when the reply to the last one comes, so a slow network never builds a queue.

    python main.py --source bridge            # laptop window; the phone shows the guide on the glasses
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from http import HTTPStatus
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from app.capture import FrameSource, apply_flip

log = logging.getLogger("spd.bridge")
DEFAULT_PORT = 8766


class BridgeServer:
    _servers: dict[int, "BridgeServer"] = {}

    @classmethod
    def get(cls, port: int = DEFAULT_PORT, host: str = "0.0.0.0") -> "BridgeServer":
        if port not in cls._servers:
            cls._servers[port] = cls(host, port)
        return cls._servers[port]

    def __init__(self, host: str, port: int):
        self.host, self.port = host, port
        self._cond = threading.Condition()
        self._frame: tuple[int, bytes, float] | None = None  # newest camera frame: (number, JPEG, arrival)
        self._taken = -1  # number of the frame the app last took
        self.info: dict = {"text": "", "progress": ""}
        self._views: dict[bool, tuple[int, bytes]] = {}  # with camera? -> (version, JPEG)
        self.view_clients = {True: 0, False: 0}
        self.feed_clients = 0
        self.frames_in = 0
        self.last_frame_t = 0.0
        threading.Thread(target=self._run, daemon=True, name="bridge-server").start()

    # ---- used by the app (any thread) ------------------------------------------------------------------
    def take_frame(self, timeout: float) -> np.ndarray | None:
        """The newest camera frame not taken yet (waits up to `timeout`), decoded; None if none came."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._frame is not None and self._frame[0] != self._taken, timeout):
                return None
            fid, jpeg, _ = self._frame
            self._taken = fid
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        return img

    def publish_view(self, with_camera: bool, jpeg: bytes) -> None:
        v = self._views.get(with_camera, (0, b""))[0] + 1
        self._views[with_camera] = (v, jpeg)

    def wants_view(self, with_camera: bool) -> bool:
        return self.view_clients[with_camera] > 0

    @property
    def connected(self) -> bool:
        return self.feed_clients > 0 and time.monotonic() - self.last_frame_t < 3

    # ---- the server --------------------------------------------------------------------------------------
    def _run(self) -> None:
        from websockets.asyncio.server import serve

        def process_request(connection, request):
            if request.headers.get("Upgrade", "").lower() != "websocket":  # a browser checking the address
                return connection.respond(HTTPStatus.OK, "SPD Copilot bridge is running\n")
            return None

        async def feed(ws) -> None:
            self.feed_clients += 1
            try:
                async for msg in ws:
                    if not isinstance(msg, (bytes, bytearray)) or len(msg) < 8:
                        continue
                    fid = int.from_bytes(msg[:4], "big")
                    with self._cond:
                        self._frame = (fid, bytes(msg[4:]), time.monotonic())
                        self.frames_in += 1
                        self.last_frame_t = time.monotonic()
                        self._cond.notify_all()
                    t0 = time.monotonic()  # answer when the app has taken it (or after 1.5 s): paces the phone
                    while self._taken != fid and self._frame[0] == fid and time.monotonic() - t0 < 1.5:
                        await asyncio.sleep(0.005)
                    await ws.send(json.dumps({"id": fid, **self.info}))
            except Exception:  # noqa: BLE001 - phone went away
                pass
            finally:
                self.feed_clients -= 1

        async def view(ws, with_camera: bool) -> None:
            self.view_clients[with_camera] += 1
            seen = -1
            try:
                while True:
                    v, jpeg = self._views.get(with_camera, (0, b""))
                    if v != seen and jpeg:
                        seen = v
                        await ws.send(jpeg)  # waits while the phone is still receiving: latest only, never a queue
                    await asyncio.sleep(0.02)
            except Exception:  # noqa: BLE001
                pass
            finally:
                self.view_clients[with_camera] -= 1

        async def handler(ws) -> None:
            url = urlparse(ws.request.path)
            if url.path == "/feed":
                await feed(ws)
            elif url.path == "/view":
                cam = parse_qs(url.query).get("camera", ["1"])[0] not in ("0", "false", "no")
                await view(ws, cam)
            else:
                await ws.close(code=1008, reason="use /feed or /view")

        async def main() -> None:
            async with serve(handler, self.host, self.port, process_request=process_request,
                             max_size=8 * 1024 * 1024, ping_interval=10):
                await asyncio.Future()

        try:
            asyncio.run(main())
        except OSError as e:  # port in use
            log.error("bridge server could not start on port %s: %s", self.port, e)


class BridgeSource(FrameSource):
    """Camera frames from the Beam Pro. Patient: the laptop app usually starts before the phone connects."""

    patient = True

    def __init__(self, port: int = DEFAULT_PORT, flip: str = "none"):
        self.port, self.flip = port, flip
        self.server: BridgeServer | None = None

    def open(self) -> bool:
        self.server = BridgeServer.get(self.port)
        return True

    def read(self) -> np.ndarray | None:
        frame = self.server.take_frame(timeout=0.25) if self.server else None
        return apply_flip(frame, self.flip) if frame is not None else None


def local_addresses(port: int = DEFAULT_PORT) -> list[str]:
    """Addresses the phone can type: the Mac's name (survives hotspot reconnects) first, then its numbers."""
    import socket
    out = []
    try:
        name = socket.gethostname()
        out.append(f"{name if name.endswith('.local') else name + '.local'}:{port}")
    except OSError:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # no packet is sent: just asks which interface would be used
        out.append(f"{s.getsockname()[0]}:{port}")
        s.close()
    except OSError:
        pass
    return out


__all__ = ["BridgeServer", "BridgeSource", "local_addresses", "DEFAULT_PORT"]
