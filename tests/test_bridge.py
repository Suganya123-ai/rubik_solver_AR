"""The Beam Pro bridge: camera frames in (one in flight, answered with the instruction), guide pictures out."""
import asyncio
import json
import socket
import threading
import time

import cv2
import numpy as np

from app.bridge import BridgeServer, BridgeSource


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_frames_in_instruction_back_guide_out():
    from websockets.asyncio.client import connect
    port = free_port()
    src = BridgeSource(port)
    src.open()
    src.server.info = {"text": "Place the Kelly hemostat in slot B1", "progress": "1/12"}
    time.sleep(0.5)  # server thread starting
    frame = np.full((240, 320, 3), (10, 200, 30), np.uint8)
    jpg = cv2.imencode(".jpg", frame)[1].tobytes()
    got = {}

    def app_side():  # the app's capture loop takes the frame, then publishes a guide picture
        got["frame"] = src.read()
        while got.get("frame") is None:
            got["frame"] = src.read()
        src.server.publish_view(False, b"\xff\xd8guide")

    async def phone():
        async with connect(f"ws://127.0.0.1:{port}/view?camera=0") as view:
            async with connect(f"ws://127.0.0.1:{port}/feed") as feed:
                threading.Thread(target=app_side, daemon=True).start()
                await feed.send((7).to_bytes(4, "big") + jpg)
                got["reply"] = json.loads(await asyncio.wait_for(feed.recv(), 3))
            got["view"] = await asyncio.wait_for(view.recv(), 3)

    asyncio.run(phone())
    assert got["reply"] == {"id": 7, "text": "Place the Kelly hemostat in slot B1", "progress": "1/12"}
    assert got["frame"].shape == (240, 320, 3) and abs(int(got["frame"][0, 0, 1]) - 200) < 10
    assert got["view"] == b"\xff\xd8guide"


def test_waits_patiently_without_a_phone():
    src = BridgeSource(free_port())
    src.open()
    t0 = time.monotonic()
    assert src.read() is None and time.monotonic() - t0 < 1.0
    assert src.patient and BridgeServer.get(src.port) is src.server
