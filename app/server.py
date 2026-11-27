"""WebSocket stream of the live TrayState for a future AR client (Unity / Android XR).

    ws://<laptop>:8765/state   -> JSON TrayState (+ copilot) messages, at most 10 per second

Start with `python main.py --serve`. Read-only: clients can't change anything.
"""
from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

MAX_RATE_HZ = 10


class StateServer:
    def __init__(self, host: str = "0.0.0.0", port: int = 8765):
        self.host, self.port = host, port
        self._latest: str | None = None
        self._version = 0
        self.clients = 0
        threading.Thread(target=self._run, daemon=True).start()

    def publish(self, state: dict[str, Any]) -> None:
        self._latest = json.dumps(state, default=str)
        self._version += 1

    def _run(self) -> None:
        from websockets.asyncio.server import serve

        async def handler(ws) -> None:
            if ws.request.path != "/state":
                await ws.close(code=1008, reason="use /state")
                return
            self.clients += 1
            seen = -1
            try:
                while True:
                    if self._version != seen and self._latest is not None:
                        seen = self._version
                        await ws.send(self._latest)
                    await asyncio.sleep(1 / MAX_RATE_HZ)
            except Exception:  # noqa: BLE001 - client went away
                pass
            finally:
                self.clients -= 1

        async def main() -> None:
            async with serve(handler, self.host, self.port):
                await asyncio.Future()

        asyncio.run(main())
