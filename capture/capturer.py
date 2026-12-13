"""Windows Graphics Capture wrapper with a latest-frame mailbox.

windows-capture hands frames to Python as CPU-mapped BGRA buffers, so the pixels are
copied once into a persistent array here and uploaded to the GPU by the renderer.
"""
from __future__ import annotations

import threading

import numpy as np
from windows_capture import WindowsCapture


class WindowCapture:
    def __init__(self, hwnd: int, cursor: bool = False):
        self.hwnd = hwnd
        self._lock = threading.Lock()
        self._buf: np.ndarray | None = None
        self._seq = 0
        self._closed = threading.Event()
        self._control = None
        self._cap = WindowsCapture(cursor_capture=cursor, draw_border=False, window_hwnd=hwnd)

        @self._cap.event
        def on_frame_arrived(frame, control):
            src = frame.frame_buffer
            with self._lock:
                if self._buf is None or self._buf.shape != src.shape:
                    self._buf = np.empty_like(src)
                np.copyto(self._buf, src)
                self._seq += 1

        @self._cap.event
        def on_closed():
            self._closed.set()

    def start(self) -> None:
        self._control = self._cap.start_free_threaded()

    def stop(self) -> None:
        if self._control is not None:
            try:
                self._control.stop()
            except Exception:
                pass
            self._control = None

    @property
    def closed(self) -> bool:
        return self._closed.is_set() or (self._control is not None and self._control.is_finished())

    def consume(self, last_seq: int, fn):
        """If a frame newer than last_seq exists, call fn(bgra_array) under the lock
        (so the buffer cannot change mid-upload) and return the new seq."""
        with self._lock:
            if self._buf is None or self._seq == last_seq:
                return last_seq
            fn(self._buf)
            return self._seq
