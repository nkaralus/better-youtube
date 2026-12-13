"""Enumerate top-level windows and pick one to capture."""
from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass

import win32gui
import win32process

BROWSER_EXES = {"chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe", "vivaldi.exe"}

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    exe: str
    width: int
    height: int

    def label(self) -> str:
        return f"{self.title[:70]}  [{self.exe}, {self.width}x{self.height}]"


def _exe_name(hwnd: int) -> str:
    _, pid = win32process.GetWindowThreadProcessId(hwnd)
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return "?"
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = ctypes.c_uint(1024)
        if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return os.path.basename(buf.value).lower()
        return "?"
    finally:
        k32.CloseHandle(h)


def list_windows(browsers_only: bool = True) -> list[WindowInfo]:
    found: list[WindowInfo] = []

    def cb(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        title = win32gui.GetWindowText(hwnd)
        if not title:
            return
        l, t, r, b = win32gui.GetWindowRect(hwnd)
        if r - l < 200 or b - t < 150:
            return
        exe = _exe_name(hwnd)
        if browsers_only and exe not in BROWSER_EXES:
            return
        found.append(WindowInfo(hwnd, title, exe, r - l, b - t))

    win32gui.EnumWindows(cb, None)
    return found


def pick_window(query: str | None = None, browsers_only: bool = True) -> WindowInfo:
    """Return a window matching `query` (title substring) or ask interactively."""
    wins = list_windows(browsers_only)
    if query:
        q = query.lower()
        matches = [w for w in wins if q in w.title.lower()]
        if not matches and browsers_only:
            matches = [w for w in list_windows(False) if q in w.title.lower()]
        if not matches:
            raise SystemExit(f"No window title contains {query!r}. Use --list to see candidates.")
        return matches[0]
    if not wins:
        wins = list_windows(False)
        if not wins:
            raise SystemExit("No capturable windows found.")
        print("No browser windows found; showing all windows.")
    for i, w in enumerate(wins):
        print(f"  [{i}] {w.label()}")
    while True:
        raw = input("Window to capture (number): ").strip()
        if raw.isdigit() and int(raw) < len(wins):
            return wins[int(raw)]
        print("Invalid choice.")
