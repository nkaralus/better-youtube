"""Borderless, resizable GLFW window with drag-to-move / corner-resize and hotkeys."""
from __future__ import annotations

import glfw
import moderngl

GRIP = 28  # px square in the bottom-right corner that resizes


class OutputWindow:
    def __init__(self, size: tuple[int, int], title: str, topmost: bool, vsync: bool, aspect: float):
        if not glfw.init():
            raise RuntimeError("glfw.init failed")
        mode = glfw.get_video_mode(glfw.get_primary_monitor())
        k = min(1.0, 0.9 * mode.size.width / size[0], 0.9 * mode.size.height / size[1])
        size = (max(320, int(size[0] * k)), max(180, int(size[1] * k)))
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.DECORATED, glfw.FALSE)
        glfw.window_hint(glfw.RESIZABLE, glfw.TRUE)
        glfw.window_hint(glfw.FLOATING, glfw.TRUE if topmost else glfw.FALSE)
        glfw.window_hint(glfw.SCALE_TO_MONITOR, glfw.FALSE)
        self.win = glfw.create_window(size[0], size[1], title, None, None)
        if not self.win:
            glfw.terminate()
            raise RuntimeError("could not create window")
        glfw.make_context_current(self.win)
        glfw.swap_interval(1 if vsync else 0)
        self.ctx = moderngl.create_context()
        self.aspect = aspect
        self.topmost = topmost
        self.show_hud = True
        self.fullscreen = False
        self.requests: set[str] = set()  # one-shot UI requests polled by main
        self._windowed = (100, 100, *size)
        self._drag = None
        glfw.set_key_callback(self.win, self._on_key)
        glfw.set_mouse_button_callback(self.win, self._on_mouse)
        glfw.set_scroll_callback(self.win, self._on_scroll)

    # -- state -------------------------------------------------------------
    @property
    def should_close(self) -> bool:
        return glfw.window_should_close(self.win)

    @property
    def fb_size(self) -> tuple[int, int]:
        return glfw.get_framebuffer_size(self.win)

    def swap(self) -> None:
        glfw.swap_buffers(self.win)

    def poll(self) -> None:
        glfw.poll_events()
        if self._drag:
            self._update_drag()

    def close(self) -> None:
        glfw.destroy_window(self.win)
        glfw.terminate()

    def set_title(self, t: str) -> None:
        glfw.set_window_title(self.win, t)

    def set_topmost(self, on: bool) -> None:
        self.topmost = on
        glfw.set_window_attrib(self.win, glfw.FLOATING, glfw.TRUE if on else glfw.FALSE)

    def set_aspect(self, aspect: float) -> None:
        self.aspect = aspect
        w, h = glfw.get_window_size(self.win)
        if not self.fullscreen:
            glfw.set_window_size(self.win, w, max(1, round(w / aspect)))

    def toggle_fullscreen(self) -> None:
        if not self.fullscreen:
            x, y = glfw.get_window_pos(self.win)
            w, h = glfw.get_window_size(self.win)
            self._windowed = (x, y, w, h)
            mon = glfw.get_primary_monitor()
            mode = glfw.get_video_mode(mon)
            glfw.set_window_monitor(self.win, mon, 0, 0, mode.size.width, mode.size.height, mode.refresh_rate)
        else:
            x, y, w, h = self._windowed
            glfw.set_window_monitor(self.win, None, x, y, w, h, 0)
        self.fullscreen = not self.fullscreen
        glfw.swap_interval(1 if self._vsync_on() else 0)

    def _vsync_on(self) -> bool:
        return True

    # -- input ---------------------------------------------------------------
    def _on_key(self, win, key, scancode, action, mods):
        if action != glfw.PRESS:
            return
        k = glfw.KEY_H, glfw.KEY_F1
        if key in k:
            self.show_hud = not self.show_hud
        elif key == glfw.KEY_T:
            self.set_topmost(not self.topmost)
        elif key in (glfw.KEY_F, glfw.KEY_F11):
            self.toggle_fullscreen()
        elif key == glfw.KEY_C:
            self.requests.add("cas")
        elif key == glfw.KEY_U:
            self.requests.add("backend")
        elif key == glfw.KEY_LEFT_BRACKET:
            self.requests.add("sharp-")
        elif key == glfw.KEY_RIGHT_BRACKET:
            self.requests.add("sharp+")
        elif key == glfw.KEY_R:
            self.requests.add("recrop")
        elif key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
            glfw.set_window_should_close(win, True)

    def _on_scroll(self, win, dx, dy):
        if self.fullscreen:
            return
        w, h = glfw.get_window_size(win)
        nw = max(320, int(w * (1.1 if dy > 0 else 1 / 1.1)))
        glfw.set_window_size(win, nw, max(1, round(nw / self.aspect)))

    def _on_mouse(self, win, button, action, mods):
        if button != glfw.MOUSE_BUTTON_LEFT or self.fullscreen:
            return
        if action == glfw.PRESS:
            cx, cy = glfw.get_cursor_pos(win)
            wx, wy = glfw.get_window_pos(win)
            w, h = glfw.get_window_size(win)
            mode = "resize" if (cx > w - GRIP and cy > h - GRIP) else "move"
            self._drag = (mode, wx + cx, wy + cy, wx, wy, w, h)
        else:
            self._drag = None

    def _update_drag(self):
        mode, sx, sy, wx, wy, w, h = self._drag
        cx, cy = glfw.get_cursor_pos(self.win)
        px, py = glfw.get_window_pos(self.win)
        ax, ay = px + cx, py + cy
        if mode == "move":
            glfw.set_window_pos(self.win, int(wx + ax - sx), int(wy + ay - sy))
        else:
            nw = max(320, int(w + ax - sx))
            glfw.set_window_size(self.win, nw, max(1, round(nw / self.aspect)))
