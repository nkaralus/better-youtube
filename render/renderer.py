"""GL passes: source texture -> bicubic resample (with crop) -> CAS -> window, plus HUD."""
from __future__ import annotations

import moderngl
import numpy as np

from . import shaders
from .hud import render_hud


class Renderer:
    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self.sharpness = 0.6
        self.cas_on = True
        self._slots: dict = {}
        self.active = -1
        self.detail = 0.0
        self._mid: moderngl.Texture | None = None
        self._mid_fbo: moderngl.Framebuffer | None = None
        self._hud_tex: moderngl.Texture | None = None
        self._hud_size = (0, 0)
        self.crop = (0, 0, 1, 1)  # l, t, r, b in source pixels

        self.p_bicubic = ctx.program(vertex_shader=shaders.VERT, fragment_shader=shaders.BICUBIC_FRAG)
        self.p_cas = ctx.program(vertex_shader=shaders.VERT, fragment_shader=shaders.CAS_FRAG)
        self.p_blit = ctx.program(vertex_shader=shaders.VERT, fragment_shader=shaders.BLIT_FRAG)
        self.p_hud = ctx.program(vertex_shader=shaders.HUD_VERT, fragment_shader=shaders.HUD_FRAG)
        self.vao = {n: ctx.vertex_array(p, []) for n, p in
                    (("bicubic", self.p_bicubic), ("cas", self.p_cas), ("blit", self.p_blit), ("hud", self.p_hud))}

    # -- uploads (each slot owns a texture; slot -1 is the CPU-upload path) --------------
    def _slot(self, slot: int, w: int, h: int, gpu: bool):
        from .cuda_gl import GLTextureWriter

        tex, writer = self._slots.get(slot, (None, None))
        if tex is None or tex.size != (w, h) or (gpu and writer is None):
            if writer is not None:
                writer.close()
            if tex is not None:
                tex.release()
            tex = self.ctx.texture((w, h), 4)
            tex.swizzle = "BGRA"
            tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            writer = GLTextureWriter(tex.glo, w, h) if gpu else None
            self._slots[slot] = (tex, writer)
        return tex, writer

    def upload_frame(self, bgra: np.ndarray) -> None:
        h, w = bgra.shape[:2]
        tex, _ = self._slot(-1, w, h, False)
        tex.write(bgra)
        self.active = -1

    def upload_gpu(self, frame, slot: int = 0) -> None:
        """frame: CUDA uint8 (h, w, 4) BGRA tensor; copied GPU-to-GPU (CUDA-GL interop)."""
        h, w = frame.shape[:2]
        _, writer = self._slot(slot, w, h, True)
        writer.write(frame)
        self.active = slot

    @property
    def _src(self):
        return self._slots.get(self.active, (None, None))[0]

    @property
    def source_size(self) -> tuple[int, int] | None:
        return self._src.size if self._src else None

    def set_hud(self, lines: list[str]) -> None:
        img = render_hud(lines)
        h, w = img.shape[:2]
        if self._hud_tex is None or self._hud_size != (w, h):
            if self._hud_tex is not None:
                self._hud_tex.release()
            self._hud_tex = self.ctx.texture((w, h), 4)
            self._hud_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._hud_size = (w, h)
        self._hud_tex.write(img)

    # -- drawing -----------------------------------------------------------
    def _ensure_mid(self, size: tuple[int, int]) -> None:
        if self._mid is not None and self._mid.size == size:
            return
        if self._mid is not None:
            self._mid_fbo.release()
            self._mid.release()
        self._mid = self.ctx.texture(size, 4)
        self._mid.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self._mid_fbo = self.ctx.framebuffer(color_attachments=[self._mid])

    def draw(self, fb_size: tuple[int, int], show_hud: bool) -> None:
        ctx = self.ctx
        fw, fh = fb_size
        ctx.screen.use()
        ctx.viewport = (0, 0, fw, fh)
        if self._src is None or fw < 2 or fh < 2:
            ctx.clear(0, 0, 0)
            return
        l, t, r, b = self.crop
        self._ensure_mid((fw, fh))

        self._mid_fbo.use()
        ctx.viewport = (0, 0, fw, fh)
        self._src.use(0)
        self.p_bicubic["src"] = 0
        self.p_bicubic["crop"] = (l, t, r - l, b - t)
        self.vao["bicubic"].render(moderngl.TRIANGLES, vertices=3)

        ctx.screen.use()
        ctx.viewport = (0, 0, fw, fh)
        self._mid.use(0)
        if self.cas_on and self.sharpness > 0:
            self.p_cas["src"] = 0
            self.p_cas["sharpness"] = self.sharpness
            self.p_cas["detail"] = self.detail
            self.vao["cas"].render(moderngl.TRIANGLES, vertices=3)
        else:
            self.p_blit["src"] = 0
            self.vao["blit"].render(moderngl.TRIANGLES, vertices=3)

        if show_hud and self._hud_tex is not None:
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            self._hud_tex.use(1)
            self.p_hud["hud"] = 1
            self.p_hud["fb"] = (fw, fh)
            hw, hh = self._hud_size
            self.p_hud["rect"] = (10, 10, hw, hh)
            self.vao["hud"].render(moderngl.TRIANGLE_STRIP, vertices=4)
            ctx.disable(moderngl.BLEND)
