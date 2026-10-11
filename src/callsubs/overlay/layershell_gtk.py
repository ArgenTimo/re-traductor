"""``layershell`` overlay backend: GTK4 + gtk4-layer-shell via PyGObject (OVERLAY §2.1).

For KDE Plasma 6 Wayland and wlroots compositors (Sway, Hyprland, niri, labwc, ...).
``overlay/__main__.py`` re-executes the process with ``LD_PRELOAD=libgtk4-layer-shell.so``
before this module imports Gtk (the library must load before libwayland-client).

Status: written against the gtk4-layer-shell 1.x API; NOT run on the development machine
(GNOME on X11 has no layer-shell). See PROGRESS.md for the manual checklist.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gtk4LayerShell", "1.0")
gi.require_version("PangoCairo", "1.0")
import cairo  # noqa: E402
from gi.repository import Gdk, GLib, Gtk, Pango, PangoCairo  # noqa: E402
from gi.repository import Gtk4LayerShell as LayerShell  # noqa: E402

from callsubs.i18n import Tr  # noqa: E402
from callsubs.overlay.layout import (  # noqa: E402
    MOVE_HINT,
    PAD_X,
    PAD_Y,
    SPEAKER_MARK,
    LaneState,
    Layout,
    Stabilizer,
    compose,
    free_pct,
    parse_rgba,
    place,
)
from callsubs.overlay.protocol import Message, OverlayClient  # noqa: E402

LANES = ("incoming", "outgoing", "assist", "notice")
OUTLINE_PX = 2
FADE_MS = 400
ANIM_MS = 120

CSS = b"window.callsubs, window.callsubs > * { background: transparent; }"


def supported() -> bool:
    return bool(LayerShell.is_supported())


class LaneWindow:
    def __init__(self, lane: str, owner: GtkOverlay) -> None:
        self.lane = lane
        self.owner = owner
        self.state = LaneState()
        self.style: dict[str, Any] = {}
        self.placement: dict[str, Any] = {"monitor": "focused", "anchor": "bottom", "margin_pct": 8}
        self.lane_visible = True
        self.layout = Layout()
        self.opacity = 1.0
        self._fade_id = 0
        self._anim_id = 0
        self._size = (1, 1)
        self._pos = (0, 0)
        self.win = Gtk.Window(application=owner.app)
        self.win.add_css_class("callsubs")
        self.win.set_decorated(False)
        self.win.set_focusable(False)
        self.win.set_can_target(False)
        LayerShell.init_for_window(self.win)
        LayerShell.set_layer(self.win, LayerShell.Layer.OVERLAY)
        LayerShell.set_keyboard_mode(self.win, LayerShell.KeyboardMode.NONE)
        LayerShell.set_namespace(self.win, f"callsubs-{lane}")
        LayerShell.set_exclusive_zone(self.win, -1)
        self.area = Gtk.DrawingArea()
        self.area.set_draw_func(self._draw)
        self.win.set_child(self.area)
        self.win.connect("realize", self._on_realize)
        self.movable = False
        self._stab = Stabilizer()  # steady box within a turn (DL-83)
        self._origin = (0, 0)  # window position (margins) when a drag began
        drag = Gtk.GestureDrag()
        drag.connect("drag-begin", self._drag_begin)
        drag.connect("drag-update", self._drag_update)
        drag.connect("drag-end", self._drag_end)
        self.area.add_controller(drag)

    def _on_realize(self, *_a: Any) -> None:
        self._apply_input()

    def _apply_input(self) -> None:
        surface = self.win.get_surface()
        if surface is not None:
            # click-through, except in move mode (None = the whole surface takes input)
            surface.set_input_region(None if self.movable else cairo.Region())

    # ------------------------------------------------------------ move mode (DL-47)

    def set_movable(self, on: bool) -> None:
        self.movable = on
        self.win.set_can_target(on)
        self._apply_input()
        self.relayout()

    def _drag_begin(self, _g: Any, _x: float, _y: float) -> None:
        if self.movable:
            self._origin = self._pos

    def _drag_update(self, _g: Any, dx: float, dy: float) -> None:
        if self.movable:
            self._set_pos(int(self._origin[0] + dx), int(self._origin[1] + dy))

    def _drag_end(self, _g: Any, dx: float, dy: float) -> None:
        if not self.movable:
            return
        mon = self.monitor()
        geo = mon.get_geometry() if mon is not None else None
        screen = (0.0, 0.0, float(geo.width), float(geo.height)) if geo is not None else (0.0, 0.0, 1920.0, 1080.0)
        w, h = self._size
        xp, yp = free_pct(screen, self._pos[0], self._pos[1], w, h)
        name = mon.get_connector() if mon is not None else self.placement.get("monitor")
        self.placement = {**self.placement, "position": "free", "x_pct": xp, "y_pct": yp}
        self.owner.client.send({"t": "moved", "lane": self.lane, "monitor": name, "x_pct": xp, "y_pct": yp})

    def _set_pos(self, x: int, y: int) -> None:
        """Layer surfaces have no position: anchor top-left and use the margins."""
        self._pos = (x, y)
        for e in (LayerShell.Edge.TOP, LayerShell.Edge.LEFT):
            LayerShell.set_anchor(self.win, e, True)
        for e in (LayerShell.Edge.BOTTOM, LayerShell.Edge.RIGHT):
            LayerShell.set_anchor(self.win, e, False)
        LayerShell.set_margin(self.win, LayerShell.Edge.LEFT, x)
        LayerShell.set_margin(self.win, LayerShell.Edge.TOP, y)

    # ------------------------------------------------------------ geometry

    def monitor(self) -> Any:
        display = Gdk.Display.get_default()
        mons = display.get_monitors()
        want = str(self.placement.get("monitor") or "focused")
        items = [mons.get_item(i) for i in range(mons.get_n_items())]
        for m in items:
            if m.get_connector() == want:
                return m
        return items[0] if items else None  # "focused"/"primary": compositor decides for unset monitor

    def font_key(self) -> tuple[str, bool]:
        own = str(self.style.get("font_family") or "").strip()
        family = f"{own}, {self.owner.families}" if own else self.owner.families
        return family, not self.style.get("bold", True)

    def pango(self, px: int, bold: bool, italic: bool) -> Any:
        family, regular = self.font_key()
        return self.owner.pango_layout(px, bold, italic, family, regular)

    def measure(self, text: str, px: int, bold: bool, italic: bool) -> float:
        lay = self.pango(px, bold, italic)
        lay.set_text(text, -1)
        w, _h = lay.get_pixel_size()
        return float(w)

    def relayout(self) -> None:
        mon = self.monitor()
        screen_w = mon.get_geometry().width if mon is not None else 1920
        screen_h = mon.get_geometry().height if mon is not None else 1080
        state = self.state
        if self.movable and self.lane_visible and not state.text and not state.src and self.lane in MOVE_HINT:
            state = LaneState(text=self.owner.tr_(MOVE_HINT[self.lane]))
        self.layout = compose(state, self.style, screen_w, self.measure, time.monotonic(), self._stab)
        if self.layout.empty or not self.lane_visible:
            self.win.set_visible(False)
            return
        o = int(self.style.get("outline_px", OUTLINE_PX))
        w = int(self.layout.width) + 2 * o
        h = int(self.layout.height) + 2 * o
        if self.placement.get("position") == "free":
            x, y = place(self.placement, (0, 0, screen_w, screen_h), w, h)
            self._set_pos(x, y)
        else:
            anchor_bottom = self.placement.get("anchor", "bottom") == "bottom"
            edge = LayerShell.Edge.BOTTOM if anchor_bottom else LayerShell.Edge.TOP
            for e in (LayerShell.Edge.TOP, LayerShell.Edge.BOTTOM, LayerShell.Edge.LEFT, LayerShell.Edge.RIGHT):
                LayerShell.set_anchor(self.win, e, e == edge)  # no left/right anchor → centred
                if e in (LayerShell.Edge.LEFT, LayerShell.Edge.RIGHT):
                    LayerShell.set_margin(self.win, e, 0)
            LayerShell.set_margin(self.win, edge, int(screen_h * float(self.placement.get("margin_pct", 8)) / 100))
            x, y = place(self.placement, (0, 0, screen_w, screen_h), w, h)
            self._pos = (x, y)
        if mon is not None and self.placement.get("monitor") not in ("focused", "primary"):
            LayerShell.set_monitor(self.win, mon)
        self._animate_to(w, h)
        self.opacity = 1.0
        self.win.set_opacity(1.0)
        if self._fade_id:
            GLib.source_remove(self._fade_id)
            self._fade_id = 0
        self.win.set_visible(True)
        self.area.queue_draw()

    def _animate_to(self, w: int, h: int) -> None:
        if self._anim_id:
            GLib.source_remove(self._anim_id)
        w0, h0 = self._size
        if not self.win.get_visible():
            w0, h0 = w, h
        t0 = time.monotonic()

        def step() -> bool:
            k = min(1.0, (time.monotonic() - t0) * 1000 / ANIM_MS)
            e = 1 - (1 - k) ** 3
            cw, ch = int(w0 + (w - w0) * e), int(h0 + (h - h0) * e)
            self.area.set_content_width(cw)
            self.area.set_content_height(ch)
            self.win.set_default_size(cw, ch)
            self._size = (cw, ch)
            if k >= 1.0:
                self._anim_id = 0
                return False
            return True

        step()
        self._anim_id = GLib.timeout_add(16, step)

    def fade_out(self) -> None:
        self.state = LaneState(label=self.state.label)
        if not self.win.get_visible() or self._fade_id:
            return
        t0 = time.monotonic()

        def step() -> bool:
            k = min(1.0, (time.monotonic() - t0) * 1000 / FADE_MS)
            self.win.set_opacity(1.0 - k)
            if k >= 1.0:
                self.win.set_visible(False)
                self.win.set_opacity(1.0)
                self._fade_id = 0
                return False
            return True

        self._fade_id = GLib.timeout_add(16, step)

    # ------------------------------------------------------------ painting

    def _draw(self, _area: Any, cr: Any, _w: int, _h: int) -> None:
        lay = self.layout
        if lay.empty:
            return
        o = int(self.style.get("outline_px", OUTLINE_PX))
        radius = float(self.style.get("corner_radius", 10))
        oc = parse_rgba(str(self.style.get("outline_color") or "#000000"))
        r, g, b, a = parse_rgba(str(self.style.get("background", "rgba(0,0,0,0.55)")))
        _rounded(cr, o, o, lay.width, lay.height, radius)
        cr.set_source_rgba(r, g, b, max(a, 0.35) if self.movable else a)
        cr.fill()
        if self.movable:
            _rounded(cr, o + 1, o + 1, lay.width - 2, lay.height - 2, radius)
            cr.set_source_rgba(0.31, 0.64, 1.0, 1.0)
            cr.set_line_width(2)
            cr.set_dash([6, 4])
            cr.stroke()
            cr.set_dash([])
        y: float = o + PAD_Y
        for block in lay.blocks:
            for line in block.lines:
                x = o + (PAD_X if block.align == "left" else (lay.width - line.width) / 2)  # steady text: left
                cr.save()
                cr.push_group()
                cx = x
                seg_paths: list[tuple[Any, str]] = []
                for seg in line.segments:
                    pl = self.pango(block.px, block.bold, seg.italic)
                    text = seg.text
                    if text.lstrip().startswith(SPEAKER_MARK):  # drawn as a circle, not a font glyph (DL-88)
                        pl.set_text(text[:len(text) - len(text.lstrip())] + SPEAKER_MARK, -1)
                        w = pl.get_pixel_size()[0]
                        r = block.px * 0.23
                        cr.new_path()
                        cr.arc(cx + w - r - block.px * 0.1, y + block.px * 0.62, r, 0, 2 * math.pi)
                        seg_paths.append((cr.copy_path(), seg.color or block.color))
                        cx += w
                        text = text.lstrip()[len(SPEAKER_MARK):]
                    pl.set_text(text, -1)
                    cr.new_path()
                    cr.move_to(cx, y)
                    PangoCairo.layout_path(cr, pl)
                    seg_paths.append((cr.copy_path(), seg.color or block.color))
                    cx += pl.get_pixel_size()[0]
                cr.new_path()
                if o > 0:
                    cr.set_source_rgba(oc[0], oc[1], oc[2], 0.9 * oc[3])
                    cr.set_line_width(o * 2)
                    cr.set_line_join(cairo.LINE_JOIN_ROUND)
                    for path, _c in seg_paths:
                        cr.append_path(path)
                    cr.stroke()
                for path, c in seg_paths:
                    cr.append_path(path)
                    cr.set_source_rgba(*parse_rgba(c))
                    cr.fill()
                cr.pop_group_to_source()
                cr.paint_with_alpha(block.opacity)
                cr.restore()
                y += block.px * 1.22

    def _unbold(self) -> bool:
        self.relayout()
        return False

    def apply_sub(self, m: Message) -> None:
        was_final = self.state.final
        final = bool(m.get("final"))
        self.state = LaneState(
            text=str(m.get("text") or ""), src=str(m.get("src") or ""), final=final,
            unstable_from=m.get("unstable_from"), prev=m.get("prev"), untranslated=bool(m.get("untranslated")),
            label=m.get("label"), max_lines=m.get("max_lines"),
            refined=[(int(r[0]), int(r[1])) for r in (m.get("refined") or [])],
            scope=str(m.get("scope") or ""),
            questions=[(int(r[0]), int(r[1])) for r in (m.get("questions") or [])],
            spans=[(int(r[0]), int(r[1]), str(r[2])) for r in (m.get("spans") or []) if len(r) >= 3],
            first=int(m["first"]) if isinstance(m.get("first"), int) else None,
            final_since=(time.monotonic() if final and not was_final else self.state.final_since if final else None),
        )
        if final and not was_final:
            GLib.timeout_add(420, self._unbold)
        self.relayout()


def _rounded(cr: Any, x: float, y: float, w: float, h: float, r: float) -> None:
    import math

    cr.new_sub_path()
    cr.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    cr.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    cr.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    cr.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    cr.close_path()


class GtkOverlay:
    def __init__(self, socket_path: Path) -> None:
        self.app = Gtk.Application(application_id="io.callsubs.Overlay")
        self.families = "Inter, Noto Sans, sans-serif"
        self.windows: dict[str, LaneWindow] = {}
        self.styles: dict[str, dict[str, Any]] = {}
        self.client = OverlayClient(socket_path, lambda m: GLib.idle_add(self._handle, m), self.ready_msg)
        self._pango: dict[tuple[int, bool, bool, str, bool], Any] = {}
        self.ru = False
        self.tr_ = Tr("en")
        self.move_mode = False
        self._ctx: Any = None
        self.app.connect("activate", self._activate)

    def pango_layout(self, px: int, bold: bool, italic: bool, family: str | None = None,
                     regular: bool = False) -> Any:
        family = family or self.families
        key = (px, bold, italic, family, regular)
        if key not in self._pango:
            if self._ctx is None:
                self._ctx = PangoCairo.FontMap.get_default().create_context()
            lay = Pango.Layout.new(self._ctx)
            desc = Pango.FontDescription()
            desc.set_family(family)  # Pango accepts a comma-separated fallback list
            desc.set_absolute_size(px * Pango.SCALE)
            desc.set_weight(Pango.Weight.BOLD if bold else Pango.Weight.NORMAL if regular else Pango.Weight.SEMIBOLD)
            desc.set_style(Pango.Style.ITALIC if italic else Pango.Style.NORMAL)
            lay.set_font_description(desc)
            self._pango[key] = lay
        return self._pango[key]

    def _activate(self, *_a: Any) -> None:
        prov = Gtk.CssProvider()
        prov.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_display(Gdk.Display.get_default(), prov,
                                                  Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        self.app.hold()
        self.client.start()

    def ready_msg(self) -> Message:
        mons = []
        display = Gdk.Display.get_default()
        lst = display.get_monitors()
        for i in range(lst.get_n_items()):
            m = lst.get_item(i)
            g = m.get_geometry()
            mons.append({"name": m.get_connector(), "w": g.width, "h": g.height, "scale": m.get_scale_factor(),
                         "primary": i == 0, "x": g.x, "y": g.y})
        return {"t": "ready", "backend": "layershell", "monitors": mons, "pid": os.getpid()}

    def win(self, lane: str) -> LaneWindow:
        if lane not in self.windows:
            self.windows[lane] = LaneWindow(lane, self)
            self.windows[lane].style = self.styles.get(lane, {})
        return self.windows[lane]

    def _handle(self, m: Message) -> bool:
        t = m.get("t")
        lane = str(m.get("lane", ""))
        if t == "hello":
            self.families = str(m.get("font_family") or self.families)
            self.ru = bool(m.get("ru"))
            self.tr_ = Tr(str(m.get("lang") or ("ru" if self.ru else "en")))
            self._pango.clear()
            self.styles = {k: dict(v) for k, v in (m.get("lanes") or {}).items()}
            for ln, w in self.windows.items():
                w.style = self.styles.get(ln, {})
        elif t == "move_mode":
            self.move_mode = bool(m.get("on"))
            for ln in ("incoming", "outgoing", "assist"):
                self.win(ln).set_movable(self.move_mode)
        elif t == "quit":
            self.app.quit()
        elif t == "disconnected":
            for w in self.windows.values():
                w.fade_out()
        elif lane in LANES:
            w = self.win(lane)
            if t == "sub":
                w.apply_sub(m)
            elif t == "clear":
                w.fade_out()
            elif t == "visibility":
                w.lane_visible = bool(m.get("visible"))
                w.relayout()
            elif t == "placement":
                w.placement = {k: m.get(k) for k in ("monitor", "anchor", "margin_pct", "position", "x_pct", "y_pct")}
                w.relayout()
            elif t == "style":
                w.style = dict(m.get("style") or {})
                w.relayout()
        return False


def run(socket_path: Path) -> int:
    ov = GtkOverlay(socket_path)
    code = ov.app.run([])
    ov.client.stop()
    return int(code)
