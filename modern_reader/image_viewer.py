"""Image canvas with pixel-accurate ROI editing and independent pan/zoom."""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from .gui_support import normalize_roi


PREVIEW = "#101b2c"


class ImageViewer(ttk.Frame):
    def __init__(self, parent, on_roi, on_select=None, on_edit=None):
        super().__init__(parent, style="Card.TFrame")
        self.on_roi, self.on_select, self.on_edit = on_roi, on_select, on_edit
        self.on_tool_change = None
        self.tool = "select"
        self.add_mode = False
        self.editable = True
        self.image = self.photo = None
        self.original_size = (1, 1)
        self.regions, self.detections = [], ()
        self.selected_id = None
        self.roi = self._drag = self._drag_info = None
        self._resize_callback = None
        self._panning = self._space = False
        self.zoom = self.scale = 1.0
        self.offset = (0.0, 0.0)
        self.zoom_text = tk.StringVar(value="100%")
        self.canvas = tk.Canvas(self, background=PREVIEW, highlightthickness=0,
                                cursor="crosshair", width=600, height=500, takefocus=True)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.x_scroll = ttk.Scrollbar(self, orient="horizontal", command=self.canvas.xview)
        self.y_scroll = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.x_scroll.grid(row=1, column=0, sticky="ew")
        self.y_scroll.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(xscrollcommand=self.x_scroll.set, yscrollcommand=self.y_scroll.set)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.canvas.bind("<Configure>", self._schedule_render)
        self.canvas.bind("<ButtonPress-1>", self._begin_roi)
        self.canvas.bind("<B1-Motion>", self._move_roi)
        self.canvas.bind("<ButtonRelease-1>", self._end_roi)
        self.canvas.bind("<Motion>", self._hover)
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Button-4>", lambda event: self.zoom_by(1.2, event))
        self.canvas.bind("<Button-5>", lambda event: self.zoom_by(1 / 1.2, event))
        for button in (2, 3):
            self.canvas.bind(f"<ButtonPress-{button}>", self._begin_pan)
            self.canvas.bind(f"<B{button}-Motion>", self._pan)
            self.canvas.bind(f"<ButtonRelease-{button}>", self._end_pan)
        self.canvas.bind("<KeyPress-space>", self._space_down)
        self.canvas.bind("<KeyRelease-space>", self._space_up)
        self.canvas.bind("<FocusOut>", self._focus_out)
        self.canvas.bind("<Escape>", self._escape)
        for direction, delta in {"Left": (-1, 0), "Right": (1, 0),
                                 "Up": (0, -1), "Down": (0, 1)}.items():
            self.canvas.bind(f"<{direction}>", lambda event, d=delta: self._nudge(event, *d))
        self.render()

    def set_tool(self, tool):
        self.cancel_drag()
        self.tool = tool
        self.add_mode = tool == "draw"
        self.canvas.configure(cursor="fleur" if tool == "pan" else "crosshair" if self.add_mode else "arrow")
        if self.on_tool_change is not None:
            self.on_tool_change(tool)

    def set_image(self, image, original_size, regions=(), selected_id=None, detections=()):
        self.cancel_drag()
        self.image, self.original_size = image, original_size
        self.regions, self.selected_id = list(regions), selected_id
        self.detections = detections
        self.fit()

    def clear(self, message="Mở thư mục hoặc thêm ảnh để bắt đầu"):
        self.cancel_drag()
        self.image = self.photo = None
        self.regions, self.detections, self.selected_id = [], (), None
        self.original_size = (1, 1)
        self.zoom = self.scale = 1.0
        self.zoom_text.set("100%")
        self.canvas.delete("all")
        self.canvas.configure(scrollregion=(0, 0, 1, 1))
        self.canvas.create_text(max(250, self.canvas.winfo_width()) / 2,
                                max(160, self.canvas.winfo_height()) / 2,
                                text=message, fill="#94a3b8", font=("Segoe UI", 12), width=420)

    def fit(self):
        self.zoom = 1.0
        self.render()
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)

    def _schedule_render(self, event=None):
        if self._resize_callback is not None:
            self.after_cancel(self._resize_callback)
        self._resize_callback = self.after(80, self.render)

    def render(self):
        if self._resize_callback is not None:
            self.after_cancel(self._resize_callback)
            self._resize_callback = None
        if self.image is None:
            self.clear()
            return
        width, height = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        iw, ih = self.original_size
        fit = min(max(1, width - 40) / iw, max(1, height - 40) / ih)
        self.scale = min(fit * self.zoom, 6400 / max(iw, ih))
        self.zoom_text.set(f"{self.scale * 100:.0f}%")
        dw, dh = max(1, round(iw * self.scale)), max(1, round(ih * self.scale))
        ox, oy = max(20, (width - dw) / 2), max(20, (height - dh) / 2)
        self.offset = (ox, oy)
        self.photo = ImageTk.PhotoImage(self.image.resize((dw, dh), Image.Resampling.LANCZOS), master=self.canvas)
        self.canvas.delete("all")
        self.canvas.create_image(ox, oy, anchor="nw", image=self.photo)
        self.canvas.configure(scrollregion=(0, 0, max(width, dw + 40), max(height, dh + 40)))
        self.refresh_overlays()

    def refresh_overlays(self):
        """Update editable shapes without resampling the image on every key press."""
        if self.image is None:
            return
        self.canvas.delete("detection")
        ox, oy = self.offset
        dw = self.original_size[0]*self.scale
        for index, detection in enumerate(self.detections, 1):
            if not detection.polygon:
                continue
            points = [v for x, y in detection.polygon for v in (ox + x*self.scale, oy + y*self.scale)]
            estimated = detection.source == "recovery_region"
            self.canvas.create_polygon(points, outline="#4ade80", fill="", width=3,
                                       dash=(6, 3) if estimated else (), tags=("detection", "code_outline"))
            label = detection.text.replace("\n", " ")
            if len(label) > 42:
                label = label[:39] + "…"
            self._badge(min(points[::2]), max(oy + 3, min(points[1::2]) - 25),
                        f"Mã {index}: {label}" + (" (vùng đọc)" if estimated else ""),
                        "#4ade80", ("detection", "code_label"), right=ox + dw)
        self._draw_roi()

    def focus_roi(self):
        bounds = next((bounds for rid, _, bounds, _ in self.regions if rid == self.selected_id), None)
        if self.image is None or bounds is None or self._drag is not None:
            return
        x0, y0, x1, y1 = bounds
        width, height = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        iw, ih = self.original_size
        fit = min(max(1, width-40)/iw, max(1, height-40)/ih)
        target = min(max(1, width-100)/(x1-x0), max(1, height-100)/(y1-y0))
        self.zoom = max(1.0, min(30.0, target/fit))
        self.render()
        region = tuple(map(float, self.canvas.cget("scrollregion").split()))
        self.canvas.xview_moveto((self.offset[0]+(x0+x1)/2*self.scale-width/2)/max(1, region[2]))
        self.canvas.yview_moveto((self.offset[1]+(y0+y1)/2*self.scale-height/2)/max(1, region[3]))

    def _badge(self, x, y, text, color, tags, right=None):
        label = self.canvas.create_text(x + 5, y + 3, text=text, fill=color, anchor="nw",
                                        font=("Segoe UI", 9, "bold"), tags=tags)
        bounds = self.canvas.bbox(label)
        if bounds is not None:
            if right is not None:
                shift = min(max(0, bounds[2] - right + 5), max(0, bounds[0] - self.offset[0] - 3))
                self.canvas.move(label, -shift, 0)
                bounds = self.canvas.bbox(label)
            background = self.canvas.create_rectangle(bounds[0]-4, bounds[1]-2, bounds[2]+4, bounds[3]+2,
                                                       fill=PREVIEW, outline="", tags=tags[0])
            self.canvas.tag_lower(background, label)

    @staticmethod
    def _handles(bounds):
        x0, y0, x1, y1 = bounds
        mx, my = (x0+x1)/2, (y0+y1)/2
        return {"nw": (x0, y0), "n": (mx, y0), "ne": (x1, y0), "e": (x1, my),
                "se": (x1, y1), "s": (mx, y1), "sw": (x0, y1), "w": (x0, my)}

    def _draw_roi(self):
        self.canvas.delete("roi")
        ox, oy = self.offset
        regions = list(self.regions)
        if self.roi is not None:
            if self._drag_info is not None:
                region_id, _, _ = self._drag_info
                regions = [(rid, label, self.roi if rid == region_id else bounds, status)
                           for rid, label, bounds, status in regions]
            else:
                regions.append((None, "ROI mới", self.roi, "pending"))
        for region_id, label, bounds, status in regions:
            x0, y0, x1, y1 = bounds
            selected = region_id == self.selected_id or (self._drag_info is not None and region_id == self._drag_info[0])
            color = ("#4ade80" if status == "ok" else "#f87171" if status not in {"pending", "running"}
                     else "#fbbf24" if status == "running" else "#38bdf8")
            if selected:
                self.canvas.create_rectangle(ox+x0*self.scale, oy+y0*self.scale, ox+x1*self.scale, oy+y1*self.scale,
                                             fill=color, stipple="gray12", outline="", tags="roi")
            self.canvas.create_rectangle(ox+x0*self.scale, oy+y0*self.scale, ox+x1*self.scale, oy+y1*self.scale,
                                         outline=color, width=2, dash=() if selected else (6, 3), tags="roi")
            self._badge(ox+x0*self.scale+4, max(oy, oy+y0*self.scale-25), label, color, ("roi",))
            if selected and self.editable:
                for x, y in self._handles(bounds).values():
                    cx, cy = ox+x*self.scale, oy+y*self.scale
                    self.canvas.create_rectangle(cx-5, cy-5, cx+5, cy+5, fill="white", outline=color,
                                                 width=2, tags=("roi", "roi_handle"))
        if self.roi is not None:
            x0, y0, x1, y1 = self.roi
            self._badge(ox+x0*self.scale+4, oy+y1*self.scale+8,
                        f"{x1-x0} × {y1-y0} px", "#e2e8f0", ("roi",))

    def _point(self, event):
        ox, oy = self.offset
        return ((self.canvas.canvasx(event.x)-ox)/self.scale,
                (self.canvas.canvasy(event.y)-oy)/self.scale)

    def _hit_test(self, point):
        px, py = point
        tolerance = 10 / self.scale
        regions = sorted(reversed(self.regions), key=lambda row: row[0] != self.selected_id)
        # Handles of the selected region take priority over overlapping interiors.
        for region_id, _, bounds, _ in regions:
            if region_id == self.selected_id:
                handle = next((key for key, (x, y) in self._handles(bounds).items()
                               if abs(px-x) <= tolerance and abs(py-y) <= tolerance), None)
                if handle:
                    return region_id, bounds, handle
        for region_id, _, bounds, _ in regions:
            x0, y0, x1, y1 = bounds
            if x0-tolerance <= px <= x1+tolerance and y0-tolerance <= py <= y1+tolerance:
                handle = None
                if abs(px-x0) <= tolerance:
                    handle = "w"
                elif abs(px-x1) <= tolerance:
                    handle = "e"
                if abs(py-y0) <= tolerance:
                    handle = "n" + (handle or "")
                elif abs(py-y1) <= tolerance:
                    handle = "s" + (handle or "")
                return region_id, bounds, handle
        return None

    def _hover(self, event):
        if self._drag is not None or self._panning:
            return
        if self.tool == "pan" or self._space:
            cursor = "fleur"
        elif self.add_mode:
            cursor = "crosshair"
        else:
            hit = self._hit_test(self._point(event)) if self.image is not None and self.editable else None
            cursor = self._cursor(hit[2]) if hit is not None else "crosshair"
        self.canvas.configure(cursor=cursor)

    @staticmethod
    def _cursor(handle):
        return {None: "fleur", "n": "sb_v_double_arrow", "s": "sb_v_double_arrow",
                "e": "sb_h_double_arrow", "w": "sb_h_double_arrow",
                "nw": "top_left_corner", "ne": "top_right_corner",
                "sw": "bottom_left_corner", "se": "bottom_right_corner"}[handle]

    def _begin_roi(self, event):
        self.canvas.focus_set()
        if self.tool == "pan" or self._space:
            self._begin_pan(event)
            return
        if self.image is None or not self.editable:
            return
        point = self._point(event)
        self._drag_info = None if self.add_mode else self._hit_test(point)
        width, height = self.original_size
        if self._drag_info is None and not (0 <= point[0] <= width and 0 <= point[1] <= height):
            return
        self._drag = point
        if self._drag_info is not None:
            self.selected_id = self._drag_info[0]
            self.canvas.configure(cursor=self._cursor(self._drag_info[2]))
        self._draw_roi()

    def _move_roi(self, event):
        if self._panning:
            self._pan(event)
        elif self._drag is not None and math.dist(self._drag, self._point(event))*self.scale >= 3:
            self.roi = self._drag_bounds(event)
            self._draw_roi()

    def _drag_bounds(self, event):
        point = self._point(event)
        if self._drag_info is None:
            return normalize_roi(self._drag, point, self.original_size, minimum=1)
        _, (x0, y0, x1, y1), handle = self._drag_info
        dx, dy = point[0]-self._drag[0], point[1]-self._drag[1]
        width, height = self.original_size
        if handle is None:
            rw, rh = min(x1-x0, width), min(y1-y0, height)
            nx, ny = max(0, min(width-rw, round(x0+dx))), max(0, min(height-rh, round(y0+dy)))
            return nx, ny, nx+rw, ny+rh
        # Clamp against the opposite edge: the selected handle never flips sides.
        if "w" in handle:
            x0 = max(0, min(x1-8, round(x0+dx)))
        if "e" in handle:
            x1 = max(x0+8, min(width, round(x1+dx)))
        if "n" in handle:
            y0 = max(0, min(y1-8, round(y0+dy)))
        if "s" in handle:
            y1 = max(y0+8, min(height, round(y1+dy)))
        return normalize_roi((x0, y0), (x1, y1), self.original_size)

    def _end_roi(self, event):
        if self._panning:
            self._end_pan(event)
            return
        if self._drag is None:
            return
        moved = math.dist(self._drag, self._point(event))*self.scale >= 3
        roi, edit = self._drag_bounds(event), self._drag_info
        self._drag = self._drag_info = self.roi = None
        self._draw_roi()
        if edit is not None:
            if self.on_select is not None:
                self.on_select(edit[0])
            if moved and roi is not None and roi != edit[1] and self.on_edit is not None:
                self.on_edit(edit[0], roi)
        elif moved and roi is not None and roi[2]-roi[0] >= 8 and roi[3]-roi[1] >= 8:
            self.on_roi(roi)

    def cancel_drag(self):
        self._drag = self._drag_info = self.roi = None
        self._panning = False
        if hasattr(self, "canvas"):
            self._draw_roi()

    def _escape(self, event=None):
        if self._drag is None and not self.add_mode and self.tool == "select":
            return None  # Let the app handle Stop / leaving the expanded image view.
        self.set_tool("select")
        return "break"

    def _nudge(self, event, dx, dy):
        if not self.editable or self.image is None or self.on_edit is None:
            return "break"
        bounds = next((bounds for rid, _, bounds, _ in self.regions if rid == self.selected_id), None)
        if bounds is not None:
            step = 10 if event.state & 1 else 1
            x0, y0, x1, y1 = bounds
            width, height = self.original_size
            dx, dy = max(-x0, min(width-x1, dx*step)), max(-y0, min(height-y1, dy*step))
            if dx or dy:
                self.on_edit(self.selected_id, (x0+dx, y0+dy, x1+dx, y1+dy))
        return "break"

    def _begin_pan(self, event):
        if self.image is not None:
            self.canvas.focus_set()
            self._panning = True
            self.canvas.configure(cursor="fleur")
            self.canvas.scan_mark(round(event.x), round(event.y))

    def _pan(self, event):
        if self._panning:
            self.canvas.scan_dragto(round(event.x), round(event.y), gain=1)

    def _end_pan(self, event):
        self._panning = False
        self._hover(event)

    def _space_down(self, event):
        self._space = True
        self.canvas.configure(cursor="fleur")
        return "break"

    def _space_up(self, event):
        self._space = False
        self.canvas.configure(cursor="crosshair" if self.add_mode else "arrow")
        return "break"

    def _focus_out(self, event):
        self._space = False
        self.cancel_drag()

    def _wheel(self, event):
        if event.delta:
            self.zoom_by(1.2 if event.delta > 0 else 1/1.2, event)
        return "break"

    def zoom_by(self, factor, event=None):
        if self.image is None or self._drag is not None:
            return
        x = event.x if event is not None else self.canvas.winfo_width()/2
        y = event.y if event is not None else self.canvas.winfo_height()/2
        px = (self.canvas.canvasx(x)-self.offset[0])/self.scale
        py = (self.canvas.canvasy(y)-self.offset[1])/self.scale
        self.zoom = max(1.0, min(30.0, self.zoom*factor))
        self.render()
        region = tuple(map(float, self.canvas.cget("scrollregion").split()))
        self.canvas.xview_moveto((self.offset[0]+px*self.scale-x)/max(1, region[2]))
        self.canvas.yview_moveto((self.offset[1]+py*self.scale-y)/max(1, region[3]))
