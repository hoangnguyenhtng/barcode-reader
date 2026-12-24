"""Vietnamese desktop interface. Tk widgets are owned exclusively by the UI thread."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime
from functools import lru_cache
import itertools
import math
import os
from pathlib import Path
import queue
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image

from .gui_support import (
    DEFAULT_MODE_LABEL, FORMAT_LABELS, FORMAT_OPTIONS, MODE_BUDGETS, MODE_LABELS,
    STATUS_LABELS, ImageItem, discover_images, export_csv, image_key, matches_filter, processing_label,
)
from .gui_worker import DecodeSession, DecodeTask
from .models import ReaderConfig
from .localization import deduplicate_detections
from .folder_session import FolderRois, application_data, result_paths
from .image_viewer import ImageViewer


BACKGROUND = "#eef2f7"
INK = "#192b43"
MUTED = "#697b91"
BLUE = "#246bfd"
GREEN = "#15803d"
RED = "#dc2626"


class CodeReaderApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("CodeReader Studio — Đọc mã công nghiệp")
        screen_width, screen_height = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        width, height = min(1600, max(1020, screen_width - 60)), min(1050, max(660, screen_height - 90))
        self.root.geometry(f"{width}x{height}+{max(0, (screen_width - width) // 2)}+20")
        self.root.minsize(1020, 660)
        self.root.configure(background=BACKGROUND)
        self.items: dict[str, ImageItem] = {}
        self.folder_rois: dict[Path, FolderRois] = {}
        self.output_paths = {}
        self._save_future = None
        self._save_again = False
        self._auto_save_id = None
        self._capture_pending = None
        self._capturing = False
        self._path_keys = set()
        self._ids = itertools.count(1)
        self._events = queue.Queue()
        self.session = DecodeSession(self._events)
        self._preview_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="reader-preview")
        self._save_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reader-save")
        self._preview_token = 0
        self._list_generation = 0
        self._selected_id = None
        self._replace_roi_id = None
        self._preview_future = None
        self._batch_ids = set()
        self._processed = 0
        self._started_at = None
        self._busy = False
        self._loading = False
        self._closing = False
        self._poll_id = None
        self._image_focus = False
        self._settings_visible = False
        self._panes_initialized = False
        self._normal_sashes = None
        self._configure_style()
        self._build()
        self._bind_shortcuts()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._poll_id = self.root.after(60, self._poll)

    def _configure_style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        self.root.option_add("*Font", ("Segoe UI", 10))
        style.configure("TFrame", background=BACKGROUND)
        style.configure("Card.TFrame", background="white")
        style.configure("TLabel", background=BACKGROUND, foreground=INK, font=("Segoe UI", 10))
        style.configure("Card.TLabel", background="white", foreground=INK)
        style.configure("Muted.TLabel", background="white", foreground=MUTED, font=("Segoe UI", 9))
        style.configure("TButton", padding=(12, 8), font=("Segoe UI", 10), background="white", foreground=INK,
                        borderwidth=0, relief="flat", focusthickness=0)
        style.map("TButton", background=[("active", "#e4ecfa")], foreground=[("disabled", "#a0aec0")])
        style.configure("Tool.TButton", padding=(9, 6), font=("Segoe UI", 9))
        style.configure("Active.Tool.TButton", background="#e4edff", foreground=BLUE)
        style.map("Active.Tool.TButton", background=[("active", "#d7e5ff")])
        style.configure("Primary.TButton", background=BLUE, foreground="white", font=("Segoe UI", 10, "bold"))
        style.map("Primary.TButton", background=[("disabled", "#93b4f5"), ("active", "#1d4ed8")], foreground=[("disabled", "#f8fafc")])
        style.configure("Stop.TButton", foreground=RED)
        style.configure("Treeview", background="white", fieldbackground="white", foreground=INK,
                        rowheight=38, borderwidth=0, font=("Segoe UI", 10))
        style.configure("Treeview.Heading", background="#f3f6fb", foreground=MUTED,
                        padding=(8, 9), font=("Segoe UI", 9, "bold"), relief="flat")
        style.map("Treeview", background=[("selected", "#dbeafe")], foreground=[("selected", "#1e3a8a")])
        style.configure("TCombobox", padding=5, fieldbackground="white", background="white", arrowcolor=MUTED)
        style.map("TCombobox", fieldbackground=[("readonly", "white"), ("disabled", "#f1f5f9")])
        style.configure("TSpinbox", padding=5, fieldbackground="white", background="white", arrowcolor=MUTED)
        style.configure("Blue.Horizontal.TProgressbar", background=BLUE, troughcolor="#e2e8f0", borderwidth=0)
        style.configure("TPanedwindow", background=BACKGROUND, sashwidth=8)

    def _build(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)
        header = tk.Frame(self.root, bg="white", padx=18, pady=12)
        header.grid(row=0, column=0, sticky="ew")
        brand = tk.Frame(header, bg="white")
        brand.pack(side="left")
        tk.Label(brand, text="▣  CodeReader Studio", bg="white", fg=INK,
                 font=("Segoe UI", 18, "bold")).pack(anchor="w")
        tk.Label(brand, text="QR CODE / DATAMATRIX / BARCODE", bg="white", fg=MUTED,
                 font=("Segoe UI", 8)).pack(anchor="w", padx=(31, 0), pady=(2, 0))
        self.processing_var = tk.StringVar()
        tk.Label(header, textvariable=self.processing_var, bg="white", fg=MUTED,
                 font=("Segoe UI", 9)).pack(side="left", padx=(18, 0))
        self.header_badge = tk.Label(header, text="●  Sẵn sàng", bg="#e6f6ee", fg=GREEN,
                                      padx=12, pady=7, font=("Segoe UI", 9, "bold"))
        self.header_badge.pack(side="right")

        controls = ttk.Frame(self.root)
        self.controls = controls
        controls.grid(row=1, column=0, sticky="ew", padx=14, pady=10)
        toolbar = ttk.Frame(controls)
        toolbar.pack(fill="x")
        self.add_button = ttk.Button(toolbar, text="＋ Thêm ảnh", command=self.choose_images)
        self.add_button.pack(side="left", padx=(0, 7))
        self.folder_button = ttk.Button(toolbar, text="Mở thư mục", command=self.choose_folder)
        self.folder_button.pack(side="left", padx=(0, 7))
        self.clear_button = ttk.Button(toolbar, text="Xóa danh sách", command=self.clear_list)
        self.capture_button = ttk.Button(toolbar, text="Chụp màn hình", command=self.capture_screen)
        self.capture_button.pack(side="left", padx=(0,7))
        menu = tk.Menu(self.root)
        file_menu = tk.Menu(menu, tearoff=False)
        file_menu.add_command(label="Mở thư mục", command=self.choose_folder)
        file_menu.add_command(label="Thêm ảnh", command=self.choose_images)
        file_menu.add_command(label="Chụp và đọc màn hình", command=self.capture_screen)
        file_menu.add_separator()
        file_menu.add_command(label="Xóa danh sách", command=self.clear_list)
        file_menu.add_command(label="Mở thư mục kết quả", command=self.open_results_folder)
        file_menu.add_separator()
        file_menu.add_command(label="Thoát", command=self.close)
        menu.add_cascade(label="Tệp",menu=file_menu)
        self.root.configure(menu=menu)
        self.settings_button = ttk.Button(toolbar, text="Cấu hình ▾", command=self.toggle_settings)
        self.settings_button.pack(side="left", padx=(7, 0))
        self.export_button = ttk.Button(toolbar, text="Xuất CSV", command=self.choose_export, state="disabled")
        self.export_button.pack(side="right", padx=(7, 0))
        self.stop_button = ttk.Button(toolbar, text="Dừng", style="Stop.TButton", command=self.stop, state="disabled")
        self.stop_button.pack(side="right", padx=(7, 0))
        self.start_button = ttk.Button(toolbar, text="▶  Đọc tất cả", style="Primary.TButton", command=self.start_all, state="disabled")
        self.start_button.pack(side="right", padx=(7, 0))
        self.selected_button = ttk.Button(toolbar, text="Đọc chọn", command=self.start_selected, state="disabled")
        self.selected_button.pack(side="right", padx=(7, 0))

        settings = ttk.Frame(controls)
        self.settings_panel = settings
        self.mode_var = tk.StringVar(value=DEFAULT_MODE_LABEL)
        self.format_var = tk.StringVar(value="Tự động")
        self.timeout_var = tk.StringVar(value=f"{MODE_BUDGETS[MODE_LABELS[DEFAULT_MODE_LABEL]]:g}")
        self.workers_var = tk.StringVar(value="2")
        for text in ("Chế độ",):
            ttk.Label(settings, text=text, foreground=MUTED).pack(side="left", padx=(0, 6))
        self.mode_combo = ttk.Combobox(settings, textvariable=self.mode_var, values=list(MODE_LABELS), state="readonly", width=13)
        self.mode_combo.pack(side="left", padx=(0, 18))
        self.mode_combo.bind("<<ComboboxSelected>>", self._mode_changed)
        ttk.Label(settings, text="Loại mã", foreground=MUTED).pack(side="left", padx=(0, 6))
        self.format_combo = ttk.Combobox(settings, textvariable=self.format_var, values=list(FORMAT_OPTIONS), state="readonly", width=14)
        self.format_combo.pack(side="left", padx=(0, 18))
        ttk.Label(settings, text="Giới hạn/ROI (giây)", foreground=MUTED).pack(side="left", padx=(0, 6))
        self.timeout_spin = ttk.Spinbox(settings, textvariable=self.timeout_var, from_=0.1, to=300, increment=0.5, width=6)
        self.timeout_spin.pack(side="left", padx=(0, 18))
        ttk.Label(settings, text="Số tiến trình", foreground=MUTED).pack(side="left", padx=(0, 6))
        self.workers_spin = ttk.Spinbox(settings, textvariable=self.workers_var, from_=1, to=4, width=4)
        self.workers_spin.pack(side="left")
        self.mode_var.trace_add("write", self._update_processing_hint)
        self.timeout_var.trace_add("write", self._update_processing_hint)
        self._update_processing_hint()

        source_bar = ttk.Frame(controls, style="Card.TFrame", padding=(12, 8))
        source_bar.pack(fill="x", pady=(10, 0))
        self.source_var = tk.StringVar(value="Chưa chọn thư mục ảnh")
        ttk.Label(source_bar, text="NGUỒN  /", style="Muted.TLabel", font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 10))
        self.source_label = ttk.Label(source_bar, textvariable=self.source_var, style="Card.TLabel", width=1)
        self.source_label.pack(side="left", fill="x", expand=True)
        self.image_count_var = tk.StringVar(value="0 ảnh")
        ttk.Label(source_bar, textvariable=self.image_count_var, style="Card.TLabel",
                  foreground=BLUE, font=("Segoe UI", 10, "bold")).pack(side="right", padx=(12, 0))

        self.main_split = ttk.Panedwindow(self.root, orient="horizontal")
        self.main_split.grid(row=2, column=0, sticky="nsew", padx=14, pady=(0, 8))
        self.workspace_split = ttk.Panedwindow(self.main_split, orient="vertical")
        self.main_split.bind("<Configure>", self._initialize_panes)
        self.workspace_split.bind("<Configure>", self._initialize_panes)
        picture = ttk.Frame(self.main_split, style="Card.TFrame", padding=12)
        self.main_split.add(picture, weight=3)
        self.main_split.add(self.workspace_split, weight=2)
        picture.columnconfigure(0, weight=1)
        picture.rowconfigure(2, weight=1)
        picture_top = ttk.Frame(picture, style="Card.TFrame")
        picture_top.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        picture_top.columnconfigure(0, weight=1)
        self.picture_title = ttk.Label(picture_top, text="Ảnh đầu vào", style="Card.TLabel", width=1,
                                       font=("Segoe UI", 10, "bold"))
        self.picture_title.grid(row=0, column=0, sticky="ew")
        self.focus_button = ttk.Button(picture_top, text="Phóng khung ảnh (F11)", command=self.toggle_image_focus)
        self.focus_button.grid(row=0, column=1, padx=(4, 0))
        picture_actions = ttk.Frame(picture, style="Card.TFrame")
        picture_actions.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        self.select_tool_button = ttk.Button(picture_actions, text="↖ Chỉnh ROI", style="Active.Tool.TButton",
                                             command=lambda: self.set_viewer_tool("select"))
        self.select_tool_button.pack(side="left", padx=(0, 4))
        self.add_roi_button = ttk.Button(picture_actions, text="＋ Vẽ ROI", style="Tool.TButton", command=self.new_roi)
        self.add_roi_button.pack(side="left",padx=(0,4))
        self.pan_tool_button = ttk.Button(picture_actions, text="✥ Kéo ảnh", style="Tool.TButton",
                                          command=lambda: self.set_viewer_tool("pan"))
        self.pan_tool_button.pack(side="left")
        self.clear_roi_button = ttk.Button(picture_actions, text="Xóa ROI", command=self.clear_roi, state="disabled")
        self.redraw_roi_button = ttk.Button(picture_actions, text="Vẽ lại ROI", command=self.redraw_roi, state="disabled")
        self.redraw_roi_button.pack(side="right", padx=(4, 0))
        self.clear_roi_button.pack(side="right", padx=(4, 0))
        self.viewer = ImageViewer(picture, self._roi_changed, self._select_region, self._roi_edited)
        self.viewer.on_tool_change = self._viewer_tool_changed
        self.viewer.grid(row=2, column=0, sticky="nsew")
        self.roi_label = ttk.Label(picture, text="Kéo vùng trống để vẽ ROI · Kéo cạnh/góc để đổi cỡ · Chuột phải để kéo ảnh",
                                   style="Muted.TLabel", wraplength=650, font=("Segoe UI", 9))
        self.roi_label.grid(row=3, column=0, sticky="ew", pady=(4, 0))
        picture.bind("<Configure>", lambda event: self.roi_label.configure(wraplength=max(200, event.width - 16)))
        navigation=ttk.Frame(picture,style="Card.TFrame")
        navigation.grid(row=4,column=0,sticky="ew",pady=(4,0))
        self.previous_button=ttk.Button(navigation,text="← Ảnh trước",command=lambda:self.navigate_image(-1))
        self.previous_button.pack(side="left")
        self.next_button=ttk.Button(navigation,text="Ảnh sau →",command=lambda:self.navigate_image(1))
        self.next_button.pack(side="left",padx=4)
        self.fit_button = ttk.Button(navigation, text="Vừa ảnh", style="Tool.TButton", command=self.viewer.fit)
        self.fit_button.pack(side="right")
        ttk.Button(navigation, text="+", width=2, style="Tool.TButton", command=lambda: self.viewer.zoom_by(1.25)).pack(side="right", padx=2)
        ttk.Label(navigation, textvariable=self.viewer.zoom_text, style="Muted.TLabel", width=5, anchor="center").pack(side="right")
        ttk.Button(navigation, text="−", width=2, style="Tool.TButton", command=lambda: self.viewer.zoom_by(0.8)).pack(side="right", padx=2)
        self.focus_roi_button = ttk.Button(navigation, text="Phóng ROI", style="Tool.TButton", command=self.viewer.focus_roi)
        self.focus_roi_button.pack(side="right", padx=(0, 5))
        roi_actions = ttk.Frame(picture, style="Card.TFrame")
        roi_actions.grid(row=5, column=0, sticky="ew", pady=(8, 0))
        self.picture_read_button = ttk.Button(roi_actions, text="Đọc ảnh / ROI", style="Primary.TButton",
                                              command=self.start_selected, state="disabled")
        self.picture_read_button.pack(side="left")
        self.reset_rois_button=ttk.Button(roi_actions,text="Bỏ ROI thư mục", style="Tool.TButton",command=self.clear_folder_rois)
        self.reset_rois_button.pack(side="right")
        self.apply_roi_button=ttk.Button(roi_actions,text="Áp dụng cả thư mục", style="Tool.TButton",command=self.apply_roi_to_folder)
        self.apply_roi_button.pack(side="right",padx=4)

        sidebar = ttk.Frame(self.workspace_split, style="Card.TFrame", padding=10)
        self.sidebar = sidebar
        sidebar.columnconfigure(0, weight=1)
        ttk.Label(sidebar, text="KẾT QUẢ VÙNG CHỌN", style="Muted.TLabel", font=("Segoe UI", 9, "bold")).grid(row=0, column=0, sticky="w")
        self.result_badge = tk.Label(sidebar, text="Chưa đọc", bg="#e8eef5", fg=MUTED,
                                      padx=10, pady=5, font=("Segoe UI", 10, "bold"))
        self.result_badge.grid(row=0, column=1, sticky="e")
        self.code_text = tk.Text(sidebar, height=2, width=1, wrap="word", bg="#f8fafc", fg=INK,
                                 relief="flat", borderwidth=0, padx=10, pady=10,
                                 font=("Consolas", 13), state="disabled", highlightthickness=1,
                                 highlightbackground="#e2e8f0")
        self.code_text.grid(row=1, column=0, columnspan=2, sticky="ew", pady=6)
        self.copy_button = ttk.Button(sidebar, text="Sao chép nội dung", command=self.copy_code, state="disabled")
        self.copy_button.grid(row=2, column=1, rowspan=2, sticky="e", padx=(8, 0))
        self.detail_format = ttk.Label(sidebar, text="Loại mã   —", style="Card.TLabel")
        self.detail_format.grid(row=2, column=0, sticky="w", pady=2)
        self.detail_time = ttk.Label(sidebar, text="Thời gian   —", style="Card.TLabel")
        self.detail_time.grid(row=3, column=0, sticky="w", pady=2)
        self.detail_processing = ttk.Label(sidebar, text="Xử lý   —", style="Card.TLabel")
        self.detail_processing.grid(row=4, column=0, columnspan=2, sticky="w", pady=2)
        self.detail_note = ttk.Label(sidebar, text="Mở ảnh rồi bấm đọc; có thể vẽ ROI để giới hạn vùng đọc.",
                                      style="Muted.TLabel", wraplength=450)
        self.detail_note.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        sidebar.bind("<Configure>", lambda event: self.detail_note.configure(wraplength=max(200, event.width - 24)))

        table_card = ttk.Frame(self.workspace_split, style="Card.TFrame", padding=12)
        self.table_card = table_card
        self.workspace_split.add(table_card, weight=3)
        self.workspace_split.add(sidebar, weight=0)
        table_card.columnconfigure(0, weight=1)
        table_card.rowconfigure(1, weight=1)
        table_top = ttk.Frame(table_card, style="Card.TFrame")
        table_top.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        self.summary_var = tk.StringVar(value="0 ảnh · 0 ROI · 0 đọc được · 0 NG")
        ttk.Label(table_top, textvariable=self.summary_var, style="Card.TLabel", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 5))
        filter_bar = ttk.Frame(table_top, style="Card.TFrame")
        filter_bar.pack(fill="x")
        self.filter_var = tk.StringVar(value="Tất cả")
        self.search_var = tk.StringVar()
        self.filter_combo = ttk.Combobox(filter_bar, textvariable=self.filter_var,
                                         values=("Tất cả", "Đọc được", "NG", "Chưa đọc"), width=12, state="readonly")
        self.filter_combo.pack(side="right")
        ttk.Label(filter_bar, text="Tìm ảnh / mã", style="Muted.TLabel").pack(side="left")
        self.search_entry = ttk.Entry(filter_bar, textvariable=self.search_var, width=12)
        self.search_entry.pack(side="left", fill="x", expand=True, padx=7)
        self.filter_var.trace_add("write", lambda *_: self._refresh_table())
        self.search_var.trace_add("write", lambda *_: self._refresh_table())
        self.tree = ttk.Treeview(table_card, columns=("name", "roi", "status", "code", "format", "time"),
                                 show="headings", selectmode="extended", height=10)
        for key, title, width, stretch in (("name", "Tên ảnh", 180, False), ("roi", "Vùng đọc", 80, False),
                                           ("status", "Trạng thái", 95, False),
                                           ("code", "Nội dung mã", 200, True), ("format", "Loại mã", 95, False),
                                           ("time", "Thời gian", 75, False)):
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, stretch=stretch, minwidth=160 if key=="code" else 60)
        self.tree.grid(row=1, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(table_card, command=self.tree.yview)
        scrollbar.grid(row=1, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scrollbar.set)
        x_scrollbar = ttk.Scrollbar(table_card, orient="horizontal", command=self.tree.xview)
        x_scrollbar.grid(row=2, column=0, sticky="ew")
        self.tree.configure(xscrollcommand=x_scrollbar.set)
        for tag, color in (("ok", GREEN), ("ng", "#b91c1c"), ("pending", MUTED), ("running", BLUE)):
            self.tree.tag_configure(tag, foreground=color)
        self.tree.bind("<<TreeviewSelect>>", self._selection_changed)

        footer = ttk.Frame(self.root, padding=(10, 0, 10, 5))
        footer.grid(row=3, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)
        self.status_var = tk.StringVar(value="Sẵn sàng. Chọn ảnh hoặc mở thư mục để bắt đầu.")
        ttk.Label(footer, textvariable=self.status_var, foreground=MUTED).grid(row=0, column=0, sticky="w")
        self.progress_var = tk.StringVar(value="0 / 0")
        ttk.Label(footer, textvariable=self.progress_var, foreground=MUTED).grid(row=0, column=1, padx=(10, 0))
        self.progress = ttk.Progressbar(footer, style="Blue.Horizontal.TProgressbar", maximum=1, length=120)
        self.progress.grid(row=0, column=2, padx=(10, 0))

    def _initialize_panes(self, event=None):
        if self._panes_initialized or self._image_focus or self._closing:
            return
        width, height = self.main_split.winfo_width(), self.workspace_split.winfo_height()
        if height < 320 or width < 600:
            return
        self._panes_initialized = True
        self.main_split.sashpos(0, round(width * 0.58))
        self.workspace_split.sashpos(0, max(150, height - 240))

    def toggle_settings(self):
        self._settings_visible = not self._settings_visible
        if self._settings_visible:
            self.settings_panel.pack(fill="x", pady=(6, 0))
        else:
            self.settings_panel.pack_forget()
        self.settings_button.configure(text="Cấu hình ▴" if self._settings_visible else "Cấu hình ▾")

    def toggle_image_focus(self):
        if self._image_focus:
            self._image_focus = False
            self.controls.grid()
            self.main_split.add(self.workspace_split, weight=2)
            self.root.update_idletasks()
            if self._normal_sashes is not None:
                horizontal, vertical = self._normal_sashes
                self.main_split.sashpos(0, max(250, min(horizontal, self.main_split.winfo_width() - 250)))
                self.workspace_split.sashpos(0, max(100, min(vertical, self.workspace_split.winfo_height() - 150)))
            self.focus_button.configure(text="Phóng khung ảnh (F11)")
        else:
            self._normal_sashes = (self.main_split.sashpos(0), self.workspace_split.sashpos(0))
            self._image_focus = True
            self.main_split.forget(self.workspace_split)
            self.controls.grid_remove()
            self.focus_button.configure(text="Thu khung ảnh (F11)")
        self.root.after_idle(self.viewer.render)

    def _escape(self, event=None):
        if self._replace_roi_id is not None or self.viewer.add_mode or self.viewer._drag is not None:
            self.set_viewer_tool("select")
        elif self._busy:
            self.stop()
        elif self._image_focus:
            self.toggle_image_focus()
        return "break"

    def _viewer_tool_changed(self, tool):
        if tool != "draw":
            self._replace_roi_id = None
        for name, button in (("select", self.select_tool_button), ("draw", self.add_roi_button),
                             ("pan", self.pan_tool_button)):
            button.configure(style="Active.Tool.TButton" if name == tool else "Tool.TButton")

    def set_viewer_tool(self, tool):
        if tool == "draw" and not self.viewer.editable:
            return
        self.viewer.set_tool(tool)
        hints = {
            "select": "Kéo trong ROI để di chuyển; kéo 8 điểm hoặc cạnh để đổi cỡ. Phím mũi tên: 1 px; Shift: 10 px.",
            "draw": "Kéo trên ảnh để vẽ ROI mới. Nhấn Esc để hủy.",
            "pan": "Giữ chuột trái để kéo ảnh. Cuộn để phóng tại con trỏ. Chuột phải hoặc Space + kéo cũng di chuyển ảnh.",
        }
        self.status_var.set(hints[tool])

    def _bind_shortcuts(self):
        self.root.bind("<Control-o>", lambda event: self.choose_images())
        self.root.bind("<Control-s>", lambda event: self.choose_export())
        self.root.bind("<Control-Return>", lambda event: self.start_all())
        self.root.bind("<Escape>", self._escape)
        self.root.bind("<F11>", lambda event: self.toggle_image_focus())
        self.tree.bind("<Control-a>", self._select_all)
        self.root.bind("<Alt-Left>", lambda event: self.navigate_image(-1))
        self.root.bind("<Alt-Right>", lambda event: self.navigate_image(1))

    def _select_all(self, event=None):
        self.tree.selection_set(self.tree.get_children())
        return "break"

    def choose_images(self):
        if self._busy or self._loading:
            return
        paths = filedialog.askopenfilenames(parent=self.root, title="Chọn ảnh cần đọc mã",
                                            filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("Tất cả tệp", "*.*")])
        if paths:
            self.load_paths(paths)

    def choose_folder(self):
        if self._busy or self._loading:
            return
        path = filedialog.askdirectory(parent=self.root, title="Chọn thư mục ảnh")
        if path:
            self.load_paths([path], replace=True)

    def navigate_image(self,step):
        current=self.items.get(self._selected_id)
        paths=sorted({item.path for item in self.items.values()},key=lambda path:str(path).casefold())
        if current is None or not paths or self._loading:
            return
        path=paths[(paths.index(current.path)+step)%len(paths)]
        targets=[item for item in self.items.values() if item.path==path]
        target=next((item for item in targets if item.roi_number==current.roi_number),targets[0])
        self._select_region(target.id)

    def capture_screen(self):
        if self._busy or self._loading or self._closing or self._capturing:
            return
        self._capturing=True
        self._update_controls()
        self.root.iconify()
        self.root.after(350,self._finish_capture)

    def _finish_capture(self):
        try:
            from PIL import ImageGrab
            capture=ImageGrab.grab(all_screens=True)
            folder=application_data()/"captures"
            folder.mkdir(parents=True,exist_ok=True)
            path=folder/f"screen_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
            capture.save(path)
            self._capture_pending=path.resolve()
        except Exception as exc:
            self.status_var.set(f"Không chụp được màn hình: {exc}")
        finally:
            self._capturing=False
            self.root.deiconify()
            if os.name=="nt":
                self.root.state("zoomed")
            self._update_controls()
        if self._capture_pending is not None:
            self.load_paths([self._capture_pending])

    def open_results_folder(self):
        selected=self.items.get(self._selected_id)
        path=self.output_paths.get(selected.path.parent) if selected is not None else None
        if path is None:
            path=next(iter(self.output_paths.values()),None)
        if path is not None and path.parent.is_dir():
            if os.name=="nt":
                os.startfile(path.parent)
            else:
                self.status_var.set(f"Kết quả: {path.parent}")

    def _queue_auto_save(self):
        if self._auto_save_id is None and self.output_paths and not self._closing:
            self._auto_save_id=self.root.after(500,self._save_auto_snapshot)

    def _save_auto_snapshot(self,force=False):
        if self._auto_save_id is not None:
            self.root.after_cancel(self._auto_save_id)
            self._auto_save_id=None
        if not self.output_paths or not self._batch_ids:
            return
        if self._save_future is not None and not self._save_future.done() and not force:
            self._save_again=True
            return
        groups={folder:[] for folder in self.output_paths}
        for item_id in self._batch_ids:
            item=self.items.get(item_id)
            if item is not None and item.path.parent in groups:
                groups[item.path.parent].append(replace(item,configuration=dict(item.configuration)))
        destinations=dict(self.output_paths)
        generation = self._list_generation
        def save():
            for folder,items in groups.items():
                export_csv(destinations[folder],sorted(items,key=lambda item:(item.path.name,item.roi_number)))
            return [str(path) for path in destinations.values()]
        self._save_future=self._save_pool.submit(save)
        def saved(future):
            try:
                self._events.put(("saved",generation,{"paths":future.result()}))
            except Exception as exc:
                self._events.put(("saved",generation,{"error":str(exc)}))
        self._save_future.add_done_callback(saved)

    def load_paths(self, paths, *, replace=None):
        if self._busy or self._loading or self._closing:
            return
        paths = list(paths)
        # A folder starts a fresh workspace; explicit image selection adds files.
        if replace is None:
            replace = any(Path(path).is_dir() for path in paths)
        if replace:
            self.clear_list()
        self.viewer.set_tool("select")
        self._loading = True
        self.status_var.set("Đang tìm ảnh trong thư mục…")
        self._update_controls()
        future = self._preview_pool.submit(discover_images, paths)

        def collected(completed):
            try:
                self._events.put(("files", None, completed.result()))
            except Exception as exc:
                self._events.put(("load_error", None, str(exc)))
        future.add_done_callback(collected)

    def _add_paths(self, paths):
        added = []
        warnings = []
        for path in paths:
            key = image_key(path)
            if key in self._path_keys:
                continue
            item_id = str(next(self._ids))
            self.items[item_id] = ImageItem(item_id, path)
            self._path_keys.add(key)
            added.append(item_id)
            if path.parent not in self.folder_rois:
                try:
                    self.folder_rois[path.parent] = FolderRois.load(path.parent)
                except (OSError, ValueError, TypeError) as exc:
                    self.folder_rois[path.parent] = FolderRois(path.parent)
                    warnings.append(str(exc))
        for folder in {path.parent for path in paths}:
            self._sync_folder_targets(folder)
        self._refresh_table()
        self._refresh_summary()
        folders = sorted({item.path.parent for item in self.items.values()})
        if len(folders) == 1:
            self.source_var.set(str(folders[0]))
        elif folders:
            self.source_var.set(f"{len(folders)} thư mục · {folders[0]}")
        else:
            self.source_var.set("Thư mục không có ảnh hỗ trợ")
        self._update_controls()
        self.status_var.set(f"Đã thêm {len(added)} ảnh. Không có ROI: đọc toàn ảnh; ROI được dùng chung trong thư mục."
                            + (f" Lỗi nạp ROI: {warnings[0]}" if warnings else ""))
        first_visible = next((item_id for item_id in added if self.tree.exists(item_id)), None)
        if first_visible is not None:
            self.tree.selection_set(first_visible)
            self.tree.focus(first_visible)
            self._selection_changed()
        if self._capture_pending is not None:
            capture_id = next((item.id for item in self.items.values() if item.path == self._capture_pending), None)
            self._capture_pending = None
            if capture_id is not None:
                self._select_region(capture_id)
                self.root.after(100, lambda: self.start_items([capture_id]))

    def _sync_folder_targets(self, folder):
        book = self.folder_rois[folder]
        paths = sorted({item.path for item in self.items.values() if item.path.parent == folder})
        for path in paths:
            old = [item for item in self.items.values() if item.path == path]
            desired = book.resolve(path.name) or [(0,None)]
            retained = set()
            for number, bounds in desired:
                item = next((row for row in old if row.roi_number == number and row.id not in retained), None)
                if item is None and len(old) == 1 and old[0].id not in retained and (old[0].roi is None or bounds is None):
                    item = old[0]
                if item is None:
                    item_id=str(next(self._ids));item=ImageItem(item_id,path)
                    self.items[item_id]=item
                if item.roi != bounds or item.roi_number != number:
                    item.result,item.configuration,item.read_at=None,{},""
                item.roi,item.roi_number=bounds,number
                retained.add(item.id)
            for item in old:
                if item.id not in retained:
                    del self.items[item.id]

    def _persist_book(self, book):
        try:
            book.save()
            return ""
        except OSError as exc:
            return f" Chưa lưu được ROI lên đĩa: {exc}"

    def clear_list(self):
        if self._busy or self._loading:
            return
        self._preview_token += 1
        self._save_auto_snapshot(force=True)
        self._list_generation += 1
        self._save_again = False
        self._batch_ids.clear()
        self._processed = 0
        self._started_at = None
        if self._preview_future is not None:
            self._preview_future.cancel()
            self._preview_future = None
        self._cached_preview.cache_clear()
        self.items.clear()
        self.folder_rois.clear()
        self.output_paths={}
        self._path_keys.clear()
        self._selected_id = None
        self._replace_roi_id = None
        self.search_var.set("")
        self.filter_var.set("Tất cả")
        self.source_var.set("Chưa chọn thư mục ảnh")
        self._refresh_table()
        self._refresh_summary()
        self.viewer.clear()
        self.viewer.set_tool("select")
        self._show_details(None)
        self._update_controls()
        self.progress.configure(value=0, maximum=1)
        self.progress_var.set("0 / 0")
        self.status_var.set("Đã xóa danh sách. Thêm ảnh để bắt đầu lượt mới.")
        self.header_badge.configure(text="●  Sẵn sàng", bg="#e6f6ee", fg=GREEN)

    def _row_values(self, item):
        result = item.result
        return (item.path.name, f"ROI {item.roi_number}" if item.roi else "Toàn ảnh",
                STATUS_LABELS.get(item.status, item.status),
                result.code.replace("\n", " | ") if result is not None and result.ok else "",
                FORMAT_LABELS.get(result.symbology, result.symbology) if result is not None else "",
                f"{result.elapsed_s:.3f} s" if result is not None else "")

    def _update_row(self, item):
        visible = matches_filter(item, self.filter_var.get(), self.search_var.get())
        if not visible:
            if self.tree.exists(item.id):
                self.tree.delete(item.id)
            return
        tag = item.status if item.status in {"running", "pending"} else ("ok" if item.result.ok else "ng")
        if self.tree.exists(item.id):
            self.tree.item(item.id, values=self._row_values(item), tags=(tag,))
        else:
            self.tree.insert("", "end", iid=item.id, values=self._row_values(item), tags=(tag,))

    def _refresh_table(self):
        selected = set(self.tree.selection()) if hasattr(self, "tree") else set()
        if not hasattr(self, "tree"):
            return
        self.tree.delete(*self.tree.get_children())
        for item in sorted(self.items.values(), key=lambda item: (str(item.path).casefold(), item.roi_number)):
            self._update_row(item)
        remaining = [item_id for item_id in selected if self.tree.exists(item_id)]
        if remaining:
            self.tree.selection_set(remaining)

    def _refresh_summary(self):
        regions = sum(item.roi is not None for item in self.items.values())
        ok = sum(item.result is not None and item.result.ok for item in self.items.values())
        ng = sum(item.result is not None and not item.result.ok for item in self.items.values())
        pending = len(self.items) - ok - ng
        self.summary_var.set(f"{len(self._path_keys)} ảnh · {regions} ROI · {ok} đọc được · {ng} NG · {pending} chưa đọc")
        self.image_count_var.set(f"{len(self._path_keys)} ảnh")

    def _update_controls(self):
        locked = self._busy or self._loading or self._closing or self._capturing
        for button in (self.add_button, self.folder_button, self.clear_button, self.capture_button):
            button.configure(state="disabled" if locked else "normal")
        self.start_button.configure(state="normal" if self.items and not locked else "disabled")
        self.selected_button.configure(state="normal" if any(item_id in self.items for item_id in self.tree.selection()) and not locked else "disabled")
        self.picture_read_button.configure(state=self.selected_button["state"])
        self.stop_button.configure(state="normal" if self._busy and not self._closing else "disabled")
        self.export_button.configure(state="normal" if self.items else "disabled")
        for combo in (self.mode_combo, self.format_combo):
            combo.configure(state="disabled" if locked else "readonly")
        for spin in (self.timeout_spin, self.workers_spin):
            spin.configure(state="disabled" if locked else "normal")
        selected = self.items.get(self._selected_id)
        self.clear_roi_button.configure(state="normal" if selected and selected.roi and not locked else "disabled")
        self.focus_roi_button.configure(state="normal" if selected and selected.roi else "disabled")
        self.redraw_roi_button.configure(state="normal" if selected and selected.roi and not locked else "disabled")
        self.apply_roi_button.configure(state=self.redraw_roi_button["state"])
        self.reset_rois_button.configure(state="normal" if selected and self.folder_rois.get(selected.path.parent,FolderRois(selected.path.parent)).templates and not locked else "disabled")
        self.add_roi_button.configure(state="normal" if selected and not locked else "disabled")
        self.select_tool_button.configure(state="normal" if selected and not locked else "disabled")
        for button in (self.previous_button,self.next_button):
            button.configure(state="normal" if len(self._path_keys)>1 and not self._loading else "disabled")
        self.viewer.editable = not locked

    def _selection_changed(self, event=None):
        selected = self.tree.selection()
        if not selected:
            return
        item_id = selected[0]
        item = self.items.get(item_id)
        if item is None:
            return
        self._show_details(item)
        self._update_controls()
        if item_id == self._selected_id:
            return
        previous = self.items.get(self._selected_id)
        self._replace_roi_id = None
        self._selected_id = item_id
        self._update_controls()
        if previous is not None and previous.path == item.path and self.viewer.image is not None:
            self._sync_viewer()
            return
        self._preview_token += 1
        token = self._preview_token
        self.viewer.clear("Đang tải ảnh…")
        if self._preview_future is not None:
            self._preview_future.cancel()
        self._preview_future = self._preview_pool.submit(self._read_preview, item.path)

        def preview_ready(completed):
            if completed.cancelled():
                return
            try:
                self._events.put(("preview", (item_id, token), completed.result()))
            except Exception as exc:
                self._events.put(("preview_error", (item_id, token), str(exc)))
        self._preview_future.add_done_callback(preview_ready)

    @staticmethod
    def _read_preview(path):
        stat=path.stat()
        return CodeReaderApp._cached_preview(path,stat.st_mtime_ns,stat.st_size)

    @staticmethod
    @lru_cache(maxsize=3)
    def _cached_preview(path, modified_ns, size_bytes):
        with Image.open(path) as source:
            size = source.size
            source.thumbnail((3200, 3200), Image.Resampling.LANCZOS)
            preview = source.convert("RGB").copy()
        return preview, size

    def _show_details(self, item):
        result = item.result if item is not None else None
        status = item.status if item is not None else "pending"
        if status == "ok":
            colors = ("#dcfce7", GREEN)
        elif status in {"pending", "running"}:
            colors = ("#dbeafe", BLUE) if status == "running" else ("#e8eef5", MUTED)
        else:
            colors = ("#fee2e2", "#b91c1c")
        self.result_badge.configure(text=STATUS_LABELS.get(status, status), bg=colors[0], fg=colors[1])
        self.code_text.configure(state="normal")
        self.code_text.delete("1.0", "end")
        self.code_text.insert("1.0", result.code if result is not None and result.ok else "—")
        self.code_text.configure(state="disabled")
        self.copy_button.configure(state="normal" if result is not None and result.ok else "disabled")
        self.detail_format.configure(text="Loại mã   " + (FORMAT_LABELS.get(result.symbology, result.symbology) if result is not None and result.symbology else "—"))
        self.detail_time.configure(text=f"Thời gian   {result.elapsed_s:.3f} giây" if result is not None else "Thời gian   —")
        self.detail_processing.configure(text="Xử lý   " + processing_label(result))
        name = item.path.name if item is not None else "Ảnh đầu vào"
        self.picture_title.configure(text=name if len(name) < 48 else name[:45] + "…")
        notes = {
            "pending": "Bấm Đọc chọn để đọc. Kéo ROI để chỉnh riêng ảnh này.", "running": "Bạn vẫn có thể xem các ảnh khác.",
            "ok": "Khung xanh đánh dấu các mã đọc được trên ảnh. Nét đứt là vùng đọc ước lượng. CSV có tọa độ từng mã.",
            "timeout": "Thử Chuyên sâu hoặc vẽ lại ROI sát vùng mã.",
            "not_found": "Vẽ lại ROI hoặc đổi chế độ đọc. Có thể xuất CSV để kiểm tra.",
            "ambiguous": "ROI chứa nhiều mã. Vẽ lại để chỉ giữ 1 mã trong mỗi ROI.",
            "invalid_input": "Kiểm tra tệp và định dạng ảnh.",
            "rejected": "Nội dung không qua kiểm tra.",
            "error": "Kiểm tra tệp rồi đọc lại.",
        }
        self.detail_note.configure(text=notes.get(status, ""))
        if item is not None and item.roi:
            x0, y0, x1, y1 = item.roi
            self.roi_label.configure(text=f"ROI {item.roi_number} · X {x0}   Y {y0} · {x1 - x0} × {y1 - y0} px · Kéo cạnh/góc để đổi cỡ · Esc: hủy")
        else:
            self.roi_label.configure(text="Kéo vùng trống để vẽ ROI · Cuộn: phóng ảnh · Chuột phải: kéo ảnh · Chưa có ROI: đọc toàn ảnh")
            if result is None:
                self.detail_note.configure(text="Bấm Đọc chọn/Đọc tất cả để tự tìm mã trên toàn ảnh. Có thể vẽ ROI nếu cần.")

    def _mode_changed(self, event=None):
        mode = MODE_LABELS[self.mode_var.get()]
        self.timeout_var.set(f"{MODE_BUDGETS[mode]:g}")

    def _update_processing_hint(self, *_):
        mode = MODE_LABELS.get(self.mode_var.get(), "maximum")
        processing = "Đọc nhanh" if mode == "fast" else "Khôi phục mã mờ"
        self.processing_var.set(f"{self.mode_var.get()} · tối đa {self.timeout_var.get()} giây/vùng · {processing}")

    def _regions_for(self, path):
        return [(item.id, f"ROI {item.roi_number}", item.roi, item.status)
                for item in self.items.values() if item.path == path and item.roi is not None]

    def _detections_for(self, path):
        return tuple(deduplicate_detections(hit for item in self.items.values()
                     if item.path == path and not item.running and item.result is not None and item.result.ok
                     for hit in item.result.detections))

    def _sync_viewer(self):
        item = self.items.get(self._selected_id)
        self.viewer.regions = self._regions_for(item.path) if item is not None else []
        self.viewer.selected_id = self._selected_id
        self.viewer.detections = self._detections_for(item.path) if item is not None else ()
        self.viewer.refresh_overlays()

    def _select_region(self, item_id):
        if item_id not in self.items:
            return
        if not self.tree.exists(item_id):
            self.filter_var.set("Tất cả")
            self.search_var.set("")
        self.tree.selection_set(item_id)
        self.tree.focus(item_id)
        self.tree.see(item_id)
        self._selection_changed()

    def _roi_changed(self, roi):
        if self._busy or self._loading or self._closing or roi is None:
            return
        item = self.items.get(self._selected_id)
        if item is None:
            return
        replacing = self._replace_roi_id == item.id
        self._replace_roi_id = None
        if replacing:
            self._roi_edited(item.id,roi)
            return
        book=self.folder_rois[item.path.parent]
        number=book.add(roi)
        error=self._persist_book(book)
        self._sync_folder_targets(item.path.parent)
        item=next(row for row in self.items.values() if row.path==item.path and row.roi_number==number)
        self.viewer.set_tool("select")
        self._refresh_table();self._select_region(item.id)
        self._sync_viewer()
        self._refresh_summary()
        self._show_details(item)
        self._update_controls()
        self.status_var.set(f"Đã thêm ROI {number} cho cả thư mục. Kéo ROI để chỉnh riêng từng ảnh."+error)

    def new_roi(self):
        if not self.viewer.editable:
            return
        self._replace_roi_id=None
        self.viewer.set_tool("draw")
        self.status_var.set("Kéo khung mới trên ảnh. ROI mới sẽ dùng chung cho các ảnh trong cùng thư mục.")

    def _roi_edited(self,item_id,roi):
        if self._busy or self._loading or self._closing:
            return
        item=self.items.get(item_id)
        if item is None or item.roi is None:
            return
        book=self.folder_rois[item.path.parent]
        book.edit(item.path.name,item.roi_number,roi)
        error=self._persist_book(book)
        self._sync_folder_targets(item.path.parent)
        self.viewer.set_tool("select")
        self._update_row(item);self._sync_viewer();self._refresh_summary();self._show_details(item);self._update_controls()
        self.status_var.set("Đã chỉnh ROI riêng cho ảnh này; các ảnh khác giữ nguyên tọa độ."+error)

    def apply_roi_to_folder(self):
        item=self.items.get(self._selected_id)
        if self._busy or self._loading or self._closing or item is None or item.roi is None:
            return
        book=self.folder_rois[item.path.parent]
        book.apply_to_folder(item.roi_number,item.roi)
        error=self._persist_book(book)
        self._sync_folder_targets(item.path.parent)
        self._refresh_table();self._sync_viewer();self._refresh_summary();self._show_details(item)
        self.status_var.set("Đã áp dụng tọa độ ROI đang chọn cho cả thư mục."+error)

    def clear_folder_rois(self):
        item=self.items.get(self._selected_id)
        if self._busy or self._loading or self._closing or item is None:
            return
        self.folder_rois[item.path.parent].reset()
        self._finish_roi_removal(item.path)

    def _finish_roi_removal(self,path):
        book=self.folder_rois[path.parent]
        error=self._persist_book(book)
        self._sync_folder_targets(path.parent)
        self._replace_roi_id=None
        self.viewer.set_tool("select")
        self._refresh_table()
        target=next(row for row in self.items.values() if row.path==path)
        self._select_region(target.id);self._sync_viewer();self._refresh_summary();self._show_details(target);self._update_controls()
        self.status_var.set("Đã cập nhật ROI thư mục. Khi không còn ROI, chương trình đọc toàn ảnh."+error)

    def redraw_roi(self):
        item = self.items.get(self._selected_id)
        if self._busy or self._loading or self._closing or item is None or item.roi is None:
            return
        self.viewer.set_tool("draw")
        self._replace_roi_id = item.id
        self.status_var.set(f"Kéo chuột để vẽ lại ROI {item.roi_number}. Kết quả vùng này sẽ được xóa khi đổi khung.")

    def clear_roi(self):
        item = self.items.get(self._selected_id)
        if self._busy or self._loading or self._closing or item is None or item.roi is None:
            return
        self.folder_rois[item.path.parent].remove(item.roi_number)
        self._finish_roi_removal(item.path)

    def copy_code(self):
        item = self.items.get(self._selected_id)
        if item is not None and item.result is not None and item.result.ok:
            self.root.clipboard_clear()
            self.root.clipboard_append(item.result.code)
            self.status_var.set("Đã sao chép nội dung mã.")

    def choose_export(self):
        if not self.items:
            return
        path = filedialog.asksaveasfilename(parent=self.root, title="Lưu kết quả đọc mã",
                                           initialfile="ket_qua_giao_dien.csv", defaultextension=".csv",
                                           filetypes=[("CSV UTF-8", "*.csv")])
        if path:
            try:
                self.save_results(path)
            except OSError as exc:
                messagebox.showerror("Không lưu được CSV", f"Kiểm tra quyền ghi hoặc đóng tệp đang mở trong Excel.\n\n{exc}", parent=self.root)

    def save_results(self, path):
        export_csv(path, self.items.values())
        self.status_var.set(f"Đã lưu kết quả: {path}")

    def start_all(self):
        self.start_items(list(self.items))

    def start_selected(self):
        self.start_items(list(self.tree.selection()))

    def start_items(self, item_ids):
        if self._busy or self._loading or self._closing or not item_ids:
            return
        try:
            budget = float(self.timeout_var.get().replace(",", "."))
            if not math.isfinite(budget) or budget <= 0:
                raise ValueError("Giới hạn thời gian phải là số dương.")
            workers = int(self.workers_var.get())
            if workers not in range(1, 5):
                raise ValueError("Chọn từ 1 đến 4 tiến trình.")
            options = dict(mode=MODE_LABELS[self.mode_var.get()], max_time_s=budget)
            formats = FORMAT_OPTIONS[self.format_var.get()]
            if formats is not None:
                options["formats"] = formats
            config = ReaderConfig(**options)
        except (ValueError, KeyError) as exc:
            messagebox.showerror("Cấu hình chưa hợp lệ", str(exc), parent=self.root)
            return
        self._batch_ids = {item_id for item_id in item_ids if item_id in self.items}
        if not self._batch_ids:
            return
        try:
            self.output_paths,fallbacks=result_paths(self.items[item_id].path.parent for item_id in self._batch_ids)
        except OSError as exc:
            messagebox.showerror("Không tạo được tệp kết quả",str(exc),parent=self.root)
            return
        self._replace_roi_id = None
        tasks = []
        for item in self.items.values():
            if item.id in self._batch_ids:
                item.result, item.running = None, False
                item.configuration = asdict(config)
                item.configuration["multi_code_policy"]="all" if item.roi is None else config.multi_code_policy
                item.read_at=""
                tasks.append(DecodeTask(item.id, str(item.path), item.roi))
                self._update_row(item)
        self._processed = 0
        self._busy = True
        self._started_at = time.monotonic()
        self.progress.configure(maximum=len(tasks), value=0)
        self.progress_var.set(f"0 / {len(tasks)}")
        self.header_badge.configure(text="●  Đang đọc", bg="#173b67", fg="#bfdbfe")
        self.status_var.set(f"Đang đọc {len(tasks)} ảnh/vùng · {self.mode_var.get()} · {workers} tiến trình · CSV tự lưu theo thư mục"
                            + (" · thư mục nguồn chỉ đọc: lưu tại dữ liệu ứng dụng" if fallbacks else ""))
        self._refresh_summary()
        self._update_controls()
        selected = self.items.get(self._selected_id)
        if selected is not None:
            self._show_details(selected)
            self._sync_viewer()
        try:
            self.session.start(tasks, config, workers)
        except Exception as exc:
            self._busy = False
            self._update_controls()
            messagebox.showerror("Không bắt đầu được lượt đọc", str(exc), parent=self.root)

    def stop(self):
        if self._busy:
            self.session.cancel()
            self.stop_button.configure(state="disabled")
            self.status_var.set("Đang dừng lượt đọc…")

    def _poll(self):
        if self._closing:
            return
        for _ in range(100):
            try:
                kind, item_id, payload = self._events.get_nowait()
            except queue.Empty:
                break
            self._handle_event(kind, item_id, payload)
        self._poll_id = self.root.after(60, self._poll)

    def _handle_event(self, kind, item_id, payload):
        if kind == "files":
            self._loading = False
            self._add_paths(payload)
        elif kind == "load_error":
            self._loading = False
            self._update_controls()
            self.status_var.set(f"Không nạp được ảnh: {payload}")
        elif kind in {"preview", "preview_error"}:
            selected, token = item_id
            if token != self._preview_token or selected != self._selected_id or selected not in self.items:
                return
            item = self.items[selected]
            if kind == "preview_error":
                self.viewer.clear("Không xem trước được ảnh này")
                self.status_var.set(f"Không xem trước được ảnh: {payload}")
            else:
                image, size = payload
                self.viewer.set_image(image, size, self._regions_for(item.path), item.id,
                                      self._detections_for(item.path))
        elif kind == "started" and item_id in self.items:
            item = self.items[item_id]
            item.running = True
            self._update_row(item)
            if item_id == self._selected_id:
                self._show_details(item)
            selected = self.items.get(self._selected_id)
            if selected is not None and selected.path == item.path:
                self._sync_viewer()
        elif kind == "result" and item_id in self.items:
            item = self.items[item_id]
            item.result, item.running = payload, False
            item.read_at=datetime.now().isoformat(timespec="seconds")
            self._processed += 1
            self.progress.configure(value=self._processed)
            self.progress_var.set(f"{self._processed} / {len(self._batch_ids)}")
            self._update_row(item)
            self._refresh_summary()
            self._update_controls()
            if item_id == self._selected_id:
                self._show_details(item)
            selected = self.items.get(self._selected_id)
            if selected is not None and selected.path == item.path:
                self._sync_viewer()
            self._queue_auto_save()
        elif kind == "saved":
            if item_id != self._list_generation:
                return
            if "error" in payload:
                self.status_var.set(f"Chưa lưu được CSV tự động: {payload['error']}. Có thể dùng Xuất CSV.")
            elif not self._busy:
                self.status_var.set(f"Đã lưu CSV cho {len(payload['paths'])} thư mục. Tệp → Mở thư mục kết quả.")
            if self._save_again and not self._closing:
                self._save_again=False
                self._queue_auto_save()
        elif kind == "error":
            self.status_var.set(f"Lỗi bộ đọc: {payload}")
            messagebox.showerror("Không hoàn tất lượt đọc", payload, parent=self.root)
        elif kind == "done":
            self._busy = False
            for item in self.items.values():
                if item.running:
                    item.running = False
                    self._update_row(item)
            elapsed = time.monotonic() - self._started_at if self._started_at else 0
            label = "Đã dừng" if payload["cancelled"] else ("Lượt đọc bị lỗi" if payload["failed"] else "Đã hoàn tất")
            self.status_var.set(f"{label}: {self._processed}/{len(self._batch_ids)} ảnh/vùng · {elapsed:.1f} giây")
            self.header_badge.configure(text="●  Sẵn sàng", bg="#e6f6ee", fg=GREEN)
            self._save_auto_snapshot(force=True)
            self._update_controls()
            self._show_details(self.items.get(self._selected_id))
            self._sync_viewer()

    def close(self):
        if self._closing:
            return
        self._save_auto_snapshot(force=True)
        self._closing = True
        if self._poll_id is not None:
            self.root.after_cancel(self._poll_id)
        self.session.cancel()
        self._preview_pool.shutdown(wait=False, cancel_futures=True)
        self._save_pool.shutdown(wait=False,cancel_futures=False)
        self.status_var.set("Đang đóng giao diện…")
        deadline = time.monotonic() + 4

        def finish():
            saving=self._save_future is not None and not self._save_future.done()
            if (self.session.running or saving) and time.monotonic() < deadline:
                self.root.after(50, finish)
            else:
                self.root.destroy()
        finish()
