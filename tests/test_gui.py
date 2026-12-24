from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import csv
import multiprocessing as mp
from pathlib import Path
import queue
import shutil
import tempfile
import time
import tkinter as tk
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import zxingcpp
from PIL import Image

from modern_reader.gui_support import ImageItem, discover_images, export_csv, matches_filter, normalize_roi
from modern_reader.gui_worker import DecodeSession, DecodeTask
from modern_reader.models import DecodeResult, ReaderConfig


def make_image(path: Path, text="GUI-000123"):
    barcode = zxingcpp.create_barcode(text, zxingcpp.BarcodeFormat.DataMatrix)
    image = np.asarray(zxingcpp.write_barcode_to_image(barcode), np.uint8)
    image = cv2.resize(image, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    image = cv2.copyMakeBorder(image, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
    cv2.imencode(".png", image)[1].tofile(path)


class GuiSupportTests(unittest.TestCase):
    def test_recursive_discovery_deduplicates_and_filters(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "nested").mkdir()
            make_image(root / "a.png")
            make_image(root / "nested" / "b.PNG")
            (root / "notes.txt").write_text("not an image")
            paths = discover_images([root, root / "a.png"])
            self.assertEqual(len(paths), 2)
            self.assertTrue(all(path.is_absolute() for path in paths))

    def test_roi_reverse_drag_clipping_and_minimum(self):
        self.assertEqual(normalize_roi((90, 80), (-5, -6), (100, 100)), (0, 0, 90, 80))
        self.assertEqual(normalize_roi((10, 10), (200, 300), (100, 120)), (10, 10, 100, 120))
        self.assertIsNone(normalize_roi((4, 4), (8, 8), (100, 100)))

    def test_export_preserves_zeroes_literal_ng_and_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            items = [ImageItem("1", Path("one.png"), result=DecodeResult(code="000123", ok=True, status="ok")),
                     ImageItem("2", Path("two.png"), result=DecodeResult(code="NG", ok=True, status="ok")),
                     ImageItem("3", Path("three.png")),
                     ImageItem("4", Path("four.png"), result=DecodeResult(status="timeout"))]
            export_csv(path, items)
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["code"], "000123")
            self.assertEqual(rows[1]["ok"], "True")
            self.assertEqual(rows[2]["ok"], "")
            self.assertEqual(rows[2]["status"], "pending")
            self.assertEqual(rows[3]["status"], "timeout")

    def test_filters_use_ok_flag_and_payload(self):
        item = ImageItem("1", Path("one.png"), result=DecodeResult(code="NG", ok=True, status="ok"))
        self.assertTrue(matches_filter(item, "Đọc được", "ng"))
        self.assertFalse(matches_filter(item, "NG", ""))
        item.result = None
        self.assertTrue(matches_filter(item, "Chưa đọc", "one"))


class GuiWorkerTests(unittest.TestCase):
    def test_parallel_results_invalid_input_and_cleanup(self):
        events = queue.Queue()
        session = DecodeSession(events)
        baseline = {process.pid for process in mp.active_children()}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_image(root / "one.png", "GUI-000001")
            make_image(root / "two.png", "GUI-000002")
            tasks = [DecodeTask("1", str(root / "one.png")), DecodeTask("2", str(root / "two.png")),
                     DecodeTask("3", str(root / "missing.png"))]
            session.start(tasks, ReaderConfig(max_time_s=2), workers=2)
            results = {}
            errors = []
            try:
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    kind, item_id, payload = events.get(timeout=10)
                    if kind == "result":
                        results[item_id] = payload
                    elif kind == "error":
                        errors.append(payload)
                    elif kind == "done":
                        break
                session.join(5)
                self.assertFalse(session.running)
                self.assertEqual(errors, [])
                self.assertEqual(results["1"].code, "GUI-000001")
                self.assertEqual(results["2"].code, "GUI-000002")
                self.assertEqual(results["3"].status, "invalid_input")
            finally:
                session.cancel()
                session.join(5)
        self.assertEqual({process.pid for process in mp.active_children()}, baseline)

    def test_cancel_returns_without_waiting_for_decode_budget(self):
        events = queue.Queue()
        session = DecodeSession(events)
        session.start([DecodeTask(str(index), "unused.png") for index in range(20)], ReaderConfig(max_time_s=30), workers=2)
        started = time.monotonic()
        session.cancel()
        session.join(5)
        self.assertFalse(session.running)
        self.assertLess(time.monotonic() - started, 5)
        published = []
        while not events.empty():
            published.append(events.get_nowait())
        self.assertTrue(any(kind == "done" and payload["cancelled"] for kind, _, payload in published))


class DesktopIntegrationTests(unittest.TestCase):
    def setUp(self):
        from modern_reader.desktop import CodeReaderApp
        self.root = tk.Tk()
        self.root.withdraw()
        self.errors = []
        self.root.report_callback_exception = lambda *args: self.errors.append(str(args[1]))
        self.app = CodeReaderApp(self.root)
        self.temporary = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.root.update_idletasks()
        self.app.close()
        self.app.session.join(5)
        try:
            deadline=time.monotonic()+5
            while time.monotonic()<deadline and self.root.winfo_exists():
                self.root.update()
                time.sleep(.02)
        except tk.TclError:
            pass
        self.temporary.cleanup()

    def pump_until(self, predicate, seconds=15):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.root.update()
            if predicate():
                self.assertEqual(self.errors, [])
                return
            time.sleep(0.02)
        self.fail(f"GUI did not finish in time: {self.errors}")

    def test_load_decode_copy_and_export(self):
        root = Path(self.temporary.name)
        make_image(root / "gui.png", "0000012345")
        self.app.load_paths([root])
        self.pump_until(lambda: len(self.app.items) == 1 and not self.app._loading)
        with Image.open(root / "gui.png") as source:
            self.app._roi_changed((0, 0, *source.size))
        self.app.start_all()
        self.pump_until(lambda: not self.app._busy)
        item = next(iter(self.app.items.values()))
        self.assertTrue(item.result.ok)
        self.assertEqual(item.result.code, "0000012345")
        self.app.copy_code()
        self.assertEqual(self.root.clipboard_get(), "0000012345")
        destination = root / "export.csv"
        self.app.save_results(destination)
        with destination.open(encoding="utf-8-sig", newline="") as stream:
            self.assertEqual(next(csv.DictReader(stream))["code"], "0000012345")
        self.assertEqual(self.app._processed, 1)

    def test_redraw_invalidates_only_selected_roi_and_clear_requires_new_roi(self):
        root = Path(self.temporary.name)
        make_image(root / "gui.png")
        self.app.load_paths([root])
        self.pump_until(lambda: len(self.app.items) == 1 and not self.app._loading)
        item = next(iter(self.app.items.values()))
        self.app._roi_changed((10, 20, 100, 120))
        self.assertEqual(item.roi, (10, 20, 100, 120))
        item.result = DecodeResult(code="OLD", ok=True, status="ok")
        self.app._roi_changed((110, 20, 200, 120))
        second = self.app.items[self.app._selected_id]
        self.assertNotEqual(second.id, item.id)
        second.result = DecodeResult(code="KEEP", ok=True, status="ok")
        self.app._select_region(item.id)
        self.app.redraw_roi()
        self.app._roi_changed((15, 25, 105, 125))
        self.assertEqual(item.roi, (15, 25, 105, 125))
        self.assertIsNone(item.result)
        self.assertEqual(second.result.code, "KEEP")
        self.app.clear_roi()
        self.assertNotIn(item.id, self.app.items)
        self.app.clear_roi()
        self.assertIsNone(second.roi)
        with patch.object(self.app.session, "start") as start:
            self.app.start_all()
            self.assertIsNone(start.call_args.args[0][0].roi)
        self.app._handle_event("done",None,{"cancelled":True,"failed":False})
        self.app.clear_list()
        self.assertEqual(len(self.app.items), 0)

    def test_blurred_datamatrix_rois_use_desktop_deep_recovery(self):
        image_root = Path(__file__).resolve().parents[1] / "Image"
        cases = (("FAIL_2026_09_03_10_40_11.png", (3060, 1240, 3500, 2000)),
                 ("FAIL_2026_09_03_10_43_28.png", (2860, 1210, 3380, 2020)))
        if not all((image_root / name).is_file() for name, _ in cases):
            self.skipTest("Real blurred-image fixtures are not installed")
        temporary_root=Path(self.temporary.name)
        for name,_ in cases:
            shutil.copyfile(image_root/name,temporary_root/name)
        self.app.load_paths([temporary_root / name for name, _ in cases])
        self.pump_until(lambda: len(self.app.items) == 2 and not self.app._loading)
        for index,(name, roi) in enumerate(cases):
            item = next(item for item in self.app.items.values() if item.path.name == name)
            self.app._select_region(item.id)
            if index==0:
                self.app._roi_changed(roi)
            else:
                self.app._roi_edited(item.id,roi)
        self.app.start_all()
        self.pump_until(lambda: not self.app._busy, seconds=55)
        for item in self.app.items.values():
            self.assertTrue(item.result.ok, item.result.to_dict())
            self.assertEqual(item.result.code, "GH59-16016A+E6716A1131405")
            self.assertTrue(item.result.recovered)
            self.assertTrue(item.result.method.startswith("user_roi:"), item.result.method)
            self.assertEqual(item.result.detections[0].source, 'recovery_box')
            self.assertEqual(len(item.result.detections[0].polygon), 4)
            x0, y0, x1, y1 = item.roi
            self.assertTrue(all(x0 <= x <= x1 and y0 <= y <= y1
                                for x, y in item.result.detections[0].polygon))
        self.assertIn("khôi phục lưới", self.app.detail_processing["text"].lower())
        destination = Path(self.temporary.name) / "blurred_roi.csv"
        self.app.save_results(destination)
        with destination.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertTrue(all(row["mode"] == "maximum" and row["recovered"] == "True" for row in rows))
        self.assertTrue(all(float(row["max_time_s"]) == 40 for row in rows))

    def test_small_metal_photo_full_image_roi_and_auto_csv(self):
        source = Path(__file__).parent / 'fixtures/dpm_small_metal.png'
        path = Path(self.temporary.name) / 'metal.png'
        shutil.copyfile(source, path)
        self.app.load_paths([path])
        self.pump_until(lambda: len(self.app.items) == 1 and not self.app._loading)
        for roi in (None, (0, 0, 95, 126)):
            if roi is not None:
                self.app._roi_changed(roi)
            self.app.start_all()
            self.pump_until(lambda: not self.app._busy and self.app._save_future is not None
                            and self.app._save_future.done())
            item = next(iter(self.app.items.values()))
            self.assertEqual(item.result.code, 'CVSKO4200297400', item.result.to_dict())
            self.assertTrue(item.result.method.startswith('compact_dpm:'))
            self.assertIn('Khử nền', self.app.detail_processing['text'])
        files = list((path.parent / '_CodeReader').glob('ket_qua_*.csv'))
        self.assertGreaterEqual(len(files), 2)
        for csv_path in files:
            with csv_path.open(encoding='utf-8-sig', newline='') as stream:
                row = next(csv.DictReader(stream))
                self.assertEqual(row['code'], 'CVSKO4200297400')
                self.assertEqual(row['processing'], 'Khử nền + chỉnh tỷ lệ ảnh')

    def test_exact_textured_qr_sub_roi_through_desktop(self):
        source = Path(__file__).resolve().parents[1] / 'Test QR SUB/Image_20261222095503091.jpg'
        if not source.is_file():
            self.skipTest('Original camera photo is not installed')
        path = Path(self.temporary.name) / source.name
        shutil.copyfile(source, path)
        self.app.load_paths([path])
        self.pump_until(lambda: len(self.app.items) == 1 and self.app.viewer.image is not None)
        self.app._roi_changed((1194, 1667, 1474, 2087))
        self.app.start_all()
        self.pump_until(lambda: not self.app._busy and self.app._save_future is not None
                        and self.app._save_future.done())
        item = next(iter(self.app.items.values()))
        self.assertEqual(item.result.code, 'CVSKO4200297400', item.result.to_dict())
        self.assertEqual(len(self.app.viewer.canvas.find_withtag('code_outline')), 1)
        csv_path = next((path.parent / '_CodeReader').glob('ket_qua_*.csv'))
        with csv_path.open(encoding='utf-8-sig', newline='') as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row['code'], 'CVSKO4200297400')
        self.assertEqual(row['roi'], '1194,1667,1474,2087')
        self.assertIn('clahe1.5:area', row['method'])

    def test_no_roi_reads_full_image_and_automatically_saves_csv(self):
        root = Path(self.temporary.name)
        make_image(root / "gui.png")
        self.app.load_paths([root])
        self.pump_until(lambda: len(self.app.items) == 1 and not self.app._loading)
        self.app.start_all()
        self.pump_until(lambda:not self.app._busy and self.app._save_future is not None and self.app._save_future.done())
        item=next(iter(self.app.items.values()))
        self.assertTrue(item.result.ok,item.result.to_dict())
        self.assertEqual(item.result.code,"GUI-000123")
        csv_path=next(iter(self.app.output_paths.values()))
        self.assertTrue(csv_path.is_file())
        with csv_path.open(encoding="utf-8-sig",newline="") as stream:
            self.assertEqual(next(csv.DictReader(stream))["scope"],"full_image")

    def test_multiple_rois_decode_independently_and_export_coordinates(self):
        root = Path(self.temporary.name)
        image = np.full((400, 1100), 255, np.uint8)
        # The third code is outside both user-drawn ROIs and must never be returned.
        for index, text in enumerate(("000123", "ROI-TWO", "OUTSIDE")):
            path = root / f"patch{index}.png"
            make_image(path, text)
            patch_image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            h, w = patch_image.shape
            image[70:70 + h, index * 350 + 30:index * 350 + 30 + w] = patch_image
        image_path = root / "many.png"
        cv2.imencode(".png", image)[1].tofile(image_path)
        self.app.load_paths([image_path])
        self.pump_until(lambda: len(self.app.items) == 1 and not self.app._loading)
        self.app._roi_changed((10, 50, 330, 350))
        first = self.app.items[self.app._selected_id]
        self.app._roi_changed((360, 50, 680, 350))
        second = self.app.items[self.app._selected_id]
        self.assertEqual((first.roi_number, second.roi_number), (1, 2))
        self.app.start_all()
        self.pump_until(lambda: not self.app._busy)
        self.assertEqual(first.result.code, "000123", first.result.to_dict())
        self.assertEqual(second.result.code, "ROI-TWO", second.result.to_dict())
        self.assertEqual(self.app._processed, 2)
        self.app._select_region(second.id)
        self.app.copy_code()
        self.assertEqual(self.root.clipboard_get(), "ROI-TWO")
        destination = root / "roi_results.csv"
        self.app.save_results(destination)
        with destination.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertEqual([row["roi_id"] for row in rows], ["1", "2"])
        self.assertEqual(rows[0]["roi"], "10,50,330,350")
        self.assertEqual(rows[1]["code"], "ROI-TWO")
        self.assertEqual(rows[0]["mode"], "maximum")
        self.assertEqual(float(rows[0]["max_time_s"]), 40)
        self.assertEqual(rows[0]["recovered"], "False")
        self.assertEqual(rows[0]["processing"], "Đọc trực tiếp")
        self.assertIn("2 ROI", self.app.summary_var.get())

    def test_shared_roi_applies_to_folder_and_locks_edits_during_decode(self):
        root = Path(self.temporary.name)
        for name in ("one.png", "two.png"):
            make_image(root / name)
        self.app.load_paths([root])
        self.pump_until(lambda: len(self.app.items) == 2 and not self.app._loading)
        self.app._roi_changed((0, 0, 180, 180))
        item = self.app.items[self.app._selected_id]
        with patch.object(self.app.session, "start") as start:
            self.app.start_all()
            tasks = start.call_args.args[0]
            self.assertEqual(len(tasks), 2)
            self.assertTrue(all(task.roi==item.roi for task in tasks))
            self.assertEqual(tasks[0].roi, item.roi)
            self.app._roi_changed((20, 20, 100, 100))
            self.app.clear_roi()
            self.assertEqual(item.roi, (0, 0, 180, 180))
            self.assertEqual(len(self.app.items), 2)
        self.app._handle_event("done", None, {"cancelled": True, "failed": False})

    def test_roi_drag_maps_zoomed_scrolled_canvas_to_original_pixels(self):
        from types import SimpleNamespace
        image = Image.new("RGB", (300, 200), "white")
        self.app.viewer.set_image(image, (3000, 2000))
        viewer = self.app.viewer
        viewer.scale = 0.5
        viewer.offset = (15, 20)
        viewer.canvas.configure(scrollregion=(0, 0, 2000, 1500))
        viewer.canvas.xview_moveto(0.1)
        viewer.canvas.yview_moveto(0.1)
        def event(x, y):
            return SimpleNamespace(x=15 + x * viewer.scale - viewer.canvas.canvasx(0),
                                   y=20 + y * viewer.scale - viewer.canvas.canvasy(0))
        with patch.object(viewer, "on_roi") as on_roi:
            viewer._begin_roi(event(800, 600))
            viewer._move_roi(event(200, 100))
            viewer._end_roi(event(200, 100))
            on_roi.assert_called_once_with((200, 100, 800, 600))

    def test_detection_overlays_keep_all_rois_and_follow_zoom(self):
        from modern_reader.models import Detection
        folder = Path(self.temporary.name)
        make_image(folder / 'regions.png')
        self.app.load_paths([folder])
        self.pump_until(lambda: len(self.app.items) == 1 and self.app.viewer.image is not None)
        self.app._roi_changed((0, 0, 70, 100))
        self.app._roi_changed((75, 0, 150, 100))
        items = list(self.app.items.values())
        for index, item in enumerate(items):
            x = 10 + index * 80
            item.result = DecodeResult(code='SAME', ok=True, status='ok',
                detections=(Detection('SAME', 'QRCode', ((x, 15), (x+40, 15), (x+40, 65), (x, 65))),))
        for item in items:
            self.app._select_region(item.id)
            self.app._sync_viewer()
            self.assertEqual(len(self.app.viewer.canvas.find_withtag('code_outline')), 2)
        viewer = self.app.viewer
        viewer.zoom_by(2)
        outlines = viewer.canvas.find_withtag('code_outline')
        expected = [value for x, y in items[0].result.detections[0].polygon
                    for value in (viewer.offset[0] + x*viewer.scale, viewer.offset[1] + y*viewer.scale)]
        np.testing.assert_allclose(viewer.canvas.coords(outlines[0]), expected)
        items[1].result.ok = False
        self.app._sync_viewer()
        self.assertEqual(len(viewer.canvas.find_withtag('code_outline')), 1)
        self.app._roi_edited(items[0].id, (1, 1, 71, 101))
        self.assertEqual(len(viewer.canvas.find_withtag('code_outline')), 0)

    def test_roi_moves_for_one_image_and_survives_folder_reopen(self):
        folder=Path(self.temporary.name)
        for name in ('a.png','b.png'):make_image(folder/name)
        self.app.load_paths([folder])
        self.pump_until(lambda:len(self.app.items)==2 and not self.app._loading)
        self.app._roi_changed((10,20,110,120))
        original=self.app.items[self.app._selected_id]
        self.app.navigate_image(1)
        shifted=self.app.items[self.app._selected_id]
        self.assertEqual(shifted.roi,original.roi)
        self.app._roi_edited(shifted.id,(30,40,130,140))
        self.assertEqual(original.roi,(10,20,110,120))
        self.app.clear_list();self.app.load_paths([folder])
        self.pump_until(lambda:len(self.app.items)==2 and not self.app._loading)
        loaded={item.path.name:item.roi for item in self.app.items.values()}
        self.assertEqual(loaded[original.path.name],(10,20,110,120))
        self.assertEqual(loaded[shifted.path.name],(30,40,130,140))

    def test_canvas_can_move_and_resize_existing_roi(self):
        from types import SimpleNamespace
        viewer=self.app.viewer
        viewer.set_image(Image.new('RGB',(300,200),'white'),(3000,2000),[('x','ROI 1',(200,100,800,600),'pending')],'x')
        viewer.scale=.5;viewer.offset=(15,20)
        def event(x,y):
            return SimpleNamespace(x=15+x*.5-viewer.canvas.canvasx(0),y=20+y*.5-viewer.canvas.canvasy(0))
        with patch.object(viewer,'on_edit') as edited,patch.object(viewer,'on_select'):
            viewer._begin_roi(event(400,300));viewer._move_roi(event(600,450));viewer._end_roi(event(600,450))
            edited.assert_called_once_with('x',(400,250,1000,750))
        with patch.object(viewer,'on_edit') as edited,patch.object(viewer,'on_select'):
            viewer._begin_roi(event(800,600));viewer._move_roi(event(1000,800));viewer._end_roi(event(1000,800))
            edited.assert_called_once_with('x',(200,100,1000,800))

    def test_screen_capture_action_reads_captured_image(self):
        folder=Path(self.temporary.name)
        make_image(folder/'screen_fixture.png','SCREEN-0007')
        with Image.open(folder/'screen_fixture.png') as source:screen=source.convert('RGB').copy()
        with patch('PIL.ImageGrab.grab',return_value=screen),patch('modern_reader.desktop.application_data',return_value=folder):
            self.app._finish_capture()
        self.pump_until(lambda:any(item.result is not None for item in self.app.items.values()) and not self.app._busy)
        item=next(iter(self.app.items.values()))
        self.assertEqual(item.result.code,'SCREEN-0007')
        self.assertIsNone(item.roi)

    def test_new_folder_replaces_images_results_rois_filters_and_progress(self):
        folder = Path(self.temporary.name)
        first, second = folder / 'first', folder / 'second'
        first.mkdir(); second.mkdir()
        make_image(first / 'old.png', 'OLD-001')
        make_image(second / 'new.png', 'NEW-002')
        self.app.load_paths([first])
        self.pump_until(lambda: not self.app._loading and self.app.viewer.image is not None)
        self.app._roi_changed((10, 20, 110, 120))
        old = self.app.items[self.app._selected_id]
        old.result = DecodeResult(code='OLD-001', ok=True, status='ok')
        self.app._batch_ids = {old.id}
        self.app._processed = 1
        self.app.search_var.set('old')
        old_token, old_id = self.app._preview_token, old.id
        self.app.load_paths([second])
        self.pump_until(lambda: not self.app._loading and self.app.viewer.image is not None)
        self.assertEqual({item.path for item in self.app.items.values()}, {second / 'new.png'})
        self.assertEqual(set(self.app.folder_rois), {second})
        self.assertTrue(all(item.roi is None and item.result is None for item in self.app.items.values()))
        self.assertEqual(self.app.search_var.get(), '')
        self.assertEqual(self.app.progress_var.get(), '0 / 0')
        self.assertEqual(self.app._batch_ids, set())
        self.assertEqual(self.app._processed, 0)
        self.assertEqual(self.app.output_paths, {})
        self.assertEqual(self.app.source_var.get(), str(second))
        # An old background preview or CSV callback cannot revive the old folder.
        current = self.app.viewer.image
        self.app._handle_event('preview', (old_id, old_token), (Image.new('RGB', (8, 8)), (8, 8)))
        self.assertIs(self.app.viewer.image, current)
        status = self.app.status_var.get()
        self.app._handle_event('saved', self.app._list_generation-1, {'paths': ['old.csv']})
        self.assertEqual(self.app.status_var.get(), status)
        self.assertTrue((first / 'old.png').is_file())
        self.assertTrue((first / '_CodeReader/roi.json').is_file())

    def test_open_empty_folder_clears_previous_preview_and_selection(self):
        folder = Path(self.temporary.name)
        empty = folder / 'empty'
        empty.mkdir()
        make_image(folder / 'old.png')
        self.app.load_paths([folder / 'old.png'])
        self.pump_until(lambda: not self.app._loading and self.app.viewer.image is not None)
        self.app.load_paths([empty])
        self.pump_until(lambda: not self.app._loading)
        self.assertEqual(self.app.items, {})
        self.assertEqual(self.app.tree.get_children(), ())
        self.assertIsNone(self.app.viewer.image)
        self.assertIsNone(self.app._selected_id)
        self.assertEqual(str(self.app.start_button['state']), 'disabled')

    def test_adding_individual_files_keeps_existing_images(self):
        folder = Path(self.temporary.name)
        for name in ('a.png', 'b.png'):
            make_image(folder / name)
        self.app.load_paths([folder / 'a.png'])
        self.pump_until(lambda: not self.app._loading)
        self.app.load_paths([folder / 'b.png'])
        self.pump_until(lambda: not self.app._loading)
        self.assertEqual({item.path.name for item in self.app.items.values()}, {'a.png', 'b.png'})

    def test_cancel_folder_dialog_keeps_existing_workspace(self):
        folder = Path(self.temporary.name)
        make_image(folder / 'keep.png')
        self.app.load_paths([folder])
        self.pump_until(lambda: not self.app._loading and self.app.viewer.image is not None)
        selected, image = self.app._selected_id, self.app.viewer.image
        with patch('modern_reader.desktop.filedialog.askdirectory', return_value=''):
            self.app.choose_folder()
        self.assertEqual(self.app._selected_id, selected)
        self.assertIs(self.app.viewer.image, image)
        self.assertEqual(len(self.app.items), 1)

    def roi_viewer(self):
        from types import SimpleNamespace
        viewer = self.app.viewer
        viewer.set_image(Image.new('RGB', (300, 200)), (3000, 2000),
                         [('x', 'ROI 1', (200, 100, 800, 600), 'pending')], 'x')
        viewer.scale, viewer.offset = .5, (15, 20)
        def event(x, y, state=0):
            return SimpleNamespace(x=15+x*.5-viewer.canvas.canvasx(0),
                                   y=20+y*.5-viewer.canvas.canvasy(0), state=state)
        return viewer, event

    def test_all_eight_roi_handles_resize_and_clamp_to_minimum(self):
        for handle, point, end, expected in (
            ('nw', (200, 100), (180, 80), (180, 80, 800, 600)),
            ('n', (500, 100), (520, 80), (200, 80, 800, 600)),
            ('ne', (800, 100), (820, 80), (200, 80, 820, 600)),
            ('e', (800, 350), (820, 370), (200, 100, 820, 600)),
            ('se', (800, 600), (820, 620), (200, 100, 820, 620)),
            ('s', (500, 600), (520, 620), (200, 100, 800, 620)),
            ('sw', (200, 600), (180, 620), (180, 100, 800, 620)),
            ('w', (200, 350), (180, 370), (180, 100, 800, 600)),
            ('w_clamped', (200, 350), (1200, 350), (792, 100, 800, 600)),
        ):
            with self.subTest(handle=handle):
                viewer, event = self.roi_viewer()
                self.assertEqual(len(viewer.canvas.find_withtag('roi_handle')), 8)
                with patch.object(viewer, 'on_select'), patch.object(viewer, 'on_edit') as edited:
                    viewer._begin_roi(event(*point))
                    viewer._move_roi(event(*end))
                    viewer._end_roi(event(*end))
                    edited.assert_called_once_with('x', expected)

    def test_roi_click_jitter_and_escape_never_commit_a_change(self):
        viewer, event = self.roi_viewer()
        with patch.object(viewer, 'on_roi') as added, patch.object(viewer, 'on_edit') as edited, patch.object(viewer, 'on_select'):
            viewer._begin_roi(event(400, 300))
            viewer._end_roi(event(402, 302))
            edited.assert_not_called()
            viewer._begin_roi(event(400, 300))
            viewer._move_roi(event(500, 400))
            viewer._escape()
            viewer._end_roi(event(500, 400))
            edited.assert_not_called()
            added.assert_not_called()
        self.assertIsNone(viewer.roi)
        self.assertIsNone(viewer._escape())  # Idle Escape can still stop the app's decode session.

    def test_pan_tool_never_changes_rois_and_draw_can_overlap(self):
        viewer, event = self.roi_viewer()
        with patch.object(viewer, 'on_roi') as added, patch.object(viewer, 'on_edit') as edited:
            viewer.set_tool('pan')
            viewer._begin_roi(event(400, 300))
            viewer._move_roi(event(500, 400))
            viewer._end_roi(event(500, 400))
            added.assert_not_called()
            edited.assert_not_called()
            viewer.set_tool('draw')
            viewer._begin_roi(event(400, 300))
            viewer._move_roi(event(500, 400))
            viewer._end_roi(event(500, 400))
            added.assert_called_once_with((400, 300, 500, 400))
            edited.assert_not_called()

    def test_keyboard_nudge_moves_by_one_or_ten_pixels_and_locks_during_decode(self):
        viewer, event = self.roi_viewer()
        with patch.object(viewer, 'on_edit') as edited:
            viewer._nudge(event(0, 0), 1, 0)
            edited.assert_called_once_with('x', (201, 100, 801, 600))
            edited.reset_mock()
            viewer._nudge(event(0, 0, state=1), 0, -1)
            edited.assert_called_once_with('x', (200, 90, 800, 590))
            edited.reset_mock()
            viewer.editable = False
            viewer._nudge(event(0, 0), 1, 0)
            viewer._begin_roi(event(400, 300))
            viewer._end_roi(event(500, 400))
            edited.assert_not_called()


if __name__ == "__main__":
    unittest.main()
