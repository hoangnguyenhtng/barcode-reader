from __future__ import annotations

import os
if __name__ == "__main__":
    for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_name] = "1"


def main():
    import argparse
    import multiprocessing
    from pathlib import Path
    import tkinter as tk
    from tkinter import messagebox
    import traceback

    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description="CodeReader Studio desktop interface")
    parser.add_argument("--open", nargs="*", type=Path, default=[], help="Image files or folders to preload")
    parser.add_argument("--self-test", type=Path, help="Run portable-build checks and save a JSON report")
    parser.add_argument("--check-image", type=Path, help="Additionally verify recovery on an image with --self-test")
    parser.add_argument('--check-roi', nargs=4, type=int, metavar=('X0', 'Y0', 'X1', 'Y1'),
                        help='Restrict --check-image to original image pixel coordinates')
    args = parser.parse_args()
    if args.self_test:
        from modern_reader.selftest import run_self_test
        return run_self_test(args.self_test,args.check_image,args.check_roi)
    from modern_reader.desktop import CodeReaderApp
    root = tk.Tk()

    def report_error(error_type, error, trace):
        from modern_reader.folder_session import application_data
        log = application_data()/"logs"/"desktop_error.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as stream:
            traceback.print_exception(error_type, error, trace, file=stream)
        messagebox.showerror("Giao diện gặp lỗi", f"{error}\n\nChi tiết: {log}", parent=root)

    root.report_callback_exception = report_error
    app = CodeReaderApp(root)
    if os.name == "nt":
        root.state("zoomed")
    if args.open:
        root.after(100, lambda: app.load_paths(args.open))
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
