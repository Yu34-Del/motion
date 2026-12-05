"""临时脚本：带真实输入源跑几帧后截图，用于评审「运行中」的界面效果。非交付物。"""
import ctypes
import sys
import time
from pathlib import Path

# 与 ui_preview.py 一致：按物理像素渲染，避免 150% 缩放下截图错位
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import ImageGrab

import src.gui as gui


def shoot(out: str, source: str, frames: int, seconds: float) -> None:
    w = gui.MainWindow(self_test_seconds=0, silent=True,
                       auto_source=source, auto_frames=frames)
    w.update_idletasks()
    w.update()
    w.deiconify()
    w.lift()
    w.attributes("-topmost", True)
    try:
        w._self_test_bootstrap()
    except Exception as exc:  # noqa: BLE001
        print("bootstrap failed:", exc)
    deadline = time.time() + seconds
    while time.time() < deadline:
        w.update()
        time.sleep(0.05)
    x, y = w.winfo_rootx(), w.winfo_rooty()
    ww, wh = w.winfo_width(), w.winfo_height()
    img = ImageGrab.grab(bbox=(x, y, x + ww, y + wh), all_screens=True)
    img.save(out)
    print("saved", out, img.size)
    w.attributes("-topmost", False)
    w.destroy()


if __name__ == "__main__":
    shoot(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 30,
          float(sys.argv[4]) if len(sys.argv) > 4 else 8.0)