"""临时脚本：启动 GUI 并截图窗口自身，用于 UI 评审（不改动项目业务代码）。"""
import ctypes
import sys
import time
from pathlib import Path

# 让窗口按物理像素渲染并让截图坐标一致（否则 150% 缩放下截图会错位/裁切）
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


def shoot(out: str) -> None:
    w = gui.MainWindow(self_test_seconds=0, silent=True)
    w.update_idletasks()
    w.update()
    w.deiconify()
    w.lift()
    w.attributes("-topmost", True)
    for _ in range(10):
        w.update()
        time.sleep(0.32)

    x, y = w.winfo_rootx(), w.winfo_rooty()
    ww, wh = w.winfo_width(), w.winfo_height()
    img = ImageGrab.grab(bbox=(x, y, x + ww, y + wh), all_screens=True)
    img.save(out)
    print("saved", out, img.size)
    w.attributes("-topmost", False)
    w.destroy()


if __name__ == "__main__":
    shoot(sys.argv[1] if len(sys.argv) > 1 else "ui_shot.png")