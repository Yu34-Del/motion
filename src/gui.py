"""图形界面模块（tkinter）。

设计原则：
1) 界面只负责「选参数 + 显示结果」，识别逻辑全部复用 src.pipeline.TrafficPipeline，
   命令行入口 main.py 的用法与行为完全不受影响；
2) 仅使用标准库 tkinter 与项目已有依赖（pillow / opencv / numpy），不引入 PyQt 等额外依赖；
3) 识别在后台线程中运行，界面线程只通过队列取数据，保证窗口不卡死；
4) 摄像头不可用、视频打不开、参数非法等情况都在界面内提示，不让程序崩溃。

启动方式：
    python -m src.gui              # 图形界面
    python src/gui.py              # 等价的脚本方式
    python -m src.gui --self-test 6  # 自检：建窗后 6 秒自动退出（用于无人值守验证）
"""

from __future__ import annotations

import argparse
import logging
import os
import queue
import sys
import threading
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# 项目根目录：src 的上一级
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# pythonw.exe 启动时 sys.stdout / sys.stderr 可能为 None，重定向到日志文件，
# 否则 print() 与 logging.StreamHandler 会抛异常。
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
_console_log: Optional[Any] = None
if sys.stdout is None or sys.stderr is None:
    _console_log = open(LOG_DIR / "gui_console.log", "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _console_log
    if sys.stderr is None:
        sys.stderr = _console_log

import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from src.config import CLASS_NAME_CN, AppConfig, ROIRegionConfig, load_config
from src.roi_editor import RoiEditor
from src.theme import COLORS, FONTS, LAYOUT, RADIUS, SPACING

try:  # 拥挤度等级常量（缺失时降级为中性显示，不影响其它功能）
    from src.traffic_state import LEVEL_CN as TRAFFIC_LEVEL_CN
    from src.traffic_state import LEVEL_COLOR_HEX as TRAFFIC_LEVEL_COLOR
except Exception:  # pragma: no cover - 仅在模块异常时触发
    TRAFFIC_LEVEL_CN = {}
    TRAFFIC_LEVEL_COLOR = {}

LOGGER = logging.getLogger("traffic.gui")

# 支持的视频文件后缀（与 pipeline.VIDEO_SUFFIXES 保持一致）
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".m4v", ".mpg", ".mpeg", ".ts"}

VIDEO_FILETYPES = [
    ("视频文件", "*.mp4 *.avi *.mov *.mkv *.flv *.wmv *.m4v *.mpg *.mpeg *.ts"),
    ("所有文件", "*.*"),
]

# ---- 配色与字体：统一引用 src.theme 的设计 token（禁止散落硬编码色值） ----
FONT_UI = str(FONTS["family"])
BG = COLORS["window"]
CARD_BG = COLORS["card"]
CARD_ALT = COLORS["card_alt"]
CARD_ALT_2 = COLORS["card_alt_2"]
BORDER = COLORS["border"]
LINE_CARD = COLORS["line_card"]
LINE_INNER = COLORS["line_inner"]
STAGE_BG = COLORS["stage"]
TEXT_DARK = COLORS["text"]
TEXT_MUTED = COLORS["text_muted"]
ACCENT = COLORS["accent"]
ACCENT_HOVER = COLORS["accent_hover"]
ACCENT_ACTIVE = COLORS["accent_active"]
ON_ACCENT = COLORS["on_accent"]
OK_GREEN = COLORS["success"]
WARN_RED = COLORS["danger"]
WARN_YELLOW = COLORS["warning"]
DISABLED_BG = COLORS["disabled_bg"]
DISABLED_FG = COLORS["disabled_text"]

APP_TITLE = "YOLOv8 交通流智能监控"
APP_SUBTITLE = "实时人流 · 车流 · 拥挤度分析"


DEVICE_CHOICES: List[Tuple[str, str]] = [
    ("自动选择", ""),
    ("CPU", "cpu"),
    ("GPU0", "0"),
]

# 告警类型 -> 中文说明（未知类型原样显示）
ALERT_LABEL = {
    "person_over_threshold": "行人超阈值",
    "vehicle_over_threshold": "车辆超阈值",
    "total_over_threshold": "总数超阈值",
    "congestion_level": "拥挤度告警",
}


def setup_logging() -> None:
    """日志同时写入 logs/gui.log，便于界面异常后排查。"""
    # 只挂在 traffic 根日志器上，子日志器通过 propagate 复用同一 handler
    root = logging.getLogger("traffic")
    root.setLevel(logging.INFO)
    LOGGER.setLevel(logging.INFO)
    if root.handlers:
        return
    handler = logging.FileHandler(LOG_DIR / "gui.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
    root.addHandler(handler)


def format_seconds(seconds: float) -> str:
    """把秒数格式化为 mm:ss。"""
    total = int(max(seconds, 0))
    return f"{total // 60:02d}:{total % 60:02d}"


def read_total_frames(path: str) -> int:
    """读取视频总帧数（失败时返回 0，仅用于进度显示）。"""
    try:
        import cv2

        capture = cv2.VideoCapture(path)
        if not capture.isOpened():
            return 0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        capture.release()
        return max(total, 0)
    except Exception:
        LOGGER.warning("读取视频帧数失败: %s", path, exc_info=True)
        return 0


# ---------------------------------------------------------------------- #
# 自绘控件（深色面板：圆角按钮 / 复选框 / 指标卡 / 胶囊标签 / 卡片容器）
# ---------------------------------------------------------------------- #
def _round_rect(canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float,
                radius: float, **kwargs: Any) -> int:
    """在 Canvas 上画圆角矩形（平滑多边形近似），返回 item id。"""
    r = max(0.0, min(float(radius), (x2 - x1) / 2.0, (y2 - y1) / 2.0))
    points = [
        x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
        x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
        x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
    ]
    return canvas.create_polygon(points, smooth=True, splinesteps=16, **kwargs)


def build_card(parent: tk.Misc, title: str = "", subtitle: str = "",
               pad: int = SPACING["md"], bg: Optional[str] = None) -> Tuple[tk.Frame, tk.Frame]:
    """生成「卡片 + 内容区」结构：卡片为深色面板 + 1px 描边，内容区带统一内边距。"""
    surface = bg or CARD_BG
    card = tk.Frame(parent, bg=surface, bd=0, highlightthickness=1,
                    highlightbackground=LINE_CARD, highlightcolor=LINE_CARD)
    if title:
        head = tk.Frame(card, bg=surface)
        head.pack(fill="x", padx=pad, pady=(pad - 2, 0))
        tk.Label(head, text=title, bg=surface, fg=TEXT_DARK, font=FONTS["section"],
                 anchor="w").pack(side="left")
        if subtitle:
            lbl_sub = tk.Label(head, text=subtitle, bg=surface, fg=TEXT_MUTED,
                               font=FONTS["meta"], anchor="w", justify="left")
            lbl_sub.pack(side="left", fill="x", expand=True,
                         padx=(SPACING["sm"], 0), pady=(2, 0))

            def _sync_wrap(event, widget=lbl_sub):
                target = max(int(event.width) - 2, 80)
                if abs(int(widget.cget("wraplength")) - target) > 4:
                    widget.configure(wraplength=target)

            lbl_sub.bind("<Configure>", _sync_wrap, add="+")
    body = tk.Frame(card, bg=surface)
    body.pack(fill="both", expand=True, padx=pad,
              pady=((SPACING["sm"], pad) if title else pad))
    return card, body


class RoundButton(tk.Canvas):
    """自绘圆角按钮，对外接口与 ttk.Button 兼容（configure(text / state / command)）。

    kind: primary（强调色实心 + 深色字）/ secondary（描边）/ ghost（透明）。
    统一支持 hover 变亮、按下变深、禁用灰化与手型光标。
    """

    def __init__(self, master: tk.Misc, text: str = "", command: Optional[Any] = None,
                 kind: str = "secondary", width: int = 120, height: int = 34,
                 bg: Optional[str] = None, hover_color: Optional[str] = None,
                 radius: Optional[float] = None, font: Optional[Any] = None) -> None:
        super().__init__(master, width=width, height=height, bg=bg or CARD_BG,
                         highlightthickness=0, bd=0, takefocus=0)
        self._command = command
        self._kind = kind
        self._text = text
        self._state = "normal"
        self._hover = False
        self._pressed = False
        self._hover_color = hover_color
        self._radius = RADIUS["md"] if radius is None else radius
        self._font = font or FONTS["meta_bold"]
        self._surface = bg or CARD_BG
        self.configure(cursor="hand2")
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Configure>", lambda _e: self._redraw())
        self.after(10, self._redraw)

    # -- 兼容 ttk.Button 的配置接口 ---------------------------------- #
    def configure(self, cnf: Optional[Any] = None, **kwargs: Any) -> Any:
        redraw = False
        if isinstance(cnf, dict):
            kwargs = {**cnf, **kwargs}
        if "text" in kwargs:
            self._text = str(kwargs.pop("text"))
            redraw = True
        if "state" in kwargs:
            self._state = str(kwargs.pop("state"))
            super().configure(cursor="hand2" if self._state == "normal" else "arrow")
            redraw = True
        if "command" in kwargs:
            self._command = kwargs.pop("command")
        surface = kwargs.pop("bg", None)
        if surface is not None:
            self._surface = surface
            super().configure(bg=surface)
            redraw = True
        if kwargs:
            super().configure(**kwargs)
        if redraw:
            self._redraw()
        return None

    config = configure

    def invoke(self) -> None:
        if self._state == "normal" and self._command is not None:
            self._command()

    # -- 绘制 -------------------------------------------------------- #
    def _palette(self) -> Tuple[str, str, str]:
        """返回 (填充色, 文字色, 描边色)。"""
        if self._state != "normal":
            return DISABLED_BG, DISABLED_FG, LINE_CARD
        if self._kind == "primary":
            fill = ACCENT_ACTIVE if self._pressed else (ACCENT_HOVER if self._hover else ACCENT)
            return fill, ON_ACCENT, fill
        if self._kind == "ghost":
            fill, fg = self._surface, TEXT_MUTED
            if self._pressed:
                fill, fg = CARD_ALT, TEXT_DARK
            elif self._hover:
                fill, fg = LINE_INNER, (self._hover_color or TEXT_DARK)
            return fill, fg, fill
        # secondary 次要按钮：1px BORDER 描边 + 主文字色；hover 底色抬到 LINE_INNER，
        # 按下回落到 CARD_ALT，保持描边不闪，避免与主按钮争夺注意力
        fill, fg, outline = CARD_ALT, TEXT_DARK, BORDER
        if self._pressed:
            fill = CARD_ALT
        elif self._hover:
            fill = LINE_INNER
        return fill, fg, outline

    def _redraw(self) -> None:
        self.delete("all")
        width = self.winfo_width()
        if width <= 1:
            try:
                width = int(self.cget("width"))
            except (TypeError, ValueError):
                width = 120
        height = self.winfo_height()
        if height <= 1:
            try:
                height = int(self.cget("height"))
            except (TypeError, ValueError):
                height = 34
        fill, foreground, outline = self._palette()
        _round_rect(self, 0.5, 0.5, width - 0.5, height - 0.5, self._radius,
                    fill=fill, outline=outline or fill, width=1)
        self.create_text(width / 2.0, height / 2.0, text=self._text,
                         fill=foreground, font=self._font)

    # -- 交互 -------------------------------------------------------- #
    def _on_enter(self, _event: Any = None) -> None:
        self._hover = True
        self._redraw()

    def _on_leave(self, _event: Any = None) -> None:
        self._hover = False
        self._pressed = False
        self._redraw()

    def _on_press(self, _event: Any = None) -> None:
        if self._state != "normal":
            return
        self._pressed = True
        self._redraw()

    def _on_release(self, event: Any = None) -> None:
        was_pressed = self._pressed
        self._pressed = False
        self._redraw()
        if not was_pressed or self._state != "normal" or self._command is None:
            return
        try:
            inside = (0 <= int(getattr(event, "x", -1)) <= self.winfo_width()
                      and 0 <= int(getattr(event, "y", -1)) <= self.winfo_height())
        except (TypeError, ValueError):
            inside = False
        if inside:
            self.invoke()


class BrandCheck(tk.Frame):
    """自绘复选框：深色方块 + 强调色勾选块，点击整行切换绑定变量。"""

    def __init__(self, master: tk.Misc, text: str, variable: tk.Variable,
                 bg: Optional[str] = None) -> None:
        surface = bg or CARD_BG
        super().__init__(master, bg=surface)
        self._var = variable
        self._bg = surface
        self._box = tk.Canvas(self, width=18, height=18, bg=surface,
                              highlightthickness=0, bd=0, cursor="hand2")
        self._box.pack(side="left")
        self._label = tk.Label(self, text=text, bg=surface, fg=TEXT_DARK,
                               font=FONTS["body"], anchor="w", cursor="hand2")
        self._label.pack(side="left", padx=(SPACING["sm"], 0))
        for widget in (self, self._box, self._label):
            widget.bind("<Button-1>", self._toggle)
            widget.bind("<Enter>", self._on_enter)
            widget.bind("<Leave>", self._on_leave)
        try:
            variable.trace_add("write", lambda *_args: self._redraw())
        except Exception:  # pragma: no cover - 极老版本 tkinter 无 trace_add
            LOGGER.debug("复选框变量监听注册失败", exc_info=True)
        self._redraw()

    def _toggle(self, _event: Any = None) -> None:
        try:
            self._var.set(not bool(self._var.get()))
        except Exception:
            LOGGER.debug("复选框状态切换失败", exc_info=True)

    def _on_enter(self, _event: Any = None) -> None:
        self._label.configure(fg=ACCENT)

    def _on_leave(self, _event: Any = None) -> None:
        self._label.configure(fg=TEXT_DARK)

    def _redraw(self) -> None:
        checked = bool(self._var.get())
        self._box.delete("all")
        fill = ACCENT if checked else CARD_ALT
        outline = ACCENT if checked else BORDER
        _round_rect(self._box, 1, 1, 17, 17, RADIUS["sm"], fill=fill, outline=outline, width=1)
        if checked:
            self._box.create_line(5, 9, 8, 12, 13, 6, fill=ON_ACCENT, width=2)


class MetricBox(tk.Frame):
    """指标卡：上方小号次文字标签 + 下方大号 bold 数值（可选一行明细）。"""

    def __init__(self, master: tk.Misc, label: str, variable: tk.Variable,
                 accent: Optional[str] = None, bg: Optional[str] = None) -> None:
        surface = bg or CARD_ALT
        super().__init__(master, bg=surface, bd=0, highlightthickness=1,
                         highlightbackground=LINE_INNER, highlightcolor=LINE_INNER)
        self._bg = surface
        self._detail: Optional[tk.Label] = None
        lbl_text = tk.Label(self, text=label, bg=surface, fg=TEXT_MUTED, font=FONTS["meta"],
                            anchor="w", justify="left")
        lbl_text.pack(fill="x", padx=SPACING["sm"], pady=(SPACING["xs"] + 2, 0))
        # 栏宽收窄时标签自动换行，避免「旅行时间指数 TTI」等长文案被裁掉
        lbl_text.bind("<Configure>", self._sync_wrap, add="+")
        tk.Label(self, textvariable=variable, bg=surface, fg=accent or TEXT_DARK,
                 font=FONTS["metric"], anchor="w").pack(fill="x", padx=SPACING["sm"])

    @staticmethod
    def _sync_wrap(event: Any) -> None:
        target = max(int(event.width) - 2, 40)
        widget = event.widget
        if abs(int(widget.cget("wraplength")) - target) > 4:
            widget.configure(wraplength=target)

    def add_detail(self, variable: tk.Variable) -> "MetricBox":
        self._detail = tk.Label(self, textvariable=variable, bg=self._bg, fg=TEXT_MUTED,
                                font=FONTS["meta"], anchor="w")
        self._detail.pack(fill="x", padx=SPACING["sm"], pady=(0, SPACING["xs"] + 2))
        return self


class Pill(tk.Canvas):
    """圆角胶囊标签：等级配色底 + 浅色文字，宽度随文字自适应。"""

    def __init__(self, master: tk.Misc, height: int = 30, bg: Optional[str] = None,
                 font: Optional[Any] = None, pad: Tuple[int, int] = (SPACING["md"], SPACING["sm"]),
                 fill: Optional[str] = None, fg: Optional[str] = None) -> None:
        surface = bg or CARD_BG
        super().__init__(master, width=60, height=height, bg=surface,
                         highlightthickness=0, bd=0, takefocus=0)
        self._surface = surface
        self._height = height
        self._text = ""
        self._fill = fill or CARD_ALT
        self._fg = fg or TEXT_DARK
        self._font = font or FONTS["meta_bold"]
        self._pad = pad
        self.bind("<Configure>", lambda _e: self._redraw())

    def set(self, text: str, fill: Optional[str] = None, fg: Optional[str] = None) -> None:
        self._text = str(text)
        if fill:
            self._fill = fill
        if fg:
            self._fg = fg
        self._resize()
        self._redraw()

    def _measure(self) -> int:
        try:
            return tkfont.Font(font=self._font).measure(self._text)
        except Exception:  # pragma: no cover
            return len(self._text) * 10

    def _resize(self) -> None:
        try:
            self.configure(width=max(self._measure() + 2 * int(self._pad[0]), 44),
                           height=self._height)
        except tk.TclError:
            pass

    def _redraw(self) -> None:
        self.delete("all")
        width = self.winfo_width()
        if width <= 1:
            try:
                width = int(self.cget("width"))
            except (TypeError, ValueError):
                width = 60
        height = self.winfo_height()
        if height <= 1:
            height = self._height
        _round_rect(self, 0.5, 0.5, width - 0.5, height - 0.5, RADIUS["pill"],
                    fill=self._fill, outline=self._fill)
        self.create_text(width / 2.0, height / 2.0, text=self._text,
                         fill=self._fg, font=self._font)


# ---------------------------------------------------------------------- #
# 画面显示面板
# ---------------------------------------------------------------------- #
class VideoPanel(tk.Frame):
    """带标题的画面显示区：占位提示 + 自适应缩放的图像显示。"""

    def __init__(self, master: tk.Misc, title: str, placeholder: str, **kwargs: Any) -> None:
        super().__init__(master, bg=CARD_BG, bd=0, highlightthickness=1,
                         highlightbackground=LINE_CARD, highlightcolor=LINE_CARD, **kwargs)
        self._placeholder = placeholder
        self._frame = None  # type: Optional[np.ndarray]
        self._photo: Optional[ImageTk.PhotoImage] = None
        # 外部渲染接管（ROI 绘制模式下由编辑器负责贴图，避免被 _render 覆盖）
        self._external_renderer: Optional[Callable[[], None]] = None

        header = tk.Frame(self, bg=CARD_BG)
        header.pack(fill="x", padx=SPACING["md"], pady=(SPACING["sm"], SPACING["sm"]))
        # 标题行与工具条用 grid 同一行排布；卡片过窄时工具条换到第二行
        self._header = header
        header.columnconfigure(0, weight=1)
        self._title_row = tk.Frame(header, bg=CARD_BG)
        self._title_row.grid(row=0, column=0, sticky="w")
        self.toolbar = tk.Frame(header, bg=CARD_BG)
        self.toolbar.grid(row=0, column=1, sticky="e")
        self._title_box = tk.Frame(self._title_row, bg=CARD_BG)
        self._title_box.pack(side="left")
        self._toolbar_inline = True
        tk.Label(self._title_box, text="●", bg=CARD_BG, fg=ACCENT,
                 font=FONTS["meta"]).pack(side="left")
        tk.Label(self._title_box, text=title, anchor="w", bg=CARD_BG, fg=TEXT_MUTED,
                 font=FONTS["meta_bold"]).pack(side="left", padx=(SPACING["xs"] + 2, 0))

        self._image_label = tk.Label(self, text=placeholder, bg=STAGE_BG, fg=TEXT_MUTED,
                                     font=FONTS["meta"], bd=0, anchor="center")
        self._image_label.pack(fill="both", expand=True, padx=SPACING["sm"],
                               pady=(0, SPACING["sm"]))
        self._image_label.bind("<Configure>", self._on_configure)

        # 画面角标（如「识别区域：4 顶点」），以子控件方式浮在画面左下角
        self._badge_var = tk.StringVar(value="")
        self._badge_label = tk.Label(self._image_label, textvariable=self._badge_var,
                                     bg=STAGE_BG, fg=ACCENT, font=FONTS["meta_bold"],
                                     bd=0, padx=SPACING["sm"], pady=2, justify="left")

    # -- 对外接口 ---------------------------------------------------- #
    def set_frame(self, frame: np.ndarray) -> None:
        self._frame = frame
        if self._external_renderer is not None:
            self._external_renderer()
            return
        self._render()

    def reset(self) -> None:
        self._frame = None
        # 先解除控件对 PhotoImage 的引用，再释放对象，避免 TclError: image "pyimageN" doesn't exist
        self._image_label.configure(image="", text=self._placeholder)
        self._photo = None

    @property
    def image_label(self) -> tk.Label:
        """画面控件本体（ROI 绘制时用于绑定鼠标事件）。"""
        return self._image_label

    @property
    def current_frame(self):  # type: () -> Optional[np.ndarray]
        return self._frame

    def set_external_renderer(self, renderer: Optional[Callable[[], None]]) -> None:
        """接管画面渲染（ROI 绘制模式下由 RoiEditor 输出标注图）。"""
        self._external_renderer = renderer
        if renderer is not None:
            # 先解绑控件上的旧图像，再释放引用，避免 TclError: image "pyimageN" doesn't exist
            self._image_label.configure(image="", text="")
            self._photo = None
        elif self._frame is not None:
            self._render()

    def display_image(self, image: "Image.Image") -> None:
        """直接显示一张 PIL 图像（由 ROI 编辑器调用，尺寸已适配控件）。"""
        self._photo = ImageTk.PhotoImage(image)
        self._image_label.configure(image=self._photo, text="")

    def set_badge(self, text: str) -> None:
        """设置画面左下角角标文字，空字符串表示隐藏。"""
        text = (text or "").strip()
        self._badge_var.set(text)
        if text:
            self._badge_label.place(relx=0.012, rely=0.985, anchor="sw")
            self._badge_label.lift()
        else:
            self._badge_label.place_forget()

    # -- 内部 -------------------------------------------------------- #
    def _on_configure(self, _event: Any = None) -> None:
        self._sync_toolbar_row()
        # 占位提示文案随画面宽度换行，避免窄画面时被裁掉
        wrap = max(int(self._image_label.winfo_width()) - SPACING["md"], 80)
        try:
            current = int(float(self._image_label.cget("wraplength") or 0))
        except (TypeError, ValueError):
            current = 0
        if abs(current - wrap) > 6:
            try:
                self._image_label.configure(wraplength=wrap)
            except tk.TclError:
                pass
        if self._external_renderer is not None:
            self._external_renderer()
            return
        if self._frame is not None:
            self._render()

    def _sync_toolbar_row(self) -> None:
        """卡片过窄时把工具条换到标题下一行，避免标题或按钮被压扁。"""
        toolbar = getattr(self, "toolbar", None)
        if toolbar is None:
            return
        avail = int(self.winfo_width()) - SPACING["md"] * 2
        if avail <= 1:
            return
        need = int(toolbar.winfo_reqwidth()) + int(self._title_box.winfo_reqwidth()) + SPACING["sm"]
        if need > avail and self._toolbar_inline:
            toolbar.grid_configure(row=1, column=0, columnspan=2, sticky="w",
                                   pady=(SPACING["xs"], 0))
            self._toolbar_inline = False
        elif need <= avail and not self._toolbar_inline:
            toolbar.grid_configure(row=0, column=1, columnspan=1, sticky="e", pady=0)
            self._toolbar_inline = True

    def _render(self) -> None:
        frame = self._frame
        if frame is None:
            return
        width = max(self._image_label.winfo_width(), 160)
        height = max(self._image_label.winfo_height(), 120)
        try:
            # 先按控件尺寸缩小再做 BGR->RGB：4K 帧下可省掉整帧通道翻转与 PIL 全图缩放
            src_h, src_w = frame.shape[:2]
            ratio = min(width / float(max(src_w, 1)), height / float(max(src_h, 1)), 1.0)
            if ratio < 1.0:
                size = (max(int(src_w * ratio), 1), max(int(src_h * ratio), 1))
                small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            else:
                small = frame
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            self._image_label.configure(image=self._photo, text="")
        except Exception:
            LOGGER.warning("画面渲染失败", exc_info=True)


# ---------------------------------------------------------------------- #
# 主窗口
# ---------------------------------------------------------------------- #
class MainWindow(tk.Tk):
    """人流 / 车流监控统计主窗口。"""

    def __init__(self, self_test_seconds: float = 0.0, silent: bool = False,
                 auto_source: str = "", auto_frames: int = 0, auto_camera: bool = False) -> None:
        super().__init__()
        self.title("TrafficMonitor - YOLOv8 人流车流统计")
        self._apply_window_geometry()
        self.configure(bg=BG)

        self._silent = silent                 # 自检模式：不弹消息框
        self._auto_source = auto_source       # 自检模式：自动装载输入源
        self._auto_frames = auto_frames       # 自检模式：跑到指定帧数自动停止
        self._auto_camera = auto_camera       # 自检模式：自动使用摄像头 0（验证失败提示）
        self._pending_self_test = self_test_seconds
        self._exit_code = 0

        # ---- 运行期状态 ----
        self._config_path = PROJECT_ROOT / "config.yaml"
        self._source_mode = "none"            # none / video / camera
        self._source_value: Optional[str] = None
        self._output_dir = str(PROJECT_ROOT / "output")
        self._run_dir: Optional[str] = None
        self._total_frames = 0

        self._worker: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()  # set 表示暂停
        self._ui_queue: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        self._event_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._latest_lock = threading.Lock()
        self._latest_payload: Optional[Dict[str, Any]] = None
        self._task_started_at = 0.0
        # ---- ROI 识别区域状态 ----
        self._roi_editor: Optional[Any] = None          # RoiEditor（画面交互绘制）
        self._roi_points: List[List[float]] = []        # 当前区域（归一化坐标）
        self._roi_frame: Optional[np.ndarray] = None    # 绘制底图（视频首帧）
        self._roi_dragging = False                      # 是否处于绘制模式
        self._roi_cleared = False                       # 是否显式清空（覆盖配置文件中的区域）
        self._pipeline: Optional[Any] = None            # 运行中的 pipeline（同步 ROI 用）
        self._path_tip: Optional[tk.Toplevel] = None      # 截图路径悬停提示
        self._path_tip_label: Optional[tk.Label] = None
        self._path_tip_text = ""
        # 表格行 iid -> 截图完整路径（表格内只显示文件名，完整路径给悬停浮层与双击使用）
        self._shot_paths: Dict[str, str] = {}
        self._last_level = ""                 # 上一帧拥挤等级（用于识别等级变化）

        # ---- 基础配置（界面默认值取 config.yaml） ----
        self._base_cfg = self._load_base_config()
        self._init_vars()
        self._build_styles()
        self._build_layout()
        self._apply_base_config_to_ui()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._apply_dark_titlebar()
        self.after(60, self._tick)

        if self._pending_self_test > 0:
            self.after(int(self._pending_self_test * 1000), self._finish_self_test)
            self.after(300, self._self_test_bootstrap)

    # ------------------------------------------------------------------ #
    # 初始化辅助
    # ------------------------------------------------------------------ #
    def _load_base_config(self) -> AppConfig:
        try:
            return load_config(str(self._config_path))
        except Exception:
            LOGGER.warning("读取 config.yaml 失败，改用默认配置", exc_info=True)
            try:
                return load_config()
            except Exception:
                LOGGER.error("默认配置同样不可用", exc_info=True)
                return AppConfig()

    def _init_vars(self) -> None:
        self.var_device = tk.StringVar(value=DEVICE_CHOICES[0][0])
        self.var_conf = tk.StringVar(value="0.35")
        self.var_imgsz = tk.StringVar(value="640")
        self.var_person = tk.StringVar(value="10")
        self.var_vehicle = tk.StringVar(value="15")
        self.var_total = tk.StringVar(value="20")
        self.var_save_video = tk.BooleanVar(value=False)
        self.var_save_shots = tk.BooleanVar(value=True)
        self.var_shot_limit = tk.StringVar(value="0")
        self.var_shot_interval = tk.StringVar(value="1")
        self.var_heatmap = tk.BooleanVar(value=True)
        self.var_report = tk.BooleanVar(value=True)
        self.var_source = tk.StringVar(value="尚未选择文件")
        self.var_output = tk.StringVar(value=self._output_dir)
        self.var_status = tk.StringVar(value="就绪。识别结果会自动保存到结果目录下的 run_时间戳 子目录。")
        self.var_person_now = tk.StringVar(value="0")
        self.var_vehicle_now = tk.StringVar(value="0")
        self.var_total_count = tk.StringVar(value="0")
        self.var_fps = tk.StringVar(value="—")
        self.var_elapsed = tk.StringVar(value="00:00")
        self.var_progress = tk.StringVar(value="进度 —")
        self.var_run_state = tk.StringVar(value="等待开始")
        # 识别区域（ROI）状态提示
        self.var_roi_text = tk.StringVar(value="识别区域：整帧")
        # 拥堵判定（traffic_state）实时指标：主位三条分区判据 + 派生指标
        self.var_level = tk.StringVar(value="—")
        self.var_level_detail = tk.StringVar(value="等待首帧计算")
        self.var_r_speed = tk.StringVar(value="—")     # 速度比 R_v
        self.var_r_stop = tk.StringVar(value="—")      # 停驶比例 R_s
        self.var_k = tk.StringVar(value="—")           # 空间密度 k
        self.var_tti = tk.StringVar(value="—")         # 旅行时间指数
        self.var_queue = tk.StringVar(value="—")       # 排队长度
        self.var_flow = tk.StringVar(value="—")        # 吞吐量参考（不参与判定）
        self.var_flow_detail = tk.StringVar(value="人 — · 车 —")
        self.var_occupancy = tk.StringVar(value="—")   # 兼容保留，等同空间密度 k
        self.var_speed = tk.StringVar(value="—")
        self.var_dwell = tk.StringVar(value="—")

    def _build_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        # 下拉框弹出列表只能通过 option 数据库着色
        body_size = FONTS["body"][1] if isinstance(FONTS["body"], tuple) else 10
        for pattern, value in (
            ("*TCombobox*Listbox.background", CARD_ALT),
            ("*TCombobox*Listbox.foreground", TEXT_DARK),
            ("*TCombobox*Listbox.selectBackground", ACCENT),
            ("*TCombobox*Listbox.selectForeground", ON_ACCENT),
            ("*TCombobox*Listbox.font", f"{FONT_UI} {body_size}"),
        ):
            self.option_add(pattern, value)

        # 输入框 / 数值框：统一扁平细边框（1px BORDER + 底色 CARD_ALT），无外凸高亮边，
        # 聚焦时仅描边变强调色，禁用态整体灰化（ttk 无真圆角，用 1px 直边框 + 等高内边距近似 RADIUS["sm"] 的克制观感）
        for entry_style in ("Dark.TEntry", "Dark.TSpinbox"):
            style.configure(entry_style, font=FONTS["body"], fieldbackground=CARD_ALT,
                            background=CARD_ALT, foreground=TEXT_DARK, insertcolor=TEXT_DARK,
                            bordercolor=BORDER, lightcolor=CARD_ALT, darkcolor=CARD_ALT,
                            borderwidth=1, relief="flat", arrowcolor=TEXT_MUTED,
                            padding=(SPACING["sm"], 5))
            style.map(entry_style,
                      bordercolor=[("focus", ACCENT), ("disabled", BORDER)],
                      fieldbackground=[("disabled", DISABLED_BG), ("readonly", CARD_ALT)],
                      foreground=[("disabled", DISABLED_FG), ("readonly", TEXT_DARK)],
                      background=[("disabled", DISABLED_BG)],
                      arrowcolor=[("disabled", DISABLED_FG), ("active", ACCENT)])
        style.configure("Dark.TCombobox", font=FONTS["body"], fieldbackground=CARD_ALT,
                        background=CARD_ALT, foreground=TEXT_DARK, bordercolor=BORDER,
                        lightcolor=CARD_ALT, darkcolor=CARD_ALT, arrowcolor=TEXT_MUTED,
                        borderwidth=1, relief="flat", padding=(SPACING["sm"], 5))
        style.map("Dark.TCombobox",
                  fieldbackground=[("disabled", DISABLED_BG), ("readonly", CARD_ALT)],
                  background=[("readonly", CARD_ALT), ("active", CARD_ALT_2),
                              ("disabled", DISABLED_BG)],
                  foreground=[("disabled", DISABLED_FG), ("readonly", TEXT_DARK)],
                  bordercolor=[("focus", ACCENT), ("disabled", BORDER)],
                  arrowcolor=[("disabled", DISABLED_FG), ("active", ACCENT),
                              ("pressed", ACCENT_ACTIVE)])

        # 进度条
        style.configure("Dark.Horizontal.TProgressbar", thickness=8, troughcolor=CARD_ALT,
                        background=ACCENT, bordercolor=ACCENT, lightcolor=ACCENT,
                        darkcolor=ACCENT)

        # 滚动条：细扁深色（宽 8）
        style.configure("Dark.Vertical.TScrollbar", width=LAYOUT["scrollbar"], arrowsize=0,
                        gripcount=0, background=CARD_ALT, darkcolor=CARD_ALT,
                        lightcolor=CARD_ALT, troughcolor=CARD_BG, bordercolor=CARD_BG,
                        relief="flat")
        style.map("Dark.Vertical.TScrollbar",
                  background=[("active", BORDER), ("pressed", ACCENT_ACTIVE)])

        # 表格：行高 28、无外框、斑马纹由 tag 实现、选中行为强调色
        style.configure("Dark.Treeview", font=FONTS["meta"], rowheight=LAYOUT["row_height"],
                        background=CARD_BG, fieldbackground=CARD_BG, foreground=TEXT_DARK,
                        bordercolor=CARD_BG, lightcolor=CARD_BG, darkcolor=CARD_BG,
                        borderwidth=0, relief="flat")
        style.map("Dark.Treeview",
                  background=[("selected", ACCENT)],
                  foreground=[("selected", ON_ACCENT)])
        style.configure("Dark.Treeview.Heading", font=FONTS["meta_bold"],
                        background=CARD_ALT, foreground=TEXT_MUTED, relief="flat",
                        borderwidth=0, padding=(SPACING["sm"], 6), bordercolor=CARD_ALT,
                        lightcolor=CARD_ALT, darkcolor=CARD_ALT)
        style.map("Dark.Treeview.Heading",
                  background=[("active", CARD_ALT_2)],
                  foreground=[("active", TEXT_DARK)])

        # 兼容旧样式名（少数 ttk 标签继续沿用）
        style.configure("Muted.TLabel", font=FONTS["meta"], background=BG, foreground=TEXT_MUTED)
        style.configure("Status.TLabel", font=FONTS["body"], background=CARD_BG,
                        foreground=TEXT_DARK)
        style.configure("Hint.TLabel", font=FONTS["meta"], background=CARD_BG,
                        foreground=OK_GREEN)

    # ------------------------------------------------------------------ #
    # 界面搭建
    # ------------------------------------------------------------------ #
    def _build_layout(self) -> None:
        self.configure(bg=BG)
        # 左栏与右栏只吃自身宽度（weight=0），中栏 weight=1 独占全部剩余宽度与缩放增量
        self._panel_widths: Tuple[int, int] = (0, 0)
        self._left_wrap_labels: List[tk.Misc] = []
        left_width, right_width = self._resolve_panel_widths()
        self.columnconfigure(0, weight=0, minsize=left_width)
        self.columnconfigure(1, weight=1, minsize=int(LAYOUT["center_min"]))
        self.columnconfigure(2, weight=0, minsize=right_width)
        self.rowconfigure(1, weight=1)

        self._build_header()

        left = self._build_left_panel()
        # 左右栏宽度由自适应栏宽决定：关闭尺寸传播，内部控件不再把栏撑宽
        self._left_container = left
        left.configure(width=left_width)
        left.grid_propagate(False)
        left.grid(row=1, column=0, sticky="nsew",
                  padx=(SPACING["md"], SPACING["sm"] // 2), pady=(SPACING["sm"], SPACING["sm"]))
        center = self._build_center_panel()
        center.grid(row=1, column=1, sticky="nsew",
                    padx=(SPACING["sm"] // 2, SPACING["sm"] // 2), pady=(SPACING["sm"], SPACING["sm"]))
        right = self._build_right_panel()
        self._right_container = right
        right.configure(width=right_width)
        right.grid_propagate(False)
        right.grid(row=1, column=2, sticky="nsew",
                   padx=(SPACING["sm"] // 2, SPACING["md"]), pady=(SPACING["sm"], SPACING["sm"]))

        footer = tk.Frame(self, bg=BG)
        footer.grid(row=2, column=0, columnspan=3, sticky="we",
                    padx=SPACING["md"], pady=(0, SPACING["sm"]))
        # 右侧固定信息先 pack，保证「识别区域：N 顶点」等关键信息始终完整可见
        tk.Label(footer, textvariable=self.var_roi_text, bg=BG, fg=ACCENT,
                 font=FONTS["meta_bold"]).pack(side="right", padx=(SPACING["md"], 0))
        tk.Label(footer, text="YOLOv8 · 视频智能分析", bg=BG, fg=TEXT_MUTED,
                 font=FONTS["meta"]).pack(side="right", padx=(SPACING["md"], 0))
        # 状态文字吃掉剩余宽度，宽度不足时按 wraplength 自动换行，而不是被裁掉
        self.lbl_footer_status = tk.Label(footer, textvariable=self.var_status, bg=BG,
                                          fg=TEXT_MUTED, font=FONTS["meta"], anchor="w",
                                          justify="left")
        self.lbl_footer_status.pack(side="left", fill="x", expand=True)
        # 窗口尺寸变化时重新分配左右栏宽度、左栏文本换行宽度与表格列宽
        self.bind("<Configure>", self._on_root_configure, add="+")
        self.after_idle(self._apply_panel_widths)

    # ------------------------------------------------------------------ #
    # 自适应布局：栏宽 / 文本换行 / 表格列宽全部跟随窗口尺寸（常量集中在 theme.LAYOUT）
    # ------------------------------------------------------------------ #
    def _resolve_panel_widths(self, total: Optional[int] = None) -> Tuple[int, int]:
        """左栏 = clamp(宽 × left_ratio, left_min, left_max)，右栏同理；中栏吃全部剩余宽度。"""
        width = int(total or 0)
        if width <= 1:
            width = int(self.winfo_width())
        if width <= 1:
            width = int(self.winfo_screenwidth() * float(LAYOUT["window_ratio_w"]))
        left = max(int(LAYOUT["left_min"]),
                   min(int(LAYOUT["left_max"]),
                       int(round(width * float(LAYOUT["left_ratio"])))))
        right = max(int(LAYOUT["right_min"]),
                    min(int(LAYOUT["right_max"]),
                        int(round(width * float(LAYOUT["right_ratio"])))))
        return left, right

    def _on_root_configure(self, event: Any) -> None:
        if getattr(event, "widget", None) is not self:
            return
        try:
            width = int(event.width)
        except (TypeError, ValueError):
            return
        self._apply_panel_widths(width)

    def _apply_panel_widths(self, total: Optional[int] = None) -> None:
        widths = self._resolve_panel_widths(total)
        if widths == self._panel_widths:
            return
        self._panel_widths = widths
        left, right = widths
        self.columnconfigure(0, minsize=left)
        self.columnconfigure(2, minsize=right)
        # 同步容器请求宽度，保证栏宽严格按比例生效而不是被内容撑开
        for container, width in ((getattr(self, "_left_container", None), left),
                                 (getattr(self, "_right_container", None), right)):
            if container is not None:
                try:
                    container.configure(width=int(width))
                except tk.TclError:
                    pass
        self._apply_left_text_wrap(left)
        self._apply_table_columns(right)
        label = getattr(self, "lbl_footer_status", None)
        width = int(total or self.winfo_width() or 0)
        if label is not None and width > 1:
            try:
                label.configure(wraplength=max(int(LAYOUT["wrap_min"]) + 90, width - 320))
            except tk.TclError:
                pass

    def _apply_left_text_wrap(self, left_width: Optional[int] = None) -> None:
        """左栏所有会换行的说明文字按当前栏宽重设 wraplength，避免文字被裁。"""
        width = int(left_width or self._resolve_panel_widths()[0])
        wrap = max(int(LAYOUT["wrap_min"]), width - int(LAYOUT["left_text_gutter"]))
        for widget in list(self._left_wrap_labels):
            try:
                widget.configure(wraplength=wrap)
            except tk.TclError:
                self._left_wrap_labels.remove(widget)

    def _register_left_wrap(self, widget: tk.Misc) -> tk.Misc:
        """登记需要跟随左栏宽度自动换行的控件。"""
        if widget not in self._left_wrap_labels:
            self._left_wrap_labels.append(widget)
        width = self._panel_widths[0] or int(LAYOUT["left_min"])
        try:
            widget.configure(wraplength=max(int(LAYOUT["wrap_min"]),
                                            width - int(LAYOUT["left_text_gutter"])))
        except tk.TclError:
            pass
        return widget

    def _apply_table_columns(self, right_width: int) -> None:
        """检测记录表列宽按右栏宽度比例分配，右栏变窄时不会把「截图」列挤出可视区。"""
        table = getattr(self, "table", None)
        if table is None:
            return
        avail = max(int(LAYOUT["right_min"]) - int(LAYOUT["table_gutter"]),
                    int(right_width) - int(LAYOUT["table_gutter"]))
        col_min = int(LAYOUT["table_col_min"])
        plan = (("time", float(LAYOUT["table_col_time"])),
                ("event", float(LAYOUT["table_col_event"])),
                ("cls", float(LAYOUT["table_col_cls"])),
                ("count", float(LAYOUT["table_col_count"])),
                ("shot", float(LAYOUT["table_col_shot"])))
        widths = {key: max(col_min, int(round(avail * ratio))) for key, ratio in plan}
        widths["shot"] += max(0, avail - sum(widths.values()))
        for key, width in widths.items():
            try:
                table.column(key, width=width, minwidth=col_min)
            except tk.TclError:
                pass

    # ------------------------------------------------------------------ #
    # 自定义标题栏：应用名 + 运行状态 + 等级徽标 + 窗口按钮 + 拖拽 / 双击最大化
    # ------------------------------------------------------------------ #
    def _build_header(self) -> None:
        bar = tk.Frame(self, bg=CARD_BG, bd=0, highlightthickness=1,
                       highlightbackground=LINE_CARD, height=LAYOUT["titlebar"])
        bar.grid(row=0, column=0, columnspan=3, sticky="we")
        bar.grid_propagate(False)
        bar.columnconfigure(1, weight=1)
        self._titlebar = bar

        brand = tk.Frame(bar, bg=CARD_BG)
        brand.grid(row=0, column=0, sticky="w", padx=(SPACING["md"], 0))
        accent_bar = tk.Frame(brand, bg=ACCENT, width=4, height=32)
        accent_bar.pack(side="left", padx=(0, SPACING["sm"]))
        accent_bar.pack_propagate(False)
        name_box = tk.Frame(brand, bg=CARD_BG)
        name_box.pack(side="left")
        tk.Label(name_box, text=APP_TITLE, bg=CARD_BG, fg=TEXT_DARK,
                 font=FONTS["title"]).pack(anchor="w")
        sub_row = tk.Frame(name_box, bg=CARD_BG)
        sub_row.pack(anchor="w")
        tk.Label(sub_row, text=APP_SUBTITLE, bg=CARD_BG, fg=TEXT_MUTED,
                 font=FONTS["meta"]).pack(side="left")
        tk.Label(sub_row, text="·", bg=CARD_BG, fg=DISABLED_FG,
                 font=FONTS["meta"]).pack(side="left", padx=SPACING["xs"])
        tk.Label(sub_row, textvariable=self.var_run_state, bg=CARD_BG, fg=ACCENT,
                 font=FONTS["meta_bold"]).pack(side="left")

        controls = tk.Frame(bar, bg=CARD_BG)
        controls.grid(row=0, column=2, sticky="e", padx=(0, SPACING["sm"]))
        self.badge_level = Pill(controls, height=28, bg=CARD_BG, font=FONTS["meta_bold"])
        self.badge_level.pack(side="left", padx=(0, SPACING["md"]))
        self.badge_level.set("拥挤等级 —", fill=CARD_ALT, fg=TEXT_MUTED)
        for text, command, hover in (
            ("—", self._minimize_window, None),
            ("□", self._toggle_maximize, None),
            ("✕", self._close_window, WARN_RED),
        ):
            button = RoundButton(controls, text=text, command=command, kind="ghost",
                                 width=32, height=28, bg=CARD_BG, hover_color=hover,
                                 font=FONTS["body_bold"])
            button.pack(side="left", padx=(SPACING["xs"] // 2, 0))

        # 标题栏区域整体支持拖拽 / 双击最大化（Label / Frame 不会自动冒泡，逐个子控件绑定）
        self._drag_offset: Optional[Tuple[int, int]] = None
        self._bind_titlebar_drag(bar)
        self._bind_titlebar_drag(brand)

    def _bind_titlebar_drag(self, widget: tk.Misc) -> None:
        widget.bind("<ButtonPress-1>", self._on_titlebar_press, add="+")
        widget.bind("<B1-Motion>", self._on_titlebar_drag, add="+")
        widget.bind("<Double-Button-1>", self._on_titlebar_double_click, add="+")
        for child in widget.winfo_children():
            if isinstance(child, (RoundButton, Pill)):  # 按钮/徽标自己处理点击
                continue
            self._bind_titlebar_drag(child)

    def _is_maximized(self) -> bool:
        try:
            return self.state() == "zoomed"
        except tk.TclError:
            return False

    def _on_titlebar_press(self, event: Any) -> None:
        try:
            self._drag_offset = (int(event.x_root) - self.winfo_x(),
                                 int(event.y_root) - self.winfo_y())
        except (AttributeError, TypeError, ValueError):
            self._drag_offset = None

    def _on_titlebar_drag(self, event: Any) -> None:
        if self._drag_offset is None or self._is_maximized():
            return
        try:
            x = int(event.x_root) - self._drag_offset[0]
            y = int(event.y_root) - self._drag_offset[1]
            self.geometry(f"+{x}+{y}")
        except (tk.TclError, TypeError, ValueError):
            LOGGER.debug("标题栏拖拽失败", exc_info=True)

    def _on_titlebar_double_click(self, _event: Any = None) -> None:
        self._toggle_maximize()

    def _toggle_maximize(self) -> None:
        try:
            self.state("normal" if self._is_maximized() else "zoomed")
        except tk.TclError:
            LOGGER.debug("最大化切换失败", exc_info=True)

    def _minimize_window(self) -> None:
        try:
            self.iconify()
        except tk.TclError:
            LOGGER.debug("最小化失败", exc_info=True)

    def _close_window(self) -> None:
        self._on_close()

    # ------------------------------------------------------------------ #
    # 窗口自适应 / 左侧面板滚动
    # ------------------------------------------------------------------ #
    def _apply_window_geometry(self) -> None:
        """按屏幕可用工作区自适应窗口尺寸，保证界面完整落在可视区内。"""
        work_x, work_y = 0, 0
        try:
            screen_w = self.winfo_screenwidth()
            screen_h = self.winfo_screenheight()
        except Exception:
            screen_w, screen_h = 1440, 900
        work_w, work_h = screen_w, max(screen_h - 60, 600)
        try:  # Windows：取扣掉任务栏后的真实工作区
            import ctypes
            from ctypes import wintypes

            rect = wintypes.RECT()
            if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
                work_x, work_y = rect.left, rect.top
                work_w = rect.right - rect.left
                work_h = rect.bottom - rect.top
        except Exception:
            LOGGER.debug("读取系统工作区失败，退回屏幕尺寸", exc_info=True)

        # 初始尺寸按屏幕工作区比例取（约 90%），居中显示；最小尺寸下调到三栏最小宽高之和
        width = int(round(work_w * float(LAYOUT["window_ratio_w"])))
        height = int(round(work_h * float(LAYOUT["window_ratio_h"])))
        width = max(int(LAYOUT["window_min_w"]),
                    min(work_w - int(LAYOUT["window_margin"]), width))
        height = max(int(LAYOUT["window_min_h"]),
                     min(work_h - int(LAYOUT["window_margin"]), height))
        x = work_x + max(0, (work_w - width) // 2)
        y = work_y + max(0, (work_h - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.minsize(int(LAYOUT["window_min_w"]), int(LAYOUT["window_min_h"]))
        LOGGER.info("窗口尺寸 %sx%s（工作区 %sx%s）", width, height, work_w, work_h)

    def _apply_dark_titlebar(self) -> None:
        """把系统原生标题栏染成深色（Windows 11 DWM），与自定义标题栏融为整体。"""
        if os.name != "nt":
            return
        try:
            import ctypes
            from ctypes import wintypes

            self.update_idletasks()
            user32 = ctypes.windll.user32
            hwnd = user32.GetAncestor(int(self.winfo_id()), 2)  # GA_ROOT
            if not hwnd:
                return
            dwm = ctypes.windll.dwmapi

            def _colorref(value: str) -> ctypes.c_int:
                r = int(value[1:3], 16)
                g = int(value[3:5], 16)
                b = int(value[5:7], 16)
                return ctypes.c_int(r | (g << 8) | (b << 16))

            # 20: DWMWA_USE_IMMERSIVE_DARK_MODE；35/36: 标题栏与文字色；34: 边框色
            attrs = [(20, ctypes.c_int(1)),
                     (35, _colorref(COLORS["window"])),
                     (36, _colorref(COLORS["text"])),
                     (34, _colorref(COLORS["border"]))]
            for attr, payload in attrs:
                try:
                    dwm.DwmSetWindowAttribute(wintypes.HWND(hwnd), attr, ctypes.byref(payload),
                                              ctypes.sizeof(payload))
                except Exception:
                    continue
        except Exception:
            LOGGER.debug("原生标题栏深色化失败（不影响使用）", exc_info=True)

    def _on_setup_scroll(self, first: str, last: str) -> None:
        """滚动位置变化：同步滚动条，内容不超高时自动隐藏滚动条。"""
        self.setup_scrollbar.set(first, last)
        try:
            top, bottom = float(first), float(last)
        except (TypeError, ValueError):
            return
        if top <= 0.001 and bottom >= 0.999:
            self.setup_scrollbar.grid_remove()
        else:
            self.setup_scrollbar.grid()

    def _on_setup_body_configure(self, _event: Any = None) -> None:
        self.setup_canvas.configure(scrollregion=self.setup_canvas.bbox("all"))

    def _on_setup_canvas_configure(self, event: Any) -> None:
        self.setup_canvas.itemconfigure(self._setup_body_id, width=event.width)

    def _on_setup_mousewheel(self, event: Any) -> str:
        delta = getattr(event, "delta", 0)
        if delta:
            self.setup_canvas.yview_scroll(-1 * int(delta / 120) * 3, "units")
        return "break"

    def _bind_setup_wheel(self, widget: tk.Misc) -> None:
        widget.bind("<MouseWheel>", self._on_setup_mousewheel, add="+")
        for child in widget.winfo_children():
            self._bind_setup_wheel(child)

    def _build_left_panel(self) -> tk.Frame:
        panel = tk.Frame(self, bg=CARD_BG, bd=0, highlightthickness=1,
                         highlightbackground=LINE_CARD, highlightcolor=LINE_CARD)
        panel.rowconfigure(1, weight=1)
        panel.columnconfigure(0, weight=1)

        head = tk.Frame(panel, bg=CARD_BG)
        head.grid(row=0, column=0, sticky="we", padx=SPACING["md"], pady=(SPACING["md"], 0))
        tk.Label(head, text="参数配置", bg=CARD_BG, fg=TEXT_DARK, font=FONTS["section"],
                 anchor="w").pack(side="left")
        tk.Label(head, text="输入 · 识别 · 输出", bg=CARD_BG, fg=TEXT_MUTED,
                 font=FONTS["meta"], anchor="e").pack(side="right", pady=(2, 0))

        # ---------- 可滚动的设置区（窗口变矮时也不裁切控件） ----------
        scroll_host = tk.Frame(panel, bg=CARD_BG)
        scroll_host.grid(row=1, column=0, sticky="nsew", pady=(SPACING["xs"], 0))
        scroll_host.rowconfigure(0, weight=1)
        scroll_host.columnconfigure(0, weight=1)

        self.setup_canvas = tk.Canvas(scroll_host, bg=CARD_BG, bd=0, highlightthickness=0,
                                      yscrollincrement=22)
        self.setup_canvas.grid(row=0, column=0, sticky="nsew")
        self.setup_scrollbar = ttk.Scrollbar(scroll_host, orient="vertical",
                                             style="Dark.Vertical.TScrollbar",
                                             command=self.setup_canvas.yview)
        self.setup_scrollbar.grid(row=0, column=1, sticky="ns")
        self.setup_canvas.configure(yscrollcommand=self._on_setup_scroll)

        body = tk.Frame(self.setup_canvas, bg=CARD_BG)
        self._setup_body_id = self.setup_canvas.create_window((0, 0), window=body, anchor="nw")
        body.bind("<Configure>", self._on_setup_body_configure)
        self.setup_canvas.bind("<Configure>", self._on_setup_canvas_configure)

        # ---------- 步骤 01：选择输入 ----------
        step1 = self._step_frame(body, "01", "选择输入")
        buttons = tk.Frame(step1, bg=CARD_BG)
        buttons.pack(fill="x", padx=SPACING["md"], pady=(SPACING["sm"], 0))
        for index, (text, command) in enumerate((
            ("导入视频", self._choose_video),
            ("摄像头", self._choose_camera),
            ("视频文件夹", self._choose_folder),
        )):
            button = RoundButton(buttons, text=text, command=command, kind="secondary",
                                 width=int(LAYOUT["left_btn_half"]), height=32,
                                 bg=CARD_BG)
            button.grid(row=index // 2, column=index % 2, sticky="we",
                        padx=(0 if index % 2 == 0 else SPACING["sm"], 0),
                        pady=(0 if index < 2 else SPACING["xs"], 0))
        buttons.columnconfigure(0, weight=1)
        buttons.columnconfigure(1, weight=1)
        self.lbl_source = tk.Label(step1, textvariable=self.var_source, bg=CARD_BG, fg=TEXT_MUTED,
                                   font=FONTS["meta"], justify="left", anchor="w")
        self.lbl_source.pack(fill="x", padx=SPACING["md"], pady=(SPACING["sm"], SPACING["sm"]))
        self._register_left_wrap(self.lbl_source)

        # ---------- 步骤 02：识别设置 ----------
        step2 = self._step_frame(body, "02", "识别设置")
        grid = tk.Frame(step2, bg=CARD_BG)
        grid.pack(fill="x", padx=SPACING["md"], pady=(SPACING["sm"], SPACING["sm"]))
        grid.columnconfigure(1, weight=1)

        self._add_field(grid, 0, "运行设备")
        self.cmb_device = ttk.Combobox(grid, textvariable=self.var_device, state="readonly",
                                       values=[name for name, _ in DEVICE_CHOICES],
                                       width=int(LAYOUT["left_input_width"]),
                                       style="Dark.TCombobox")
        self.cmb_device.grid(row=0, column=1, sticky="we", pady=SPACING["xs"])

        for row_index, (label, variable) in enumerate((
            ("最低置信度", self.var_conf),
            ("推理分辨率 imgsz", self.var_imgsz),
            ("行人阈值", self.var_person),
            ("车辆阈值", self.var_vehicle),
            ("总数阈值", self.var_total),
        ), start=1):
            self._add_field(grid, row_index, label)
            ttk.Entry(grid, textvariable=variable, width=int(LAYOUT["left_input_width"]),
                      style="Dark.TEntry").grid(
                row=row_index, column=1, sticky="we", pady=SPACING["xs"])

        hint = tk.Label(step2, text="阈值为 0 表示该维度不告警；置信度取值 0~1。",
                        bg=CARD_BG, fg=TEXT_MUTED, font=FONTS["meta"], anchor="w",
                        justify="left")
        hint.pack(fill="x", padx=SPACING["md"], pady=(0, SPACING["sm"]))
        self._register_left_wrap(hint)

        # ---------- 步骤 03：输出设置 ----------
        step3 = self._step_frame(body, "03", "输出设置")
        choose_dir = RoundButton(step3, text="选择保存目录", command=self._choose_output_dir,
                                 kind="secondary", width=int(LAYOUT["left_btn_full"]), height=32,
                                 bg=CARD_BG)
        choose_dir.pack(fill="x", padx=SPACING["md"], pady=(SPACING["sm"], SPACING["xs"]))
        out_hint = tk.Label(step3, textvariable=self.var_output, bg=CARD_BG, fg=OK_GREEN,
                            font=FONTS["meta"], justify="left", anchor="w")
        out_hint.pack(fill="x", padx=SPACING["md"])
        self._register_left_wrap(out_hint)

        checks = tk.Frame(step3, bg=CARD_BG)
        checks.pack(fill="x", padx=SPACING["md"], pady=(SPACING["sm"], 0))
        for text, variable in (
            ("保存标注视频", self.var_save_video),
            ("保存关键帧截图", self.var_save_shots),
        ):
            BrandCheck(checks, text, variable).pack(fill="x", pady=(0, SPACING["xs"]))

        # 截图数量 / 间隔：与"保存关键帧截图"联动置灰，默认全放开以保证每条记录都有截图
        shot_opts = tk.Frame(step3, bg=CARD_BG)
        shot_opts.pack(fill="x", padx=(SPACING["md"] + SPACING["lg"], SPACING["md"]),
                       pady=(0, SPACING["xs"]))
        shot_opts.columnconfigure(1, weight=1)
        # 缩进区内左右分栏放不下两组「标签 + 输入框」，改为上下两行，避免文字被裁
        tk.Label(shot_opts, text="截图上限", bg=CARD_BG, fg=TEXT_MUTED,
                 font=FONTS["meta"]).grid(row=0, column=0, sticky="w")
        self.ent_shot_limit = ttk.Entry(shot_opts, textvariable=self.var_shot_limit,
                                        width=int(LAYOUT["left_input_width"]),
                                        style="Dark.TEntry")
        self.ent_shot_limit.grid(row=0, column=1, sticky="w", padx=(SPACING["sm"], 0))
        tk.Label(shot_opts, text="最小帧间隔", bg=CARD_BG, fg=TEXT_MUTED,
                 font=FONTS["meta"]).grid(row=1, column=0, sticky="w",
                                          pady=(SPACING["xs"], 0))
        self.ent_shot_interval = ttk.Entry(shot_opts, textvariable=self.var_shot_interval,
                                           width=int(LAYOUT["left_input_width"]),
                                           style="Dark.TEntry")
        self.ent_shot_interval.grid(row=1, column=1, sticky="w", padx=(SPACING["sm"], 0),
                                    pady=(SPACING["xs"], 0))
        shot_hint = tk.Label(step3, text="截图上限 0 = 不限张数；最小帧间隔 0 或 1 = 不限间隔。"
                                         "数值调大后，超出的计数记录不会有截图，双击时将给出提示。",
                             bg=CARD_BG, fg=TEXT_MUTED, font=FONTS["meta"], anchor="w",
                             justify="left")
        shot_hint.pack(fill="x", padx=SPACING["md"], pady=(SPACING["xs"], 0))
        self._register_left_wrap(shot_hint)
        self.var_save_shots.trace_add("write", self._on_save_shots_changed)
        self._sync_shot_inputs_state()

        checks2 = tk.Frame(step3, bg=CARD_BG)
        checks2.pack(fill="x", padx=SPACING["md"], pady=(SPACING["sm"], 0))
        for text, variable in (
            ("生成热力图", self.var_heatmap),
            ("生成时段报表", self.var_report),
        ):
            BrandCheck(checks2, text, variable).pack(fill="x", pady=(0, SPACING["xs"]))

        heat_hint = tk.Label(step3, text="热力图与时段报表会随识别结果一起保存到上面的目录中"
                                         "（heatmap.png / heatmap_matrix.csv / hourly_report.csv）。",
                             bg=CARD_BG, fg=TEXT_MUTED, font=FONTS["meta"], anchor="w",
                             justify="left")
        heat_hint.pack(fill="x", padx=SPACING["md"], pady=(SPACING["xs"], SPACING["md"]))
        self._register_left_wrap(heat_hint)

        # ---------- 操作按钮：固定在面板底部，任何窗口高度下都可见 ----------
        actions = tk.Frame(panel, bg=CARD_BG)
        actions.grid(row=2, column=0, sticky="we", padx=SPACING["md"],
                     pady=(SPACING["sm"], SPACING["md"]))
        actions.columnconfigure(0, weight=1)
        actions.columnconfigure(1, weight=1)
        self.btn_start = RoundButton(actions, text="开始识别", command=self._on_start,
                                     kind="primary", width=int(LAYOUT["left_btn_full"]),
                                     height=36, bg=CARD_BG)
        self.btn_start.grid(row=0, column=0, columnspan=2, sticky="we", pady=(0, SPACING["sm"]))
        self.btn_pause = RoundButton(actions, text="暂停", command=self._on_pause, kind="secondary",
                                     width=int(LAYOUT["left_btn_half"]), height=36, bg=CARD_BG)
        self.btn_pause.configure(state="disabled")
        self.btn_pause.grid(row=1, column=0, sticky="we", padx=(0, SPACING["xs"]))
        self.btn_stop = RoundButton(actions, text="停止", command=self._on_stop, kind="secondary",
                                    width=int(LAYOUT["left_btn_half"]), height=36, bg=CARD_BG)
        self.btn_stop.configure(state="disabled")
        self.btn_stop.grid(row=1, column=1, sticky="we", padx=(SPACING["xs"], 0))
        self.btn_open = RoundButton(actions, text="打开结果目录", command=self._open_output_dir,
                                    kind="ghost", width=int(LAYOUT["left_btn_full"]), height=32,
                                    bg=CARD_BG)
        self.btn_open.grid(row=2, column=0, columnspan=2, sticky="we", pady=(SPACING["sm"], 0))

        # 设置区内所有控件都响应鼠标滚轮
        self._bind_setup_wheel(body)
        return panel

    def _step_frame(self, parent: tk.Misc, number: str, title: str) -> tk.Frame:
        wrapper = tk.Frame(parent, bg=CARD_BG)
        wrapper.pack(fill="x", pady=(SPACING["md"], 0))
        title_bar = tk.Frame(wrapper, bg=CARD_BG)
        title_bar.pack(fill="x", padx=SPACING["md"])
        badge = tk.Canvas(title_bar, width=24, height=18, bg=CARD_BG, highlightthickness=0, bd=0)
        badge.pack(side="left")
        _round_rect(badge, 0.5, 0.5, 23.5, 17.5, RADIUS["sm"], fill=ACCENT, outline=ACCENT)
        badge.create_text(12, 9, text=number, fill=ON_ACCENT, font=FONTS["meta_bold"])
        tk.Label(title_bar, text=title, bg=CARD_BG, fg=TEXT_DARK, font=FONTS["section"],
                 padx=SPACING["sm"]).pack(side="left")
        body = tk.Frame(wrapper, bg=CARD_BG)
        body.pack(fill="x")
        return body

    def _add_field(self, parent: tk.Misc, row: int, text: str) -> None:
        tk.Label(parent, text=text, bg=CARD_BG, fg=TEXT_DARK, font=FONTS["meta"],
                 anchor="w").grid(row=row, column=0, sticky="w", pady=SPACING["xs"],
                                  padx=(0, SPACING["sm"]))

    def _build_center_panel(self) -> tk.Frame:
        """中栏：上方双联画面 + 下方拥挤状态与运行进度。"""
        area = tk.Frame(self, bg=BG)
        area.columnconfigure(0, weight=1)
        # 视频画面 : 拥堵状态指标区 = 4 : 1，窗口高度增量优先给视频画面；运行进度卡片按内容定高
        area.rowconfigure(0, weight=int(LAYOUT["video_weight"]))
        area.rowconfigure(1, weight=int(LAYOUT["state_weight"]))

        videos = tk.Frame(area, bg=BG)
        videos.grid(row=0, column=0, sticky="nsew")
        videos.columnconfigure(0, weight=1, uniform="video")
        videos.columnconfigure(1, weight=1, uniform="video")
        videos.rowconfigure(0, weight=1, minsize=int(LAYOUT["video_min_height"]))

        self.panel_source = VideoPanel(videos, "原始画面", "导入视频或打开摄像头后显示原始画面")
        self.panel_source.grid(row=0, column=0, sticky="nsew", padx=(0, SPACING["sm"] // 2))
        self.panel_result = VideoPanel(videos, "识别结果", "识别结果将在这里显示（含检测框、ROI、统计）")
        self.panel_result.grid(row=0, column=1, sticky="nsew", padx=(SPACING["sm"] // 2, 0))

        # 原始画面卡片顶部工具栏：绘制 / 清除 / 保存识别区域
        self.btn_roi_draw = RoundButton(self.panel_source.toolbar, text="绘制",
                                        command=self._on_roi_draw, kind="secondary",
                                        width=int(LAYOUT["roi_btn_draw"]), height=26, bg=CARD_BG)
        self.btn_roi_draw.pack(side="left", padx=(0, SPACING["xs"]))
        self.btn_roi_clear = RoundButton(self.panel_source.toolbar, text="清除",
                                         command=self._on_roi_clear, kind="ghost",
                                         width=int(LAYOUT["roi_btn_clear"]), height=26,
                                         bg=CARD_BG)
        self.btn_roi_clear.pack(side="left", padx=(0, SPACING["xs"]))
        self.btn_roi_save = RoundButton(self.panel_source.toolbar, text="保存",
                                        command=self._on_roi_save, kind="ghost",
                                        width=int(LAYOUT["roi_btn_save"]), height=26,
                                        bg=CARD_BG)
        self.btn_roi_save.pack(side="left")

        self._roi_editor = RoiEditor(self.panel_source.image_label,
                                     self.panel_source.display_image,
                                     master=self,
                                     on_status=self._on_roi_status,
                                     on_finish=self._on_roi_finished)

        self._build_status_bar(area)
        return area

    def _build_right_panel(self) -> tk.Frame:
        """右栏：检测记录表 + 运行日志，高度按 3:2 分配。"""
        area = tk.Frame(self, bg=BG)
        area.columnconfigure(0, weight=1)
        area.rowconfigure(0, weight=3, uniform="right")
        area.rowconfigure(1, weight=2, uniform="right")
        self._build_table(area)
        self._build_log_panel(area)
        return area

    def _build_status_bar(self, parent: tk.Misc) -> None:
        """中栏下部：拥堵等级大号胶囊标签 + 分区判据指标（主位）+ 吞吐量参考（辅助区）。"""
        card, body = build_card(parent, "拥堵状态",
                                "判据 R_v / R_s / k（流量仅作吞吐参考）")
        card.grid(row=1, column=0, sticky="nsew", pady=(SPACING["sm"], 0))

        # 头部单行：等级标题 + 等级胶囊 + 判据说明同行，压缩纵向占用
        head = tk.Frame(body, bg=CARD_BG)
        head.pack(fill="x")
        tk.Label(head, text="道路拥堵等级", bg=CARD_BG, fg=TEXT_MUTED,
                 font=FONTS["meta"]).pack(side="left")
        self.lbl_level = Pill(head, height=30, bg=CARD_BG, font=FONTS["pill"])
        self.lbl_level.pack(side="left", padx=(SPACING["sm"], SPACING["md"]))
        self.lbl_level.set("—", fill=CARD_ALT, fg=TEXT_MUTED)
        tk.Label(head, textvariable=self.var_level_detail, bg=CARD_BG, fg=TEXT_MUTED,
                 font=FONTS["meta"], anchor="w", justify="left").pack(
            side="left", fill="x", expand=True)

        # 指标区：主位判据（上排）+ 辅助参考（下排），两排同宽紧凑多列
        metrics = tk.Frame(body, bg=CARD_BG)
        metrics.pack(fill="both", expand=True, pady=(SPACING["xs"], 0))
        # 指标按中栏可用宽度自适应列数：宽时四列两排，窄时两列四排，保证文案不被压扁
        self._metrics_frame = metrics
        self._metric_items: List[tk.Misc] = []
        self._metrics_cols = 0
        for label, variable, detail in (
            ("速度比 R_v", self.var_r_speed, None),
            ("停驶比例 R_s", self.var_r_stop, None),
            ("空间密度 k", self.var_k, None),
            ("旅行时间指数 TTI", self.var_tti, None),
        ):
            box = MetricBox(metrics, label, variable)
            if detail is not None:
                box.add_detail(detail)
            self._metric_items.append(box)
        for label, variable, detail, muted in (
            ("排队长度", self.var_queue, None, False),
            ("参考吞吐量", self.var_flow, self.var_flow_detail, True),
            ("平均速度", self.var_speed, None, True),
            ("平均停留", self.var_dwell, None, True),
        ):
            box = self._compact_metric(metrics, label, variable, muted=muted)
            if detail is not None:
                self._attach_tip(box, detail)
            self._metric_items.append(box)
        for row in range(4):
            metrics.rowconfigure(row, weight=1)
        self._reflow_metrics()
        metrics.bind("<Configure>", self._on_metrics_configure, add="+")

        # 运行进度与拥堵指标同卡内联，纵向空间优先让给视频画面
        self._build_progress_inline(body)

    def _on_metrics_configure(self, event: Any) -> None:
        if getattr(event, "widget", None) is not getattr(self, "_metrics_frame", None):
            return
        self._reflow_metrics(int(getattr(event, "width", 0) or 0))

    def _reflow_metrics(self, width: Optional[int] = None) -> None:
        """按中栏可用宽度重排指标：4 列（两排）或 2 列（四排）。"""
        frame = getattr(self, "_metrics_frame", None)
        items = getattr(self, "_metric_items", None)
        if frame is None or not items:
            return
        total = int(width or frame.winfo_width() or 0)
        if total <= 1:
            total = int(LAYOUT["metrics_cols_min_width"]) * 4
        need = int(LAYOUT["metrics_cols_min_width"]) * 4
        cols = 4 if total >= need else 2
        if cols == getattr(self, "_metrics_cols", 0):
            return
        self._metrics_cols = cols
        for index in range(4):
            if index < cols:
                frame.columnconfigure(index, weight=1, uniform="metric")
            else:
                frame.columnconfigure(index, weight=0, uniform="")
        for index, box in enumerate(items):
            row, col = divmod(index, cols)
            box.grid_configure(row=row, column=col, sticky="nsew",
                               padx=(0 if col == 0 else SPACING["sm"], 0),
                               pady=(0 if row == 0 else SPACING["xs"], 0))

    def _attach_tip(self, widget: tk.Misc, variable: tk.StringVar) -> None:
        """悬停显示被省略的明细文字，保证信息完整可查。"""
        state = {"win": None}

        def show(_event=None):
            if state["win"] is not None:
                return
            top = tk.Toplevel(self)
            top.wm_overrideredirect(True)
            tk.Label(top, text=variable.get(), bg=CARD_ALT, fg=TEXT_DARK,
                     font=FONTS["meta"], bd=0, padx=SPACING["sm"],
                     pady=SPACING["xs"] // 2).pack()
            top.wm_geometry("+%d+%d" % (widget.winfo_rootx() + SPACING["sm"],
                                        widget.winfo_rooty() - 26))
            state["win"] = top

        def hide(_event=None):
            if state["win"] is not None:
                state["win"].destroy()
                state["win"] = None

        widget.bind("<Enter>", show, add="+")
        widget.bind("<Leave>", hide, add="+")

    def _compact_metric(self, parent: tk.Misc, label: str, variable: tk.StringVar,
                        muted: bool = False) -> tk.Frame:
        """单行紧凑指标：左侧标签 + 右侧数值，纵向占用约为指标卡的一半。"""
        row = tk.Frame(parent, bg=CARD_ALT, bd=0, highlightthickness=1,
                       highlightbackground=LINE_INNER, highlightcolor=LINE_INNER)
        tk.Label(row, text=label, bg=CARD_ALT, fg=TEXT_MUTED, font=FONTS["meta"],
                 anchor="w").pack(side="left", padx=(SPACING["sm"], SPACING["xs"]))
        tk.Label(row, textvariable=variable, bg=CARD_ALT,
                 fg=TEXT_MUTED if muted else TEXT_DARK, font=FONTS["meta_bold"],
                 anchor="e").pack(side="right", padx=(0, SPACING["sm"]))
        return row

    def _build_progress_inline(self, body: tk.Misc) -> None:
        """拥堵状态卡内联的运行进度区：省去独立卡片标题与外框，压缩纵向占用。"""
        sep = tk.Frame(body, bg=CARD_BG)
        sep.pack(fill="x", pady=(SPACING["md"], 0))
        tk.Label(sep, text="运行进度", bg=CARD_BG, fg=TEXT_MUTED,
                 font=FONTS["meta_bold"], anchor="w").pack(side="left")

        metrics = tk.Frame(body, bg=CARD_BG)
        metrics.pack(fill="x", pady=(SPACING["xs"], 0))
        # 运行进度同样按可用宽度自适应列数：5 列（单排）或 3 列（两排）
        self._run_frame = metrics
        self._run_items: List[tk.Misc] = []
        self._run_cols = 0
        for label, variable in (
            ("当前人数", self.var_person_now),
            ("当前车辆数", self.var_vehicle_now),
            ("累计目标", self.var_total_count),
            ("处理帧率", self.var_fps),
            ("耗时", self.var_elapsed),
        ):
            self._run_items.append(self._compact_metric(metrics, label, variable))
        for row in range(2):
            metrics.rowconfigure(row, weight=1)
        self._reflow_run_metrics()
        metrics.bind("<Configure>", self._on_run_configure, add="+")

        row = tk.Frame(body, bg=CARD_BG)
        row.pack(fill="x", pady=(SPACING["sm"], 0))
        tk.Label(row, textvariable=self.var_run_state, bg=CARD_BG, fg=ACCENT,
                 font=FONTS["meta_bold"], width=10, anchor="w").pack(side="left")
        tk.Label(row, textvariable=self.var_progress, bg=CARD_BG, fg=TEXT_MUTED,
                 font=FONTS["meta"], width=8, anchor="e").pack(side="right")
        self.progress = ttk.Progressbar(row, orient="horizontal", mode="determinate",
                                       maximum=100, style="Dark.Horizontal.TProgressbar")
        self.progress.pack(side="left", fill="x", expand=True, padx=SPACING["sm"])

    def _on_run_configure(self, event: Any) -> None:
        if getattr(event, "widget", None) is not getattr(self, "_run_frame", None):
            return
        self._reflow_run_metrics(int(getattr(event, "width", 0) or 0))

    def _reflow_run_metrics(self, width: Optional[int] = None) -> None:
        """运行进度指标按可用宽度重排：达标宽度 5 列，否则 3 列两排。"""
        frame = getattr(self, "_run_frame", None)
        items = getattr(self, "_run_items", None)
        if frame is None or not items:
            return
        total = int(width or frame.winfo_width() or 0)
        if total <= 1:
            total = int(LAYOUT["run_cols_min_width"]) * len(items)
        cols = len(items) if total >= int(LAYOUT["run_cols_min_width"]) * len(items) else 3
        if cols == getattr(self, "_run_cols", 0):
            return
        self._run_cols = cols
        for index in range(len(items)):
            if index < cols:
                frame.columnconfigure(index, weight=1, uniform="run")
            else:
                frame.columnconfigure(index, weight=0, uniform="")
        for index, box in enumerate(items):
            row, col = divmod(index, cols)
            box.grid_configure(row=row, column=col, sticky="nsew",
                               padx=(0 if col == 0 else SPACING["sm"], 0),
                               pady=(0 if row == 0 else SPACING["xs"], 0))

    def _build_log_panel(self, parent: tk.Misc) -> None:
        """运行日志区：深底等宽排布，时间戳与等级词按语义着色。"""
        card, body = build_card(parent, "运行日志", "拥挤等级变化时自动打印一行")
        card.grid(row=1, column=0, sticky="nsew", pady=(SPACING["sm"], 0))

        box = tk.Frame(body, bg=CARD_BG)
        box.pack(fill="both", expand=True)
        self.txt_log = tk.Text(box, height=6, bg=CARD_ALT_2, fg=TEXT_DARK, font=FONTS["meta"],
                               bd=0, relief="flat", highlightthickness=1,
                               highlightbackground=LINE_INNER, highlightcolor=LINE_INNER,
                               wrap="none", spacing1=1, spacing3=3, padx=SPACING["sm"],
                               pady=SPACING["sm"], insertbackground=TEXT_DARK,
                               selectbackground=ACCENT, selectforeground=ON_ACCENT)
        self.txt_log.pack(side="left", fill="both", expand=True)
        log_scroll = ttk.Scrollbar(box, orient="vertical", style="Dark.Vertical.TScrollbar",
                                   command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=log_scroll.set)
        log_scroll.pack(side="right", fill="y")
        self.txt_log.configure(state="disabled")
        self.txt_log.tag_configure("ts", foreground=COLORS["info"])
        self.txt_log.tag_configure("error", foreground=WARN_RED)
        self.txt_log.tag_configure("warning", foreground=WARN_YELLOW)
        self.txt_log.tag_configure("success", foreground=OK_GREEN)
        for level_key, level_color in TRAFFIC_LEVEL_COLOR.items():
            self.txt_log.tag_configure(f"lvl_{level_key}", foreground=level_color)

    def _log_tag_for(self, text: str) -> str:
        """按语义挑选日志行的着色 tag：错误 > 拥挤等级词 > 警告 > 成功。"""
        if any(keyword in text for keyword in ("ERROR", "错误", "失败")):
            return "error"
        for level_key, level_name in TRAFFIC_LEVEL_CN.items():
            if level_name and level_name in text and level_key in TRAFFIC_LEVEL_COLOR:
                return f"lvl_{level_key}"
        if any(keyword in text for keyword in ("WARNING", "警告")):
            return "warning"
        if any(keyword in text for keyword in ("完成", "已保存")):
            return "success"
        return ""

    def _append_log_line(self, text: str) -> None:
        """向运行日志区追加一行（同时写入 gui.log）。"""
        LOGGER.info("GUI 日志: %s", text)
        widget = getattr(self, "txt_log", None)
        if widget is None:
            return
        try:
            widget.configure(state="normal")
            stamp = time.strftime('%H:%M:%S')
            tag = self._log_tag_for(text)
            widget.insert("end", f"[{stamp}] ", "ts")
            widget.insert("end", f"{text}\n", tag if tag else ())
            if int(widget.index("end-1c").split(".")[0]) > 300:
                widget.delete("1.0", "50.0")
            widget.see("end")
            widget.configure(state="disabled")
        except tk.TclError:
            LOGGER.debug("日志区写入失败", exc_info=True)

    def _on_save_shots_changed(self, *_args: Any) -> None:
        """「保存关键帧截图」勾选变化时同步截图参数输入框的可用状态。"""
        self._sync_shot_inputs_state()

    def _sync_shot_inputs_state(self) -> None:
        state = "normal" if bool(self.var_save_shots.get()) else "disabled"
        for entry in (getattr(self, "ent_shot_limit", None),
                      getattr(self, "ent_shot_interval", None)):
            if entry is None:
                continue
            try:
                entry.configure(state=state)
            except tk.TclError:
                LOGGER.debug("截图参数输入框状态切换失败", exc_info=True)

    # 表格内路径列只显示文件名，超过该长度用中间省略号（完整路径见悬停浮层）
    _SHOT_NAME_LIMIT = 20

    @classmethod
    def _short_shot_name(cls, path: str) -> str:
        """把截图路径压成文件名；超长时中间省略，保留前缀与扩展名。"""
        name = str(path or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
        if not name:
            return "-"
        limit = cls._SHOT_NAME_LIMIT
        if len(name) <= limit:
            return name
        keep = limit - 1  # 省略号占 1 个字符宽度
        head = (keep + 1) // 2
        tail = keep - head
        return f"{name[:head]}…{name[-tail:]}"

    def _on_table_hover(self, event: Any = None) -> None:
        """鼠标悬停在「截图」列时用浮层显示完整路径，解决列宽截断看不清的问题。"""
        if event is None:
            return
        try:
            row = self.table.identify_row(event.y)
            column = self.table.identify_column(event.x)
        except tk.TclError:
            return
        if not row or column != "#5":
            self._hide_path_tip()
            return
        values = self.table.item(row, "values")
        if not values or len(values) < 5:
            self._hide_path_tip()
            return
        shot = self._shot_paths.get(row) or str(values[4]).strip()
        if not shot or shot == "-":
            self._hide_path_tip()
            return
        if self._path_tip is None or self._path_tip_label is None:
            tip = tk.Toplevel(self)
            tip.wm_overrideredirect(True)
            tip.withdraw()
            label = tk.Label(tip, text=shot, bg=CARD_ALT_2, fg=TEXT_DARK, justify="left",
                             font=FONTS["meta"], bd=0, highlightthickness=1,
                             highlightbackground=LINE_CARD, padx=SPACING["sm"],
                             pady=SPACING["xs"], wraplength=620)
            label.pack()
            self._path_tip = tip
            self._path_tip_label = label
        if self._path_tip_text != shot:
            self._path_tip_label.configure(text=shot)
            self._path_tip_text = shot
        self._path_tip.geometry(f"+{event.x_root + 14}+{event.y_root + 14}")
        try:
            self._path_tip.deiconify()
        except tk.TclError:
            self._path_tip = None

    def _hide_path_tip(self) -> None:
        if self._path_tip is None:
            return
        try:
            self._path_tip.withdraw()
        except tk.TclError:
            self._path_tip = None

    def _build_table(self, parent: tk.Misc) -> None:
        card, body = build_card(parent, "检测记录", "双击某一行可打开对应截图")
        card.grid(row=0, column=0, sticky="nsew")

        table_box = tk.Frame(body, bg=CARD_BG)
        table_box.pack(fill="both", expand=True)

        columns = ("time", "event", "cls", "count", "shot")
        self.table = ttk.Treeview(table_box, columns=columns, show="headings", height=7,
                                  style="Dark.Treeview")
        headers = (("time", "时间", 66, "center", False),
                   ("event", "事件类型", 74, "center", False),
                   ("cls", "类别", 70, "center", False),
                   ("count", "数量", 46, "center", False),
                   ("shot", "截图", 90, "w", True))
        for key, text, width, anchor, stretch in headers:
            self.table.heading(key, text=text, anchor="center")
            self.table.column(key, width=width, minwidth=width if stretch else 40,
                              anchor=anchor, stretch=stretch)
        scroll = ttk.Scrollbar(table_box, orient="vertical", style="Dark.Vertical.TScrollbar",
                               command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.table.bind("<Double-1>", self._on_table_double_click)
        self.table.bind("<Motion>", self._on_table_hover, add="+")
        self.table.bind("<Leave>", lambda _event: self._hide_path_tip(), add="+")
        self.table.tag_configure("odd", background=CARD_BG, foreground=TEXT_DARK)
        self.table.tag_configure("even", background=CARD_ALT_2, foreground=TEXT_DARK)
        self.table.tag_configure("alert", background=CARD_BG, foreground=WARN_RED)
        self.table.tag_configure("state", background=CARD_ALT_2, foreground=ACCENT)

    def _apply_base_config_to_ui(self) -> None:
        cfg = self._base_cfg
        self.var_conf.set(f"{cfg.model.conf:g}")
        self.var_imgsz.set(str(cfg.model.imgsz))
        self.var_person.set(str(cfg.alert.person_threshold))
        self.var_vehicle.set(str(cfg.alert.vehicle_threshold))
        self.var_total.set(str(cfg.alert.total_threshold))
        self.var_save_video.set(bool(cfg.output.save_video))
        self.var_save_shots.set(bool(cfg.output.save_screenshots))
        self.var_shot_limit.set(str(int(cfg.output.screenshot_limit)))
        self.var_shot_interval.set(str(int(cfg.output.screenshot_interval)))
        self._sync_shot_inputs_state()
        self.var_heatmap.set(bool(cfg.heatmap.enabled))
        self.var_report.set(bool(cfg.report.enabled))
        device = (cfg.model.device or "").strip().lower()
        for name, value in DEVICE_CHOICES:
            if value == device:
                self.var_device.set(name)
                break
        else:
            self.var_device.set("自动选择")
        # 输出目录：把 config.yaml 的相对路径解析成绝对路径再显示
        from src.config import resolve_path

        try:
            self._output_dir = str(resolve_path(cfg.output.dir))
        except Exception:
            self._output_dir = str(PROJECT_ROOT / "output")
        self.var_output.set(self._output_dir)

    # ------------------------------------------------------------------ #
    # 输入源选择（三者互斥）
    # ------------------------------------------------------------------ #
    @staticmethod
    def _drain_queue(target: "queue.Queue[Any]") -> None:
        """清空队列（新任务开始前丢弃上一次的残留消息）。"""
        while True:
            try:
                target.get_nowait()
            except queue.Empty:
                return

    def _set_source(self, mode: str, value: Optional[str], hint: Optional[str] = None) -> None:
        self._source_mode = mode
        self._source_value = value
        if mode == "none" or not value:
            self.var_source.set("尚未选择文件")
            self.lbl_source.configure(fg=TEXT_MUTED)
            self._total_frames = 0
            return
        if mode == "camera":
            self.var_source.set(f"摄像头：{value}（本机 USB / 内置摄像头）")
            self.lbl_source.configure(fg=OK_GREEN)
            self._total_frames = 0
            return
        self.var_source.set(hint or value)
        self.lbl_source.configure(fg=OK_GREEN)
        self._total_frames = read_total_frames(value) if mode == "video" else 0

    def _choose_video(self) -> None:
        path = filedialog.askopenfilename(
            title="选择视频文件",
            initialdir=str(PROJECT_ROOT / "samples") if (PROJECT_ROOT / "samples").exists() else str(PROJECT_ROOT),
            filetypes=VIDEO_FILETYPES,
        )
        if not path:
            return
        self._set_source("video", path)
        self._refresh_roi_preview()
        self.var_status.set(f"已选择视频：{path}")

    def _choose_camera(self) -> None:
        self._set_source("camera", "0")
        self._refresh_roi_preview()
        self.var_status.set("已选择摄像头 0。若本机无摄像头或设备被占用，开始后会在界面内提示。")

    def _choose_folder(self) -> None:
        folder = filedialog.askdirectory(title="选择包含视频的文件夹",
                                         initialdir=str(PROJECT_ROOT))
        if not folder:
            return
        candidates = sorted(
            (item for item in Path(folder).iterdir()
             if item.is_file() and item.suffix.lower() in VIDEO_SUFFIXES),
            key=lambda item: item.name.lower(),
        )
        if not candidates:
            messagebox.showwarning("没有可用视频", f"该文件夹内未找到支持的视频文件：\n{folder}")
            self.var_status.set("所选文件夹内没有支持的视频文件。")
            return
        chosen = candidates[0]
        hint = f"视频文件夹：{folder}\n当前使用：{chosen.name}"
        if len(candidates) > 1:
            hint += f"（共 {len(candidates)} 个视频，按名称取第一个）"
        self._set_source("video", str(chosen), hint=hint)
        self._refresh_roi_preview()
        self.var_status.set(f"已从文件夹选择视频：{chosen.name}")

    def _choose_output_dir(self) -> None:
        folder = filedialog.askdirectory(title="选择结果保存目录", initialdir=self._output_dir)
        if not folder:
            return
        self._output_dir = folder
        self.var_output.set(folder)
        self.var_status.set(f"结果保存目录：{folder}")

    # ------------------------------------------------------------------ #
    # 参数组装
    # ------------------------------------------------------------------ #
    def _collect_config(self) -> AppConfig:
        """把界面参数组装成 AppConfig，交由现有 pipeline 执行。"""
        if self._source_mode == "none" or not self._source_value:
            raise ValueError("请先在步骤 01 中选择输入源：导入视频、摄像头或视频文件夹。")

        try:
            conf = float(self.var_conf.get().strip())
        except ValueError as exc:
            raise ValueError("最低置信度必须是数字，例如 0.35。") from exc
        if not 0.0 < conf <= 1.0:
            raise ValueError("最低置信度需在 0~1 之间（不含 0）。")

        try:
            imgsz = int(float(self.var_imgsz.get().strip()))
        except ValueError as exc:
            raise ValueError("推理分辨率 imgsz 必须是整数，例如 640。") from exc
        if imgsz <= 0:
            raise ValueError("推理分辨率 imgsz 必须大于 0。")

        thresholds: List[int] = []
        for name, variable in (("行人阈值", self.var_person), ("车辆阈值", self.var_vehicle),
                               ("总数阈值", self.var_total)):
            try:
                value = int(float(variable.get().strip()))
            except ValueError as exc:
                raise ValueError(f"{name}必须是整数，0 表示该维度不告警。") from exc
            if value < 0:
                raise ValueError(f"{name}不能为负数。")
            thresholds.append(value)

        if not Path(self._output_dir).is_absolute():
            raise ValueError("结果保存目录必须是绝对路径。")

        cfg = self._base_cfg
        cfg.source = str(self._source_value)
        cfg.max_frames = 0
        cfg.model.conf = conf
        cfg.model.imgsz = imgsz
        cfg.model.device = dict(DEVICE_CHOICES).get(self.var_device.get(), "")
        cfg.alert.enabled = True
        cfg.alert.person_threshold = thresholds[0]
        cfg.alert.vehicle_threshold = thresholds[1]
        cfg.alert.total_threshold = thresholds[2]

        try:
            shot_limit = int(float(self.var_shot_limit.get().strip() or "0"))
        except ValueError as exc:
            raise ValueError("截图上限必须是整数，0 表示不限张数。") from exc
        try:
            shot_interval = int(float(self.var_shot_interval.get().strip() or "1"))
        except ValueError as exc:
            raise ValueError("截图最小帧间隔必须是整数，0 或 1 表示不限间隔。") from exc
        if shot_limit < 0:
            shot_limit = 0                            # 负数统一按 0（不限）处理
        if shot_interval < 0:
            shot_interval = 1

        cfg.output.dir = self._output_dir
        cfg.output.show = False                       # 画面由 tkinter 显示，不弹 OpenCV 窗口
        cfg.output.save_video = bool(self.var_save_video.get())
        cfg.output.save_screenshots = bool(self.var_save_shots.get())
        cfg.output.screenshot_limit = shot_limit      # 0 = 不限张数，避免表格后段记录没有截图
        cfg.output.screenshot_interval = shot_interval  # 0/1 = 不限帧间隔，一帧多目标各存一张

        # 热力图 / 时段报表开关（与保存目录联动，产物落在同一次运行的输出目录内）
        cfg.heatmap = replace(cfg.heatmap)
        cfg.heatmap.enabled = bool(self.var_heatmap.get())
        cfg.report = replace(cfg.report)
        cfg.report.enabled = bool(self.var_report.get())

        # 复制一份 ROI 配置，避免多次运行共享同一对象被就地修改
        cfg.roi = self._roi_config_for_run(cfg.roi)
        cfg.alert = replace(cfg.alert)
        cfg.model = replace(cfg.model)
        cfg.output = replace(cfg.output)
        return cfg

    # ------------------------------------------------------------------ #
    # 识别区域（ROI）：画面内手绘多边形，仅识别区域内目标
    # ------------------------------------------------------------------ #
    def _is_running(self) -> bool:
        """识别线程是否仍在运行。"""
        return self._worker is not None and self._worker.is_alive()

    def _roi_config_points(self) -> Optional[List[List[float]]]:
        """配置文件中首个有效多边形顶点（归一化坐标），无则返回 None。"""
        roi_cfg = getattr(self._base_cfg, "roi", None)
        for region in getattr(roi_cfg, "regions", None) or []:
            points = getattr(region, "points", None) or []
            if len(points) >= 3:
                return [[float(point[0]), float(point[1])] for point in points]
        return None

    def _roi_region_name(self) -> str:
        """沿用配置中的区域名称，缺失时给一个默认名。"""
        roi_cfg = getattr(self._base_cfg, "roi", None)
        for region in getattr(roi_cfg, "regions", None) or []:
            name = str(getattr(region, "name", "") or "").strip()
            if name:
                return name
        return "自定义ROI"

    def _roi_initial_points(self) -> Optional[List[List[float]]]:
        """进入绘制时的初始区域：界面已绘制的优先，其次配置文件。"""
        if len(self._roi_points) >= 3:
            return [list(point) for point in self._roi_points]
        if self._roi_cleared:
            return None
        return self._roi_config_points()

    def _roi_config_for_run(self, roi_cfg: Any) -> Any:
        """按界面绘制结果生成运行时 ROI 配置（界面优先于文件）。"""
        regions = [replace(region) for region in getattr(roi_cfg, "regions", [])]
        if len(self._roi_points) >= 3:
            region = ROIRegionConfig(name=self._roi_region_name(), enabled=True,
                                     points=[list(point) for point in self._roi_points])
            return replace(roi_cfg, enabled=True, draw=True, regions=[region])
        if self._roi_cleared:
            return replace(roi_cfg, regions=[])
        return replace(roi_cfg, regions=regions)

    def _normalize_roi_points(self, points: Any) -> List[List[float]]:
        """把像素坐标统一换算为 0~1 归一化坐标。"""
        result: List[List[float]] = []
        width = height = 0
        if self._roi_frame is not None:
            height, width = self._roi_frame.shape[:2]
        for point in points or []:
            x, y = float(point[0]), float(point[1])
            if width > 0 and height > 0 and (x > 1.0 or y > 1.0):
                x, y = x / float(width), y / float(height)
            result.append([round(min(max(x, 0.0), 1.0), 6), round(min(max(y, 0.0), 1.0), 6)])
        return result

    def _grab_first_frame(self) -> Optional[np.ndarray]:
        """抓取当前输入源首帧，作为绘制底图。"""
        if self._source_mode not in ("video", "camera") or not self._source_value:
            return None
        capture = None
        try:
            target = int(self._source_value) if self._source_mode == "camera" else str(self._source_value)
            capture = cv2.VideoCapture(target)
            ok, frame = capture.read()
            if not ok or frame is None:
                return None
            return frame
        except Exception:
            LOGGER.warning("抓取首帧失败，无法作为识别区域绘制底图", exc_info=True)
            return None
        finally:
            if capture is not None:
                try:
                    capture.release()
                except Exception:
                    pass

    def _update_roi_hint(self) -> None:
        """同步「识别区域：N 顶点」提示（状态栏 + 画面角标）。"""
        editor = self._roi_editor
        if editor is not None and editor.is_editing:
            text = f"识别区域：绘制中（{editor.vertex_count} 顶点）"
        elif len(self._roi_points) >= 3:
            text = f"识别区域：{len(self._roi_points)} 顶点"
        else:
            cfg_points = None if self._roi_cleared else self._roi_config_points()
            if cfg_points and len(cfg_points) >= 3:
                text = f"识别区域：{len(cfg_points)} 顶点（来自配置）"
            else:
                text = "识别区域：整帧"
        self.var_roi_text.set(text)
        self.panel_source.set_badge(text)

    def _set_roi_buttons(self, running: bool) -> None:
        """运行中禁用全部 ROI 按钮；空闲时按当前区域恢复。"""
        if running:
            self.btn_roi_draw.configure(state="disabled", text="绘制区域")
            self.btn_roi_clear.configure(state="disabled")
            self.btn_roi_save.configure(state="disabled")
            return
        self.btn_roi_draw.configure(state="normal", text="完成绘制" if self._roi_dragging else "绘制区域")
        has_region = len(self._roi_points) >= 3 or (
            not self._roi_cleared and self._roi_config_points() is not None)
        self.btn_roi_clear.configure(state="normal" if has_region else "disabled")
        self.btn_roi_save.configure(state="normal")

    def _refresh_roi_preview(self) -> None:
        """选择输入源后：抓首帧 + 载入已有区域，显示静态预览。"""
        editor = self._roi_editor
        if editor is None or self._is_running():
            return
        frame = self._grab_first_frame()
        if frame is not None:
            self._roi_frame = frame
            editor.set_source_frame(frame)
        if self._roi_frame is None:
            self._set_roi_buttons(False)
            self._update_roi_hint()
            return
        editor.set_points(self._roi_initial_points())
        self.panel_source.set_external_renderer(editor.render)
        editor.render()
        self._set_roi_buttons(False)
        self._update_roi_hint()

    def _prepare_roi_for_run(self) -> None:
        """开始识别前收尾绘制状态，让画面回到实时刷新。"""
        editor = self._roi_editor
        if editor is not None and editor.is_editing:
            editor.cancel()
        self._roi_dragging = False
        self.panel_source.set_external_renderer(None)
        self._set_roi_buttons(True)
        self._update_roi_hint()

    def _on_roi_draw(self) -> None:
        if self._is_running():
            self.var_status.set("识别运行中，无法进入区域绘制模式，请先停止识别。")
            messagebox.showinfo("识别进行中", "识别运行期间不能编辑识别区域，请先点击「停止」。")
            return
        editor = self._roi_editor
        if editor is None:
            return
        if self._roi_dragging:
            # 再次点击「完成绘制」= 提交当前多边形（提交成功后内部回调 _on_roi_finished）
            if editor.is_editing:
                editor.commit()
            return
        frame = self._roi_frame
        if frame is None:
            frame = self._grab_first_frame()
            if frame is None:
                messagebox.showwarning("没有可用画面", "请先在步骤 01 中选择视频或摄像头，再绘制识别区域。")
                self.var_status.set("尚未选择输入源，无法绘制识别区域。")
                return
            self._roi_frame = frame
        editor.set_source_frame(frame)
        self.panel_source.set_external_renderer(editor.render)
        if not editor.begin(self._roi_initial_points(), name=self._roi_region_name()):
            self.panel_source.set_external_renderer(None)
            self.var_status.set("无法进入绘制模式：请先选择视频。")
            return
        self._roi_dragging = True
        self.btn_start.configure(state="disabled")
        self.btn_roi_draw.configure(text="完成绘制")
        self.btn_roi_clear.configure(state="disabled")
        self.btn_roi_save.configure(state="disabled")
        self._update_roi_hint()
        self.var_status.set("绘制模式：左键加点 · 右键/双击闭合 · Backspace 撤销 · Esc 取消")

    def _on_roi_status(self, text: str) -> None:
        """RoiEditor 的状态提示回传。"""
        if text:
            self.var_status.set(text)
        editor = self._roi_editor
        if editor is not None and self._roi_dragging and not editor.is_editing:
            self._exit_roi_draw_ui()

    def _on_roi_finished(self, points: Any) -> None:
        """多边形闭合 / 提交后的回调。"""
        if not points or len(points) < 3:
            self.var_status.set("识别区域至少需要 3 个顶点，请在画面上继续点击。")
            return
        self._apply_roi(points)

    def _apply_roi(self, points: Any) -> None:
        normalized = self._normalize_roi_points(points)
        if len(normalized) < 3:
            self.var_status.set("识别区域至少需要 3 个顶点，请在画面上继续点击。")
            return
        editor = self._roi_editor
        self._roi_points = normalized
        self._roi_cleared = False
        if editor is not None:
            editor.set_points(normalized)
            if self._roi_frame is not None:
                self.panel_source.set_external_renderer(editor.render)
                editor.render()
        self._exit_roi_draw_ui()
        self.var_status.set(f"识别区域已应用：{len(normalized)} 个顶点，仅统计区域内目标。")
        self._append_log_line(f"识别区域已应用：{len(normalized)} 个顶点（区域外目标不计入）")

    def _exit_roi_draw_ui(self) -> None:
        self._roi_dragging = False
        self.btn_start.configure(state="disabled" if self._is_running() else "normal")
        self._set_roi_buttons(self._is_running())
        self._update_roi_hint()

    def _on_roi_clear(self) -> None:
        if self._is_running():
            self.var_status.set("识别运行中，无法修改识别区域，请先停止识别。")
            messagebox.showinfo("识别进行中", "识别运行期间不能修改识别区域，请先点击「停止」。")
            return
        editor = self._roi_editor
        if editor is not None:
            if editor.is_editing:
                editor.cancel()
            editor.reset_points()
            if self._roi_frame is not None:
                self.panel_source.set_external_renderer(editor.render)
                editor.render()
        self._roi_points = []
        self._roi_cleared = True
        self._roi_dragging = False
        self._set_roi_buttons(self._is_running())
        self.btn_roi_clear.configure(state="disabled")
        self._update_roi_hint()
        self.var_status.set("已清除识别区域：恢复整帧识别。")
        self._append_log_line("识别区域已清除，恢复整帧识别")

    def _on_roi_save(self) -> None:
        if self._is_running():
            self.var_status.set("识别运行中，无法写入配置文件，请先停止识别。")
            messagebox.showinfo("识别进行中", "识别运行期间不能修改配置文件，请先点击「停止」。")
            return
        points = [list(point) for point in self._roi_points] if len(self._roi_points) >= 3 else None
        if points is None and not self._roi_cleared:
            points = self._roi_config_points()
        if points is None:
            messagebox.showinfo("没有可保存的区域",
                                "当前为整帧识别，没有识别区域可保存。\n请先点击「绘制区域」在画面上绘出多边形。")
            return
        detail = f"识别区域 {len(points)} 个顶点（归一化坐标）"
        if not messagebox.askyesno(
            "确认写入配置",
            "即将修改配置文件：\n{0}\n\n写入内容：{1}\n仅替换 roi.regions，并确保 roi.enabled / roi.draw 为 true，"
            "其余配置与注释保持不变。\n\n是否继续？".format(self._config_path, detail),
        ):
            self.var_status.set("已取消写入配置。")
            return
        try:
            self._write_roi_to_config(points)
        except Exception as exc:  # noqa: BLE001 - 面向用户的错误提示
            LOGGER.error("写入 ROI 配置失败", exc_info=True)
            messagebox.showerror("写入失败", f"写入 config.yaml 失败：{exc}")
            self.var_status.set(f"写入配置失败：{exc}")
            return
        self.var_status.set(f"识别区域已保存到配置：{self._config_path}（{len(points)} 顶点）")
        self._append_log_line(f"识别区域已写入 config.yaml：{len(points)} 顶点")
        messagebox.showinfo("已保存",
                            f"识别区域已写入：\n{self._config_path}\n下次启动会自动加载该区域。")

    def _write_roi_to_config(self, points: Optional[List[List[float]]]) -> None:
        """保守改写 config.yaml 的 roi.regions：保留原有注释与其它配置。"""
        import re

        path = Path(self._config_path)
        original = path.read_text(encoding="utf-8")
        has_bom = original.startswith("\ufeff")
        if has_bom:
            original = original[1:]
        newline = "\r\n" if "\r\n" in original else "\n"
        lines = original.replace("\r\n", "\n").split("\n")
        start = None
        for index, line in enumerate(lines):
            if re.match(r"^roi:\s*(#.*)?$", line):
                start = index
                break
        if start is None:
            raise ValueError("config.yaml 中未找到 roi 节")
        end = len(lines)
        for index in range(start + 1, len(lines)):
            line = lines[index]
            if line.strip() and not line.startswith((" ", "\t")):
                end = index
                break
        block = lines[start:end]
        if points:
            coords = ", ".join("[{0:.6f}, {1:.6f}]".format(float(x), float(y)) for x, y in points)
            new_region = ["  regions:", '    - name: "{0}"'.format(self._roi_region_name()),
                          "      enabled: true", "      points: [{0}]".format(coords)]
        else:
            new_region = ["  regions: []"]
        regions_index = None
        for index in range(1, len(block)):
            if re.match(r"^\s{2}regions:", block[index]):
                regions_index = index
                break
        if regions_index is None:
            new_block = block + new_region
        else:
            stop = len(block)
            for index in range(regions_index + 1, len(block)):
                line = block[index]
                if line.strip() and not line.startswith("    ") and not line.startswith("\t"):
                    stop = index
                    break
            # 保留 regions 区块内的说明性注释（顶格或缩进的 # 行），追加到新内容之后
            preserved = [line for line in block[regions_index + 1:stop]
                         if line.strip().startswith("#")]
            new_block = block[:regions_index] + new_region + preserved + block[stop:]
        for index, line in enumerate(new_block):
            match_enabled = re.match(r"^\s{2}enabled:\s*(false|False|no|off)\s*(#.*)?$", line)
            if match_enabled:
                tail = match_enabled.group(2)
                new_block[index] = "  enabled: true" + ("      " + tail if tail else "")
                continue
            match_draw = re.match(r"^\s{2}draw:\s*(false|False|no|off)\s*(#.*)?$", line)
            if match_draw:
                tail = match_draw.group(2)
                new_block[index] = "  draw: true" + ("        " + tail if tail else "")
        updated = "\n".join(lines[:start] + new_block + lines[end:])
        path.write_text(("\ufeff" if has_bom else "") + updated.replace("\n", newline), encoding="utf-8")
        LOGGER.info("识别区域已写入 %s（%d 顶点）", path, len(points or []))
        try:  # 立即重载配置，保证本次会话后续运行读到一致结果
            self._base_cfg = load_config(str(path))
        except Exception:
            LOGGER.warning("重载 config.yaml 失败，沿用内存配置", exc_info=True)

    # ------------------------------------------------------------------ #
    # 运行控制
    # ------------------------------------------------------------------ #
    def _on_start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        try:
            cfg = self._collect_config()
        except ValueError as exc:
            messagebox.showwarning("参数需要调整", str(exc))
            self.var_status.set(str(exc))
            return

        self._stop_event.clear()
        self._pause_event.clear()
        with self._latest_lock:
            self._latest_payload = None
        self._drain_queue(self._event_queue)
        for item in self.table.get_children():
            self.table.delete(item)
        self._shot_paths.clear()
        self._prepare_roi_for_run()
        self.panel_source.reset()
        self.panel_result.reset()
        self.progress["value"] = 0
        self.var_progress.set("进度 —")
        self.var_person_now.set("0")
        self.var_vehicle_now.set("0")
        self.var_total_count.set("0")
        self.var_fps.set("—")
        self.var_elapsed.set("00:00")
        self.var_level.set("—")
        self.var_level_detail.set("等待首帧计算")
        self.var_r_speed.set("—")
        self.var_r_stop.set("—")
        self.var_k.set("—")
        self.var_tti.set("—")
        self.var_queue.set("—")
        self.var_flow.set("—")
        self.var_flow_detail.set("人 — · 车 —")
        self.var_occupancy.set("—")
        self.var_speed.set("—")
        self.var_dwell.set("—")
        self._last_level = ""
        self._append_log_line(f"—— 新一轮识别开始：{self._source_value} ——")
        self.var_run_state.set("正在启动…")
        self.var_status.set("正在加载模型并打开输入源，请稍候…")
        self._task_started_at = time.perf_counter()
        self._run_dir = None

        self.btn_start.configure(state="disabled")
        self.btn_pause.configure(state="normal", text="暂停")
        self.btn_stop.configure(state="normal")

        self._worker = threading.Thread(target=self._run_worker, args=(cfg,), daemon=True)
        self._worker.start()

    def _run_worker(self, cfg: AppConfig) -> None:
        """后台线程：复用现有 pipeline 跑完整流程。"""
        try:
            from src.pipeline import TrafficPipeline

            pipeline = TrafficPipeline(cfg)
            summary = pipeline.run(
                on_frame=self._on_pipeline_frame,
                should_pause=self._pause_event.is_set,
                should_stop=self._stop_event.is_set,
            )
            self._ui_queue.put(("done", summary))
        except Exception as exc:  # 摄像头不可用 / 视频打不开 / 依赖缺失等
            LOGGER.exception("识别任务异常")
            self._ui_queue.put(("error", (str(exc), traceback.format_exc())))

    def _on_pipeline_frame(self, payload: Dict[str, Any]) -> bool:
        """pipeline 每帧回调（运行在工作线程，只做入队）。"""
        with self._latest_lock:
            self._latest_payload = payload
        screenshot = payload.get("screenshot")
        count_shots = payload.get("count_shots") or []
        alert_shots = payload.get("alert_shots") or []
        for index, event in enumerate(payload.get("count_events") or []):
            shot = count_shots[index] if index < len(count_shots) else ""
            self._event_queue.put({
                "time": payload.get("time_sec", 0.0),
                "event": "计数",
                "cls": CLASS_NAME_CN.get(event.cls_name, event.cls_name),
                "count": event.class_total,
                "shot": shot or (screenshot or ""),
                "tag": "",
            })
        for index, alert in enumerate(payload.get("alert_events") or []):
            shot = alert_shots[index] if index < len(alert_shots) else ""
            self._event_queue.put({
                "time": payload.get("time_sec", 0.0),
                "event": "告警",
                "cls": ALERT_LABEL.get(alert.alert_type, alert.alert_type),
                "count": alert.value,
                "shot": shot or (screenshot or ""),
                "tag": "alert",
            })
        self._track_level_change(payload, screenshot or "")
        if self._auto_frames and int(payload.get("frame_index", 0)) >= self._auto_frames:
            self._stop_event.set()
        return not self._stop_event.is_set()

    def _track_level_change(self, payload: Dict[str, Any], screenshot: str) -> None:
        """拥堵等级发生变化时，入队一条「拥堵等级」记录行与一条日志。"""
        state = payload.get("traffic_state")
        if not isinstance(state, dict):
            return
        level = str(state.get("level") or "")
        if not level or level == self._last_level:
            return
        previous = self._last_level
        self._last_level = level
        try:
            r_speed = float(state.get("r_speed", 0.0))
            r_stop = float(state.get("r_stop", 0.0))
            k_norm = float(state.get("k_norm", 0.0))
            tti = float(state.get("tti", 0.0))
            queue_len = int(float(state.get("queue_len", 0) or 0))
            flow = float(state.get("flow_total_per_min", 0.0))
            speed = float(state.get("speed_px_s", 0.0))
            dwell = float(state.get("dwell_sec", 0.0))
        except (TypeError, ValueError):
            r_speed = r_stop = k_norm = tti = flow = speed = dwell = 0.0
            queue_len = 0
        level_cn = TRAFFIC_LEVEL_CN.get(level, level)
        change_text = (f"→ {level_cn}" if not previous
                       else f"{TRAFFIC_LEVEL_CN.get(previous, previous)} → {level_cn}")
        log_text = (f"拥堵等级变化：{change_text}（R_v={r_speed:.2f}，R_s={r_stop:.2f}，"
                    f"k={k_norm:.2f}，TTI={tti:.2f}，排队 {queue_len}，"
                    f"吞吐量参考 {flow:.1f} 个/分，速度 {speed:.1f} px/s，停留 {dwell:.1f} s）")
        self._event_queue.put({
            "time": payload.get("time_sec", 0.0),
            "event": "拥堵等级",
            "cls": change_text,
            "count": f"R_v {r_speed:.2f}",
            "shot": screenshot,
            "tag": "state",
            "log": log_text,
        })

    def _on_pause(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            return
        if self._pause_event.is_set():
            self._pause_event.clear()
            self.btn_pause.configure(text="暂停")
            self.var_run_state.set("识别中")
            self.var_status.set("已继续识别。")
        else:
            self._pause_event.set()
            self.btn_pause.configure(text="继续")
            self.var_run_state.set("已暂停")
            self.var_status.set("已暂停，点「继续」恢复。")

    def _on_stop(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            return
        self._stop_event.set()
        self._pause_event.clear()
        self.btn_stop.configure(state="disabled")
        self.btn_pause.configure(state="disabled")
        self.var_run_state.set("正在停止…")
        self.var_status.set("正在停止并保存已产生的结果…")

    def _open_output_dir(self) -> None:
        target = self._run_dir or self._output_dir
        if not Path(target).exists():
            messagebox.showinfo("目录不存在", f"目录尚未创建：\n{target}\n\n完成一次识别后可在此打开结果。")
            return
        try:
            os.startfile(target)  # type: ignore[attr-defined]
        except Exception as exc:
            messagebox.showerror("打开失败", f"无法打开目录：\n{target}\n\n{exc}")

    # ------------------------------------------------------------------ #
    # 界面刷新（主线程）
    # ------------------------------------------------------------------ #
    def _tick(self) -> None:
        try:
            self._refresh_frame()
            self._refresh_events()
            self._refresh_messages()
        except Exception:
            LOGGER.warning("界面刷新异常", exc_info=True)
        finally:
            self.after(60, self._tick)

    def _refresh_frame(self) -> None:
        with self._latest_lock:
            payload = self._latest_payload
            self._latest_payload = None
        if payload is None:
            return
        original = payload.get("original")
        annotated = payload.get("annotated")
        if original is not None:
            self.panel_source.set_frame(original)
        if annotated is not None:
            self.panel_result.set_frame(annotated)

        current = payload.get("current") or {}
        person_now = int(current.get("person", 0))
        vehicle_now = int(sum(value for key, value in current.items() if key != "person"))
        self.var_person_now.set(str(person_now))
        self.var_vehicle_now.set(str(vehicle_now))
        self.var_total_count.set(str(int(payload.get("total_count", 0))))
        self.var_fps.set(f"{float(payload.get('fps', 0.0)):.1f}")
        elapsed = float(payload.get("elapsed", 0.0))
        self.var_elapsed.set(format_seconds(elapsed))

        self._refresh_traffic_state(payload.get("traffic_state"))

        if self._pause_event.is_set():
            self.var_run_state.set("已暂停")
        else:
            self.var_run_state.set("识别中")

        frame_index = int(payload.get("frame_index", 0))
        if self._total_frames > 0:
            percent = min(frame_index / self._total_frames * 100.0, 100.0)
            self.progress["value"] = percent
            self.var_progress.set(f"进度 {percent:.0f}%  ({frame_index}/{self._total_frames})")
        else:
            self.var_progress.set(f"已处理 {frame_index} 帧")

    def _refresh_traffic_state(self, state: Any) -> None:
        """刷新拥堵等级胶囊（按等级配色）与分区判据指标。"""
        pill = getattr(self, "lbl_level", None)
        if not isinstance(state, dict) or not state.get("level"):
            self.var_level.set("—")
            self.var_level_detail.set("拥堵判定未启用")
            self.var_flow_detail.set("人 — · 车 —")
            for variable in (self.var_r_speed, self.var_r_stop, self.var_k, self.var_tti,
                             self.var_queue, self.var_flow, self.var_occupancy,
                             self.var_speed, self.var_dwell):
                variable.set("—")
            self._set_level_pill("—", CARD_ALT, TEXT_MUTED)
            return
        level = str(state.get("level"))
        try:
            r_speed = float(state.get("r_speed", 0.0))
            r_stop = float(state.get("r_stop", 0.0))
            k_norm = float(state.get("k_norm", 0.0))
            tti = float(state.get("tti", 0.0))
            queue_len = int(float(state.get("queue_len", 0) or 0))
            v0_px_s = float(state.get("v0_px_s", 0.0))
            flow = float(state.get("flow_total_per_min", 0.0))
            flow_person = float(state.get("flow_person_per_min", 0.0))
            flow_vehicle = float(state.get("flow_vehicle_per_min", 0.0))
            speed = float(state.get("speed_px_s", 0.0))
            dwell = float(state.get("dwell_sec", 0.0))
            active = int(state.get("active_tracks", 0) or 0)
            stop_count = int(float(state.get("stop_count", 0) or 0))
        except (TypeError, ValueError):
            r_speed = r_stop = k_norm = tti = flow = flow_person = flow_vehicle = 0.0
            v0_px_s = speed = dwell = 0.0
            active = queue_len = stop_count = 0
        self.var_level.set(TRAFFIC_LEVEL_CN.get(level, level))
        self.var_level_detail.set(
            f"在区 {active} 个目标 · 停驶 {stop_count} 个 · v0 {v0_px_s:.0f} px/s")
        self.var_r_speed.set(f"{r_speed:.2f}")
        self.var_r_stop.set(f"{r_stop * 100:.0f}%")
        self.var_k.set(f"{k_norm:.2f}")
        self.var_tti.set(f"×{tti:.2f}" if tti > 0 else "—")
        self.var_queue.set(f"{queue_len} 辆" if queue_len >= 0 else "—")
        self.var_flow.set(f"{flow:.1f} 个/分")
        self.var_flow_detail.set(f"人 {flow_person:.1f} · 车 {flow_vehicle:.1f}")
        self.var_occupancy.set(f"{k_norm:.2f}")
        self.var_speed.set(f"{speed:.0f} px/s")
        self.var_dwell.set(f"{dwell:.1f} s")
        self._set_level_pill(TRAFFIC_LEVEL_CN.get(level, level),
                             TRAFFIC_LEVEL_COLOR.get(level, ACCENT),
                             COLORS.get("pill_text", ON_ACCENT))

    def _set_level_pill(self, text: str, fill: str, fg: str) -> None:
        """同步拥挤等级胶囊（指标区大字 + 标题栏徽标）的文案与等级配色。"""
        pill = getattr(self, "lbl_level", None)
        if pill is not None:
            try:
                pill.set(text, fill=fill, fg=fg)
            except tk.TclError:
                LOGGER.debug("等级胶囊刷新失败", exc_info=True)
        badge = getattr(self, "badge_level", None)
        if badge is not None:
            try:
                badge.set(f"拥挤等级 · {text}", fill=fill, fg=fg)
            except tk.TclError:
                LOGGER.debug("等级徽标刷新失败", exc_info=True)

    def _refresh_events(self) -> None:
        dirty = False
        while True:
            try:
                item = self._event_queue.get_nowait()
            except queue.Empty:
                break
            raw_shot = str(item.get("shot") or "").strip()
            values = (format_seconds(float(item.get("time", 0.0))), item.get("event", ""),
                      item.get("cls", ""), item.get("count", 0),
                      self._short_shot_name(raw_shot) if raw_shot else "-")
            zebra = "even" if len(self.table.get_children()) % 2 else "odd"
            tag = item.get("tag")
            iid = self.table.insert("", "end", values=values, tags=(tag or zebra,))
            if raw_shot:
                self._shot_paths[iid] = raw_shot
            log_text = item.get("log")
            if log_text:
                self._append_log_line(str(log_text))
            dirty = True
        if not dirty:
            return
        children = self.table.get_children()
        if len(children) > 2000:
            for item_id in children[:len(children) - 2000]:
                self.table.delete(item_id)
                self._shot_paths.pop(item_id, None)
            children = self.table.get_children()
        if children:
            self.table.see(children[-1])

    def _refresh_messages(self) -> None:
        while True:
            try:
                kind, data = self._ui_queue.get_nowait()
            except queue.Empty:
                return
            if kind == "done":
                self._on_task_done(data)
            elif kind == "error":
                self._on_task_error(data)

    def _reset_buttons(self) -> None:
        self.btn_start.configure(state="normal")
        self.btn_pause.configure(state="disabled", text="暂停")
        self.btn_stop.configure(state="disabled")
        if hasattr(self, "btn_roi_draw"):
            self._roi_dragging = False
            self._set_roi_buttons(False)
            self._update_roi_hint()

    def _on_task_done(self, summary: Dict[str, Any]) -> None:
        self._reset_buttons()
        runtime = summary.get("runtime") or {}
        counter = summary.get("counter") or {}
        outputs = summary.get("outputs") or {}
        self._run_dir = outputs.get("run_dir")
        frames = int(runtime.get("frames_processed", 0))
        elapsed = float(runtime.get("elapsed_sec", 0.0))
        total = int(counter.get("total_count", 0))
        stop_reason = runtime.get("stop_reason", "-")
        self.var_run_state.set("已完成")
        self.progress["value"] = 100 if frames else 0
        self.var_progress.set(f"已处理 {frames} 帧")
        message = (f"识别完成：处理 {frames} 帧，累计 {total} 个目标，"
                   f"耗时 {elapsed:.1f} 秒（{runtime.get('avg_fps', 0)} FPS），结束原因：{stop_reason}。")
        self.var_status.set(message + (f"  结果目录：{self._run_dir}" if self._run_dir else ""))
        LOGGER.info(message)
        self._append_log_line(message)
        state = summary.get("traffic_state") or {}
        if state.get("enabled"):
            level_seconds = state.get("level_seconds") or {}
            ratio = state.get("level_ratio") or {}
            names = state.get("level_names") or TRAFFIC_LEVEL_CN
            parts = []
            for key in ("free", "light", "moderate", "severe"):
                if key not in level_seconds:
                    continue
                parts.append(f"{names.get(key, key)} {float(level_seconds.get(key, 0.0)):.1f}s"
                             f"（{float(ratio.get(key, 0.0)) * 100:.1f}%）")
            thresholds = state.get("thresholds") or {}
            self._append_log_line(
                "拥堵汇总：判据 分区（速度比 R_v / 停驶比例 R_s / 空间密度 k），窗口 "
                f"{float(state.get('flow_window_sec', 0.0)):.0f}s，v0 "
                f"{float(state.get('v0_final', 0.0)):.1f} px/s（{state.get('v0_source', '-')}），"
                f"阈值 R_v {float(thresholds.get('speed_ratio_free_min', 0.7)):.2f}/"
                f"{float(thresholds.get('speed_ratio_light_min', 0.5)):.2f}/"
                f"{float(thresholds.get('speed_ratio_moderate_min', 0.3)):.2f}，"
                f"k>{float(thresholds.get('jam_occupancy', 0.6)):.2f} 即中度；"
                f"R_v 均值 {float(state.get('r_speed_avg', 0.0)):.2f}"
                f"（最低 {float(state.get('r_speed_min') or 0.0):.2f}），"
                f"R_s 均值 {float(state.get('r_stop_avg', 0.0)):.2f}"
                f"（峰值 {float(state.get('r_stop_max', 0.0)):.2f}），"
                f"k 均值 {float(state.get('k_avg', 0.0)):.2f}"
                f"（峰值 {float(state.get('k_max', 0.0)):.2f}），"
                f"TTI 峰值 {float(state.get('tti_peak', 0.0)):.2f}，"
                f"排队峰值 {int(state.get('queue_len_peak', 0))}，"
                f"吞吐量参考峰值 {float(state.get('flow_peak_per_min', 0.0)):.1f} 个/分（不参与判定），"
                f"等级切换 {int(state.get('level_changes', 0))} 次；" + " / ".join(parts)
            )
        else:
            self._append_log_line("拥堵汇总：本次运行未启用 traffic_state（配置关闭）")
        if not self._silent:
            detail = message
            if outputs.get("run_dir"):
                detail += f"\n\n结果目录：{outputs.get('run_dir')}\n事件明细：{outputs.get('events_csv')}"
            messagebox.showinfo("识别完成", detail)
        self._schedule_self_test_close()

    def _on_task_error(self, data: Tuple[str, str]) -> None:
        self._reset_buttons()
        message, trace = data
        self.var_run_state.set("运行失败")
        self.var_status.set(f"运行失败：{message}")
        LOGGER.error("任务失败: %s\n%s", message, trace)
        if not self._silent:
            messagebox.showerror(
                "运行失败",
                f"{message}\n\n常见原因：\n"
                f"• 摄像头不存在或被其它程序占用（可改用视频文件）\n"
                f"• 视频路径失效或格式不受支持\n"
                f"• 模型权重缺失或显存不足\n\n"
                f"详细日志：{LOG_DIR / 'gui.log'}",
            )
        self._exit_code = 1
        self._schedule_self_test_close()

    def _on_table_double_click(self, event: Any = None) -> None:
        # 双击位置所在行优先；没有坐标信息时退回当前选中行
        row = ""
        if event is not None and hasattr(event, "y"):
            try:
                row = self.table.identify_row(event.y)
            except tk.TclError:
                row = ""
        selection = (row,) if row else self.table.selection()
        if not selection:
            return
        values = self.table.item(selection[0], "values")
        if not values or len(values) < 5:
            return
        shot = (self._shot_paths.get(selection[0]) or str(values[4])).strip()
        if not shot or shot == "-":
            hint = ("该条记录未生成截图。\n\n"
                    "原因：截图受「截图上限」或「最小帧间隔」限制，超出的记录不会保存图片。\n"
                    "解决办法：在左侧「03 输出设置」里把「截图上限」设为 0、「最小帧间隔」设为 1，"
                    "再重新识别一次。")
            self.var_status.set(
                f"该记录未生成截图（{values[0]} {values[2]} 数量 {values[3]}）："
                "截图上限或帧间隔限制所致，可将「截图上限」设为 0、「最小帧间隔」设为 1 后重新识别。")
            if not self._silent:
                messagebox.showinfo("该记录没有截图", hint)
            return
        self.var_status.set(f"截图路径：{shot}")
        path = Path(shot)
        if not path.exists():
            missing = f"记录中的截图文件不存在：\n{shot}\n\n文件可能已被移动、重命名或删除。"
            self.var_status.set(f"截图文件不存在：{shot}")
            if not self._silent:
                messagebox.showwarning("截图文件不存在", missing)
            return
        try:
            os.startfile(str(path))  # type: ignore[attr-defined]
            self.var_status.set(f"已打开截图：{shot}")
        except Exception as exc:
            self.var_status.set(f"打开截图失败：{shot}（{exc}）")
            if not self._silent:
                messagebox.showerror("打开失败", f"无法打开截图：\n{path}\n\n{exc}")

    # ------------------------------------------------------------------ #
    # 自检 / 关闭
    # ------------------------------------------------------------------ #
    def _self_test_bootstrap(self) -> None:
        """自检模式：可自动装载输入源并开始运行。"""
        if self._auto_camera:
            self._set_source("camera", "0")
            self.var_status.set("[自检] 已选择摄像头 0，验证摄像头不可用时的界面提示")
            self._on_start()
            return
        if self._auto_source:
            path = Path(self._auto_source)
            if path.is_file():
                self._set_source("video", str(path))
                self.var_status.set(f"[自检] 已装载视频：{path}")
                self._on_start()
            else:
                self.var_status.set(f"[自检] 输入源不存在：{path}")

    def _finish_self_test(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()
        LOGGER.info("自检计时结束，窗口自动关闭（退出码 %d）", self._exit_code)
        try:
            self.destroy()
        except tk.TclError:
            pass  # 窗口已被其它路径关闭

    def _schedule_self_test_close(self) -> None:
        """自检模式下任务结束后自动关窗，便于无人值守验证退出码。"""
        if self._pending_self_test > 0:
            self.after(1200, self._finish_self_test)

    def _on_close(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            if not messagebox.askyesno("确认退出", "识别任务仍在运行，退出会中断并保存已有结果。确定退出吗？"):
                return
            self._stop_event.set()
            self._pause_event.clear()
            deadline = time.perf_counter() + 4.0
            while self._worker.is_alive() and time.perf_counter() < deadline:
                self.update()
                time.sleep(0.05)
        self.destroy()


# ---------------------------------------------------------------------- #
# 入口
# ---------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLOv8 人流/车流监控统计 —— 图形界面")
    parser.add_argument("--self-test", type=float, default=0.0,
                        help="自检模式：建窗后 N 秒自动退出（用于无人值守验证界面能否正常弹出）")
    parser.add_argument("--auto-source", type=str, default="",
                        help="自检模式：启动后自动装载该视频并开始识别")
    parser.add_argument("--auto-frames", type=int, default=0,
                        help="自检模式：跑到指定帧数后自动停止")
    parser.add_argument("--auto-camera", action="store_true",
                        help="自检模式：启动后自动使用摄像头 0，验证摄像头不可用时界面能正常提示")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging()
    LOGGER.info("启动图形界面（self_test=%s, auto_source=%s, auto_frames=%s）",
                args.self_test, args.auto_source, args.auto_frames)
    window = MainWindow(
        self_test_seconds=args.self_test,
        silent=args.self_test > 0,
        auto_source=args.auto_source,
        auto_frames=args.auto_frames,
        auto_camera=args.auto_camera,
    )
    try:
        window.mainloop()
    finally:
        LOGGER.info("界面已关闭")
    return window._exit_code


if __name__ == "__main__":
    sys.exit(main())
