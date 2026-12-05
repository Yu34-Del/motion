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

from src.config import CLASS_NAME_CN, AppConfig, ROIRegionConfig, ZoneRegionConfig, load_config
from src.zones import (
    ZONE_CATEGORY_LABELS,
    ZONE_MAX_COUNT,
    ZONE_PRESET_COLORS,
    ZoneRegion,
    draw_zone,
    draw_zone_labels,
    zones_from_config,
)
from src.roi_editor import RoiEditor
from src import glass
from src.theme import (
    BACKDROP_BOTTOM,
    BACKDROP_MID,
    BACKDROP_TOP,
    COLORS,
    FONTS,
    LAYOUT,
    RADIUS,
    SPACING,
)

try:  # 拥挤度等级常量（缺失时降级为中性显示，不影响其它功能）
    from src.traffic_state import LEVEL_CN as TRAFFIC_LEVEL_CN
    from src.traffic_state import LEVEL_COLOR_HEX as TRAFFIC_LEVEL_COLOR
except Exception:  # pragma: no cover - 仅在模块异常时触发
    TRAFFIC_LEVEL_CN = {}
    TRAFFIC_LEVEL_COLOR = {}

LOGGER = logging.getLogger("traffic.gui")

# 主区域模型落盘时写入 config.yaml 的说明注释（含旧 roi.regions 迁移场景）
PRIMARY_MIGRATION_NOTES = [
    "  # ── 唯一主区域（primary: true）─────────────────────────────────",
    "  # 全系统有且仅有一个主区域：承担计数、拥挤度、热力图与告警，类别固定为 all；",
    "  # 其余区域是附加区域，只做各自进出记录（zone_events/zone_summary）与分文件夹截图。",
    "  # 旧 roi.regions 若存在，仅作兼容兜底，不再与 zones 并列生效。",
]


# 支持的视频文件后缀（与 pipeline.VIDEO_SUFFIXES 保持一致）
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".m4v", ".mpg", ".mpeg", ".ts"}

# 用于识别「主区域模型」说明注释的特征片段（写入时先剔除，避免重复堆叠）
_PRIMARY_NOTE_MARKERS = (
    "唯一主区域",
    "全系统有且仅有一个主区域",
    "其余区域是附加区域",
    "旧 roi.regions",
    "由旧 roi.regions 自动迁移",
)


def _is_primary_note(line: str) -> bool:
    """判断某行是否为「主区域模型」说明注释。"""
    text = str(line or "").strip()
    if not text.startswith("#"):
        return False
    return any(marker in text for marker in _PRIMARY_NOTE_MARKERS)


VIDEO_FILETYPES = [
    ("视频文件", "*.mp4 *.avi *.mov *.mkv *.flv *.wmv *.m4v *.mpg *.mpeg *.ts"),
    ("所有文件", "*.*"),
]

# ---- 配色与字体：统一引用 src.theme 的设计 token（禁止散落硬编码色值） ----
FONT_UI = str(FONTS["family"])
BG = COLORS["window"]
CARD = COLORS["card"]
CARD_BG = COLORS["card"]
CARD_ALT = COLORS["card_alt"]
CARD_ALT_2 = COLORS["card_alt_2"]
BORDER = COLORS["border"]
# 分隔条握把：常驻态也要清晰可见 —— 底槽比窗口底色深一档，胶囊握把深于次文字
LANE = COLORS["splitter_lane"]
LANE_ACTIVE = COLORS["splitter_lane_active"]
GRIP = COLORS["splitter_grip"]
LINE_CARD = COLORS["line_card"]
LINE_INNER = COLORS["line_inner"]
STAGE_BG = COLORS["stage"]
# 画面深底：全屏唯一的暗区，视频画面靠它成为视觉落点
STAGE_DARK = COLORS["stage_dark"]
STAGE_DARK_TEXT = COLORS["stage_dark_text"]
STAGE_DARK_ACCENT = COLORS["accent"]
TEXT_DARK = COLORS["text"]
TEXT_MUTED = COLORS["text_muted"]
TEXT_FAINT = COLORS["text_faint"]
ACCENT = COLORS["accent"]
ACCENT_SOFT = COLORS["accent_soft"]
ACCENT_HOVER = COLORS["accent_hover"]
ACCENT_ACTIVE = COLORS["accent_active"]
ON_ACCENT = COLORS["on_accent"]
OK_GREEN = COLORS["success"]
WARN_RED = COLORS["danger"]
WARN_YELLOW = COLORS["warning"]
DISABLED_BG = COLORS["disabled_bg"]
DISABLED_FG = COLORS["disabled_text"]
SHADOW = COLORS["shadow"]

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
        head.pack(fill="x", padx=pad, pady=(pad, 0))
        tk.Label(head, text=title, bg=surface, fg=TEXT_DARK, font=FONTS["section"],
                 anchor="w").pack(side="left")
    if subtitle:
        # 说明文字独占一行：标题一行、说明一行，窄栏里也不会被标题挤到只剩半句
        lbl_sub = tk.Label(card, text=subtitle, bg=surface, fg=TEXT_FAINT,
                           font=FONTS["meta"], anchor="w", justify="left")
        lbl_sub.pack(fill="x", padx=pad, pady=(SPACING["xs"] if title else 0, 0))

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
        self._radius = 10.0 if radius is None else radius
        self._font = font or (FONTS["body_bold"] if kind == "primary" else FONTS["meta_bold"])
        self._surface = bg or CARD_BG
        self.configure(cursor="hand2")
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Configure>", lambda _e: self._redraw())
        # 建窗阶段尺寸未定时先按请求尺寸画一次，映射完成后再补一次，避免按钮空白
        self.after_idle(self._redraw)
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
        """返回 (填充色, 文字色, 描边色)。浅色主题：白底描边为主，强调色只负责聚焦。"""
        if self._state != "normal":
            return DISABLED_BG, DISABLED_FG, LINE_CARD
        if self._kind == "primary":
            if self._pressed:
                fill = ACCENT_ACTIVE
            elif self._hover:
                fill = ACCENT_HOVER
            else:
                fill = ACCENT
            return fill, ON_ACCENT, fill
        if self._kind == "ghost":
            # 轻按钮：默认与卡片同底（仅文字着色），hover 浮出极浅底色与强调色文字
            if self._pressed:
                return CARD_ALT_2, (self._hover_color or ACCENT_ACTIVE), LINE_INNER
            if self._hover:
                return CARD_ALT, (self._hover_color or ACCENT), LINE_CARD
            return self._surface, TEXT_MUTED, self._surface
        # secondary 次要按钮：浅灰底「安静的实体块」，不画描边——
        # 白卡片上再套一圈边框会显出一堆空盒子；hover 才提亮一档并淡淡描边
        if self._pressed:
            return CARD_ALT_2, ACCENT_ACTIVE, BORDER
        if self._hover:
            return CARD_ALT_2, TEXT_DARK, BORDER
        return CARD_ALT, TEXT_DARK, CARD_ALT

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
        # 圆角随高度自适应（按钮偏矮时收窄，避免半圆退化成胶囊而失去边缘）
        radius = max(3.0, min(float(self._radius), height / 2.0 - 1.0))
        # 主按钮加一层 2px 柔和投影，浅色底上更有立体感（其余按钮保持干净）
        if self._kind == "primary" and self._state != "disabled":
            _round_rect(self, 1.5, 2.5, width - 1.5, height + 0.5, radius,
                        fill=SHADOW, outline=SHADOW, width=1)
        _round_rect(self, 0.5, 0.5, width - 0.5, height - 0.5, radius,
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


class MetricBox(tk.Canvas):
    """指标砖：白色圆角底 + 上排小号标签 + 下排大号数值（可选一行明细）。"""

    def __init__(self, master: tk.Misc, label: str, variable: tk.Variable,
                 accent: Optional[str] = None, bg: Optional[str] = None) -> None:
        self._surface = bg or CARD_BG
        self._label = label
        self._variable = variable
        self._accent = accent or TEXT_DARK
        self._detail: Optional[tk.Variable] = None
        self._photo: Optional[ImageTk.PhotoImage] = None
        pad = int(SPACING["sm"])
        line_meta = tkfont.Font(font=FONTS["meta"]).metrics("linespace")
        line_num = tkfont.Font(font=FONTS["num"]).metrics("linespace")
        super().__init__(master, width=150, height=pad * 2 + line_meta + 2 + line_num,
                         bg=self._surface, highlightthickness=0, bd=0, takefocus=0)
        variable.trace_add("write", lambda *_a: self._sync_value())
        self.bind("<Configure>", lambda _e: self._redraw())

    def add_detail(self, variable: tk.Variable) -> "MetricBox":
        self._detail = variable
        variable.trace_add("write", lambda *_a: self._redraw())
        self._redraw()
        return self

    # -- 内部 -------------------------------------------------------- #
    def _sync_value(self) -> None:
        if self._detail is not None:
            # 高度会随明细行变化，整体重绘更稳妥
            self._redraw()
            return
        try:
            self.itemconfigure("metric_value", text=self._variable.get())
        except tk.TclError:
            pass

    def _redraw(self) -> None:
        width = int(self.winfo_width())
        height = int(self.winfo_height())
        if width < 32 or height < 24:
            return
        pad = int(SPACING["sm"])
        image = glass.rounded_rect(width, height, int(RADIUS["md"]), "#FFFFFF", LINE_CARD)
        self._photo = ImageTk.PhotoImage(image)
        self.delete("all")
        self.create_image(0, 0, anchor="nw", image=self._photo)
        label_item = self.create_text(pad, pad, anchor="nw", text=self._label,
                                      fill=TEXT_FAINT, font=FONTS["meta"],
                                      width=max(width - pad * 2, 40))
        box = self.bbox(label_item)
        top = (box[3] + 2) if box else pad + 18
        self.create_text(pad, top, anchor="nw", text=self._variable.get(),
                         fill=self._accent, font=FONTS["num"], tags=("metric_value",))
        if self._detail is not None:
            self.create_text(pad, height - pad // 2, anchor="sw",
                             text=self._detail.get(), fill=TEXT_FAINT, font=FONTS["meta"])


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
            # +12 是留给中文字形的左右余量：微软雅黑在 150% 缩放下宽度会把胶囊顶满，
            # 不留余量时文字会溢出圆角底
            self.configure(width=max(self._measure() + 2 * int(self._pad[0]) + 12, 56),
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
        # configure(width=...) 之后 winfo_width 会滞后一帧，按文字实际宽度兜底，
        # 避免等级文字刚变长时溢出胶囊
        width = max(width, self._measure() + 2 * int(self._pad[0]) + 12, 56)
        height = self.winfo_height()
        if height <= 1:
            height = self._height
        _round_rect(self, 0.5, 0.5, width - 0.5, height - 0.5, RADIUS["pill"],
                    fill=self._fill, outline=self._fill)
        self.create_text(width / 2.0, height / 2.0, text=self._text,
                         fill=self._fg, font=self._font)


# ---------------------------------------------------------------------- #
# 可拖拽分隔条
# ---------------------------------------------------------------------- #
class SplitterHandle(tk.Canvas):
    """通用可拖拽分隔条。

    axis="x"：竖向细条，鼠标左右拖动（用于左栏 | 视频模块 | 右栏 之间改栏宽）；
    axis="y"：横向细条，鼠标上下拖动（用于视频模块与拥堵状态卡之间改高度）。

    拖动位移以「按下点」为基准换算成 delta 交给宿主窗口处理，因此拖动过程中
    不会因为自身位置随布局移动而抖动；悬停 / 拖动时线条变强调色。
    """

    def __init__(self, master: tk.Misc, axis: str, size: int,
                 on_press: Optional[Callable[[], None]] = None,
                 on_drag: Optional[Callable[[int], None]] = None,
                 on_release: Optional[Callable[[], None]] = None) -> None:
        drag_horizontal = axis == "x"
        super().__init__(master, bg=BG, highlightthickness=0, bd=0,
                         width=int(size), height=int(size),
                         cursor="sb_h_double_arrow" if drag_horizontal
                         else "sb_v_double_arrow")
        self._axis = axis
        self._size = int(size)
        self._on_press = on_press
        self._on_drag = on_drag
        self._on_release = on_release
        self._press_pos: Optional[int] = None
        self._active = False
        self.bind("<Enter>", lambda _event: self._set_active(True))
        self.bind("<Leave>", lambda _event: self._set_active(False))
        self.bind("<ButtonPress-1>", self._handle_press, add="+")
        self.bind("<B1-Motion>", self._handle_drag, add="+")
        self.bind("<ButtonRelease-1>", self._handle_release, add="+")
        self.bind("<Configure>", self._handle_configure, add="+")

    # -- 内部 -------------------------------------------------------- #
    def _pointer(self) -> int:
        """当前指针在该拖动方向上的屏幕坐标（屏幕坐标不受布局位移影响）。"""
        if self._axis == "x":
            return int(self.winfo_pointerx())
        return int(self.winfo_pointery())

    def _handle_press(self, _event: Any = None) -> None:
        self._press_pos = self._pointer()
        self._set_active(True)
        if self._on_press is not None:
            self._on_press()

    def _handle_drag(self, _event: Any = None) -> None:
        if self._press_pos is None:
            return
        delta = self._pointer() - self._press_pos
        if self._on_drag is not None:
            self._on_drag(delta)

    def _handle_release(self, _event: Any = None) -> None:
        self._press_pos = None
        try:
            px, py = self.winfo_pointerx(), self.winfo_pointery()
            inside = (self.winfo_rootx() <= px <= self.winfo_rootx() + self.winfo_width()
                      and self.winfo_rooty() <= py <= self.winfo_rooty() + self.winfo_height())
        except tk.TclError:
            inside = False
        self._set_active(inside)
        if self._on_release is not None:
            self._on_release()

    def _handle_configure(self, _event: Any = None) -> None:
        self._paint()

    def _set_active(self, active: bool) -> None:
        if self._active == bool(active):
            return
        self._active = bool(active)
        self._paint()

    def _paint(self) -> None:
        """绘制「底槽 + 胶囊握把 + 握把圆点」。

        静止态即完整呈现三件套，用户不用悬停也能看出这里可以拖：
        底槽比窗口底色深一档勾出可拖区域，深灰胶囊给出明确抓握点，白点让胶囊更像把手。
        悬停 / 拖动时整体换成强调色，作为反馈。
        """
        try:
            self.delete("all")
            width = int(self.winfo_width())
            height = int(self.winfo_height())
        except tk.TclError:
            return
        if width <= 1 or height <= 1:
            return
        lane = LANE_ACTIVE if self._active else LANE
        grip = ACCENT if self._active else GRIP
        try:
            self.configure(bg=lane)
        except tk.TclError:
            pass
        self.create_rectangle(0, 0, width, height, fill=lane, outline=lane, width=0)
        if self._axis == "x":
            cx = width / 2.0
            cy = height / 2.0
            bar = min(64.0, max(32.0, height * 0.11))
            if height < bar + SPACING["md"] * 2:
                bar = max(18.0, height - SPACING["md"] * 2)
            self.create_line(cx, cy - bar / 2.0, cx, cy + bar / 2.0,
                             fill=grip, width=6, capstyle="round")
            for k in (-1, 0, 1):
                y = cy + k * (bar / 6.0)
                self.create_oval(cx - 1.4, y - 1.4, cx + 1.4, y + 1.4,
                                 fill=ON_ACCENT, outline=ON_ACCENT)
        else:
            cy = height / 2.0
            cx = width / 2.0
            bar = min(64.0, max(32.0, width * 0.11))
            if width < bar + SPACING["md"] * 2:
                bar = max(18.0, width - SPACING["md"] * 2)
            self.create_line(cx - bar / 2.0, cy, cx + bar / 2.0, cy,
                             fill=grip, width=6, capstyle="round")
            for k in (-1, 0, 1):
                x = cx + k * (bar / 6.0)
                self.create_oval(x - 1.4, cy - 1.4, x + 1.4, cy + 1.4,
                                 fill=ON_ACCENT, outline=ON_ACCENT)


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
        # 圆点用 Canvas 绘制，避免不同字体下 ● 的字形/大小不一致
        dot = tk.Canvas(self._title_box, width=8, height=8, bg=CARD_BG,
                        highlightthickness=0, bd=0)
        dot.pack(side="left", pady=(2, 0))
        dot.create_oval(0.5, 0.5, 7.5, 7.5, fill=ACCENT, outline=ACCENT)
        tk.Label(self._title_box, text=title, anchor="w", bg=CARD_BG, fg=TEXT_MUTED,
                 font=FONTS["meta_bold"]).pack(side="left", padx=(SPACING["xs"], 0))

        self._image_label = tk.Label(self, text=placeholder, bg=STAGE_DARK, fg=STAGE_DARK_TEXT,
                                     font=FONTS["body"], bd=0, anchor="center",
                                     justify="center")
        self._image_label.pack(fill="both", expand=True, padx=SPACING["sm"],
                               pady=(0, SPACING["sm"]))
        self._image_label.bind("<Configure>", self._on_configure)

        # 画面角标（如「识别区域：4 顶点」），以子控件方式浮在画面左下角
        self._badge_var = tk.StringVar(value="")
        self._badge_label = tk.Label(self._image_label, textvariable=self._badge_var,
                                     bg=STAGE_DARK, fg=STAGE_DARK_ACCENT, font=FONTS["meta_bold"],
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
            # 允许放大：画面尽量铺满可用区域（上限 3 倍，避免过度插值导致明显糊化）
            ratio = min(width / float(max(src_w, 1)), height / float(max(src_h, 1)), 3.0)
            if abs(ratio - 1.0) > 1e-3:
                size = (max(int(src_w * ratio), 1), max(int(src_h * ratio), 1))
                interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_LINEAR
                small = cv2.resize(frame, size, interpolation=interp)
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
        self._init_zone_state()
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        # 下拉框弹出列表只能通过 option 数据库着色。
        # 字体族名含空格，必须用 {} 包裹成单个 Tcl 列表元素，否则 Tk 会把
        # "Microsoft YaHei UI 10" 解析成「族名=Microsoft / 字号=YaHei」，
        # 创建 popdown 时抛 "expected integer but got YaHei"，导致下拉根本打不开。
        body_size = FONTS["body"][1] if isinstance(FONTS["body"], tuple) else 10
        combo_font = "{{{0}}} {1}".format(FONT_UI, body_size)
        for pattern, value in (
            ("*TCombobox*Listbox.background", CARD_ALT),
            ("*TCombobox*Listbox.foreground", TEXT_DARK),
            ("*TCombobox*Listbox.selectBackground", ACCENT),
            ("*TCombobox*Listbox.selectForeground", ON_ACCENT),
            ("*TCombobox*Listbox.font", combo_font),
        ):
            self.option_add(pattern, value)

        # 输入框 / 数值框：统一扁平细边框（1px BORDER + 底色 CARD_ALT），无外凸高亮边，
        # 聚焦时仅描边变强调色，禁用态整体灰化（ttk 无真圆角，用 1px 直边框 + 等高内边距近似 RADIUS["sm"] 的克制观感）
        for entry_style in ("Dark.TEntry", "Dark.TSpinbox"):
            style.configure(entry_style, font=FONTS["body"], fieldbackground="#FFFFFF",
                            background="#FFFFFF", foreground=TEXT_DARK, insertcolor=TEXT_DARK,
                            bordercolor=LINE_CARD, lightcolor="#FFFFFF", darkcolor="#FFFFFF",
                            borderwidth=1, relief="flat", arrowcolor=TEXT_MUTED,
                            padding=(SPACING["sm"], SPACING["xs"]))
            style.map(entry_style,
                      bordercolor=[("focus", ACCENT), ("disabled", BORDER)],
                      fieldbackground=[("disabled", DISABLED_BG), ("readonly", "#FFFFFF")],
                      foreground=[("disabled", DISABLED_FG), ("readonly", TEXT_DARK)],
                      background=[("disabled", DISABLED_BG)],
                      arrowcolor=[("disabled", DISABLED_FG), ("active", ACCENT)])
        style.configure("Dark.TCombobox", font=FONTS["body"], fieldbackground="#FFFFFF",
                        background="#FFFFFF", foreground=TEXT_DARK, bordercolor=LINE_CARD,
                        lightcolor="#FFFFFF", darkcolor="#FFFFFF", arrowcolor=TEXT_MUTED,
                        borderwidth=1, relief="flat", padding=(SPACING["sm"], 5))
        style.map("Dark.TCombobox",
                  fieldbackground=[("disabled", DISABLED_BG), ("readonly", "#FFFFFF")],
                  background=[("readonly", "#FFFFFF"), ("active", CARD_ALT_2),
                              ("disabled", DISABLED_BG)],
                  foreground=[("disabled", DISABLED_FG), ("readonly", TEXT_DARK)],
                  bordercolor=[("focus", ACCENT), ("disabled", BORDER)],
                  arrowcolor=[("disabled", DISABLED_FG), ("active", ACCENT),
                              ("pressed", ACCENT_ACTIVE)])

        # 进度条
        style.configure("Dark.Horizontal.TProgressbar", thickness=8, troughcolor=CARD_ALT,
                        background=ACCENT, bordercolor=ACCENT, lightcolor=ACCENT,
                        darkcolor=ACCENT)

        # 滚动条：细扁浅色（宽 10，白色卡片上一道浅灰滑块）
        style.configure("Dark.Vertical.TScrollbar", width=LAYOUT["scrollbar"], arrowsize=0,
                        gripcount=0, background=BORDER, darkcolor=BORDER,
                        lightcolor=BORDER, troughcolor=CARD_BG, bordercolor=CARD_BG,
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
        # 皮肤层：渐变 + 光斑背景铺满窗口，所有面板以玻璃卡片的形式浮在它上面
        self._skin = glass.Skin(self, BACKDROP_TOP, BACKDROP_MID, BACKDROP_BOTTOM)

        # 五列布局：左栏 | 竖向分隔条 | 中栏(视频模块) | 竖向分隔条 | 右栏
        # 左右栏 weight=0 只吃自身宽度，中栏 weight=1 独占全部剩余宽度与窗口缩放增量；
        # 两条竖向分隔条可用鼠标拖动，实时改变左 / 右栏宽度，从而改变视频模块的横向占比。
        self._panel_widths: Tuple[int, int] = (0, 0)
        self._left_wrap_labels: List[tk.Misc] = []
        # 用户拖动后的自定义栏宽（None 表示仍走按窗口宽度比例的默认分配）
        self._user_left_width: Optional[int] = None
        self._user_right_width: Optional[int] = None
        self._splitter_size = int(LAYOUT["splitter_size"])
        self._drag_base: Optional[int] = None

        left_width, right_width = self._resolve_panel_widths()
        gap = int(LAYOUT["shell_gap"])
        self.columnconfigure(0, weight=0, minsize=left_width)
        self.columnconfigure(1, weight=0, minsize=self._splitter_size)
        self.columnconfigure(2, weight=1, minsize=int(LAYOUT["center_min"]))
        self.columnconfigure(3, weight=0, minsize=self._splitter_size)
        self.columnconfigure(4, weight=0, minsize=right_width)
        self.rowconfigure(1, weight=1)

        self._build_header()

        radius = int(LAYOUT["card_radius"])
        pad = int(LAYOUT["card_pad"])
        margin = int(LAYOUT["card_margin"])

        # 左栏：参数与操作全部收进一张玻璃卡
        card_left = self._make_card(radius, pad, margin)
        self._left_container = card_left
        self._build_left_panel(card_left.body).pack(fill="both", expand=True)
        card_left.grid(row=1, column=0, sticky="nsew", padx=(gap, 0))

        # 左栏与中栏之间的竖向分隔条：拖动改左栏宽度
        self.splitter_left = SplitterHandle(
            self, axis="x", size=self._splitter_size,
            on_press=lambda: self._on_splitter_press("left"),
            on_drag=lambda delta: self._on_splitter_drag("left", delta),
            on_release=self._on_splitter_release)
        self.splitter_left.grid(row=1, column=1, sticky="ns")

        # 中栏：画面 + 拥堵状态
        card_center = self._make_card(radius, pad, margin)
        self._build_center_panel(card_center.body).pack(fill="both", expand=True)
        card_center.grid(row=1, column=2, sticky="nsew")

        # 中栏与右栏之间的竖向分隔条：拖动改右栏宽度
        self.splitter_right = SplitterHandle(
            self, axis="x", size=self._splitter_size,
            on_press=lambda: self._on_splitter_press("right"),
            on_drag=lambda delta: self._on_splitter_drag("right", delta),
            on_release=self._on_splitter_release)
        self.splitter_right.grid(row=1, column=3, sticky="ns")

        # 右栏：检测记录 / 运行日志
        card_right = self._make_card(radius, pad, margin)
        self._right_container = card_right
        self._build_right_panel(card_right.body).pack(fill="both", expand=True)
        card_right.grid(row=1, column=4, sticky="nsew", padx=(0, gap))

        # 底部提示条：同样是玻璃材质，作为状态信息的一条"薄卡"
        card_footer = glass.GlassCard(
            self, self._skin, BG, radius=int(RADIUS["md"]),
            pad=int(SPACING["sm"]), margin=margin,
            width=1, height=margin * 2 + int(SPACING["xl"]) + int(SPACING["xs"]))
        card_footer.grid(row=2, column=0, columnspan=5, sticky="we",
                         padx=gap, pady=(0, gap))
        footer = card_footer.body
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
        # 首次布局完成后再压一次背景与卡片，避免启动瞬间闪白
        self.after(120, self._refresh_skin)

    def _make_card(self, radius: int, pad: int, margin: int,
                   height: Optional[int] = None) -> "glass.GlassCard":
        """建一张玻璃卡片；宽高请求值置 1，避免撑大所在栅格列。"""
        return glass.GlassCard(self, self._skin, BG, radius=radius, pad=pad,
                               margin=margin, width=1, height=height or 1)

    def _refresh_skin(self) -> None:
        skin = getattr(self, "_skin", None)
        if skin is not None:
            skin.refresh()

    # ------------------------------------------------------------------ #
    # 自适应布局：栏宽 / 文本换行 / 表格列宽全部跟随窗口尺寸（常量集中在 theme.LAYOUT）
    # ------------------------------------------------------------------ #
    def _resolve_panel_widths(self, total: Optional[int] = None) -> Tuple[int, int]:
        """解析左右栏宽度。

        默认：左栏 = clamp(宽 × left_ratio, left_min, left_max)，右栏同理，中栏吃全部剩余宽度；
        用户拖动过分隔条后：按用户自定义的像素宽度取值，只保留「最小宽度 / 最多占比 / 给中栏留够
        center_min 空间」三重保护，不再被 left_max / right_max 锁死，因此视频模块可以自由变宽变窄。
        """
        width = int(total or 0)
        if width <= 1:
            width = int(self.winfo_width())
        if width <= 1:
            width = int(self.winfo_screenwidth() * float(LAYOUT["window_ratio_w"]))
        left_min = int(LAYOUT["left_drag_min"])
        right_min = int(LAYOUT["right_drag_min"])
        # 两条分隔条 + 中栏最小宽度占掉的空间，其余才能在左右栏之间分配
        budget = max(left_min + right_min,
                     width - self._splitter_size * 2 - int(LAYOUT["center_min"]))
        left_cap = max(left_min, min(int(round(width * float(LAYOUT["left_drag_max_ratio"]))),
                                     budget - right_min))
        right_cap = max(right_min, min(int(round(width * float(LAYOUT["right_drag_max_ratio"]))),
                                       budget - left_min))
        user_left = getattr(self, "_user_left_width", None)
        user_right = getattr(self, "_user_right_width", None)
        if user_left is not None:
            left = max(left_min, min(int(user_left), left_cap))
        else:
            left = max(int(LAYOUT["left_min"]),
                       min(int(LAYOUT["left_max"]),
                           int(round(width * float(LAYOUT["left_ratio"])))))
        if user_right is not None:
            right = max(right_min, min(int(user_right), right_cap))
        else:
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
        # 窗口高度变化后重新夹紧状态卡高度，保证视频区不低于 video_min_height
        self._measure_state_natural()
        self._set_state_height(int(getattr(self, "_state_height", 0)))

    def _apply_panel_widths(self, total: Optional[int] = None) -> None:
        widths = self._resolve_panel_widths(total)
        self._panel_widths = widths
        left, right = widths
        # 五列布局中：0 = 左栏、2 = 中栏、4 = 右栏（1/3 为可拖动分隔条）
        self.columnconfigure(0, minsize=left)
        self.columnconfigure(4, minsize=right)
        # 同步容器请求宽度，保证栏宽严格按拖动结果生效而不是被内容撑开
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

    # ------------------------------------------------------------------ #
    # 可拖拽分隔条：左栏宽度 / 右栏宽度 / 拥堵状态卡高度全部交给用户自定义
    # ------------------------------------------------------------------ #
    def _on_splitter_press(self, side: str) -> None:
        """记录拖动起点对应的基准尺寸（此后 delta 都以这一刻为参照）。"""
        if side == "left":
            self._drag_base = int(self._panel_widths[0])
        elif side == "right":
            self._drag_base = int(self._panel_widths[1])
        else:
            self._drag_base = int(getattr(self, "_state_height", 0))

    def _on_splitter_release(self) -> None:
        self._drag_base = None

    def _on_splitter_drag(self, side: str, delta: int) -> None:
        """按拖动位移实时更新对应尺寸；越界时自动夹紧。"""
        if self._drag_base is None:
            self._on_splitter_press(side)
        base = int(self._drag_base or 0)
        if side == "left":
            self._user_left_width = base + int(delta)
            self._apply_panel_widths()
        elif side == "right":
            self._user_right_width = base - int(delta)
            self._apply_panel_widths()
        else:
            self._set_state_height(base - int(delta))

    def _state_limits(self) -> Tuple[int, int]:
        """状态卡高度上下限：下限保证标题行 + 主判据指标完整，上限给视频区留够 video_min_height。"""
        min_height = self._state_baseline_height()
        area = getattr(self, "_center_area", None)
        total = 0
        if area is not None:
            try:
                total = int(area.winfo_height())
            except tk.TclError:
                total = 0
        if total > 1:
            max_height = max(min_height,
                             total - self._splitter_size - int(LAYOUT["video_min_height"]))
        else:
            max_height = min_height
        return min_height, max_height

    def _set_state_height(self, height: int) -> None:
        """设置中栏下方拥堵状态卡高度（越界自动夹到上下限内）。"""
        if getattr(self, "_center_area", None) is None:
            return
        min_height, max_height = self._state_limits()
        new_height = max(min_height, min(int(height), max_height))
        if new_height == int(getattr(self, "_state_height", -1)):
            return
        self._state_height = new_height
        self._apply_state_height(new_height)

    def _apply_state_height(self, height: int) -> None:
        area = getattr(self, "_center_area", None)
        wrap = getattr(self, "_state_wrap", None)
        if area is None or wrap is None:
            return
        try:
            wrap.configure(height=int(height))
            area.rowconfigure(3, minsize=int(height))
        except tk.TclError:
            pass
        self._fit_state_card(int(height))

    def _state_baseline_height(self) -> int:
        """标题行 + 主判据指标两块的固有高度之和（卡片最矮也不能低于它）。"""
        blocks = getattr(self, "_state_blocks", None) or []
        total = self._state_card_padding() + SPACING["sm"]
        for index in range(min(2, len(blocks))):
            total += self._state_block_height(index)
        return int(total)

    def _state_card_padding(self) -> int:
        """卡片外框 + 内边距占掉的纵向高度（卡片总高与内容区高度之差），缓存历史最大值。"""
        card = getattr(self, "_state_card", None)
        body = getattr(self, "_state_body", None)
        pad = 0
        if card is not None and body is not None:
            try:
                pad = max(0, int(card.winfo_reqheight()) - int(body.winfo_reqheight()))
            except tk.TclError:
                pad = 0
        self._state_pad = max(int(getattr(self, "_state_pad", 0)), pad)
        return int(self._state_pad)

    def _state_block_height(self, index: int) -> int:
        """取第 index 块的固有高度；缓存历史最大值，避免卡片被压矮后 reqheight 变小造成连环收缩。"""
        blocks = getattr(self, "_state_blocks", None) or []
        if not (0 <= index < len(blocks)):
            return 0
        widget, kwargs = blocks[index]
        try:
            request = int(widget.winfo_reqheight())
        except tk.TclError:
            request = 0
        padding = kwargs.get("pady")
        if isinstance(padding, tuple):
            request += sum(int(item) for item in padding)
        elif padding:
            request += int(padding) * 2
        cache = getattr(self, "_state_block_reqs", None)
        if cache is None:
            cache = {}
            self._state_block_reqs = cache
        if widget.winfo_manager():
            cache[index] = max(int(cache.get(index, 0)), request)
        return max(int(cache.get(index, 0)), request if widget.winfo_manager() else 0)

    def _fit_state_card(self, height: int) -> None:
        """卡片被拖矮时从下往上依次收起「运行进度条 / 运行进度指标 / 辅助参考」，避免任何区块被压成一条缝。"""
        blocks = getattr(self, "_state_blocks", None)
        if not blocks or not getattr(self, "_state_locked", False):
            return
        budget = int(height) - self._state_card_padding()
        used = SPACING["sm"]
        visible: List[int] = []
        for index in range(len(blocks)):
            need = self._state_block_height(index)
            if index < 2 or used + need <= budget:
                used += need
                visible.append(index)
        if tuple(visible) == getattr(self, "_state_visible", ()):
            return
        self._state_visible = tuple(visible)
        for widget, _ in blocks:
            try:
                if widget.winfo_manager():
                    widget.pack_forget()
            except tk.TclError:
                pass
        anchor: Optional[tk.Misc] = None
        for index in reversed(visible):
            widget, kwargs = blocks[index]
            try:
                if anchor is None:
                    widget.pack(**kwargs)
                else:
                    widget.pack(before=anchor, **kwargs)
            except tk.TclError:
                pass
            anchor = widget

    def _measure_state_natural(self) -> None:
        """初始化阶段按状态卡自然高度定高（保证不裁切内容）；锁定后高度只由用户拖动决定。"""
        card = getattr(self, "_state_card", None)
        if card is None or getattr(self, "_state_locked", False):
            return
        try:
            natural = int(card.winfo_reqheight())
        except tk.TclError:
            return
        if natural > int(getattr(self, "_state_natural_height", 0) or 0):
            self._state_natural_height = natural
        target = max(int(getattr(self, "_state_height", 0)), natural)
        if target == int(getattr(self, "_state_height", -1)):
            return
        self._state_height = target
        self._apply_state_height(target)

    def _lock_state_height(self) -> None:
        """首次布局稳定后度量一次完整内容并锁定高度；此后高度只由用户拖动分隔条决定。"""
        self._measure_state_natural()
        card = getattr(self, "_state_card", None)
        if card is not None:
            try:
                self._state_pad = max(int(getattr(self, "_state_pad", 0)),
                                      max(0, int(card.winfo_reqheight())
                                          - int(self._state_body.winfo_reqheight())))
            except (tk.TclError, AttributeError):
                pass
            blocks = getattr(self, "_state_blocks", None) or []
            cache = getattr(self, "_state_block_reqs", None)
            if cache is None:
                cache = {}
                self._state_block_reqs = cache
            for index, (widget, kwargs) in enumerate(blocks):
                request = 0
                try:
                    request = int(widget.winfo_reqheight())
                except tk.TclError:
                    request = 0
                padding = kwargs.get("pady")
                if isinstance(padding, tuple):
                    request += sum(int(item) for item in padding)
                elif padding:
                    request += int(padding) * 2
                cache[index] = max(int(cache.get(index, 0)), request)
        self._state_locked = True
        # 用逐块度量结果校正自然高度：避免测量时隙导致卡片比完整内容少几个像素而误收起最后一块
        cache = getattr(self, "_state_block_reqs", None) or {}
        blocks = getattr(self, "_state_blocks", None) or []
        need = self._state_card_padding() + SPACING["sm"] + sum(int(cache.get(i, 0))
                                                                for i in range(len(blocks)))
        target = max(int(getattr(self, "_state_height", 0)), int(need))
        self._state_natural_height = target
        if target != int(getattr(self, "_state_height", -1)):
            self._state_height = target
            self._apply_state_height(target)
        self._fit_state_card(int(getattr(self, "_state_height", 0)))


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
        """检测记录表列宽按右栏宽度比例分配（已移除「截图」列），右栏变窄时不会出现横向裁切。"""
        avail = max(int(LAYOUT["right_min"]) - int(LAYOUT["table_gutter"]),
                    int(right_width) - int(LAYOUT["table_gutter"]))
        self._apply_table_column_widths(avail)

    def _apply_table_column_widths(self, avail: int) -> None:
        """按给定可视宽度重算四列列宽（比例取自 LAYOUT，保证中文字段留足字宽）。"""
        table = getattr(self, "table", None)
        if table is None:
            return
        col_min = int(LAYOUT["table_col_min"])
        plan = (("time", float(LAYOUT["table_col_time"])),
                ("event", float(LAYOUT["table_col_event"])),
                ("cls", float(LAYOUT["table_col_cls"])),
                ("count", float(LAYOUT["table_col_count"])))
        total_ratio = sum(ratio for _, ratio in plan) or 1.0
        widths = {key: max(col_min, int(round(avail * ratio / total_ratio)))
                  for key, ratio in plan}
        for key, width in widths.items():
            try:
                if int(table.column(key, "width")) == width:
                    continue
                table.column(key, width=width, minwidth=col_min)
            except tk.TclError:
                pass
        # 几何真正落定后再按实际表宽校准一次，避免合计宽度超出可视区造成横向裁切
        try:
            self.after_idle(self._clamp_table_widths)
        except tk.TclError:
            pass

    def _on_table_configure(self, event: Any = None) -> None:
        """表格宽度变化时按实际宽度重算列宽（变宽也要重新分配，不能只收缩）。"""
        table = getattr(self, "table", None)
        if table is None:
            return
        if getattr(event, "widget", None) is not table:
            return
        width = int(getattr(event, "width", 0) or 0) or int(table.winfo_width())
        if width <= 1:
            return
        self._apply_table_column_widths(width)
        self._clamp_table_widths()

    def _clamp_table_widths(self) -> None:
        """按 Treeview 的实际可视宽度回收列宽，保证四列完整可见、不出横向裁切。"""
        table = getattr(self, "table", None)
        if table is None:
            return
        try:
            keys = tuple(table["columns"])
            actual = int(table.winfo_width())
        except tk.TclError:
            return
        if not keys or actual <= 1:
            return
        widths = [int(table.column(key, "width")) for key in keys]
        overflow = sum(widths) - actual
        if overflow <= 0:
            return
        col_min = int(LAYOUT["table_col_min"])
        for idx in sorted(range(len(keys)), key=lambda i: widths[i], reverse=True):
            if overflow <= 0:
                break
            room = widths[idx] - col_min
            if room <= 0:
                continue
            cut = min(room, overflow)
            widths[idx] -= cut
            overflow -= cut
        for key, width in zip(keys, widths):
            try:
                table.column(key, width=width, minwidth=col_min)
            except tk.TclError:
                pass

    # ------------------------------------------------------------------ #
    # 自定义标题栏：应用名 + 运行状态 + 等级徽标 + 窗口按钮 + 拖拽 / 双击最大化
    # ------------------------------------------------------------------ #
    def _build_header(self) -> None:
        gap = int(LAYOUT["shell_gap"])
        margin = int(LAYOUT["card_margin"])
        card = glass.GlassCard(
            self, self._skin, BG, radius=int(LAYOUT["card_radius"]),
            pad=int(LAYOUT["card_pad"]), margin=margin,
            width=1, height=int(LAYOUT["titlebar"]) + margin * 2)
        card.grid(row=0, column=0, columnspan=5, sticky="we",
                  padx=gap, pady=(int(LAYOUT["shell_gap_top"]), 0))
        self._titlebar_card = card
        bar = card.body
        self._titlebar = bar
        bar.columnconfigure(1, weight=1)
        bar.rowconfigure(0, weight=1)

        brand = tk.Frame(bar, bg=BG)
        brand.grid(row=0, column=0, sticky="w")
        mark = tk.Canvas(brand, width=40, height=40, bg=BG, bd=0, highlightthickness=0)
        mark.pack(side="left", padx=(0, SPACING["md"]))
        self._paint_brand_mark(mark)
        name_box = tk.Frame(brand, bg=BG)
        name_box.pack(side="left")
        tk.Label(name_box, text=APP_TITLE, bg=BG, fg=TEXT_DARK,
                 font=FONTS["title"]).pack(anchor="w")
        sub_row = tk.Frame(name_box, bg=BG)
        sub_row.pack(anchor="w")
        tk.Label(sub_row, text=APP_SUBTITLE, bg=BG, fg=TEXT_FAINT,
                 font=FONTS["meta"]).pack(side="left")
        tk.Label(sub_row, text=" · ", bg=BG, fg=TEXT_FAINT,
                 font=FONTS["meta"]).pack(side="left")
        tk.Label(sub_row, textvariable=self.var_run_state, bg=BG, fg=TEXT_MUTED,
                 font=FONTS["meta_bold"]).pack(side="left")

        controls = tk.Frame(bar, bg=BG)
        controls.grid(row=0, column=2, sticky="e")
        self.badge_level = Pill(controls, height=30, bg=BG, font=FONTS["meta_bold"])
        self.badge_level.pack(side="right")
        self.badge_level.set("拥挤等级 —", fill=CARD_ALT, fg=TEXT_MUTED)
        # 窗口的最小化 / 最大化 / 关闭交给系统原生标题栏，避免同一功能出现两组按钮

        # 标题栏区域整体支持拖拽 / 双击最大化（Label / Frame 不会自动冒泡，逐个子控件绑定）
        self._drag_offset: Optional[Tuple[int, int]] = None
        self._bind_titlebar_drag(bar)
        self._bind_titlebar_drag(brand)

    def _paint_brand_mark(self, canvas: tk.Canvas) -> None:
        """左上角品牌标：蓝色圆形底 + 白色道路符号（纯 Canvas 绘制，不依赖图片）。"""
        canvas.delete("all")
        canvas.create_oval(0, 0, 40, 40, fill="#2F6BF0", outline="")
        canvas.create_oval(3, 3, 37, 37, fill="#4A8BFF", outline="")
        canvas.create_line(13, 31, 18, 11, fill="#FFFFFF", width=3, capstyle="round")
        canvas.create_line(27, 31, 22, 11, fill="#FFFFFF", width=3, capstyle="round")
        canvas.create_line(16, 25, 24, 25, fill="#FFFFFF", width=2, capstyle="round")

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
        """让系统原生标题栏配色跟随界面明暗（浅色界面用浅色标题栏）。"""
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

            def _luminance(value: str) -> float:
                r = int(value[1:3], 16) / 255.0
                g = int(value[3:5], 16) / 255.0
                b = int(value[5:7], 16) / 255.0
                return 0.2126 * r + 0.7152 * g + 0.0722 * b

            dark_ui = _luminance(COLORS["window"]) < 0.5
            # 20: DWMWA_USE_IMMERSIVE_DARK_MODE；35/36: 标题栏与文字色；34: 边框色
            attrs = [(20, ctypes.c_int(1 if dark_ui else 0)),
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
            LOGGER.debug("原生标题栏配色同步失败（不影响使用）", exc_info=True)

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

    def _build_left_panel(self, master: Optional[tk.Misc] = None) -> tk.Frame:
        panel = tk.Frame(master or self, bg=CARD_BG, bd=0, highlightthickness=0)
        panel.rowconfigure(1, weight=1)
        panel.columnconfigure(0, weight=1)

        head = tk.Frame(panel, bg=CARD_BG)
        head.grid(row=0, column=0, sticky="we", padx=SPACING["lg"],
                  pady=(SPACING["lg"], SPACING["sm"]))
        tk.Label(head, text="参数配置", bg=CARD_BG, fg=TEXT_DARK, font=FONTS["section"],
                 anchor="w").pack(side="left")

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
        # 三枚入口按钮：两列等宽栅格，第三枚跨两列铺满，右侧不留空缺占位
        buttons = tk.Frame(step1, bg=CARD_BG)
        buttons.pack(fill="x", padx=SPACING["md"], pady=(SPACING["xs"], 0))
        buttons.columnconfigure(0, weight=1, uniform="left_btn")
        buttons.columnconfigure(1, weight=1, uniform="left_btn")
        for index, (text, command, span) in enumerate((
            ("导入视频", self._choose_video, 1),
            ("摄像头", self._choose_camera, 1),
            ("视频文件夹", self._choose_folder, 2),
        )):
            button = RoundButton(buttons, text=text, command=command, kind="secondary",
                                 width=int(LAYOUT["left_btn_half"]), height=32,
                                 bg=CARD_BG)
            row = 0 if span == 1 else 1
            column = index if span == 1 else 0
            button.grid(row=row, column=column, columnspan=span, sticky="we",
                        padx=(SPACING["sm"] if (span == 1 and index == 1) else 0, 0),
                        pady=(0 if row == 0 else SPACING["sm"], 0))
        # 当前输入源提示：紧贴按钮下方单行展示，不再向下留白
        self.lbl_source = tk.Label(step1, textvariable=self.var_source, bg=CARD_BG, fg=TEXT_MUTED,
                                   font=FONTS["meta"], justify="left", anchor="w")
        # 卡片底边距提示文字固定 8px（SPACING 栅格），消除卡片底部悬空留白
        self.lbl_source.pack(fill="x", padx=SPACING["md"],
                             pady=(SPACING["sm"], SPACING["sm"] - 1))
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
        out_hint = tk.Label(step3, textvariable=self.var_output, bg=CARD_BG, fg=TEXT_FAINT,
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

        # 勾选「保存关键帧截图」后，每个计数 / 告警事件都会保存截图，不限制张数与间隔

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
        # 分段化：内层不再画卡片边框，只用「一条分隔线 + 留白」把 01/02/03 切成三段，
        # 视觉上是同一张长卡（外层左栏已有一圈描边，内层再加边框就成了三层线）
        wrapper = tk.Frame(parent, bg=CARD_BG, bd=0, highlightthickness=0)
        wrapper.pack(fill="x")
        if number != "01":
            tk.Frame(wrapper, bg=LINE_INNER, height=1).pack(
                fill="x", padx=SPACING["md"], pady=(SPACING["md"], 0))
        title_bar = tk.Frame(wrapper, bg=CARD_BG)
        title_bar.pack(fill="x", padx=SPACING["md"], pady=(SPACING["sm"], 0))
        # 分组标题：极细强调色竖条 + 标题（不画编号，避免「01/02/03」的向导感）
        tk.Frame(title_bar, bg=ACCENT, width=3, height=13).pack(side="left", pady=(3, 0))
        tk.Label(title_bar, text=title, bg=CARD_BG, fg=TEXT_DARK, font=FONTS["section"],
                 padx=SPACING["sm"]).pack(side="left")
        body = tk.Frame(wrapper, bg=CARD_BG)
        body.pack(fill="x")
        return body

    def _add_field(self, parent: tk.Misc, row: int, text: str) -> None:
        tk.Label(parent, text=text, bg=CARD_BG, fg=TEXT_DARK, font=FONTS["meta"],
                 anchor="w").grid(row=row, column=0, sticky="w", pady=SPACING["xs"],
                                  padx=(0, SPACING["sm"]))

    # -- 双联画面分隔条：拖动调宽 + 窗口缩放保持比例 -------------------- #
    def _on_split_press(self, event: Any = None) -> None:
        """按下时判断是否落在分隔条上，拖动期间暂停比例还原。"""
        paned = getattr(self, "videos_paned", None)
        if paned is None or event is None:
            return
        try:
            hit = paned.identify(event.x, event.y)
        except tk.TclError:
            return
        # 不同 Tk 版本下 identify 返回 (sash 序号, "sash") 元组或 "sash" 字符串
        part = hit[1] if isinstance(hit, tuple) and len(hit) > 1 else hit
        if part == "sash":
            self._split_dragging = True

    def _on_split_motion(self, _event: Any = None) -> None:
        """拖动过程中实时记录比例，避免释放事件丢失时比例回退。"""
        if getattr(self, "_split_dragging", False):
            self._remember_split_ratio()

    def _on_split_release(self, _event: Any = None) -> None:
        """松开后记录当前左右宽度比例，供后续窗口缩放沿用。"""
        if not getattr(self, "_split_dragging", False):
            return
        self._split_dragging = False
        self._remember_split_ratio()

    def _remember_split_ratio(self) -> None:
        """把当前两侧画面宽度折算成比例（0~1）。"""
        try:
            left = int(self.panel_source.winfo_width())
            right = int(self.panel_result.winfo_width())
        except (AttributeError, tk.TclError):
            return
        if left > 1 and right > 1:
            self._split_ratio = left / float(left + right)

    def _on_split_configure(self, event: Any = None) -> None:
        """容器尺寸变化：按已记录比例恢复分隔条位置。"""
        paned = getattr(self, "videos_paned", None)
        if paned is None:
            return
        if event is not None and getattr(event, "widget", None) is not paned:
            return
        try:
            width = int(paned.winfo_width())
        except tk.TclError:
            return
        if width <= 1 or width == getattr(self, "_split_last_width", 0):
            return
        self._split_last_width = width
        if getattr(self, "_split_dragging", False):
            self._sync_split_handle()
            return
        self.after_idle(self._apply_split_ratio)

    def _apply_split_ratio(self) -> None:
        """按 _split_ratio 摆放分隔条；布局未就绪时短暂重试，保证初始即 50/50。"""
        paned = getattr(self, "videos_paned", None)
        if paned is None or getattr(self, "_split_dragging", False):
            return
        try:
            total = int(paned.winfo_width())
        except tk.TclError:
            return
        if total <= 1:
            retry = int(getattr(self, "_split_retry", 0))
            if retry < 40:
                self._split_retry = retry + 1
                self.after(20, self._apply_split_ratio)
            return
        self._split_retry = 0
        try:
            spare = total - int(LAYOUT["split_sash"])
            pane_min = int(LAYOUT["video_min_width"])
            if spare <= pane_min * 2:
                return
            target = int(round(spare * float(getattr(self, "_split_ratio", 0.5))))
            target = max(pane_min, min(target, spare - pane_min))
            paned.sash_place(0, target, 0)
        except tk.TclError:
            return
        self._sync_split_handle()

    # -- 双联画面分隔条手柄（视觉可拖动提示） ---------------------------- #
    def _build_split_handle(self) -> None:
        """在分隔条上方叠加一个 Canvas，绘制竖向圆点组作为可拖动的手柄。"""
        sash = int(LAYOUT["split_sash"])
        handle = tk.Canvas(self.videos_paned, bg=BG, highlightthickness=0, bd=0,
                           width=sash, cursor="sb_h_double_arrow")
        # 手柄自身接管按下/拖动，避免被 PanedWindow 原生 sash 抢占
        handle.bind("<Enter>", self._on_handle_enter)
        handle.bind("<Leave>", self._on_handle_leave)
        handle.bind("<ButtonPress-1>", self._on_handle_press)
        handle.bind("<B1-Motion>", self._on_handle_drag)
        handle.bind("<ButtonRelease-1>", self._on_handle_release)
        handle.bind("<Configure>", self._on_handle_configure)
        self.split_handle = handle
        self._split_handle_active = False
        self._handle_press_x = 0
        self._handle_press_width = 0
        self._sync_split_handle()

    def _paint_split_handle(self) -> None:
        """绘制手柄图元：底槽 + 居中胶囊握把 + 三个圆点，静止态即可辨识、激活时整体强调色。"""
        handle = getattr(self, "split_handle", None)
        if handle is None:
            return
        try:
            handle.delete("all")
            width = max(int(handle.winfo_width()), int(LAYOUT["split_sash"]))
            height = int(handle.winfo_height())
        except tk.TclError:
            return
        if height <= 1:
            return
        active = bool(getattr(self, "_split_handle_active", False))
        lane = LANE_ACTIVE if active else LANE
        color = ACCENT if active else GRIP
        try:
            handle.configure(bg=lane)
        except tk.TclError:
            pass
        cx = width / 2.0
        # 底槽：把两张画面卡之间的间隙明确成「一条可拖的分隔条」，静止态也可见
        handle.create_rectangle(0, 0, width, height, fill=lane, outline=lane, width=0)
        # 居中胶囊握把 + 圆点：缩放到任何比例都能看出「这里可以拖」
        length = min(64.0, max(32.0, height * 0.11))
        if height < length + SPACING["md"] * 2:
            length = max(18.0, height - SPACING["md"] * 2)
        cy = height / 2.0
        handle.create_line(cx, cy - length / 2.0, cx, cy + length / 2.0,
                           fill=color, width=6, capstyle="round")
        for k in (-1, 0, 1):
            y = cy + k * (length / 6.0)
            handle.create_oval(cx - 1.4, y - 1.4, cx + 1.4, y + 1.4,
                               fill=ON_ACCENT, outline=ON_ACCENT)

    def _set_split_handle_active(self, active: bool) -> None:
        if bool(getattr(self, "_split_handle_active", False)) == bool(active):
            return
        self._split_handle_active = bool(active)
        self._paint_split_handle()

    def _on_handle_configure(self, _event: Any = None) -> None:
        self._paint_split_handle()

    def _on_handle_enter(self, _event: Any = None) -> None:
        self._set_split_handle_active(True)

    def _on_handle_leave(self, _event: Any = None) -> None:
        if getattr(self, "_split_dragging", False):
            return
        self._set_split_handle_active(False)

    def _on_handle_press(self, event: Any = None) -> None:
        self._split_dragging = True
        self._set_split_handle_active(True)
        self._handle_press_x = self.winfo_pointerx()
        try:
            self._handle_press_width = int(self.panel_source.winfo_width())
        except (AttributeError, tk.TclError):
            self._handle_press_width = 0

    def _on_handle_drag(self, _event: Any = None) -> None:
        """拖动手柄：换算成 sash 目标位置并限制两侧最小宽度。"""
        if not getattr(self, "_split_dragging", False):
            return
        paned = getattr(self, "videos_paned", None)
        if paned is None:
            return
        try:
            total = int(paned.winfo_width())
        except tk.TclError:
            return
        spare = total - int(LAYOUT["split_sash"])
        pane_min = int(LAYOUT["video_min_width"])
        if spare <= pane_min * 2:
            return
        delta = self.winfo_pointerx() - int(getattr(self, "_handle_press_x", 0))
        target = int(getattr(self, "_handle_press_width", 0)) + delta
        target = max(pane_min, min(target, spare - pane_min))
        try:
            paned.sash_place(0, target, 0)
        except tk.TclError:
            return
        self._remember_split_ratio()
        self._sync_split_handle()

    def _on_handle_release(self, event: Any = None) -> None:
        if getattr(self, "_split_dragging", False):
            self._split_dragging = False
            self._remember_split_ratio()
        self._sync_split_handle()
        handle = getattr(self, "split_handle", None)
        if handle is None:
            return
        try:
            px, py = self.winfo_pointerx(), self.winfo_pointery()
            inside = (handle.winfo_rootx() <= px <= handle.winfo_rootx() + handle.winfo_width()
                      and handle.winfo_rooty() <= py <= handle.winfo_rooty() + handle.winfo_height())
        except tk.TclError:
            return
        if not inside:
            self._set_split_handle_active(False)

    def _on_pane_configure(self, _event: Any = None) -> None:
        """左右画面尺寸变化（拖动 / 窗口缩放）时重新对齐手柄。"""
        self._sync_split_handle()

    def _sync_split_handle(self) -> None:
        """把手柄贴合到当前 sash 位置（宽度 = split_sash）。"""
        handle = getattr(self, "split_handle", None)
        if handle is None:
            return
        try:
            x = int(self.panel_source.winfo_width())
            if x <= 1:
                return
            handle.place(x=x, y=0, width=int(LAYOUT["split_sash"]), relheight=1.0)
            handle.lift()
        except tk.TclError:
            return
        self._paint_split_handle()

    def _build_center_panel(self, master: Optional[tk.Misc] = None) -> tk.Frame:
        """中栏：上方双联画面 + 横向分隔条 + 下方拥挤状态与运行进度。"""
        area = tk.Frame(master or self, bg=BG)
        area.columnconfigure(0, weight=1)
        self._center_area = area
        # 四行布局：指标砖（固定高） | 视频模块（吃全部剩余高度） | 横向可拖拽分隔条 | 拥堵状态卡
        area.rowconfigure(0, weight=0)
        area.rowconfigure(1, weight=1, minsize=int(LAYOUT["video_min_height"]))
        area.rowconfigure(2, weight=0, minsize=self._splitter_size)
        area.rowconfigure(3, weight=0, minsize=int(LAYOUT["state_min_height"]))
        self._build_stat_row(area)

        # 双联画面改用 PanedWindow：中间分隔条可左右拖动，自由调整两侧面积比例
        videos = tk.PanedWindow(area, orient="horizontal", bg=BG, bd=0, borderwidth=0,
                                relief="flat", sashrelief="flat", sashwidth=int(LAYOUT["split_sash"]),
                                sashpad=0, sashcursor="sb_h_double_arrow", opaqueresize=True,
                                showhandle=False, handlesize=0, handlepad=0)
        videos.grid(row=1, column=0, sticky="nsew")
        self.videos_paned = videos

        self.panel_source = VideoPanel(videos, "原始画面", "导入视频或打开摄像头后显示原始画面")
        self.panel_result = VideoPanel(videos, "识别结果", "识别结果将在这里显示（含检测框、ROI、统计）")
        pane_min = int(LAYOUT["video_min_width"])
        videos.add(self.panel_source, stretch="always", minsize=pane_min,
                   sticky="nsew", padx=0, pady=0)
        videos.add(self.panel_result, stretch="always", minsize=pane_min,
                   sticky="nsew", padx=0, pady=0)

        # 记住拖动后的宽度比例，窗口缩放时按比例还原，避免画面宽度跳变
        self._split_ratio = 0.5
        self._split_dragging = False
        self._split_last_width = 0
        videos.bind("<ButtonPress-1>", self._on_split_press, add="+")
        videos.bind("<B1-Motion>", self._on_split_motion, add="+")
        videos.bind("<ButtonRelease-1>", self._on_split_release, add="+")
        videos.bind("<Configure>", self._on_split_configure, add="+")
        self._split_retry = 0

        # 分隔条手柄：叠加在 sash 上的 Canvas，竖向圆点组提示“可左右拖动”
        self._build_split_handle()
        self.panel_source.bind("<Configure>", self._on_pane_configure, add="+")
        self.panel_result.bind("<Configure>", self._on_pane_configure, add="+")
        # 首次布局完成后强制按 50/50 归位，避免 Tk 按两侧请求宽度分配导致初始不等宽
        self.after_idle(self._apply_split_ratio)
        self.after(60, self._apply_split_ratio)

        # 原始画面卡片顶部工具栏：区域操作统一收进「区域管理」面板（主界面只保留唯一入口）
        self.btn_zone_manage = RoundButton(self.panel_source.toolbar, text="区域管理",
                                           command=self._on_zone_manage, kind="secondary",
                                           width=92, height=30, bg=CARD_BG)
        self.btn_zone_manage.pack(side="left")

        self._roi_editor = RoiEditor(self.panel_source.image_label,
                                     self.panel_source.display_image,
                                     master=self,
                                     on_status=self._on_roi_status,
                                     on_finish=self._on_roi_finished)

        # 视频模块与拥堵状态卡之间的横向分隔条：上下拖动即可放大 / 缩小视频画面
        self.splitter_state = SplitterHandle(
            area, axis="y", size=self._splitter_size,
            on_press=lambda: self._on_splitter_press("state"),
            on_drag=lambda delta: self._on_splitter_drag("state", delta),
            on_release=self._on_splitter_release)
        self.splitter_state.grid(row=2, column=0, sticky="we",
                                 pady=(SPACING["sm"] // 2, 0))

        # 拥堵状态卡放入固定高度容器（关闭尺寸传播），高度完全由分隔条拖动决定，内部控件不会把它撑回去
        state_wrap = tk.Frame(area, bg=BG)
        state_wrap.grid(row=3, column=0, sticky="nsew", pady=(SPACING["sm"] // 2, 0))
        state_wrap.grid_propagate(False)
        state_wrap.columnconfigure(0, weight=1)
        state_wrap.rowconfigure(0, weight=1)
        self._state_wrap = state_wrap
        self._state_height = int(LAYOUT["state_min_height"])
        self._state_natural_height = 0
        self._state_locked = False
        self._apply_state_height(self._state_height)
        self._state_card = self._build_status_bar(state_wrap)
        # 首次布局稳定期按卡片自然高度定高（不裁切内容）；锁定后高度只由用户拖动横向分隔条控制
        self._state_card.bind("<Configure>", lambda _event: self._measure_state_natural(), add="+")
        self.after_idle(self._measure_state_natural)
        for delay in (80, 200, 380):
            self.after(delay, self._measure_state_natural)
        self.after(460, self._lock_state_height)
        return area

    # ------------------------------------------------------------------ #
    # 指标砖：四块浅色圆角砖，数字大、单位弱，和样张的指标卡同一语言
    # ------------------------------------------------------------------ #
    def _build_stat_row(self, parent: tk.Misc) -> None:
        height = int(SPACING["xl"]) * 3
        canvas = tk.Canvas(parent, height=height, bg=BG, bd=0, highlightthickness=0)
        canvas.grid(row=0, column=0, sticky="we", pady=(0, SPACING["sm"]))
        self._stat_canvas = canvas
        self._stat_photo = None
        self._stat_units = (
            ("当前人数", getattr(self, "var_person_now", None), "人"),
            ("当前车辆数", getattr(self, "var_vehicle_now", None), "辆"),
            ("累计目标", getattr(self, "var_total_count", None), "个"),
            ("处理帧率", getattr(self, "var_fps", None), "FPS"),
        )
        # 数值变化只改对应文字项，不重画整块砖
        for index, (_label, variable, _unit) in enumerate(self._stat_units):
            if variable is None:
                continue
            variable.trace_add(
                "write",
                lambda *_a, i=index, v=variable: self._update_stat_value(i, v))
        canvas.bind("<Configure>", self._paint_stats, add="+")

    def _update_stat_value(self, index: int, variable: tk.Variable) -> None:
        canvas = getattr(self, "_stat_canvas", None)
        if canvas is None:
            return
        try:
            canvas.itemconfigure("statval%d" % index, text=variable.get())
        except tk.TclError:
            pass

    def _paint_stats(self, _event: Any = None) -> None:
        canvas = getattr(self, "_stat_canvas", None)
        if canvas is None:
            return
        width = int(canvas.winfo_width())
        height = int(canvas.winfo_height())
        if width < 60 or height < 24:
            return
        items = self._stat_units
        gap = int(SPACING["sm"])
        tile_w = max(40, (width - gap * (len(items) - 1)) // len(items))
        image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        for index in range(len(items)):
            tile = glass.rounded_rect(tile_w, height, int(RADIUS["md"]),
                                      "#FFFFFF", COLORS["border"])
            image.alpha_composite(tile, (index * (tile_w + gap), 0))
        canvas.delete("all")
        self._stat_photo = ImageTk.PhotoImage(image)
        canvas.create_image(0, 0, anchor="nw", image=self._stat_photo)
        for index, (label, variable, unit) in enumerate(items):
            left = index * (tile_w + gap) + int(SPACING["md"])
            canvas.create_text(left, int(SPACING["sm"]), anchor="nw", text=label,
                               fill=TEXT_MUTED, font=FONTS["meta"])
            canvas.create_text(left, height - int(SPACING["sm"]) - 2, anchor="sw",
                               text=(variable.get() if variable is not None else "—"),
                               fill=TEXT_DARK, font=FONTS["metric_big"],
                               tags=("statval%d" % index,))
            canvas.create_text(index * (tile_w + gap) + tile_w - int(SPACING["md"]),
                               height - int(SPACING["sm"]) - 4, anchor="se", text=unit,
                               fill=TEXT_FAINT, font=FONTS["meta"])

    def _build_right_panel(self, master: Optional[tk.Misc] = None) -> tk.Frame:
        """右栏：检测记录 / 运行日志 —— 同一卡位内 Tab 切换，避免两块信息同屏抢注意力。"""
        area = tk.Frame(master or self, bg=BG)
        area.columnconfigure(0, weight=1)
        area.rowconfigure(0, weight=0)
        area.rowconfigure(1, weight=0)
        area.rowconfigure(2, weight=1)

        self._build_congestion_rail(area)

        tabbar = tk.Frame(area, bg=BG)
        tabbar.grid(row=1, column=0, sticky="we", pady=(0, SPACING["sm"]))

        holder = tk.Frame(area, bg=BG)
        holder.grid(row=2, column=0, sticky="nsew")
        holder.columnconfigure(0, weight=1)
        holder.rowconfigure(0, weight=1)

        self._right_tab_btns: Dict[str, tk.Label] = {}
        self._right_tab_marks: Dict[str, tk.Frame] = {}
        self._right_tab_items: Dict[str, tk.Frame] = {}
        self._right_panes: Dict[str, tk.Frame] = {}
        for key, label in (("table", "检测记录"), ("log", "运行日志")):
            item = tk.Frame(tabbar, bg=BG)
            item.pack(side="left", padx=(0, SPACING["xs"]))
            text = tk.Label(item, text=label, bg=BG, fg=TEXT_FAINT,
                            font=FONTS["meta_bold"], cursor="hand2",
                            padx=SPACING["sm"], pady=SPACING["xs"])
            text.pack()
            mark = tk.Frame(item, bg=BG, height=3)
            mark.pack(fill="x", pady=(SPACING["xs"], 0))
            for widget in (item, text):
                widget.bind("<Button-1>", lambda _e, k=key: self._switch_right_tab(k))
            self._right_tab_btns[key] = text
            self._right_tab_marks[key] = mark
            self._right_tab_items[key] = item

            pane = tk.Frame(holder, bg=BG)
            pane.grid(row=0, column=0, sticky="nsew")
            pane.columnconfigure(0, weight=1)
            pane.rowconfigure(0, weight=1)
            self._right_panes[key] = pane

        self._build_table(self._right_panes["table"])
        self._build_log_panel(self._right_panes["log"])
        self._switch_right_tab("table")
        return area

    # ------------------------------------------------------------------ #
    # 右栏拥堵仪表：环图 + 四条判据滑轨（自绘，数值变化只改动态图元）
    # ------------------------------------------------------------------ #
    def _build_congestion_rail(self, parent: tk.Misc) -> None:
        canvas = tk.Canvas(parent, width=1, height=int(SPACING["xl"]) * 11, bg=CARD_BG,
                           highlightthickness=0, bd=0)
        canvas.grid(row=0, column=0, sticky="we", pady=(0, SPACING["sm"]))
        self._rail_canvas = canvas
        self._rail_rows: List[Tuple[int, int, int, float, float, float]] = []
        self._rail_sliders = (
            ("速度比 R_v", self.var_r_speed, 0.0, 1.0, 0.70),
            ("停驶比例 R_s", self.var_r_stop, 0.0, 1.0, 0.50),
            ("空间密度 k", self.var_k, 0.0, 1.2, 0.60),
            ("旅行时间 TTI", self.var_tti, 1.0, 3.0, 1.50),
        )
        canvas.bind("<Configure>", self._paint_rail, add="+")
        for variable in (self.var_r_speed, self.var_r_stop, self.var_k, self.var_tti):
            # 逐帧刷新时 4 个变量会连续写入，合并成一次重绘，避免每写一个值就重画整套仪表
            variable.trace_add("write", lambda *_a: self._schedule_rail())

    def _schedule_rail(self) -> None:
        """把连续的指标写入合并为一次仪表重绘（约 40ms 内只画一次）。"""
        if getattr(self, "_rail_job", None) is not None:
            return
        try:
            self._rail_job = self.after(40, self._flush_rail)
        except tk.TclError:            # 窗口已销毁
            self._rail_job = None

    def _flush_rail(self) -> None:
        self._rail_job = None
        self._update_rail()

    def _paint_rail(self, _event: Any = None) -> None:
        canvas = getattr(self, "_rail_canvas", None)
        if canvas is None:
            return
        width = int(canvas.winfo_width())
        height = int(canvas.winfo_height())
        if width < 80 or height < 120:
            return
        pad = int(SPACING["md"])
        radius = max(38, min(int(width * 0.30), 74))
        cx = width // 2
        cy = pad + radius + int(SPACING["xs"])
        thickness = max(12, int(radius * 0.20))
        ring_bottom = cy + radius
        canvas.delete("all")
        box = (cx - radius, cy - radius, cx + radius, cy + radius)
        canvas.create_arc(*box, start=90, extent=-359.9, style="arc",
                          outline=LINE_CARD, width=thickness)
        canvas.create_arc(*box, start=90, extent=-0.01, style="arc", outline=ACCENT,
                          width=thickness, tags=("gauge_arc",))
        canvas.create_text(cx, cy - int(SPACING["sm"]), text="—", fill=TEXT_DARK,
                           font=FONTS["metric_big"], tags=("gauge_value",))
        canvas.create_text(cx, cy + int(SPACING["md"]), text="拥堵指数",
                           fill=TEXT_FAINT, font=FONTS["meta"])
        canvas.create_text(cx, ring_bottom + int(SPACING["sm"]), text="等待数据",
                           fill=TEXT_FAINT, font=FONTS["meta_bold"], tags=("gauge_level",))

        top = ring_bottom + int(SPACING["xl"])
        rows = max(len(self._rail_sliders), 1)
        row_h = max(32, (height - top - pad) // rows)
        self._rail_rows = []
        for index, (label, _variable, low, high, threshold) in enumerate(self._rail_sliders):
            row_y = top + index * row_h
            canvas.create_text(pad, row_y, anchor="nw", text=label,
                               fill=TEXT_MUTED, font=FONTS["meta"])
            canvas.create_text(width - pad, row_y, anchor="ne", text="—",
                               fill=TEXT_DARK, font=FONTS["meta_bold"],
                               tags=("slide_val%d" % index,))
            bar_y = row_y + int(SPACING["lg"]) + 4
            canvas.create_line(pad, bar_y, width - pad, bar_y, fill=LINE_CARD,
                               width=6, capstyle="round")
            canvas.create_line(pad, bar_y, pad + 2, bar_y, fill=ACCENT, width=6,
                               capstyle="round", tags=("slide_fill%d" % index,))
            ratio = (threshold - low) / float(high - low or 1.0)
            tick_x = pad + int((width - 2 * pad) * max(0.0, min(1.0, ratio)))
            canvas.create_line(tick_x, bar_y - 7, tick_x, bar_y + 7,
                               fill=TEXT_FAINT, width=2)
            self._rail_rows.append((bar_y, pad, width - pad, low, high, threshold))
        # 画布刚重建过图元，必须强制重绘一次（否则签名命中会被跳过，仪表空着）
        self._rail_signature = None
        self._update_rail()

    @staticmethod
    def _parse_metric(text: str) -> Optional[float]:
        """把「41%」「×1.93」这类展示文本还原成数值，解析不了返回 None。"""
        raw = str(text or "")
        percent = "%" in raw
        cleaned = raw.replace("×", "").replace("%", "").replace("—", "").strip()
        if not cleaned:
            return None
        try:
            value = float(cleaned)
        except ValueError:
            return None
        return value / 100.0 if percent else value

    def _update_rail(self) -> None:
        canvas = getattr(self, "_rail_canvas", None)
        if canvas is None or not getattr(self, "_rail_rows", None):
            return
        speed_ratio = self._parse_metric(self.var_r_speed.get())
        # 数值没变化时直接跳过：判定窗口按秒级平滑，绝大多数帧的读数完全相同
        signature = (round(speed_ratio, 4) if speed_ratio is not None else None,
                     getattr(self, "_last_level", ""),
                     tuple(str(variable.get() or "—") for _l, variable, *_rest
                           in self._rail_sliders))
        if signature == getattr(self, "_rail_signature", None):
            return
        self._rail_signature = signature
        if speed_ratio is None:
            canvas.itemconfigure("gauge_arc", extent=-0.01)
            canvas.itemconfigure("gauge_value", text="—", fill=TEXT_DARK)
        else:
            index = max(0.0, min(1.0, 1.0 - speed_ratio)) * 100.0
            if index < 35:
                color = OK_GREEN
            elif index < 60:
                color = WARN_YELLOW
            else:
                color = WARN_RED
            canvas.itemconfigure("gauge_arc", extent=-359.9 * index / 100.0, outline=color)
            canvas.itemconfigure("gauge_value", text="%d" % round(index), fill=color)
        level = getattr(self, "_last_level", "")
        canvas.itemconfigure("gauge_level", text=TRAFFIC_LEVEL_CN.get(level, "等待数据"),
                             fill=TRAFFIC_LEVEL_COLOR.get(level, TEXT_FAINT))
        for index, (_label, variable, low, high, threshold) in enumerate(self._rail_sliders):
            raw = str(variable.get() or "—")
            canvas.itemconfigure("slide_val%d" % index, text=raw)
            value = self._parse_metric(raw)
            if value is None:
                continue
            span = float(high - low) or 1.0
            ratio = max(0.0, min(1.0, (value - low) / span))
            bar_y, x0, x1, _low, _high, _threshold = self._rail_rows[index]
            canvas.coords("slide_fill%d" % index, x0, bar_y,
                          x0 + max(2, int((x1 - x0) * ratio)), bar_y)
            canvas.itemconfigure("slide_fill%d" % index,
                                 fill=WARN_YELLOW if value >= threshold else ACCENT)

    def _switch_right_tab(self, key: str) -> None:
        """切换右栏 Tab：只显示一个面板，选中项以强调色 + 2px 下划线标识。"""
        panes = getattr(self, "_right_panes", None)
        if not panes:
            return
        self._right_tab = key
        for name, pane in panes.items():
            if name == key:
                pane.grid()
            else:
                pane.grid_remove()
        for name, label in self._right_tab_btns.items():
            active = name == key
            # 选中态：白底胶囊 + 强调色文字 + 3px 下划线；未选中退回底色弱文字
            item_bg = CARD_BG if active else BG
            self._right_tab_items[name].configure(bg=item_bg)
            label.configure(fg=ACCENT if active else TEXT_FAINT, bg=item_bg)
            self._right_tab_marks[name].configure(bg=ACCENT if active else BG)

    def _build_status_bar(self, parent: tk.Misc) -> tk.Frame:
        """中栏下部：拥堵等级大号胶囊标签 + 分区判据指标（主位）+ 吞吐量参考（辅助区）。"""
        # 卡片标题、等级胶囊与判据说明合并为同一行，省掉一层标题区，纵向空间让给画面
        card, body = build_card(parent, "")
        card.grid(row=0, column=0, sticky="nsew")
        self._state_body = body

        head = tk.Frame(body, bg=CARD_BG)
        head.pack(fill="x")
        # 记录卡片内各功能块及其 pack 参数：拖动分隔条把卡片压矮时，从下往上依次收起次要区块
        self._state_blocks: List[Tuple[tk.Misc, dict]] = [(head, {"fill": "x"})]
        self._state_visible: Tuple[int, ...] = ()
        tk.Label(head, text="拥堵状态", bg=CARD_BG, fg=TEXT_DARK,
                 font=FONTS["section"]).pack(side="left")
        tk.Label(head, text="·", bg=CARD_BG, fg=TEXT_FAINT,
                 font=FONTS["section"]).pack(side="left", padx=SPACING["xs"])
        # 与右栏仪表同一套「小标题 + 等级配色文字」的写法：不铺色块底，只让等级换色
        self.lbl_level = tk.Label(head, text="—", bg=CARD_BG, fg=TEXT_MUTED,
                                  font=FONTS["section"])
        self.lbl_level.pack(side="left", padx=(0, SPACING["sm"]))
        tk.Label(head, textvariable=self.var_level_detail, bg=CARD_BG, fg=TEXT_MUTED,
                 font=FONTS["meta"], anchor="w", justify="left").pack(
            side="left", fill="x", expand=True, padx=(SPACING["md"], 0))

        # 判据指标已迁到右栏「拥堵仪表」的滑轨，中栏只留等级、辅助参考与进度，
        # 避免同一组数字在两个位置重复出现，也把高度让给视频画面
        self._metrics_frame = None
        self._metric_items: List[tk.Misc] = []
        self._metrics_cols = 0
        # 辅助参考（排队/吞吐/速度/停留）：单行内联，避免再多占一整排高度
        aux = tk.Frame(body, bg=CARD_BG)
        aux.pack(fill="x", pady=(SPACING["xs"], 0))
        self._state_blocks.append((aux, {"fill": "x", "pady": (SPACING["xs"], 0)}))
        for index, (label, variable, muted) in enumerate((
            ("排队长度", self.var_queue, False),
            ("参考吞吐量", self.var_flow, True),
            ("平均速度", self.var_speed, True),
            ("平均停留", self.var_dwell, True),
        )):
            item = tk.Frame(aux, bg=CARD_BG)
            item.pack(side="left", fill="x", expand=True,
                      padx=(0 if index == 0 else SPACING["md"], 0))
            tk.Label(item, text=label, bg=CARD_BG, fg=TEXT_MUTED,
                     font=FONTS["meta"]).pack(side="left")
            tk.Label(item, textvariable=variable, bg=CARD_BG,
                     fg=TEXT_MUTED if muted else TEXT_DARK,
                     font=FONTS["meta_bold"]).pack(side="left", padx=(SPACING["xs"], 0))
        self._attach_tip(aux, self.var_flow_detail)

        # 运行进度与拥堵指标同卡内联，纵向空间优先让给视频画面
        self._build_progress_inline(body)
        return card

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
        metrics = tk.Frame(body, bg=CARD_BG)
        metrics.pack(fill="x", pady=(SPACING["sm"], 0))
        blocks = getattr(self, "_state_blocks", None)
        if blocks is not None:
            blocks.append((metrics, {"fill": "x", "pady": (SPACING["sm"], 0)}))
        # 运行进度同样按可用宽度自适应列数：5 列（单排）或 3 列（两排）
        self._run_frame = metrics
        self._run_items: List[tk.Misc] = []
        self._run_cols = 0
        for label, variable in (
            ("耗时", self.var_elapsed),
        ):
            self._run_items.append(self._compact_metric(metrics, label, variable))
        for row in range(2):
            metrics.rowconfigure(row, weight=1)
        self._reflow_run_metrics()
        metrics.bind("<Configure>", self._on_run_configure, add="+")

        row = tk.Frame(body, bg=CARD_BG)
        row.pack(fill="x", pady=(SPACING["sm"], 0))
        if blocks is not None:
            blocks.append((row, {"fill": "x", "pady": (SPACING["sm"], 0)}))
        tk.Label(row, textvariable=self.var_run_state, bg=CARD_BG, fg=TEXT_MUTED,
                 font=FONTS["meta_bold"], width=10, anchor="w").pack(side="left")
        tk.Label(row, textvariable=self.var_progress, bg=CARD_BG, fg=TEXT_FAINT,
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
        card, body = build_card(parent, "", "拥挤等级变化时自动打印一行")
        card.grid(row=0, column=0, sticky="nsew")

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

    def _on_table_hover(self, event: Any = None) -> None:
        """鼠标悬停在任意一行上时用浮层显示该行截图完整路径（表格已不显示截图文件名列）。"""
        if event is None:
            return
        try:
            row = self.table.identify_row(event.y)
        except tk.TclError:
            return
        if not row:
            self._hide_path_tip()
            return
        shot = self._shot_paths.get(row, "").strip()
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
        card, body = build_card(parent, "", "双击某一行可打开对应截图（悬停可查看截图路径）")
        card.grid(row=0, column=0, sticky="nsew")

        table_box = tk.Frame(body, bg=CARD_BG)
        table_box.pack(fill="both", expand=True)

        columns = ("time", "event", "cls", "count")
        self.table = ttk.Treeview(table_box, columns=columns, show="headings", height=7,
                                  style="Dark.Treeview")
        headers = (("time", "时间", 64, "center", False),
                   ("event", "事件", 96, "center", False),
                   ("cls", "类别", 58, "center", False),
                   ("count", "数量", 46, "center", True))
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
        # 表格尺寸变化后按实际可视宽度重算列宽，避免早期窄宽度算出的列宽被永久沿用
        self.table.bind("<Configure>", self._on_table_configure, add="+")
        self.table.bind("<Motion>", self._on_table_hover, add="+")
        self.table.bind("<Leave>", lambda _event: self._hide_path_tip(), add="+")
        self.table.tag_configure("odd", background=CARD_BG, foreground=TEXT_DARK)
        self.table.tag_configure("even", background=CARD_ALT_2, foreground=TEXT_DARK)
        self.table.tag_configure("alert", background=CARD_BG, foreground=WARN_RED)
        self.table.tag_configure("state", background=CARD_ALT_2, foreground=ACCENT)
        self.table.tag_configure("zone", background=CARD_BG, foreground=OK_GREEN)

    def _apply_base_config_to_ui(self) -> None:
        cfg = self._base_cfg
        self.var_conf.set(f"{cfg.model.conf:g}")
        self.var_imgsz.set(str(cfg.model.imgsz))
        self.var_person.set(str(cfg.alert.person_threshold))
        self.var_vehicle.set(str(cfg.alert.vehicle_threshold))
        self.var_total.set(str(cfg.alert.total_threshold))
        self.var_save_video.set(bool(cfg.output.save_video))
        self.var_save_shots.set(bool(cfg.output.save_screenshots))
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
        try:
            self._zones = self._load_zones_from_config()
        except Exception:  # noqa: BLE001 - 配置异常不应影响界面
            LOGGER.warning("载入 zones 配置失败", exc_info=True)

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
            self.lbl_source.configure(fg=TEXT_DARK)
            self._total_frames = 0
            return
        self.var_source.set(hint or value)
        self.lbl_source.configure(fg=TEXT_DARK)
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

        cfg.output.dir = self._output_dir
        cfg.output.show = False                       # 画面由 tkinter 显示，不弹 OpenCV 窗口
        cfg.output.save_video = bool(self.var_save_video.get())
        cfg.output.save_screenshots = bool(self.var_save_shots.get())

        # 热力图 / 时段报表开关（与保存目录联动，产物落在同一次运行的输出目录内）
        cfg.heatmap = replace(cfg.heatmap)
        cfg.heatmap.enabled = bool(self.var_heatmap.get())
        cfg.report = replace(cfg.report)
        cfg.report.enabled = bool(self.var_report.get())

        # 复制一份 ROI 配置，避免多次运行共享同一对象被就地修改
        cfg.roi = self._roi_config_for_run(cfg.roi)
        cfg.zones = self._zones_config_for_run(cfg.zones)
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

    def _zones_govern_roi(self) -> bool:
        """区域管理是否接管统计口径与画面区域。

        条件：roi.follow_zones 开关开启（默认开）且区域管理里有有效区域。
        成立时旧 ROI 多边形不再单独绘制、不再限制统计范围，画面多边形数
        等于区域管理里的区域数。
        """
        roi_cfg = getattr(self._base_cfg, "roi", None)
        if not bool(getattr(roi_cfg, "follow_zones", True)):
            return False
        return bool(self._valid_zones())

    def _roi_initial_points(self) -> Optional[List[List[float]]]:
        """进入绘制时的初始区域：界面已绘制的优先，其次配置文件。"""
        if len(self._roi_points) >= 3:
            return [list(point) for point in self._roi_points]
        if self._roi_cleared:
            return None
        return self._roi_config_points()

    def _roi_config_for_run(self, roi_cfg: Any) -> Any:
        """按界面绘制结果生成运行时 ROI 配置（界面优先于文件）。"""
        if self._zones_govern_roi():
            # 区域管理接管统计范围：计数/告警/热力图/拥挤度统一按区域并集，
            # 旧 ROI 只作兜底不再绘制，避免画面上多出一个非用户设定的区域框。
            return replace(roi_cfg, draw=False, draw_with_zones=False)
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
        zones = self._valid_zones()
        if self._zones_govern_roi() and not (editor is not None and editor.is_editing):
            # 区域管理接管口径：不再提示旧 ROI 顶点，避免与画面区域数不一致产生误解
            text = f"识别区域：跟随区域管理（{len(zones)} 个区域，统计范围为区域并集）"
            self.var_roi_text.set(text)
            self.panel_source.set_badge(text)
            return
        if editor is not None and editor.is_editing:
            text = f"识别区域：绘制中（{editor.vertex_count} 顶点）"
        elif not zones:
            # 主界面已无独立绘制入口：未绘制区域时明确引导到「区域管理」
            text = "识别区域：未绘制（请在「区域管理」中新增第一个区域）"
        elif len(self._roi_points) >= 3:
            text = f"识别区域：{len(self._roi_points)} 顶点"
        else:
            cfg_points = None if self._roi_cleared else self._roi_config_points()
            if cfg_points and len(cfg_points) >= 3:
                text = f"识别区域：{len(cfg_points)} 顶点（来自配置）"
            else:
                text = "识别区域：整帧"
        zones = self._valid_zones()
        if zones:
            text = f"{text} · 区域 {len(zones)}"
        self.var_roi_text.set(text)
        self.panel_source.set_badge(text)

    def _set_roi_buttons(self, running: bool) -> None:
        """运行中禁用区域入口；空闲时恢复（主界面已无绘制/清除/保存按钮）。"""
        self._set_zone_button(not running)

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
        editor.set_points(None if self._zones_govern_roi() else self._roi_initial_points())
        self._apply_zone_overlay_to_source()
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

    def _on_roi_status(self, text: str) -> None:
        """RoiEditor 的状态提示回传。"""
        if text:
            self.var_status.set(text)
        editor = self._roi_editor
        if editor is None or not self._roi_dragging:
            return
        if getattr(self, "_zone_draw_active", False):
            # 区域绘制模式下不能在此直接收尾：RoiEditor.commit() 是先发 on_status、
            # 再同步回调 on_finish，此处抢跑会清空 _zone_pending，导致顶点被当成单一识别区域。
            # 因此延后一拍判断——若 on_finish 已完成新增则无需动作，
            # 仍是绘制取消（Esc / cancel() 只发状态不发 finish）才真正收尾。
            self.after_idle(self._finish_zone_draw_if_cancelled)
            return
        if not editor.is_editing:
            self._exit_roi_draw_ui()

    def _finish_zone_draw_if_cancelled(self) -> None:
        """区域绘制未产生顶点即退出（Esc 取消）时的收尾：不新增区域并恢复界面。"""
        if not getattr(self, "_zone_draw_active", False):
            return
        editor = self._roi_editor
        if editor is not None and editor.is_editing:
            return
        self._zone_draw_active = False
        self._zone_pending = None
        self._exit_roi_draw_ui()
        self.var_status.set("已取消区域绘制，未新增区域。")
        self._append_log_line("已取消区域绘制（未新增区域）")
        self._show_zone_dialog()

    def _show_zone_dialog(self, select_index: Optional[int] = None) -> None:
        """把区域管理面板重新显示出来，可选选中指定行。"""
        dialog = getattr(self, "_zone_dialog", None)
        if dialog is None:
            return
        try:
            dialog.deiconify()
            dialog.lift()
            dialog.refresh()
            if select_index is not None:
                dialog.select_index(select_index)
        except Exception:  # noqa: BLE001 - 窗口已销毁则丢弃引用
            self._zone_dialog = None

    def _on_roi_finished(self, points: Any) -> None:
        """多边形闭合 / 提交后的回调：区域绘制统一写入区域管理列表。"""
        if not points or len(points) < 3:
            self.var_status.set("区域至少需要 3 个顶点，请在画面上继续点击。")
            return
        if getattr(self, "_zone_draw_active", False) or getattr(self, "_zone_pending", None) is not None:
            self._apply_zone_points(points)
            return
        # 主界面已移除独立绘制入口，此处仅兜底收尾，避免界面停在绘制状态
        self._exit_roi_draw_ui()

    def _exit_roi_draw_ui(self) -> None:
        if getattr(self, '_zone_draw_active', False):
            self._zone_draw_active = False
            self._zone_pending = None
        self._roi_dragging = False
        self.btn_start.configure(state="disabled" if self._is_running() else "normal")
        self._set_roi_buttons(self._is_running())
        self._update_roi_hint()

    # ------------------------------------------------------------------ #
    # 多区域进出记录（zones）
    # ------------------------------------------------------------------ #
    def _init_zone_state(self) -> None:
        """初始化区域管理状态（幂等，可在样式构建阶段安全调用）。"""
        if getattr(self, "_zone_state_ready", False):
            return
        self._zone_state_ready = True
        self._zones: List[ZoneRegion] = []
        self._zone_pending: Optional[Dict[str, Any]] = None
        self._zone_draw_active = False
        self._zone_dialog: Optional[Any] = None
        try:
            self._zones = self._load_zones_from_config()
        except Exception:  # noqa: BLE001 - 配置异常不应阻塞界面启动
            LOGGER.warning("读取 zones 配置失败，使用空区域列表", exc_info=True)
        # 全系统有且仅有一个主区域：加载后立即收敛一次（内存态，不做磁盘写入）
        self._enforce_primary_zone()
        # 旧 roi.regions 已被自动迁移为唯一主区域 → 写回配置文件并补注释说明
        if getattr(self._base_cfg, "primary_migrated", False):
            try:
                self._write_zones_to_config(notes=PRIMARY_MIGRATION_NOTES)
                self._append_log_line(
                    "config.yaml 已自动补写主区域标记：旧 roi.regions 迁移为唯一主区域（若存在），roi 段此后仅作兼容兜底")
            except Exception:  # noqa: BLE001 - 迁移写回失败不影响界面使用
                LOGGER.warning("主区域迁移写回 config.yaml 失败", exc_info=True)

    def _zone_list(self) -> List[ZoneRegion]:
        zones = getattr(self, "_zones", None)
        return list(zones) if zones else []

    def _valid_zones(self) -> List[ZoneRegion]:
        return [zone for zone in self._zone_list() if zone.valid]

    def _primary_zone_index(self) -> Optional[int]:
        for index, zone in enumerate(self._zone_list()):
            if bool(getattr(zone, "primary", False)):
                return index
        return None

    def _primary_zone(self) -> Optional[ZoneRegion]:
        index = self._primary_zone_index()
        zones = self._zone_list()
        if index is None or not (0 <= index < len(zones)):
            return None
        return zones[index]

    def _enforce_primary_zone(self) -> Optional[int]:
        """收敛主区域：多个 primary 只保留最靠前的一个，无 primary 时提升第一个；主区域类别强制 all。"""
        zones = self._zone_list()
        if not zones:
            self._zones = zones
            return None
        index = self._primary_zone_index()
        if index is None:
            index = 0
        for position, zone in enumerate(zones):
            is_primary = position == index
            zone.primary = is_primary
            if is_primary and str(getattr(zone, "category", "all") or "all") != "all":
                zone.category = "all"
        self._zones = zones
        return index

    def _set_zone_primary(self, index: int) -> bool:
        """把指定区域设为唯一主区域（其余自动降级为附加区域），类别强制为全部。"""
        zones = self._zone_list()
        if not (0 <= index < len(zones)):
            return False
        target = zones[index]
        for position, zone in enumerate(zones):
            is_primary = position == index
            zone.primary = is_primary
            if is_primary:
                zone.category = "all"
        self._zones = zones
        self._after_zone_change()
        self._append_log_line("主区域已设为「{0}」（类别固定「全部」，承担计数/拥挤度/热力图/告警）".format(
            target.name))
        self.var_status.set("主区域：{0}（附加区域仅做进出记录与截图）".format(target.name))
        return True

    def _load_zones_from_config(self) -> List[ZoneRegion]:
        zones_cfg = getattr(self._base_cfg, "zones", None)
        if zones_cfg is None:
            return []
        zones = [zone for zone in zones_from_config(zones_cfg) if zone.valid]
        return zones[:ZONE_MAX_COUNT]

    def _zones_config_for_run(self, zones_cfg: Any) -> Any:
        """按界面区域列表生成运行时 zones 配置（界面优先于文件）。"""
        items: List[Any] = []
        for zone in self._zone_list():
            if not zone.valid:
                continue
            items.append(ZoneRegionConfig(
                name=str(zone.name),
                points=[[float(point[0]), float(point[1])] for point in zone.points],
                category=str(getattr(zone, "category", "all") or "all"),
                color=str(getattr(zone, "color", "") or ""),
                enabled=bool(getattr(zone, "enabled", True)),
                primary=bool(getattr(zone, "primary", False)),
            ))
        items = items[:ZONE_MAX_COUNT]
        enabled = bool(items) or bool(getattr(zones_cfg, "enabled", False))
        # 区域管理有区域时必须绘制，否则旧 ROI 已被接管会出现「一个框都没有」
        draw = bool(items) or bool(getattr(zones_cfg, "draw", False))
        return replace(zones_cfg, enabled=enabled, draw=draw, items=items)

    def _next_zone_color(self) -> str:
        used = {str(getattr(zone, "color", "")).lower() for zone in self._zone_list()}
        for color in ZONE_PRESET_COLORS:
            if color.lower() not in used:
                return color
        index = len(self._zone_list()) % max(len(ZONE_PRESET_COLORS), 1)
        return ZONE_PRESET_COLORS[index]

    def _category_key(self, label: str) -> str:
        text_value = str(label or "").strip()
        for key, cn_text in ZONE_CATEGORY_LABELS.items():
            if cn_text == text_value:
                return key
        if text_value in ZONE_CATEGORY_LABELS:
            return text_value
        return "all"

    def _set_zone_button(self, enabled: bool) -> None:
        button = getattr(self, "btn_zone_manage", None)
        if button is None:
            return
        try:
            button.configure(state="normal" if enabled else "disabled")
        except Exception:  # noqa: BLE001 - 按钮状态异常不影响主流程
            LOGGER.debug("设置区域按钮状态失败", exc_info=True)

    def _compose_zone_overlay(self, frame: Any) -> Any:
        """在帧上叠加所有区域（半透明填充 + 描边 + 名称标签）。"""
        zones = [zone for zone in self._valid_zones() if getattr(zone, "enabled", True)]
        if frame is None or not zones:
            return frame
        try:
            canvas = frame.copy()
        except Exception:  # noqa: BLE001
            return frame
        zones_cfg = getattr(self._base_cfg, "zones", None)
        try:
            alpha = float(getattr(zones_cfg, "fill_alpha", 0.18) or 0.18)
        except (TypeError, ValueError):
            alpha = 0.18
        show_labels = bool(getattr(zones_cfg, "draw_labels", True))
        try:
            for zone in zones:
                canvas = draw_zone(canvas, zone, alpha=alpha)
            if show_labels:
                canvas = draw_zone_labels(canvas, zones)
        except Exception:  # noqa: BLE001 - 绘制失败退化为原始帧
            LOGGER.warning("区域预览绘制失败", exc_info=True)
            return frame
        return canvas

    def _apply_zone_overlay_to_source(self) -> None:
        editor = self._roi_editor
        if editor is None or self._roi_frame is None:
            return
        try:
            editor.set_source_frame(self._compose_zone_overlay(self._roi_frame))
        except Exception:  # noqa: BLE001
            LOGGER.warning("设置区域预览底图失败", exc_info=True)

    def _on_zone_manage(self) -> None:
        dialog = getattr(self, "_zone_dialog", None)
        if dialog is not None:
            try:
                dialog.deiconify()
                dialog.lift()
                dialog.refresh()
                return
            except Exception:  # noqa: BLE001 - 窗口已销毁则重建
                self._zone_dialog = None
        self._zone_dialog = ZoneManagerDialog(self)

    def _begin_zone_draw(self, spec: Dict[str, Any], replace_index: Optional[int] = None) -> None:
        """进入区域绘制模式（沿用左键加点 / 右键闭合 / 拖顶点微调）。"""
        if self._is_running():
            messagebox.showinfo("识别进行中", "识别运行期间不能编辑区域，请先点击「停止」。")
            return
        editor = self._roi_editor
        if editor is None:
            return
        frame = self._roi_frame
        if frame is None:
            frame = self._grab_first_frame()
        if frame is None:
            messagebox.showwarning("没有可用画面", "请先在步骤 01 中选择视频或摄像头，再绘制区域。")
            self.var_status.set("尚未选择输入源，无法绘制区域。")
            return
        self._roi_frame = frame
        self._apply_zone_overlay_to_source()
        self.panel_source.set_external_renderer(editor.render)
        initial = None
        zones = self._zone_list()
        if isinstance(replace_index, int) and 0 <= replace_index < len(zones):
            initial = [list(point) for point in zones[replace_index].points]
        if not editor.begin(initial, name=str(spec.get("name") or "区域")):
            self.panel_source.set_external_renderer(None)
            self.var_status.set("无法进入绘制模式：请先选择视频。")
            return
        pending = dict(spec)
        pending["replace_index"] = replace_index
        self._zone_pending = pending
        self._zone_draw_active = True
        self._roi_dragging = True
        self.btn_start.configure(state="disabled")
        self._set_zone_button(False)
        self._update_roi_hint()
        self.var_status.set(
            "绘制区域「{0}」：左键加点 · 右键/双击闭合 · Backspace 撤销 · Esc 取消".format(pending.get("name")))

    def _apply_zone_points(self, points: Any) -> None:
        """把绘制得到的顶点写入区域列表（新增或替换）。"""
        normalized = self._normalize_roi_points(points)
        if len(normalized) < 3:
            self.var_status.set("区域至少需要 3 个顶点，请在画面上继续点击。")
            return
        spec = dict(self._zone_pending or {})
        name = str(spec.get("name") or "区域").strip() or "区域"
        category = str(spec.get("category") or "all")
        color = str(spec.get("color") or "") or self._next_zone_color()
        index = spec.get("replace_index")
        zones = self._zone_list()
        zone = ZoneRegion(name=name,
                          points=[[float(point[0]), float(point[1])] for point in normalized],
                          category=category, color=color, enabled=True,
                          primary=bool(spec.get("primary", False)))
        new_index = index if isinstance(index, int) and 0 <= index < len(zones) else None
        if isinstance(index, int) and 0 <= index < len(zones):
            zone.enabled = bool(getattr(zones[index], "enabled", True))
            zone.primary = bool(getattr(zones[index], "primary", False))
            zones[index] = zone
        else:
            if len(zones) >= ZONE_MAX_COUNT:
                self._zone_draw_active = False
                self._zone_pending = None
                self._exit_roi_draw_ui()
                messagebox.showinfo("区域数量已达上限",
                                    "最多支持 {0} 个区域，请先删除或重新绘制已有区域。".format(ZONE_MAX_COUNT))
                return
            # 默认规则：列表为空时新增的第一个区域自动成为主区域，类别固定「全部」
            is_first_zone = not zones
            zones.append(zone)
            new_index = len(zones) - 1
            if is_first_zone:
                zone.primary = True
                zone.category = "all"
        self._zones = zones
        self._zone_draw_active = False
        self._zone_pending = None
        self._exit_roi_draw_ui()
        # 唯一主区域：新增的首个区域自动成为主区域；多 primary 立即收敛
        self._enforce_primary_zone()
        self._refresh_roi_preview()
        role_text = "（主区域：承担计数/拥挤度/热力图/告警）" if bool(getattr(zone, "primary", False)) else "（附加区域：仅进出记录与截图）"
        self.var_status.set("区域「{0}」已应用：{1} 个顶点，类别 {2}{3}".format(
            name, len(normalized), zone.category_label, role_text))
        self._append_log_line("区域「{0}」已应用：{1} 顶点 / 类别 {2}".format(
            name, len(normalized), zone.category_label))
        self._show_zone_dialog(new_index)

    def _delete_zone(self, index: int) -> None:
        zones = self._zone_list()
        if not (0 <= index < len(zones)):
            return
        name = zones[index].name
        was_primary = bool(getattr(zones[index], "primary", False))
        zones.pop(index)
        self._zones = zones
        promoted = None
        if was_primary and zones:
            # 主区域被删：必须有且仅有一个主区域，提示需要重新指定，并先把第一个提为主区域
            new_index = self._enforce_primary_zone()
            if new_index is not None and 0 <= new_index < len(zones):
                promoted = zones[new_index].name
        else:
            self._enforce_primary_zone()
        self._after_zone_change()
        self._append_log_line("区域「{0}」已删除".format(name))
        if was_primary:
            if promoted:
                messagebox.showinfo(
                    "主区域需要重新指定",
                    "已删除主区域「{0}」。\n\n系统必须保留一个主区域（承担计数/拥挤度/热力图/告警），"
                    "已临时将「{1}」设为主区域，类别固定为「全部」。\n"
                    "如需更换，请选中目标区域后点击「设为主区域」。".format(name, promoted),
                    parent=self)
            else:
                messagebox.showinfo(
                    "主区域已清空",
                    "已删除主区域「{0}」，当前已没有任何区域。\n"
                    "新增第一个区域时会自动成为主区域。".format(name), parent=self)

    def _toggle_zone(self, index: int) -> None:
        zones = self._zone_list()
        if not (0 <= index < len(zones)):
            return
        zone = zones[index]
        if bool(getattr(zone, "primary", False)) and bool(getattr(zone, "enabled", True)):
            messagebox.showinfo(
                "主区域不能停用",
                "区域「{0}」是主区域，承担计数/拥挤度/热力图/告警，不能停用。\n\n"
                "如需停用它，请先把其他区域设为「主区域」。".format(zone.name), parent=self)
            return
        zone.enabled = not bool(getattr(zone, "enabled", True))
        self._zones = zones
        self._after_zone_change()
        self._append_log_line("区域「{0}」已{1}".format(zone.name, "启用" if zone.enabled else "停用"))

    def _set_zone_category(self, index: int, category: str) -> bool:
        """把选中区域的类别改为 person / vehicle / all，并即时刷新预览与日志。"""
        zones = self._zone_list()
        if not (0 <= index < len(zones)):
            return False
        key = str(category or "all")
        if key not in ZONE_CATEGORY_LABELS:
            key = "all"
        zone = zones[index]
        if bool(getattr(zone, "primary", False)) and key != "all":
            messagebox.showinfo(
                "主区域类别锁定",
                "区域「{0}」是主区域，类别固定为「全部」，用于计数/拥挤度/热力图/告警。\n\n"
                "如需限制类别，请把它设为附加区域，再改类别。".format(zone.name), parent=self)
            return False
        if str(getattr(zone, "category", "all") or "all") == key:
            return False
        zone.category = key
        self._zones = zones
        self._after_zone_change()
        self._append_log_line("区域「{0}」类别已更新为 {1}".format(zone.name, zone.category_label))
        self.var_status.set("区域「{0}」类别：{1}".format(zone.name, zone.category_label))
        return True

    def _after_zone_change(self) -> None:
        try:
            self._refresh_roi_preview()
        except Exception:  # noqa: BLE001 - 无画面时忽略预览刷新
            LOGGER.debug("刷新区域预览失败", exc_info=True)

    def _write_zones_to_config(self, notes: Optional[List[str]] = None) -> None:
        """保守改写 config.yaml 的 zones.items：保留其它配置与注释。"""
        import re

        path = Path(self._config_path)
        original = path.read_text(encoding="utf-8")
        has_bom = original.startswith(chr(0xFEFF))
        if has_bom:
            original = original[1:]
        crlf = chr(13) + chr(10)
        newline = crlf if crlf in original else chr(10)
        lines = original.replace(crlf, chr(10)).split(chr(10))
        start = None
        for position, line in enumerate(lines):
            if re.match(r"^zones:\s*(#.*)?$", line):
                start = position
                break
        if start is None:
            raise ValueError("config.yaml 中未找到 zones 节")
        end = len(lines)
        for position in range(start + 1, len(lines)):
            line = lines[position]
            if line.strip() and not line.startswith((" ", chr(9))):
                end = position
                break
        block = lines[start:end]
        # 先剔除上次写入的主区域说明注释，避免多次保存后注释不断堆叠
        block = [line for line in block if not _is_primary_note(line)]
        new_items = self._zones_yaml_lines()
        notes = [line for line in (notes or []) if str(line).strip()]
        if notes:
            new_items = list(notes) + new_items
        items_index = None
        for position in range(1, len(block)):
            if re.match(r"^\s{2}items:\s*(\[\])?\s*(#.*)?$", block[position]):
                items_index = position
                break
        if items_index is None:
            new_block = block[:1] + new_items + block[1:]
        else:
            stop = len(block)
            for position in range(items_index + 1, len(block)):
                line = block[position]
                if line.strip() and not line.startswith("    ") and not line.startswith(chr(9)):
                    stop = position
                    break
            preserved = [line for line in block[items_index + 1:stop]
                         if line.strip().startswith("#")]
            new_block = block[:items_index] + new_items + preserved + block[stop:]
        updated = chr(10).join(lines[:start] + new_block + lines[end:])
        body = updated.replace(chr(10), newline)
        prefix = chr(0xFEFF) if has_bom else ""
        path.write_text(prefix + body, encoding="utf-8")
        LOGGER.info("区域配置已写入 %s（%d 个区域）", path, len(self._zone_list()))
        try:  # 立即重载，保证本次会话后续运行读到一致结果
            self._base_cfg = load_config(str(path))
        except Exception:
            LOGGER.warning("重载 config.yaml 失败，沿用内存配置", exc_info=True)


    def _zones_yaml_lines(self) -> List[str]:
        zones = self._zone_list()
        if not zones:
            return ["  items: []"]
        lines = ["  items:"]
        for zone in zones:
            name = str(zone.name).replace('"', '\"')
            coords = ", ".join("[{0:.6f}, {1:.6f}]".format(float(point[0]), float(point[1]))
                               for point in zone.points)
            lines.append('    - name: "{0}"'.format(name))
            lines.append("      enabled: {0}".format("true" if getattr(zone, "enabled", True) else "false"))
            lines.append('      category: "{0}"'.format(str(getattr(zone, "category", "all") or "all")))
            lines.append('      color: "{0}"'.format(str(getattr(zone, "color", "") or "")))
            lines.append("      primary: {0}".format("true" if getattr(zone, "primary", False) else "false"))
            lines.append("      points: [{0}]".format(coords))
        return lines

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
        # 区域进入事件：每个区域一张独立截图（各自落在 screenshots/<区域名>/ 下）
        zone_shots = payload.get("zone_shots") or []
        zone_visits = payload.get("zone_events") or []
        for index, visit in enumerate(zone_visits):
            shot = zone_shots[index] if index < len(zone_shots) else ""
            zone_name = str(visit.get("zone") or "")
            cls_name = str(visit.get("class") or "")
            self._event_queue.put({
                "time": payload.get("time_sec", 0.0),
                "event": "区域进入",
                "cls": f"{zone_name}｜{CLASS_NAME_CN.get(cls_name, cls_name)}",
                "count": zone_name,
                "shot": shot,
                "tag": "zone",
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
            # 左侧「原始画面」只是参照视图，降频到每 3 次刷新一次，
            # 把主线程的大图缩放 / 转码开销让给右侧检测画面
            self._source_tick = getattr(self, "_source_tick", 0) + 1
            if self._source_tick % 3 == 0:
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
        """同步拥堵等级文案与配色（中栏等级文字 + 标题栏徽标）。"""
        # 琥珀色等级底配白字对比偏低，按底色亮度自动切深色文字
        try:
            red, green, blue = (int(fill[index:index + 2], 16) for index in (1, 3, 5))
            if 0.299 * red + 0.587 * green + 0.114 * blue > 150:
                fg = TEXT_DARK
        except Exception:  # pragma: no cover - 非 16 进制色值按原样处理
            pass
        # 等级文字在一次运行里只切换几次，重复写入同样的值不必重画画布
        signature = (text, fill, fg)
        if signature == getattr(self, "_pill_signature", None):
            return
        self._pill_signature = signature
        level_label = getattr(self, "lbl_level", None)
        if level_label is not None:
            try:
                # 中栏是「彩色小标题」而不是胶囊：直接用等级配色当文字色
                level_label.configure(
                    text=text,
                    fg=TEXT_MUTED if text in ("—", "") else fill,
                )
            except tk.TclError:
                LOGGER.debug("等级文字刷新失败", exc_info=True)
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
                      item.get("cls", ""), item.get("count", 0))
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
        if hasattr(self, "btn_zone_manage"):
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
        if not values or len(values) < 4:
            return
        shot = self._shot_paths.get(selection[0], "").strip()
        if not shot or shot == "-":
            hint = ("该条记录未生成截图。\n\n"
                    "原因：截图保存未开启，或该事件没有可保存的画面。\n"
                    "解决办法：在左侧「03 输出设置」勾选「保存关键帧截图」，再重新识别一次。")
            self.var_status.set(
                f"该记录未生成截图（{values[0]} {values[2]} 数量 {values[3]}）："
                "未开启「保存关键帧截图」或该事件无可用画面。")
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


class ZoneManagerDialog(tk.Toplevel):
    """区域管理面板：列表展示区域名 / 颜色 / 类别，支持新增、编辑、删除、启停与保存配置。"""

    COLUMNS = ("name", "color", "category", "congestion", "state", "vertices", "role")
    HEADINGS = {"name": "区域名", "color": "颜色", "category": "类别", "congestion": "拥堵判定",
                "state": "状态", "vertices": "顶点数", "role": "角色"}
    WIDTHS = {"name": 150, "color": 86, "category": 92, "congestion": 116,
              "state": 62, "vertices": 62, "role": 76}
    # 主区域类别锁定显示文案（提示该行类别不可改）
    PRIMARY_LOCK_LABEL = "全部（主区域锁定）"
    # 空列表提示：必须先绘制第一个区域才能进行其它区域操作
    EMPTY_HINT = "请先绘制第一个区域（将自动作为主区域）"

    def __init__(self, master: "MainWindow") -> None:
        super().__init__(master)
        self._owner = master
        self.title("区域管理 · 多区域进出记录")
        self.configure(bg=BG)
        try:
            self.transient(master)
        except Exception:  # noqa: BLE001 - 某些窗口管理器不支持
            LOGGER.debug("transient 设置失败", exc_info=True)
        self.resizable(False, False)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.var_name = tk.StringVar(value="")
        self.var_category = tk.StringVar(value=ZONE_CATEGORY_LABELS.get("all", "全部"))
        self.var_hint = tk.StringVar(value="")
        self._form_sync_locked = False
        self._backfilled_name = ""
        self._hint_job: Optional[str] = None
        self._hint_hold_until = 0.0
        self.combo_category: Optional[ttk.Combobox] = None
        self._build()
        self.refresh()
        try:
            self.geometry("+{0}+{1}".format(master.winfo_rootx() + 140, master.winfo_rooty() + 88))
        except Exception:  # noqa: BLE001
            LOGGER.debug("窗口定位失败", exc_info=True)

    # ---------------------------- 界面 ---------------------------- #
    def _build(self) -> None:
        top = tk.Frame(self, bg=BG)
        top.pack(fill="x", padx=SPACING["md"], pady=(SPACING["md"], SPACING["xs"]))
        tk.Label(top, text="区域列表", bg=BG, fg=COLORS["text"],
                 font=FONTS["body_bold"]).pack(side="left")
        self.lbl_hint = tk.Label(top, textvariable=self.var_hint, bg=BG, fg=COLORS["text_muted"],
                                 font=FONTS["meta"])
        self.lbl_hint.pack(side="right")

        style = ttk.Style(self)
        style.configure("Zone.Treeview", background=COLORS["card"], fieldbackground=COLORS["card"],
                        foreground=COLORS["text"], borderwidth=0,
                        rowheight=int(LAYOUT["row_height"]), font=FONTS["body"])
        style.configure("Zone.Treeview.Heading", background=COLORS["card_alt"],
                        foreground=COLORS["text_muted"], borderwidth=0, font=FONTS["meta_bold"])
        holder = tk.Frame(self, bg=COLORS["border"], padx=1, pady=1)
        holder.pack(fill="both", expand=True, padx=SPACING["md"])
        self.tree = ttk.Treeview(holder, columns=self.COLUMNS, show="headings", height=7,
                                 style="Zone.Treeview", selectmode="browse")
        for key in self.COLUMNS:
            self.tree.heading(key, text=self.HEADINGS[key])
            self.tree.column(key, width=self.WIDTHS[key],
                             anchor="w" if key == "name" else "center", stretch=False)
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", lambda _event: self._on_selection_change())
        self.tree.bind("<Double-1>", lambda _event: self._on_redraw())

        form = tk.Frame(self, bg=BG)
        form.pack(fill="x", padx=SPACING["md"], pady=(SPACING["sm"], 0))
        tk.Label(form, text="区域名", bg=BG, fg=COLORS["text_muted"],
                 font=FONTS["meta"]).pack(side="left")
        self.entry_name = tk.Entry(form, textvariable=self.var_name, width=16,
                                   bg=COLORS["card_alt"], fg=COLORS["text"],
                                   insertbackground=COLORS["text"], relief="flat",
                                   font=FONTS["body"])
        self.entry_name.pack(side="left", padx=(SPACING["xs"], SPACING["md"]), ipady=3)
        tk.Label(form, text="类别", bg=BG, fg=COLORS["text_muted"],
                 font=FONTS["meta"]).pack(side="left")
        values = [ZONE_CATEGORY_LABELS.get("person", "行人组"),
                  ZONE_CATEGORY_LABELS.get("vehicle", "机动车组"),
                  ZONE_CATEGORY_LABELS.get("all", "全部"),
                  self.PRIMARY_LOCK_LABEL]
        combo = ttk.Combobox(form, textvariable=self.var_category, state="readonly",
                             width=10, values=values, font=FONTS["body"],
                             style="Dark.TCombobox")
        combo.pack(side="left", padx=(SPACING["xs"], 0))
        combo.bind("<<ComboboxSelected>>", lambda _event: self._on_category_changed())
        self.combo_category = combo

        buttons = tk.Frame(self, bg=BG)
        buttons.pack(fill="x", padx=SPACING["md"], pady=SPACING["md"])
        self.btn_new = RoundButton(buttons, text="新增区域（绘制）", kind="primary",
                                   command=self._on_new, width=142, height=32)
        self.btn_new.pack(side="left")
        self.btn_redraw = RoundButton(buttons, text="重新绘制", command=self._on_redraw,
                                      width=96, height=32)
        self.btn_redraw.pack(side="left", padx=(SPACING["xs"], 0))
        self.btn_toggle = RoundButton(buttons, text="启用/停用", command=self._on_toggle,
                                      width=96, height=32)
        self.btn_toggle.pack(side="left", padx=(SPACING["xs"], 0))
        self.btn_primary = RoundButton(buttons, text="设为主区域", command=self._on_set_primary,
                                       width=104, height=32)
        self.btn_primary.pack(side="left", padx=(SPACING["xs"], 0))
        self.btn_delete = RoundButton(buttons, text="删除", command=self._on_delete,
                                      width=74, height=32)
        self.btn_delete.pack(side="left", padx=(SPACING["xs"], 0))
        self.btn_close = RoundButton(buttons, text="关闭", command=self._on_close,
                                     width=74, height=32)
        self.btn_close.pack(side="right")
        self.btn_save = RoundButton(buttons, text="保存到配置", command=self._on_save,
                                    width=110, height=32)
        self.btn_save.pack(side="right", padx=(0, SPACING["xs"]))
        self.btn_clear = RoundButton(buttons, text="清除全部区域", command=self._on_clear_all,
                                     width=116, height=32)
        self.btn_clear.pack(side="right", padx=(0, SPACING["xs"]))

    # ---------------------------- 数据 ---------------------------- #
    def _congestion_text(self, is_primary: bool) -> str:
        """「拥堵判定」列：主区域显示当前拥堵等级（计入判定），附加区域显示不参与。"""
        if not is_primary:
            return "不参与"
        level = ""
        try:
            level = str(self._owner.var_level.get() or "").strip()
        except Exception:  # noqa: BLE001 - 主窗口变量缺失时降级
            level = ""
        if not level or level in {"—", "-", "— "}:
            return "计入 · 待运行"
        return "计入 · {0}".format(level)

    def _summary_text(self) -> str:
        """提示区文案：无区域时给出「先绘制第一个区域」引导，否则汇总数量。"""
        zones = self._owner._zone_list()
        if not zones:
            return self.EMPTY_HINT
        return "共 {0} / {1} 个区域（主区域 1 个 + 附加 {2} 个）".format(
            len(zones), ZONE_MAX_COUNT, max(len(zones) - 1, 0))

    def refresh(self) -> None:
        zones = self._owner._zone_list()
        selected = self._selected_index()
        existing = set(self.tree.get_children())
        for item in existing:
            self.tree.delete(item)
        for index, zone in enumerate(zones):
            is_primary = bool(getattr(zone, "primary", False))
            self.tree.insert("", "end", iid=str(index),
                             values=(zone.name, str(getattr(zone, "color", "")),
                                     zone.category_label,
                                     self._congestion_text(is_primary),
                                     "启用" if getattr(zone, "enabled", True) else "停用",
                                     len(zone.points),
                                     "主区域" if is_primary else "附加区域"))
        self.var_hint.set(self._summary_text())
        if selected is not None and 0 <= selected < len(zones):
            self._form_sync_locked = True
            try:
                self.tree.selection_set(str(selected))
                self.tree.focus(str(selected))
                self.tree.see(str(selected))
            except Exception:  # noqa: BLE001 - 选中态恢复失败不影响列表
                LOGGER.debug("恢复区域列表选中态失败", exc_info=True)
            finally:
                self._form_sync_locked = False
        self._sync_buttons()
        self._sync_form_from_selection()

    def _selected_index(self) -> Optional[int]:
        selection = self.tree.selection()
        if not selection:
            return None
        try:
            return int(selection[0])
        except (TypeError, ValueError):
            return None

    def select_index(self, index: int) -> None:
        """选中指定行并回填表单（新增/重新绘制后用于定位刚写入的区域）。"""
        zones = self._owner._zone_list()
        if not (0 <= index < len(zones)):
            return
        item = str(index)
        if item not in set(self.tree.get_children()):
            return
        self._form_sync_locked = True
        try:
            self.tree.selection_set(item)
            self.tree.focus(item)
            self.tree.see(item)
        except Exception:  # noqa: BLE001 - 选中失败不影响列表
            LOGGER.debug("设置区域列表选中行失败", exc_info=True)
        finally:
            self._form_sync_locked = False
        self._sync_buttons()
        self._sync_form_from_selection()

    def _sync_buttons(self) -> None:
        zones = self._owner._zone_list()
        save_button = getattr(self, "btn_save", None)
        clear_button = getattr(self, "btn_clear", None)
        if not zones:
            # 未绘制任何区域：除「新增区域（绘制）」与「关闭」外全部置灰禁用
            for button in (self.btn_redraw, self.btn_toggle, self.btn_primary,
                           self.btn_delete, save_button, clear_button):
                if button is None:
                    continue
                try:
                    button.configure(state="disabled")
                except Exception:  # noqa: BLE001
                    LOGGER.debug("区域面板按钮状态设置失败", exc_info=True)
            return
        has_selection = self._selected_index() is not None
        state = "normal" if has_selection else "disabled"
        for button in (self.btn_redraw, self.btn_toggle, self.btn_delete):
            try:
                button.configure(state=state)
            except Exception:  # noqa: BLE001
                LOGGER.debug("区域面板按钮状态设置失败", exc_info=True)
        for button in (save_button, clear_button):
            if button is None:
                continue
            try:
                button.configure(state="normal")
            except Exception:  # noqa: BLE001
                LOGGER.debug("区域面板按钮状态设置失败", exc_info=True)
        # 「设为主区域」仅对非主区域的选中行可用
        primary_button = getattr(self, "btn_primary", None)
        if primary_button is not None:
            index = self._selected_index()
            zones = self._owner._zone_list()
            selectable = (index is not None and 0 <= index < len(zones)
                          and not bool(getattr(zones[index], "primary", False)))
            try:
                primary_button.configure(state="normal" if selectable else "disabled")
            except Exception:  # noqa: BLE001
                LOGGER.debug("主区域按钮状态设置失败", exc_info=True)

    def _on_selection_change(self) -> None:
        """列表选中行变化：刷新按钮状态并把该行类别/名称回填到表单。"""
        self._sync_buttons()
        self._sync_form_from_selection()
        if getattr(self, "_form_sync_locked", False):
            return
        if time.monotonic() < getattr(self, "_hint_hold_until", 0.0):
            return  # 刚提示过「类别已改」，别被选中事件立刻盖掉
        index = self._selected_index()
        zones = self._owner._zone_list()
        if index is not None and 0 <= index < len(zones):
            # 明确告知当前类别改动会落到哪一行，避免用户以为是「新增默认值」
            self._flash_hint("已选中区域「{0}」，修改类别将直接生效｜{1}".format(
                getattr(zones[index], "name", ""), self._summary_text()), accent=False)

    def _flash_hint(self, text: str, accent: bool = True) -> None:
        """在面板右上角提示区显示一条说明；accent=True 时用强调色短暂突出。"""
        self.var_hint.set(text)
        label = getattr(self, "lbl_hint", None)
        if label is None:
            return
        job = getattr(self, "_hint_job", None)
        if job is not None:
            try:
                self.after_cancel(job)
            except Exception:  # noqa: BLE001 - 已执行或窗口销毁
                LOGGER.debug("取消提示高亮任务失败", exc_info=True)
            self._hint_job = None
        if not accent:
            return
        try:
            label.configure(fg=COLORS["accent"])
        except Exception:  # noqa: BLE001 - 控件已销毁
            return
        self._hint_job = self.after(2600, self._restore_hint_color)

    def _restore_hint_color(self) -> None:
        self._hint_job = None
        label = getattr(self, "lbl_hint", None)
        if label is None:
            return
        try:
            label.configure(fg=COLORS["text_muted"])
        except Exception:  # noqa: BLE001 - 控件已销毁
            LOGGER.debug("提示区颜色恢复失败", exc_info=True)

    def _sync_form_from_selection(self) -> None:
        """用选中区域的名称与类别回填表单控件（无选中行则保持当前输入）。"""
        if getattr(self, "_form_sync_locked", False):
            return
        index = self._selected_index()
        zones = self._owner._zone_list()
        combo = getattr(self, "combo_category", None)
        if index is None or not (0 <= index < len(zones)):
            self._backfilled_name = ""
            if combo is not None:
                try:
                    combo.configure(state="readonly")
                except Exception:  # noqa: BLE001 - 控件已销毁
                    LOGGER.debug("恢复类别下拉状态失败", exc_info=True)
            return
        zone = zones[index]
        key = str(getattr(zone, "category", "all") or "all")
        if key not in ZONE_CATEGORY_LABELS:
            key = "all"
        label = ZONE_CATEGORY_LABELS.get(key, ZONE_CATEGORY_LABELS.get("all", "全部"))
        is_primary = bool(getattr(zone, "primary", False))
        self._form_sync_locked = True
        try:
            self.var_name.set(str(getattr(zone, "name", "") or ""))
            # 主区域类别强制 all：下拉锁定并明确标注，避免误以为可改
            self.var_category.set(self.PRIMARY_LOCK_LABEL if is_primary else label)
        finally:
            self._form_sync_locked = False
        if combo is not None:
            try:
                combo.configure(state="disabled" if is_primary else "readonly")
            except Exception:  # noqa: BLE001 - 控件已销毁
                LOGGER.debug("设置类别下拉状态失败", exc_info=True)
        self._backfilled_name = str(getattr(zone, "name", "") or "")

    def _on_category_changed(self) -> None:
        """类别下拉变化：有选中行则直接改写该区域类别，无选中行明确提示仅为新增默认值。"""
        key = self._owner._category_key(self.var_category.get())
        if str(self.var_category.get()).strip() == self.PRIMARY_LOCK_LABEL:
            # 主区域锁定项本身不触发改写，交回表单同步显示
            self._form_sync_locked = False
            self._sync_form_from_selection()
            self._flash_hint("主区域类别固定为「全部」，不能修改", accent=False)
            return
        label_text = ZONE_CATEGORY_LABELS.get(key, ZONE_CATEGORY_LABELS.get("all", "全部"))
        index = self._selected_index()
        zones = self._owner._zone_list()
        if index is None or not (0 <= index < len(zones)):
            self._flash_hint("未选中区域：类别「{0}」仅作为新增区域的默认类别".format(label_text))
            return
        zone = zones[index]
        name = str(getattr(zone, "name", ""))
        if bool(getattr(zone, "primary", False)):
            self._flash_hint("区域「{0}」是主区域，类别固定「全部」".format(name), accent=False)
            self._sync_form_from_selection()
            return
        if str(getattr(zone, "category", "all") or "all") == key:
            self._flash_hint("区域「{0}」类别已是「{1}」".format(name, label_text), accent=False)
            return
        if not self._owner._set_zone_category(index, key):
            return
        self.refresh()
        self._hint_hold_until = time.monotonic() + 1.5
        self._flash_hint("区域「{0}」类别已改为「{1}」".format(name, label_text))

    def _suggest_name(self, zones: List[Any]) -> str:
        names = {zone.name for zone in zones}
        index = len(zones) + 1
        while "区域{0}".format(index) in names:
            index += 1
        return "区域{0}".format(index)

    # ---------------------------- 动作 ---------------------------- #
    def _on_new(self) -> None:
        zones = self._owner._zone_list()
        if len(zones) >= ZONE_MAX_COUNT:
            messagebox.showinfo("区域数量已达上限",
                                "最多支持 {0} 个区域，请先删除多余区域。".format(ZONE_MAX_COUNT),
                                parent=self)
            return
        name = self.var_name.get().strip()
        if not name or name == getattr(self, "_backfilled_name", ""):
            name = self._suggest_name(zones)
        if name in {zone.name for zone in zones}:
            messagebox.showinfo("名称重复", "区域名「{0}」已存在，请换一个名称。".format(name), parent=self)
            return
        spec = {"name": name,
                "category": self._owner._category_key(self.var_category.get()),
                "color": self._owner._next_zone_color()}
        self.withdraw()
        self._owner._begin_zone_draw(spec, None)

    def _on_redraw(self) -> None:
        index = self._selected_index()
        if index is None:
            return
        zones = self._owner._zone_list()
        if not (0 <= index < len(zones)):
            return
        zone = zones[index]
        spec = {"name": zone.name,
                "category": str(getattr(zone, "category", "all") or "all"),
                "color": str(getattr(zone, "color", "") or "")}
        self.withdraw()
        self._owner._begin_zone_draw(spec, index)

    def _on_toggle(self) -> None:
        index = self._selected_index()
        if index is None:
            return
        self._owner._toggle_zone(index)
        self.refresh()

    def _on_set_primary(self) -> None:
        """把选中区域设为唯一主区域（单选语义：其余区域自动降级为附加区域）。"""
        index = self._selected_index()
        if index is None:
            return
        zones = self._owner._zone_list()
        if not (0 <= index < len(zones)):
            return
        zone = zones[index]
        if bool(getattr(zone, "primary", False)):
            self._flash_hint("区域「{0}」已是主区域".format(zone.name), accent=False)
            return
        previous = self._owner._primary_zone()
        previous_name = str(getattr(previous, "name", "") or "")
        if not self._owner._set_zone_primary(index):
            return
        self.refresh()
        self._hint_hold_until = time.monotonic() + 1.5
        self._flash_hint("主区域已切换为「{0}」{1}".format(
            zone.name,
            "（原主区域「{0}」转为附加区域）".format(previous_name) if previous_name else ""))

    def _on_delete(self) -> None:
        index = self._selected_index()
        if index is None:
            return
        zones = self._owner._zone_list()
        if not (0 <= index < len(zones)):
            return
        zone = zones[index]
        if not messagebox.askyesno(
            "删除区域",
            "确定删除区域「{0}」？\n仅移除该区域配置，不会删除任何文件。".format(zone.name),
            parent=self,
        ):
            return
        self._owner._delete_zone(index)
        self.refresh()

    def _on_save(self) -> None:
        if not self._owner._zone_list():
            messagebox.showinfo("没有可保存的区域", "请先新增并绘制至少一个区域。", parent=self)
            return
        if not messagebox.askyesno(
            "确认写入配置",
            "即将改写配置文件：\n{0}\n\n仅替换 zones.items，并确保 zones.enabled 为 true，"
            "其余配置与注释保持不变。\n\n是否继续？".format(self._owner._config_path),
            parent=self,
        ):
            return
        try:
            self._owner._write_zones_to_config()
        except Exception as exc:  # noqa: BLE001 - 面向用户的错误提示
            LOGGER.error("写入区域配置失败", exc_info=True)
            messagebox.showerror("写入失败", "写入 config.yaml 失败：{0}".format(exc), parent=self)
            return
        messagebox.showinfo("已保存",
                            "区域配置已写入：\n{0}\n下次启动会自动加载。".format(self._owner._config_path),
                            parent=self)

    def _on_clear_all(self) -> None:
        """清除全部区域：只清空内存中的区域列表，落盘仍由「保存到配置」完成。"""
        zones = self._owner._zone_list()
        if not zones:
            messagebox.showinfo("没有可清除的区域", self.EMPTY_HINT, parent=self)
            return
        if self._owner._is_running():
            messagebox.showinfo("识别进行中",
                                "识别运行期间不能清除区域，请先在主界面点击「停止」。", parent=self)
            return
        if not messagebox.askyesno(
            "清除全部区域",
            "确定清除全部 {0} 个区域（含主区域）？\n\n"
            "仅清空界面中的区域列表，不会删除任何文件；"
            "如需同步到配置文件，请在清除后点击「保存到配置」。".format(len(zones)),
            parent=self,
        ):
            return
        self._owner._zones = []
        self._owner._zone_draw_active = False
        self._owner._zone_pending = None
        self._owner._after_zone_change()
        self.refresh()
        self._owner._append_log_line("已清除全部区域（共 {0} 个）".format(len(zones)))
        self._owner.var_status.set("已清除全部区域，请重新绘制第一个区域（将自动作为主区域）。")

    def _on_close(self) -> None:
        # 先清掉临时提示的高亮定时器，避免窗口销毁后回调再触发 TclError
        job = getattr(self, "_hint_job", None)
        if job is not None:
            try:
                self.after_cancel(job)
            except Exception:  # noqa: BLE001
                LOGGER.debug("取消提示高亮任务失败", exc_info=True)
            self._hint_job = None
        try:
            self._owner._zone_dialog = None
        except Exception:  # noqa: BLE001
            LOGGER.debug("清理区域面板引用失败", exc_info=True)
        try:
            self.destroy()
        except Exception:  # noqa: BLE001
            LOGGER.debug("销毁区域面板失败", exc_info=True)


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
