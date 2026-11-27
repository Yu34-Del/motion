"""ROI（识别区域）交互式绘制组件。

本模块只负责「在画面上用手工点选的方式画出一个多边形识别区域」，并把结果
交给界面层（src/gui.py）保存 / 应用。它不参与检测与统计，也不修改配置文件。

依赖限制：仅使用项目已有的 tkinter / OpenCV / numpy / Pillow，不引入新依赖。

交互约定（与界面提示文字一致）：
- 左键单击     ：添加一个顶点；
- 右键 / 双击  ：闭合多边形（顶点数必须 ≥ 3，不足时通过状态栏提示）；
- Backspace    ：撤销上一个顶点（已闭合时先回到未闭合状态）；
- Esc          ：取消本次绘制，恢复到进入绘制前的区域；
- 已经闭合时   ：左键按住顶点可拖动微调（命中半径 8 像素）。

坐标换算：
画面控件里显示的图像是经过等比缩放的（可能还带左右/上下留白），而 ROI 必须
保存在原始帧坐标系中，因此所有鼠标坐标都先通过 _to_source() 换算回原始帧，
再参与多边形计算；反向绘制时用 _to_display() 把原始帧坐标换算到显示坐标。
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LOGGER = logging.getLogger("traffic.roi_editor")

# 顶点命中半径（显示坐标像素）
HIT_RADIUS = 8

# 强调色（BGR）
ACCENT_BGR: Tuple[int, int, int] = (0, 220, 0)
POINT_FILL_BGR: Tuple[int, int, int] = (255, 255, 255)

HINT_TEXT = "左键加点 · 右键/双击闭合 · Backspace 撤销 · Esc 取消"

# 中文字体候选（Windows 常见字体，缺失时退回 PIL 内置字体）
_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\Deng.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
)

_font_cache: dict = {}


def load_cn_font(size: int) -> Any:
    """加载中文字体，按字号缓存；全部缺失时退回 PIL 内置字体。"""
    size = max(10, int(size))
    if size in _font_cache:
        return _font_cache[size]
    for candidate in _FONT_CANDIDATES:
        try:
            if Path(candidate).exists():
                font = ImageFont.truetype(candidate, size)
                _font_cache[size] = font
                return font
        except Exception:  # 字体损坏 / 不被支持时继续尝试下一个
            continue
    font = ImageFont.load_default()
    _font_cache[size] = font
    return font


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: Any) -> int:
    """测量文字宽度，兼容新旧 Pillow 版本。"""
    try:
        return int(draw.textlength(text, font=font))
    except Exception:
        try:
            return int(font.getbbox(text)[2])
        except Exception:
            return int(len(text) * 8)


class RoiEditor:
    """绑定到画面控件的 ROI 交互绘制器。

    典型用法（见 src/gui.py）：
        editor = RoiEditor(panel.image_label, panel.display_image, on_status=..., on_finish=...)
        editor.set_source_frame(first_frame)      # 选择视频后抓首帧
        editor.begin(existing_points)             # 进入绘制模式（可带初始区域）
        editor.cancel() / editor.commit()         # 取消 / 确认
    """

    def __init__(self,
                 label: Any,
                 display: Callable[[Image.Image], None],
                 master: Optional[Any] = None,
                 on_status: Optional[Callable[[str], None]] = None,
                 on_finish: Optional[Callable[[List[Tuple[float, float]]], None]] = None) -> None:
        self._label = label
        self._display = display
        self._master = master if master is not None else label.winfo_toplevel()
        self._on_status = on_status or (lambda _text: None)
        self._on_finish = on_finish or (lambda _points: None)

        self._source: Optional[np.ndarray] = None      # 绘制底图（原始帧，BGR）
        self._points: List[Tuple[float, float]] = []   # 顶点（原始帧坐标）
        self._backup: List[Tuple[float, float]] = []   # 进入绘制前的区域（Esc 恢复用）
        self._closed = False
        self._editing = False
        self._drag_index: Optional[int] = None
        self._highlight: Optional[int] = None
        self._mouse: Optional[Tuple[float, float]] = None  # 鼠标显示坐标

        self._scale = 1.0
        self._scale_x = 1.0
        self._scale_y = 1.0
        self._offset = (0.0, 0.0)
        self._disp_size = (0, 0)
        self._bindings: List[Tuple[Any, str, str]] = []
        self._name = "识别区域"

    # ------------------------------------------------------------------ #
    # 状态查询
    # ------------------------------------------------------------------ #
    @property
    def is_editing(self) -> bool:
        return self._editing

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def vertex_count(self) -> int:
        return len(self._points)

    @property
    def points_pixels(self) -> List[Tuple[float, float]]:
        return list(self._points)

    @property
    def has_source(self) -> bool:
        return self._source is not None

    def source_size(self) -> Tuple[int, int]:
        """原始帧尺寸 (width, height)；无底图时返回 (0, 0)。"""
        if self._source is None:
            return (0, 0)
        height, width = self._source.shape[:2]
        return (width, height)

    def normalized_points(self) -> List[List[float]]:
        """当前多边形的归一化坐标（保存到 config.yaml 用）。"""
        width, height = self.source_size()
        if width <= 0 or height <= 0 or len(self._points) < 3:
            return []
        return [[round(float(x) / width, 6), round(float(y) / height, 6)]
                for x, y in self._points]

    # ------------------------------------------------------------------ #
    # 底图
    # ------------------------------------------------------------------ #
    def set_source_frame(self, frame: Optional[np.ndarray]) -> None:
        """设置绘制底图（通常是视频首帧）。"""
        self._source = None if frame is None else frame.copy()
        if self._source is not None:
            self._scale, self._offset = 1.0, (0.0, 0.0)
            self._scale_x, self._scale_y = 1.0, 1.0
            self._disp_size = self.source_size()

    # ------------------------------------------------------------------ #
    # 进入 / 退出绘制
    # ------------------------------------------------------------------ #
    def begin(self, points: Optional[Sequence[Sequence[float]]] = None,
              name: str = "识别区域") -> bool:
        """进入绘制模式；points 为初始区域（归一化坐标或像素坐标均可）。"""
        if self._source is None:
            self._on_status("请先选择视频，抓取首帧后才能绘制识别区域")
            return False

        self._name = name or "识别区域"
        self._backup = list(self._points)
        if points:
            self._points = [self._pixel(p) for p in points]
            self._closed = len(self._points) >= 3
        else:
            self._points = []
            self._closed = False
        self._editing = True
        self._drag_index = None
        self._highlight = None
        self._mouse = None
        self._bind_events()
        self._on_status(HINT_TEXT)
        self.render()
        LOGGER.info("进入 ROI 绘制模式（初始顶点 %d）", len(self._points))
        return True

    def commit(self) -> Optional[List[Tuple[float, float]]]:
        """确认当前多边形（必须 ≥ 3 顶点），并把结果回调给界面层。"""
        if len(self._points) < 3:
            self._on_status("识别区域至少需要 3 个顶点，请在画面上继续点击")
            return None
        self._closed = True
        self._editing = False
        self._drag_index = None
        self._highlight = None
        self._unbind_events()
        self.render()
        points = list(self._points)
        self._on_status(f"识别区域已应用：{len(points)} 顶点")
        self._on_finish(points)
        LOGGER.info("ROI 绘制完成：%d 顶点", len(points))
        return points

    def cancel(self) -> None:
        """取消本次绘制并恢复原有区域。"""
        self._editing = False
        self._closed = False
        self._drag_index = None
        self._highlight = None
        self._points = list(self._backup)
        self._closed = len(self._points) >= 3
        self._unbind_events()
        self.render()
        self._on_status("已取消绘制，恢复原识别区域" if self._points else "已取消绘制")

    def reset_points(self) -> None:
        """清空顶点（「清除区域」时使用），恢复整帧识别。"""
        self._points = []
        self._backup = []
        self._closed = False
        self._drag_index = None
        self._highlight = None
        self._unbind_events()
        self._editing = False
        self.render()

    def set_points(self, points: Optional[Sequence[Sequence[float]]]) -> None:
        """直接设置区域（不进入绘制模式），用于外部同步配置中的区域。"""
        self._points = [self._pixel(p) for p in points] if points else []
        self._backup = list(self._points)
        self._closed = len(self._points) >= 3

    # ------------------------------------------------------------------ #
    # 坐标换算
    # ------------------------------------------------------------------ #
    def _pixel(self, point: Sequence[float]) -> Tuple[float, float]:
        """把归一化坐标或像素坐标统一换算成原图像素坐标并裁剪到画面内。"""
        width, height = self.source_size()
        safe_w = float(max(width, 1))
        safe_h = float(max(height, 1))
        x = float(point[0])
        y = float(point[1])
        # 分量都落在 0~1 之间时按归一化坐标处理
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            x *= safe_w
            y *= safe_h
        return (min(max(x, 0.0), safe_w - 1.0), min(max(y, 0.0), safe_h - 1.0))

    def _to_source(self, point: Sequence[float]) -> Tuple[float, float]:
        """显示坐标 -> 原始帧坐标（关键换算：抵消缩放与居中留白）。

        使用 x/y 各自的缩放比（显示尺寸由原始尺寸缩放后取整，两轴比例可能略有差异），
        保证显示区域四角能精确映射回原图四角，不留亚像素累积误差。
        """
        width, height = self.source_size()
        sx = self._scale_x if self._scale_x > 0 else 1.0
        sy = self._scale_y if self._scale_y > 0 else 1.0
        x = (float(point[0]) - self._offset[0]) / sx
        y = (float(point[1]) - self._offset[1]) / sy
        return (min(max(x, 0.0), float(max(width - 1, 0))),
                min(max(y, 0.0), float(max(height - 1, 0))))

    def _to_display(self, point: Sequence[float]) -> Tuple[float, float]:
        """原始帧坐标 -> 显示坐标。"""
        return (float(point[0]) * self._scale_x + self._offset[0],
                float(point[1]) * self._scale_y + self._offset[1])

    def _hit_vertex(self, disp_point: Sequence[float]) -> Optional[int]:
        """返回命中的顶点序号（显示坐标距离 ≤ HIT_RADIUS）。"""
        best_index: Optional[int] = None
        best_distance = float(HIT_RADIUS)
        for index, point in enumerate(self._points):
            dx = self._to_display(point)[0] - float(disp_point[0])
            dy = self._to_display(point)[1] - float(disp_point[1])
            distance = math.hypot(dx, dy)
            if distance <= best_distance:
                best_index, best_distance = index, distance
        return best_index

    # ------------------------------------------------------------------ #
    # 事件绑定
    # ------------------------------------------------------------------ #
    def _bind_events(self) -> None:
        if self._bindings:
            return
        pairs = [
            (self._label, "<Button-1>", self._on_left_click),
            (self._label, "<B1-Motion>", self._on_drag),
            (self._label, "<ButtonRelease-1>", self._on_release),
            (self._label, "<Motion>", self._on_motion),
            (self._label, "<Leave>", self._on_leave),
            (self._label, "<Button-3>", self._on_right_click),
            (self._label, "<Double-Button-1>", self._on_double_click),
            (self._master, "<BackSpace>", self._on_undo),
            (self._master, "<Escape>", self._on_escape),
        ]
        for widget, sequence, handler in pairs:
            funcid = widget.bind(sequence, handler, add="+")
            self._bindings.append((widget, sequence, funcid))

    def _unbind_events(self) -> None:
        for widget, sequence, funcid in self._bindings:
            try:
                widget.unbind(sequence, funcid)
            except Exception:
                LOGGER.debug("解绑事件失败：%s", sequence, exc_info=True)
        self._bindings = []
        self._mouse = None

    # -- 鼠标 ---------------------------------------------------------- #
    def _on_left_click(self, event: Any) -> str:
        if not self._editing:
            return ""
        if self._closed:
            # 已闭合：命中顶点则拖动微调；点空白处则开始重新绘制
            index = self._hit_vertex((event.x, event.y))
            if index is not None:
                self._drag_index = index
                self._highlight = index
                self.render()
                return "break"
            self._points = [self._to_source((event.x, event.y))]
            self._closed = False
            self._drag_index = None
            self._highlight = None
            self._mouse = (event.x, event.y)
            self._on_status(f"已重新开始绘制（当前 1 顶点），{HINT_TEXT}")
            self.render()
            return "break"
        self._points.append(self._to_source((event.x, event.y)))
        self._closed = False
        self._mouse = (event.x, event.y)
        self._on_status(f"{HINT_TEXT}（当前 {len(self._points)} 顶点）")
        self.render()
        return "break"

    def _on_drag(self, event: Any) -> str:
        if not self._editing:
            return ""
        if self._drag_index is not None:
            self._points[self._drag_index] = self._to_source((event.x, event.y))
            self._highlight = self._drag_index
        else:
            self._mouse = (event.x, event.y)
        self.render()
        return "break"

    def _on_release(self, _event: Any) -> str:
        if self._drag_index is not None:
            self._drag_index = None
            self._on_status(f"{HINT_TEXT}（当前 {len(self._points)} 顶点）")
            self.render()
        return ""

    def _on_motion(self, event: Any) -> str:
        if not self._editing:
            return ""
        self._mouse = (event.x, event.y)
        if self._closed:
            index = self._hit_vertex((event.x, event.y))
            if index != self._highlight:
                self._highlight = index
        self.render()
        return ""

    def _on_leave(self, _event: Any) -> str:
        if self._editing:
            self._mouse = None
            self._highlight = None
            self.render()
        return ""

    def _on_right_click(self, _event: Any) -> str:
        if not self._editing:
            return ""
        self.commit()
        return "break"

    def _on_double_click(self, _event: Any) -> str:
        if not self._editing:
            return ""
        if self._closed:
            return "break"
        # 双击的第一击已经添加过一个顶点；若与倒数第二点几乎重合则去掉重复点
        self._dedupe_tail()
        self.commit()
        return "break"

    def _dedupe_tail(self) -> None:
        """去掉末尾与前一点几乎重合的顶点（双击闭合时的重复点击防护）。"""
        if len(self._points) < 2:
            return
        last = self._points[-1]
        prev = self._points[-2]
        if math.hypot(last[0] - prev[0], last[1] - prev[1]) < 3.0 and len(self._points) > 3:
            self._points.pop()

    # -- 键盘 ---------------------------------------------------------- #
    def _on_undo(self, _event: Any) -> str:
        if not self._editing:
            return ""
        if not self._points:
            return "break"
        if self._closed:
            # 已闭合：先回到未闭合状态，再撤销最后添加的顶点
            self._closed = False
            self._points.pop()
            self._on_status(f"已回到绘制状态（当前 {len(self._points)} 顶点）；"
                            f"{HINT_TEXT}")
        else:
            self._points.pop()
            self._on_status(f"已撤销一个顶点（当前 {len(self._points)} 顶点）；{HINT_TEXT}")
        self._highlight = None
        self.render()
        return "break"

    def _on_escape(self, _event: Any) -> str:
        if not self._editing:
            return ""
        self.cancel()
        return "break"

    # ------------------------------------------------------------------ #
    # 渲染
    # ------------------------------------------------------------------ #
    def compose_frame(self, with_text: bool = True) -> Optional[np.ndarray]:
        """在原始帧尺寸上合成 ROI 标注图（BGR），导出预览与界面显示共用。"""
        if self._source is None:
            return None
        frame = self._source.copy()
        height, width = frame.shape[:2]
        thickness = max(3, int(min(width, height) / 250))
        radius = max(5, int(min(width, height) / 150))
        points = [(int(round(x)), int(round(y))) for x, y in self._points]

        # 1) 闭合预览：区域外半透明暗化
        if self._closed and len(points) >= 3:
            polygon = np.array(points, dtype=np.int32)
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(mask, [polygon], 255)
            outside = mask == 0
            frame[outside] = (frame[outside].astype(np.float32) * 0.45).astype(np.uint8)
            cv2.polylines(frame, [polygon], True, ACCENT_BGR, thickness, cv2.LINE_AA)
        elif len(points) >= 2:
            cv2.polylines(frame, [np.array(points, dtype=np.int32)], False,
                          ACCENT_BGR, thickness, cv2.LINE_AA)

        # 2) 未闭合时的橡皮筋线（跟随鼠标）
        if not self._closed and points and self._mouse is not None:
            cursor = self._to_source(self._mouse)
            cv2.line(frame, points[-1],
                     (int(round(cursor[0])), int(round(cursor[1]))),
                     ACCENT_BGR, thickness, cv2.LINE_AA)

        # 3) 顶点圆点（悬停 / 拖动时高亮放大）
        for index, point in enumerate(points):
            active = index in (self._drag_index, self._highlight)
            outer = radius + (4 if active else 2)
            cv2.circle(frame, point, outer, ACCENT_BGR, thickness, cv2.LINE_AA)
            cv2.circle(frame, point, radius + (2 if active else 0),
                       POINT_FILL_BGR, -1, cv2.LINE_AA)

        if not with_text:
            return frame

        # 4) 文字层（序号 / 提示 / 角标）：中文字符必须用 PIL 绘制
        font_size = max(16, int(min(width, height) * 0.026))
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self._draw_labels(image, points, font_size, thickness)
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    def _draw_labels(self, image: Image.Image, points: Sequence[Tuple[int, int]],
                     font_size: int, thickness: int) -> None:
        """在图像上绘制顶点序号、操作提示与右上角区域角标。"""
        draw = ImageDraw.Draw(image, "RGBA")
        font = load_cn_font(font_size)
        small = load_cn_font(max(12, int(font_size * 0.78)))
        img_w, img_h = image.size

        # 顶点序号
        for index, (x, y) in enumerate(points):
            text = str(index + 1)
            tx = min(max(x + thickness + 4, 2), img_w - 30)
            ty = min(max(y - font_size * 1.05, 2), img_h - font_size - 4)
            draw.text((tx + 1, ty + 1), text, font=font, fill=(0, 0, 0, 200))
            draw.text((tx, ty), text, font=font, fill=(255, 255, 255, 240))

        # 底部操作提示条
        hint_w = _text_width(draw, HINT_TEXT, small)
        pad = max(8, int(font_size * 0.45))
        box_w = hint_w + pad * 2
        box_h = int(font_size * 1.6)
        box_x = max(int((img_w - box_w) / 2), 4)
        box_y = max(img_h - box_h - pad, 4)
        self._rounded_box(draw, (box_x, box_y, box_x + box_w, box_y + box_h),
                          fill=(15, 23, 42, 205), outline=(0, 220, 0, 200))
        draw.text((box_x + pad, box_y + int(box_h * 0.18)), HINT_TEXT,
                  font=small, fill=(226, 232, 240, 245))

        # 右上角区域角标
        state = "已闭合" if self._closed else "绘制中"
        badge = f"{self._name}：{len(self._points)} 顶点 · {state}"
        badge_w = _text_width(draw, badge, small)
        bpad = max(8, int(font_size * 0.4))
        bw = badge_w + bpad * 2
        bh = int(font_size * 1.55)
        bx = max(img_w - bw - max(6, int(font_size * 0.4)), 4)
        by = max(6, int(font_size * 0.4))
        self._rounded_box(draw, (bx, by, bx + bw, by + bh),
                          fill=(15, 23, 42, 210), outline=(0, 220, 0, 220))
        draw.text((bx + bpad, by + int(bh * 0.16)), badge, font=small,
                  fill=(134, 239, 172, 250))

    @staticmethod
    def _rounded_box(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int],
                     fill: Tuple[int, int, int, int],
                     outline: Tuple[int, int, int, int]) -> None:
        """绘制半透明圆角矩形（Pillow 版本过低时退回直角矩形）。"""
        try:
            draw.rounded_rectangle(box, radius=8, fill=fill, outline=outline, width=1)
        except Exception:
            draw.rectangle(box, fill=fill, outline=outline, width=1)

    def render(self) -> None:
        """把当前状态渲染到画面控件（自动等比缩放并居中）。"""
        composed = self.compose_frame(with_text=False)
        if composed is None:
            return
        height, width = composed.shape[:2]
        label_w = max(int(self._label.winfo_width()), 160)
        label_h = max(int(self._label.winfo_height()), 120)

        # 等比缩放：与 VideoPanel 使用同一套 thumbnail 逻辑，保证坐标换算一致
        scale = min(label_w / float(width), label_h / float(height))
        scale = scale if scale > 0 else 1.0
        disp_w = max(1, int(width * scale))
        disp_h = max(1, int(height * scale))
        # 用取整后的实际显示尺寸反推两轴缩放比：显示像素 [0, disp-1] 精确对应原图 [0, 尺寸-1]，
        # 保证画面四角与边界处的点击坐标不留系统性偏差
        self._scale_x = (disp_w - 1) / float(width - 1) if width > 1 and disp_w > 1 else 1.0
        self._scale_y = (disp_h - 1) / float(height - 1) if height > 1 and disp_h > 1 else 1.0
        self._scale = min(self._scale_x, self._scale_y)
        self._offset = ((label_w - disp_w) / 2.0, (label_h - disp_h) / 2.0)
        self._disp_size = (disp_w, disp_h)

        resized = cv2.resize(composed, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        image = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))

        # 文字在显示尺寸上绘制，保证缩放后仍然清晰
        points = [(int(round(self._to_display(point)[0])),
                   int(round(self._to_display(point)[1]))) for point in self._points]
        lines = max(2, int(min(disp_w, disp_h) / 260))
        self._draw_labels(image, points, 14, lines)

        try:
            self._display(image)
        except Exception:
            LOGGER.warning("ROI 画面渲染失败", exc_info=True)
