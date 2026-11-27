"""可视化模块。

负责在视频帧上绘制：
1. 目标检测框与跟踪 ID；
2. ROI 区域轮廓；
3. 左上角实时统计面板（各类别累计数量 + 当前画面数量 + FPS）；
4. 右下角累计计数折线趋势图；
5. 顶部超阈值告警提示条。

说明：OpenCV 的 putText 不支持中文，为正常显示中文面板，这里使用 Pillow 绘制文本，
并自动加载 Windows 自带的中文字体（msyh.ttc）；若字体缺失则回退为英文标签。
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .alert import AlertManager
from .config import CLASS_NAME_CN, AppConfig
from .counter import TrackCounter
from .detector import Detection
from .roi import ROIManager

LOGGER = logging.getLogger("traffic.visualizer")

# 各类别检测框颜色（BGR）
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "person": (0, 220, 0),
    "bicycle": (255, 140, 0),
    "car": (0, 165, 255),
    "motorcycle": (255, 0, 255),
    "bus": (0, 255, 255),
    "truck": (255, 60, 120),
}
DEFAULT_COLOR = (200, 200, 200)

# 折线趋势颜色（RGB，Pillow 使用）
TREND_COLORS: Dict[str, Tuple[int, int, int]] = {
    "total": (0, 255, 255),
    "person": (0, 220, 0),
    "vehicle": (255, 150, 0),
}

# Windows 常见中文字体候选
FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
]


class Visualizer:
    """画面标注与统计面板绘制。"""

    def __init__(self, cfg: AppConfig, class_names: Sequence[str]):
        self.cfg = cfg
        self.class_names = list(class_names)
        self.draw_roi = bool(cfg.roi.draw)
        self._font_cache: Dict[int, ImageFont.FreeTypeFont] = {}
        self._text_cache: Dict[Tuple[int, str], int] = {}
        self._font_path: Optional[str] = self._find_font()
        self.use_cn = self._font_path is not None
        if not self.use_cn:
            LOGGER.warning("未找到中文字体，统计面板将使用英文标签")

    # ------------------------------------------------------------------ #
    # 字体与文本工具
    # ------------------------------------------------------------------ #
    @staticmethod
    def _find_font() -> Optional[str]:
        for path in FONT_CANDIDATES:
            try:
                ImageFont.truetype(path, 16)
                return path
            except Exception:  # 字体不存在或无法加载
                continue
        return None

    def _font(self, size: int) -> ImageFont.FreeTypeFont:
        size = max(int(size), 12)
        if size not in self._font_cache:
            if self._font_path:
                self._font_cache[size] = ImageFont.truetype(self._font_path, size)
            else:
                self._font_cache[size] = ImageFont.load_default()
        return self._font_cache[size]

    def _label(self, cls_name: str) -> str:
        """类别显示名：优先中文，无字体时用英文。"""
        if self.use_cn:
            return CLASS_NAME_CN.get(cls_name, cls_name)
        return cls_name

    # ------------------------------------------------------------------ #
    # 主入口
    # ------------------------------------------------------------------ #
    def draw(self, frame: np.ndarray, detections: Sequence[Detection],
             roi_manager: ROIManager, counter: TrackCounter,
             alert_manager: AlertManager, frame_index: int, fps: float,
             inside_flags: Optional[Sequence[bool]] = None) -> np.ndarray:
        """在原始帧上绘制全部可视化元素，返回标注后的帧。

        Args:
            inside_flags: 与 detections 等长的布尔序列，表示该目标是否位于 ROI 内；
                          位于 ROI 内的目标框加粗并标注 "IN"。
        """
        # 1) OpenCV 绘制检测框（英文标签，渲染效率高）
        frame = self._draw_detections(frame, detections, inside_flags, counter)

        # 2) ROI 区域
        if self.draw_roi:
            frame = roi_manager.draw(frame)

        # 3) Pillow 绘制中文面板 / 折线图 / 告警条
        frame = self._draw_overlay(frame, counter, alert_manager, frame_index, fps)
        return frame

    # ------------------------------------------------------------------ #
    # 检测框
    # ------------------------------------------------------------------ #
    def _draw_detections(self, frame: np.ndarray, detections: Sequence[Detection],
                         inside_flags: Optional[Sequence[bool]],
                         counter: Optional[TrackCounter] = None) -> np.ndarray:
        height = frame.shape[0]
        thickness = max(1, int(round(height / 480.0)))

        for index, det in enumerate(detections):
            x1, y1, x2, y2 = [int(round(v)) for v in det.xyxy]
            # 稳定化开启时，画面标签显示轨迹级稳定类别（与计数口径一致），否则用当帧类别
            display_cls = det.cls_name
            if counter is not None:
                stable = counter.stable_class(det.track_id)
                if stable:
                    display_cls = stable
            color = CLASS_COLORS.get(display_cls, DEFAULT_COLOR)
            in_roi = bool(inside_flags[index]) if inside_flags and index < len(inside_flags) else True
            box_thickness = thickness + 1 if in_roi else thickness

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thickness)

            tag = display_cls if det.track_id is None else f"{display_cls}#{det.track_id}"
            tag = f"{tag} {det.conf:.2f}"
            if in_roi:
                tag += " IN"

            (text_w, text_h), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            label_y = max(y1 - text_h - baseline - 2, 0)
            cv2.rectangle(frame, (x1, label_y), (x1 + text_w + 4, label_y + text_h + baseline + 4),
                          color, -1)
            text_color = (0, 0, 0) if sum(color) > 380 else (255, 255, 255)
            cv2.putText(frame, tag, (x1 + 2, label_y + text_h + 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, text_color, 1, cv2.LINE_AA)
        return frame

    # ------------------------------------------------------------------ #
    # 面板 / 折线 / 告警
    # ------------------------------------------------------------------ #
    def _text_width(self, text: str, font) -> int:
        """文本像素宽度（带缓存，避免每帧重复测量）。"""
        key = (id(font), text)
        cached = self._text_cache.get(key)
        if cached is not None:
            return cached
        try:
            width = int(font.getlength(text))
        except Exception:  # 极老版本 Pillow 无 getlength
            width = int(font.getbbox(text)[2])
        if len(self._text_cache) > 8192:
            self._text_cache.clear()
        self._text_cache[key] = width
        return width

    @staticmethod
    def _blend_region(frame: np.ndarray, rect: Sequence[float],
                      painter) -> np.ndarray:
        """只在 rect 指定的小区域做 RGBA 叠加，避免全图转换与合成。

        painter(draw, ox, oy) 在局部图层上绘制，坐标需减去 (ox, oy)。
        """
        height, width = frame.shape[:2]
        x0 = max(int(rect[0]), 0)
        y0 = max(int(rect[1]), 0)
        x1 = min(int(rect[2]), width)
        y1 = min(int(rect[3]), height)
        if x1 - x0 < 1 or y1 - y0 < 1:
            return frame
        view = frame[y0:y1, x0:x1]
        base = Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)).convert("RGBA")
        layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
        painter(ImageDraw.Draw(layer), x0, y0)
        merged = Image.alpha_composite(base, layer)
        view[:] = cv2.cvtColor(np.array(merged.convert("RGB")), cv2.COLOR_RGB2BGR)
        return frame

    def _draw_overlay(self, frame: np.ndarray, counter: TrackCounter,
                      alert_manager: AlertManager, frame_index: int, fps: float) -> np.ndarray:
        height, width = frame.shape[:2]
        # UI 元素按画面尺寸等比放大，但设上限：4K 帧下若不设上限会把面板放大 3 倍，
        # 既显得过大，也让 Pillow 合成的面积成本暴涨
        scale = min(max(min(width / 1280.0, height / 720.0), 0.55), 2.0)

        base_size = int(18 * scale)
        title_size = int(20 * scale)
        font = self._font(base_size)
        title_font = self._font(title_size)

        # ---------- 顶部告警条 ----------
        alert_messages = alert_manager.active_messages if alert_manager else []
        panel_top = int(12 * scale)
        if alert_messages:
            bar_h = int(len(alert_messages) * (base_size + 8 * scale) + 14 * scale)
            messages = list(alert_messages)
            step = int(base_size + 8 * scale)

            def _paint_alert(draw, ox, oy, msgs=messages, h=bar_h, st=step):
                draw.rectangle([ox, oy, ox + width, oy + h], fill=(200, 30, 30, 190))
                draw.rectangle([ox + 2, oy + 2, ox + width - 3, oy + h - 3],
                               outline=(255, 255, 255, 230), width=2)
                for i, message in enumerate(msgs):
                    draw.text((ox + int(14 * scale), oy + int(6 * scale) + i * st),
                              f"警告: {message}", font=font, fill=(255, 255, 255, 255))

            frame = self._blend_region(frame, (0, 0, width, bar_h), _paint_alert)
            panel_top = bar_h + int(10 * scale)

        # ---------- 左上统计面板 ----------
        lines: List[Tuple[str, Tuple[int, int, int]]] = []
        lines.append((f"帧: {frame_index}   FPS: {fps:.1f}   活跃轨迹: {len(counter.seen_track_ids)}",
                      (200, 220, 255)))
        lines.append((f"累计进入: {counter.total_count}   当前在区: {counter.total_current}",
                      (0, 255, 255)))
        for cls_name in self.class_names:
            text = (f"{self._label(cls_name)}: 累计 {counter.cumulative.get(cls_name, 0)}"
                    f"   当前 {counter.current.get(cls_name, 0)}")
            lines.append((text, (230, 230, 230)))

        title = "人流 / 车流监控统计" if self.use_cn else "Traffic Monitoring"
        padding = int(10 * scale)
        line_h = int(base_size + 7 * scale)

        # 面板宽度按最长文本自适应（宽度测量带缓存）
        max_text_w = 0
        for text, _ in lines:
            max_text_w = max(max_text_w, self._text_width(text, font))
        title_w = self._text_width(title, title_font)
        panel_w = int(max(max_text_w, title_w) + padding * 2 + 8 * scale)
        panel_h = int(padding * 2 + line_h * (len(lines) + 1))

        panel_x = int(12 * scale)
        stroke = max(1, int(scale))

        def _paint_panel(draw, ox, oy):
            left = panel_x - ox
            top = panel_top - oy
            draw.rectangle([left, top, left + panel_w, top + panel_h], fill=(15, 15, 15, 175))
            draw.rectangle([left, top, left + panel_w, top + panel_h],
                           outline=(0, 200, 255, 220), width=stroke)
            text_x = left + padding
            text_y = top + padding
            draw.text((text_x, text_y), title, font=title_font, fill=(0, 230, 255, 255))
            text_y += line_h
            for text, color in lines:
                draw.text((text_x, text_y), text, font=font, fill=(*color, 255))
                text_y += line_h

        frame = self._blend_region(frame, (panel_x, panel_top, panel_x + panel_w,
                                           panel_top + panel_h), _paint_panel)

        # ---------- 右下折线趋势图 ----------
        frame = self._draw_trend(frame, counter, width, height, scale, base_size)
        return frame

    def _draw_trend(self, frame: np.ndarray, counter: TrackCounter, width: int, height: int,
                    scale: float, base_size: int) -> np.ndarray:
        """绘制累计计数折线趋势图（总数 / 行人 / 车辆）。"""
        history = counter.history
        if len(history) < 2:
            return frame

        chart_w = int(min(max(width * 0.28, 260 * scale), 420 * scale))
        chart_h = int(160 * scale)
        margin = int(14 * scale)
        x0 = width - chart_w - margin
        y0 = height - chart_h - margin

        font_small = self._font(int(base_size * 0.75))
        title = "累计计数趋势" if self.use_cn else "Count Trend"

        plot_x0 = x0 + int(8 * scale)
        plot_y0 = y0 + int(24 * scale)
        plot_w = chart_w - int(16 * scale)
        plot_h = chart_h - int(32 * scale)
        if plot_w <= 10 or plot_h <= 10:
            return frame

        # 构造三条曲线：总数、行人、车辆
        # 历史点过多时等距下采样（保留末点），既保证曲线形状又把折线段数控制在几百以内
        points_count = len(history)
        step = max(1, (points_count + 239) // 240)
        sampled = list(history[::step])
        if step > 1 and history:
            sampled.append(history[-1])

        series: Dict[str, List[float]] = {"total": [], "person": [], "vehicle": []}
        for _, snapshot in sampled:
            person = float(snapshot.get("person", 0))
            total = float(sum(snapshot.values()))
            series["total"].append(total)
            series["person"].append(person)
            series["vehicle"].append(total - person)

        max_value = max(max(values) for values in series.values() if values)
        max_value = max(max_value, 1.0)

        points_count = len(sampled)
        curves: List[Tuple[Tuple[int, int, int], List[Tuple[float, float]]]] = []
        for key, values in series.items():
            if not values:
                continue
            points = []
            for index, value in enumerate(values):
                px = plot_x0 + plot_w * index / max(points_count - 1, 1)
                py = plot_y0 + plot_h - plot_h * (value / max_value)
                points.append((px, py))
            if len(points) >= 2:
                curves.append((TREND_COLORS[key], points))

        legend_items = [("总", "total"), ("人", "person"), ("车", "vehicle")] if self.use_cn else \
                       [("All", "total"), ("P", "person"), ("V", "vehicle")]

        def _paint_trend(draw, ox, oy):
            left = x0 - ox
            top = y0 - oy
            draw.rectangle([left, top, left + chart_w, top + chart_h], fill=(15, 15, 15, 170))
            draw.rectangle([left, top, left + chart_w, top + chart_h],
                           outline=(120, 120, 120, 200), width=1)
            draw.text((left + int(8 * scale), top + int(5 * scale)), title,
                      font=font_small, fill=(200, 200, 200, 255))

            # 网格线（3 条水平线）
            for i in range(1, 3):
                gy = (plot_y0 + plot_h * i / 3) - oy
                draw.line([plot_x0 - ox, gy, (plot_x0 + plot_w) - ox, gy],
                          fill=(90, 90, 90, 120), width=1)

            for color, points in curves:
                draw.line([(px - ox, py - oy) for px, py in points],
                          fill=(*color, 240), width=max(1, int(2 * scale)))

            legend_y = top + chart_h - int(16 * scale)
            legend_x = plot_x0 - ox
            for text, key in legend_items:
                color = TREND_COLORS[key]
                draw.rectangle([legend_x, legend_y + 2,
                                legend_x + int(9 * scale), legend_y + int(11 * scale)],
                               fill=(*color, 240))
                draw.text((legend_x + int(12 * scale), legend_y), text,
                          font=font_small, fill=(220, 220, 220, 255))
                legend_x += int(46 * scale)

            draw.text((left + chart_w - int(58 * scale), top + int(5 * scale)),
                      f"max {int(max_value)}", font=font_small, fill=(200, 200, 200, 255))

        return self._blend_region(frame, (x0, y0, x0 + chart_w, y0 + chart_h), _paint_trend)
