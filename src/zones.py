"""多区域进出记录模块（P0 + P2）。

与 ``counter.TrackCounter`` 完全解耦，只做"区域维度"的进出记录：

1. ``ZoneRegion``  —— 命名区域：归一化多边形 + 独立颜色 + 独立类别筛选；
2. ``ZoneVisit``   —— 单个目标在单个区域里的一次进出（成对）记录；
3. ``ZoneTracker`` —— 逐帧驱动，产出进出事件、停留时长、峰值同时在场数、
   区域进出流量率（P2），并输出 zone_events.csv / zone_summary.csv 所需的行。

区域之间允许重叠：同一目标同一帧可以同时命中多个区域，各区域独立判定、
独立记录、互不干扰。原有拥挤度统计仍使用全量目标计数，与本模块无关。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import ZONE_CATEGORY_CN, ZONE_CATEGORY_CLASSES, ZONE_MAX_COUNT

LOGGER = logging.getLogger("traffic.zones")

#: 类别分组：行人组包含非机动车，机动车组为 car/bus/truck
ZONE_CLASS_GROUPS: Dict[str, List[str]] = {key: list(value) for key, value in ZONE_CATEGORY_CLASSES.items()}

#: 类别分组的界面名称
ZONE_CATEGORY_LABELS: Dict[str, str] = dict(ZONE_CATEGORY_CN)

#: 区域默认配色（按序分配给新增区域），写成 HEX 便于写入 YAML
ZONE_PRESET_COLORS: List[str] = [
    "#22c55e", "#38bdf8", "#f59e0b", "#f472b6",
    "#a78bfa", "#ef4444", "#14b8a6", "#eab308",
]

#: 中文字体候选（PIL 绘字用）
_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def normalize_category(value: Any) -> str:
    """把任意写法的类别分组统一成 person / vehicle / all。"""
    text = str(value or "").strip().lower()
    if text in ZONE_CLASS_GROUPS:
        return text
    if text in ("pedestrian", "people", "行人", "行人组", "非机动车"):
        return "person"
    if text in ("car", "机动车", "机动车组", "车辆"):
        return "vehicle"
    return "all"


def zone_classes(category: Any) -> List[str]:
    """区域关注的类别列表。"""
    return list(ZONE_CLASS_GROUPS.get(normalize_category(category), ZONE_CLASS_GROUPS["all"]))


def hex_to_bgr(color: Any, default: Tuple[int, int, int] = (0, 200, 0)) -> Tuple[int, int, int]:
    """HEX(#RRGGBB) / #RGB / 序列 → BGR 三元组。"""
    text = str(color or "").strip()
    if text.startswith("#"):
        text = text[1:]
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) == 6:
        try:
            r = int(text[0:2], 16)
            g = int(text[2:4], 16)
            b = int(text[4:6], 16)
            return (b, g, r)
        except ValueError:
            return default
    return default


def bgr_to_hex(bgr: Sequence[int]) -> str:
    """BGR 三元组 → #RRGGBB。"""
    b, g, r = (int(v) for v in list(bgr)[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def _load_font(size: int) -> Any:
    """加载中文字体，失败时退回 PIL 默认字体。"""
    from PIL import ImageFont  # 局部导入，避免无 PIL 环境下无法 import 本模块

    for candidate in _FONT_CANDIDATES:
        try:
            if candidate and __import__("pathlib").Path(candidate).exists():
                return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    return ImageFont.load_default()


# --------------------------------------------------------------------------- #
# 区域
# --------------------------------------------------------------------------- #
@dataclass
class ZoneRegion:
    """一个命名区域：几何 + 外观 + 类别筛选。"""

    name: str = "区域"
    points: List[List[float]] = field(default_factory=list)   # 归一化坐标
    category: str = "all"                                    # person / vehicle / all
    color: str = "#22c55e"                                   # HEX
    enabled: bool = True
    primary: bool = False                                    # 主区域：全系统唯一，承担计数/拥挤度/热力图/告警

    # ---------------------------- 只读属性 ---------------------------- #
    @property
    def classes(self) -> List[str]:
        return zone_classes(self.category)

    @property
    def category_label(self) -> str:
        return ZONE_CATEGORY_LABELS.get(normalize_category(self.category), "全部")

    @property
    def color_bgr(self) -> Tuple[int, int, int]:
        return hex_to_bgr(self.color)

    @property
    def valid(self) -> bool:
        return len(self.points) >= 3

    # ---------------------------- 几何 ---------------------------- #
    def resolve_points(self, width: int, height: int) -> np.ndarray:
        """归一化坐标 → 像素坐标（自动识别是否已经是像素坐标并裁剪到画面内）。"""
        width = max(int(width), 1)
        height = max(int(height), 1)
        if not self.points:
            return np.zeros((0, 2), dtype=np.int32)
        normalized = any(abs(float(p[0])) <= 1.0 and abs(float(p[1])) <= 1.0 for p in self.points)
        result: List[Tuple[int, int]] = []
        for point in self.points:
            x, y = float(point[0]), float(point[1])
            if normalized:
                x, y = x * width, y * height
            result.append((int(round(min(max(x, 0), width - 1))),
                           int(round(min(max(y, 0), height - 1)))))
        return np.array(result, dtype=np.int32)

    def contains_point(self, point: Sequence[float], width: int, height: int) -> bool:
        polygon = self.resolve_points(width, height)
        if len(polygon) < 3:
            return False
        return cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False) >= 0

    def contains_box(self, xyxy: Sequence[float], width: int, height: int) -> bool:
        """用框底边中点（接地点）判定目标是否在区域内，比框中心更贴近地面位置。"""
        try:
            x1, y1, x2, y2 = (float(v) for v in list(xyxy)[:4])
        except (TypeError, ValueError):
            return False
        return self.contains_point(((x1 + x2) / 2.0, y2), width, height)

    def area_pixels(self, width: int, height: int) -> float:
        polygon = self.resolve_points(width, height)
        if len(polygon) < 3:
            return 0.0
        return abs(float(cv2.contourArea(polygon.astype(np.float32))))

    def area_ratio(self, width: int, height: int) -> float:
        total = float(max(int(width), 1) * max(int(height), 1))
        return round(self.area_pixels(width, height) / total, 6) if total > 0 else 0.0

    # ---------------------------- 序列化 ---------------------------- #
    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "category": normalize_category(self.category),
            "category_label": self.category_label,
            "classes": self.classes,
            "color": self.color,
            "enabled": bool(self.enabled),
            "primary": bool(self.primary),
            "vertex_count": len(self.points),
            "points": [[round(float(p[0]), 6), round(float(p[1]), 6)] for p in self.points],
        }

    def clone(self) -> "ZoneRegion":
        return ZoneRegion(name=self.name,
                          points=[[float(p[0]), float(p[1])] for p in self.points],
                          category=normalize_category(self.category),
                          color=self.color,
                          enabled=bool(self.enabled),
                          primary=bool(self.primary))


def draw_zone(frame: np.ndarray, zone: ZoneRegion, alpha: float = 0.18) -> np.ndarray:
    """在画面上绘制单个区域：半透明填充 + 彩色描边（名称标签由 draw_zone_labels 统一绘制）。"""
    if frame is None or not zone.valid or not zone.enabled:
        return frame
    height, width = frame.shape[:2]
    polygon = zone.resolve_points(width, height)
    if len(polygon) < 3:
        return frame
    color = zone.color_bgr

    x0 = max(int(polygon[:, 0].min()), 0)
    y0 = max(int(polygon[:, 1].min()), 0)
    x1 = min(int(polygon[:, 0].max()) + 1, width)
    y1 = min(int(polygon[:, 1].max()) + 1, height)
    if x1 > x0 and y1 > y0:
        overlay = frame[y0:y1, x0:x1]
        mask = np.zeros(overlay.shape[:2], dtype=np.uint8)
        local = polygon - np.array([x0, y0], dtype=polygon.dtype)
        cv2.fillPoly(mask, [local], 255)
        color_layer = np.empty_like(overlay)
        color_layer[:] = color
        blended = cv2.addWeighted(overlay, 1.0 - float(alpha), color_layer, float(alpha), 0.0)
        np.copyto(overlay, blended, where=mask[:, :, None].astype(bool))

    cv2.polylines(frame, [polygon], isClosed=True, color=color,
                  thickness=3 if zone.primary else 2, lineType=cv2.LINE_AA)
    return frame


def draw_zone_labels(frame: np.ndarray, zones: Sequence[ZoneRegion]) -> np.ndarray:
    """在画面上为每个区域绘制中文名称标签（PIL 渲染，避免 cv2 中文乱码）。"""
    if frame is None:
        return frame
    labels = [zone for zone in zones if zone.valid and zone.enabled]
    if not labels:
        return frame
    try:
        from PIL import Image, ImageDraw

        height, width = frame.shape[:2]
        font_size = max(13, int(min(width, height) * 0.022))
        font = _load_font(font_size)
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)
        for zone in labels:
            polygon = zone.resolve_points(width, height)
            if len(polygon) < 3:
                continue
            lx = max(int(polygon[:, 0].min()), 2)
            ly = max(int(polygon[:, 1].min()) - font_size - 6, 2)
            text = f"主区域·{zone.name}·全部" if zone.primary else f"{zone.name}·{zone.category_label}"
            try:
                text_w = int(draw.textlength(text, font=font))
            except Exception:
                text_w = len(text) * font_size
            b, g, r = zone.color_bgr
            draw.rectangle([lx, ly, lx + text_w + 10, ly + font_size + 6],
                           fill=(int(r), int(g), int(b), 210))
            draw.text((lx + 5, ly + 2), text, font=font, fill=(17, 24, 39, 255))
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    except Exception:  # pragma: no cover - 字体/PIL 异常时降级为无标签
        LOGGER.warning("区域名称标签绘制失败", exc_info=True)
    return frame


class ZoneOverlay:
    """区域静态叠加层缓存：填色 / 描边 / 名称标签只渲染一次，逐帧只做局部合成。

    区域几何与配色在运行期几乎不变，而 ``draw_zone`` + ``draw_zone_labels``
    每帧都要重建掩膜、做整帧 BGR↔RGB 往返（1280×720 实测约 20 ms/帧），
    是主循环里仅次于推理的开销。这里把「区域长什么样」预渲染成两张图层：

    - ``fill`` / ``fill_mask``：各区域纯色块与其并集掩膜（按 fill_alpha 混合）；
    - ``solid`` / ``solid_mask``：描边与中文标签，直接覆盖。

    之后每帧只做一次 addWeighted 加两次掩膜拷贝（约 1~2 ms）。帧尺寸、
    区域列表、配色或透明度变化时自动重建。
    """

    def __init__(self, alpha: float = 0.18) -> None:
        self._alpha = float(alpha)
        self._key: Optional[Tuple[Any, ...]] = None
        self._box: Optional[Tuple[int, int, int, int]] = None
        self._fill: Optional[np.ndarray] = None
        self._fill_mask: Optional[np.ndarray] = None
        self._solid: Optional[np.ndarray] = None
        self._solid_mask: Optional[np.ndarray] = None
        self._build_count = 0

    # ------------------------------------------------------------------ #
    def _signature(self, width: int, height: int,
                   zones: Sequence[ZoneRegion]) -> Tuple[Any, ...]:
        """把参与绘制的区域压成一个可比较的签名，用于判断是否需要重建。"""
        parts: List[Tuple[Any, ...]] = []
        for zone in zones:
            if not zone.valid or not zone.enabled:
                continue
            polygon = zone.resolve_points(width, height)
            if len(polygon) < 3:
                continue
            parts.append((zone.name, bool(zone.primary), str(zone.color),
                          zone.category_label, polygon.tobytes()))
        return (int(width), int(height), self._alpha, tuple(parts))

    def _build(self, width: int, height: int, zones: Sequence[ZoneRegion]) -> None:
        """一次性渲染填色层与描边/标签层。"""
        self._fill = None
        self._fill_mask = None
        self._solid = None
        self._solid_mask = None
        self._box = None

        active: List[Tuple[ZoneRegion, np.ndarray]] = []
        for zone in zones:
            if not zone.valid or not zone.enabled:
                continue
            polygon = zone.resolve_points(width, height)
            if len(polygon) >= 3:
                active.append((zone, polygon))
        if not active:
            return

        font_size = max(13, int(min(width, height) * 0.022))
        font = _load_font(font_size)

        # 先把标签矩形算出来，让裁剪框把标签也算进去（标签常在多边形上沿之外）
        labels: List[Tuple[np.ndarray, int, int, str, Tuple[int, int, int], int, int]] = []
        x_min = width
        y_min = height
        x_max = 0
        y_max = 0
        for zone, polygon in active:
            x_min = min(x_min, int(polygon[:, 0].min()))
            y_min = min(y_min, int(polygon[:, 1].min()))
            x_max = max(x_max, int(polygon[:, 0].max()) + 1)
            y_max = max(y_max, int(polygon[:, 1].max()) + 1)

            text = (f"主区域·{zone.name}·全部" if zone.primary
                    else f"{zone.name}·{zone.category_label}")
            try:
                text_w = int(font.getlength(text))
            except Exception:                     # 极老版本 Pillow 无 getlength
                text_w = len(text) * font_size
            lx = max(int(polygon[:, 0].min()), 2)
            ly = max(int(polygon[:, 1].min()) - font_size - 6, 2)
            labels.append((polygon, lx, ly, text, zone.color_bgr,
                           3 if zone.primary else 2, text_w))
            x_min = min(x_min, lx)
            y_min = min(y_min, ly)
            x_max = max(x_max, lx + text_w + 12)
            y_max = max(y_max, ly + font_size + 8)

        pad = 4
        x0 = max(x_min - pad, 0)
        y0 = max(y_min - pad, 0)
        x1 = min(x_max + pad, width)
        y1 = min(y_max + pad, height)
        if x1 <= x0 or y1 <= y0:
            return

        box_w = x1 - x0
        box_h = y1 - y0
        shift = np.array([x0, y0], dtype=np.int32)

        # 1) 填色层：每个区域各自配色，掩膜取并集
        fill = np.zeros((box_h, box_w, 3), dtype=np.uint8)
        fill_mask = np.zeros((box_h, box_w), dtype=np.uint8)
        for zone, polygon in active:
            local = polygon - shift
            cv2.fillPoly(fill, [local], zone.color_bgr)
            cv2.fillPoly(fill_mask, [local], 255)

        # 2) 描边 + 中文标签层：一次性画好，逐帧直接覆盖
        solid = np.zeros((box_h, box_w, 3), dtype=np.uint8)
        for polygon, _lx, _ly, _text, color, thickness, _text_w in labels:
            cv2.polylines(solid, [polygon - shift], isClosed=True, color=color,
                          thickness=thickness, lineType=cv2.LINE_AA)
        try:
            from PIL import Image, ImageDraw

            image = Image.fromarray(cv2.cvtColor(solid, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(image)
            for _polygon, lx, ly, text, color, _thickness, text_w in labels:
                blue, green, red = color
                draw.rectangle([lx - x0, ly - y0,
                                lx - x0 + text_w + 10,
                                ly - y0 + font_size + 6],
                               fill=(int(red), int(green), int(blue)))
                draw.text((lx - x0 + 5, ly - y0 + 2), text, font=font,
                          fill=(17, 24, 39))
            solid = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        except Exception:  # pragma: no cover - 字体异常时降级为只有描边
            LOGGER.warning("区域名称标签预渲染失败", exc_info=True)

        self._box = (x0, y0, x1, y1)
        self._fill = fill
        # 掩膜扩成 (h, w, 1) 以便与 (h, w, 3) 的画面直接配合 copyto
        self._fill_mask = (fill_mask > 0)[:, :, None]
        self._solid = solid
        self._solid_mask = solid.any(axis=2)[:, :, None]
        self._build_count += 1

    # ------------------------------------------------------------------ #
    def draw(self, frame: np.ndarray, zones: Sequence[ZoneRegion],
             alpha: Optional[float] = None) -> np.ndarray:
        """把区域图层合成到 frame 上（就地修改并返回）。"""
        if frame is None:
            return frame
        if alpha is not None and float(alpha) != self._alpha:
            self._alpha = float(alpha)
            self._key = None
        height, width = frame.shape[:2]
        key = self._signature(width, height, zones)
        if key != self._key:
            self._key = key
            self._build(width, height, zones)
        if self._solid is None or self._box is None:
            return frame

        x0, y0, x1, y1 = self._box
        view = frame[y0:y1, x0:x1]
        if self._fill is not None and self._fill_mask is not None:
            blended = cv2.addWeighted(view, 1.0 - self._alpha,
                                      self._fill, self._alpha, 0.0)
            np.copyto(view, blended, where=self._fill_mask)
        np.copyto(view, self._solid, where=self._solid_mask)
        return frame


# --------------------------------------------------------------------------- #
# 进出记录
# --------------------------------------------------------------------------- #
@dataclass
class ZoneVisit:
    """单个目标在单个区域中的一次进出记录（离开后补齐 exit 字段）。"""

    zone: str
    cls_name: str
    track_id: Optional[int]
    global_id: Optional[int]
    enter_frame: int
    enter_time: float
    exit_frame: Optional[int] = None
    exit_time: Optional[float] = None
    dwell_sec: Optional[float] = None
    snapshot: str = ""
    last_frame: int = 0
    last_time: float = 0.0
    miss_frames: int = 0

    @property
    def closed(self) -> bool:
        return self.exit_frame is not None

    def close(self, frame_index: int, time_sec: float) -> None:
        self.exit_frame = int(frame_index)
        self.exit_time = round(float(time_sec), 3)
        self.dwell_sec = round(max(float(time_sec) - float(self.enter_time), 0.0), 3)

    def to_row(self) -> Dict[str, Any]:
        """zone_events.csv 一行。"""
        return {
            "zone": self.zone,
            "class": self.cls_name,
            "track_id": self.track_id if self.track_id is not None else "",
            "global_id": self.global_id if self.global_id is not None else "",
            "enter_frame": int(self.enter_frame),
            "enter_time": round(float(self.enter_time), 3),
            "exit_frame": int(self.exit_frame) if self.exit_frame is not None else "",
            "exit_time": round(float(self.exit_time), 3) if self.exit_time is not None else "",
            "dwell_sec": round(float(self.dwell_sec), 3) if self.dwell_sec is not None else "",
            "snapshot": self.snapshot or "",
        }

    def to_dict(self) -> Dict[str, Any]:
        row = self.to_row()
        row["status"] = "closed" if self.closed else "active"
        return row


def enforce_primary(zones: Sequence[ZoneRegion]) -> List[ZoneRegion]:
    """确保「有且仅有一个主区域」。

    - 主区域类别强制为 all：它承担计数/拥挤度/热力图/告警，必须覆盖全部类别
    - 存在多个 primary 时只保留最靠前的一个，其余自动降级为附加区域
    - 一个 primary 都没有时，把第一个区域提升为主区域（列表为空则不产生主区域）
    就地修改并返回列表，调用方可继续复用同一引用。
    """
    result = list(zones)
    primary_index: Optional[int] = None
    for index, zone in enumerate(result):
        if not bool(getattr(zone, "primary", False)):
            continue
        if primary_index is None:
            primary_index = index
        else:
            zone.primary = False
    if primary_index is None and result:
        primary_index = 0
    if primary_index is not None:
        for index, zone in enumerate(result):
            if index == primary_index:
                zone.primary = True
                zone.category = "all"
    return result


def primary_zone(zones: Sequence[ZoneRegion]) -> Optional[ZoneRegion]:
    """返回主区域（primary=True 的第一条），无主区域时返回 None。"""
    for zone in zones or []:
        if bool(getattr(zone, "primary", False)):
            return zone
    return None


def zones_from_config(zones_cfg: Any) -> List[ZoneRegion]:
    """把配置层的 ``ZonesConfig.items`` 转成 ``ZoneRegion`` 列表。

    兼容 items 里是 ZoneRegionConfig / dict / 纯点列表三种形态；
    确保名称唯一、颜色缺省时按预设色谱补齐。
    """
    if zones_cfg is None:
        return []
    items = getattr(zones_cfg, "items", zones_cfg if isinstance(zones_cfg, (list, tuple)) else [])
    result: List[ZoneRegion] = []
    used_names: Dict[str, int] = {}
    for index, item in enumerate(items or []):
        if isinstance(item, ZoneRegion):
            zone = item.clone()
        elif isinstance(item, dict):
            zone = ZoneRegion(
                name=str(item.get("name") or f"区域{index + 1}"),
                points=[[float(p[0]), float(p[1])] for p in (item.get("points") or [])],
                category=normalize_category(item.get("category")),
                color=str(item.get("color") or ZONE_PRESET_COLORS[index % len(ZONE_PRESET_COLORS)]),
                enabled=bool(item.get("enabled", True)),
                primary=bool(item.get("primary", False)),
            )
        elif isinstance(item, (list, tuple)):
            zone = ZoneRegion(
                name=f"区域{index + 1}",
                points=[[float(p[0]), float(p[1])] for p in item],
                color=ZONE_PRESET_COLORS[index % len(ZONE_PRESET_COLORS)],
            )
        else:
            zone = ZoneRegion(
                name=str(getattr(item, "name", f"区域{index + 1}")),
                points=[[float(p[0]), float(p[1])] for p in (getattr(item, "points", []) or [])],
                category=normalize_category(getattr(item, "category", "all")),
                color=str(getattr(item, "color", "") or ZONE_PRESET_COLORS[index % len(ZONE_PRESET_COLORS)]),
                enabled=bool(getattr(item, "enabled", True)),
                primary=bool(getattr(item, "primary", False)),
            )
        # 名称去重，避免同名的两条记录在统计里串台
        if zone.name in used_names:
            used_names[zone.name] += 1
            zone.name = f"{zone.name}#{used_names[zone.name]}"
        else:
            used_names[zone.name] = 1
        result.append(zone)
    # 全系统有且仅有一个主区域：多 primary 收敛为第一个，主区域类别强制 all
    return enforce_primary(result)


def zones_to_config_items(zones: Sequence[ZoneRegion]) -> List[Dict[str, Any]]:
    """把 ZoneRegion 列表转成可写入 YAML 的 dict 列表。"""
    return [{
        "name": zone.name,
        "points": [[round(float(p[0]), 6), round(float(p[1]), 6)] for p in zone.points],
        "category": normalize_category(zone.category),
        "color": zone.color,
        "enabled": bool(zone.enabled),
        "primary": bool(zone.primary),
    } for zone in zones]


class ZoneTracker:
    """多区域进出记录器：逐帧更新，输出区域维度统计。"""

    def __init__(self, zones: Sequence[ZoneRegion], exit_grace_frames: int = 5) -> None:
        self.zones: List[ZoneRegion] = [zone.clone() for zone in zones if zone.enabled]
        # 主区域唯一性在入口再兜一次底：附加区域的进出记录与主区域统计互不影响
        enforce_primary(self.zones)
        self.exit_grace_frames = max(int(exit_grace_frames), 1)
        self._active: Dict[Tuple[str, int], ZoneVisit] = {}
        self._visits: List[ZoneVisit] = []
        self._peak: Dict[Tuple[str, str], int] = {}
        self._enter_count: Dict[Tuple[str, str], int] = {}
        self._first_frame: Optional[int] = None
        self._last_frame: Optional[int] = None
        self._first_time: Optional[float] = None
        self._last_time: Optional[float] = None

    # ---------------------------- 状态 ---------------------------- #
    @property
    def enabled(self) -> bool:
        return bool(self.zones)

    @property
    def zone_names(self) -> List[str]:
        return [zone.name for zone in self.zones]

    @property
    def primary_zone_name(self) -> Optional[str]:
        """主区域名称（记录 panel 与日志用），无主区域时返回 None。"""
        zone = primary_zone(self.zones)
        return zone.name if zone is not None else None

    def zone_by_name(self, name: str) -> Optional[ZoneRegion]:
        for zone in self.zones:
            if zone.name == name:
                return zone
        return None

    # ---------------------------- 主流程 ---------------------------- #
    def update(self,
               frame_index: int,
               time_sec: float,
               detections: Sequence[Any],
               width: int,
               height: int,
               global_id_of: Optional[Any] = None) -> List[Dict[str, Any]]:
        """处理一帧。

        Args:
            frame_index: 帧序号。
            time_sec: 帧时间戳（秒）。
            detections: 检测结果列表（需含 xyxy / cls_name / track_id）。
            width, height: 画面尺寸。
            global_id_of: 可选，track_id → global_id 的映射函数（来自 counter）。

        Returns:
            本帧新"进入"的事件列表（供上层保存进入时刻截图）。
        """
        entered: List[Dict[str, Any]] = []
        if not self.zones:
            return entered

        if self._first_frame is None:
            self._first_frame = int(frame_index)
        self._first_time = float(time_sec) if self._first_time is None else self._first_time
        self._last_frame = int(frame_index)
        self._last_time = float(time_sec)

        seen: Dict[Tuple[str, int], Any] = {}
        for det in detections:
            xyxy = getattr(det, "xyxy", None)
            if xyxy is None:
                continue
            cls_name = str(getattr(det, "cls_name", "") or "")
            raw_track = getattr(det, "track_id", None)
            if raw_track is None:
                continue
            track_id = int(raw_track)
            global_id = track_id
            if global_id_of is not None:
                try:
                    resolved = global_id_of(track_id)
                    if resolved is not None:
                        global_id = int(resolved)
                except Exception:
                    global_id = track_id
            # 区域允许重叠：逐个区域独立判定，互不影响
            for zone in self.zones:
                if cls_name not in zone.classes:
                    continue
                if not zone.contains_box(xyxy, width, height):
                    continue
                seen[(zone.name, global_id)] = det

        for (zone_name, global_id), det in seen.items():
            key = (zone_name, global_id)
            visit = self._active.get(key)
            if visit is None:
                cls_name = str(getattr(det, "cls_name", "") or "")
                visit = ZoneVisit(zone=zone_name,
                                  cls_name=cls_name,
                                  track_id=int(getattr(det, "track_id", 0) or 0),
                                  global_id=global_id,
                                  enter_frame=int(frame_index),
                                  enter_time=float(time_sec),
                                  last_frame=int(frame_index),
                                  last_time=float(time_sec))
                self._active[key] = visit
                self._visits.append(visit)
                counter_key = (zone_name, cls_name)
                self._enter_count[counter_key] = self._enter_count.get(counter_key, 0) + 1
                entered.append(visit.to_dict())
            else:
                visit.last_frame = int(frame_index)
                visit.last_time = float(time_sec)
                visit.miss_frames = 0
                visit.cls_name = str(getattr(det, "cls_name", "") or visit.cls_name)

        # 未再出现的活跃记录：连续缺失超过宽限帧数则判定离开（离开时间回填到最后一次可见）
        for key, visit in list(self._active.items()):
            if key in seen:
                continue
            visit.miss_frames += 1
            if visit.miss_frames >= self.exit_grace_frames:
                visit.close(visit.last_frame, visit.last_time)
                self._active.pop(key, None)

        # 峰值同时在场数（区域级 / 区域×类别级）
        zone_now: Dict[str, int] = {}
        cls_now: Dict[Tuple[str, str], int] = {}
        for visit in self._active.values():
            zone_now[visit.zone] = zone_now.get(visit.zone, 0) + 1
            cls_key = (visit.zone, visit.cls_name)
            cls_now[cls_key] = cls_now.get(cls_key, 0) + 1
        for zone_name, count in zone_now.items():
            overall = (zone_name, "*")
            if count > self._peak.get(overall, 0):
                self._peak[overall] = count
        for cls_key, count in cls_now.items():
            if count > self._peak.get(cls_key, 0):
                self._peak[cls_key] = count

        return entered

    def set_snapshot(self, zone: str, global_id: Optional[int], path: str) -> None:
        """回填"进入时刻"截图路径（同区域同目标取最早未关闭的那条记录）。"""
        if not path:
            return
        for visit in self._visits:
            if visit.zone == zone and visit.global_id == global_id and not visit.snapshot:
                visit.snapshot = str(path)
                return

    # ---------------------------- 结果 ---------------------------- #
    def flush(self, frame_index: Optional[int] = None, time_sec: Optional[float] = None) -> None:
        """收尾：把仍在场的记录按最后一帧关闭（视频结束时补齐 exit 字段）。"""
        last_frame = int(frame_index if frame_index is not None else (self._last_frame or 0))
        last_time = float(time_sec if time_sec is not None else (self._last_time or 0.0))
        for key, visit in list(self._active.items()):
            # 离开帧取「最后一次仍在区域内的帧」：视频结束时目标仍是最后可见状态，
            # 不能按视频末尾结算，否则停留时长会被凭空拉长。
            exit_frame = min(visit.last_frame, last_frame) if last_frame else visit.last_frame
            exit_time = min(visit.last_time, last_time) if last_time else visit.last_time
            visit.close(max(exit_frame, visit.enter_frame), max(exit_time, visit.enter_time))
            self._active.pop(key, None)

    def events(self) -> List[Dict[str, Any]]:
        return [visit.to_row() for visit in self._visits]

    def summary(self,
                width: int = 0,
                height: int = 0,
                rank_limit: int = 10) -> Dict[str, Any]:
        """区域汇总：每区域 / 每区域×类别的进入次数、平均停留、峰值、流量率。"""
        if not self.zones:
            return {"enabled": False, "zones": [], "by_zone": [], "by_zone_class": [], "dwell_rank": []}

        window = 0.0
        if self._first_time is not None and self._last_time is not None:
            window = max(float(self._last_time) - float(self._first_time), 0.0)

        by_zone_class: List[Dict[str, Any]] = []
        by_zone: List[Dict[str, Any]] = []
        dwell_values: Dict[Tuple[str, str], List[float]] = {}

        for zone in self.zones:
            zone_enters = 0
            zone_dwells: List[float] = []
            class_rows: List[Dict[str, Any]] = []
            zone_visits = [v for v in self._visits if v.zone == zone.name]
            # 该区域实际出现过的类别：先按配置顺序，再补上配置外的类别，保证输出稳定
            seen_classes = [cls for cls in zone.classes
                            if any(v.cls_name == cls for v in zone_visits)]
            seen_classes += sorted({v.cls_name for v in zone_visits} - set(zone.classes))
            for cls_name in seen_classes:
                key = (zone.name, cls_name)
                visits = [v for v in zone_visits if v.cls_name == cls_name]
                dwells = [float(v.dwell_sec) for v in visits if v.dwell_sec is not None]
                dwell_values[key] = dwells
                enter_count = len(visits)
                zone_enters += enter_count
                zone_dwells.extend(dwells)
                avg_dwell = round(sum(dwells) / len(dwells), 3) if dwells else 0.0
                class_rows.append({
                    "zone": zone.name,
                    "class": cls_name,
                    "enter_count": enter_count,
                    "avg_dwell_sec": avg_dwell,
                    "peak_concurrent": int(self._peak.get(key, 0)),
                    "flow_per_min": round(enter_count / window * 60.0, 3) if window > 0 else 0.0,
                    "window_sec": round(window, 3),
                })
            avg_zone = round(sum(zone_dwells) / len(zone_dwells), 3) if zone_dwells else 0.0
            by_zone.append({
                "zone": zone.name,
                "primary": bool(zone.primary),
                "category": normalize_category(zone.category),
                "category_label": zone.category_label,
                "classes": zone.classes,
                "color": zone.color,
                "area_ratio": zone.area_ratio(width, height) if width and height else 0.0,
                "enter_total": zone_enters,
                "avg_dwell_sec": avg_zone,
                "peak_concurrent": int(self._peak.get((zone.name, "*"), 0)),
                "flow_per_min": round(zone_enters / window * 60.0, 3) if window > 0 else 0.0,
                "window_sec": round(window, 3),
            })
            by_zone_class.extend(class_rows)

        # P2：区域停留时长排序（只排已关闭的完整进出记录）
        closed = [v for v in self._visits if v.dwell_sec is not None]
        ranked = sorted(closed, key=lambda v: float(v.dwell_sec or 0.0), reverse=True)[:max(int(rank_limit), 1)]
        dwell_rank = [{
            "rank": index + 1,
            "zone": v.zone,
            "class": v.cls_name,
            "track_id": v.track_id,
            "global_id": v.global_id,
            "enter_time": round(float(v.enter_time), 3),
            "exit_time": round(float(v.exit_time), 3) if v.exit_time is not None else None,
            "dwell_sec": round(float(v.dwell_sec), 3),
            "snapshot": v.snapshot or "",
        } for index, v in enumerate(ranked)]

        active = [v for v in self._visits if not v.closed]
        totals = {
            "enter_total": len(self._visits),
            "closed_total": len(closed),
            "active_total": len(active),
            "avg_dwell_sec": round(sum(float(v.dwell_sec) for v in closed) / len(closed), 3) if closed else 0.0,
            "max_dwell_sec": round(max((float(v.dwell_sec) for v in closed), default=0.0), 3),
            "peak_concurrent": max((entry["peak_concurrent"] for entry in by_zone), default=0),
            "flow_per_min": round(len(self._visits) / window * 60.0, 3) if window > 0 else 0.0,
        }

        return {
            "enabled": True,
            "count": len(self.zones),
            "primary_zone": self.primary_zone_name,
            "primary_scope": "主区域承担计数/拥挤度/热力图/告警；附加区域仅做进出记录与截图",
            "categories": {zone.name: normalize_category(zone.category) for zone in self.zones},
            "config": [zone.describe() for zone in self.zones],
            "window": {
                "start_frame": self._first_frame,
                "end_frame": self._last_frame,
                "start_sec": round(float(self._first_time), 3) if self._first_time is not None else None,
                "end_sec": round(float(self._last_time), 3) if self._last_time is not None else None,
                "duration_sec": round(window, 3),
                "exit_grace_frames": self.exit_grace_frames,
            },
            "totals": totals,
            "by_zone": by_zone,
            "by_zone_class": by_zone_class,
            "dwell_rank": dwell_rank,
            "files": {},
        }

    def reset(self) -> None:
        self._active.clear()
        self._visits.clear()
        self._peak.clear()
        self._enter_count.clear()
        self._first_frame = None
        self._last_frame = None
        self._first_time = None
        self._last_time = None
