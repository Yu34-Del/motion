"""ROI（Region of Interest）多边形区域模块。

提供三类能力：
1. PolygonROI：单个多边形区域的解析（归一化坐标 -> 像素坐标）、点包含判定、面积 / 外接矩形与绘制；
2. ROIManager：管理多个 ROI 区域，负责为检测目标匹配所属区域、过滤区域外目标、提供裁剪推理框并统一绘制；
3. 运行时编辑支持：set_polygon / clear_polygon 让 GUI 交互绘制的多边形可以直接生效。

坐标约定：
- 配置文件中的点既可以用归一化坐标（0~1 之间的浮点数），也可以直接写像素坐标（>1）；
- 判定时会自动按当前帧尺寸换算，因此同一个 ROI 配置可以适配不同分辨率的视频。

判定约定：
- 目标归属使用「目标框底边中点」而不是中心点：底边中点更贴合目标在路面上的落点，
  当目标框跨越区域边界时（如远处车辆框上半部分越界）不会误判为区域外。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import ROIConfig, ROIRegionConfig

LOGGER = logging.getLogger("traffic.roi")

# 多个 ROI 区域依次使用的轮廓颜色（BGR）
REGION_COLORS: List[Tuple[int, int, int]] = [
    (0, 220, 0),
    (0, 200, 255),
    (255, 160, 0),
    (255, 0, 200),
    (0, 120, 255),
]

# 全画面退化区域（用户未绘制 / 清除区域时使用）
FULL_FRAME_POINTS: List[List[float]] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


def _is_normalized(points: Sequence[Sequence[float]]) -> bool:
    """判断一组点是否为归一化坐标：所有分量都落在 [0, 1] 区间内。"""
    return all(0.0 <= float(v) <= 1.0 for p in points for v in p)


class PolygonROI:
    """单个多边形 ROI 区域。"""

    def __init__(self, name: str, points: Sequence[Sequence[float]]):
        self.name = name
        self.raw_points: List[List[float]] = [[float(p[0]), float(p[1])] for p in points]
        self.normalized: bool = _is_normalized(self.raw_points)

        self._frame_size: Tuple[int, int] = (0, 0)
        self._pixel_points: np.ndarray = np.zeros((0, 2), dtype=np.int32)
        self._mask: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ #
    # 坐标换算
    # ------------------------------------------------------------------ #
    def set_points(self, points: Sequence[Sequence[float]]) -> None:
        """就地替换多边形顶点（GUI 交互绘制后调用），会自动识别归一化 / 像素坐标。"""
        self.raw_points = [[float(p[0]), float(p[1])] for p in points]
        self.normalized = _is_normalized(self.raw_points)
        self._frame_size = (0, 0)
        self._mask = None

    def resolve_points(self, width: int, height: int) -> np.ndarray:
        """把配置中的点换算成当前帧尺寸下的像素坐标（int32，形状 N×2）。"""
        if self._frame_size != (width, height):
            points = np.array(self.raw_points, dtype=np.float32)
            if self.normalized:
                points[:, 0] *= float(width)
                points[:, 1] *= float(height)
            # 裁剪到画面范围内，避免越界坐标导致绘制异常
            points[:, 0] = np.clip(points[:, 0], 0, max(width - 1, 0))
            points[:, 1] = np.clip(points[:, 1], 0, max(height - 1, 0))
            self._pixel_points = points.astype(np.int32)
            self._mask = None
            self._frame_size = (width, height)
        return self._pixel_points

    def normalized_points(self, width: int, height: int) -> List[List[float]]:
        """返回归一化顶点（保存到配置文件用，保留 6 位小数）。"""
        polygon = self.resolve_points(width, height)
        if len(polygon) == 0:
            return []
        safe_w = float(max(width, 1))
        safe_h = float(max(height, 1))
        return [[round(float(x) / safe_w, 6), round(float(y) / safe_h, 6)] for x, y in polygon]

    # ------------------------------------------------------------------ #
    # 判定
    # ------------------------------------------------------------------ #
    def contains_point(self, point: Sequence[float], width: int, height: int) -> bool:
        """判断一个点（像素坐标）是否落在多边形内部。"""
        polygon = self.resolve_points(width, height)
        if len(polygon) < 3:
            return False
        return cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False) >= 0

    @staticmethod
    def anchor_point(xyxy: Sequence[float]) -> Tuple[float, float]:
        """目标归属判定的锚点：目标框底边中点（贴合目标在路面上的落点）。"""
        x1 = float(xyxy[0])
        x2 = float(xyxy[2])
        y2 = float(xyxy[3])
        return (x1 + x2) / 2.0, y2

    def contains_box(self, xyxy: Sequence[float], width: int, height: int) -> bool:
        """判断检测框底边中点是否落在多边形内部（ROI 归属的默认判定方式）。

        说明：底边中点比「框与区域有交集即算」更稳定，可避免相邻区域重复计数；
        相比中心点，底边中点更贴近目标与地面的接触位置，远处目标框越界时也不会漏计。
        """
        return self.contains_point(self.anchor_point(xyxy), width, height)

    def contains_center(self, xyxy: Sequence[float], width: int, height: int) -> bool:
        """判断检测框中心点是否落在多边形内部（保留给需要中心点语义的场景）。"""
        cx = (float(xyxy[0]) + float(xyxy[2])) / 2.0
        cy = (float(xyxy[1]) + float(xyxy[3])) / 2.0
        return self.contains_point((cx, cy), width, height)

    # ------------------------------------------------------------------ #
    # 面积 / 外接矩形（裁剪推理用）
    # ------------------------------------------------------------------ #
    def area_pixels(self, width: int, height: int) -> float:
        """多边形真实面积（像素²），用于空间密度 k 的分母。"""
        polygon = self.resolve_points(width, height)
        if len(polygon) < 3:
            return 0.0
        return abs(float(cv2.contourArea(np.asarray(polygon, dtype=np.float32))))

    def bounding_rect(self, width: int, height: int,
                      pad: int = 4) -> Optional[Tuple[int, int, int, int]]:
        """返回多边形外接矩形 (x, y, w, h)，供裁剪推理模式裁图使用。

        轻微外扩 pad 像素，避免恰好贴边的目标被裁掉一半。
        """
        polygon = self.resolve_points(width, height)
        if len(polygon) < 3:
            return None
        x1 = max(0, int(polygon[:, 0].min()) - pad)
        y1 = max(0, int(polygon[:, 1].min()) - pad)
        x2 = min(width - 1, int(polygon[:, 0].max()) + pad)
        y2 = min(height - 1, int(polygon[:, 1].max()) + pad)
        w = max(2, x2 - x1 + 1)
        h = max(2, y2 - y1 + 1)
        return x1, y1, w, h

    # ------------------------------------------------------------------ #
    # 绘制
    # ------------------------------------------------------------------ #
    def draw(self, frame: np.ndarray, color: Tuple[int, int, int], alpha: float = 0.18) -> np.ndarray:
        """在画面上绘制 ROI 半透明填充、轮廓与名称标签。"""
        height, width = frame.shape[:2]
        polygon = self.resolve_points(width, height)
        if len(polygon) < 3:
            return frame

        # 半透明填充，便于区分计数区域
        # 只在与多边形外接矩形重叠的小区域内做混合，4K 帧下可省掉整帧拷贝与全图加权
        x0 = max(int(polygon[:, 0].min()), 0)
        y0 = max(int(polygon[:, 1].min()), 0)
        x1 = min(int(polygon[:, 0].max()) + 1, width)
        y1 = min(int(polygon[:, 1].max()) + 1, height)
        if x1 - x0 > 0 and y1 - y0 > 0:
            view = frame[y0:y1, x0:x1]
            local = polygon - np.array([x0, y0], dtype=polygon.dtype)
            overlay = view.copy()
            cv2.fillPoly(overlay, [local], color)
            frame[y0:y1, x0:x1] = cv2.addWeighted(overlay, alpha, view, 1 - alpha, 0)
        cv2.polylines(frame, [polygon], isClosed=True, color=color, thickness=2)

        # 区域名称标签绘制在多边形第一个顶点附近
        label_x = int(polygon[:, 0].min())
        label_y = max(int(polygon[:, 1].min()) - 8, 20)
        cv2.putText(frame, self.name, (label_x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        return frame


class ROIManager:
    """ROI 区域集合管理器。"""

    def __init__(self, cfg: ROIConfig):
        self.enabled = bool(cfg.enabled)
        self.draw_enabled = bool(cfg.draw)
        # 裁剪推理开关：True=只在外接矩形内推理；False=整帧推理后按多边形过滤
        self.crop_infer = bool(getattr(cfg, "crop_infer", False))
        # zones 联动开关与「联动后是否仍绘制旧 ROI 轮廓」
        self.follow_zones = bool(getattr(cfg, "follow_zones", True))
        self.draw_with_zones = bool(getattr(cfg, "draw_with_zones", False))
        # 是否已让统计范围跟随命名区域（zones），联动后 full_frame=False 但不再绘制旧轮廓
        self.zone_linked = False
        self.regions: List[PolygonROI] = []
        # 是否处于「全画面」退化状态（用户未配置 / 已清除区域）
        self.full_frame = False

        if self.enabled:
            for item in cfg.regions:
                if not item.enabled:
                    continue
                self.regions.append(PolygonROI(item.name, item.points))

        # 未配置任何区域时退化为「全画面」计数，保证仍可统计
        if not self.regions:
            self.regions = [PolygonROI("全画面", FULL_FRAME_POINTS)]
            self.draw_enabled = False
            self.full_frame = True
            LOGGER.info("未启用/未配置 ROI 区域，自动退化为全画面计数")

    # ------------------------------------------------------------------ #
    # 属性
    # ------------------------------------------------------------------ #
    @property
    def has_polygon(self) -> bool:
        """是否配置了真实的多边形区域（False 表示全画面退化）。"""
        return not self.full_frame

    @property
    def vertex_count(self) -> int:
        """所有区域顶点数之和（单区域场景即该多边形顶点数）。"""
        return sum(len(region.raw_points) for region in self.regions)

    @property
    def primary(self) -> PolygonROI:
        """首个区域，GUI 交互编辑默认作用在它上面。"""
        return self.regions[0]

    @property
    def mode_desc(self) -> str:
        """当前 ROI 推理模式的中文描述，用于日志与结果摘要。"""
        if self.full_frame or not self.regions:
            return "全画面（未配置区域）"
        return "裁剪推理" if self.crop_infer else "多边形过滤"

    def set_crop_infer(self, enabled: bool) -> None:
        """开关裁剪推理模式（命令行 / GUI 均可切换）。"""
        self.crop_infer = bool(enabled)

    # ------------------------------------------------------------------ #
    # 运行时编辑
    # ------------------------------------------------------------------ #
    def set_polygon(self, points: Sequence[Sequence[float]],
                    name: str = "识别区域") -> None:
        """用一个新的多边形替换全部区域（GUI 交互绘制完成后调用）。

        points 支持归一化坐标或像素坐标，内部按内容自动识别。
        """
        if len(points) < 3:
            raise ValueError("ROI 至少需要 3 个顶点")
        region = PolygonROI(name, points)
        self.regions = [region]
        self.full_frame = False
        self.zone_linked = False
        self.draw_enabled = True
        LOGGER.info("ROI 已更新：%s（%d 顶点）", name, len(region.raw_points))

    def clear_polygon(self) -> None:
        """清除自定义区域，恢复整帧识别。"""
        self.regions = [PolygonROI("全画面", FULL_FRAME_POINTS)]
        self.full_frame = True
        self.zone_linked = False
        self.draw_enabled = False
        LOGGER.info("ROI 已清除，恢复整帧识别")

    # ------------------------------------------------------------------ #
    # 与「区域管理（zones）」联动
    # ------------------------------------------------------------------ #
    def apply_zones(self, zones: Sequence[Any]) -> bool:
        """让统计范围只跟随「主区域」多边形，附加区域不参与任何指标。

        唯一主区域模型：
        - 主区域（``primary=True``，类别固定 all）决定计数 / 拥挤度 / 热力图 / 告警；
        - 附加区域只做各自的进出记录（zone_events / zone_summary）与分文件夹截图，
          因此修改附加区域坐标不会改变上面四项指标；
        - 老调用方若一个 primary 都没传，则退回旧行为（启用区域全参与），保证兼容。

        Args:
            zones: ``ZoneRegion`` 序列（需含 name / points / enabled / primary）。

        Returns:
            True 表示已成功联动；zones 无有效区域时返回 False（保持原有 ROI 行为）。
        """
        candidates: List[Any] = []
        for zone in zones or []:
            if not bool(getattr(zone, "enabled", True)):
                continue
            points = [[float(p[0]), float(p[1])] for p in (getattr(zone, "points", None) or [])]
            if len(points) < 3:
                continue
            candidates.append((zone, points))
        if not candidates:
            return False
        # 统计范围只认主区域：改附加区域坐标不得影响计数/拥挤度/热力图/告警
        primary_candidates = [item for item in candidates if bool(getattr(item[0], "primary", False))]
        selected = primary_candidates[:1] if primary_candidates else candidates

        regions: List[PolygonROI] = []
        used: set = set()
        for zone, points in selected:
            base = str(getattr(zone, "name", "") or f"区域{len(regions) + 1}")
            name = base
            seq = 2
            while name in used:                 # 同名区域自动加后缀，避免区域名重复
                name = f"{base}-{seq}"
                seq += 1
            used.add(name)
            regions.append(PolygonROI(name, points))
        if not regions:
            return False

        if not self.zone_linked:
            # 备份联动前的旧 ROI，供「仍要绘制旧轮廓」的独立开关使用
            self._legacy_regions = list(self.regions)
            self._legacy_full_frame = bool(self.full_frame)
        self.regions = regions
        self.full_frame = False
        self.zone_linked = True
        # 区域轮廓由 zones 负责绘制，这里默认不再重复画一遍
        self.draw_enabled = bool(self.draw_with_zones)
        LOGGER.info(
            "ROI 统计范围已锁定主区域：%s | 附加区域 %d 个"
            "（仅进出记录，不参与计数/拥挤度/热力图/告警）| 旧 ROI 轮廓: %s",
            "、".join(region.name for region in regions),
            max(len(candidates) - len(selected), 0),
            "保留绘制" if self.draw_with_zones else "不再单独绘制",
        )
        return True

    def normalized_points(self, width: int, height: int) -> List[List[float]]:
        """当前首个区域的归一化顶点（保存到 config.yaml 用）。"""
        if self.full_frame or not self.regions:
            return []
        return self.primary.normalized_points(width, height)

    # ------------------------------------------------------------------ #
    # 判定 / 过滤 / 裁剪框
    # ------------------------------------------------------------------ #
    def match_region(self, xyxy: Sequence[float], width: int, height: int) -> Optional[str]:
        """返回检测框底边中点所属的 ROI 区域名；不在任何区域内时返回 None。"""
        for region in self.regions:
            if region.contains_box(xyxy, width, height):
                return region.name
        return None

    def region_containing(self, xyxy: Sequence[float], width: int,
                          height: int) -> Optional[PolygonROI]:
        """返回包含该检测框底边中点的区域对象（重叠时取面积最大的那个）。

        仅用于「截图按区域名分目录」的场景：同一目标只归到一个区域目录，避免重叠
        区域把同一张截图塞进多个目录。
        """
        best: Optional[PolygonROI] = None
        best_area = -1.0
        for region in self.regions:
            if not region.contains_box(xyxy, width, height):
                continue
            area = region.area_pixels(width, height)
            if area > best_area:
                best = region
                best_area = area
        return best

    def filter_detections(self, detections: Sequence[Any], width: int, height: int) -> List[Any]:
        """只保留落在 ROI 内的检测目标（区域外目标不参与计数 / 告警 / 热力图 / 报表）。"""
        if not detections:
            return []
        return [det for det in detections
                if self.match_region(getattr(det, "xyxy", det), width, height) is not None]

    def crop_rect(self, width: int, height: int) -> Optional[Tuple[int, int, int, int]]:
        """所有区域外接矩形的并集 (x, y, w, h)；无有效多边形时返回 None。"""
        if self.full_frame:
            return None
        rects = [region.bounding_rect(width, height) for region in self.regions]
        rects = [rect for rect in rects if rect is not None]
        if not rects:
            return None
        x1 = min(rect[0] for rect in rects)
        y1 = min(rect[1] for rect in rects)
        x2 = max(rect[0] + rect[2] for rect in rects)
        y2 = max(rect[1] + rect[3] for rect in rects)
        return x1, y1, max(2, x2 - x1), max(2, y2 - y1)

    def area_pixels(self, width: int, height: int) -> float:
        """ROI 总面积（多边形真实面积之和，非外接矩形面积）。"""
        return sum(region.area_pixels(width, height) for region in self.regions)

    # ------------------------------------------------------------------ #
    # 绘制
    # ------------------------------------------------------------------ #
    def draw(self, frame: np.ndarray) -> np.ndarray:
        """绘制 ROI 区域。

        统计范围已跟随命名区域（zones）时，区域轮廓由 zones 自己绘制，这里只在
        ``roi.draw_with_zones`` 开启时补画联动前的旧 ROI 轮廓（默认不画，保证
        画面上的多边形数量与区域管理里的区域数量一致）。
        """
        if not self.draw_enabled:
            return frame
        if self.zone_linked:
            if bool(getattr(self, "_legacy_full_frame", False)):
                return frame                      # 旧 ROI 是全画面占位，没有可画的轮廓
            for index, region in enumerate(getattr(self, "_legacy_regions", []) or []):
                color = REGION_COLORS[index % len(REGION_COLORS)]
                frame = region.draw(frame, color)
            return frame
        for index, region in enumerate(self.regions):
            color = REGION_COLORS[index % len(REGION_COLORS)]
            frame = region.draw(frame, color)
        return frame

    @property
    def names(self) -> List[str]:
        return [region.name for region in self.regions]

    def describe(self) -> Dict[str, List[List[float]]]:
        """返回区域配置摘要，写入结果 JSON 便于复现。"""
        return {region.name: region.raw_points for region in self.regions}
