"""人流/车流热力图模块。

职责：
1. 把画面划分为可配置的网格（默认 40x40），累计统计目标中心点落入各网格的次数；
2. 只统计中心点落在 ROI 区域内的目标（未配置 ROI 时退化为全画面）；
3. 用 numpy + cv2.applyColorMap 把累计矩阵渲染成彩色热力图，并半透明叠加到参考帧；
4. 落盘两份产物：heatmap.png（叠加效果图）与 heatmap_matrix.csv（原始热力矩阵）。

设计说明：
- 只依赖 numpy 与 opencv（工程已有依赖），不引入 matplotlib；
- 累计矩阵为 float32 二维数组，行列分别对应画面纵向 / 横向网格；
- 渲染时对网格做双线性上采样，避免出现明显马赛克方块。
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

LOGGER = logging.getLogger("traffic.heatmap")

# 行人英文类名（其余类别统一归为车辆）
PERSON_CLASS_NAME = "person"

# 默认网格与融合参数
DEFAULT_GRID_ROWS = 40
DEFAULT_GRID_COLS = 40
DEFAULT_ALPHA = 0.5
DEFAULT_COLORMAP = "JET"

# 低于该归一化阈值的网格视为无数据，不参与着色（避免整幅画面被染蓝）
VISIBLE_THRESHOLD = 0.02
# 归一化强度参考值：达到该比例时叠加不透明度取满
SATURATION_RATIO = 0.25


class HeatmapAccumulator:
    """热力图累计器：逐帧累积目标中心点，运行结束后渲染并落盘。"""

    def __init__(self,
                 grid_rows: int = DEFAULT_GRID_ROWS,
                 grid_cols: int = DEFAULT_GRID_COLS,
                 colormap: str = DEFAULT_COLORMAP,
                 alpha: float = DEFAULT_ALPHA,
                 blur: bool = True) -> None:
        self.grid_rows = max(int(grid_rows), 1)
        self.grid_cols = max(int(grid_cols), 1)
        self.colormap_name = str(colormap or DEFAULT_COLORMAP).upper()
        self.alpha = float(min(max(float(alpha), 0.0), 1.0))
        self.blur = bool(blur)
        self.reset()

    # ------------------------------------------------------------------ #
    # 生命周期
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """清空累计状态。"""
        self.matrix: np.ndarray = np.zeros((self.grid_rows, self.grid_cols), dtype=np.float32)
        self.frames_accumulated = 0      # 参与累计的帧数
        self.points_in_roi = 0           # 落入 ROI 并被计入的目标中心点总数
        self.points_outside_roi = 0      # 因不在 ROI 内被跳过的目标数
        self.person_points = 0           # 计入的行人点数
        self.vehicle_points = 0          # 计入的车辆点数
        self.nonempty_cells = 0          # 有数据的网格数量

    # ------------------------------------------------------------------ #
    # 累计
    # ------------------------------------------------------------------ #
    def accumulate(self,
                   detections: Sequence[Any],
                   width: int,
                   height: int,
                   roi_manager: Optional[Any] = None) -> int:
        """累计一帧中所有目标中心点的落点。

        Args:
            detections: Detection 列表（含 xyxy / cls_name 字段）。
            width: 当前帧宽度（像素）。
            height: 当前帧高度（像素）。
            roi_manager: ROIManager 实例，为 None 时退化为全画面统计。

        Returns:
            本帧实际计入的目标点数。
        """
        if width <= 0 or height <= 0:
            return 0

        counted = 0
        for det in detections or []:
            try:
                cx, cy = det.center
            except AttributeError:  # 兼容直接传 (cx, cy) 的场景
                cx, cy = float(det[0]), float(det[1])

            # 只统计中心点落在 ROI 区域内的目标
            if roi_manager is not None:
                if roi_manager.match_region(det.xyxy, width, height) is None:
                    self.points_outside_roi += 1
                    continue

            if not (0.0 <= cx < width and 0.0 <= cy < height):
                continue

            row = min(int(cy / height * self.grid_rows), self.grid_rows - 1)
            col = min(int(cx / width * self.grid_cols), self.grid_cols - 1)
            self.matrix[row, col] += 1.0
            counted += 1
            self.points_in_roi += 1
            if getattr(det, "cls_name", "") == PERSON_CLASS_NAME:
                self.person_points += 1
            else:
                self.vehicle_points += 1

        if counted:
            self.frames_accumulated += 1
        self.nonempty_cells = int(np.count_nonzero(self.matrix))
        return counted

    # ------------------------------------------------------------------ #
    # 渲染与落盘
    # ------------------------------------------------------------------ #
    def _colormap_id(self) -> int:
        return int(getattr(cv2, f"COLORMAP_{self.colormap_name}", cv2.COLORMAP_JET))

    def normalized(self) -> np.ndarray:
        """返回 0~1 归一化后的累计矩阵。"""
        max_value = float(self.matrix.max()) if self.matrix.size else 0.0
        if max_value <= 0:
            return np.zeros_like(self.matrix, dtype=np.float32)
        return np.clip(self.matrix / max_value, 0.0, 1.0)

    def render(self, base_frame: Optional[np.ndarray] = None) -> np.ndarray:
        """渲染彩色热力图并半透明叠加到参考帧。

        Args:
            base_frame: 参考帧（通常是原始画面）。为 None 时使用黑色画布。

        Returns:
            BGR 三通道叠加结果。
        """
        if base_frame is None:
            height = self.grid_rows * 12
            width = self.grid_cols * 12
            canvas = np.zeros((height, width, 3), dtype=np.uint8)
        else:
            canvas = base_frame.copy()
            height, width = canvas.shape[:2]

        norm = self.normalized()
        if float(norm.max()) <= 0:
            # 没有任何目标落入 ROI：直接返回参考帧，避免输出全黑图片
            return canvas

        # 网格 -> 画面尺寸（双线性插值，平滑过渡）
        upsampled = cv2.resize(norm, (int(width), int(height)), interpolation=cv2.INTER_LINEAR)
        if self.blur:
            kernel = max(3, (min(width, height) // 160) * 2 + 1)
            upsampled = cv2.GaussianBlur(upsampled, (kernel, kernel), 0)

        heat_u8 = np.clip(upsampled * 255.0, 0, 255).astype(np.uint8)
        colored = cv2.applyColorMap(heat_u8, self._colormap_id())

        mask = upsampled > VISIBLE_THRESHOLD
        if not bool(mask.any()):
            return canvas

        # 低强度区域淡、高强度区域浓，实现"半透明叠加"
        strength = np.clip(upsampled / SATURATION_RATIO, 0.0, 1.0) * self.alpha
        strength = strength[..., None]
        base_f = canvas.astype(np.float32)
        color_f = colored.astype(np.float32)
        blended = base_f * (1.0 - strength) + color_f * strength
        blended = np.where(mask[..., None], blended, base_f)
        return np.clip(blended, 0, 255).astype(np.uint8)

    def write_matrix_csv(self, path: Path) -> Path:
        """把原始热力矩阵写成 CSV（首行为列索引，首列为行索引）。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8-sig") as fp:
            writer = csv.writer(fp)
            writer.writerow(["grid_row\\grid_col"] + [str(c) for c in range(self.grid_cols)])
            for row in range(self.grid_rows):
                writer.writerow(
                    [str(row)] + [int(self.matrix[row, col]) for col in range(self.grid_cols)]
                )
        return path

    def peak(self) -> Tuple[int, int, int]:
        """返回 (峰值次数, 行索引, 列索引)。无数据时行列返回 -1。"""
        if not self.matrix.size:
            return 0, -1, -1
        index = int(np.argmax(self.matrix))
        row, col = divmod(index, self.grid_cols)
        return int(self.matrix[row, col]), int(row), int(col)

    def save(self,
             base_frame: Optional[np.ndarray],
             png_path: Path,
             csv_path: Optional[Path] = None) -> Dict[str, Any]:
        """渲染并落盘热力图产物，返回产物路径与统计信息。"""
        png_path = Path(png_path)
        png_path.parent.mkdir(parents=True, exist_ok=True)

        rendered = self.render(base_frame)
        ok = bool(cv2.imwrite(str(png_path), rendered))
        if not ok:
            LOGGER.error("热力图写出失败: %s", png_path)

        matrix_path: Optional[Path] = None
        if csv_path is not None:
            matrix_path = self.write_matrix_csv(Path(csv_path))

        peak_value, peak_row, peak_col = self.peak()
        info = self.summary()
        info.update({
            "heatmap_png": str(png_path) if ok else None,
            "heatmap_matrix_csv": str(matrix_path) if matrix_path else None,
            "peak_cell_value": peak_value,
            "peak_cell_row": peak_row,
            "peak_cell_col": peak_col,
        })
        LOGGER.info("热力图已保存: %s（计入点 %d 个，跳过 ROI 外目标 %d 个）",
                    png_path, self.points_in_roi, self.points_outside_roi)
        return info

    def summary(self) -> Dict[str, Any]:
        """返回热力图统计摘要（用于写入 summary.json）。"""
        peak_value, peak_row, peak_col = self.peak()
        return {
            "enabled": True,
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "colormap": self.colormap_name,
            "alpha": round(self.alpha, 3),
            "frames_accumulated": self.frames_accumulated,
            "points_in_roi": self.points_in_roi,
            "points_outside_roi": self.points_outside_roi,
            "points_person": self.person_points,
            "points_vehicle": self.vehicle_points,
            "nonempty_cells": self.nonempty_cells,
            "peak_cell_value": peak_value,
            "peak_cell": [peak_row, peak_col] if peak_row >= 0 else None,
        }
