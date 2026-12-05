"""检测与跟踪模块。

封装 Ultralytics YOLOv8：
- 使用 YOLOv8 完成 person / bicycle / car / motorcycle / bus / truck 六类目标检测；
- 通过内置 ByteTrack 跟踪器（bytetrack.yaml）为每个目标分配跨帧稳定的 track_id，
  这是「追踪去重计数」的基础；
- 对外暴露统一的 Detection 数据结构，屏蔽 ultralytics 的 Results 细节。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import COCO_NAMES, ModelConfig, TrackerConfig, resolve_path

LOGGER = logging.getLogger("traffic.detector")


@dataclass
class Detection:
    """单个检测目标（已绑定跟踪 ID）。"""

    track_id: Optional[int]  # 跟踪 ID；首帧或跟踪失败时为 None
    cls_id: int              # COCO 类别 ID
    cls_name: str            # 英文类名，如 person / car
    conf: float              # 置信度
    xyxy: Tuple[float, float, float, float]  # 左上角、右下角像素坐标

    @property
    def center(self) -> Tuple[float, float]:
        """检测框中心点坐标，ROI 归属判定使用该点。"""
        x1, y1, x2, y2 = self.xyxy
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    def to_dict(self) -> Dict[str, Any]:
        """转为可序列化的字典，供 CSV / JSON 导出使用。"""
        x1, y1, x2, y2 = self.xyxy
        return {
            "track_id": self.track_id,
            "class_id": self.cls_id,
            "class_name": self.cls_name,
            "conf": round(float(self.conf), 4),
            "bbox": [round(float(v), 2) for v in (x1, y1, x2, y2)],
        }


class TrafficDetector:
    """YOLOv8 检测 + ByteTrack 跟踪封装。"""

    def __init__(self, model_cfg: ModelConfig, tracker_cfg: TrackerConfig):
        # 延迟导入，避免仅使用工具函数时也强制加载 torch
        from ultralytics import YOLO

        self.model_cfg = model_cfg
        self.tracker_cfg = tracker_cfg

        weights = self._resolve_weights(model_cfg.weights)
        LOGGER.info("加载模型权重: %s", weights)
        self.model = YOLO(str(weights))

        # 显式指定设备：不传 device 时 ultralytics 可能落到 CPU（实测单帧 30ms vs
        # GPU 13ms），这里在配置留空时自动取第一块 CUDA 卡，CPU-only 环境保持原样。
        self.device = self._resolve_device(model_cfg.device)
        self.tracker_file = self._resolve_tracker(tracker_cfg.config)

    @staticmethod
    def _resolve_device(device: str) -> str:
        """配置留空时自动选择 GPU；显式配置（如 "cpu" / "0"）原样使用。"""
        text = str(device or "").strip()
        if text:
            return text
        try:
            import torch

            if torch.cuda.is_available():
                LOGGER.info("model.device 未配置，自动使用 GPU 0（如需强制 CPU 请填 cpu）")
                return "0"
        except Exception:  # pragma: no cover - torch 异常时按 CPU 处理
            LOGGER.debug("检测 CUDA 可用性失败，回落到 CPU", exc_info=True)
        return ""

    # ------------------------------------------------------------------ #
    # 初始化辅助
    # ------------------------------------------------------------------ #
    @staticmethod
    def _resolve_weights(weights: str) -> Path:
        """解析权重路径：本地存在则用绝对路径，否则原样交给 ultralytics 自动下载。"""
        path = resolve_path(weights)
        if path.is_file():
            return path
        LOGGER.warning("本地未找到权重 %s，将交由 ultralytics 自动下载同名模型", weights)
        return Path(weights)

    def _resolve_tracker(self, tracker_config: str) -> str:
        """解析跟踪器配置：支持内置名（bytetrack.yaml）或自定义 yaml 绝对路径。"""
        candidate = Path(tracker_config)
        if candidate.name.lower().endswith((".yaml", ".yml")) and candidate.is_file():
            return str(candidate.resolve())
        # 工程内相对路径（以工程根目录为基准，与当前工作目录无关）
        project_local = resolve_path(tracker_config)
        if project_local.is_file():
            return str(project_local)
        # 兼容旧约定的 config 目录
        local = resolve_path(f"config/{tracker_config}")
        if local.is_file():
            return str(local)
        return tracker_config

    # ------------------------------------------------------------------ #
    # 推理
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """重置跟踪状态（切换视频源 / 重新开始统计时调用）。"""
        self.model.predictor = None

    def track(self, frame: np.ndarray, offset: Tuple[int, int] = (0, 0)) -> List[Detection]:
        """对单帧图像执行「检测 + 跟踪」，返回带 track_id 的目标列表。

        Args:
            frame: BGR 图像。裁剪推理模式下传入的是 ROI 外接矩形的裁剪图。
            offset: 裁剪图左上角在原图中的坐标 (offset_x, offset_y)。
                非 (0, 0) 时会把检测框坐标平移回原图坐标系，保证后续 ROI 判定、
                计数器、跟踪器看到的都是同一套整帧坐标。
        """
        kwargs: Dict[str, Any] = {
            "source": frame,
            "persist": self.tracker_cfg.persist,
            "tracker": self.tracker_file,
            "classes": list(self.model_cfg.classes),
            "conf": float(self.model_cfg.conf),
            "iou": float(self.model_cfg.iou),
            "imgsz": int(self.model_cfg.imgsz),
            "verbose": bool(self.model_cfg.verbose),
        }
        # 仅在显式开启时才传递 half，避免新版 ultralytics 的弃用告警
        if self.model_cfg.half:
            kwargs["half"] = True
        if self.device:
            kwargs["device"] = self.device

        results = self.model.track(**kwargs)
        if not results:
            return []

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

        off_x, off_y = float(offset[0]), float(offset[1])
        detections: List[Detection] = []
        for index in range(len(xyxy)):
            cls_id = int(classes[index])
            track_id = int(ids[index]) if ids is not None and index < len(ids) else None
            x1, y1, x2, y2 = (float(v) for v in xyxy[index])
            detections.append(
                Detection(
                    track_id=track_id,
                    cls_id=cls_id,
                    cls_name=COCO_NAMES.get(cls_id, str(cls_id)),
                    conf=float(confs[index]),
                    # 裁剪推理时把框平移回原图坐标系
                    xyxy=(x1 + off_x, y1 + off_y, x2 + off_x, y2 + off_y),
                )
            )
        return detections
