"""结果导出模块。

负责把运行过程中的数据落盘：
1. events.csv      —— 事件级明细：每次计数、每次告警各占一行；
2. frame_stats.csv —— 逐帧统计：每帧各类别在 ROI 内的实时数量与累计数量；
3. summary.json    —— 汇总结果：参数快照、各类别累计、分区域统计、告警清单、耗时等；
4. screenshots/    —— 计数 / 告警关键时刻的关键帧截图（jpg）；
5. result.mp4      —— 可选，带标注的视频。

CSV 使用 utf-8-sig 编码，直接用 Excel 打开不会出现中文乱码。
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from .alert import AlertEvent
from .config import OutputConfig, resolve_path
from .counter import CountEvent

LOGGER = logging.getLogger("traffic.exporter")

# 事件 CSV 的表头
EVENT_FIELDS = [
    "frame_index", "time_sec", "event", "track_id", "class_id", "class_name",
    "roi_name", "conf", "class_total", "roi_class_total",
    "alert_type", "metric", "value", "threshold", "message",
    "level", "r_speed", "r_stop", "k_norm", "hold_sec",
    # 计数稳定化核对字段：物理目标 ID、当帧原始类别、类别切换次数、缝合来源
    "global_id", "raw_class_name", "class_switches", "stitched_from",
]

# 逐帧统计 CSV 的表头（类别列在其中动态追加）
FRAME_FIELDS_BASE = ["frame_index", "time_sec", "total_cumulative", "total_current", "alert_active"]
FRAME_FIELDS_CLASS = ["cumulative", "current"]


class ResultExporter:
    """结果导出器。"""

    def __init__(self, cfg: OutputConfig, class_names: Sequence[str],
                 source_name: str = "unknown"):
        self.cfg = cfg
        self.class_names = list(class_names)
        self.source_name = source_name
        self.output_dir: Path = resolve_path(cfg.dir)

        # 本次运行的子目录：以时间戳命名，便于多次运行结果互不覆盖
        self.run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir: Path = self.output_dir / f"run_{self.run_stamp}"
        self.screenshot_dir: Path = self.run_dir / "screenshots"

        self.events_csv: Optional[Path] = None
        self.frame_stats_csv: Optional[Path] = None
        self.summary_json: Optional[Path] = None
        self.video_path: Optional[Path] = None

        # 已写出的 summary.json 内容，供后续补充产物路径时重写
        self._summary_payload: Optional[Dict[str, object]] = None

        self._event_file = None
        self._event_writer: Optional[csv.DictWriter] = None
        self._frame_file = None
        self._frame_writer: Optional[csv.writer] = None
        self._video_writer: Optional[cv2.VideoWriter] = None

        self.screenshot_count = 0
        self._last_screenshot_frame = -10 ** 9
        self.saved_screenshots: List[str] = []

    # ------------------------------------------------------------------ #
    # 生命周期
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        """创建输出目录与 CSV 文件句柄。"""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.cfg.save_screenshots:
            self.screenshot_dir.mkdir(parents=True, exist_ok=True)

        if self.cfg.save_csv:
            self.events_csv = self.run_dir / "events.csv"
            self._event_file = open(self.events_csv, "w", newline="", encoding="utf-8-sig")
            self._event_writer = csv.DictWriter(self._event_file, fieldnames=EVENT_FIELDS,
                                                extrasaction="ignore")
            self._event_writer.writeheader()

        if self.cfg.save_frame_stats:
            self.frame_stats_csv = self.run_dir / "frame_stats.csv"
            self._frame_file = open(self.frame_stats_csv, "w", newline="", encoding="utf-8-sig")
            self._frame_writer = csv.writer(self._frame_file)
            header = list(FRAME_FIELDS_BASE)
            for cls_name in self.class_names:
                for suffix in FRAME_FIELDS_CLASS:
                    header.append(f"{cls_name}_{suffix}")
            self._frame_writer.writerow(header)

        LOGGER.info("结果将保存到: %s", self.run_dir)

    def _write_event_row(self, row: Dict[str, object]) -> None:
        if self._event_writer is not None:
            self._event_writer.writerow(row)

    def log_count_event(self, event: CountEvent) -> None:
        """记录一次计数事件。"""
        self._write_event_row(event.to_dict())

    def log_alert(self, alert: AlertEvent) -> None:
        """记录一条告警事件。"""
        self._write_event_row(alert.to_dict())

    def log_frame(self, frame_index: int, time_sec: float,
                  cumulative: Dict[str, int], current: Dict[str, int],
                  alert_active: int) -> None:
        """记录一帧的统计数据。"""
        if self._frame_writer is None:
            return
        row: List[object] = [
            frame_index,
            round(time_sec, 3),
            int(sum(cumulative.values())),
            int(sum(current.values())),
            int(alert_active),
        ]
        for cls_name in self.class_names:
            row.append(int(cumulative.get(cls_name, 0)))
            row.append(int(current.get(cls_name, 0)))
        self._frame_writer.writerow(row)

    # ------------------------------------------------------------------ #
    # 截图与视频
    # ------------------------------------------------------------------ #
    def save_screenshot(self, frame: np.ndarray, frame_index: int, tag: str) -> Optional[str]:
        """保存关键帧截图。

        数量上限 ``screenshot_limit``：0 或负数表示**不限制**（此前用
        ``max(limit, 0)`` 会把 0 误判成"一张都不存"）；
        最小帧间隔 ``screenshot_interval``：0 或 1 表示**不限制**（同帧可连续保存多张，
        保证一帧里多个计数事件各自都有截图），大于 1 时按帧号做间隔抽稀。
        """
        if not self.cfg.save_screenshots:
            return None
        limit = int(self.cfg.screenshot_limit)
        if limit > 0 and self.screenshot_count >= limit:
            return None
        interval = int(self.cfg.screenshot_interval)
        if interval > 1 and frame_index - self._last_screenshot_frame < interval:
            return None

        self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        safe_tag = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in tag)
        path = self.screenshot_dir / f"frame_{frame_index:06d}_{safe_tag}.jpg"
        # 同帧多目标同类别时文件名会撞车，追加序号避免互相覆盖
        if path.exists():
            seq = 2
            while True:
                candidate = self.screenshot_dir / f"frame_{frame_index:06d}_{safe_tag}_{seq}.jpg"
                if not candidate.exists():
                    path = candidate
                    break
                seq += 1
        cv2.imwrite(str(path), frame)

        self._last_screenshot_frame = frame_index
        self.screenshot_count += 1
        self.saved_screenshots.append(str(path))
        return str(path)

    def write_video(self, frame: np.ndarray, fps: float) -> None:
        """写入标注视频（首次调用时创建 VideoWriter）。"""
        if not self.cfg.save_video:
            return
        if self._video_writer is None:
            height, width = frame.shape[:2]
            self.video_path = self.run_dir / self.cfg.video_name
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            write_fps = float(self.cfg.video_fps) if float(self.cfg.video_fps) > 0 else max(float(fps), 1.0)
            self._video_writer = cv2.VideoWriter(str(self.video_path), fourcc, write_fps, (width, height))
            LOGGER.info("开始录制标注视频: %s (%.1f FPS)", self.video_path, write_fps)
        self._video_writer.write(frame)

    # ------------------------------------------------------------------ #
    # 收尾
    # ------------------------------------------------------------------ #
    def finalize(self, summary: Dict[str, object]) -> Dict[str, object]:
        """关闭文件、写出汇总 JSON，返回各类产物的路径清单。"""
        if self._event_file is not None:
            self._event_file.close()
            self._event_file = None
            self._event_writer = None
        if self._frame_file is not None:
            self._frame_file.close()
            self._frame_file = None
            self._frame_writer = None
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None

        payload = dict(summary)
        payload.setdefault("source", self.source_name)
        payload["run_dir"] = str(self.run_dir)
        payload["screenshots"] = self.saved_screenshots
        payload["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        self._summary_payload = payload
        if self.cfg.save_json:
            self.summary_json = self.run_dir / "summary.json"
            with open(self.summary_json, "w", encoding="utf-8") as fp:
                json.dump(payload, fp, ensure_ascii=False, indent=2)

        return {
            "run_dir": str(self.run_dir),
            "events_csv": str(self.events_csv) if self.events_csv else None,
            "frame_stats_csv": str(self.frame_stats_csv) if self.frame_stats_csv else None,
            "summary_json": str(self.summary_json) if self.summary_json else None,
            "video": str(self.video_path) if self.video_path else None,
            "screenshots": list(self.saved_screenshots),
        }

    def update_summary(self, extra: Dict[str, object]) -> None:
        """把后确定的字段（如产物路径清单）并入已写出的 summary.json。"""
        payload = self._summary_payload
        if payload is None:
            return
        payload.update(extra or {})
        if self.cfg.save_json and self.summary_json is not None:
            try:
                with open(self.summary_json, "w", encoding="utf-8") as fp:
                    json.dump(payload, fp, ensure_ascii=False, indent=2)
            except OSError:
                LOGGER.warning("更新 summary.json 失败", exc_info=True)
