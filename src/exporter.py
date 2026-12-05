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
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from .alert import AlertEvent
from .config import OutputConfig, resolve_path
from .counter import CountEvent

LOGGER = logging.getLogger("traffic.exporter")

# 通用截图（不属于任何区域）的默认子目录名
DEFAULT_SCREENSHOT_SUBDIR = "default"
# 区域类别 → 截图子目录后缀（区域限定单一类别时才追加）
CATEGORY_DIR_LABELS = {"person": "行人", "vehicle": "车辆"}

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

# 多区域进出明细 CSV 的表头（进出一一对应：enter_* / exit_* / dwell_sec）
ZONE_EVENT_FIELDS = [
    "zone", "class", "track_id", "global_id",
    "enter_frame", "enter_time", "exit_frame", "exit_time", "dwell_sec", "snapshot",
]

# 多区域汇总 CSV 的表头（每区域 × 类别一行）
ZONE_SUMMARY_FIELDS = [
    "zone", "class", "enter_count", "avg_dwell_sec", "peak_concurrent",
    "flow_per_min", "window_sec",
]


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
        # 多区域进出记录产物
        self.zone_events_csv: Optional[Path] = None
        self.zone_summary_csv: Optional[Path] = None

        # 已写出的 summary.json 内容，供后续补充产物路径时重写
        self._summary_payload: Optional[Dict[str, object]] = None

        self._event_file = None
        self._event_writer: Optional[csv.DictWriter] = None
        self._frame_file = None
        self._frame_writer: Optional[csv.writer] = None
        self._video_writer: Optional[cv2.VideoWriter] = None

        self.screenshot_count = 0
        self.saved_screenshots: List[str] = []
        # 已产生截图的分区目录名（区域名 / 默认目录），供汇总与导出使用
        self.screenshot_subdirs: "set[str]" = set()

    # ------------------------------------------------------------------ #
    # 截图目录
    # ------------------------------------------------------------------ #
    @staticmethod
    def zone_dirname(zone_name: str, category: Optional[str] = None) -> str:
        """区域截图子目录名：``区域名`` 或 ``区域名-类别``。

        类别仅在区域限定了单一类别分组时追加，便于按「区域 + 类别」浏览。
        """
        name = str(zone_name or "").strip() or "未命名区域"
        label = ""
        if category:
            label = CATEGORY_DIR_LABELS.get(str(category), str(category))
        return f"{name}-{label}" if label else name

    @staticmethod
    def _safe_dirname(name: str) -> str:
        """把区域名转成合法的 Windows 目录名。"""
        text = str(name or "").strip() or DEFAULT_SCREENSHOT_SUBDIR
        for bad in '<>:"/\\|?*':
            text = text.replace(bad, "_")
        text = text.strip(" .") or DEFAULT_SCREENSHOT_SUBDIR
        if text in {".", ".."}:
            text = DEFAULT_SCREENSHOT_SUBDIR
        return text[:80]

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
    def save_screenshot(self, frame: np.ndarray, frame_index: int, tag: str,
                        subdir: Optional[str] = None) -> Optional[str]:
        """保存关键帧截图。

        只要开启 ``save_screenshots``，每个计数 / 告警事件都会保存截图：
        不限制张数、不做帧间隔抽稀，同帧多个目标各自存一张。

        Args:
            subdir: 子目录名，用于「按区域分文件夹」保存，例如 ``区域A-行人``。
                为空表示通用截图，落到默认目录（``screenshots/default/``）。

        Returns:
            截图真实绝对路径（含子目录），供 GUI 双击打开与 CSV 记录使用。
        """
        if not self.cfg.save_screenshots:
            return None

        target_dir = self.screenshot_dir
        if subdir:
            target_dir = self.screenshot_dir / self._safe_dirname(subdir)
        else:
            target_dir = self.screenshot_dir / DEFAULT_SCREENSHOT_SUBDIR
        target_dir.mkdir(parents=True, exist_ok=True)

        safe_tag = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in tag)
        path = target_dir / f"frame_{frame_index:06d}_{safe_tag}.jpg"
        # 同帧多目标同类别时文件名会撞车，追加序号避免互相覆盖
        if path.exists():
            seq = 2
            while True:
                candidate = target_dir / f"frame_{frame_index:06d}_{safe_tag}_{seq}.jpg"
                if not candidate.exists():
                    path = candidate
                    break
                seq += 1
        cv2.imwrite(str(path), frame)
        # cv2.imwrite 在 Windows 下无法写入含中文的路径（区域目录名多为中文），
        # 会静默返回 False 且不生成文件；改用 imencode + 二进制写入兜底。
        if not path.exists():
            ok, buffer = cv2.imencode(".jpg", frame)
            if ok:
                path.write_bytes(buffer.tobytes())
            else:
                LOGGER.warning("截图写入失败: %s", path)

        self.screenshot_count += 1
        self.saved_screenshots.append(str(path))
        self.screenshot_subdirs.add(target_dir.name)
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
    # 多区域进出记录
    # ------------------------------------------------------------------ #
    def write_zone_events(self, rows: Sequence[Dict[str, object]]) -> Optional[str]:
        """写出 zone_events.csv（进出成对明细），返回文件路径。"""
        if not self.cfg.save_csv:
            return None
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.zone_events_csv = self.run_dir / "zone_events.csv"
        with open(self.zone_events_csv, "w", newline="", encoding="utf-8-sig") as fp:
            writer = csv.DictWriter(fp, fieldnames=ZONE_EVENT_FIELDS, extrasaction="ignore")
            writer.writeheader()
            for row in rows or []:
                writer.writerow(row)
        LOGGER.info("区域进出明细已写出: %s（%d 条）", self.zone_events_csv, len(rows or []))
        return str(self.zone_events_csv)

    def write_zone_summary(self,
                           by_zone_class: Sequence[Dict[str, object]],
                           by_zone: Optional[Sequence[Dict[str, object]]] = None) -> Optional[str]:
        """写出 zone_summary.csv（每区域 × 类别汇总），返回文件路径。

        ``by_zone`` 为区域级合计行（class 列写 ``ALL``），追加在明细行之后，
        便于在 Excel 里直接看到每个区域的整体指标。
        """
        if not self.cfg.save_csv:
            return None
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.zone_summary_csv = self.run_dir / "zone_summary.csv"
        with open(self.zone_summary_csv, "w", newline="", encoding="utf-8-sig") as fp:
            writer = csv.DictWriter(fp, fieldnames=ZONE_SUMMARY_FIELDS, extrasaction="ignore")
            writer.writeheader()
            for row in by_zone_class or []:
                writer.writerow(row)
            for row in by_zone or []:
                writer.writerow({
                    "zone": row.get("zone"),
                    "class": "ALL",
                    "enter_count": row.get("enter_total"),
                    "avg_dwell_sec": row.get("avg_dwell_sec"),
                    "peak_concurrent": row.get("peak_concurrent"),
                    "flow_per_min": row.get("flow_per_min"),
                    "window_sec": row.get("window_sec"),
                })
        LOGGER.info("区域汇总已写出: %s", self.zone_summary_csv)
        return str(self.zone_summary_csv)

    # ------------------------------------------------------------------ #
    # 收尾
    # ------------------------------------------------------------------ #
    def finalize(self, summary: Dict[str, object]) -> Dict[str, object]:
        """关闭文件、写出汇总 JSON，返回各类产物的路径清单。"""
        # 多区域进出记录：先落盘明细与汇总 CSV，再把路径写回 summary
        zones_summary = summary.get("zones") if isinstance(summary, dict) else None
        if isinstance(zones_summary, dict) and zones_summary.get("enabled"):
            zone_events_path = self.write_zone_events(list(zones_summary.get("events") or []))
            zone_summary_path = self.write_zone_summary(
                list(zones_summary.get("by_zone_class") or []),
                list(zones_summary.get("by_zone") or []),
            )
            files = zones_summary.setdefault("files", {})
            files["zone_events_csv"] = zone_events_path
            files["zone_summary_csv"] = zone_summary_path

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
        # 截图按区域分目录：同步目录清单，便于核对「每个区域一个文件夹」
        payload["screenshot_root"] = str(self.screenshot_dir)
        payload["screenshot_dirs"] = sorted(self.screenshot_subdirs)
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
            "screenshot_root": str(self.screenshot_dir),
            "screenshot_dirs": sorted(self.screenshot_subdirs),
            "zone_events_csv": str(self.zone_events_csv) if self.zone_events_csv else None,
            "zone_summary_csv": str(self.zone_summary_csv) if self.zone_summary_csv else None,
        }

    # ------------------------------------------------------------------ #
    # 打包导出
    # ------------------------------------------------------------------ #
    def export_zip(self, zip_path: Optional[str] = None) -> Optional[str]:
        """把本次运行目录整体打包为 zip，内部保留截图的区域子目录结构。

        zip 内路径形如 ``run_20260101_120000/screenshots/区域A-行人/xxx.jpg``，
        解压后即恢复「每个区域一个文件夹」的结构。

        Args:
            zip_path: 目标 zip 路径；为空时在 run 目录同级生成 ``run_*.zip``；
                传入目录时在该目录下按 run 目录名生成。

        Returns:
            zip 文件绝对路径。
        """
        if not self.run_dir.exists():
            LOGGER.warning("运行目录不存在，跳过打包: %s", self.run_dir)
            return None
        target = Path(zip_path).expanduser() if zip_path else self.run_dir.parent / f"{self.run_dir.name}.zip"
        if zip_path and target.is_dir():
            target = target / f"{self.run_dir.name}.zip"
        if target.suffix.lower() != ".zip":
            target = target.with_suffix(".zip")
        target.parent.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(self.run_dir.rglob("*")):
                if not file_path.is_file():
                    continue
                arcname = Path(self.run_dir.name) / file_path.relative_to(self.run_dir)
                zf.write(file_path, arcname.as_posix())
        LOGGER.info("结果已打包: %s", target)
        return str(target)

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
