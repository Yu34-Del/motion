"""主流程编排模块。

把「读帧 -> 检测跟踪 -> ROI 判定 -> 去重计数 -> 阈值告警 -> 画面标注 -> 结果导出」
串成一条完整流水线，支持：
- 本地视频文件（mp4 / avi / mov / mkv 等）；
- 摄像头实时画面（传入摄像头编号，如 0）；
- 通过 max_frames 限制帧数做快速验证；
- 通过 show 开关控制是否弹窗实时预览（无显示器环境请关闭）。

命令行入口见 main.py。
"""

from __future__ import annotations

import csv
import logging
import queue
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .alert import AlertManager
from .config import AppConfig, CLASS_NAME_CN, active_class_names, describe_config, resolve_path
from .counter import TrackCounter
from .detector import TrafficDetector
from .exporter import ResultExporter
from .heatmap import HeatmapAccumulator
from .report import TimeBucketReporter
from .roi import ROIManager
from .traffic_state import (
    TRAFFIC_STATE_FIELDS,
    TrafficState,
    TrafficStateAnalyzer,
    save_traffic_diagram,
)
from .visualizer import Visualizer


class _FrameReader:
    """后台读帧线程。

    4K 视频单帧解码约 15~20ms，同步读取会与检测、绘制串行执行；放到后台线程后
    解码可与主线程推理并行，队列只缓存少量帧，保证低延迟而不是积压。
    """

    def __init__(self, capture: cv2.VideoCapture, maxsize: int = 3) -> None:
        self._capture = capture
        self._queue: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=maxsize)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="frame-reader", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def read(self) -> Optional[np.ndarray]:
        """取下一帧；读到视频结尾返回 None。"""
        return self._queue.get()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = self._capture.read()
            if not ok or frame is None:
                break
            while not self._stop_event.is_set():
                try:
                    self._queue.put(frame, timeout=0.1)
                    break
                except queue.Full:
                    continue
        try:
            self._queue.put(None, timeout=0.5)
        except queue.Full:
            pass

LOGGER = logging.getLogger("traffic.pipeline")

# 支持的视频文件后缀
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".m4v", ".mpg", ".mpeg", ".ts"}

WINDOW_NAME = "YOLOv8 Traffic Monitor"


class TrafficPipeline:
    """人流/车流统计主流程。"""

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.class_names: List[str] = active_class_names(cfg)

        self.roi_manager = ROIManager(cfg.roi)
        # 计数稳定化参数（cfg.counter_stabilize.enabled=False 时完全回退到改造前行为）
        cs = cfg.counter_stabilize
        self.counter = TrackCounter(
            class_names=self.class_names,
            trend_points=cfg.output.trend_points,
            allow_recount=False,
            stabilize=bool(cs.enabled),
            class_vote_decay=cs.class_vote_decay,
            class_switch_margin=cs.class_switch_margin,
            confirm_frames=cs.confirm_frames,
            roi_enter_frames=cs.roi_enter_frames,
            roi_exit_frames=cs.roi_exit_frames,
            stitch_enabled=cs.stitch_enabled,
            stitch_gap_sec=cs.stitch_gap_sec,
            stitch_dist_ratio=cs.stitch_dist_ratio,
            stitch_size_min=cs.stitch_size_min,
            stitch_size_max=cs.stitch_size_max,
            class_compat_groups=cs.class_compat_groups,
        )
        self.alert_manager = AlertManager(cfg.alert, cfg.traffic_state)
        self.visualizer = Visualizer(cfg, self.class_names)
        self.detector: Optional[TrafficDetector] = None

        # 拥堵判定（速度比 R_v / 停驶比例 R_s / 空间密度 k → 分区判据分级）
        self.state_analyzer: Optional[TrafficStateAnalyzer] = None
        if cfg.traffic_state.enabled:
            self.state_analyzer = TrafficStateAnalyzer(cfg.traffic_state)
        # 逐帧指标 CSV
        self._state_file: Optional[Any] = None
        self._state_writer: Optional[Any] = None
        self.traffic_state_csv: Optional[Path] = None

        # 方案1：热力图累计器与时段报表聚合器（按配置开关启用）
        self.heatmap: Optional[HeatmapAccumulator] = None
        if cfg.heatmap.enabled:
            self.heatmap = HeatmapAccumulator(
                grid_rows=cfg.heatmap.grid_rows,
                grid_cols=cfg.heatmap.grid_cols,
                colormap=cfg.heatmap.colormap,
                alpha=cfg.heatmap.alpha,
                blur=cfg.heatmap.blur,
            )
            self.heatmap.reset()

        self.reporter: Optional[TimeBucketReporter] = None
        if cfg.report.enabled:
            self.reporter = TimeBucketReporter(
                granularity=cfg.report.granularity,
                person_class_names=["person"],
            )

    # ------------------------------------------------------------------ #
    # ROI 运行时接口与推理分支
    # ------------------------------------------------------------------ #
    def set_roi_polygon(self, points: Any, name: str = "识别区域") -> None:
        """运行时替换识别区域（GUI 绘制完成后调用），并重置跟踪状态。

        ROI 变更会让已有轨迹的位置语义失效（尤其裁剪推理模式下裁剪窗口变化会导致
        目标尺度和画面内容突变），因此必须重置跟踪器，避免旧 track_id 被错误延续。
        """
        self.roi_manager.set_polygon(points, name=name)
        if self.detector is not None:
            self.detector.reset()
            LOGGER.info("ROI 变更，已重置跟踪状态（顶点数 %d）", self.roi_manager.vertex_count)

    def clear_roi(self) -> None:
        """运行时清除识别区域，恢复整帧识别，并重置跟踪状态。"""
        self.roi_manager.clear_polygon()
        if self.detector is not None:
            self.detector.reset()
            LOGGER.info("ROI 已清除，已重置跟踪状态")

    def roi_info(self, width: int = 0, height: int = 0) -> Dict[str, Any]:
        """返回 ROI 摘要信息（模式、顶点数、面积），供日志与结果 JSON 使用。"""
        has_poly = bool(self.roi_manager.has_polygon)
        info: Dict[str, Any] = {
            "mode": self.roi_manager.mode_desc,
            "crop_infer": bool(self.roi_manager.crop_infer),
            "has_polygon": has_poly,
            # 未配置区域时 ROIManager 内部保留「全画面」占位，对外汇报归零更直观
            "vertex_count": int(self.roi_manager.vertex_count) if has_poly else 0,
            "region_count": len(self.roi_manager.regions) if has_poly else 0,
            "names": list(self.roi_manager.names),
        }
        if width > 0 and height > 0:
            info["area_px"] = round(self.roi_manager.area_pixels(width, height), 1)
            rect = self.roi_manager.crop_rect(width, height)
            info["crop_rect"] = list(rect) if rect else None
        return info

    def _track_frame(self, frame: np.ndarray, width: int, height: int) -> List[Any]:
        """按当前 ROI 模式执行检测 + 跟踪。

        - 多边形过滤模式（默认）：整帧推理，检测框保持原图坐标；
        - 裁剪推理模式：只把 ROI 外接矩形区域送进模型，检测框平移回原图坐标后
          再统一做多边形过滤。跟踪器、计数器与判定逻辑完全复用，无需改动。
        """
        if self.detector is None:
            return []
        rect = self.roi_manager.crop_rect(width, height) if self.roi_manager.crop_infer else None
        if rect is None:
            return self.detector.track(frame)

        x, y, w, h = rect
        crop = frame[y:y + h, x:x + w]
        if crop.size == 0:                       # 极端情况（区域越界）退化为整帧推理
            return self.detector.track(frame)
        # 裁剪图尺寸变化会导致 imgsz 缩放比例变化，这里以整帧坐标偏移的方式还原，
        # 保证 tracker 看到的框坐标始终是整帧坐标系，ID 关联不因裁剪而错位。
        return self.detector.track(crop, offset=(x, y))

    # ------------------------------------------------------------------ #
    # 输入源处理
    # ------------------------------------------------------------------ #
    @staticmethod
    def parse_source(source: str) -> Tuple[Any, str]:
        """解析输入源。

        Returns:
            (opencv 输入对象, 展示用名称)。摄像头编号返回 int，文件返回绝对路径字符串。
        """
        text = str(source).strip()
        if text == "":
            raise ValueError("输入源不能为空，请通过 --source 指定视频路径或摄像头编号")

        # 纯数字视为摄像头编号
        if text.isdigit():
            return int(text), f"camera_{text}"

        path = resolve_path(text)
        if path.is_dir():
            # 目录：自动选取第一个视频文件
            candidates = sorted(
                p for p in path.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
            )
            if not candidates:
                raise FileNotFoundError(f"目录中没有找到视频文件: {path}")
            LOGGER.info("输入为目录，自动选择第一个视频: %s", candidates[0].name)
            return str(candidates[0]), candidates[0].name

        if not path.is_file():
            raise FileNotFoundError(f"输入源不存在: {path}")
        if path.suffix.lower() not in VIDEO_SUFFIXES:
            LOGGER.warning("输入文件后缀 %s 不常见，仍尝试按视频读取", path.suffix)
        return str(path), path.name

    def _open_capture(self, opencv_source: Any) -> cv2.VideoCapture:
        """打开视频源并校验。"""
        capture = cv2.VideoCapture(opencv_source)
        if not capture.isOpened():
            raise RuntimeError(
                f"无法打开输入源: {opencv_source}。"
                f"若为摄像头，请确认设备存在且未被其它程序占用。"
            )
        return capture

    # ------------------------------------------------------------------ #
    # 主循环
    # ------------------------------------------------------------------ #
    def run(self,
            on_frame: Optional[Callable[[Dict[str, Any]], Optional[bool]]] = None,
            should_pause: Optional[Callable[[], bool]] = None,
            should_stop: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
        """执行完整统计流程，返回汇总结果字典。

        以下三个参数是给图形界面（src/gui.py）准备的交互扩展，**全部可选**；
        命令行入口 main.py 不传任何参数，行为与原先完全一致：

        - on_frame     : 每帧处理完成后回调，入参为该帧的状态快照字典；
                         回调返回 False 时提前结束本帧之后的循环（界面点「停止」）。
        - should_pause : 返回 True 时主循环挂起等待（界面点「暂停」），期间不读帧。
        - should_stop  : 返回 True 时立即结束循环（界面点「停止」）。
        """
        LOGGER.info("启动配置：\n%s", describe_config(self.cfg))

        opencv_source, source_name = self.parse_source(self.cfg.source)
        # 读帧放到后台线程，解码与推理并行
        reader: Optional[_FrameReader] = None
        capture = self._open_capture(opencv_source)
        reader = _FrameReader(capture)
        reader.start()

        source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not (0.1 < source_fps < 1000):
            source_fps = 25.0  # 摄像头或读取异常的兜底帧率
        source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # 初始化检测器（延迟到此时加载模型，保证输入源有效而不浪费加载时间）
        self.detector = TrafficDetector(self.cfg.model, self.cfg.tracker)
        self.detector.reset()

        # ROI 运行模式日志：明确当前是「整帧推理后按多边形过滤」还是「按外接矩形裁剪推理」
        if self.roi_manager.has_polygon:
            LOGGER.info("ROI 模式: %s | 顶点数: %d | 区域数: %d",
                        self.roi_manager.mode_desc, self.roi_manager.vertex_count,
                        len(self.roi_manager.regions))
        else:
            LOGGER.info("ROI 模式: 全画面（未配置识别区域，整帧推理，不做区域过滤）")

        exporter = ResultExporter(self.cfg.output, self.class_names, source_name=source_name)
        exporter.start()
        # 逐帧拥挤度指标 CSV（与 events.csv / frame_stats.csv 同目录）
        self._open_state_csv(exporter.run_dir)

        LOGGER.info("输入源: %s | 分辨率: %dx%d | 帧率: %.1f | 总帧数: %s",
                    source_name, source_width, source_height, source_fps,
                    total_frames if total_frames > 0 else "未知")

        frame_index = 0
        start_time = time.perf_counter()
        last_time = start_time
        current_fps = 0.0
        stop_reason = "读取结束"
        # 热力图叠加用的参考帧：保留最近一帧原始画面（未标注）
        reference_frame: Optional[Any] = None

        try:
            while True:
                # 0) 界面交互钩子：停止优先于暂停，暂停期间挂起等待
                if should_stop is not None and should_stop():
                    stop_reason = "界面停止"
                    LOGGER.info("收到停止请求，结束处理")
                    break
                if should_pause is not None:
                    paused_logged = False
                    while should_pause():
                        if should_stop is not None and should_stop():
                            break
                        if not paused_logged:
                            LOGGER.info("处理已暂停，等待界面继续")
                            paused_logged = True
                        time.sleep(0.05)
                    if should_stop is not None and should_stop():
                        stop_reason = "界面停止"
                        LOGGER.info("收到停止请求，结束处理")
                        break
                    if paused_logged:
                        LOGGER.info("处理已继续")

                frame = reader.read()


                if frame is None:


                    break

                frame_index += 1
                time_sec = frame_index / source_fps
                height, width = frame.shape[:2]

                # 界面回调需要未被标注污染的原始帧，故在绘制前留一份副本
                raw_frame = frame.copy() if on_frame is not None else frame

                # 1) 检测 + ByteTrack 跟踪（裁剪推理模式下只在外接矩形内推理，坐标已映射回原图）
                detections = self._track_frame(frame, width, height)

                # 2) ROI 归属判定（用于框颜色与 IN 标记）
                inside_flags = [
                    self.roi_manager.match_region(det.xyxy, width, height) is not None
                    for det in detections
                ]

                # 3) 跨帧去重计数
                count_events = self.counter.update(
                    frame_index, time_sec, detections, self.roi_manager, width, height
                )

                # 3.5) 热力图累计（只统计中心点落在 ROI 内的目标中心点落点）
                if self.heatmap is not None:
                    self.heatmap.accumulate(detections, width, height, self.roi_manager)
                    reference_frame = frame.copy()

                # 3.6) 拥挤度指标：流量率 / 占用率 / 速度 / 停留时长 → 拥堵指数与等级
                traffic_state: Optional[TrafficState] = None
                if self.state_analyzer is not None:
                    try:
                        traffic_state = self.state_analyzer.update(
                            frame_index=frame_index,
                            time_sec=time_sec,
                            detections=detections,
                            roi_manager=self.roi_manager,
                            counter=self.counter,
                            frame_width=width,
                            frame_height=height,
                            count_events=count_events,
                        )
                        self._log_traffic_state(traffic_state)
                    except Exception:  # 拥挤度异常不应中断主流程
                        LOGGER.warning("计算拥挤度指标失败", exc_info=True)

                # 4) 告警（拥挤等级持续告警优先，旧阈值告警受开关控制）
                alert_events = self.alert_manager.check(
                    frame_index, time_sec, self.counter.current, self.counter.cumulative,
                    traffic_state,
                )

                # 5) 结果落盘（事件 + 逐帧统计）
                for event in count_events:
                    exporter.log_count_event(event)
                for alert in alert_events:
                    exporter.log_alert(alert)
                exporter.log_frame(frame_index, time_sec, self.counter.cumulative,
                                   self.counter.current, len(self.alert_manager.active))

                # 6) 实时帧率（指数平滑，读数更稳）
                now = time.perf_counter()
                instant_fps = 1.0 / max(now - last_time, 1e-6)
                last_time = now
                current_fps = instant_fps if current_fps == 0 else current_fps * 0.9 + instant_fps * 0.1

                # 6.5) 时段报表聚合（按配置的时间分桶粒度累计）
                if self.reporter is not None:
                    self.reporter.update(frame_index, time_sec, self.counter.cumulative,
                                         self.counter.current, current_fps)

                # 7) 画面标注
                annotated = self.visualizer.draw(
                    frame, detections, self.roi_manager, self.counter,
                    self.alert_manager, frame_index, current_fps, inside_flags,
                )

                # 8) 关键帧截图：告警与计数逐事件各存一张，保证表格每一行都能回溯到图
                alert_shots: List[str] = []
                count_shots: List[str] = []
                for index, alert in enumerate(alert_events):
                    shot = exporter.save_screenshot(
                        annotated, frame_index, f"alert_{alert.alert_type}_{index + 1}")
                    alert_shots.append(shot or "")
                for event in count_events:
                    shot = exporter.save_screenshot(
                        annotated, frame_index,
                        f"count_{event.cls_name}_t{event.track_id}")
                    count_shots.append(shot or "")
                screenshot_path = next(
                    (item for item in alert_shots + count_shots if item), None)

                # 9) 录制标注视频
                exporter.write_video(annotated, source_fps)

                # 10) 实时预览
                if self.cfg.output.show:
                    cv2.imshow(WINDOW_NAME, annotated)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        stop_reason = "用户手动退出"
                        LOGGER.info("用户按 q / Esc 退出预览")
                        break

                # 11) 界面回调：把本帧状态推给图形界面（命令行模式不会执行）
                if on_frame is not None:
                    keep_running = on_frame({
                        "frame_index": frame_index,
                        "time_sec": time_sec,
                        "original": raw_frame,
                        "annotated": annotated,
                        "count_events": count_events,
                        "alert_events": alert_events,
                        "count_shots": count_shots,
                        "alert_shots": alert_shots,
                        "current": dict(self.counter.current),
                        "cumulative": dict(self.counter.cumulative),
                        "total_count": self.counter.total_count,
                        "total_current": self.counter.total_current,
                        "fps": current_fps,
                        "elapsed": time.perf_counter() - start_time,
                        "screenshot": screenshot_path,
                        "traffic_state": traffic_state.to_dict() if traffic_state else None,
                        "roi": self.roi_info(width, height),
                    })
                    if keep_running is False:
                        stop_reason = "界面停止"
                        break

                # 12) 帧数限制（快速验证用）
                if self.cfg.max_frames and frame_index >= self.cfg.max_frames:
                    stop_reason = f"达到最大处理帧数 {self.cfg.max_frames}"
                    break

                if frame_index % 100 == 0:
                    LOGGER.info("已处理 %d 帧 | 累计计数 %d | 当前在区 %d | FPS %.1f",
                                frame_index, self.counter.total_count,
                                self.counter.total_current, current_fps)

        except KeyboardInterrupt:
            stop_reason = "用户中断"
            LOGGER.warning("收到中断信号，提前结束处理")
        finally:
            if reader is not None:

                reader.stop()

            capture.release()
            if self.cfg.output.show:
                cv2.destroyAllWindows()

        elapsed = max(time.perf_counter() - start_time, 1e-6)
        avg_fps = frame_index / elapsed

        summary: Dict[str, Any] = {
            "task": "YOLOv8 人流/车流监控统计",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source": {
                "name": source_name,
                "path": str(opencv_source),
                "type": "camera" if isinstance(opencv_source, int) else "video",
                "fps": round(source_fps, 3),
                "width": source_width,
                "height": source_height,
                "total_frames": total_frames,
            },
            "config": self._config_snapshot(),
            "roi_regions": self.roi_manager.describe(),
            "roi": self.roi_info(source_width, source_height),
            "runtime": {
                "frames_processed": frame_index,
                "elapsed_sec": round(elapsed, 3),
                "avg_fps": round(avg_fps, 2),
                "stop_reason": stop_reason,
                "max_frames_limit": self.cfg.max_frames,
            },
            "counter": self.counter.summary(),
            "alert": self.alert_manager.summary(),
        }

        # 方案1：热力图与时段报表（在写 summary.json 之前生成，便于把报表摘要并入汇总）
        heatmap_info: Dict[str, Any] = {"enabled": False}
        report_info: Dict[str, Any] = {"enabled": False}

        if self.heatmap is not None:
            heatmap_info = self.heatmap.save(
                reference_frame,
                exporter.run_dir / self.cfg.heatmap.png_name,
                exporter.run_dir / self.cfg.heatmap.matrix_name,
            )
        else:
            heatmap_info = {"enabled": False, "reason": "配置中已关闭 heatmap.enabled"}

        if self.reporter is not None:
            report_path = exporter.run_dir / self.reporter.filename
            self.reporter.save(report_path)
            report_info = self.reporter.summary(report_path)
        else:
            report_info = {"enabled": False, "reason": "配置中已关闭 report.enabled"}

        summary["heatmap"] = heatmap_info
        summary["report"] = report_info

        # 拥堵判定汇总（分区判据 R_v / R_s / k，流量仅作吞吐量参考）
        self._close_state_csv()
        diagram_path: Optional[str] = None
        if self.state_analyzer is not None:
            state_info = self.state_analyzer.summary()
            state_info["csv_path"] = str(self.traffic_state_csv) if self.traffic_state_csv else None
            # 塞车基本图 q = k·v：左 k-v 分区图，右 q-k 曲线（标出通行能力峰值与右支下降区）
            diagram_path = save_traffic_diagram(
                self.state_analyzer.diagram_points,
                exporter.run_dir / self.cfg.traffic_state.diagram_name,
                self.cfg.traffic_state,
                float(state_info.get("v0_final") or 0.0),
            )
            state_info["diagram_path"] = diagram_path
            summary["traffic_state"] = state_info
        else:
            summary["traffic_state"] = {"enabled": False,
                                        "reason": "配置中已关闭 traffic_state.enabled"}

        outputs = exporter.finalize(summary)
        outputs["traffic_state_csv"] = str(self.traffic_state_csv) if self.traffic_state_csv else None
        outputs["traffic_diagram_png"] = diagram_path
        summary["outputs"] = outputs
        exporter.update_summary({"outputs": outputs})
        self._print_report(summary)
        return summary

    # ------------------------------------------------------------------ #
    # 辅助
    # ------------------------------------------------------------------ #
    def _open_state_csv(self, run_dir: Path) -> None:
        """创建逐帧拥挤度指标 CSV 并写表头。"""
        if self.state_analyzer is None:
            return
        try:
            self.traffic_state_csv = Path(run_dir) / self.cfg.traffic_state.csv_name
            self._state_file = open(self.traffic_state_csv, "w", newline="", encoding="utf-8-sig")
            self._state_writer = csv.writer(self._state_file)
            self._state_writer.writerow(list(TRAFFIC_STATE_FIELDS))
            LOGGER.info("拥挤度指标将写入: %s", self.traffic_state_csv)
        except OSError:
            LOGGER.warning("创建拥挤度指标 CSV 失败", exc_info=True)
            self._state_file = None
            self._state_writer = None

    def _log_traffic_state(self, state: TrafficState) -> None:
        """写一行逐帧拥挤度指标。"""
        if self._state_writer is None:
            return
        row = state.to_row()
        self._state_writer.writerow([row.get(field, "") for field in TRAFFIC_STATE_FIELDS])

    def _close_state_csv(self) -> None:
        if self._state_file is not None:
            try:
                self._state_file.close()
            except OSError:
                LOGGER.debug("关闭拥挤度指标 CSV 失败", exc_info=True)
            self._state_file = None
            self._state_writer = None

    def _config_snapshot(self) -> Dict[str, Any]:
        """导出配置快照，便于复现实验。"""
        return {
            "model": asdict(self.cfg.model),
            "tracker": asdict(self.cfg.tracker),
            "roi": {
                "enabled": self.cfg.roi.enabled,
                "draw": self.cfg.roi.draw,
                "crop_infer": self.cfg.roi.crop_infer,
                "regions": [asdict(region) for region in self.cfg.roi.regions],
            },
            "alert": asdict(self.cfg.alert),
            "output": asdict(self.cfg.output),
            "heatmap": asdict(self.cfg.heatmap),
            "report": asdict(self.cfg.report),
            "traffic_state": asdict(self.cfg.traffic_state),
        }

    def _print_report(self, summary: Dict[str, Any]) -> None:
        """在终端打印中文汇总报告。"""
        counter = summary.get("counter", {})
        runtime = summary.get("runtime", {})
        outputs = summary.get("outputs", {})

        lines = [
            "",
            "=" * 62,
            "统计完成",
            "=" * 62,
            f"处理帧数 : {runtime.get('frames_processed', 0)}",
            f"耗时     : {runtime.get('elapsed_sec', 0)} 秒（平均 {runtime.get('avg_fps', 0)} FPS）",
            f"结束原因 : {runtime.get('stop_reason', '-')}",
            f"累计进入 : {counter.get('total_count', 0)} 个目标",
            "-" * 62,
            "各类别累计计数（去重后）:",
        ]
        for cls_name, count in (counter.get("count_by_class") or {}).items():
            lines.append(f"  {CLASS_NAME_CN.get(cls_name, cls_name):<6}: {count}")

        count_by_roi = counter.get("count_by_roi") or {}
        if count_by_roi:
            lines.append("分区域统计:")
            for roi_name, counts in count_by_roi.items():
                total = sum(counts.values())
                detail = "，".join(f"{CLASS_NAME_CN.get(k, k)} {v}" for k, v in counts.items() if v)
                lines.append(f"  {roi_name}: 合计 {total}" + (f"（{detail}）" if detail else ""))

        alert_info = summary.get("alert", {})
        lines.append("-" * 62)
        lines.append(f"告警次数 : {alert_info.get('alert_count', 0)}")
        for alert_type, count in (alert_info.get("alert_by_type") or {}).items():
            lines.append(f"  {alert_type}: {count}")

        # 热力图摘要
        heatmap_info = summary.get("heatmap", {})
        if heatmap_info.get("enabled"):
            peak_cell = heatmap_info.get("peak_cell")
            lines.append("-" * 62)
            lines.append(
                f"热力图   : {heatmap_info.get('grid_rows')}x{heatmap_info.get('grid_cols')} 网格，"
                f"计入中心点 {heatmap_info.get('points_in_roi', 0)} 个"
                f"（行人 {heatmap_info.get('points_person', 0)} / "
                f"车辆 {heatmap_info.get('points_vehicle', 0)}）"
            )
            lines.append(
                f"  峰值网格 : 第 {peak_cell[0]} 行第 {peak_cell[1]} 列，"
                f"累计 {heatmap_info.get('peak_cell_value', 0)} 次"
                if peak_cell else "  峰值网格 : 无数据"
            )
            lines.append(f"  ROI 外跳过: {heatmap_info.get('points_outside_roi', 0)} 个目标")

        # 时段报表摘要
        report_info = summary.get("report", {})
        if report_info.get("enabled"):
            lines.append("-" * 62)
            lines.append(
                f"时段报表 : 按 {report_info.get('granularity')} 聚合，共 "
                f"{report_info.get('bucket_count', 0)} 个时段"
            )
            for bucket in (report_info.get("buckets") or [])[:6]:
                lines.append(
                    f"  {bucket.get('period')}: 行人 {bucket.get('person')}，车辆 "
                    f"{bucket.get('vehicle')}，总数 {bucket.get('total')}，"
                    f"峰值 {bucket.get('peak_person')}/{bucket.get('peak_vehicle')}，"
                    f"帧率 {bucket.get('avg_fps')}"
                )

        # 拥堵判定摘要（速度-密度分区判据）
        state_info = summary.get("traffic_state", {})
        if state_info.get("enabled"):
            thresholds = state_info.get("thresholds") or {}
            lines.append("-" * 62)
            lines.append(
                "拥堵判定 : 分区判据 速度比 R_v / 停驶比例 R_s / 空间密度 k"
                f"（阈值 R_v {thresholds.get('speed_ratio_free_min')}/"
                f"{thresholds.get('speed_ratio_light_min')}/"
                f"{thresholds.get('speed_ratio_moderate_min')}，"
                f"R_s>{thresholds.get('stop_ratio_severe')}，"
                f"k>{thresholds.get('jam_occupancy')}）"
            )
            lines.append(
                f"  自由流速度 : v0 {state_info.get('v0_final')} px/s"
                f"（来源 {state_info.get('v0_source')}，"
                f"模式 {state_info.get('v0_mode')} / {state_info.get('v0_percentile')} 分位）"
            )
            lines.append(
                f"  判定窗口 : {state_info.get('judge_window_sec')} 秒"
                "（R_v / R_s / k 取窗口均值后分级，避免单帧抖动）"
            )
            lines.append(
                f"  判据统计 : R_v 均值 {state_info.get('r_speed_avg')}"
                f"（最小 {state_info.get('r_speed_min')}），"
                f"R_s 均值 {state_info.get('r_stop_avg')}（最大 {state_info.get('r_stop_max')}），"
                f"k 均值 {state_info.get('k_avg')}（最大 {state_info.get('k_max')}）"
            )
            lines.append(
                f"  派生指标 : TTI 均值 {state_info.get('tti_avg')}（峰值 {state_info.get('tti_peak')}），"
                f"排队长度峰值 {state_info.get('queue_len_peak')} 辆，"
                f"等级切换 {state_info.get('level_changes')} 次"
            )
            lines.append(
                f"  吞吐量参考 : 峰值 {state_info.get('flow_peak_per_min')} 个/分钟"
                f"（第 {round(float(state_info.get('flow_peak_time_sec') or 0), 1)} 秒；"
                f"行人 {state_info.get('flow_peak_person_per_min')} / "
                f"车辆 {state_info.get('flow_peak_vehicle_per_min')}）"
                " · 不参与拥堵判定"
            )
            level_names = state_info.get("level_names") or {}
            level_seconds = state_info.get("level_seconds") or {}
            level_ratio = state_info.get("level_ratio") or {}
            for key, name in level_names.items():
                lines.append(
                    f"  {name}: {level_seconds.get(key, 0)} 秒"
                    f"（占比 {round(float(level_ratio.get(key, 0)) * 100, 1)}%）"
                )

        lines.append("-" * 62)
        lines.append("结果文件:")
        lines.append(f"  输出目录   : {outputs.get('run_dir')}")
        lines.append(f"  事件明细   : {outputs.get('events_csv')}")
        lines.append(f"  逐帧统计   : {outputs.get('frame_stats_csv')}")
        lines.append(f"  汇总 JSON  : {outputs.get('summary_json')}")
        if outputs.get("video"):
            lines.append(f"  标注视频   : {outputs.get('video')}")
        if heatmap_info.get("heatmap_png"):
            lines.append(f"  热力图     : {heatmap_info.get('heatmap_png')}")
        if heatmap_info.get("heatmap_matrix_csv"):
            lines.append(f"  热力矩阵   : {heatmap_info.get('heatmap_matrix_csv')}")
        if report_info.get("csv"):
            lines.append(f"  时段报表   : {report_info.get('csv')}")
        if outputs.get("traffic_state_csv"):
            lines.append(f"  判据指标   : {outputs.get('traffic_state_csv')}")
        if outputs.get("traffic_diagram_png"):
            lines.append(f"  塞车基本图 : {outputs.get('traffic_diagram_png')}")
        lines.append(f"  关键帧截图 : {len(outputs.get('screenshots') or [])} 张")
        lines.append("=" * 62)

        report = "\n".join(lines)
        print(report)
        LOGGER.info("统计完成，汇总已输出")
