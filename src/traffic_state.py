"""道路拥堵判定模块（交通工程「速度-密度分区」判据）。

一、为什么不再用流量判拥堵
--------------------------
交通流三参数满足基本图关系 q = k · v（流量 = 密度 × 速度）。密度 k 从零增大时速度 v
单调下降，流量 q 却先升后降：未达通行能力前 q 随 k 上升，越过临界密度（通行能力 q_max）
之后，道路越来越堵，q 反而持续下降，堵死时趋近于 0。于是「流量低」既可能是路空，也可能是
路死，用流量率判拥堵会在最堵的时刻给出最"畅通"的读数——这正是原方案的核心缺陷。
因此本模块把流量降级为「吞吐量参考」，不再参与任何判定。

二、判定规则（按优先级顺序逐条判断，禁止加权求和）
--------------------------------------------------
主判据   速度比   R_v = v / v0
修正判据 停驶比例 R_s = ROI 内速度低于 stop_speed_ratio · v0 的目标数 ÷ ROI 在区目标数
约束判据 空间密度 k   = ROI 内目标边界框面积之和 ÷ ROI 多边形面积（0~1）

1) R_v < speed_ratio_moderate_min(0.3) 或 R_s > stop_ratio_severe(0.5) → 严重拥堵 severe
2) k > jam_occupancy(0.6)                                             → 中度拥挤 moderate
   （已判 severe 则维持 severe）
3) speed_ratio_moderate_min ≤ R_v < speed_ratio_light_min(0.5)        → 中度拥挤 moderate
4) speed_ratio_light_min ≤ R_v < speed_ratio_free_min(0.7)            → 轻度缓行 light
5) R_v ≥ speed_ratio_free_min(0.7)                                    → 畅通 free

三条判据各管一类场景：R_v 抓整体降速，R_s 抓"彻底停住的车占了多数"（速度接近 0 时
均值的区分度差，用停驶比例补齐），k 抓"框叠框的空间压死"（低速目标也许都在缓慢蠕动，
但密度已经超过阻塞密度）。分级顺序保证「只要有任一条硬指标突破，就不会被平均速度洗白」。

三、自由流参考速度 v0
----------------------
v0 默认自适应：取滑动窗口（flow_window_sec）内所有速度样本的 v0_percentile 分位（默认 95）。
样本不足或 v0_mode=fixed 时用配置值兜底，并强制不低于 v0_min_px_s，避免除零。

四、派生指标
------------
TTI（Travel Time Index，旅行时间指数）= 1 / R_v，表示当前通过这段路所需时间是自由流的几倍。
queue_len（排队长度）：沿主行驶方向（对 ROI 内轨迹的首末位移做方向加权聚类取主方向，
方向不一致时退化为画面纵向）统计连续低速车辆的最大队列长度。

五、产物
--------
- traffic_state.csv：逐帧判据指标（pipeline 逐帧写入）
- traffic_diagram.png：塞车基本图（左 k-v 分区图，右 q-k 基本图，由 save_traffic_diagram 绘制）
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import TrafficStateConfig

LOGGER = logging.getLogger("traffic.state")

# ---------------------------------------------------------------------- #
# 拥堵等级常量
# ---------------------------------------------------------------------- #
LEVEL_FREE = "free"
LEVEL_LIGHT = "light"
LEVEL_MODERATE = "moderate"
LEVEL_SEVERE = "severe"

LEVEL_ORDER: Dict[str, int] = {
    LEVEL_FREE: 0,
    LEVEL_LIGHT: 1,
    LEVEL_MODERATE: 2,
    LEVEL_SEVERE: 3,
}

LEVEL_CN: Dict[str, str] = {
    LEVEL_FREE: "畅通",
    LEVEL_LIGHT: "轻度缓行",
    LEVEL_MODERATE: "中度拥挤",
    LEVEL_SEVERE: "严重拥堵",
}

# 可视化配色：BGR（OpenCV）与 HEX（tkinter）各一套
LEVEL_COLOR_BGR: Dict[str, Tuple[int, int, int]] = {
    LEVEL_FREE: (70, 180, 60),
    LEVEL_LIGHT: (40, 205, 240),
    LEVEL_MODERATE: (30, 140, 250),
    LEVEL_SEVERE: (50, 50, 220),
}

LEVEL_COLOR_HEX: Dict[str, str] = {
    LEVEL_FREE: "#1a8f4c",
    LEVEL_LIGHT: "#b8860b",
    LEVEL_MODERATE: "#d97316",
    LEVEL_SEVERE: "#c0392b",
}

#: 逐帧写出的 traffic_state.csv 表头（顺序即列顺序）
TRAFFIC_STATE_FIELDS: Tuple[str, ...] = (
    "time_sec",
    "frame_index",
    "k_norm",
    "v_px_s",
    "v0_px_s",
    "r_speed",
    "r_stop",
    "flow_person_per_min",
    "flow_vehicle_per_min",
    "flow_total_per_min",
    "tti",
    "queue_len",
    "active_tracks",
    "level",
)


def level_rank(level: str) -> int:
    """把等级名换算成可比较的序号（未知等级按畅通处理）。"""
    return LEVEL_ORDER.get(str(level or ""), 0)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def classify_zone(r_speed: float, r_stop: float, k_norm: float,
                  cfg: TrafficStateConfig) -> str:
    """按「速度-密度分区」判据给出拥堵等级（严格按优先级，不做加权）。

    Args:
        r_speed: 速度比 R_v = v / v0
        r_stop:  停驶比例 R_s = 低速目标数 / 在区目标数
        k_norm:  空间密度 k = ROI 内目标框面积和 / ROI 面积（0~1）
        cfg:     拥堵判定配置

    Returns:
        free / light / moderate / severe
    """
    rv = _clamp01(r_speed)
    rs = max(0.0, float(r_stop))
    k = _clamp01(k_norm)

    # 1) 主判据 / 修正判据直接触发严重拥堵
    if rv < float(cfg.speed_ratio_moderate_min) or rs > float(cfg.stop_ratio_severe):
        return LEVEL_SEVERE
    # 2) 空间密度超过阻塞密度，至少中度
    if k > float(cfg.jam_occupancy):
        return LEVEL_MODERATE
    # 3) 速度比落在中度区间
    if rv < float(cfg.speed_ratio_light_min):
        return LEVEL_MODERATE
    # 4) 轻度缓行区间
    if rv < float(cfg.speed_ratio_free_min):
        return LEVEL_LIGHT
    # 5) 其余为畅通
    return LEVEL_FREE


# ---------------------------------------------------------------------- #
# 单帧指标快照
# ---------------------------------------------------------------------- #
@dataclass
class TrafficState:
    """某一帧的拥堵判据快照（字段顺序与 TRAFFIC_STATE_FIELDS 对齐）。"""

    frame_index: int = 0
    time_sec: float = 0.0
    k_norm: float = 0.0
    v_px_s: float = 0.0
    v0_px_s: float = 0.0
    r_speed: float = 1.0
    r_stop: float = 0.0
    flow_person_per_min: float = 0.0
    flow_vehicle_per_min: float = 0.0
    flow_total_per_min: float = 0.0
    tti: float = 1.0
    queue_len: int = 0
    active_tracks: int = 0
    level: str = LEVEL_FREE
    # 中间量（便于调试与展示，不写入 CSV）
    v0_source: str = "none"
    stop_count: int = 0
    stop_speed_px_s: float = 0.0
    dwell_sec: float = 0.0
    queue_direction_deg: float = 0.0
    queue_direction_ok: bool = False

    @property
    def level_cn(self) -> str:
        return LEVEL_CN.get(self.level, self.level)

    @property
    def color_bgr(self) -> Tuple[int, int, int]:
        return LEVEL_COLOR_BGR.get(self.level, (200, 200, 200))

    @property
    def color_hex(self) -> str:
        return LEVEL_COLOR_HEX.get(self.level, "#1f2430")

    @property
    def occupancy(self) -> float:
        """兼容旧字段名：空间占用率即空间密度 k。"""
        return self.k_norm

    @property
    def speed_px_s(self) -> float:
        """兼容旧字段名：ROI 内平均速度即判据用到的 v。"""
        return self.v_px_s

    def to_row(self) -> Dict[str, Any]:
        """traffic_state.csv 的一行。"""
        return {
            "time_sec": round(self.time_sec, 3),
            "frame_index": int(self.frame_index),
            "k_norm": round(self.k_norm, 5),
            "v_px_s": round(self.v_px_s, 3),
            "v0_px_s": round(self.v0_px_s, 3),
            "r_speed": round(self.r_speed, 4),
            "r_stop": round(self.r_stop, 4),
            "flow_person_per_min": round(self.flow_person_per_min, 3),
            "flow_vehicle_per_min": round(self.flow_vehicle_per_min, 3),
            "flow_total_per_min": round(self.flow_total_per_min, 3),
            "tti": round(self.tti, 3),
            "queue_len": int(self.queue_len),
            "active_tracks": int(self.active_tracks),
            "level": self.level,
        }

    def to_dict(self) -> Dict[str, Any]:
        """注入 pipeline payload 与 GUI 的字典形态。"""
        data = self.to_row()
        data.update(
            {
                "level_cn": self.level_cn,
                "v0_source": self.v0_source,
                "stop_count": int(self.stop_count),
                "stop_speed_px_s": round(self.stop_speed_px_s, 3),
                "dwell_sec": round(self.dwell_sec, 3),
                "queue_direction_deg": round(self.queue_direction_deg, 1),
                "queue_direction_ok": bool(self.queue_direction_ok),
                "occupancy": round(self.k_norm, 5),
                "speed_px_s": round(self.v_px_s, 3),
            }
        )
        return data


# ---------------------------------------------------------------------- #
# 分析器
# ---------------------------------------------------------------------- #
class TrafficStateAnalyzer:
    """逐帧计算 R_v / R_s / k 并按分区判据分级，附带 TTI 与排队长度。"""

    #: 轨迹连续缺失超过该帧数即从「当前在区」剔除（参与速度/停留统计）
    ACTIVE_TOLERANCE_FRAMES = 5
    #: 速度样本上限，防止长时间视频把内存撑大
    MAX_SPEED_SAMPLES = 20000
    #: 估计 v0 所需的最少速度样本数（不足时退回窗口最大值兜底）
    MIN_SPEED_SAMPLES = 10
    #: 计算主行驶方向时，轨迹首末位移需超过该像素才计入（抗抖动）
    MIN_HEADING_DISP_PX = 2.0
    #: 方向一致度下限（加权平均向量的模长），低于该值视为方向杂乱，退化用画面纵向
    MIN_DIRECTION_COHERENCE = 0.35
    #: 基本图散点保存上限
    MAX_DIAGRAM_POINTS = 20000
    #: TTI 上限，避免 R_v 极小时出现无穷大
    TTI_CAP = 99.0

    def __init__(self, cfg: Optional[TrafficStateConfig] = None) -> None:
        self.cfg = cfg or TrafficStateConfig()
        self.window_sec = max(float(self.cfg.flow_window_sec), 1.0)
        #: 判定窗口（秒）：交通工程的分区判据基于检测周期内的均值，而非单帧瞬时值
        self.judge_window_sec = max(float(getattr(self.cfg, "judge_window_sec", 0.0)), 0.0)
        self.reset()

    # -- 状态 ---------------------------------------------------------- #
    def reset(self) -> None:
        """清空所有统计量（重复运行/热启动时调用）。"""
        # 滑动窗口内的进入事件：(time_sec, is_person)
        self._entries: Deque[Tuple[float, bool]] = deque()
        # 滑动窗口内的速度样本：(time_sec, speed_px_s)
        self._speed_samples: Deque[Tuple[float, float]] = deque(maxlen=self.MAX_SPEED_SAMPLES)
        # 判定窗口内的判据输入：(time_sec, v, r_stop, k)
        self._judge_samples: Deque[Tuple[float, float, float, float]] = deque(maxlen=4096)

        self._prev_time: Optional[float] = None
        self._prev_level = LEVEL_FREE
        self._level_seconds: Dict[str, float] = {key: 0.0 for key in LEVEL_ORDER}
        self._total_seconds = 0.0
        self._level_changes: List[Dict[str, Any]] = []

        self._flow_peak = 0.0
        self._flow_peak_time = 0.0
        self._flow_peak_person = 0.0
        self._flow_peak_vehicle = 0.0

        # 判据指标累计
        self._r_speed_sum = 0.0
        self._r_speed_min: Optional[float] = None
        self._r_stop_sum = 0.0
        self._r_stop_max = 0.0
        self._k_sum = 0.0
        self._k_max = 0.0
        self._tti_sum = 0.0
        self._tti_peak = 0.0
        self._queue_peak = 0
        self._v_sum = 0.0
        self._v_count = 0
        self._dwell_sum = 0.0
        self._dwell_count = 0
        self._frames = 0

        self._v0_cache = 0.0
        self._v0_source = "none"
        self._last_state: Optional[TrafficState] = None
        # 塞车基本图散点：(k, v, q, level)
        self._diagram_points: Deque[Tuple[float, float, float, str]] = deque(
            maxlen=self.MAX_DIAGRAM_POINTS
        )

    # -- 主入口 -------------------------------------------------------- #
    def update(
        self,
        frame_index: int,
        time_sec: float,
        detections: Sequence[Any],
        roi_manager: Any,
        counter: Any,
        frame_width: int,
        frame_height: int,
        count_events: Optional[Sequence[Any]] = None,
    ) -> TrafficState:
        """计算当前帧的拥堵判据指标并分级。

        Args:
            frame_index: 帧序号
            time_sec: 该帧时间戳（秒）
            detections: 当前帧检测结果，用于计算空间密度 k
            roi_manager: ROI 管理器，提供多边形面积与命中判断
            counter: 轨迹计数器，提供 ROI 内在区目标的速度/停留/方向
            frame_width / frame_height: 画面尺寸（ROI 归一化坐标还原用）
            count_events: 本帧新进入 ROI 的目标（仅用于吞吐量统计）
        """
        time_sec = float(time_sec)
        self._register_entries(time_sec, count_events)
        flow_person, flow_vehicle = self._flow_rates(time_sec)

        # 约束判据：空间密度 k（= ROI 内目标框面积和 / ROI 面积）
        k_norm = self._density(detections, roi_manager, frame_width, frame_height)

        tracks = self._active_tracks(counter, frame_index)
        active_tracks = len(tracks)
        valid_tracks, speed, dwell = self._speed_and_dwell(tracks, time_sec)
        valid_count = len(valid_tracks)

        # 自由流参考速度 v0 与低速阈值
        v0, v0_source = self._resolve_v0(time_sec)
        stop_speed = float(self.cfg.stop_speed_ratio) * v0 if v0 > 1e-6 else 0.0

        # 修正判据：停驶比例 R_s = 低速目标数 / 速度样本有效的在区目标数
        if valid_count > 0 and stop_speed > 1e-6:
            stop_count = sum(
                1 for track in valid_tracks
                if float(track.get("speed_px_s") or 0.0) < stop_speed
            )
            r_stop_raw = stop_count / valid_count
        else:
            stop_count = 0
            r_stop_raw = 0.0

        # 判定窗口平滑：对 v / R_s / k 取窗口均值后再分级，避免单帧抖动
        speed, r_stop, k_norm, judge_n = self._judge_values(
            time_sec, speed, r_stop_raw, k_norm, valid_count
        )

        # 主判据：速度比 R_v = v / v0
        if judge_n <= 0 or v0 <= 1e-6:
            r_speed = 1.0        # 无有效速度样本或参考速度未知 → 视为自由流
        else:
            r_speed = _clamp01(speed / v0)

        # 派生指标：TTI 与排队长度
        if active_tracks <= 0:
            tti = 1.0
        elif r_speed <= 1e-6:
            tti = self.TTI_CAP
        else:
            tti = min(1.0 / r_speed, self.TTI_CAP)
        queue_len, queue_deg, queue_ok = self._queue_stats(valid_tracks, stop_speed)

        level = classify_zone(r_speed, r_stop, k_norm, self.cfg)
        if active_tracks <= 0 and k_norm <= 1e-9:
            # ROI 内空无一物：没有车流就谈不上拥堵
            level = LEVEL_FREE
            r_speed, r_stop, tti, queue_len = 1.0, 0.0, 1.0, 0

        state = TrafficState(
            frame_index=int(frame_index),
            time_sec=time_sec,
            k_norm=k_norm,
            v_px_s=speed,
            v0_px_s=v0,
            r_speed=r_speed,
            r_stop=r_stop,
            flow_person_per_min=flow_person,
            flow_vehicle_per_min=flow_vehicle,
            flow_total_per_min=flow_person + flow_vehicle,
            tti=tti,
            queue_len=int(queue_len),
            active_tracks=active_tracks,
            level=level,
            v0_source=v0_source,
            stop_count=int(stop_count),
            stop_speed_px_s=stop_speed,
            dwell_sec=dwell,
            queue_direction_deg=queue_deg,
            queue_direction_ok=queue_ok,
        )
        self._accumulate(state)
        self._last_state = state
        return state

    # -- 吞吐量参考（不参与判定） --------------------------------------- #
    def _register_entries(self, time_sec: float, count_events: Optional[Sequence[Any]]) -> None:
        """把本帧新进入 ROI 的目标登记进滑动窗口。"""
        for event in count_events or []:
            cls_name = str(getattr(event, "cls_name", "") or "")
            self._entries.append((time_sec, cls_name == "person"))
        if len(self._entries) > 100000:      # 极端情况下的兜底截断
            while len(self._entries) > 20000:
                self._entries.popleft()

    def _flow_rates(self, time_sec: float) -> Tuple[float, float]:
        """窗口内新进入数 ÷ 窗口秒数，换算成每分钟（仅作吞吐量参考）。"""
        cutoff = time_sec - self.window_sec
        while self._entries and self._entries[0][0] < cutoff:
            self._entries.popleft()
        person = sum(1 for _t, is_person in self._entries if is_person)
        vehicle = len(self._entries) - person
        scale = 60.0 / self.window_sec
        return person * scale, vehicle * scale

    # -- 约束判据：空间密度 k ------------------------------------------- #
    def _density(self, detections: Sequence[Any], roi_manager: Any,
                 frame_width: int, frame_height: int) -> float:
        """ROI 内目标边界框面积之和 ÷ ROI 多边形面积（0~1）。"""
        roi_area = 0.0
        try:
            for region in getattr(roi_manager, "regions", []) or []:
                points = region.resolve_points(frame_width, frame_height)
                if points is not None and len(points) >= 3:
                    roi_area += abs(cv2.contourArea(np.asarray(points, dtype=np.float32)))
        except Exception:  # ROI 未就绪时不影响主流程
            LOGGER.warning("计算 ROI 面积失败", exc_info=True)
            return 0.0
        if roi_area <= 1e-6:
            return 0.0

        inside_area = 0.0
        for det in detections or []:
            try:
                if roi_manager.match_region(det.xyxy, frame_width, frame_height) is None:
                    continue
                x1, y1, x2, y2 = (float(v) for v in det.xyxy)
                inside_area += max(0.0, x2 - x1) * max(0.0, y2 - y1)
            except Exception:
                LOGGER.debug("累加检测框面积失败", exc_info=True)
                continue
        return _clamp01(inside_area / roi_area)

    # -- 速度 / 停留时长 ----------------------------------------------- #
    def _active_tracks(self, counter: Any, frame_index: int) -> List[Dict[str, Any]]:
        try:
            return list(counter.active_roi_tracks(frame_index=frame_index,
                                                  tolerance=self.ACTIVE_TOLERANCE_FRAMES))
        except Exception:
            LOGGER.warning("读取 ROI 内轨迹状态失败", exc_info=True)
            return []

    def _speed_and_dwell(self, tracks: Sequence[Dict[str, Any]],
                         time_sec: float) -> Tuple[List[Dict[str, Any]], float, float]:
        """筛选速度样本有效的在区目标，并登记速度样本。

        刚进入 ROI 的目标速度估计不稳定（常为 0 或极小值），若直接计入判据会把
        正常车流误判成停驶，因此以 speed_min_duration 为门槛只采纳有效样本。

        Returns:
            (有效轨迹列表, 有效目标平均速度 px/s, 全部在区目标平均停留时长 s)
        """
        if not tracks:
            return [], 0.0, 0.0
        min_duration = float(self.cfg.speed_min_duration)
        valid: List[Dict[str, Any]] = []
        dwell_sum = 0.0
        for track in tracks:
            dwell = float(track.get("dwell_sec") or 0.0)
            speed = float(track.get("speed_px_s") or 0.0)
            dwell_sum += dwell
            # 刚进入 ROI 的目标速度估计不稳，先积累再进样本
            if dwell >= min_duration and speed > 0.0:
                valid.append(track)
                self._speed_samples.append((time_sec, speed))
        if valid:
            speed_avg = sum(float(t.get("speed_px_s") or 0.0) for t in valid) / len(valid)
        else:
            speed_avg = 0.0
        return valid, speed_avg, dwell_sum / len(tracks)

    # -- 判定窗口平滑 -------------------------------------------------- #
    def _judge_values(self, time_sec: float, speed: float, r_stop: float,
                      k_norm: float, valid_count: int
                      ) -> Tuple[float, float, float, int]:
        """对判据输入 v / R_s / k 取判定窗口内的均值。

        交通工程的分区判据以检测周期内的均值速度为准，逐帧瞬时值会因检测抖动
        在自由流与拥堵间反复跳变，故先平滑再分级。窗口内无有效样本时沿用瞬时值。

        Returns:
            (平滑速度, 平滑停驶比例, 平滑密度, 窗口内有效样本数)
        """
        if self.judge_window_sec <= 0.0:
            return speed, r_stop, k_norm, (1 if valid_count > 0 else 0)
        if valid_count > 0:
            self._judge_samples.append((float(time_sec), float(speed), float(r_stop), float(k_norm)))
        cutoff = float(time_sec) - self.judge_window_sec
        while self._judge_samples and self._judge_samples[0][0] < cutoff:
            self._judge_samples.popleft()
        if not self._judge_samples:
            return speed, r_stop, k_norm, 0
        count = len(self._judge_samples)
        return (
            sum(item[1] for item in self._judge_samples) / count,
            sum(item[2] for item in self._judge_samples) / count,
            sum(item[3] for item in self._judge_samples) / count,
            count,
        )

    # -- 自由流参考速度 v0 --------------------------------------------- #
    def _resolve_v0(self, time_sec: float) -> Tuple[float, str]:
        """自由流参考速度 v0：优先固定值，否则取窗口内速度分位；样本不足用窗口最大值兜底。"""
        cfg = self.cfg
        v0_min = max(float(cfg.v0_min_px_s), 1e-6)
        if str(cfg.v0_mode) == "fixed" and float(cfg.v0_fixed) > 0:
            self._v0_cache = max(float(cfg.v0_fixed), v0_min)
            self._v0_source = "fixed"
            return self._v0_cache, self._v0_source

        cutoff = float(time_sec) - self.window_sec
        while self._speed_samples and self._speed_samples[0][0] < cutoff:
            self._speed_samples.popleft()
        if not self._speed_samples:
            self._v0_cache = 0.0
            self._v0_source = "none"
            return 0.0, self._v0_source

        values = [speed for _t, speed in self._speed_samples]
        percentile = float(cfg.v0_percentile)
        if len(values) >= self.MIN_SPEED_SAMPLES:
            try:
                ref = float(np.percentile(np.asarray(values, dtype=np.float32), percentile))
                source = f"window_p{percentile:g}"
            except Exception:
                LOGGER.warning("计算速度分位数失败，退回窗口最大值", exc_info=True)
                ref = float(max(values))
                source = "window_max"
        else:
            # 样本不足（视频开头）：用窗口内最大速度临时顶替，避免首个目标被误判拥堵
            ref = float(max(values))
            source = "window_max_warmup"
        self._v0_cache = max(ref, v0_min)
        self._v0_source = source
        return self._v0_cache, self._v0_source

    # -- 排队长度 ------------------------------------------------------ #
    def _main_direction(self, tracks: Sequence[Dict[str, Any]]
                        ) -> Tuple[float, float, bool]:
        """对轨迹首末位移方向做加权平均，得到主行驶方向单位向量。

        方向一致度不足（车流杂乱/CV 抖动）时退化为画面纵向 (0, 1)。
        """
        sx = sy = weight = 0.0
        for track in tracks:
            heading = track.get("heading") or (0.0, 0.0)
            disp = float(track.get("heading_disp") or 0.0)
            if disp < self.MIN_HEADING_DISP_PX or len(heading) < 2:
                continue
            sx += float(heading[0]) * disp
            sy += float(heading[1]) * disp
            weight += disp
        if weight <= 1e-6:
            return 0.0, 1.0, False
        mx, my = sx / weight, sy / weight
        mag = math.hypot(mx, my)
        if mag < self.MIN_DIRECTION_COHERENCE:
            return 0.0, 1.0, False
        return mx / mag, my / mag, True

    def _queue_stats(self, tracks: Sequence[Dict[str, Any]], stop_speed: float
                     ) -> Tuple[int, float, bool]:
        """沿主行驶方向统计连续低速车辆的最大队列长度。

        Returns:
            (queue_len, 主方向角度(度), 是否成功识别主方向)
        """
        if not bool(self.cfg.queue_enabled) or stop_speed <= 1e-6:
            return 0, 0.0, False
        # 排队以机动车为主体：行人速度分布差异大，不计入
        vehicles = [t for t in tracks if str(t.get("cls_name") or "") != "person"]
        if not vehicles:
            return 0, 0.0, False
        low = [t for t in vehicles if float(t.get("speed_px_s") or 0.0) < stop_speed]
        if not low:
            return 0, 0.0, False

        ux, uy, direction_ok = self._main_direction(vehicles)
        projections: List[float] = []
        for track in low:
            center = track.get("last_center") or (0.0, 0.0)
            if len(center) < 2:
                continue
            projections.append(float(center[0]) * ux + float(center[1]) * uy)
        if not projections:
            return 0, 0.0, direction_ok
        projections.sort()

        gap = max(float(self.cfg.queue_max_gap_px), 1.0)
        best = 1
        current = 1
        for index in range(1, len(projections)):
            if projections[index] - projections[index - 1] <= gap:
                current += 1
                best = max(best, current)
            else:
                current = 1
        angle = math.degrees(math.atan2(uy, ux))
        return best, angle, direction_ok

    # -- 统计汇总 ------------------------------------------------------ #
    def _accumulate(self, state: TrafficState) -> None:
        self._frames += 1
        if self._prev_time is not None:
            delta = state.time_sec - self._prev_time
            if 0.0 < delta <= 5.0:
                self._level_seconds[self._prev_level] = (
                    self._level_seconds.get(self._prev_level, 0.0) + delta
                )
                self._total_seconds += delta
        self._prev_time = state.time_sec

        if not self._level_changes or state.level != self._prev_level:
            self._level_changes.append(
                {
                    "time_sec": round(state.time_sec, 3),
                    "frame_index": int(state.frame_index),
                    "level": state.level,
                    "level_cn": state.level_cn,
                    "r_speed": round(state.r_speed, 4),
                    "r_stop": round(state.r_stop, 4),
                    "k_norm": round(state.k_norm, 5),
                    "v_px_s": round(state.v_px_s, 3),
                }
            )
        self._prev_level = state.level

        # 吞吐量参考（不参与判定）
        if state.flow_total_per_min > self._flow_peak:
            self._flow_peak = state.flow_total_per_min
            self._flow_peak_time = state.time_sec
            self._flow_peak_person = state.flow_person_per_min
            self._flow_peak_vehicle = state.flow_vehicle_per_min

        # 判据指标累计
        self._r_speed_sum += state.r_speed
        self._r_speed_min = (state.r_speed if self._r_speed_min is None
                             else min(self._r_speed_min, state.r_speed))
        self._r_stop_sum += state.r_stop
        self._r_stop_max = max(self._r_stop_max, state.r_stop)
        self._k_sum += state.k_norm
        self._k_max = max(self._k_max, state.k_norm)
        self._tti_sum += state.tti
        self._tti_peak = max(self._tti_peak, state.tti)
        self._queue_peak = max(self._queue_peak, int(state.queue_len))
        if state.active_tracks > 0:
            self._v_sum += state.v_px_s
            self._v_count += 1
            self._dwell_sum += state.dwell_sec
            self._dwell_count += 1

        self._diagram_points.append(
            (float(state.k_norm), float(state.v_px_s), float(state.flow_total_per_min), state.level)
        )

    def summary(self) -> Dict[str, Any]:
        """供 summary.json 使用的拥堵判定统计。"""
        total = self._total_seconds
        ratio: Dict[str, float] = {}
        for key in LEVEL_ORDER:
            ratio[key] = round(self._level_seconds.get(key, 0.0) / total, 4) if total > 0 else 0.0
        frames = self._frames or 1
        cfg = self.cfg
        return {
            "enabled": bool(cfg.enabled),
            "criterion": "speed_density_zone",
            "criterion_desc": "速度比 R_v / 停驶比例 R_s / 空间密度 k 分区判据（流量仅作吞吐量参考）",
            "flow_window_sec": round(self.window_sec, 3),
            "judge_window_sec": round(self.judge_window_sec, 3),
            "judge_note": "R_v / R_s / k 取判定窗口内的均值后再分级，抑制单帧抖动",
            "flow_note": "吞吐量参考 · 不参与拥堵判定",
            "v0_mode": str(cfg.v0_mode),
            "v0_percentile": round(float(cfg.v0_percentile), 2),
            "v0_fixed": round(float(cfg.v0_fixed), 3),
            "v0_final": round(self._v0_cache, 3),
            "v0_source": self._v0_source,
            "thresholds": {
                "speed_ratio_free_min": round(float(cfg.speed_ratio_free_min), 4),
                "speed_ratio_light_min": round(float(cfg.speed_ratio_light_min), 4),
                "speed_ratio_moderate_min": round(float(cfg.speed_ratio_moderate_min), 4),
                "stop_speed_ratio": round(float(cfg.stop_speed_ratio), 4),
                "stop_ratio_severe": round(float(cfg.stop_ratio_severe), 4),
                "jam_occupancy": round(float(cfg.jam_occupancy), 4),
            },
            "frames": self._frames,
            "observed_sec": round(total, 3),
            "level_seconds": {key: round(value, 3) for key, value in self._level_seconds.items()},
            "level_ratio": ratio,
            "level_names": dict(LEVEL_CN),
            "level_changes": len(self._level_changes),
            "level_timeline": self._level_changes[-200:],
            "r_speed_avg": round(self._r_speed_sum / frames, 4),
            "r_speed_min": round(self._r_speed_min, 4) if self._r_speed_min is not None else None,
            "r_stop_avg": round(self._r_stop_sum / frames, 4),
            "r_stop_max": round(self._r_stop_max, 4),
            "k_avg": round(self._k_sum / frames, 5),
            "k_max": round(self._k_max, 5),
            "tti_avg": round(self._tti_sum / frames, 3),
            "tti_peak": round(self._tti_peak, 3),
            "queue_len_peak": int(self._queue_peak),
            "queue_enabled": bool(cfg.queue_enabled),
            "speed_avg_px_s": round(self._v_sum / self._v_count, 3) if self._v_count else 0.0,
            "dwell_avg_sec": round(self._dwell_sum / self._dwell_count, 3) if self._dwell_count else 0.0,
            "flow_peak_per_min": round(self._flow_peak, 3),
            "flow_peak_time_sec": round(self._flow_peak_time, 3),
            "flow_peak_person_per_min": round(self._flow_peak_person, 3),
            "flow_peak_vehicle_per_min": round(self._flow_peak_vehicle, 3),
        }

    # -- 便捷属性 ------------------------------------------------------ #
    @property
    def last_state(self) -> Optional[TrafficState]:
        return self._last_state

    @property
    def diagram_points(self) -> List[Tuple[float, float, float, str]]:
        """已采集的 (k, v, q, level) 散点，供塞车基本图绘制。"""
        return list(self._diagram_points)


# ---------------------------------------------------------------------- #
# 塞车基本图（q = k · v）
# ---------------------------------------------------------------------- #
_DIAGRAM_W = 1400
_DIAGRAM_H = 560
_PANEL_W = 560
_PANEL_H = 380
_DIAGRAM_BG = (250, 250, 250)
_DIAGRAM_FG = (40, 40, 40)
_DIAGRAM_GRID = (215, 215, 215)


def _draw_axes(canvas: np.ndarray, x0: int, y0: int, title: str,
               xlabel: str, ylabel: str) -> None:
    """画面板标题与外框（数据坐标映射由调用方负责）。"""
    cv2.rectangle(canvas, (x0, y0), (x0 + _PANEL_W, y0 + _PANEL_H), _DIAGRAM_FG, 1)
    cv2.putText(canvas, title, (x0, y0 - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, _DIAGRAM_FG, 1,
                cv2.LINE_AA)
    cv2.putText(canvas, xlabel, (x0 + _PANEL_W // 2 - 60, y0 + _PANEL_H + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, _DIAGRAM_FG, 1, cv2.LINE_AA)
    cv2.putText(canvas, ylabel, (x0 - 46, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                _DIAGRAM_FG, 1, cv2.LINE_AA)


def _bin_curve(points: Sequence[Tuple[float, float, float, str]], bins: int = 24
               ) -> List[Tuple[float, float]]:
    """按 k 分箱平均 q，得到平滑的 q-k 曲线（用于定位通行能力峰值）。"""
    buckets: Dict[int, List[float]] = {}
    for k, _v, q, _level in points:
        index = int(max(0.0, min(1.0, k)) * (bins - 1) + 0.5)
        buckets.setdefault(index, []).append(q)
    curve: List[Tuple[float, float]] = []
    for index in sorted(buckets):
        values = buckets[index]
        curve.append(((index + 0.5) / bins, float(sum(values)) / len(values)))
    return curve


def save_traffic_diagram(
    points: Sequence[Tuple[float, float, float, str]],
    out_path: Path,
    cfg: Optional[TrafficStateConfig] = None,
    v0_px_s: float = 0.0,
) -> Optional[str]:
    """把本次运行的观测绘制成塞车基本图并落盘。

    左图：k-v 散点 + 分区边界线（由速度比阈值 × v0 得到），直观显示当前观测落在哪一区；
    右图：q-k 基本图，标出通行能力峰值点与「密度继续上升、流量反而下降」的右侧下降区。

    Args:
        points: 每帧的 (k, v, q, level) 观测
        out_path: 输出 PNG 路径
        cfg: 拥堵判定配置
        v0_px_s: 本次运行收敛的自由流参考速度

    Returns:
        成功时返回文件路径字符串，失败返回 None（不影响主流程）
    """
    cfg = cfg or TrafficStateConfig()
    out_path = Path(out_path)
    canvas = np.full((_DIAGRAM_H, _DIAGRAM_W, 3), _DIAGRAM_BG, dtype=np.uint8)

    cv2.putText(canvas, "Traffic Flow Fundamental Diagram  (q = k * v)",
                (60, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.78, _DIAGRAM_FG, 2, cv2.LINE_AA)
    cv2.putText(canvas, "criterion: speed ratio R_v / stop ratio R_s / density k  -  flow is throughput reference only",
                (60, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (110, 110, 110), 1, cv2.LINE_AA)

    left_x, left_y = 100, 120
    right_x, right_y = 760, 120

    # ---------------- 左图：k-v 分区图 ---------------- #
    speeds = [v for _k, v, _q, _lvl in points] or [0.0]
    v0 = max(float(v0_px_s), 1e-6)
    v_max = max(max(speeds), v0 * 1.15, 1e-3)
    _draw_axes(canvas, left_x, left_y, "left:  speed vs density  (zones)",
               "k  density (0-1)", "v  px/s")
    # 网格与刻度
    for step in range(1, 5):
        gx = left_x + int(_PANEL_W * step / 5)
        gy = left_y + _PANEL_H - int(_PANEL_H * step / 5)
        cv2.line(canvas, (gx, left_y), (gx, left_y + _PANEL_H), _DIAGRAM_GRID, 1)
        cv2.line(canvas, (left_x, gy), (left_x + _PANEL_W, gy), _DIAGRAM_GRID, 1)
        cv2.putText(canvas, f"{step / 5:.1f}", (gx - 10, left_y + _PANEL_H + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110, 110, 110), 1, cv2.LINE_AA)

    def _map_left(k: float, v: float) -> Tuple[int, int]:
        px = left_x + int(max(0.0, min(1.0, k)) * _PANEL_W)
        py = left_y + _PANEL_H - int(max(0.0, min(1.0, v / v_max)) * _PANEL_H)
        return px, py

    # 分区边界：v = 阈值 × v0
    boundaries = (
        (float(cfg.speed_ratio_free_min), LEVEL_LIGHT, "R_v=free_min"),
        (float(cfg.speed_ratio_light_min), LEVEL_MODERATE, "R_v=light_min"),
        (float(cfg.speed_ratio_moderate_min), LEVEL_SEVERE, "R_v=mod_min"),
    )
    for ratio, level, label in boundaries:
        vy = ratio * v0
        if vy <= 0:
            continue
        py = _map_left(0.0, vy)[1]
        cv2.line(canvas, (left_x, py), (left_x + _PANEL_W, py),
                 LEVEL_COLOR_BGR.get(level, _DIAGRAM_FG), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{label} v={vy:.0f}", (left_x + _PANEL_W - 168, py - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, LEVEL_COLOR_BGR.get(level, _DIAGRAM_FG),
                    1, cv2.LINE_AA)
    # 阻塞密度竖线：k = jam_occupancy
    jam_x = _map_left(float(cfg.jam_occupancy), 0.0)[0]
    cv2.line(canvas, (jam_x, left_y), (jam_x, left_y + _PANEL_H), (150, 90, 90), 1,
             cv2.LINE_AA)
    cv2.putText(canvas, f"k=jam {float(cfg.jam_occupancy):.2f}", (jam_x + 4, left_y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 90, 90), 1, cv2.LINE_AA)

    for k, v, _q, level in points:
        px, py = _map_left(k, v)
        cv2.circle(canvas, (px, py), 2, LEVEL_COLOR_BGR.get(level, (120, 120, 120)), -1,
                   cv2.LINE_AA)

    # ---------------- 右图：q-k 基本图 ---------------- #
    flows = [q for _k, _v, q, _lvl in points] or [0.0]
    q_max_obs = max(flows)
    q_top = max(q_max_obs * 1.15, 1e-3)
    _draw_axes(canvas, right_x, right_y, "right:  flow vs density  (fundamental diagram)",
               "k  density (0-1)", "q  veh/min")
    for step in range(1, 5):
        gx = right_x + int(_PANEL_W * step / 5)
        gy = right_y + _PANEL_H - int(_PANEL_H * step / 5)
        cv2.line(canvas, (gx, right_y), (gx, right_y + _PANEL_H), _DIAGRAM_GRID, 1)
        cv2.line(canvas, (right_x, gy), (right_x + _PANEL_W, gy), _DIAGRAM_GRID, 1)
        cv2.putText(canvas, f"{step / 5:.1f}", (gx - 10, right_y + _PANEL_H + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110, 110, 110), 1, cv2.LINE_AA)

    def _map_right(k: float, q: float) -> Tuple[int, int]:
        px = right_x + int(max(0.0, min(1.0, k)) * _PANEL_W)
        py = right_y + _PANEL_H - int(max(0.0, min(1.0, q / q_top)) * _PANEL_H)
        return px, py

    curve = _bin_curve(points)
    if len(curve) >= 2:
        # 右支下降区（越过后流量随密度下降）：先铺半透明底色，再画曲线
        peak_index = max(range(len(curve)), key=lambda i: curve[i][1])
        peak_k, peak_q = curve[peak_index]
        if peak_index < len(curve) - 1:
            overlay = canvas.copy()
            polygon = [_map_right(peak_k, 0.0)]
            polygon.extend(_map_right(k, q) for k, q in curve[peak_index:])
            polygon.append(_map_right(curve[-1][0], 0.0))
            cv2.fillPoly(overlay, [np.asarray(polygon, dtype=np.int32)], (170, 170, 235))
            canvas = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0.0)
            cv2.putText(canvas, "right branch: q drops while k rises (jammed)",
                        (right_x + 12, right_y + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (120, 60, 160), 1, cv2.LINE_AA)

        pts = np.asarray([_map_right(k, q) for k, q in curve], dtype=np.int32)
        cv2.polylines(canvas, [pts], False, (60, 90, 200), 2, cv2.LINE_AA)
        px, py = _map_right(peak_k, peak_q)
        cv2.circle(canvas, (px, py), 5, (30, 30, 200), -1, cv2.LINE_AA)
        cv2.putText(canvas, f"q_max={peak_q:.0f} @k={peak_k:.2f}", (px + 8, py - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (30, 30, 200), 1, cv2.LINE_AA)
    else:
        cv2.putText(canvas, "not enough observations for q-k curve",
                    (right_x + 20, right_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (120, 120, 120), 1, cv2.LINE_AA)

    for k, _v, q, level in points:
        px, py = _map_right(k, q)
        cv2.circle(canvas, (px, py), 2, LEVEL_COLOR_BGR.get(level, (120, 120, 120)), -1,
                   cv2.LINE_AA)

    # 图例
    legend_x = 60
    legend_y = _DIAGRAM_H - 22
    for index, key in enumerate((LEVEL_FREE, LEVEL_LIGHT, LEVEL_MODERATE, LEVEL_SEVERE)):
        lx = legend_x + index * 150
        cv2.circle(canvas, (lx, legend_y - 4), 5, LEVEL_COLOR_BGR[key], -1, cv2.LINE_AA)
        cv2.putText(canvas, f"{key}", (lx + 12, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    _DIAGRAM_FG, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"points={len(points)}  v0={v0_px_s:.1f}px/s",
                (legend_x + 620, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (110, 110, 110),
                1, cv2.LINE_AA)

    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out_path), canvas):
            LOGGER.warning("塞车基本图写入失败: %s", out_path)
            return None
    except Exception:
        LOGGER.warning("绘制塞车基本图失败", exc_info=True)
        return None
    LOGGER.info("塞车基本图已保存: %s", out_path)
    return str(out_path)
