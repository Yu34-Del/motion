"""计数模块：基于跟踪 ID 的跨帧去重计数。

核心思想（为什么能"去重"）：
- ByteTrack 会给同一个物理目标在同一段连续视频里分配固定的 track_id；
- 只有当某个 track_id 首次进入 ROI 区域时才 +1，同一条轨迹后续帧即使仍停留在区域内也不再计数；
- 因此「同一个人在画面里出现 200 帧」只会被统计 1 次，而不是 200 次。

另外提供：
- 画面内实时数量（当前帧 ROI 内的目标数），用于实时统计面板与阈值告警；
- 累计计数的历史快照，用于绘制折线趋势；
- 计数事件明细，用于导出 CSV 与关键帧截图；
- 每条轨迹在 ROI 内的「进入时刻 / 离开时刻 / 中心点轨迹 / 位移累计」，
  供拥挤度判定（速度、停留时长）使用。
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

from .detector import Detection
from .roi import ROIManager

LOGGER = logging.getLogger("traffic.counter")

#: 每条轨迹保存的中心点轨迹点数上限（避免长视频内存持续增长）
TRAJECTORY_MAX_POINTS = 60

#: COCO 车辆/行人类名 -> 类别 ID（稳定类别与当帧类别不一致时用于回填 class_id）
_CLS_ID_BY_NAME: Dict[str, int] = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
}


@dataclass
class CountEvent:
    """一次「目标进入 ROI」的计数事件。"""

    frame_index: int
    time_sec: float
    track_id: int
    cls_id: int
    cls_name: str          # 计入统计的类别（稳定化开启时为「轨迹级稳定类别」）
    roi_name: str
    class_total: int       # 该类别累计计数
    roi_class_total: int   # 该类别在该 ROI 的累计计数
    conf: float = 0.0
    global_id: Optional[int] = None          # 内部物理目标标识（跨 ID 缝合后与 track_id 不同）
    raw_cls_name: str = ""                   # 当帧原始检测类别（便于核对类别抖动）
    class_switches: int = 0                  # 该轨迹累计的稳定类别切换次数
    stitched_from_track_id: Optional[int] = None  # 由哪条旧轨迹缝合而来（非缝合则为 None）

    def to_dict(self) -> Dict[str, object]:
        return {
            "frame_index": self.frame_index,
            "time_sec": round(self.time_sec, 3),
            "event": "count",
            "track_id": self.track_id,
            "class_id": self.cls_id,
            "class_name": self.cls_name,
            "roi_name": self.roi_name,
            "conf": round(self.conf, 4),
            "class_total": self.class_total,
            "roi_class_total": self.roi_class_total,
            "global_id": self.global_id if self.global_id is not None else self.track_id,
            "raw_class_name": self.raw_cls_name or self.cls_name,
            "class_switches": self.class_switches,
            "stitched_from": self.stitched_from_track_id,
        }


class TrackROIState:
    """单条轨迹在某 ROI 内的停留状态（进入时刻、中心点轨迹、位移累计）。"""

    __slots__ = (
        "track_id", "cls_name", "roi_name",
        "entry_frame", "entry_time", "last_frame", "last_time",
        "last_center", "distance_px", "move_frames", "hits", "points",
    )

    def __init__(self, track_id: int, cls_name: str, roi_name: str,
                 frame_index: int, time_sec: float,
                 center: Tuple[float, float]) -> None:
        self.track_id = int(track_id)
        self.cls_name = str(cls_name)
        self.roi_name = str(roi_name)
        self.entry_frame = int(frame_index)
        self.entry_time = float(time_sec)
        self.last_frame = int(frame_index)
        self.last_time = float(time_sec)
        self.last_center: Tuple[float, float] = (float(center[0]), float(center[1]))
        self.distance_px = 0.0      # 中心点帧间位移累计
        self.move_frames = 0        # 参与位移累计的帧数
        self.hits = 1               # 在区可见命中帧数
        self.points: Deque[Tuple[float, float, float]] = deque(maxlen=TRAJECTORY_MAX_POINTS)
        self.points.append((float(time_sec), float(center[0]), float(center[1])))

    # -- 派生指标 ------------------------------------------------------ #
    @property
    def duration_sec(self) -> float:
        """在区时长（最后一次被观测到 - 首次进入）。"""
        return max(self.last_time - self.entry_time, 0.0)

    @property
    def dwell_sec(self) -> float:
        """已停留秒数（与 duration_sec 同源，语义上用于停留时长指标）。"""
        return self.duration_sec

    @property
    def speed_px_s(self) -> float:
        """中心点位移累计 ÷ 在区时长，单位 px/s。"""
        duration = self.duration_sec
        if duration <= 1e-6:
            return 0.0
        return self.distance_px / duration

    @property
    def heading(self) -> Tuple[float, float, float]:
        """主位移方向（单位向量）与首末位移长度：用于估计车流主行驶方向。

        取轨迹首末观测点连线：车辆短时内近似直线行驶，比逐帧差分更抗抖动。
        轨迹点不足或几乎没动时返回零向量，交由上层退化处理。
        """
        if len(self.points) < 2:
            return 0.0, 0.0, 0.0
        _, x0, y0 = self.points[0]
        _, x1, y1 = self.points[-1]
        dx, dy = float(x1 - x0), float(y1 - y0)
        length = math.hypot(dx, dy)
        if length <= 1e-6:
            return 0.0, 0.0, 0.0
        return dx / length, dy / length, length

    def touch(self, frame_index: int, time_sec: float,
              center: Tuple[float, float]) -> None:
        """用当前帧观测更新轨迹状态（累计位移、刷新最后时刻）。"""
        cx, cy = float(center[0]), float(center[1])
        dx = cx - self.last_center[0]
        dy = cy - self.last_center[1]
        step = math.hypot(dx, dy)
        if step > 1e-6:
            self.distance_px += step
            self.move_frames += 1
        self.last_center = (cx, cy)
        self.last_frame = int(frame_index)
        self.last_time = float(time_sec)
        self.hits += 1
        self.points.append((float(time_sec), cx, cy))

    def snapshot(self, frame_index: Optional[int] = None, tolerance: int = 5) -> Dict[str, Any]:
        """导出为字典，供拥堵判定模块与 GUI 使用。"""
        stale = 0 if frame_index is None else max(int(frame_index) - self.last_frame, 0)
        hx, hy, hlen = self.heading
        return {
            "track_id": self.track_id,
            "cls_name": self.cls_name,
            "roi_name": self.roi_name,
            "entry_frame": self.entry_frame,
            "entry_time": round(self.entry_time, 3),
            "last_seen_frame": self.last_frame,
            "last_seen_time": round(self.last_time, 3),
            "dwell_sec": round(self.dwell_sec, 3),
            "duration_sec": round(self.duration_sec, 3),
            "distance_px": round(self.distance_px, 3),
            "speed_px_s": round(self.speed_px_s, 3),
            "hits": self.hits,
            "stale_frames": stale,
            "is_active": stale <= int(tolerance),
            "last_center": [round(self.last_center[0], 2), round(self.last_center[1], 2)],
            # 主行驶方向（单位向量）与首末位移长度，供排队长度按主方向聚类
            "heading": [round(hx, 4), round(hy, 4)],
            "heading_disp": round(hlen, 3),
        }


class TrackClassVoter:
    """轨迹级类别投票器（抑制逐帧类别抖动）。

    为什么需要：检测器对「卡车 / 公交车」这类外形相近的大车极易逐帧翻转，
    若直接用当帧类别计数，同一辆车会先被记一次 bus、再被记一次 truck。
    做法：为每条轨迹维护各类别的置信度累计分，每帧对所有类别乘以衰减系数后
    叠加当帧置信度，输出累计分最高者为「稳定类别」；切换需满足迟滞条件
    （挑战类别得分 > 当前类别得分 × (1 + switch_margin)），避免临界抖动反复切换。
    """

    def __init__(self, decay: float = 0.85, switch_margin: float = 0.15):
        self.decay = float(decay)
        self.switch_margin = max(float(switch_margin), 0.0)
        self.scores: Dict[str, float] = {}
        self.stable: Optional[str] = None
        self.switches = 0
        self.updates = 0
        # 稳定类别连续未变的帧数（切换即清零），用于「类别已稳定」判定
        self.streak = 0

    def update(self, cls_name: str, conf: float) -> str:
        """叠加一帧观测，返回本次更新后的稳定类别。"""
        factor = self.decay if 0.0 < self.decay < 1.0 else 0.85
        for key in list(self.scores.keys()):
            self.scores[key] *= factor
        self.scores[cls_name] = self.scores.get(cls_name, 0.0) + max(float(conf), 0.0)
        self.updates += 1
        before = self.stable
        stable = self.decide()
        if stable == before:
            self.streak += 1
        else:
            self.streak = 1
        return stable

    def decide(self) -> str:
        """基于当前累计分给出稳定类别（含迟滞切换判定）。"""
        if not self.scores:
            return self.stable or ""
        challenger = max(self.scores, key=lambda k: (self.scores[k], k))
        if self.stable is None:
            self.stable = challenger
            return self.stable
        if challenger != self.stable:
            base = self.scores.get(self.stable, 0.0)
            if self.scores[challenger] > base * (1.0 + self.switch_margin):
                self.stable = challenger
                self.switches += 1
        return self.stable

    def absorb(self, other: "TrackClassVoter", weight: float = 1.0) -> None:
        """继承另一条轨迹（缝合来源）的累计分与稳定类别，避免新 ID 从零开始误判。"""
        for key, value in other.scores.items():
            self.scores[key] = self.scores.get(key, 0.0) + value * float(weight)
        if other.stable and other.stable in self.scores:
            self.stable = other.stable
            self.switches = other.switches
            # 继承「稳定类别已连续保持」的帧数，避免换 ID 后重新等待确认
            self.streak = max(self.streak, other.streak)

    def as_dict(self) -> Dict[str, float]:
        return {k: round(v, 4) for k, v in self.scores.items()}


class TrackCounter:
    """跨帧去重计数器（含类别稳定化与跨 ID 缝合去重）。"""

    def __init__(self, class_names: Sequence[str], trend_points: int = 200,
                 allow_recount: bool = False, max_missing_frames: int = 90,
                 *,
                 stabilize: bool = False,
                 class_vote_decay: float = 0.85,
                 class_switch_margin: float = 0.15,
                 confirm_frames: int = 6,
                 roi_enter_frames: int = 3,
                 roi_exit_frames: int = 3,
                 stitch_enabled: bool = True,
                 stitch_gap_sec: float = 1.5,
                 stitch_dist_ratio: float = 1.5,
                 stitch_size_min: float = 0.7,
                 stitch_size_max: float = 1.4,
                 class_compat_groups: Optional[Sequence[Sequence[str]]] = None):
        """
        Args:
            class_names: 关注的类名列表，用于初始化统计表。
            trend_points: 折线趋势保留的历史帧数。
            allow_recount: 目标离开 ROI 后再次进入是否重新计数（默认 False，即同一轨迹只计一次）。
            max_missing_frames: 轨迹连续丢失多少帧后视为离开，用于清理状态与重计判定。
            stabilize: 是否启用计数稳定化（类别投票 + 延迟确认 + 跨 ID 缝合）。
                       为 False 时全部逻辑回退到改造前行为。
            class_vote_decay: 类别累计分的逐帧衰减系数（0~1，越小越容易跟随最新判断）。
            class_switch_margin: 稳定类别切换迟滞比例（挑战者需超过当前者该比例才切换）。
            confirm_frames: 连续在 ROI 内出现多少帧后才确认计数（抑制瞬时误检）。
            roi_enter_frames: ROI 进入迟滞帧数（连续在区内该帧数才视为「已进入」）。
            roi_exit_frames: ROI 离开迟滞帧数（连续在区外该帧数才视为「已离开」）。
            stitch_enabled: 是否启用跨 ID 缝合去重。
            stitch_gap_sec: 新 ID 与最近消失轨迹允许的最大时间间隔（秒）。
            stitch_dist_ratio: 中心点距离阈值系数（× 目标框宽度）。
            stitch_size_min / stitch_size_max: 新旧框面积比允许区间。
            class_compat_groups: 类别兼容组，如同一组内的类名可互认为同一物理目标
                                 （默认 bus/truck 同组，其它类别需同类）。
        """
        self.class_names = list(class_names)
        self.trend_points = max(int(trend_points), 10)
        self.allow_recount = bool(allow_recount)
        self.max_missing_frames = int(max_missing_frames)

        # 累计计数：类名 -> 次数
        self.cumulative: Dict[str, int] = {name: 0 for name in self.class_names}
        # 分区域累计计数：区域名 -> 类名 -> 次数
        self.roi_cumulative: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {name: 0 for name in self.class_names}
        )
        # 当前帧 ROI 内的目标数量：类名 -> 数量
        self.current: Dict[str, int] = {name: 0 for name in self.class_names}
        # 已计数过的 (区域, track_id)，用于跨帧去重
        self._counted: Set[Tuple[str, int]] = set()
        # 轨迹最后一次出现的帧号
        self._last_seen: Dict[int, int] = {}
        # 轨迹所属类别（同一 ID 的类别保持首次出现时的类别）
        self._track_class: Dict[int, str] = {}
        # 所有出现过的轨迹 ID
        self.seen_track_ids: Set[int] = set()
        # 累计计数历史（用于折线趋势图）
        self.history: List[Tuple[int, Dict[str, int]]] = []
        # 计数事件列表
        self.events: List[CountEvent] = []
        # 轨迹在 ROI 内的停留状态：track_id -> TrackROIState（记录进入/离开时刻与中心点轨迹）
        self._roi_states: Dict[int, TrackROIState] = {}
        # 已结束的 ROI 停留记录（含离开时刻、停留时长、平均速度）
        self.roi_exits: List[Dict[str, Any]] = []
        # 统计信息
        self.frames_processed = 0

        # ---- 计数稳定化参数（stabilize=False 时全部不生效，行为与改造前一致）----
        self.stabilize_enabled = bool(stabilize)
        self.class_vote_decay = float(class_vote_decay)
        self.class_switch_margin = float(class_switch_margin)
        self.confirm_frames = max(int(confirm_frames), 1)
        self.roi_enter_frames = max(int(roi_enter_frames), 1)
        self.roi_exit_frames = max(int(roi_exit_frames), 1)
        self.stitch_enabled = bool(stitch_enabled)
        self.stitch_gap_sec = max(float(stitch_gap_sec), 0.0)
        self.stitch_dist_ratio = max(float(stitch_dist_ratio), 0.0)
        self.stitch_size_min = float(stitch_size_min)
        self.stitch_size_max = float(stitch_size_max)
        self.class_compat_groups: List[Set[str]] = []
        for group in (class_compat_groups or []):
            names = {str(n) for n in group if str(n)}
            if len(names) >= 2:
                self.class_compat_groups.append(names)

        # 轨迹级类别投票器：track_id -> TrackClassVoter
        self._voters: Dict[int, TrackClassVoter] = {}
        # 当帧展示用稳定类别：track_id -> 类名（供可视化使用）
        self._stable_display: Dict[int, str] = {}
        # 内部物理目标标识：track_id -> global_id
        self._global_id: Dict[int, int] = {}
        # 累计出现过的物理目标标识（不受轨迹老化清理影响，用于 unique_global_ids 统计）
        self._known_global_ids: Set[int] = set()
        # 物理目标确认类别：global_id -> 类名
        self._global_class: Dict[int, str] = {}
        # 新 track_id 由哪条旧轨迹缝合而来：track_id -> 旧 track_id
        self._stitch_from: Dict[int, int] = {}
        # 已被继承过的旧 track_id（防止一条旧轨迹被多个新 ID 同时认领）
        self._stitch_consumed: Set[int] = set()
        # 轨迹最后观测信息（供缝合比对）：track_id -> {frame/time/center/width/height/area/cls_name}
        self._track_last_info: Dict[int, Dict[str, Any]] = {}
        # ROI 进入/离开迟滞状态：global_id -> {roi, in_streak, out_streak, inside, last_frame}
        self._roi_hyst: Dict[int, Dict[str, Any]] = {}
        # 计数确认连续帧：global_id -> (roi_name, streak, last_frame)
        self._confirm_state: Dict[int, Tuple[str, int, int]] = {}
        # 缝合次数与类别切换总次数（便于核对）
        self.stitch_count = 0
        self.class_switch_total = 0

    # ------------------------------------------------------------------ #
    # 主入口
    # ------------------------------------------------------------------ #
    def update(self, frame_index: int, time_sec: float, detections: Sequence[Detection],
               roi_manager: ROIManager, frame_width: int, frame_height: int) -> List[CountEvent]:
        """处理一帧的检测结果，返回本帧新产生的计数事件。"""
        self.frames_processed += 1

        # 1) 重置当前帧实时数量
        for name in self.class_names:
            self.current[name] = 0

        new_events: List[CountEvent] = []
        inside_keys: Set[Tuple[str, int]] = set()
        stabilize = self.stabilize_enabled

        for det in detections:
            cls_name = det.cls_name
            if cls_name not in self.current:  # 非关注类别，忽略
                continue

            roi_name = roi_manager.match_region(det.xyxy, frame_width, frame_height)
            if roi_name is None:
                # 中心点不在任何 ROI 内，不参与统计。
                # 稳定化开启时仍记录该轨迹的最后观测，并推进「离开」迟滞，
                # 以便它再次进入 / 换 ID 时能被正确找回归属。
                if stabilize and det.track_id is not None:
                    tid = int(det.track_id)
                    self._remember_sighting(tid, det, frame_index, time_sec)
                    self._note_roi_outside(self._global_id.get(tid, tid))
                continue

            if det.track_id is None:
                # 尚未分配跟踪 ID（通常是首帧），此帧仅计入实时数量，不做去重计数
                self.current[cls_name] = self.current.get(cls_name, 0) + 1
                continue

            track_id = int(det.track_id)

            if stabilize:
                # 2.0) 轨迹级类别投票：得到「稳定类别」（不合并 bus/truck，只是投票去抖）
                stable_name = self._update_stable_class(track_id, cls_name, det.conf)
                # 2.1) 跨 ID 缝合：新 ID 若命中最近消失的轨迹，则继承其物理身份
                global_id, stitched_from = self._resolve_global_id(
                    track_id, det, frame_index, time_sec, stable_name)
                self._known_global_ids.add(int(global_id))
                if stitched_from is not None:
                    voter = self._voters.get(track_id)
                    old_voter = self._voters.get(stitched_from)
                    if voter is not None and old_voter is not None:
                        # 继承旧轨迹的类别累计分，避免新 ID 从零开始重新误判
                        voter.absorb(old_voter)
                        stable_name = voter.decide() or stable_name
                self._stable_display[track_id] = stable_name
                self._remember_sighting(track_id, det, frame_index, time_sec)
            else:
                stable_name = cls_name
                global_id = track_id
                stitched_from = None

            # 当前帧实时数量（稳定化开启时按稳定类别统计，避免同一目标同时出现在 bus 与 truck）
            self.current[stable_name] = self.current.get(stable_name, 0) + 1

            self.seen_track_ids.add(track_id)
            self._track_class.setdefault(track_id, stable_name)
            self._last_seen[track_id] = frame_index

            # 记录 / 更新该轨迹在本 ROI 的停留状态（进入时刻、中心点位移累计）
            # 稳定化开启时以 global_id 为键：同一物理目标缝合后停留时长与速度保持连续
            try:
                self._touch_roi_state(global_id, stable_name, roi_name,
                                      frame_index, time_sec, det.center)
            except Exception:  # 轨迹状态异常不应影响计数主流程
                LOGGER.warning("更新轨迹 ROI 状态失败: track=%s", track_id, exc_info=True)

            key = (roi_name, global_id)
            inside_keys.add(key)

            if stabilize:
                # 2.2) ROI 边界迟滞 + 延迟确认：抑制边缘抖动与瞬时误检造成的错误计数
                if not self._roi_inside_ready(global_id, roi_name, frame_index):
                    continue
                if not self._confirm_ready(global_id, roi_name, frame_index, track_id):
                    continue

            if key in self._counted:
                continue  # 该目标在本区域已计过数，直接跳过 —— 这就是「去重」

            # 2) 首次进入 ROI，计数 +1
            self._counted.add(key)
            count_cls = stable_name
            if stabilize:
                self._global_class[global_id] = count_cls
            self.cumulative[count_cls] = self.cumulative.get(count_cls, 0) + 1
            self.roi_cumulative[roi_name][count_cls] = self.roi_cumulative[roi_name].get(count_cls, 0) + 1

            voter = self._voters.get(track_id) if stabilize else None
            event = CountEvent(
                frame_index=frame_index,
                time_sec=time_sec,
                track_id=track_id,
                cls_id=self._cls_id_of(count_cls, det.cls_id),
                cls_name=count_cls,
                roi_name=roi_name,
                class_total=self.cumulative[count_cls],
                roi_class_total=self.roi_cumulative[roi_name][count_cls],
                conf=det.conf,
                global_id=global_id,
                raw_cls_name=cls_name,
                class_switches=voter.switches if voter is not None else 0,
                stitched_from_track_id=stitched_from,
            )
            self.events.append(event)
            new_events.append(event)

        # 3) 允许重计：离开所有 ROI 的轨迹清除计数标记，再次进入时重新计数
        if self.allow_recount:
            for key in list(self._counted):
                if key not in inside_keys:
                    self._counted.discard(key)

        # 4) 清理长时间消失的轨迹状态，避免内存持续增长
        self._purge_stale_tracks(frame_index)
        # 4.1) 结算已离开 ROI 的轨迹（补记离开时刻与停留统计）
        self._finalize_exited_roi_states(frame_index)

        # 5) 记录累计计数历史（供折线趋势使用）
        self.history.append((frame_index, dict(self.cumulative)))
        if len(self.history) > self.trend_points:
            self.history = self.history[-self.trend_points:]

        return new_events

    # ------------------------------------------------------------------ #
    # 计数稳定化辅助（类别投票 / 跨 ID 缝合 / ROI 迟滞 / 延迟确认）
    # ------------------------------------------------------------------ #
    def _cls_id_of(self, cls_name: str, fallback: int) -> int:
        """按类名反查类别 ID（稳定类别与原检测类别不一致时以类名为准）。"""
        return _CLS_ID_BY_NAME.get(cls_name, int(fallback))

    def _update_stable_class(self, track_id: int, cls_name: str, conf: float) -> str:
        """叠加一帧观测并返回该轨迹的稳定类别。"""
        voter = self._voters.get(track_id)
        if voter is None:
            voter = TrackClassVoter(self.class_vote_decay, self.class_switch_margin)
            self._voters[track_id] = voter
        before = voter.switches
        stable = voter.update(cls_name, conf)
        if voter.switches > before:
            self.class_switch_total += voter.switches - before
        return stable or cls_name

    def stable_class(self, track_id: Optional[int]) -> Optional[str]:
        """返回该 track 当前的稳定类别（供可视化标签显示；未启用稳定化时返回 None）。"""
        if not self.stabilize_enabled or track_id is None:
            return None
        return self._stable_display.get(int(track_id))

    def global_id_of(self, track_id: Optional[int]) -> Optional[int]:
        """返回 track 对应的物理目标标识（未启用稳定化时即等于 track_id）。"""
        if track_id is None:
            return None
        return self._global_id.get(int(track_id), int(track_id))

    def _remember_sighting(self, track_id: int, det: Detection,
                           frame_index: int, time_sec: float) -> None:
        """记录轨迹最后一次观测（供跨 ID 缝合比对）。"""
        x1, y1, x2, y2 = (float(v) for v in det.xyxy)
        width = max(x2 - x1, 1e-6)
        height = max(y2 - y1, 1e-6)
        self._track_last_info[track_id] = {
            "frame": int(frame_index),
            "time": float(time_sec),
            "center": (float(det.center[0]), float(det.center[1])),
            "width": width,
            "height": height,
            "area": width * height,
            "cls_name": det.cls_name,
        }

    def _resolve_global_id(self, track_id: int, det: Detection, frame_index: int,
                           time_sec: float, stable_name: str) -> Tuple[int, Optional[int]]:
        """确定轨迹的物理目标标识；返回 (global_id, 缝合来源 track_id 或 None)。"""
        gid = self._global_id.get(track_id)
        if gid is not None:
            return gid, None
        source = self._try_stitch(track_id, det, frame_index, time_sec, stable_name)
        if source is None:
            self._global_id[track_id] = track_id
            return track_id, None
        gid = self._global_id.get(source, source)
        self._global_id[track_id] = gid
        self._stitch_from[track_id] = source
        self._stitch_consumed.add(source)
        self.stitch_count += 1
        LOGGER.info("跨 ID 缝合：track %s ← track %s（global_id=%s，类别=%s）",
                    track_id, source, gid, stable_name)
        return gid, source

    def _try_stitch(self, track_id: int, det: Detection, frame_index: int,
                    time_sec: float, stable_name: str) -> Optional[int]:
        """在最近消失的轨迹中寻找物理上应为同一目标的那一条。

        判据：时间间隔 ≤ stitch_gap_sec、中心点距离 ≤ stitch_dist_ratio × 框宽、
        新旧框面积比落在 [stitch_size_min, stitch_size_max]、类别兼容（同组或同类）。
        """
        if not self.stitch_enabled or self.stitch_gap_sec <= 0:
            return None
        x1, y1, x2, y2 = (float(v) for v in det.xyxy)
        width = max(x2 - x1, 1e-6)
        height = max(y2 - y1, 1e-6)
        area = width * height
        cx, cy = float(det.center[0]), float(det.center[1])

        best_id: Optional[int] = None
        best_dist: Optional[float] = None
        for other_id, info in self._track_last_info.items():
            if other_id == track_id or other_id in self._stitch_consumed:
                continue
            if info["frame"] >= frame_index:  # 仅与「更早且已消失」的轨迹比对
                continue
            gap = float(time_sec) - float(info["time"])
            if gap < 0.0 or gap > self.stitch_gap_sec:
                continue
            area_ratio = float(info["area"]) / area  # 旧框面积 / 新框面积
            if not (self.stitch_size_min <= area_ratio <= self.stitch_size_max):
                continue
            dist = math.hypot(cx - info["center"][0], cy - info["center"][1])
            if dist > self.stitch_dist_ratio * max(width, float(info["width"])):
                continue
            other_gid = self._global_id.get(other_id, other_id)
            other_voter = self._voters.get(other_id)
            other_cls = ((other_voter.stable if other_voter is not None else None)
                         or self._global_class.get(other_gid)
                         or info["cls_name"])
            if not self._class_compatible(other_cls, stable_name):
                continue
            if best_dist is None or dist < best_dist:
                best_id, best_dist = other_id, dist
        return best_id

    def _class_compatible(self, cls_a: Optional[str], cls_b: Optional[str]) -> bool:
        """两个类别是否可视为同一物理目标（同组兼容或缺省需同类）。"""
        if not cls_a or not cls_b:
            return False
        if cls_a == cls_b:
            return True
        for group in self.class_compat_groups:
            if cls_a in group and cls_b in group:
                return True
        return False

    def _roi_inside_ready(self, global_id: int, roi_name: str, frame_index: int) -> bool:
        """ROI 进入迟滞：连续 roi_enter_frames 帧在区内才视为「已进入」。"""
        state = self._roi_hyst.get(global_id)
        if state is None or state["roi"] != roi_name:
            state = {"roi": roi_name, "in_streak": 0, "out_streak": 0,
                     "inside": False, "last_frame": int(frame_index)}
            self._roi_hyst[global_id] = state
        if int(frame_index) - int(state["last_frame"]) > 1:
            # 中间有帧未观测到该目标，迟滞计数重新开始
            state["in_streak"] = 0
            state["out_streak"] = 0
        state["in_streak"] += 1
        state["out_streak"] = 0
        state["last_frame"] = int(frame_index)
        if state["in_streak"] >= self.roi_enter_frames:
            state["inside"] = True
        return bool(state["inside"])

    def _note_roi_outside(self, global_id: int) -> None:
        """记录一次「在 ROI 之外」的观测，连续 roi_exit_frames 次后确认离开。"""
        state = self._roi_hyst.get(global_id)
        if state is None:
            return
        state["in_streak"] = 0
        if not state["inside"]:
            return
        state["out_streak"] = int(state.get("out_streak", 0)) + 1
        if state["out_streak"] >= self.roi_exit_frames:
            state["inside"] = False
            if self.allow_recount:
                self._counted.discard((state["roi"], global_id))

    def _confirm_ready(self, global_id: int, roi_name: str, frame_index: int,
                       track_id: Optional[int] = None) -> bool:
        """延迟确认：连续 confirm_frames 帧在区内、且类别已稳定才允许计数。

        「类别已稳定」要求轨迹级稳定类别连续 confirm_frames 帧未发生切换，
        这样 bus/truck 反复翻转的阶段不会被提前计入，避免同一辆车先被记 bus。
        """
        roi, streak, last = self._confirm_state.get(global_id, (roi_name, 0, -2))
        if roi != roi_name or int(frame_index) - int(last) > 1:
            streak = 0
        streak += 1
        self._confirm_state[global_id] = (roi_name, streak, int(frame_index))
        if streak < self.confirm_frames:
            return False
        if track_id is not None:
            voter = self._voters.get(int(track_id))
            if voter is not None and voter.streak < self.confirm_frames:
                return False
        return True

    def _purge_stale_tracks(self, frame_index: int) -> None:
        """清理连续多帧未出现的轨迹 ID 状态。"""
        if not self._last_seen:
            return
        stale = [tid for tid, last in self._last_seen.items()
                 if frame_index - last > self.max_missing_frames]
        for track_id in stale:
            self._last_seen.pop(track_id, None)
            self._track_class.pop(track_id, None)
            # 稳定化相关状态同步清理，避免长视频内存持续增长
            self._voters.pop(track_id, None)
            self._stable_display.pop(track_id, None)
            info = self._track_last_info.get(track_id)
            if info is not None and frame_index - int(info["frame"]) > self.max_missing_frames:
                self._track_last_info.pop(track_id, None)
            gid = self._global_id.pop(track_id, None)
            if gid is not None and gid == track_id:
                self._roi_hyst.pop(gid, None)
                self._confirm_state.pop(gid, None)

    # ------------------------------------------------------------------ #
    # ROI 停留状态（拥挤度判定所需：进入/离开时刻、中心点轨迹、位移累计）
    # ------------------------------------------------------------------ #
    def _touch_roi_state(self, track_id: int, cls_name: str, roi_name: str,
                         frame_index: int, time_sec: float,
                         center: Tuple[float, float]) -> None:
        """新增或更新轨迹在本 ROI 的停留状态；跨区域时先结算旧区域。"""
        state = self._roi_states.get(track_id)
        if state is not None and state.roi_name == roi_name:
            state.touch(frame_index, time_sec, center)
            return
        if state is not None:
            # 轨迹从一个区域移动到另一个区域：先记一条离开记录
            self._record_exit(state)
        self._roi_states[track_id] = TrackROIState(
            track_id=track_id,
            cls_name=cls_name,
            roi_name=roi_name,
            frame_index=frame_index,
            time_sec=time_sec,
            center=center,
        )

    def _record_exit(self, state: TrackROIState) -> None:
        """把一条轨迹的离开信息写入 roi_exits（离开时刻为其最后一次被观测到的时刻）。"""
        self.roi_exits.append(
            {
                "track_id": state.track_id,
                "cls_name": state.cls_name,
                "roi_name": state.roi_name,
                "entry_frame": state.entry_frame,
                "entry_time": round(state.entry_time, 3),
                "exit_frame": state.last_frame,
                "exit_time": round(state.last_time, 3),
                "dwell_sec": round(state.dwell_sec, 3),
                "distance_px": round(state.distance_px, 3),
                "speed_px_s": round(state.speed_px_s, 3),
                "hits": state.hits,
            }
        )
        if len(self.roi_exits) > 20000:  # 超长视频兜底，防止无限增长
            del self.roi_exits[:5000]

    def _finalize_exited_roi_states(self, frame_index: int) -> None:
        """轨迹连续 max_missing_frames 帧未在 ROI 内出现，则视为已离开并结算。"""
        if not self._roi_states:
            return
        stale = [tid for tid, state in self._roi_states.items()
                 if frame_index - state.last_frame > self.max_missing_frames]
        for track_id in stale:
            state = self._roi_states.pop(track_id, None)
            if state is not None:
                self._record_exit(state)

    def active_roi_tracks(self, frame_index: Optional[int] = None,
                          tolerance: int = 5) -> List[Dict[str, Any]]:
        """返回当前仍在 ROI 内的轨迹快照列表（拥挤度模块用它计算速度与停留时长）。

        Args:
            frame_index: 当前帧号，用于判断轨迹是否仍活跃；为 None 时全部视为活跃。
            tolerance: 允许的最大缺失帧数，超过则认为该轨迹已离开。
        """
        tracks: List[Dict[str, Any]] = []
        for state in self._roi_states.values():
            snapshot = state.snapshot(frame_index, tolerance)
            if snapshot["is_active"]:
                tracks.append(snapshot)
        return tracks

    def active_track_count(self, frame_index: Optional[int] = None, tolerance: int = 5) -> int:
        """当前 ROI 内的活跃轨迹数量。"""
        return len(self.active_roi_tracks(frame_index=frame_index, tolerance=tolerance))

    def last_exit_records(self, limit: int = 50) -> List[Dict[str, Any]]:
        """最近若干条离开记录（便于调试与展示）。"""
        if limit <= 0:
            return []
        return self.roi_exits[-limit:]

    # ------------------------------------------------------------------ #
    # 统计信息
    # ------------------------------------------------------------------ #
    @property
    def total_count(self) -> int:
        """累计计数总和（跨类别，同一轨迹只算一次）。"""
        return int(sum(self.cumulative.values()))

    @property
    def total_current(self) -> int:
        """当前帧 ROI 内的目标总数。"""
        return int(sum(self.current.values()))

    def current_by_vehicle(self) -> int:
        """当前帧 ROI 内的车辆总数（不含行人）。"""
        return int(sum(v for k, v in self.current.items() if k != "person"))

    def cumulative_by_vehicle(self) -> int:
        """累计车辆计数（不含行人）。"""
        return int(sum(v for k, v in self.cumulative.items() if k != "person"))

    def summary(self) -> Dict[str, object]:
        """汇总统计信息，用于结果 JSON 与终端报告。"""
        completed = len(self.roi_exits)
        dwell_avg = (sum(item["dwell_sec"] for item in self.roi_exits) / completed) if completed else 0.0
        speed_avg = (sum(item["speed_px_s"] for item in self.roi_exits) / completed) if completed else 0.0
        return {
            "frames_processed": self.frames_processed,
            "total_count": self.total_count,
            "count_by_class": dict(self.cumulative),
            "count_by_roi": {roi: dict(counts) for roi, counts in self.roi_cumulative.items()},
            "unique_track_ids": len(self.seen_track_ids),
            "events": len(self.events),
            "roi_stays_completed": completed,
            "roi_stay_dwell_avg_sec": round(dwell_avg, 3),
            "roi_stay_speed_avg_px_s": round(speed_avg, 3),
            "roi_tracks_in_area": len(self._roi_states),
            # 稳定化相关核对字段
            "stabilize_enabled": bool(self.stabilize_enabled),
            "stitch_count": int(self.stitch_count),
            "class_switch_total": int(self.class_switch_total),
            "unique_global_ids": len(self._known_global_ids) if self.stabilize_enabled else len(self.seen_track_ids),
        }

    def reset(self) -> None:
        """重置全部统计状态。"""
        for name in self.class_names:
            self.cumulative[name] = 0
            self.current[name] = 0
        self.roi_cumulative.clear()
        self._counted.clear()
        self._last_seen.clear()
        self._track_class.clear()
        self.seen_track_ids.clear()
        self.history.clear()
        self.events.clear()
        self._roi_states.clear()
        self.roi_exits.clear()
        self.frames_processed = 0
        # 稳定化状态一并清理
        self._voters.clear()
        self._stable_display.clear()
        self._global_id.clear()
        self._known_global_ids.clear()
        self._global_class.clear()
        self._stitch_from.clear()
        self._stitch_consumed.clear()
        self._track_last_info.clear()
        self._roi_hyst.clear()
        self._confirm_state.clear()
        self.stitch_count = 0
        self.class_switch_total = 0
