"""告警模块。

## 主模式：拥堵等级持续告警（traffic_state）
用「速度-密度分区」判据给出的等级（速度比 R_v / 停驶比例 R_s / 空间密度 k）判定道路是否拥堵，
只有「达到中度拥挤及以上并持续 N 秒」才产生一次告警，避免单帧抖动误报；同类告警带冷却时长，
避免刷屏。告警记录中含等级、三条判据读数、触发时刻与持续秒数，写入 events.csv。

## 兼容模式：三档固定阈值告警（legacy）
行人数 / 车辆数 / 总目标数超过阈值即告警，统计口径由 alert.metric 决定：
- current   ：当前帧 ROI 内的实时数量；
- cumulative：从开始统计到当前的累计计数。
该模式默认关闭，仅在 traffic_state.enable_legacy_thresholds=true 时启用。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .config import AlertConfig, TrafficStateConfig
from .traffic_state import LEVEL_CN, level_rank

LOGGER = logging.getLogger("traffic.alert")

# 告警类型常量
ALERT_PERSON = "person_over_threshold"
ALERT_VEHICLE = "vehicle_over_threshold"
ALERT_TOTAL = "total_over_threshold"
ALERT_CONGESTION = "congestion_level"      # 拥挤等级持续告警（alert_type 会按等级细分）

# 汇总键：入参字典按「类别名 -> 数量」组织，若调用方误把汇总值一并传入，
# 会在车辆数累加时被重复计算，故统一忽略这些键。
SUMMARY_KEYS = {"total", "vehicle", "all", "sum", "total_count"}


@dataclass
class AlertEvent:
    """一条告警记录。"""

    frame_index: int
    time_sec: float
    alert_type: str
    metric: str
    value: float
    threshold: float
    message: str
    # 拥堵等级告警附加字段（三档阈值告警留空）
    level: str = ""
    r_speed: float = 0.0        # 速度比 R_v
    r_stop: float = 0.0         # 停驶比例 R_s
    k_norm: float = 0.0         # 空间密度 k
    hold_sec: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "frame_index": self.frame_index,
            "time_sec": round(self.time_sec, 3),
            "event": "alert",
            "alert_type": self.alert_type,
            "metric": self.metric,
            "value": self.value,
            "threshold": self.threshold,
            "message": self.message,
            "level": self.level,
            "r_speed": round(self.r_speed, 4),
            "r_stop": round(self.r_stop, 4),
            "k_norm": round(self.k_norm, 5),
            "hold_sec": round(self.hold_sec, 3),
        }


class AlertManager:
    """告警管理器：拥挤等级持续告警（主）+ 固定阈值告警（兼容开关）。"""

    def __init__(self, cfg: AlertConfig,
                 traffic_cfg: Optional[TrafficStateConfig] = None):
        self.cfg = cfg
        self.traffic_cfg = traffic_cfg or TrafficStateConfig()
        self._last_trigger_frame: Dict[str, int] = {}
        self._last_trigger_time: Dict[str, float] = {}
        self.alerts: List[AlertEvent] = []
        # 当前仍然成立的告警（用于画面持续提示）：类型 -> 提示文本
        self.active: Dict[str, str] = {}
        # 拥挤等级持续计时：当前持续等级与起始时刻
        self._congestion_level: str = ""
        self._congestion_since: Optional[float] = None
        # 最近一次拥挤等级告警时刻（用于冷却）
        self._last_congestion_alert_time: Optional[float] = None

    # ------------------------------------------------------------------ #
    def check(self, frame_index: int, time_sec: float,
              current: Dict[str, int], cumulative: Dict[str, int],
              traffic_state: Optional[Any] = None) -> List[AlertEvent]:
        """执行一轮告警判定。

        Args:
            frame_index: 当前帧号
            time_sec: 当前时刻（秒）
            current: 当前帧 ROI 内各类别数量
            cumulative: 累计计数
            traffic_state: 本帧的 TrafficState（拥挤度快照），为空或未启用拥挤度时不做等级告警
        """
        new_alerts: List[AlertEvent] = []

        # 1) 拥挤等级持续告警（主模式）
        new_alerts.extend(self._check_congestion(frame_index, time_sec, traffic_state))

        # 2) 旧的三档固定阈值告警（仅在开关打开时执行，默认关闭）
        if bool(getattr(self.traffic_cfg, "enable_legacy_thresholds", False)):
            new_alerts.extend(self._check_thresholds(frame_index, time_sec, current, cumulative))
        else:
            for key in (ALERT_PERSON, ALERT_VEHICLE, ALERT_TOTAL):
                self.active.pop(key, None)

        return new_alerts

    # ------------------------------------------------------------------ #
    # 拥挤等级持续告警
    # ------------------------------------------------------------------ #
    def _check_congestion(self, frame_index: int, time_sec: float,
                          traffic_state: Optional[Any]) -> List[AlertEvent]:
        cfg = self.traffic_cfg
        key = ALERT_CONGESTION
        if traffic_state is None or not bool(getattr(cfg, "enabled", False)):
            self._congestion_level = ""
            self._congestion_since = None
            self.active.pop(key, None)
            return []

        level = str(getattr(traffic_state, "level", "") or "")
        # 等级由速度-密度分区判据给出，事件里带上三条判据的实时读数便于回溯
        r_speed = float(getattr(traffic_state, "r_speed", 0.0) or 0.0)
        r_stop = float(getattr(traffic_state, "r_stop", 0.0) or 0.0)
        k_norm = float(getattr(traffic_state, "k_norm", 0.0) or 0.0)
        min_rank = level_rank(cfg.alert_min_level)
        hold_need = max(float(cfg.alert_hold_sec), 0.0)

        if level_rank(level) < min_rank:
            # 未达到告警门槛：清零持续计时与提示
            self._congestion_level = ""
            self._congestion_since = None
            self.active.pop(key, None)
            return []

        if level != self._congestion_level or self._congestion_since is None:
            # 等级变化（含升级/降级）：重新开始计时，避免把低等级时长算进来
            self._congestion_level = level
            self._congestion_since = float(time_sec)
            held = 0.0
        else:
            held = max(float(time_sec) - float(self._congestion_since), 0.0)

        level_cn = LEVEL_CN.get(level, level)
        self.active[key] = (
            f"ALERT 道路{level_cn} R_v={r_speed:.2f} R_s={r_stop:.2f} 持续 {held:.0f}s"
        )

        if held < hold_need:
            return []

        if self._last_congestion_alert_time is not None:
            if float(time_sec) - self._last_congestion_alert_time < float(cfg.cooldown_sec):
                return []       # 冷却中，仅保留画面提示，不重复写事件

        self._last_congestion_alert_time = float(time_sec)
        event = AlertEvent(
            frame_index=int(frame_index),
            time_sec=float(time_sec),
            alert_type=f"{ALERT_CONGESTION}_{level}",
            metric="r_speed",
            value=round(r_speed, 4),
            threshold=hold_need,
            message=(
                f"道路{level_cn}（R_v={r_speed:.2f} R_s={r_stop:.2f} k={k_norm:.2f}）"
                f"已持续 {held:.1f}s，"
                f"达到「{LEVEL_CN.get(str(cfg.alert_min_level), str(cfg.alert_min_level))}及以上持续 {hold_need:g}s」告警条件"
            ),
            level=level,
            r_speed=r_speed,
            r_stop=r_stop,
            k_norm=k_norm,
            hold_sec=round(held, 3),
        )
        self.alerts.append(event)
        LOGGER.warning("拥挤告警: %s", event.message)
        return [event]

    # ------------------------------------------------------------------ #
    # 兼容：固定阈值告警
    # ------------------------------------------------------------------ #
    def _check_thresholds(self, frame_index: int, time_sec: float,
                          current: Dict[str, int],
                          cumulative: Dict[str, int]) -> List[AlertEvent]:
        if not self.cfg.enabled:
            return []

        source = cumulative if self.cfg.metric == "cumulative" else current

        person_value = int(source.get("person", 0))
        # current / cumulative 均按「类别名 -> 数量」组织：
        # 车辆数 = 除 person 之外的所有真实类别之和（自动忽略误传入的汇总键）
        vehicle_value = int(sum(v for k, v in source.items()
                                if k != "person" and k not in SUMMARY_KEYS))
        total_value = person_value + vehicle_value

        # (告警类型, 当前值, 阈值, 中文描述)
        checks = [
            (ALERT_PERSON, person_value, int(self.cfg.person_threshold), "行人数"),
            (ALERT_VEHICLE, vehicle_value, int(self.cfg.vehicle_threshold), "车辆数"),
            (ALERT_TOTAL, total_value, int(self.cfg.total_threshold), "目标总数"),
        ]

        new_alerts: List[AlertEvent] = []
        for alert_type, value, threshold, label in checks:
            if threshold <= 0:
                # 阈值为 0 表示该维度不告警
                self.active.pop(alert_type, None)
                continue

            if value <= threshold:
                self.active.pop(alert_type, None)
                continue

            # 条件成立：更新画面提示，并按冷却策略决定是否记录新事件
            metric_cn = "累计" if self.cfg.metric == "cumulative" else "当前"
            self.active[alert_type] = f"ALERT {label}{metric_cn}={value} > {threshold}"

            last = self._last_trigger_frame.get(alert_type)
            if last is not None and frame_index - last < self.cfg.cooldown_frames:
                continue

            self._last_trigger_frame[alert_type] = frame_index
            event = AlertEvent(
                frame_index=frame_index,
                time_sec=time_sec,
                alert_type=alert_type,
                metric=self.cfg.metric,
                value=value,
                threshold=threshold,
                message=f"{label}{metric_cn} {value} 已超过阈值 {threshold}",
            )
            self.alerts.append(event)
            new_alerts.append(event)
            LOGGER.warning("阈值告警: %s", event.message)

        return new_alerts

    # ------------------------------------------------------------------ #
    @property
    def active_messages(self) -> List[str]:
        """当前仍然成立的告警提示，用于在画面上持续显示。"""
        return list(self.active.values())

    @property
    def alert_count(self) -> int:
        return len(self.alerts)

    def summary(self) -> Dict[str, object]:
        """告警汇总信息。"""
        by_type: Dict[str, int] = {}
        for alert in self.alerts:
            by_type[alert.alert_type] = by_type.get(alert.alert_type, 0) + 1
        congestion = [a for a in self.alerts if a.alert_type.startswith(ALERT_CONGESTION)]
        return {
            "alert_count": len(self.alerts),
            "alert_by_type": by_type,
            "congestion_alert_count": len(congestion),
            "congestion_alerts": [a.to_dict() for a in congestion],
            "alerts": [alert.to_dict() for alert in self.alerts],
        }

    def reset(self) -> None:
        self._last_trigger_frame.clear()
        self._last_trigger_time.clear()
        self.active.clear()
        self.alerts.clear()
        self._congestion_level = ""
        self._congestion_since = None
        self._last_congestion_alert_time = None
