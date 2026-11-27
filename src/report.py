"""时段报表模块。

职责：
1. 按可配置的时间分桶粒度（默认按小时）对运行过程做聚合；
2. 统计每个时段的行人累计、车辆累计、目标总数、峰值人数、峰值车辆数、平均帧率；
3. 落盘 hourly_report.csv（按小时时命名为 hourly_report.csv，其它粒度按粒度命名）；
4. 提供字典摘要，供 summary.json 合并。

字段口径说明：
- 行人累计 / 车辆累计：该时段内「去重后首次进入 ROI」的目标数量增量；
- 目标总数：行人累计 + 车辆累计；
- 峰值人数 / 峰值车辆数：该时段内画面（ROI 内）实时数量的最大值；
- 平均帧率：该时段内实际处理帧率的算术平均。
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

LOGGER = logging.getLogger("traffic.report")

# 行人英文类名（其余类别统一归为车辆）
PERSON_CLASS_NAME = "person"

# 报表表头（中文表头，配合 utf-8-sig 编码可直接用 Excel 打开）
REPORT_HEADER = ["时段", "行人累计", "车辆累计", "目标总数", "峰值人数", "峰值车辆数", "平均帧率"]

# 支持的分桶粒度：名称 -> (秒数, 文件名)
GRANULARITY_TABLE: Dict[str, Tuple[int, str]] = {
    "hour": (3600, "hourly_report.csv"),
    "half_hour": (1800, "half_hour_report.csv"),
    "10min": (600, "10min_report.csv"),
    "5min": (300, "5min_report.csv"),
    "minute": (60, "minutely_report.csv"),
}

# 常见别名
GRANULARITY_ALIASES: Dict[str, str] = {
    "hourly": "hour",
    "1h": "hour",
    "60min": "hour",
    "halfhour": "half_hour",
    "half-hour": "half_hour",
    "30min": "half_hour",
    "1min": "minute",
    "minutely": "minute",
    "600s": "10min",
    "300s": "5min",
    "60s": "minute",
}


def resolve_granularity(value: Any) -> Tuple[str, int, str]:
    """把用户输入的粒度解析为 (名称, 秒数, 产物文件名)。

    支持：
    - 预设名称：hour / half_hour / 10min / 5min / minute 及其别名；
    - 纯数字字符串或整数：按秒数分桶（名称记为 custom<秒>）。
    """
    text = str(value if value is not None else "hour").strip().lower()
    if text == "":
        text = "hour"

    key = GRANULARITY_ALIASES.get(text, text)
    if key in GRANULARITY_TABLE:
        seconds, filename = GRANULARITY_TABLE[key]
        return key, seconds, filename

    # 兼容内部规范化后的名称（如 custom90s），保证本函数可重复调用（幂等）
    if text.startswith("custom") and text.endswith("s") and text[6:-1].isdigit():
        seconds = int(text[6:-1])
        if seconds > 0:
            return f"custom{seconds}s", seconds, f"report_{seconds}s.csv"

    # 纯数字：按秒数处理
    try:
        seconds = int(float(text))
    except (TypeError, ValueError):
        raise ValueError(
            f"report.granularity 不支持 '{value}'，可选值: hour / half_hour / 10min / 5min / "
            f"minute，或直接填写秒数（如 3600）"
        )
    if seconds <= 0:
        raise ValueError(f"report.granularity 秒数必须为正整数，当前为 {seconds}")
    return f"custom{seconds}s", seconds, f"report_{seconds}s.csv"


def _format_seconds(total_seconds: float) -> str:
    """把秒数格式化为 HH:MM:SS（超过 24 小时按总小时数显示）。"""
    total = int(max(total_seconds, 0))
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class TimeBucketReporter:
    """按时间分桶的时段聚合器。"""

    def __init__(self, granularity: Any = "hour",
                 person_class_names: Optional[Iterable[str]] = None) -> None:
        self.granularity_name, self.bucket_seconds, self.filename = resolve_granularity(granularity)
        self.person_class_names = set(person_class_names or {PERSON_CLASS_NAME})
        self._buckets: Dict[int, Dict[str, float]] = {}
        self._prev_cumulative: Dict[str, int] = {}
        self.frames_counted = 0

    # ------------------------------------------------------------------ #
    # 聚合
    # ------------------------------------------------------------------ #
    def _split_counts(self, counts: Optional[Dict[str, int]]) -> Tuple[int, int]:
        """把 {类名: 数量} 拆成 (行人, 车辆)。"""
        person = 0
        vehicle = 0
        for name, value in (counts or {}).items():
            amount = int(value or 0)
            if name in self.person_class_names:
                person += amount
            else:
                vehicle += amount
        return person, vehicle

    def update(self,
               frame_index: int,
               time_sec: float,
               cumulative: Optional[Dict[str, int]],
               current: Optional[Dict[str, int]],
               fps: float = 0.0) -> None:
        """把一帧的统计结果并入所属时段。"""
        time_value = max(float(time_sec or 0.0), 0.0)
        bucket_index = int(time_value // self.bucket_seconds)

        bucket = self._buckets.get(bucket_index)
        if bucket is None:
            bucket = {
                "person": 0.0,
                "vehicle": 0.0,
                "peak_person": 0.0,
                "peak_vehicle": 0.0,
                "fps_sum": 0.0,
                "fps_count": 0.0,
                "frames": 0.0,
                "first_time": time_value,
                "last_time": time_value,
            }
            self._buckets[bucket_index] = bucket

        # 累计增量 = 当前累计 - 上一帧累计（跨时段时计入新时段）
        delta_person = 0
        delta_vehicle = 0
        if cumulative is not None:
            delta: Dict[str, int] = {}
            for name, value in cumulative.items():
                now_value = int(value or 0)
                delta[name] = max(now_value - self._prev_cumulative.get(name, 0), 0)
            delta_person, delta_vehicle = self._split_counts(delta)
            self._prev_cumulative = {k: int(v or 0) for k, v in cumulative.items()}

        bucket["person"] += delta_person
        bucket["vehicle"] += delta_vehicle

        person_now, vehicle_now = self._split_counts(current)
        bucket["peak_person"] = max(bucket["peak_person"], person_now)
        bucket["peak_vehicle"] = max(bucket["peak_vehicle"], vehicle_now)

        if fps and fps > 0:
            bucket["fps_sum"] += float(fps)
            bucket["fps_count"] += 1.0

        bucket["frames"] += 1.0
        bucket["last_time"] = time_value
        self.frames_counted += 1

    # ------------------------------------------------------------------ #
    # 输出
    # ------------------------------------------------------------------ #
    def rows(self) -> List[List[Any]]:
        """返回报表数据行（不含表头）。"""
        output: List[List[Any]] = []
        for index in sorted(self._buckets):
            bucket = self._buckets[index]
            start = index * self.bucket_seconds
            end = start + self.bucket_seconds
            person = int(bucket["person"])
            vehicle = int(bucket["vehicle"])
            avg_fps = (bucket["fps_sum"] / bucket["fps_count"]) if bucket["fps_count"] > 0 else 0.0
            output.append([
                f"{_format_seconds(start)}-{_format_seconds(end)}",
                person,
                vehicle,
                person + vehicle,
                int(bucket["peak_person"]),
                int(bucket["peak_vehicle"]),
                round(avg_fps, 2),
            ])
        return output

    def save(self, csv_path: Path) -> Path:
        """把报表写入 CSV。"""
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as fp:
            writer = csv.writer(fp)
            writer.writerow(REPORT_HEADER)
            writer.writerows(self.rows())
        LOGGER.info("时段报表已保存: %s（%d 个时段）", csv_path, len(self._buckets))
        return csv_path

    def summary(self, csv_path: Optional[Path] = None) -> Dict[str, Any]:
        """返回报表摘要（用于写入 summary.json）。"""
        rows = self.rows()
        total_person = sum(row[1] for row in rows)
        total_vehicle = sum(row[2] for row in rows)
        peak_person = max((row[4] for row in rows), default=0)
        peak_vehicle = max((row[5] for row in rows), default=0)
        fps_values = [row[6] for row in rows if row[6] > 0]
        avg_fps = round(sum(fps_values) / len(fps_values), 2) if fps_values else 0.0

        return {
            "enabled": True,
            "granularity": self.granularity_name,
            "granularity_seconds": self.bucket_seconds,
            "csv": str(csv_path) if csv_path else None,
            "bucket_count": len(rows),
            "frames_counted": self.frames_counted,
            "total_person": total_person,
            "total_vehicle": total_vehicle,
            "total_objects": total_person + total_vehicle,
            "peak_person": peak_person,
            "peak_vehicle": peak_vehicle,
            "avg_fps": avg_fps,
            "buckets": [
                {
                    "period": row[0],
                    "person": row[1],
                    "vehicle": row[2],
                    "total": row[3],
                    "peak_person": row[4],
                    "peak_vehicle": row[5],
                    "avg_fps": row[6],
                }
                for row in rows
            ],
        }
