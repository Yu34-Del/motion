"""计数稳定化单元自测（合成检测序列，不依赖视频与模型）。

覆盖四项机制：
  1) 轨迹级类别投票 + 迟滞：同一条轨迹前 5 帧 bus(0.55)、后 20 帧 truck(0.8)，
     稳定类别最终为 truck，且只计 1 次（不再 bus、truck 各计一次）。
  2) 延迟确认计数：轨迹连续帧数不足 confirm_frames 时不计数。
  3) 跨 ID 缝合去重：t=1.0s 消失、t=1.8s 邻近位置新 ID 出现 → 缝合成功、不重复计数。
  4) 反例：时间/距离超阈值时不缝合，视为新目标。

另验证 enabled=False 时行为与改造前一致（当帧类别直接计数、无缝合）。

运行：
    C:\\Users\\xinyu\\Anaconda3\\envs\\anq\\python.exe tools\\selftest_stabilize.py
"""
from __future__ import annotations

import os
import sys
from typing import List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.counter import TrackCounter  # noqa: E402
from src.detector import Detection  # noqa: E402

WIDTH, HEIGHT = 1920, 1080
CLASS_NAMES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
CLS_ID = {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7}
ROI_NAME = "车道区域"


class FakeROI:
    """整帧即 ROI 的替身，便于构造纯逻辑用例。"""

    def __init__(self, name: str = ROI_NAME, always: bool = True):
        self.name = name
        self.always = always

    def match_region(self, xyxy, frame_width: int, frame_height: int) -> Optional[str]:
        if not self.always:
            return None
        x1, y1, x2, y2 = xyxy
        # 只接受完全落在画面内的框，模拟真实 ROI 过滤语义
        if x2 <= 0 or y2 <= 0 or x1 >= frame_width or y1 >= frame_height:
            return None
        return self.name


def det(track_id: int, cls_name: str, conf: float,
        center: Tuple[float, float] = (900.0, 600.0),
        size: Tuple[float, float] = (200.0, 160.0)) -> Detection:
    cx, cy = center
    w, h = size
    xyxy = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    return Detection(track_id=track_id, cls_id=CLS_ID[cls_name],
                     cls_name=cls_name, conf=conf, xyxy=xyxy)


def make_counter(stabilize: bool = True, **kwargs) -> TrackCounter:
    params = dict(
        stabilize=stabilize,
        class_vote_decay=0.85,
        class_switch_margin=0.15,
        confirm_frames=6,
        roi_enter_frames=3,
        roi_exit_frames=3,
        stitch_enabled=True,
        stitch_gap_sec=1.5,
        stitch_dist_ratio=1.5,
        stitch_size_min=0.7,
        stitch_size_max=1.4,
        class_compat_groups=[["bus", "truck"]],
    )
    params.update(kwargs)
    return TrackCounter(class_names=CLASS_NAMES, trend_points=200,
                        allow_recount=False, **params)


def run_frames(counter: TrackCounter, frames: Sequence[Tuple[int, float, List[Detection]]],
               roi: FakeROI) -> int:
    """按帧序推进计数器，返回产生的计数事件总数。"""
    produced = 0
    for frame_index, time_sec, dets in frames:
        produced += len(counter.update(frame_index, time_sec, dets, roi, WIDTH, HEIGHT))
    return produced


# --------------------------------------------------------------------------- #
# 用例 1：类别抖动（bus → truck）只计一次且计入 truck
# --------------------------------------------------------------------------- #
def case_class_flip() -> Tuple[bool, str]:
    counter = make_counter()
    roi = FakeROI()
    frames = []
    for i in range(25):
        cls_name = "bus" if i < 5 else "truck"
        conf = 0.55 if i < 5 else 0.80
        frames.append((i, i / 10.0, [det(1, cls_name, conf)]))
    run_frames(counter, frames, roi)

    summary = counter.summary()
    voter = counter._voters[1]  # noqa: SLF001 - 单测需核对内部投票器状态
    ok = (
        voter.stable == "truck"
        and summary["total_count"] == 1
        and summary["count_by_class"]["truck"] == 1
        and summary["count_by_class"]["bus"] == 0
        and summary["events"] == 1
    )
    event = counter.events[0] if counter.events else None
    detail = (f"稳定类别={voter.stable} 切换次数={voter.switches} "
              f"total={summary['total_count']} by_class={summary['count_by_class']} "
              f"事件类别={event.cls_name if event else None} "
              f"当帧类别={event.raw_cls_name if event else None}")
    return ok, detail


# --------------------------------------------------------------------------- #
# 用例 2：延迟确认——轨迹过短不计数
# --------------------------------------------------------------------------- #
def case_short_track() -> Tuple[bool, str]:
    counter = make_counter()
    roi = FakeROI()
    # 只出现 4 帧（< confirm_frames=6），不应计数
    frames = [(i, i / 10.0, [det(7, "truck", 0.9)]) for i in range(4)]
    run_frames(counter, frames, roi)
    summary = counter.summary()
    ok = summary["total_count"] == 0 and summary["events"] == 0
    return ok, f"total={summary['total_count']} events={summary['events']}（期望 0/0）"


# --------------------------------------------------------------------------- #
# 用例 3：跨 ID 缝合——换 ID 后不重复计数
# --------------------------------------------------------------------------- #
def case_stitch() -> Tuple[bool, str]:
    counter = make_counter()
    roi = FakeROI()
    frames = []
    # 轨迹 1：0.0s ~ 1.0s（frame 0-10），truck，中心点 (900,600)
    for i in range(11):
        frames.append((i, i / 10.0, [det(1, "truck", 0.85, center=(900.0, 600.0))]))
    # 空档 0.7s（frame 11-17 无目标）
    for i in range(11, 18):
        frames.append((i, i / 10.0, []))
    # 轨迹 2：1.8s 以新 ID 出现在邻近位置（中心点偏 40px）
    for i in range(18, 32):
        frames.append((i, i / 10.0, [det(2, "truck", 0.85, center=(940.0, 610.0))]))
    run_frames(counter, frames, roi)

    summary = counter.summary()
    ok = (
        summary["stitch_count"] == 1
        and summary["total_count"] == 1
        and summary["count_by_class"]["truck"] == 1
        and summary["events"] == 1
        and summary["unique_track_ids"] == 2
        and summary["unique_global_ids"] == 1
    )
    ev = counter.events[0] if counter.events else None
    detail = (f"缝合次数={summary['stitch_count']} total={summary['total_count']} "
              f"by_class={summary['count_by_class']} unique_track_ids={summary['unique_track_ids']} "
              f"unique_global_ids={summary['unique_global_ids']} "
              f"事件 track_id={ev.track_id if ev else None} global_id={ev.global_id if ev else None}")
    return ok, detail


# --------------------------------------------------------------------------- #
# 用例 4（反例）：距离/时间超阈值不缝合
# --------------------------------------------------------------------------- #
def case_stitch_reject() -> Tuple[bool, str]:
    counter = make_counter()
    roi = FakeROI()
    frames = []
    for i in range(11):
        frames.append((i, i / 10.0, [det(1, "truck", 0.85, center=(400.0, 300.0))]))
    for i in range(11, 18):
        frames.append((i, i / 10.0, []))
    # 新 ID 出现在远处（中心点相距 800px，远超 1.5×框宽=300px）
    for i in range(18, 32):
        frames.append((i, i / 10.0, [det(2, "truck", 0.85, center=(1200.0, 800.0))]))
    run_frames(counter, frames, roi)

    summary = counter.summary()
    ok = (summary["stitch_count"] == 0 and summary["total_count"] == 2
          and summary["unique_global_ids"] == 2)
    return ok, (f"缝合次数={summary['stitch_count']}（期望 0）total={summary['total_count']}"
                f"（期望 2）unique_global_ids={summary['unique_global_ids']}")


# --------------------------------------------------------------------------- #
# 用例 5：enabled=False 回退改造前行为
# --------------------------------------------------------------------------- #
def case_disabled() -> Tuple[bool, str]:
    counter = make_counter(stabilize=False)
    roi = FakeROI()
    frames = []
    # 旧行为：同一 track_id 首次进入即按当帧类别计数（无 confirm_frames 延迟）
    frames.append((0, 0.0, [det(1, "bus", 0.55)]))
    run_frames(counter, frames, roi)
    first_count = counter.total_count
    first_cls = list(counter.cumulative.items())
    # 同一 track_id 后续变成 truck，不应再计
    frames2 = [(i, i / 10.0, [det(1, "truck", 0.9)]) for i in range(1, 20)]
    run_frames(counter, frames2, roi)
    summary = counter.summary()

    # 换 ID 情况：旧行为不会缝合，会重复计数
    counter2 = make_counter(stabilize=False)
    frames3 = [(i, i / 10.0, [det(1, "truck", 0.85, center=(900.0, 600.0))]) for i in range(11)]
    frames3 += [(i, i / 10.0, []) for i in range(11, 18)]
    frames3 += [(i, i / 10.0, [det(2, "truck", 0.85, center=(940.0, 610.0))]) for i in range(18, 32)]
    run_frames(counter2, frames3, FakeROI())
    summary2 = counter2.summary()

    ok = (
        first_count == 1
        and summary["total_count"] == 1
        and summary["count_by_class"]["bus"] == 1          # 回退后按当帧类别计入 bus
        and summary["stabilize_enabled"] is False
        and summary["stitch_count"] == 0
        and summary2["stitch_count"] == 0
        and summary2["total_count"] == 2                   # 旧行为：换 ID 重复计数
    )
    detail = (f"首帧即计={first_count} 类别分布={dict(summary['count_by_class'])} "
              f"stabilize_enabled={summary['stabilize_enabled']} "
              f"关闭时换ID总数={summary2['total_count']}（期望 2，即会重复计数）")
    return ok, detail


CASES = [
    ("用例1 类别抖动 bus→truck 只计一次", case_class_flip),
    ("用例2 延迟确认 短轨迹不计数", case_short_track),
    ("用例3 跨 ID 缝合 不重复计数", case_stitch),
    ("用例4 反例 距离超阈值不缝合", case_stitch_reject),
    ("用例5 enabled=false 回退旧行为", case_disabled),
]


def main() -> int:
    failed = 0
    print("=" * 78)
    print("计数稳定化单元自测")
    print("=" * 78)
    for title, func in CASES:
        try:
            ok, detail = func()
        except Exception as exc:  # noqa: BLE001 - 自测脚本需报告任意异常
            ok, detail = False, f"异常: {type(exc).__name__}: {exc}"
        status = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        print(f"[{status}] {title}")
        print(f"        {detail}")
    print("-" * 78)
    print(f"合计 {len(CASES)} 项，通过 {len(CASES) - failed} 项，失败 {failed} 项")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
