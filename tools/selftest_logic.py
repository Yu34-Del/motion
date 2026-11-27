"""核心逻辑单元验证：ROI 判定、跨帧去重计数、阈值告警冷却。

不依赖模型与视频，可直接重复运行：
python tools/selftest_logic.py
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.alert import AlertManager
from src.config import AlertConfig, ROIConfig, ROIRegionConfig
from src.counter import TrackCounter
from src.detector import Detection
from src.roi import ROIManager

W, H = 1280, 720
CLASS_NAMES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]


def det(track_id, cls_id, cls_name, cx, cy, w=60, h=60):
    """以中心点构造检测框。"""
    return Detection(track_id, cls_id, cls_name, 0.9,
                     (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))


def test_roi_normalized_and_disabled():
    cfg = ROIConfig(enabled=True, draw=True,
                    regions=[ROIRegionConfig(name="A", enabled=True,
                                             points=[[0.1, 0.5], [0.9, 0.5], [0.9, 0.9], [0.1, 0.9]])])
    mgr = ROIManager(cfg)
    assert mgr.match_region((600, 550, 700, 650), W, H) == "A", "归一化 ROI 内应命中"
    assert mgr.match_region((600, 100, 700, 200), W, H) is None, "ROI 外不应命中"

    cfg_off = ROIConfig(enabled=False, draw=True, regions=cfg.regions)
    mgr_off = ROIManager(cfg_off)
    assert mgr_off.match_region((0, 0, 50, 50), W, H) == "全画面", "关闭 ROI 应退化为全画面"

    cfg_multi = ROIConfig(enabled=True, draw=True, regions=[
        ROIRegionConfig(name="左区", enabled=True, points=[[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]),
        ROIRegionConfig(name="右区", enabled=True, points=[[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]]),
    ])
    mgr_multi = ROIManager(cfg_multi)
    assert mgr_multi.match_region((100, 300, 200, 400), W, H) == "左区"
    assert mgr_multi.match_region((1000, 300, 1100, 400), W, H) == "右区"
    print("[OK] ROI 判定：归一化/关闭退化/多区域 均正确")


def test_dedup_counting():
    cfg = ROIConfig(enabled=True, draw=True,
                    regions=[ROIRegionConfig(name="A", enabled=True,
                                             points=[[0.1, 0.5], [0.9, 0.5], [0.9, 0.9], [0.1, 0.9]])])
    mgr = ROIManager(cfg)
    counter = TrackCounter(CLASS_NAMES, trend_points=50, allow_recount=False, max_missing_frames=90)

    events = []
    for i in range(10):
        events += counter.update(i + 1, (i + 1) / 30.0,
                                 [det(7, 0, "person", 640, 600)], mgr, W, H)
    assert len(events) == 1, "同一轨迹连续帧应只计 1 次，实际 %d" % len(events)
    assert events[0].track_id == 7 and events[0].cls_name == "person"

    events2 = counter.update(11, 11 / 30.0, [det(8, 0, "person", 640, 100)], mgr, W, H)
    assert events2 == [], "ROI 外目标不应计数"

    events3 = counter.update(12, 12 / 30.0,
                             [det(9, 2, "car", 600, 600), det(10, 7, "truck", 700, 600)], mgr, W, H)
    assert len(events3) == 2, "两个新轨迹应各计 1 次"

    s = counter.summary()
    assert s["total_count"] == 3, "累计应为 3，实际 %s" % s["total_count"]
    assert s["count_by_class"]["car"] == 1 and s["count_by_class"]["truck"] == 1
    assert s["count_by_class"]["person"] == 1
    assert s["unique_track_ids"] == 3
    print("[OK] 去重计数：10 帧同轨迹只计 1 次，累计 %d，类别分布 %s"
          % (s["total_count"], s["count_by_class"]))


def test_alert_cooldown():
    cfg = AlertConfig(enabled=True, metric="current", person_threshold=5,
                      vehicle_threshold=8, total_threshold=10, cooldown_frames=30)
    mgr = AlertManager(cfg)
    # 入参按「类别名 -> 数量」组织；这里额外传入汇总键 vehicle/total，
    # 用于验证告警模块会忽略汇总键，不会把车辆数重复累加。
    current = {"person": 6, "bicycle": 0, "car": 2, "motorcycle": 0, "bus": 0, "truck": 1,
               "vehicle": 3, "total": 9}
    first = mgr.check(1, 0.03, current, current)
    assert len(first) == 1 and first[0].alert_type == "person_over_threshold", first
    assert first[0].value == 6, "行人值应为 6，实际 %s" % first[0].value

    again = mgr.check(2, 0.07, current, current)
    assert again == [], "冷却期内不应重复告警"

    later = mgr.check(40, 1.3, current, current)
    assert len(later) == 1, "冷却结束后应再次告警"

    low = {"person": 1, "bicycle": 0, "car": 1, "motorcycle": 0, "bus": 0, "truck": 0}
    assert mgr.check(80, 2.6, low, low) == []
    assert mgr.active_messages == [], "低于阈值后活跃告警应为空"
    print("[OK] 告警：首次触发 %s（值 %d），汇总键未重复计算，冷却生效，共 %d 次"
          % (first[0].alert_type, first[0].value, mgr.alert_count))


def test_alert_disabled_and_zero_threshold():
    cfg = AlertConfig(enabled=True, metric="current", person_threshold=0,
                      vehicle_threshold=0, total_threshold=0, cooldown_frames=10)
    mgr = AlertManager(cfg)
    heavy = {"person": 999, "car": 999}
    assert mgr.check(1, 0.03, heavy, heavy) == [], "阈值 0 表示不告警"

    cfg_off = AlertConfig(enabled=False, metric="current", person_threshold=1,
                          vehicle_threshold=1, total_threshold=1, cooldown_frames=10)
    mgr_off = AlertManager(cfg_off)
    assert mgr_off.check(1, 0.03, heavy, heavy) == [], "关闭告警后不应触发"
    print("[OK] 告警：阈值 0 与 enabled=False 均不告警")


if __name__ == "__main__":
    test_roi_normalized_and_disabled()
    test_dedup_counting()
    test_alert_cooldown()
    test_alert_disabled_and_zero_threshold()
    print("\n全部逻辑用例通过")
