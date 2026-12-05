"""临时基准：稳态帧率（跳过前 40 帧预热），比较设备与区域绘制的真实开销。非交付物。"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config  # noqa: E402
from src import pipeline as pipeline_mod  # noqa: E402

TOTAL = 200
WARMUP = 40


def case(label: str, device: str = "", zones_draw: bool = True) -> None:
    cfg = load_config("config.yaml")
    cfg.source = os.path.join("samples", "demo_traffic.mp4")
    cfg.output.dir = "_bench_out"
    cfg.output = replace(cfg.output, show=False, save_screenshots=False)
    cfg.model = replace(cfg.model, device=device)
    cfg.max_frames = TOTAL
    if not zones_draw:
        cfg.zones = replace(cfg.zones, draw=False)

    marks = {}

    def on_frame(_payload):
        count = len(marks) + 1
        marks[count] = time.perf_counter()
        return True

    pipe = pipeline_mod.TrafficPipeline(cfg)
    pipe.run(on_frame=on_frame)
    first = marks.get(WARMUP + 1)
    last = marks.get(TOTAL)
    if not first or not last:
        print("%-30s 数据不足" % label)
        return
    frames = TOTAL - WARMUP
    elapsed = last - first
    print("%-30s 稳态 %6.2f FPS | 每帧 %5.2f ms  （%d 帧）"
          % (label, frames / elapsed, elapsed / frames * 1000, frames))


def main() -> int:
    case("A device=auto 区域绘制开", "", True)
    case("B device=0    区域绘制开", "0", True)
    case("C device=auto 区域绘制关", "", False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())