"""YOLOv8 人流/车流监控统计 —— 命令行入口。

常用示例（在工程根目录 D:\\yolo_traffic_monitor 下执行）：

    # 1. 处理本地视频（默认不弹窗，结果全部落盘）
    python main.py --source D:/videos/street.mp4

    # 2. 摄像头实时统计（需要显示器）
    python main.py --source 0 --show

    # 3. 只跑 100 帧做快速验证
    python main.py --source D:/videos/street.mp4 --max-frames 100

    # 4. 临时指定 ROI 多边形并调低阈值
    python main.py --source video.mp4 --roi "0.1,0.5;0.9,0.5;0.9,0.95;0.1,0.95" \\
                   --person-threshold 5 --vehicle-threshold 8

    # 5. 保存带标注的视频
    python main.py --source video.mp4 --save-video

在 PyCharm 中也可以直接右键运行本文件（默认读取 config.yaml 中的 source）。
"""

from __future__ import annotations

import os

# 兼容性设置：PyTorch 与 OpenCV 各自链接了 OpenMP 运行时，部分 conda 环境会因此报
# "OMP: Error #15 ... libiomp5md.dll already initialized" 并中断进程。
# 该环境变量必须在导入 cv2 / torch 之前设置，故放在所有业务 import 之前。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import logging
import sys
from typing import Any, Dict, List, Optional

from src.config import AppConfig, load_config
from src.pipeline import TrafficPipeline

LOGGER = logging.getLogger("traffic")


# --------------------------------------------------------------------------- #
# 命令行参数
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yolo_traffic_monitor",
        description="基于 YOLOv8 + ByteTrack 的人流/车流监控统计程序",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument("--config", default="config.yaml",
                        help="配置文件路径（默认 config.yaml，不存在时使用内置默认配置）")
    parser.add_argument("--source", default=None,
                        help="输入源：视频文件路径、视频所在目录或摄像头编号（如 0）；\n"
                             "默认读取 config.yaml 中的 source")
    parser.add_argument("--model", default=None,
                        help="YOLOv8 权重路径（默认 models/yolov8n.pt）")

    parser.add_argument("--imgsz", type=int, default=None, help="推理分辨率，如 640")
    parser.add_argument("--conf", type=float, default=None, help="置信度阈值，如 0.35")
    parser.add_argument("--iou", type=float, default=None, help="NMS 的 IoU 阈值，如 0.5")
    parser.add_argument("--device", default=None, help="推理设备：cpu / 0 / 0,1（默认自动）")
    parser.add_argument("--classes", default=None,
                        help="关注的类别 ID，逗号分隔（默认 0,1,2,3,5,7）\n"
                             "0=person 1=bicycle 2=car 3=motorcycle 5=bus 7=truck")
    parser.add_argument("--tracker", default=None,
                        help="跟踪器配置（默认 bytetrack.yaml）")

    parser.add_argument("--max-frames", type=int, default=None,
                        help="最大处理帧数，0 表示不限制（快速验证可设 100）")
    parser.add_argument("--output-dir", default=None,
                        help="结果输出目录（默认 output，会在其下按时间戳创建子目录）")

    parser.add_argument("--show", action=argparse.BooleanOptionalAction, default=None,
                        help="是否弹窗实时预览画面（默认不弹窗）")
    parser.add_argument("--save-video", action=argparse.BooleanOptionalAction, default=None,
                        help="是否保存带标注的视频（默认不保存）")

    parser.add_argument("--roi", default=None,
                        help="临时覆盖 ROI 多边形，格式 \"x1,y1;x2,y2;x3,y3;...\"\n"
                             "坐标可写归一化值（0~1）或像素值")
    parser.add_argument("--roi-crop", action=argparse.BooleanOptionalAction, default=None,
                        help="ROI 裁剪推理模式（--roi-crop / --no-roi-crop，默认关闭）\n"
                             "关闭时=整帧推理后按多边形过滤；开启时=只对 ROI 外接矩形裁剪推理，\n"
                             "检测框会映射回原图坐标后再做多边形过滤，区域外目标同样不计数")
    parser.add_argument("--person-threshold", type=int, default=None, help="行人数告警阈值")
    parser.add_argument("--vehicle-threshold", type=int, default=None, help="车辆数告警阈值")
    parser.add_argument("--total-threshold", type=int, default=None, help="目标总数告警阈值")
    parser.add_argument("--no-alert", action="store_true", default=False, help="关闭阈值告警")

    parser.add_argument("--heatmap", action=argparse.BooleanOptionalAction, default=None,
                        help="是否生成人流车流热力图（--heatmap / --no-heatmap，默认按 config.yaml）\n"
                             "开启后输出 heatmap.png（叠加图）与 heatmap_matrix.csv（原始矩阵）")
    parser.add_argument("--grid-size", type=int, default=None,
                        help="热力图网格尺寸，同时设置行列（默认 40，即 40x40 网格）")
    parser.add_argument("--report", action=argparse.BooleanOptionalAction, default=None,
                        help="是否生成时段报表（--report / --no-report，默认按 config.yaml）\n"
                             "开启后输出 hourly_report.csv")
    parser.add_argument("--report-granularity", default=None,
                        help="报表时间分桶粒度：hour / half_hour / 10min / 5min / minute，"
                             "也可直接写秒数（默认 hour，输出 hourly_report.csv）")

    parser.add_argument("--traffic-state", action=argparse.BooleanOptionalAction, default=None,
                        help="是否启用拥堵判定（--traffic-state / --no-traffic-state，默认按 config.yaml）\n"
                             "采用速度-密度分区判据（R_v / R_s / k），启用后逐帧输出 traffic_state.csv，\n"
                             "并生成塞车基本图 traffic_diagram.png")
    parser.add_argument("--flow-window", type=float, default=None,
                        help="滑动窗口秒数（默认 60）：用于自适应估计自由流速度 v0，以及吞吐量参考的统计")
    parser.add_argument("--v0-mode", default=None, choices=["auto", "fixed"],
                        help="自由流参考速度 v0 的来源：auto 取窗口内速度 95 分位（默认）/ fixed 用 --v0-fixed")
    parser.add_argument("--v0-fixed", type=float, default=None,
                        help="v0 固定值（px/s），配合 --v0-mode fixed 使用")

    parser.add_argument("--log-level", default=None,
                        help="日志级别：DEBUG / INFO / WARNING / ERROR（默认 INFO）")

    # ---- 计数稳定化（类别投票 / 延迟确认 / 跨 ID 缝合去重）----
    parser.add_argument("--stabilize", action=argparse.BooleanOptionalAction, default=None,
                        help="是否启用计数稳定化（--stabilize / --no-stabilize，默认按 config.yaml）。\n"
                             "开启后：轨迹级类别投票抑制 bus/truck 逐帧翻转；延迟确认计数抑制瞬时误检；\n"
                             "跨 ID 缝合抑制 ByteTrack 换 ID 导致的重复计数。--no-stabilize 可一键回退旧行为")
    parser.add_argument("--confirm-frames", type=int, default=None,
                        help="延迟确认帧数（默认 6）：轨迹需连续在 ROI 内该帧数后才 +1")
    parser.add_argument("--class-switch-margin", type=float, default=None,
                        help="稳定类别切换迟滞比例（默认 0.15）：挑战类别得分需超过当前类别该比例才切换")
    parser.add_argument("--class-vote-decay", type=float, default=None,
                        help="类别累计分逐帧衰减系数（默认 0.85，越小越跟随最新判断）")
    parser.add_argument("--stitch", action=argparse.BooleanOptionalAction, default=None,
                        help="是否启用跨 ID 缝合去重（--stitch / --no-stitch，默认按 config.yaml）")
    parser.add_argument("--stitch-gap-sec", type=float, default=None,
                        help="缝合允许的最大时间间隔秒数（默认 1.5）")
    return parser


def _parse_roi_text(text: str) -> List[List[float]]:
    """把 "x1,y1;x2,y2;..." 形式的字符串解析为点列表。"""
    points: List[List[float]] = []
    for chunk in text.replace("；", ";").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [p.strip() for p in chunk.replace("，", ",").split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"ROI 坐标格式错误（应为 x,y）: {chunk}")
        points.append([float(parts[0]), float(parts[1])])
    if len(points) < 3:
        raise ValueError("ROI 至少需要 3 个顶点")
    return points


def build_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    """把命令行参数转换为配置覆盖字典（只包含用户显式传入的参数）。"""
    overrides: Dict[str, Any] = {}

    if args.source is not None:
        overrides["source"] = str(args.source)
    if args.max_frames is not None:
        overrides["max_frames"] = int(args.max_frames)
    if args.log_level:
        overrides["log_level"] = str(args.log_level).upper()

    model: Dict[str, Any] = {}
    if args.model:
        model["weights"] = args.model
    if args.imgsz is not None:
        model["imgsz"] = int(args.imgsz)
    if args.conf is not None:
        model["conf"] = float(args.conf)
    if args.iou is not None:
        model["iou"] = float(args.iou)
    if args.device is not None:
        model["device"] = str(args.device)
    if args.classes:
        model["classes"] = [int(c) for c in args.classes.replace("，", ",").split(",") if c.strip()]
    if model:
        overrides["model"] = model

    if args.tracker:
        overrides["tracker"] = {"config": args.tracker}

    roi_override: Dict[str, Any] = {}
    if args.roi:
        roi_override["enabled"] = True
        roi_override["draw"] = True
        roi_override["regions"] = [
            {"name": "自定义ROI", "points": _parse_roi_text(args.roi), "enabled": True}
        ]
    if args.roi_crop is not None:
        # 推理模式开关：与 --roi 互不冲突，可单独使用（沿用 config.yaml 中的多边形）
        roi_override["crop_infer"] = bool(args.roi_crop)
    if roi_override:
        overrides["roi"] = roi_override

    alert: Dict[str, Any] = {}
    if args.person_threshold is not None:
        alert["person_threshold"] = int(args.person_threshold)
    if args.vehicle_threshold is not None:
        alert["vehicle_threshold"] = int(args.vehicle_threshold)
    if args.total_threshold is not None:
        alert["total_threshold"] = int(args.total_threshold)
    if args.no_alert:
        alert["enabled"] = False
    if alert:
        overrides["alert"] = alert

    output: Dict[str, Any] = {}
    if args.output_dir:
        output["dir"] = args.output_dir
    if args.show is not None:
        output["show"] = bool(args.show)
    if args.save_video is not None:
        output["save_video"] = bool(args.save_video)
    if output:
        overrides["output"] = output

    heatmap: Dict[str, Any] = {}
    if args.heatmap is not None:
        heatmap["enabled"] = bool(args.heatmap)
    if args.grid_size is not None:
        # --grid-size 同时设置行数与列数，得到 N x N 的方形网格
        grid_value = int(args.grid_size)
        heatmap["grid_rows"] = grid_value
        heatmap["grid_cols"] = grid_value
    if heatmap:
        overrides["heatmap"] = heatmap

    report: Dict[str, Any] = {}
    if args.report is not None:
        report["enabled"] = bool(args.report)
    if args.report_granularity:
        report["granularity"] = str(args.report_granularity)
    if report:
        overrides["report"] = report

    traffic: Dict[str, Any] = {}
    if args.traffic_state is not None:
        traffic["enabled"] = bool(args.traffic_state)
    if args.flow_window is not None:
        traffic["flow_window_sec"] = float(args.flow_window)
    if args.v0_mode is not None:
        traffic["v0_mode"] = str(args.v0_mode)
    if args.v0_fixed is not None:
        traffic["v0_fixed"] = float(args.v0_fixed)
    if traffic:
        overrides["traffic_state"] = traffic

    # ---- 计数稳定化覆盖 ----
    stab: Dict[str, Any] = {}
    if args.stabilize is not None:
        stab["enabled"] = bool(args.stabilize)
    if args.confirm_frames is not None:
        stab["confirm_frames"] = int(args.confirm_frames)
    if args.class_switch_margin is not None:
        stab["class_switch_margin"] = float(args.class_switch_margin)
    if args.class_vote_decay is not None:
        stab["class_vote_decay"] = float(args.class_vote_decay)
    if args.stitch is not None:
        stab["stitch_enabled"] = bool(args.stitch)
    if args.stitch_gap_sec is not None:
        stab["stitch_gap_sec"] = float(args.stitch_gap_sec)
    if stab:
        overrides["counter_stabilize"] = stab

    return overrides

# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        overrides = build_overrides(args)
    except ValueError as exc:
        LOGGER.error("参数错误: %s", exc)
        return 2
    overrides.setdefault("log_level", "INFO")

    logging.basicConfig(
        level=getattr(logging, str(overrides.get("log_level", "INFO")).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        cfg: AppConfig = load_config(args.config, overrides)
    except Exception as exc:  # 配置错误直接给出明确提示
        LOGGER.error("配置加载失败: %s", exc)
        return 2

    try:
        pipeline = TrafficPipeline(cfg)
        summary = pipeline.run()
    except KeyboardInterrupt:
        LOGGER.warning("已中断运行")
        return 130
    except FileNotFoundError as exc:
        LOGGER.error("%s", exc)
        return 3
    except RuntimeError as exc:
        LOGGER.error("%s", exc)
        return 4
    except Exception as exc:  # 兜底：打印完整堆栈便于定位
        LOGGER.exception("运行过程中出现异常: %s", exc)
        return 1

    # 返回码 0 表示成功；summary 中的关键信息已在终端打印
    return 0 if summary.get("runtime", {}).get("frames_processed", 0) > 0 else 5


if __name__ == "__main__":
    sys.exit(main())
