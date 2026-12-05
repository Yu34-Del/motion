"""配置模块。

职责：
1. 定义工程运行所需的全部配置项（模型、跟踪器、ROI、告警、输出）；
2. 从 YAML 配置文件加载配置，并允许命令行参数覆盖；
3. 做基础的参数校验与路径解析，保证后续模块拿到的都是合法值。

设计说明：
- 所有配置项都使用 dataclass 描述，字段默认值即为「开箱可跑」的推荐值；
- 路径类配置支持相对路径，相对路径统一以「工程根目录」为基准解析，
  这样在 PyCharm 里直接运行 main.py 不会因为工作目录不同而找不到模型。
"""

from __future__ import annotations

import copy
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

LOGGER = logging.getLogger("traffic.config")

# 工程根目录（src 的上一级）
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 默认关注的目标类别（COCO 类别 ID）：行人 + 各类车辆
DEFAULT_CLASS_IDS: List[int] = [0, 1, 2, 3, 5, 7]

# COCO 类别 ID 与英文类名映射（仅保留本工程关注的类别）
COCO_NAMES: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# 英文类名 -> 中文显示名（用于统计面板与报告）
CLASS_NAME_CN: Dict[str, str] = {
    "person": "行人",
    "bicycle": "自行车",
    "car": "汽车",
    "motorcycle": "摩托车",
    "bus": "公交车",
    "truck": "卡车",
}

# 行人类别 ID 与车辆类别 ID 集合
PERSON_CLASS_IDS = {0}
VEHICLE_CLASS_IDS = {1, 2, 3, 5, 7}

# 多区域进出记录：命名区域数量上限
ZONE_MAX_COUNT = 8

# 区域类别分组：行人组（含非机动车）/ 机动车组 / 全部
ZONE_CATEGORY_CLASSES: Dict[str, List[str]] = {
    "person": ["person", "bicycle", "motorcycle"],
    "vehicle": ["car", "bus", "truck"],
    "all": ["person", "bicycle", "motorcycle", "car", "bus", "truck"],
}

# 区域类别分组的界面名称
ZONE_CATEGORY_CN: Dict[str, str] = {
    "person": "行人组",
    "vehicle": "机动车组",
    "all": "全部",
}


# --------------------------------------------------------------------------- #
# 各配置段
# --------------------------------------------------------------------------- #
@dataclass
class ModelConfig:
    """模型与推理参数。"""

    weights: str = "models/yolov8n.pt"  # 权重路径，不存在时会尝试按名称自动下载
    imgsz: int = 640                   # 推理分辨率
    conf: float = 0.35                 # 置信度阈值
    iou: float = 0.5                   # NMS 的 IoU 阈值
    device: str = ""                   # 推理设备："" 自动，cpu，0 / 0,1
    classes: List[int] = field(default_factory=lambda: list(DEFAULT_CLASS_IDS))
    half: bool = False                 # 半精度推理（仅 GPU 有效）
    verbose: bool = False              # 是否打印 ultralytics 的逐帧日志


@dataclass
class TrackerConfig:
    """跟踪器参数（默认使用 ByteTrack 完成跨帧 ID 分配）。"""

    config: str = "bytetrack.yaml"  # ultralytics 内置跟踪器配置名，或自定义 yaml 绝对路径
    persist: bool = True            # 跨帧保持跟踪状态（跨帧去重的前提）


@dataclass
class ROIRegionConfig:
    """单个 ROI 多边形区域配置。"""

    name: str = "ROI-1"
    points: List[List[float]] = field(
        default_factory=lambda: [
            [0.05, 0.55],
            [0.95, 0.55],
            [0.95, 0.98],
            [0.05, 0.98],
        ]
    )
    # 是否启用该区域
    enabled: bool = True


@dataclass
class ROIConfig:
    """ROI 计数区域配置。"""

    enabled: bool = True                          # 关闭后等价于「全画面」计数
    draw: bool = True                             # 是否在画面上绘制 ROI 轮廓
    # 推理模式：False=整帧推理后按多边形过滤（默认）；True=按多边形外接矩形裁剪推理
    crop_infer: bool = False
    regions: List[ROIRegionConfig] = field(default_factory=list)
    # zones 联动开关：zones 启用且有区域时，统计范围自动跟随「区域管理」里的区域（并集），
    # 避免旧 ROI 与区域两套范围叠加（画面多出框、区域外目标不计）。
    # False 时保持旧行为：ROI 与 zones 各自独立。
    follow_zones: bool = True
    # zones 生效（统计范围已跟随区域）时，是否仍然单独绘制旧 ROI 轮廓。
    # 默认 False：画面只显示区域管理里配置的区域，框数与区域数一致。
    draw_with_zones: bool = False


@dataclass
class ZoneRegionConfig:
    """单个命名区域配置：多边形 + 独立颜色 + 独立类别筛选。"""

    name: str = "区域"
    points: List[List[float]] = field(default_factory=list)
    # 关注类别分组：person=行人组(person/bicycle/motorcycle) / vehicle=机动车组(car/bus/truck) / all=全部
    category: str = "all"
    # 区域描边与填充色（HEX，如 #22c55e）
    color: str = "#22c55e"
    enabled: bool = True
    # 主区域标记：全系统有且仅有一个。主区域承担计数、拥挤度、热力图与告警，
    # 类别固定为 all；其余区域只做各自的进出记录与分文件夹截图。
    primary: bool = False


@dataclass
class ZonesConfig:
    """多区域进出记录配置（最多 8 个区域，允许相互重叠）。"""

    enabled: bool = True                       # 关闭后不记录任何区域进出事件
    draw: bool = True                          # 是否在画面上绘制区域
    draw_labels: bool = True                   # 是否绘制区域名称标签
    fill_alpha: float = 0.18                   # 半透明填充透明度
    exit_grace_frames: int = 5                 # 目标连续缺失多少帧判定为离开
    dwell_rank_limit: int = 10                 # 停留时长排序取前 N 条
    items: List[ZoneRegionConfig] = field(default_factory=list)


@dataclass
class AlertConfig:
    """阈值告警配置。阈值设为 0 表示该维度不告警。"""

    enabled: bool = True
    metric: str = "current"        # current：画面（ROI 内）当前数量；cumulative：累计计数
    person_threshold: int = 10     # 行人数阈值
    vehicle_threshold: int = 15    # 车辆数阈值
    total_threshold: int = 20      # 总目标数阈值
    cooldown_frames: int = 60      # 同类告警的最小间隔帧数，避免连续刷屏


@dataclass
class OutputConfig:
    """结果导出配置。"""

    dir: str = "output"               # 结果输出目录
    save_csv: bool = True             # 导出事件级 CSV
    save_json: bool = True            # 导出汇总 JSON
    save_frame_stats: bool = True     # 导出逐帧统计 CSV
    save_screenshots: bool = True     # 保存计数 / 告警关键帧截图（不限张数）
    save_video: bool = False          # 是否保存带标注的视频
    video_name: str = "result.mp4"    # 标注视频文件名
    video_fps: float = 0.0            # 0 表示沿用源视频帧率
    show: bool = False                # 是否弹窗实时预览（无显示器环境请保持 False）
    trend_points: int = 200           # 折线趋势图保留的历史点数


@dataclass
class HeatmapConfig:
    """人流车流热力图配置。"""

    enabled: bool = True               # 是否生成热力图
    grid_rows: int = 40                # 纵向网格数
    grid_cols: int = 40                # 横向网格数
    colormap: str = "JET"              # OpenCV 颜色映射名（JET / TURBO / HOT / INFERNO ...）
    alpha: float = 0.5                 # 热力图叠加不透明度（0~1）
    blur: bool = True                  # 渲染时是否做高斯平滑，避免方块感
    png_name: str = "heatmap.png"      # 热力图图片文件名
    matrix_name: str = "heatmap_matrix.csv"  # 原始热力矩阵文件名


@dataclass
class ReportConfig:
    """时段报表配置。"""

    enabled: bool = True          # 是否生成时段报表
    granularity: str = "hour"     # 时间分桶粒度：hour / half_hour / 10min / 5min / minute 或秒数


@dataclass
class TrafficStateConfig:
    """道路拥堵判定配置（交通工程「速度-密度分区」判据）。

    判定不再使用流量，也不再对多项指标加权求和，而是按优先级依次比较三个物理量：
    速度比 R_v、停驶比例 R_s、空间密度 k。
    """

    enabled: bool = True                  # 是否启用拥堵判定（关闭后退回旧的固定阈值告警）
    flow_window_sec: float = 60.0         # 吞吐量统计窗口（秒），同时作为 v0 自适应估计窗口
    # -- 分区判据阈值 --
    speed_ratio_free_min: float = 0.7     # R_v ≥ 0.7 → 畅通
    speed_ratio_light_min: float = 0.5    # 0.5 ≤ R_v < 0.7 → 轻度缓行
    speed_ratio_moderate_min: float = 0.3  # 0.3 ≤ R_v < 0.5 → 中度拥挤；R_v < 0.3 → 严重拥堵
    stop_speed_ratio: float = 0.3         # 低速判定阈值 = stop_speed_ratio · v0
    stop_ratio_severe: float = 0.5        # 停驶比例 R_s > 0.5 → 严重拥堵
    jam_occupancy: float = 0.6            # 空间密度 k > 0.6 → 至少中度拥挤
    # -- 自由流参考速度 v0 --
    v0_mode: str = "auto"                 # auto=窗口分位自适应 / fixed=使用 v0_fixed
    v0_fixed: float = 0.0                 # v0_mode=fixed 时的自由流速度（px/s），需 > 0
    v0_percentile: float = 95.0           # v0_mode=auto 时取窗口内速度分位（默认 95 分位）
    v0_min_px_s: float = 1.0              # v0 下限保护，避免除零
    speed_min_duration: float = 0.5       # 在区时长低于该值不计入速度样本（秒）
    judge_window_sec: float = 3.0         # 判定窗口（秒）：对 v/R_s/k 取窗口均值后再分级，抑制单帧抖动
    # -- 派生指标 --
    queue_enabled: bool = True            # 是否统计排队长度 queue_len
    queue_max_gap_px: float = 120.0       # 同一队列相邻低速车辆允许的最大间距（像素）
    # -- 告警 --
    alert_hold_sec: float = 10.0          # 达到告警等级并持续该秒数才触发告警
    alert_min_level: str = "moderate"     # 触发告警的最低等级：moderate / severe
    cooldown_sec: float = 60.0            # 告警冷却时长（秒），避免刷屏
    enable_legacy_thresholds: bool = False  # 兼容项：是否恢复旧的三档固定阈值告警
    csv_name: str = "traffic_state.csv"   # 逐帧指标 CSV 文件名
    diagram_name: str = "traffic_diagram.png"  # 塞车基本图文件名


@dataclass
class CounterStabilizeConfig:
    """计数稳定化配置（解决「类别抖动导致分车型重复计数」与「换 ID 重复计数」）。

    四项机制：
    1. 轨迹级类别投票：每条轨迹累计各类别置信度（指数衰减），输出稳定类别；
    2. 迟滞切换：挑战类别领先幅度不足 class_switch_margin 时维持当前类别；
    3. 延迟确认计数：连续 confirm_frames 帧在区内且类别稳定才计一次，配合 ROI 边界迟滞；
    4. 跨 ID 缝合：同一物理目标换 ID 后继承旧身份，不重复计数。
    enabled=False 时以上机制全部失效，行为回退到改造前。
    """

    enabled: bool = True                 # 总开关；False 则完全回退到改造前的计数行为
    # -- 类别投票与迟滞 --
    class_vote_decay: float = 0.85       # 各类别置信度累计的指数衰减系数（(0,1)，越小越看重近期观测）
    class_switch_margin: float = 0.15    # 切换类别所需的领先幅度（挑战者 > 当前 × (1 + margin)）
    # -- 延迟确认与 ROI 边界迟滞 --
    confirm_frames: int = 6              # 同一目标连续 N 帧在区内且类别稳定才计数
    roi_enter_frames: int = 3            # 连续 N 帧在区内才确认「进入」
    roi_exit_frames: int = 3             # 连续 N 帧在区外才确认「离开」
    # -- 跨 ID 缝合 --
    stitch_enabled: bool = True          # 是否启用跨 ID 缝合去重
    stitch_gap_sec: float = 1.5          # 允许缝合的最大时间间隔（秒）
    stitch_dist_ratio: float = 1.5       # 中心点位移上限 = 该比例 × 目标框宽度
    stitch_size_min: float = 0.7         # 新旧框面积比下限（旧/新）
    stitch_size_max: float = 1.4         # 新旧框面积比上限（旧/新）
    class_compat_groups: List[List[str]] = field(
        default_factory=lambda: [["bus", "truck"]]  # 同组类别视为可互换，允许缝合
    )


@dataclass
class AppConfig:
    """工程总配置。"""

    source: str = "0"       # 输入源：视频文件路径 / 摄像头编号 / 图片目录
    max_frames: int = 0     # 最大处理帧数，0 表示不限制
    log_level: str = "INFO"

    model: ModelConfig = field(default_factory=ModelConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    roi: ROIConfig = field(default_factory=ROIConfig)
    zones: ZonesConfig = field(default_factory=ZonesConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    heatmap: HeatmapConfig = field(default_factory=HeatmapConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    traffic_state: TrafficStateConfig = field(default_factory=TrafficStateConfig)
    counter_stabilize: CounterStabilizeConfig = field(default_factory=CounterStabilizeConfig)
    # 旧 roi.regions 是否被自动迁移成主区域（True 时 GUI 会把迁移结果写回 config.yaml 并补注释）
    primary_migrated: bool = False


# --------------------------------------------------------------------------- #
# 加载与校验
# --------------------------------------------------------------------------- #
def _deep_update(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并字典，patch 中的值覆盖 base。"""
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _build(cls, data: Any):
    """按 dataclass 字段过滤字典后构造实例，避免 YAML 中多余字段导致报错。"""
    if not isinstance(data, dict):
        return cls()
    valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
    kwargs = {k: v for k, v in data.items() if k in valid_keys}
    return cls(**kwargs)


def resolve_path(path_str: str, base: Path = PROJECT_ROOT) -> Path:
    """把可能是相对路径的配置解析为绝对路径（以工程根目录为基准）。"""
    path = Path(os.path.expanduser(str(path_str)))
    if not path.is_absolute():
        path = base / path
    return path


def _parse_roi_regions(raw_regions: Any) -> List[ROIRegionConfig]:
    """解析 YAML 中的 ROI 区域列表，兼容 dict / 纯点列表两种写法。"""
    regions: List[ROIRegionConfig] = []
    if not raw_regions:
        return regions
    for index, item in enumerate(raw_regions, start=1):
        if isinstance(item, dict):
            points = item.get("points") or []
            regions.append(
                ROIRegionConfig(
                    name=str(item.get("name") or f"ROI-{index}"),
                    points=[[float(p[0]), float(p[1])] for p in points],
                    enabled=bool(item.get("enabled", True)),
                )
            )
        elif isinstance(item, (list, tuple)):
            regions.append(
                ROIRegionConfig(
                    name=f"ROI-{index}",
                    points=[[float(p[0]), float(p[1])] for p in item],
                )
            )
    return regions


def _enforce_primary_items(items: Sequence[ZoneRegionConfig],
                           promote_first: bool = False) -> List[ZoneRegionConfig]:
    """保证「最多一个主区域」，并把主区域类别固定为 all。

    - 多个 primary 时只保留最靠前的一个，其余降级为附加区域；
    - ``promote_first=True`` 且一个 primary 都没有时，把第一个区域提升为主区域；
    - 主区域承担计数/拥挤度/热力图/告警，类别必须是 all，其余区域类别保持不变。
    """
    result = list(items)
    primary_index: Optional[int] = None
    for index, item in enumerate(result):
        if not bool(getattr(item, "primary", False)):
            continue
        if primary_index is None:
            primary_index = index
        else:
            item.primary = False
    if primary_index is None and promote_first and result:
        primary_index = 0
    for index, item in enumerate(result):
        if index == primary_index:
            item.primary = True
            item.category = "all"
        else:
            item.primary = False
    return result


def primary_zone_item(items: Sequence[ZoneRegionConfig]) -> Optional[ZoneRegionConfig]:
    """返回主区域配置（primary=True 的第一条），无主区域时返回 None。"""
    for item in items or []:
        if bool(getattr(item, "primary", False)):
            return item
    return None


def _parse_zones(raw_zones: Any) -> List[ZoneRegionConfig]:
    """解析多区域配置，兼容多种写法。

    * 旧写法 1：``zones: {items: [...]}``（本工程约定的字段名）；
    * 旧写法 2：``zones: {regions: [...]}``（与 roi 段同名，方便迁移）；
    * 简化写法：``zones: [...]`` 直接给区域列表。

    每个区域既可以是 dict（name/points/category/color/enabled/primary），也可以是纯点列表。
    """
    items: Any = raw_zones
    if isinstance(raw_zones, dict):
        items = raw_zones.get("items")
        if items is None:
            items = raw_zones.get("regions")
    zones: List[ZoneRegionConfig] = []
    if not items:
        return zones
    for index, item in enumerate(items, start=1):
        if isinstance(item, dict):
            raw_points = item.get("points") or []
            zones.append(
                ZoneRegionConfig(
                    name=str(item.get("name") or f"区域{index}"),
                    points=[[float(p[0]), float(p[1])] for p in raw_points],
                    category=str(item.get("category") or item.get("classes_group") or "all"),
                    color=str(item.get("color") or "#22c55e"),
                    enabled=bool(item.get("enabled", True)),
                    primary=bool(item.get("primary", False)),
                )
            )
        elif isinstance(item, (list, tuple)):
            zones.append(
                ZoneRegionConfig(
                    name=f"区域{index}",
                    points=[[float(p[0]), float(p[1])] for p in item],
                )
            )
    return _enforce_primary_items(zones)


def _resolve_primary(roi: ROIConfig, zones: ZonesConfig) -> Tuple[List[ZoneRegionConfig], bool]:
    """确定全系统唯一的「主区域」，必要时把旧 ``roi.regions`` 迁移过来。

    唯一主区域模型：
    * 主区域（primary=True，类别固定 all）承担计数、拥挤度、热力图与告警；
    * 其余区域是附加区域，只做各自的进出记录（zone_events / zone_summary）与分文件夹截图。

    返回 ``(items, migrated)``；``migrated=True`` 表示配置需要写回 config.yaml：
    既包括「旧 ROI 被迁移成主区域」，也包括「已有区域但没有 primary 标记，
    由第一个区域补位为主区域」，GUI 负责写回并补充注释。
    """
    items = _enforce_primary_items(zones.items)
    if primary_zone_item(items):
        zones.items = items
        return items, False
    if items:
        # 已有区域但都没标记主区域：由第一个区域补位承担主区域职责，并写回标记
        zones.items = _enforce_primary_items(items, promote_first=True)
        return zones.items, True
    # zones 里没有任何区域：把旧 roi.regions 的首个有效区域迁移为唯一主区域
    legacy = [region for region in (roi.regions or []) if len(region.points) >= 3]
    if not legacy:
        zones.items = items
        return items, False
    source = legacy[0]
    migrated_primary = ZoneRegionConfig(
        name=str(source.name or "主区域"),
        points=[[float(p[0]), float(p[1])] for p in source.points],
        category="all",
        enabled=True,
        primary=True,
    )
    zones.items = [migrated_primary]
    zones.enabled = True
    return zones.items, True


def load_config(config_path: Optional[str] = None,
                 overrides: Optional[Dict[str, Any]] = None) -> AppConfig:
    """加载配置文件并应用覆盖项。

    Args:
        config_path: YAML 配置文件路径，为空或文件不存在时使用内置默认配置。
        overrides: 形如 {"model": {"imgsz": 480}} 或 {"source": "xxx.mp4"} 的覆盖项。

    Returns:
        校验后的 AppConfig 实例。
    """
    raw: Dict[str, Any] = {}
    if config_path:
        cfg_file = resolve_path(config_path)
        if cfg_file.is_file():
            # 显式按 UTF-8 读取（utf-8-sig 同时兼容带/不带 BOM 的文件），
            # 避免依赖系统默认编码（Windows 中文环境为 cp936/GBK）导致乱码或解码失败。
            cfg_bytes = cfg_file.read_bytes()
            try:
                cfg_text = cfg_bytes.decode("utf-8-sig")
            except UnicodeDecodeError:
                logging.getLogger("traffic").warning(
                    "配置文件不是 UTF-8 编码，已按 GBK 兼容读取，建议另存为 UTF-8：%s", cfg_file)
                cfg_text = cfg_bytes.decode("gbk", errors="replace")
            loaded = yaml.safe_load(cfg_text) or {}
            if isinstance(loaded, dict):
                raw = loaded
        else:
            logging.getLogger("traffic").warning("配置文件不存在，使用内置默认配置: %s", cfg_file)

    if overrides:
        _deep_update(raw, overrides)

    cfg = AppConfig(
        source=str(raw.get("source", AppConfig.source)),
        max_frames=int(raw.get("max_frames", 0) or 0),
        log_level=str(raw.get("log_level", "INFO")),
        model=_build(ModelConfig, raw.get("model")),
        tracker=_build(TrackerConfig, raw.get("tracker")),
        roi=_build(ROIConfig, raw.get("roi")),
        zones=_build(ZonesConfig, raw.get("zones")),
        alert=_build(AlertConfig, raw.get("alert")),
        output=_build(OutputConfig, raw.get("output")),
        heatmap=_build(HeatmapConfig, raw.get("heatmap")),
        report=_build(ReportConfig, raw.get("report")),
        traffic_state=_build(TrafficStateConfig, raw.get("traffic_state")),
        counter_stabilize=_build(CounterStabilizeConfig, raw.get("counter_stabilize")),
    )

    # ROI 区域单独解析，兼容多种书写格式
    cfg.roi.regions = _parse_roi_regions(raw.get("roi", {}).get("regions") if isinstance(raw.get("roi"), dict) else [])

    # 多区域进出记录：区域列表单独解析，兼容 items / regions / 纯列表三种写法
    cfg.zones.items = _parse_zones(raw.get("zones"))

    # 「唯一主区域」收敛：多个 primary 只留最靠前的一个并强制类别 all；
    # 若 zones 无区域则把旧 roi.regions 迁移为唯一主区域（roi 段此后仅兼容兜底）。
    cfg.zones.items, cfg.primary_migrated = _resolve_primary(cfg.roi, cfg.zones)

    validate_config(cfg)
    return cfg


def validate_config(cfg: AppConfig) -> None:
    """参数校验：非法值直接抛 ValueError，避免运行到一半才报错。"""
    if not isinstance(cfg.model.imgsz, int) or cfg.model.imgsz <= 0:
        raise ValueError(f"model.imgsz 必须为正整数，当前为 {cfg.model.imgsz}")
    if not 0.0 < float(cfg.model.conf) <= 1.0:
        raise ValueError(f"model.conf 必须位于 (0, 1] 区间，当前为 {cfg.model.conf}")
    if not 0.0 < float(cfg.model.iou) <= 1.0:
        raise ValueError(f"model.iou 必须位于 (0, 1] 区间，当前为 {cfg.model.iou}")

    cfg.model.classes = [int(c) for c in cfg.model.classes] or list(DEFAULT_CLASS_IDS)
    unknown = [c for c in cfg.model.classes if c not in COCO_NAMES]
    if unknown:
        raise ValueError(
            f"model.classes 中存在本工程不支持的类别 ID {unknown}，"
            f"可选值: {sorted(COCO_NAMES)}"
        )

    if cfg.alert.metric not in ("current", "cumulative"):
        raise ValueError("alert.metric 仅支持 current / cumulative")
    if cfg.alert.cooldown_frames < 0:
        raise ValueError("alert.cooldown_frames 不能为负数")

    for region in cfg.roi.regions:
        if len(region.points) < 3:
            raise ValueError(f"ROI 区域 {region.name} 至少需要 3 个顶点，当前 {len(region.points)} 个")

    # 多区域配置校验
    # 主区域唯一性兜底：有区域但都没标记主区域时由第一个承担，主区域类别强制 all
    cfg.zones.items = _enforce_primary_items(cfg.zones.items, promote_first=bool(cfg.zones.items))
    primaries = [zone for zone in cfg.zones.items if zone.primary]
    if len(primaries) > 1:
        raise ValueError(f"全系统只允许一个主区域，当前有 {len(primaries)} 个")
    if primaries and str(primaries[0].category) != "all":
        raise ValueError(f"主区域 {primaries[0].name} 的类别必须是 all，当前为 {primaries[0].category}")
    if len(cfg.zones.items) > ZONE_MAX_COUNT:
        raise ValueError(f"区域数量最多 {ZONE_MAX_COUNT} 个，当前 {len(cfg.zones.items)} 个")
    for zone in cfg.zones.items:
        if not zone.enabled:
            continue
        if len(zone.points) < 3:
            raise ValueError(f"区域 {zone.name} 至少需要 3 个顶点，当前 {len(zone.points)} 个")
        if str(zone.category) not in ("person", "vehicle", "all"):
            raise ValueError(f"区域 {zone.name} 的类别分组仅支持 person/vehicle/all，当前为 {zone.category}")
    if int(cfg.zones.exit_grace_frames) < 1:
        raise ValueError(f"zones.exit_grace_frames 必须大于等于 1，当前为 {cfg.zones.exit_grace_frames}")

    # 热力图配置校验
    if not isinstance(cfg.heatmap.grid_rows, int) or cfg.heatmap.grid_rows <= 0:
        raise ValueError(f"heatmap.grid_rows 必须为正整数，当前为 {cfg.heatmap.grid_rows}")
    if not isinstance(cfg.heatmap.grid_cols, int) or cfg.heatmap.grid_cols <= 0:
        raise ValueError(f"heatmap.grid_cols 必须为正整数，当前为 {cfg.heatmap.grid_cols}")
    if not 0.0 <= float(cfg.heatmap.alpha) <= 1.0:
        raise ValueError(f"heatmap.alpha 必须位于 [0, 1] 区间，当前为 {cfg.heatmap.alpha}")

    # 时段报表粒度校验（延迟导入，避免模块循环依赖）
    from .report import resolve_granularity

    name, seconds, filename = resolve_granularity(cfg.report.granularity)
    cfg.report.granularity = name
    LOGGER.debug("时段报表粒度: %s（%d 秒，产物 %s）", name, seconds, filename)

    # 拥堵判定配置校验（速度-密度分区判据）
    ts = cfg.traffic_state
    if float(ts.flow_window_sec) <= 0:
        raise ValueError(f"traffic_state.flow_window_sec 必须大于 0，当前为 {ts.flow_window_sec}")
    # 兼容旧配置：残留的加权指数字段不再参与判定，仅提示不报错
    legacy_keys = ("w_occupancy", "w_speed", "w_dwell", "occupancy_ref",
                   "speed_free", "speed_percentile", "dwell_max",
                   "level_free_max", "level_light_max", "level_moderate_max")
    for legacy_key in legacy_keys:
        if hasattr(ts, legacy_key):
            LOGGER.warning("traffic_state.%s 为旧版加权指数参数，已废弃并被忽略", legacy_key)
    ratios = (float(ts.speed_ratio_moderate_min), float(ts.speed_ratio_light_min),
              float(ts.speed_ratio_free_min))
    if not all(0.0 < value < 1.0 for value in ratios):
        raise ValueError(f"traffic_state 的速度比阈值需位于 (0, 1) 区间，当前为 {ratios}")
    if not ratios[0] < ratios[1] < ratios[2]:
        raise ValueError(
            f"traffic_state 的速度比阈值必须满足 moderate < light < free，当前为 {ratios}"
        )
    if not 0.0 < float(ts.stop_speed_ratio) <= 1.0:
        raise ValueError(f"traffic_state.stop_speed_ratio 需位于 (0, 1]，当前为 {ts.stop_speed_ratio}")
    if not 0.0 < float(ts.stop_ratio_severe) <= 1.0:
        raise ValueError(f"traffic_state.stop_ratio_severe 需位于 (0, 1]，当前为 {ts.stop_ratio_severe}")
    if not 0.0 < float(ts.jam_occupancy) <= 1.0:
        raise ValueError(f"traffic_state.jam_occupancy 需位于 (0, 1]，当前为 {ts.jam_occupancy}")
    if str(ts.v0_mode) not in ("auto", "fixed"):
        raise ValueError(f"traffic_state.v0_mode 仅支持 auto / fixed，当前为 {ts.v0_mode}")
    if str(ts.v0_mode) == "fixed" and float(ts.v0_fixed) <= 0:
        raise ValueError(f"v0_mode=fixed 时 traffic_state.v0_fixed 必须大于 0，当前为 {ts.v0_fixed}")
    if not 1.0 <= float(ts.v0_percentile) <= 100.0:
        raise ValueError(f"traffic_state.v0_percentile 需位于 [1, 100]，当前为 {ts.v0_percentile}")
    if float(ts.v0_min_px_s) <= 0:
        raise ValueError(f"traffic_state.v0_min_px_s 必须大于 0，当前为 {ts.v0_min_px_s}")
    if float(ts.speed_min_duration) < 0:
        raise ValueError(f"traffic_state.speed_min_duration 不能为负数，当前为 {ts.speed_min_duration}")
    if float(ts.judge_window_sec) < 0:
        raise ValueError(f"traffic_state.judge_window_sec 不能为负数，当前为 {ts.judge_window_sec}")
    if float(ts.queue_max_gap_px) <= 0:
        raise ValueError(f"traffic_state.queue_max_gap_px 必须大于 0，当前为 {ts.queue_max_gap_px}")
    if float(ts.alert_hold_sec) < 0:
        raise ValueError(f"traffic_state.alert_hold_sec 不能为负数，当前为 {ts.alert_hold_sec}")
    if float(ts.cooldown_sec) < 0:
        raise ValueError(f"traffic_state.cooldown_sec 不能为负数，当前为 {ts.cooldown_sec}")
    if str(ts.alert_min_level) not in ("free", "light", "moderate", "severe"):
        raise ValueError(f"traffic_state.alert_min_level 仅支持 free / light / moderate / severe，当前为 {ts.alert_min_level}")

    # 计数稳定化配置校验
    cs = cfg.counter_stabilize
    if not 0.0 < float(cs.class_vote_decay) <= 1.0:
        raise ValueError(f"counter_stabilize.class_vote_decay 需位于 (0, 1]，当前为 {cs.class_vote_decay}")
    if float(cs.class_switch_margin) < 0:
        raise ValueError(f"counter_stabilize.class_switch_margin 不能为负数，当前为 {cs.class_switch_margin}")
    if int(cs.confirm_frames) < 1:
        raise ValueError(f"counter_stabilize.confirm_frames 必须 ≥ 1，当前为 {cs.confirm_frames}")
    if int(cs.roi_enter_frames) < 1 or int(cs.roi_exit_frames) < 1:
        raise ValueError(
            f"counter_stabilize.roi_enter_frames / roi_exit_frames 必须 ≥ 1，"
            f"当前为 {cs.roi_enter_frames} / {cs.roi_exit_frames}"
        )
    if float(cs.stitch_gap_sec) < 0:
        raise ValueError(f"counter_stabilize.stitch_gap_sec 不能为负数，当前为 {cs.stitch_gap_sec}")
    if float(cs.stitch_dist_ratio) <= 0:
        raise ValueError(f"counter_stabilize.stitch_dist_ratio 必须大于 0，当前为 {cs.stitch_dist_ratio}")
    if not 0.0 < float(cs.stitch_size_min) <= 1.0 <= float(cs.stitch_size_max):
        raise ValueError(
            f"counter_stabilize.stitch_size_min/max 需满足 0 < min ≤ 1 ≤ max，"
            f"当前为 {cs.stitch_size_min} / {cs.stitch_size_max}"
        )
    # 兼容 YAML 中的单层简写：class_compat_groups: [[bus, truck]] 已正确；若误写为 ["bus","truck"] 则包一层
    groups: List[List[str]] = []
    for group in cs.class_compat_groups or []:
        if isinstance(group, str):
            groups.append([group])
        elif isinstance(group, (list, tuple)):
            groups.append([str(item) for item in group])
    cs.class_compat_groups = groups
    known_names = set(COCO_NAMES.values())
    for group in cs.class_compat_groups:
        unknown_cls = [name for name in group if name not in known_names]
        if unknown_cls:
            LOGGER.warning("counter_stabilize.class_compat_groups 中存在未知类名 %s，已忽略该项", unknown_cls)


def active_class_names(cfg: AppConfig) -> List[str]:
    """返回本次任务实际关注的英文类名列表（顺序与类别 ID 一致）。"""
    return [COCO_NAMES[c] for c in sorted(cfg.model.classes)]


def describe_config(cfg: AppConfig) -> str:
    """把配置整理成一段可打印的摘要文本，便于启动时确认参数。"""
    roi_desc = "全画面"
    if cfg.roi.enabled and cfg.roi.regions:
        roi_desc = "；".join(
            f"{r.name}({len(r.points)}点)" for r in cfg.roi.regions if r.enabled
        ) or "全画面"

    alert_desc = "关闭"
    if cfg.alert.enabled:
        alert_desc = (
            f"行人>{cfg.alert.person_threshold} / 车辆>{cfg.alert.vehicle_threshold} / "
            f"总数>{cfg.alert.total_threshold}（{cfg.alert.metric}）"
        )

    heatmap_desc = "关闭"
    if cfg.heatmap.enabled:
        heatmap_desc = f"{cfg.heatmap.grid_rows}x{cfg.heatmap.grid_cols} 网格（{cfg.heatmap.colormap}）"

    report_desc = "关闭"
    if cfg.report.enabled:
        report_desc = f"按 {cfg.report.granularity} 聚合"

    ts = cfg.traffic_state
    state_desc = "关闭（使用固定阈值告警）"
    if ts.enabled:
        v0_desc = (f"固定 {ts.v0_fixed:g}px/s" if str(ts.v0_mode) == "fixed"
                   else f"窗口 {ts.flow_window_sec:g}s 内 {ts.v0_percentile:g} 分位")
        state_desc = (
            f"分区判据 速度-密度 | 自由流 v0 {v0_desc} | "
            f"R_v 阈值 free≥{ts.speed_ratio_free_min:g} / light≥{ts.speed_ratio_light_min:g} / "
            f"moderate≥{ts.speed_ratio_moderate_min:g} | 停驶 R_s>{ts.stop_ratio_severe:g} 严重 | "
            f"密度 k>{ts.jam_occupancy:g} 中度 | 排队 {'开' if ts.queue_enabled else '关'} | "
            f"告警 >={ts.alert_min_level} 持续 {ts.alert_hold_sec:g}s（冷却 {ts.cooldown_sec:g}s）"
        )

    cs = cfg.counter_stabilize
    if cs.enabled:
        stabilize_desc = (
            f"投票衰减 {cs.class_vote_decay:g} / 切换裕度 {cs.class_switch_margin:g} | "
            f"确认 {cs.confirm_frames} 帧 | ROI 进入 {cs.roi_enter_frames} / 离开 {cs.roi_exit_frames} 帧 | "
            f"缝合 {'开' if cs.stitch_enabled else '关'}"
            f"（间隔≤{cs.stitch_gap_sec:g}s，位移≤{cs.stitch_dist_ratio:g}×框宽，面积比 "
            f"{cs.stitch_size_min:g}~{cs.stitch_size_max:g}）"
        )
    else:
        stabilize_desc = "关闭（回退到改造前计数行为）"

    zones_desc = "关闭（不做区域进出记录）"
    zone_items = [item for item in cfg.zones.items if item.enabled]
    if cfg.zones.enabled and zone_items:
        zones_desc = "；".join(
            f"{'★主区域 ' if item.primary else ''}{item.name}"
            f"[{ZONE_CATEGORY_CN.get(str(item.category), item.category)}/{len(item.points)}点]"
            for item in zone_items
        )

    return (
        f"输入源={cfg.source} | 模型={cfg.model.weights} | imgsz={cfg.model.imgsz} | "
        f"conf={cfg.model.conf} | iou={cfg.model.iou} | 设备={cfg.model.device or 'auto'}\n"
        f"类别={active_class_names(cfg)}\n"
        f"ROI={roi_desc} | 跟踪器={cfg.tracker.config}\n"
        f"多区域进出={zones_desc}\n"
        f"告警={alert_desc} | 输出目录={cfg.output.dir}\n"
        f"热力图={heatmap_desc} | 时段报表={report_desc}\n"
        f"拥挤度={state_desc}\n"
        f"计数稳定化={stabilize_desc}"
    )
