---
AIGC:
    Label: "1"
    ContentProducer: 001191440300708461136T1XGW3
    ProduceID: c1d7fdc98d8c1cd80a64de061b82d532_d0bb7c1ce94b11f1961f525400f8a581
    ReservedCode1: 1HDZt87fEDaEKbJ+8sTbI9gJeO2hImHhVbsDsScqM0uROcmIuq8NGluwLFYUmtxCQLwqG2RJMW3lyOJySNAdGXDSqX2NZhGAXac7Ix/An1HqzHzJ+mTvCB2SYxpj9eUNrLtFqCXRYh7cu2d7DiDLRBO/1JXcGx5NxN5fp1UucvjGjguZ0H/UekY8U70=
    ContentPropagator: 001191440300708461136T1XGW3
    PropagateID: c1d7fdc98d8c1cd80a64de061b82d532_d0bb7c1ce94b11f1961f525400f8a581
    ReservedCode2: 1HDZt87fEDaEKbJ+8sTbI9gJeO2hImHhVbsDsScqM0uROcmIuq8NGluwLFYUmtxCQLwqG2RJMW3lyOJySNAdGXDSqX2NZhGAXac7Ix/An1HqzHzJ+mTvCB2SYxpj9eUNrLtFqCXRYh7cu2d7DiDLRBO/1JXcGx5NxN5fp1UucvjGjguZ0H/UekY8U70=
---



---
AIGC:
    Label: "1"
    ContentProducer: 001191440300708461136T1XGW3
    ProduceID: c1d7fdc98d8c1cd80a64de061b82d532_3290804ce80911f1961f525400f8a581
    ReservedCode1: TMWvtR7RsuHQDdfn9OU4AUxqvZOh7dLaMXl1AVcYZDeSvjnHLiJNCgkfq2A9Y5yDFEYwlagMRNDXd/uLLZSAu/0U8WTcmelcgRcZPVr66z468n31dYdTyaqKnyup1ktw4ZBa/oNv/6ch6iuQuSaVq9m6C4W7eCd9L6UbCfj2dGSZi9AVHrVPP7jygfA=
    ContentPropagator: 001191440300708461136T1XGW3
    PropagateID: c1d7fdc98d8c1cd80a64de061b82d532_3290804ce80911f1961f525400f8a581
    ReservedCode2: TMWvtR7RsuHQDdfn9OU4AUxqvZOh7dLaMXl1AVcYZDeSvjnHLiJNCgkfq2A9Y5yDFEYwlagMRNDXd/uLLZSAu/0U8WTcmelcgRcZPVr66z468n31dYdTyaqKnyup1ktw4ZBa/oNv/6ch6iuQuSaVq9m6C4W7eCd9L6UbCfj2dGSZi9AVHrVPP7jygfA=
---

# YOLOv8 人流/车流监控统计系统

基于 **YOLOv8 + ByteTrack** 的视频人流/车流统计工程：支持本地视频与摄像头实时检测，通过 ROI 多边形区域限定统计范围，利用跟踪 ID 完成跨帧去重计数，并在画面上实时显示统计面板、折线趋势与超阈值告警，最终把结果导出为 CSV / JSON / 关键帧截图 / 标注视频。

工程可直接在 PyCharm 中打开运行，也可使用命令行调用。

---

## 一、功能特性

| 序号 | 功能 | 说明 |
| --- | --- | --- |
| 1 | 多源输入 | 本地视频文件（mp4/avi/mov/mkv 等）与摄像头实时画面；输入目录时自动选取第一个视频 |
| 2 | 目标检测 | YOLOv8 检测 person / bicycle / car / motorcycle / bus / truck 六类目标 |
| 3 | ROI 区域计数 | 支持一个或多个多边形区域，仅统计**中心点落在区域内**的目标；支持归一化坐标与像素坐标 |
| 4 | 追踪去重计数 | 基于 ByteTrack 为每个目标分配跨帧稳定的 `track_id`，同一轨迹首次进入 ROI 才计 1 次，杜绝重复计数 |
| 5 | 实时统计面板 | 画面内显示帧号、FPS、活跃轨迹数、累计进入数、当前在区数、各类别累计/当前数量 |
| 6 | 折线趋势图 | 画面右下角实时绘制「总数 / 行人 / 车辆」累计计数曲线 |
| 7 | 拥堵等级告警 | 采用交通工程**速度-密度分区判据**：主判据速度比 `R_v = v / v0`、修正判据停驶比例 `R_s`、约束判据归一化密度 `k`，按优先级依次判定 free / light / moderate / severe 四档（不做加权求和），按**持续时长**触发告警；**流量仅作吞吐量参考、不参与判定**；原三档固定阈值告警保留为可开关的兼容模式（默认关闭） |
| 8 | 结果导出 | `events.csv` 事件明细、`frame_stats.csv` 逐帧统计、`summary.json` 汇总、关键帧截图、可选标注视频 |
| 9 | 参数可配 | 命令行与 `config.yaml` 双重配置：imgsz、置信度、IoU、设备、ROI 坐标、阈值、输出开关等 |
| 10 | 快速验证 | `--max-frames N` 限制帧数，适合部署前冒烟测试 |
| 11 | 人流车流热力图 | 按可配置网格（默认 40×40）累计目标中心点落入次数，**仅统计 ROI 内目标**；用 numpy + `cv2.applyColorMap` 生成彩色热力图并半透明叠加到参考帧，输出 `heatmap.png` 与原始矩阵 `heatmap_matrix.csv`（无需 matplotlib） |
| 12 | 时段报表 | 按小时（可切 30 分钟 / 10 分钟 / 5 分钟 / 1 分钟 / 自定义秒数）聚合，输出 `hourly_report.csv`：行人累计、车辆累计、目标总数、峰值人数、峰值车辆数、平均帧率，摘要同时并入 `summary.json` |
| 13 | 拥堵逐帧明细 | 每帧写入 `traffic_state.csv`：空间密度 k、平均速度 v、自由流参考速度 v0、速度比 R_v、停驶比例 R_s、吞吐量参考流量（行人/车辆/合计）、旅行时间指数 TTI、排队长度、在区目标数、等级；另生成塞车基本图 `traffic_diagram.png`（左图 k-v 分区散点、右图 q-k 曲线含峰值与右支下降区）。`summary.json` 追加各等级持续秒数与占比、v0 及来源、R_v / R_s / k 统计、TTI 与排队峰值、吞吐量峰值、等级切换次数 |

---

## 二、目录结构

```
D:\yolo_traffic_monitor\
├── main.py                 # 命令行入口（PyCharm 可直接运行）
├── 启动系统.bat            # 图形界面版一键启动（双击打开界面）
├── 启动系统-命令行.bat     # 命令行版一键启动（保留原有用法，含摄像头模式）
├── 启动系统-摄像头.bat     # 摄像头命令行快捷启动（等价 --source 0）
├── config.yaml             # 主配置文件（模型、ROI、告警、输出）
├── requirements.txt        # 依赖清单
├── README.md               # 使用说明（本文件）
├── models\
│   └── yolov8n.pt          # YOLOv8 权重（可替换为 s/m/l/x 或自训练模型）
├── src\
│   ├── __init__.py         # 包初始化
│   ├── config.py           # 配置定义、加载、校验
│   ├── roi.py              # ROI 多边形解析、点包含判定、绘制
│   ├── detector.py         # YOLOv8 检测 + ByteTrack 跟踪封装
│   ├── counter.py          # 跨帧去重计数与统计
│   ├── traffic_state.py    # 拥堵判定：速度-密度分区判据（R_v / R_s / k）、v0 估计、TTI 与排队长度
│   ├── alert.py            # 拥堵等级持续告警（旧三档阈值保留为开关项）
│   ├── heatmap.py          # 人流车流热力图：网格累计、伪彩渲染、矩阵导出
│   ├── report.py           # 时段报表：按时间分桶聚合、CSV 导出
│   ├── visualizer.py       # 检测框、统计面板、折线趋势、告警条
│   ├── exporter.py         # CSV / JSON / 截图 / 视频导出
│   ├── pipeline.py         # 主流程编排
│   └── gui.py              # tkinter 图形界面（控制面板 + 双画面 + 记录表）
├── tools\
│   └── selftest_logic.py   # 离线自检脚本（不依赖模型与视频，验证 ROI/去重计数/告警逻辑）
├── logs\
│   └── gui.log             # 图形界面运行日志（出错时优先看这里）
└── output\                 # 运行结果（每次运行自动新建 run_时间戳 子目录）
    └── run_20261124_153000\
        ├── events.csv
        ├── frame_stats.csv
        ├── summary.json
        ├── heatmap.png         # 热力图叠加图（开启 heatmap 时生成）
        ├── heatmap_matrix.csv  # 原始热力矩阵（40×40 网格计数）
        ├── hourly_report.csv   # 时段报表（按小时聚合）
        ├── traffic_state.csv   # 逐帧判据明细（k/v/v0/R_v/R_s/流量参考/TTI/排队/等级）
        ├── result.mp4          # 开启 --save-video 时生成
        └── screenshots\        # 关键帧截图
```

---

## 三、环境准备

```powershell
# 1. 创建/激活虚拟环境（示例使用 conda 环境 anq）
conda activate anq

# 2. 安装依赖
cd D:\yolo_traffic_monitor
pip install -r requirements.txt
```

- 已自带 `models/yolov8n.pt`，无需联网下载；如需更高精度可换成 `yolov8s.pt` / `yolov8m.pt`。
- GPU 推理需安装对应 CUDA 版本的 torch；没有 GPU 时把 `model.device` 设为 `cpu` 或留空自动选择。

---

## 四、快速开始

### 图形界面启动（推荐，双击即可）

双击工程根目录下的 **`启动系统.bat`**（或命令行执行 `python -m src.gui`），打开图形界面：

- **左侧控制面板**
  - 步骤01 选择输入：`导入视频` / `摄像头` / `视频文件夹` 三个按钮，三者互斥，选中后下方显示当前输入源路径；
  - 步骤02 识别设置：`运行设备`（自动选择 / CPU / GPU0）、`最低置信度`、`imgsz 推理分辨率`、`行人阈值` / `车辆阈值` / `总数阈值`（旧三档兼容项，填 0 表示该维度不告警）；
  - 步骤03 输出设置：`选择保存目录` 并显示当前路径，勾选 `保存标注视频`、`保存关键帧截图`；
  - 底部操作按钮：`开始识别` / `暂停` / `停止` / `打开结果目录`。
- **中间主工作区**：左「原始画面」、右「识别结果」（叠加检测框、ROI 轮廓与统计数字）。
**拥堵状态条**：左侧为**拥堵等级大字**（畅通绿 / 轻度缓行黄 / 中度拥挤橙 / 严重拥堵红），下方显示速度比 R_v、停驶比例 R_s 与在区目标数；右侧主位是分区判据三块指标 `速度比 R_v`、`停驶比例 R_s`、`空间密度 k`，并附 `旅行时间指数 TTI` 与 `排队长度`；`流量`（含行人·车辆拆分）移入辅助区，明确标注「吞吐量参考 · 不参与判定」。
**状态栏**：当前人数、当前车辆数、累计目标、处理帧率、FPS、耗时、进度与运行状态。
**检测记录表格**：时间、事件、类别、数量、截图路径；拥堵等级切换时额外插入一条拥堵等级行（如轻度缓行→中度拥挤），数量列显示速度比 R_v，双击打开截图。

说明：

1. 界面参数在点击「开始识别」时组装成配置传入原有 `pipeline`，只作用于本次运行，不改写 `config.yaml`；输出目录由界面选择决定，每次运行自动新建 `run_时间戳` 子目录。
2. 摄像头选中后若本机无可用设备，界面会弹出提示并把状态栏改为失败信息，**不会崩溃**，可切回视频文件继续使用。
3. 界面运行日志写入 `logs\gui.log`，出现异常先看该文件。
4. 无人值守验证（不点界面即可确认窗口能否正常创建）：

```powershell
python -m src.gui --self-test 5
python -m src.gui --self-test 60 --auto-source samples\demo_traffic.mp4 --auto-frames 40
```

5. 原命令行启动方式保留在 **`启动系统-命令行.bat`**（用法与旧版 `启动系统.bat` 完全一致：双击处理演示视频、拖入视频、附加参数透传；摄像头模式加 `--source 0`，也可直接使用 `启动系统-摄像头.bat`）。

### 1. 处理本地视频

```powershell
python main.py --source D:\videos\street.mp4
```

结果全部写入 `output\run_时间戳\`，终端会打印中文统计报告。

### 2. 摄像头实时统计（需显示器）

```powershell
python main.py --source 0 --show
```

### 3. 快速冒烟验证（只跑 100 帧）

```powershell
python main.py --source D:\videos\street.mp4 --max-frames 100
```

### 4. 自定义 ROI 与告警阈值

```powershell
python main.py --source D:\videos\street.mp4 ^
  --roi "0.10,0.50;0.90,0.50;0.90,0.95;0.10,0.95" ^
  --person-threshold 5 --vehicle-threshold 8 --total-threshold 12
```

ROI 坐标支持归一化值（0~1）或像素值，多个顶点用 `;` 分隔。

### 5. 离线自检（不加载模型，秒级完成）

```powershell
python tools\selftest_logic.py
```

该脚本不读取视频、不加载权重，只校验三块核心逻辑：ROI 归一化/关闭退化/多区域判定、同一轨迹跨帧只计一次的去重计数、阈值告警的触发与冷却。改动 `counter.py` 或 `alert.py` 后建议先跑它，比跑完整视频更快定位问题。正常输出：

```
[OK] ROI 判定：归一化/关闭退化/多区域 均正确
[OK] 去重计数：10 帧同轨迹只计 1 次，累计 3，类别分布 {...}
[OK] 告警：首次触发 person_over_threshold（值 6），汇总键未重复计算，冷却生效，共 2 次
[OK] 告警：阈值 0 与 enabled=False 均不告警

全部逻辑用例通过
```

### 6. 在 PyCharm 中运行

1. `File -> Open` 选择 `D:\yolo_traffic_monitor`；
2. 解释器选择已安装依赖的环境；
3. 编辑 `config.yaml` 把 `source` 改成你的视频路径（或摄像头编号）；
4. 右键 `main.py -> Run 'main'`。

---

## 五、命令行参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--config` | str | `config.yaml` | 配置文件路径 |
| `--source` | str | 必填 | 视频文件路径 / 目录 / 摄像头编号 |
| `--model` | str | `models/yolov8n.pt` | YOLOv8 权重路径 |
| `--imgsz` | int | `640` | 推理分辨率 |
| `--conf` | float | `0.35` | 置信度阈值 |
| `--iou` | float | `0.5` | NMS IoU 阈值 |
| `--device` | str | 自动 | `cpu` / `0` / `0,1` |
| `--classes` | str | `0,1,2,3,5,7` | 关注类别 ID |
| `--tracker` | str | `bytetrack.yaml` | 跟踪器配置 |
| `--max-frames` | int | `0` | 最大处理帧数（0=不限） |
| `--output-dir` | str | `output` | 结果输出根目录 |
| `--show` / `--no-show` | flag | `false` | 实时预览 |
| `--save-video` / `--no-save-video` | flag | `false` | 保存标注视频 |
| `--roi` | str | - | 临时覆盖 ROI 坐标 |
| `--traffic-state` / `--no-traffic-state` | flag | 默认开 | 拥堵判定（速度-密度分区判据） |
| `--flow-window` | float | `60.0` | 滑动窗口长度（秒）：v0 自适应估计与吞吐量参考统计 |
| `--v0-mode` | str | `auto` | 自由流参考速度来源：`auto`（窗口分位）/ `fixed`（固定值） |
| `--v0-fixed` | float | `0.0` | `--v0-mode fixed` 时使用的 v0（px/s） |
| `--person-threshold` | int | `10` | 行人数告警阈值 |
| `--vehicle-threshold` | int | `15` | 车辆数告警阈值 |
| `--total-threshold` | int | `20` | 目标总数告警阈值 |
| `--no-alert` | flag | - | 关闭全部告警 |
| `--heatmap` / `--no-heatmap` | flag | 默认开 | 生成热力图 |
| `--grid-size` | int | `40` | 热力图网格行列数 |
| `--report` / `--no-report` | flag | 默认开 | 生成时段报表 |
| `--report-granularity` | str | `hour` | 时段分桶粒度：`hour` / `half_hour` / `10min` / `5min` / `minute` / 秒数 |
| `--log-level` | str | `INFO` | 日志级别 |

示例：

```powershell
# 30×30 网格热力图，报表按 5 分钟分桶
python main.py --source samples\demo_traffic.mp4 --grid-size 30 --report-granularity 5min

# 只要原有统计结果，不生成热力图与时段报表
python main.py --source samples\demo_traffic.mp4 --no-heatmap --no-report

# 缩短 v0 自适应窗口到 30 秒，并直接指定该机位的畅通车速 300 px/s
python main.py --source samples\demo_traffic.mp4 --flow-window 30 --v0-mode fixed --v0-fixed 300
```

查看完整帮助：`python main.py -h`

```powershell
python main.py -h
```

---

## 六、配置文件说明（config.yaml）

```yaml
model:
  weights: "models/yolov8n.pt"   # 权重路径
  imgsz: 640                     # 推理分辨率，越小越快
  conf: 0.35                     # 置信度阈值
  iou: 0.5                       # NMS IoU
  device: ""                     # ""=自动，cpu / 0
  classes: [0, 1, 2, 3, 5, 7]    # 关注类别

tracker:
  config: "bytetrack.yaml"       # 使用 ByteTrack 跨帧跟踪
  persist: true                  # 跨帧保持状态（去重必需）

roi:
  enabled: true
  draw: true
  regions:
    - name: "车道区域"
      points: [[0.05, 0.55], [0.95, 0.55], [0.95, 0.98], [0.05, 0.98]]

alert:
  enabled: true
  metric: "current"              # current=当前数量 / cumulative=累计数量
  person_threshold: 10           # 以下三项仅在 enable_legacy_thresholds: true 时生效
  vehicle_threshold: 15
  total_threshold: 20
  cooldown_frames: 60            # 同类告警最小间隔帧数

output:
  dir: "output"
  save_csv: true
  save_json: true
  save_frame_stats: true
  save_screenshots: true
  screenshot_limit: 0        # 0 或负数 = 不限张数（保证每条计数记录都有截图可回溯）
  screenshot_interval: 1     # 0 或 1 = 不限帧间隔（同帧多目标各存一张）
  save_video: false
  show: false

heatmap:
  enabled: true              # 是否生成热力图（命令行 --no-heatmap 可关闭）
  grid_rows: 40              # 纵向网格数（--grid-size 会同时设置行列）
  grid_cols: 40              # 横向网格数
  colormap: "JET"            # OpenCV 颜色映射：JET / TURBO / HOT / INFERNO / RAINBOW
  alpha: 0.5                 # 热力图层不透明度，0~1
  blur: true                 # 渲染时高斯平滑，避免方块感
  png_name: "heatmap.png"
  matrix_name: "heatmap_matrix.csv"

report:
  enabled: true              # 是否生成时段报表（命令行 --no-report 可关闭）
  granularity: "hour"        # hour / half_hour / 10min / 5min / minute，或直接写秒数

traffic_state:
  enabled: true                 # 是否启用拥堵判定（命令行 --no-traffic-state 可关闭）
  flow_window_sec: 60.0         # 滑动窗口长度（秒）：用于自适应估计 v0 与吞吐量参考统计（--flow-window）

  # ---- 速度-密度分区阈值 ----
  speed_ratio_free_min: 0.7     # 畅通下界：R_v >= 0.7 判畅通
  speed_ratio_light_min: 0.5    # 轻度缓行下界：0.5 <= R_v < 0.7
  speed_ratio_moderate_min: 0.3 # 中度拥挤下界：0.3 <= R_v < 0.5；R_v < 0.3 直接判严重拥堵
  stop_speed_ratio: 0.3         # 「停驶」判定线：速度低于 v0 的该比例即视为停驶
  stop_ratio_severe: 0.5        # 停驶比例超过该值直接判严重拥堵
  jam_occupancy: 0.6            # 阻塞密度：空间密度 k 超过该值至少判中度拥挤

  # ---- 自由流参考速度 v0 ----
  v0_mode: "auto"               # auto = 取滑动窗口内速度分位（自适应尺度）/ fixed = 用 v0_fixed
  v0_fixed: 0.0                 # v0_mode=fixed 时使用（px/s）
  v0_percentile: 95.0           # v0_mode=auto 时使用的速度分位
  v0_min_px_s: 1.0              # v0 下限保护，避免除零
  speed_min_duration: 0.5       # 在区时长低于该值的轨迹不参与速度统计
  judge_window_sec: 3.0         # 判定窗口（秒）：R_v / R_s / k 取窗口均值后再分级；0 = 逐帧瞬时

  # ---- 派生指标 ----
  queue_enabled: true           # 是否统计排队长度 queue_len
  queue_max_gap_px: 120.0       # 排队判定的相邻目标间距上限（px），超过即视为队列断开

  # ---- 告警 ----
  alert_hold_sec: 10.0          # 达到 alert_min_level 及以上并持续该秒数才触发告警
  alert_min_level: "moderate"   # 触发告警的最低等级：moderate / severe
  cooldown_sec: 60.0            # 告警冷却时长（秒）
  enable_legacy_thresholds: false  # 兼容项：恢复旧的三档固定阈值告警（默认关闭）

  # ---- 产物 ----
  csv_name: "traffic_state.csv"       # 逐帧判据明细文件名
  diagram_name: "traffic_diagram.png" # 塞车基本图文件名
```

要点：
- **ROI 坐标**推荐用归一化值（0~1），这样同一套配置可适配不同分辨率；也可直接写像素值。
- **ROI 为空或 enabled=false** 时自动退化为全画面统计。
- **阈值设为 0** 表示该维度不告警。
- `metric: current` 适合「画面拥堵/超员」类实时告警；`cumulative` 适合「全天总量管控」类告警。
- **热力图网格**越大（如 80×80）热点定位越精细，但矩阵 CSV 也更细；`heatmap.blur` 关闭后可看到更"硬"的格子边界。
- **报表粒度**为 `hour` 时产物固定命名 `hourly_report.csv`；换用其他粒度时文件名随粒度变化（如 `report_300s.csv`），便于同目录对比多种口径。
- **拥堵判定既不看单帧人数，也不看流量**，而是看**速度比 R_v** 与**空间密度 k** 的分区结果。`flow_window_sec` 同时决定 v0 的自适应窗口：太短会让 v0 抖动、太长则反应迟钝（短视频建议 30~60 秒；长时监控可取 300 秒）。
- `judge_window_sec` 是降抖主力：默认 3 秒窗口逐项取均值后再分级；遇到等级跳变优先调它与 `alert_hold_sec`，而不是改分区阈值。
- `v0_mode: auto` 时自由流速度由窗口内速度分位自动估计（默认 95 分位），换分辨率、换机位都无需重标；已知该场景畅通车速时改用 `v0_mode: fixed` + `v0_fixed` 更稳定。
- `jam_occupancy` 是"物理下限"兜底：路已塞满（bbox 面积占比超过该值）时，即使速度统计被离群值拉高，也至少判中度拥挤。
- `flow_*` 只是吞吐量参考指标，**调整它不会改变等级、也不会触发告警**；要调判定结果请改速度比与密度相关阈值。

---

## 七、输出结果说明

每次运行都会在 `output\run_<时间戳>\` 下生成：

### 1. events.csv —— 事件明细（Excel 可直接打开）

| 字段 | 含义 |
| --- | --- |
| frame_index | 帧序号（从 1 开始） |
| time_sec | 该帧对应的视频时间（秒） |
| event | 事件类型：`count` 计数 / `alert` 告警（拥堵等级告警的 `alert_type` 为 `congestion_level`） |
| track_id | 跟踪 ID（去重依据） |
| class_name | 类别英文名 |
| roi_name | 所属 ROI 区域 |
| conf | 检测置信度 |
| class_total / roi_class_total | 该类别累计计数 / 该区域该类别累计计数 |
| alert_type / value / threshold / message | 告警类型、当前值、阈值、中文描述 |
| level / r_speed / r_stop / k_norm / hold_sec | 拥堵告警发生时的等级（`free`/`light`/`moderate`/`severe`）、速度比 R_v、停驶比例 R_s、归一化密度 k、已持续秒数；计数行留空 |

### 2. frame_stats.csv —— 逐帧统计

每帧一行：`frame_index, time_sec, total_cumulative, total_current, alert_active`，以及每个类别的 `累计/当前` 数量列（如 `person_cumulative`、`person_current`）。可直接用于绘制人数变化曲线。

### 3. summary.json —— 汇总结果

包含输入源信息、完整参数快照、ROI 坐标、运行耗时与平均帧率、各类别累计计数、分区域统计、唯一跟踪 ID 数、告警清单；此外 `heatmap` 字段记录热力图统计口径与峰值网格，`report` 字段记录时段报表的粒度、时段数与每个时段明细，`traffic_state` 字段记录拥堵判定结果（判据标识与说明、v0 与来源、分区阈值快照、各等级持续秒数与占比、R_v / R_s / k 统计、TTI 与排队峰值、吞吐量峰值、等级切换次数，见下）。

拥堵判定相关字段（`summary.json.traffic_state`）：

| 字段 | 含义 |
| --- | --- |
| 字段 | 含义 |
| --- | --- |
| enabled / criterion / criterion_desc | 是否启用、判据标识（`speed_density_zone`）、判据一句话说明 |
| flow_window_sec / judge_window_sec | 滑动窗口秒数（v0 自适应估计与吞吐量统计）/ 判定窗口秒数（取均值降抖） |
| judge_note / flow_note | 判定说明 / 流量定位说明（`吞吐量参考 · 不参与拥堵判定`） |
| v0_mode / v0_percentile / v0_fixed | v0 取值方式（auto / fixed）、自适应分位、固定值 |
| v0_final / v0_source | 实际使用的自由流参考速度及来源（`percentile` 窗口分位 / `fixed` 配置值 / 兜底） |
| thresholds | 分区阈值快照：speed_ratio_free_min / speed_ratio_light_min / speed_ratio_moderate_min / stop_speed_ratio / stop_ratio_severe / jam_occupancy |
| observed_sec / frames | 参与判定的有效时长与帧数 |
| level_seconds / level_ratio / level_names | 各等级累计持续秒数 / 占比（0~1）/ 中文名映射 |
| level_changes / level_timeline | 等级切换次数 / 切换时间线（时刻、等级、速度比） |
| r_speed_avg / r_speed_min | 速度比 R_v 的平均值 / 最小值 |
| r_stop_avg / r_stop_max | 停驶比例 R_s 的平均值 / 最大值 |
| k_avg / k_max | 归一化密度 k 的平均值 / 最大值 |
| tti_avg / tti_peak | 旅行时间指数平均值 / 峰值 |
| queue_len_peak / queue_enabled | 排队长度峰值 / 是否统计排队 |
| flow_peak_per_min / flow_peak_time_sec | 吞吐量峰值（个/分钟，仅参考）及出现时刻 |
| flow_peak_person_per_min / flow_peak_vehicle_per_min | 行人、车辆各自的吞吐量峰值 |
| speed_avg_px_s / dwell_avg_sec | 在区目标平均速度（px/s）/ 平均停留时长（秒，仅统计展示） |
| csv_path / diagram_path | 逐帧明细 `traffic_state.csv` 与 `traffic_diagram.png` 的完整路径 |

### 4. screenshots\ —— 关键帧截图

- 告警触发帧：`frame_000123_alert_person_1_over_threshold.jpg`
- 计数事件帧：`frame_000045_count_car_t12.jpg`（`t12` 为跟踪 ID，同一帧多个目标各存一张）
- 默认 `screenshot_limit: 0`（不限张数）、`screenshot_interval: 1`（不限帧间隔），因此 events.csv 中每条计数事件都有对应截图；如需节省磁盘，可将上限改为正整数、间隔改为 N（按帧抽稀）。

### 5. result.mp4 —— 标注视频（需 `--save-video`）

带检测框、跟踪 ID、ROI 区域、统计面板、折线趋势与告警条，可直接用于汇报演示。

### 6. heatmap.png —— 人流车流热力图（需 `heatmap.enabled`）

- 以运行中最后一帧作为参考底图，把累计热力矩阵用 `cv2.applyColorMap`（默认 JET）渲染成彩色热力层，按 `alpha`（默认 0.5）半透明叠加，冷色=通行少、暖色=通行密集。
- 仅统计**中心点落在 ROI 内**的目标；ROI 外目标只计入"跳过数"，不参与热力累计。
- 图片尺寸与源视频分辨率一致（如 1280×720），可直接放进汇报或文档。

### 7. heatmap_matrix.csv —— 原始热力矩阵（需 `heatmap.enabled`）

- `heatmap.png` 的数值来源，40×40（可由 `grid_rows / grid_cols` 调整）计数矩阵，首行是列索引网格（`grid_col`），首列是行索引（`grid_row`），UTF-8 BOM 编码，Excel 可直接打开。
- 矩阵所有格子求和 = 该次运行计入热力图的目标中心点总次数；配合 `summary.json.heatmap` 中的峰值网格位置可做定量分析，也可导入 Pandas 二次加工。

### 8. hourly_report.csv —— 时段报表（需 `report.enabled`）

| 字段 | 含义 |
| --- | --- |
| 时段 | 时间分桶区间，如 `00:00:00-01:00:00`；粒度由 `report.granularity` 决定 |
| 行人累计 | 该时段内行人新增计数（累计增量，不重复统计同一 track_id） |
| 车辆累计 | 该时段内车辆（自行车/汽车/摩托车/公交车/卡车）新增计数 |
| 目标总数 | 行人累计 + 车辆累计 |
| 峰值人数 | 该时段内画面（ROI 内）实时行人数最大值 |
| 峰值车辆数 | 该时段内画面（ROI 内）实时车辆数最大值 |
| 平均帧率 | 该时段内的算术平均处理帧率 |

报表摘要（总时段数、总行人/车辆、全局峰值、平均帧率、每个时段明细）同时写入 `summary.json` 的 `report` 字段，便于程序化读取。

### 9. traffic_state.csv —— 逐帧判据明细（需 `traffic_state.enabled`）

每帧一行，字段顺序固定：

| 字段 | 含义 |
| --- | --- |
| time_sec / frame_index | 帧时间（秒）/ 帧序号 |
| k_norm | 归一化空间密度 k（ROI 内目标 bbox 面积和 ÷ ROI 面积） |
| v_px_s | 判定窗口内 ROI 目标平均速度（px/s） |
| v0_px_s | 该帧使用的自由流参考速度 v0（px/s） |
| r_speed | 速度比 R_v = v / v0（主判据） |
| r_stop | 停驶比例 R_s（速度低于 `stop_speed_ratio·v0` 的目标占比，修正判据） |
| flow_person_per_min / flow_vehicle_per_min / flow_total_per_min | 滑动窗口吞吐量参考：行人、车辆、合计（个/分钟，**不参与判定**） |
| tti | 旅行时间指数 = 1 / R_v |
| queue_len | 排队长度（沿主行驶方向的连续低速目标最大队列长度） |
| active_tracks | 当前在区目标数 |
| level | 拥堵等级：`free` / `light` / `moderate` / `severe` |

该文件可直接导入 Excel / Pandas：以 `r_speed` 画速度比曲线、以 `k_norm` 画密度曲线、按 `level` 给区间着色，即可复盘「何时越过临界密度、拥堵持续多久」；配合 `summary.json.traffic_state.level_timeline`（等级切换的稀疏时间线）可快速定位关键帧。

### 10. traffic_diagram.png —— 塞车基本图（需 `traffic_state.enabled`）

用 `cv2` 绘制的双联图，把本次运行的观测点直接画在交通流基本图上：

- **左图 k-v 散点**：横轴归一化密度 k、纵轴速度 v，每条判定记录一个散点，并叠加 free / light / moderate / severe 的**分区边界线**，一眼可见本次运行的点落在基本图哪一段（右上自由流区，还是左下阻塞区）。
- **右图 q-k 曲线**：横轴密度 k、纵轴吞吐量 q = k·v，绘制本次运行的 q-k 轨迹，标注**峰值点 q_max** 与**右支下降区**（密度越过临界点后流量反而下降的区段）——右支下降区正是「流量不能作为拥堵判据」的图形证据。
- 文件名由 `traffic_state.diagram_name` 控制（默认 `traffic_diagram.png`），完整路径写入 `summary.json` 的 `diagram_path`。

---

## 八、核心算法说明

### 1. 检测

使用 YOLOv8（默认 `yolov8n.pt`）推理，只保留 COCO 中与本任务相关的 6 类目标，通过 `conf` / `iou` 控制召回与误检。

### 2. 追踪去重计数（关键）

```
ByteTrack 为每个目标分配 track_id
        ↓
取检测框中心点 (cx, cy)
        ↓
判断中心点是否落入 ROI 多边形内
        ↓
维护已计数集合 counted = {(roi_name, track_id)}
        ↓
当 (roi_name, track_id) 首次出现 → 计数 +1，写入事件
        后续帧即便仍在区域内 → 跳过（去重）
```

因此：「同一个人在画面停留 200 帧」只统计 1 次；「10 个人先后经过」统计 10 次。这正是跨帧去重计数的意义。

### 3. 道路拥堵判定（核心）

**为什么不用单帧人数，也不用流量**

画面里"有几个人/几辆车"只是瞬时快照：同一辆车停 3 秒和停 3 分钟在人数上完全等价，无法区分"顺畅通过"与"堵死不动"。

**流量同样不能作为拥堵判据**。交通流三参数满足 **q = k · v**（流量 = 密度 × 速度）：自由流区里流量随密度上升而上升；一旦越过**临界密度 k_c**，密度继续上升、速度迅速下降，流量反而**下降**。因此"流量大"既可能是畅通的大流量，也可能是堵到排队、车速趋零——单看流量无法区分这两种截然相反的状态，必须回到**速度**与**密度**本身。

```
q
|        __
|      _/  \_          <- 峰值 q_max 对应临界密度 k_c
|    _/      \__
|  _/           \__     右支：k 继续增大、v 骤降，q 反而下降
|_/                \__
+----------------------> k
            k_c
```

**本工程的三条判据（分区判定，不做加权求和）**

| 判据 | 定义 | 角色 | 范围 |
| --- | --- | --- | --- |
| `R_v` 速度比 | 判定窗口内 ROI 目标平均速度 v ÷ 自由流参考速度 v0 | **主判据** | 0~1（无量纲） |
| `R_s` 停驶比例 | 速度低于 `stop_speed_ratio · v0` 的目标数 ÷ ROI 在区目标数 | **修正判据** | 0~1 |
| `k` 归一化密度 | ROI 内所有目标 bbox 面积之和 ÷ ROI 多边形面积 | **约束判据** | 0~1 |

- `R_v` 对应基本图纵轴（速度），与分辨率、机位尺度无关，是本工程的第一判据；
- `R_s` 捕捉"成排停车"这类速度比被少数高速目标拉高的场景，避免排队被误判为畅通；
- `k` 是密度 k 的免标定替代量（bbox 面积占比），充当"物理下限"：路已塞满时即使速度统计被离群值拉高，也必须判中重度。

**判定规则（按优先级顺序执行，命中即返回）**

| 优先级 | 条件 | 判定结果 |
| --- | --- | --- |
| 1 | `R_v < speed_ratio_moderate_min`（默认 0.3）**或** `R_s > stop_ratio_severe`（默认 0.5） | 严重拥堵 `severe` |
| 2 | `k > jam_occupancy`（默认 0.6） | 至少 中度拥挤 `moderate` |
| 3 | `R_v < speed_ratio_light_min`（默认 0.5） | 中度拥挤 `moderate` |
| 4 | `R_v < speed_ratio_free_min`（默认 0.7） | 轻度缓行 `light` |
| 5 | 其余（`R_v >= 0.7`） | 畅通 `free` |

| 等级 | 触发区间 | 颜色 | 物理含义 |
| --- | --- | --- | --- |
| 畅通 `free` | R_v >= 0.7 且 k 未超阻塞密度 | 绿 | 速度接近自由流 v0 |
| 轻度缓行 `light` | 0.5 <= R_v < 0.7 | 黄 | 密度上升、速度开始衰减 |
| 中度拥挤 `moderate` | 0.3 <= R_v < 0.5，或 k > jam_occupancy | 橙 | 速度明显衰减，或密度逼近阻塞 |
| 严重拥堵 `severe` | R_v < 0.3，或 R_s > stop_ratio_severe | 红 | 车流近乎停滞、成排停驶 |

**自由流参考速度 v0**

- `v0_mode: auto`（默认）：取滑动窗口 `flow_window_sec`（默认 60s）内全部速度样本的 `v0_percentile` 分位（默认 95），自动适配不同分辨率与机位，换场景无需重标；
- `v0_mode: fixed`：直接使用 `v0_fixed`（px/s），已知该场景畅通车速时更稳定；
- 样本不足时用窗口内速度最大值兜底，并强制不低于 `v0_min_px_s`（默认 1.0 px/s）避免除零；
- 实际取值与来源写入 `summary.json` 的 `v0_final` 与 `v0_source`（`percentile` 窗口分位 / `fixed` 配置值 / 兜底）。

**判定窗口与降抖**

`judge_window_sec`（默认 3.0s）内对 `R_v` / `R_s` / `k` 逐项取均值后再分级，抑制单帧抖动；置 0 则退化为逐帧瞬时判定。

**派生指标**

| 指标 | 定义 | 含义 |
| --- | --- | --- |
| `TTI` 旅行时间指数 | `1 / R_v`（上限 99） | 通过该路段所需时间是自由流的几倍；TTI = 2 表示比畅通时多花一倍时间，1.56 表示多花 56% |
| `queue_len` 排队长度 | 沿主行驶方向统计连续低速目标（速度低于 `stop_speed_ratio·v0`）的最大队列长度，相邻目标间距不超过 `queue_max_gap_px`（默认 120px）视为同一队列；主方向由 ROI 内轨迹首末位移加权聚类得到，退化时取画面纵向 | 队列里依次排了几个目标，衡量排队规模；`queue_enabled: false` 可关闭 |

**flow 的定位：吞吐量参考，不参与判定**

`flow_person_per_min` / `flow_vehicle_per_min` / `flow_total_per_min`（个/分钟）仍然统计并写入产物，用于说明"单位时间通过多少目标"的吞吐能力，但**不参与任何等级判定**，也不影响告警，仅作运营参考与报表对比。

**拥堵告警（按持续时长触发）**

单帧等级抖动很常见，因此不按"某一帧超阈值"直接告警，而是要求 **等级达到 `alert_min_level`（默认 moderate）及以上，且连续持续 >= `alert_hold_sec`（默认 10s）** 才产生一次告警，并带 `cooldown_sec`（默认 60s）冷却；等级一旦回落即重新计时。告警写入 `events.csv`（`alert_type = congestion_level`，附 `level` / `r_speed` / `r_stop` / `k_norm` / `hold_sec`），同时在标注画面推送告警条。

旧的三档固定阈值告警（行人数 / 车辆数 / 目标总数）保留为兼容项，由 `traffic_state.enable_legacy_thresholds` 控制，**默认关闭**。

**实测示例（`samples\demo_traffic.mp4`，前 300 帧，200 条判定记录）**

| 项目 | 实测值 |
| --- | --- |
| v0（auto，95 分位） | 333 px/s |
| R_v 均值 / 最小值 | 0.66 / 0.54 |
| R_s 均值 / 最大值 | 0.16 / 0.40 |
| k 均值 / 最大值 | 0.13 / 0.20 |
| TTI 均值 / 峰值 | 1.56 / 1.87 |
| 排队长度峰值 | 1 |
| 吞吐量峰值（仅参考） | 27 个/分钟 |
| 等级分布 | free 25.6% / light 74.4% / moderate 0% / severe 0% |
| 告警条数 | 0 |

解读：该片段是顺畅车流——R_v 全程 >= 0.5、R_s 从未超过 0.5、k 远低于阻塞密度 0.6，因此只落在 free 与 light 两档、无中重度、告警 0 条，符合"顺畅通行不应误报"的预期。同时吞吐量峰值 27 个/分钟恰好出现在 free / light 阶段，正好印证**流量高不等于拥堵**：若把流量当判据，这段视频反而会被误判成拥堵。

### 4. 关键帧截图策略

告警帧优先级高于计数帧；通过「最大张数 + 最小帧间隔」避免同一场景重复截图过多。

### 5. 人流车流热力图

```
逐帧遍历检测结果
        ↓
取检测框中心点 (cx, cy) → 归一化到 (0~1)
        ↓
中心点是否落在 ROI 内？  否 → points_outside_roi + 1，跳过
        ↓ 是
col = min(int(nx * grid_cols), grid_cols - 1)
row = min(int(ny * grid_rows), grid_rows - 1)
        ↓
matrix[row][col] += 1     （整型累计，每帧每个目标都计 1 次）
        ↓
运行结束：矩阵归一化 → 双线性上采样到画面尺寸 → 高斯平滑
        ↓
cv2.applyColorMap(灰度强度, JET) → 与参考帧按 alpha 半透明叠加 → 写 heatmap.png
        ↓
矩阵原样写 heatmap_matrix.csv（保留整数计数，便于复核）
```

与「累计计数」的口径差异：计数器按 `track_id` 去重（同一目标只算 1 次），热力图按**每帧中心点**累计（同一目标停留越久，热力值越高），因此热力图反映的是"通行密度/停留强度"，两者互补。

### 6. 时段报表聚合

```
逐帧读取计数器状态 (累计总数 / 各类别累计 / 当前在区数量) 与实时帧率
        ↓
按 time_sec 计算所属时间桶：bucket = int(time_sec // granularity_seconds)
        ↓
桶内累加：本帧增量 = 本帧累计 - 上一帧累计（按类别）
          峰值 = max(峰值, 本帧当前在区数量)
          帧率 = 累计求和，结束时取算术平均
        ↓
运行结束：按桶号顺序写 hourly_report.csv，并把摘要并入 summary.json 的 report 字段
```

---

## 九、常见问题

| 问题 | 处理方式 |
| --- | --- |
| 提示无法打开输入源 | 检查路径是否正确、视频是否损坏；摄像头请确认编号正确且未被占用 |
| 计数偏多 / 偏少 | 调整 `conf`（调高减少误检）、`iou`；或缩小 ROI 范围，避免把背景/远处目标计入 |
| 同一目标被计多次 | 说明跟踪 ID 发生切换（遮挡、快速运动）。可降低 `conf` 提高检测连续性，或改用更强的模型（yolov8s/m）减少漏检 |
| 画面卡顿、帧率低 | 降低 `imgsz`（如 480/320）、使用 GPU（`device: 0`）、或关闭 `save_video` |
| 中文面板显示为方块 | 系统缺少中文字体（默认读取 `C:/Windows/Fonts/msyh.ttc`），会自动回退为英文标签 |
| 无显示器环境报窗口错误 | 保持 `output.show: false`（默认），不要把 `--show` 打开 |
| 想统计其他类别 | 修改 `model.classes`，类别 ID 参照 COCO 数据集（如 4=airplane、9=traffic light）；注意 `src/config.py` 中的 `COCO_NAMES` 只登记了本工程支持的类别 |
| 热力图几乎全蓝、看不出热点 | 说明计入热力图的目标中心点很少。优先检查 ROI 是否过小（`summary.json.heatmap.points_outside_roi` 很大即为此因），或把 `heatmap.alpha` 调大、`heatmap.blur` 设为 false 让格子更明显 |
| 时段报表只有一行 | 视频时长较短（如 12 秒）时按小时聚合天然只有一个时段；把 `--report-granularity` 改成 `minute` 或直接写秒数（如 `3`）即可切出多个时段 |
| 拥堵等级长期停在畅通 / 轻度缓行 | 先看 `summary.json` 的 `v0_final` / `v0_source`：v0 偏高会把一切车流都判成畅通。已知该场景畅通车速时改用 `--v0-mode fixed --v0-fixed <px/s>`，并确认 ROI 没有把车道外的目标算进来 |
| 拥堵等级频繁跳变 | 单帧抖动属正常。优先加大 `judge_window_sec`（判定窗口内取均值再分级）与 `alert_hold_sec`；`v0_mode: auto` 在样本少时抖动明显，可改 `fixed` 稳定 v0 |
| 速度恒为 0 或异常大 | 先确认跟踪是否生效（`tracker.persist: true`）；速度单位是 px/s，换分辨率后数值按比例变化属正常 |
| 空间密度 k 长期接近 0 | ROI 画得过大（分母大）或目标框偏小；把 ROI 收紧到实际车道 / 人行区域，并确认没有用 `--no-traffic-state` 关掉判定 |
| 想恢复旧的阈值告警 | 把 `traffic_state.enable_legacy_thresholds` 设为 `true`，旧三档告警与拥堵等级告警可并存 |
| 流量很大却判为畅通 | 这是**预期行为**：q = k·v 在自由流区随密度上升而增大，流量大恰恰常是畅通；等级只看速度比 R_v 与密度 k，流量仅作吞吐量参考 |
| 没有生成 traffic_diagram.png | 确认 `traffic_state.enabled: true`，且判定记录足够（启动阶段样本不足时图中内容会很少） |

---

## 十、扩展建议

1. **越线计数**：在 ROI 基础上增加一条判定线，用前后帧中心点跨线方向判断「进入/离开」，可实现方向性统计。
2. **多区域交叉统计**：同时配置多个 ROI，可区分车道、人行道、出入口分别计数（工程已支持多区域）。
3. **数据持久化**：将 `frame_stats.csv` 导入 Pandas 即可绘制人流/车流时序曲线，或对接数据库做长期统计。
4. **告警外发**：在 `src/alert.py` 中接入邮件、企业微信机器人或 MQTT，实现远程告警。
5. **自训练模型**：用 `yolov8 train` 训练特定场景数据（如校园、工地、停车场），把权重放到 `models/` 后修改 `weights` 即可替换。
6. **拥堵判定进阶**：用相机标定把 `v_px_s` 换算成 km/h（v0 可直接取道路限速），并用本工程导出的 k-v 散点与 q-k 曲线做单点标定，确定该路段的临界密度与通行能力 q_max，再据此收紧 `jam_occupancy` 与分区阈值；把 `traffic_state.csv` 接入时序模型还可做短时拥堵预测。
*（内容由AI生成，仅供参考）*
*（内容由AI生成，仅供参考）*
*（内容由AI生成，仅供参考）*
