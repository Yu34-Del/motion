"""YOLOv8 人流/车流监控统计工程 —— 核心包。

模块划分：
- config    ：配置定义、加载与校验
- roi       ：ROI 多边形区域解析、点包含判定与绘制
- detector  ：YOLOv8 检测 + ByteTrack 跟踪封装
- counter   ：基于 track_id 的跨帧去重计数
- alert     ：阈值告警判定与冷却控制
- visualizer：检测框、统计面板、折线趋势、告警条绘制
- exporter  ：CSV / JSON / 关键帧截图 / 标注视频导出
- pipeline  ：主流程编排
"""

import os

# 兼容性设置：避免 PyTorch 与 OpenCV 的 OpenMP 运行时冲突
# （详见 README「常见问题」）。必须在导入 cv2 / torch 之前生效。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from .config import AppConfig, load_config
from .pipeline import TrafficPipeline

__all__ = ["AppConfig", "load_config", "TrafficPipeline"]
__version__ = "1.0.0"
