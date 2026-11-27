"""界面设计 token（颜色 / 字体 / 间距 / 圆角）集中管理。

约定：
1) 所有界面颜色、字号必须从本模块引用，禁止在 GUI 代码里散落硬编码色值；
2) 配色为深色监控面板方案，强调色用于主操作与数据高亮；
3) 间距遵循 8px 栅格（xs=4 为半个栅格，用于紧凑内边距）。
"""

from __future__ import annotations

from typing import Dict, Tuple

# 全局字体族（Windows 中文清晰度最好的一组系统字体）
FONT_FAMILY = "Microsoft YaHei UI"

# ---------------------------------------------------------------------- #
# 颜色
# ---------------------------------------------------------------------- #
COLORS: Dict[str, str] = {
    # 基础面
    "window": "#0F172A",        # 窗口底色
    "card": "#1B2536",          # 卡片/面板底色
    "card_alt": "#243147",      # 次级卡片、输入框、表头
    "card_alt_2": "#212D42",    # 斑马纹偶数行 / hover 提亮
    "border": "#334155",        # 控件描边（输入框 / 次要按钮）
    "line_card": "#243147",     # 卡片、面板外框（低对比描边，可替代亮色分隔线）
    "line_inner": "#2A3648",    # 卡片内部的模块分隔线 / 内框
    "stage": "#0B1220",         # 画面显示区（最深）
    # 文字
    "text": "#E6EDF7",          # 主文字
    "text_muted": "#8FA0B8",    # 次文字 / 说明
    "on_accent": "#0B1220",     # 强调色实心底上的深色字
    "pill_text": "#FFFFFF",     # 等级胶囊上的浅色字
    # 强调与语义色
    "accent": "#22D3EE",
    "accent_hover": "#52E0F2",
    "accent_active": "#0EA5C6",
    "success": "#34D399",
    "warning": "#FBBF24",
    "danger": "#F87171",
    "info": "#60A5FA",
    # 禁用态
    "disabled_bg": "#2A3648",
    "disabled_text": "#5C6B80",
    "shadow": "#0A101C",
}

# ---------------------------------------------------------------------- #
# 字体层级（tkinter 可直接使用的元组）
# ---------------------------------------------------------------------- #
FONTS: Dict[str, object] = {
    "family": FONT_FAMILY,
    "display": (FONT_FAMILY, 20, "bold"),   # 大标题
    "title": (FONT_FAMILY, 16, "bold"),     # 标题栏应用名
    "section": (FONT_FAMILY, 12, "bold"),   # 分区标题
    "body": (FONT_FAMILY, 10),              # 正文
    "body_bold": (FONT_FAMILY, 10, "bold"),
    "meta": (FONT_FAMILY, 9),               # 辅助说明
    "meta_bold": (FONT_FAMILY, 9, "bold"),
    "metric": (FONT_FAMILY, 18, "bold"),    # 指标大号数字
    "pill": (FONT_FAMILY, 16, "bold"),      # 拥挤等级胶囊
    "logo": (FONT_FAMILY, 13, "bold"),
}

# ---------------------------------------------------------------------- #
# 间距（8px 栅格）与圆角
# ---------------------------------------------------------------------- #
SPACING: Dict[str, int] = {
    "xs": 4,
    "sm": 8,
    "md": 14,
    "lg": 20,
}

RADIUS: Dict[str, int] = {
    "sm": 4,
    "md": 8,
    "lg": 12,
    "pill": 999,
}

# 尺寸与比例（像素 / 比例统一在此集中管理，GUI 代码不得散落魔法数字）
LAYOUT: Dict[str, float] = {
    # 兼容保留：固定栏宽默认值。真实栏宽按窗口宽度比例自适应（见 left_ratio / right_ratio），
    # 这两个字段仅作为比例计算不可用时的兜底常量。
    "left": 330,
    "right": 420,
    "titlebar": 56,
    "row_height": 28,
    "scrollbar": 8,

    # ---- 三栏宽度：左 / 右栏随窗口宽度自适应，中栏（视频画面）吃全部剩余宽度 ----
    # 左栏 = clamp(窗口宽 × left_ratio, left_min, left_max)
    "left_ratio": 0.20,
    "left_min": 240,
    "left_max": 320,
    # 右栏 = clamp(窗口宽 × right_ratio, right_min, right_max)
    "right_ratio": 0.24,
    "right_min": 300,
    "right_max": 380,
    # 中栏最小宽度（三栏 weight 左 0 / 中 1 / 右 0，窗口缩放增量只给中栏）
    "center_min": 320,

    # ---- 中栏纵向权重：视频画面 : 拥堵状态指标区 = 4 : 1，运行进度卡片按内容固定高度 ----
    "video_weight": 4,
    "state_weight": 1,
    "video_min_height": 160,

    # ---- 主窗口：按屏幕工作区比例取尺寸并居中 ----
    "window_ratio_w": 0.90,
    "window_ratio_h": 0.90,
    "window_margin": 24,
    "window_min_w": 1024,
    "window_min_h": 640,

    # ---- 左栏控件请求宽度（实际显示宽度由容器拉伸决定，这里只保证最窄栏宽下不撑破容器）----
    "left_btn_full": 180,
    "left_btn_half": 88,
    "left_input_width": 8,
    # 左栏文本换行可用宽度 = 栏宽 - left_text_gutter（卡片内边距 + 描边 + 滚动条）
    "left_text_gutter": 44,
    "wrap_min": 150,

    # ---- 右下检测记录表：列宽按右栏宽度比例分配（table_gutter = 描边 + 卡片内边距 + 滚动条）----
    "table_gutter": 28,
    "table_col_time": 0.20,
    "table_col_event": 0.24,
    "table_col_cls": 0.19,
    "table_col_count": 0.13,
    "table_col_shot": 0.24,
    "table_col_min": 38,

    # ---- 画面角落角标 / ROI 工具条按钮 ----
    "roi_btn_draw": 52,
    "metrics_cols_min_width": 116,
    "run_cols_min_width": 86,
    "roi_btn_clear": 52,
    "roi_btn_save": 52,
    "badge_pad": 6,
}


def font(name: str) -> Tuple:
    """按层级名取字体元组，未命中时回退正文。"""
    value = FONTS.get(name)
    return value if isinstance(value, tuple) else FONTS["body"]  # type: ignore[return-value]
