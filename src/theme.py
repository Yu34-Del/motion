"""界面设计 token（颜色 / 字体 / 间距 / 圆角）集中管理。

设计方向：明亮玻璃拟态控制台（Glass Console，Light）
------------------------------------------------
主工作是「盯画面 + 看数字」，界面用浅蓝渐变背景 + 半透明卡片托住内容：

1) 背景是整屏唯一的"光"：浅蓝渐变 + 大范围光斑，卡片浮在上面；
2) 层级靠"面"：卡片比背景更白更亮，靠圆角、1px 高光和柔和投影分层，不靠描边；
3) 只有一个信号色（蓝 #2563EB），负责主操作与当前选中；
   拥堵等级另有绿/琥珀/橙/红语义色，二者不混用；
4) 数字用等宽字形（Consolas），指标跳动时不抖位；正文用微软雅黑 UI。

约定：
1) 所有界面颜色、字号必须从本模块引用，禁止在 GUI 代码里散落硬编码色值；
2) 间距遵循 4px 栅格（xs=4 / sm=8 / md=12 / lg=16 / xl=24）；
3) 字号只保留四级落差，层级靠字号与颜色区分，不靠堆加粗。
"""

from __future__ import annotations

from typing import Dict, List, Tuple


# ---------------------------------------------------------------------- #
# DPI 自适应
# ---------------------------------------------------------------------- #
# tkinter 默认不声明 DPI 感知：在 125% / 150% 的高分屏上，Windows 会把整窗按位图放大，
# 字体发糊、控件行高与字号脱节（标题被裁、按钮文字贴边）。
# 这里在模块加载时声明「按显示器 DPI 感知」，再按系统 DPI 把下面的像素常量统一放大，
# 使「字体（点，随 DPI 自动放大）」与「像素（这里按比例放大）」保持同一比例。
def _declare_dpi_aware() -> float:
    """声明 DPI 感知并返回缩放系数（96 DPI 记为 1.0）。"""
    scale = 1.0
    try:
        import ctypes

        try:  # Windows 8.1+：按显示器感知
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
        hdc = ctypes.windll.user32.GetDC(0)
        dpi = int(ctypes.windll.gdi32.GetDeviceCaps(hdc, 88))  # LOGPIXELSX
        ctypes.windll.user32.ReleaseDC(0, hdc)
        if dpi > 0:
            scale = dpi / 96.0
    except Exception:
        scale = 1.0
    return max(1.0, min(3.0, scale))


UI_SCALE: float = _declare_dpi_aware()


def px(value: float) -> int:
    """把逻辑像素换算成当前 DPI 下的实际像素。"""
    return int(round(float(value) * UI_SCALE))


# 全局字体族（Windows 中文清晰度最好的一组系统字体）
FONT_FAMILY = "Microsoft YaHei UI"

# ---------------------------------------------------------------------- #
# 颜色
# ---------------------------------------------------------------------- #
COLORS: Dict[str, str] = {
    # ---- 表面分层：卡内底色 = 卡片"玻璃"底色，两者必须一致，接缝才看不出来 ----
    "window": "#F5F9FF",        # 卡片内部 / 面板底色（玻璃透出的冷白）
    "card": "#FFFFFF",          # 最亮的一层：表头、选中胶囊
    "card_alt": "#EDF4FE",      # 输入框、次级块
    "card_alt_2": "#E2EDFC",    # hover 提亮
    "border": "#CFE0F7",        # 控件描边
    "line_card": "#DCE8F8",     # 面板内分隔
    "line_inner": "#E3EDFB",    # 更淡的分隔线
    "stage": "#E8F1FD",         # 画面卡内的浅色底板

    # ---- 画面深底：整屏唯一的暗区，视频画面靠它成为视觉落点 ----
    "stage_dark": "#0B1524",
    "stage_dark_text": "#8FA6C4",

    # ---- 文字三档：主 / 次 / 弱 ----
    "text": "#0E1B33",
    "text_muted": "#45566F",
    "text_faint": "#7C8DA6",
    "on_accent": "#FFFFFF",
    "pill_text": "#FFFFFF",

    # ---- 强调色：只有一个信号色（蓝），负责主操作与当前选择 ----
    "accent": "#2563EB",
    "accent_soft": "#E0EBFE",
    "accent_hover": "#3B82F6",
    "accent_active": "#1D4ED8",

    # ---- 语义色：只承担含义 ----
    "success": "#12A16B",
    "warning": "#E08A00",
    "danger": "#D9483F",
    "info": "#2563EB",

    # ---- 禁用态 ----
    "disabled_bg": "#EEF4FD",
    "disabled_text": "#A9B8CD",
    "shadow": "#C9DDF7",

    # ---- 可拖拽分隔条（常驻可见：底槽 + 胶囊握把）----
    "splitter_lane": "#DCE9FA",
    "splitter_lane_active": "#C7DEFB",
    "splitter_grip": "#9FB3CE",
}

# 背景渐变的三个锚点（也供 src/glass.py 生成皮肤图使用）
BACKDROP_TOP = "#D3E5FB"
BACKDROP_MID = "#F5FAFF"
BACKDROP_BOTTOM = "#DCEAFC"

# ---------------------------------------------------------------------- #
# 字体层级（tkinter 可直接使用的元组）
# ---------------------------------------------------------------------- #
FONTS: Dict[str, object] = {
    "family": FONT_FAMILY,
    # 字号只留四级落差，层级靠字号与颜色区分，不靠加重
    "display": (FONT_FAMILY, 20, "bold"),   # 页面级大标题
    "title": (FONT_FAMILY, 13, "bold"),     # 标题栏应用名
    "section": (FONT_FAMILY, 11, "bold"),   # 卡片 / 分区标题
    "body": (FONT_FAMILY, 10),              # 正文
    "body_bold": (FONT_FAMILY, 10, "bold"), # 正文里需要点名的地方
    "meta": (FONT_FAMILY, 9),               # 说明 / 元数据（配 text_faint）
    "meta_bold": (FONT_FAMILY, 9, "bold"),  # 元数据里的状态字
    "metric": (FONT_FAMILY, 19, "bold"),    # 指标标签（中文）
    "metric_big": ("Consolas", 24, "bold"), # 指标大数字
    "pill": (FONT_FAMILY, 14, "bold"),      # 拥挤等级胶囊
    "logo": (FONT_FAMILY, 12, "bold"),
    # 仪表数字：等宽字形，保证多行数字纵向对齐、跳动时不抖位
    "num": ("Consolas", 19, "bold"),
    "num_sm": ("Consolas", 11, "bold"),
}

# ---------------------------------------------------------------------- #
# 间距（4px 栅格）与圆角
# ---------------------------------------------------------------------- #
SPACING: Dict[str, int] = {
    "xs": 4,
    "sm": 8,
    "md": 12,
    "lg": 16,
    "xl": 24,
}

RADIUS: Dict[str, int] = {
    "sm": 8,
    "md": 12,
    "lg": 18,
    "pill": 999,
}

# 尺寸与比例（像素 / 比例统一在此集中管理，GUI 代码不得散落魔法数字）
LAYOUT: Dict[str, float] = {
    # 兼容保留：固定栏宽默认值。真实栏宽按窗口宽度比例自适应（见 left_ratio / right_ratio），
    # 这两个字段仅作为比例计算不可用时的兜底常量。
    "left": 320,
    "right": 400,
    "titlebar": 68,
    "row_height": 30,
    "scrollbar": 8,

    # ---- 玻璃卡片：圆角 / 内边距 / 投影留白 ----
    "card_radius": 18,
    "card_pad": 14,
    "card_margin": 14,
    "card_shadow": 16,
    # 窗口四周留白：让背景在卡片外露出，玻璃才有"浮起来"的余地
    "shell_gap": 14,
    "shell_gap_top": 10,

    # ---- 三栏宽度：左 / 右栏随窗口宽度自适应，中栏（视频画面）吃全部剩余宽度 ----
    # 左栏 = clamp(窗口宽 × left_ratio, left_min, left_max)
    "left_ratio": 0.150,
    "left_min": 252,
    "left_max": 286,
    # 右栏 = clamp(窗口宽 × right_ratio, right_min, right_max)
    "right_ratio": 0.196,
    "right_min": 320,
    "right_max": 360,
    # 中栏最小宽度
    "center_min": 320,

    # ---- 可拖拽分隔条：三栏之间两条竖向条 + 视频画面与拥堵状态卡之间的横向条 ----
    "splitter_size": 8,
    # 手动拖动后的栏宽约束：最小像素宽度 + 最多占窗口宽度的比例
    "left_drag_min": 236,
    "left_drag_max_ratio": 0.40,
    "right_drag_min": 280,
    "right_drag_max_ratio": 0.40,

    # ---- 中栏纵向初值：视频画面 : 拥堵状态指标区 ----
    "video_weight": 7,
    "state_weight": 0,
    "video_min_height": 200,
    "state_min_height": 132,
    "state_max_ratio": 0.55,
    # ---- 画面双联区：可拖动分隔条宽度 / 单侧画面最小宽度 ----
    "split_sash": 8,
    "video_min_width": 220,

    # ---- 主窗口：按屏幕工作区比例取尺寸并居中 ----
    "window_ratio_w": 0.94,
    "window_ratio_h": 0.92,
    "window_margin": 8,
    "window_min_w": 1024,
    "window_min_h": 640,

    # ---- 左栏控件请求宽度 ----
    "left_btn_full": 180,
    "left_btn_half": 88,
    "left_input_width": 8,
    # 左栏文本换行可用宽度 = 栏宽 - left_text_gutter
    "left_text_gutter": 44,
    "wrap_min": 150,

    # ---- 右下检测记录表：列宽按右栏宽度比例分配 ----
    "table_gutter": 28,
    "table_col_time": 0.20,
    "table_col_event": 0.24,
    "table_col_cls": 0.19,
    "table_col_count": 0.13,
    "table_col_min": 38,

    # ---- 画面角落角标 / 指标列最小宽度 ----
    "metrics_cols_min_width": 116,
    "run_cols_min_width": 86,
    "badge_pad": 6,
}


# ---------------------------------------------------------------------- #
# 按 DPI 放大像素常量
# ---------------------------------------------------------------------- #
# 字体是「点」，会随 DPI 自动放大；这里的像素常量必须同步放大，否则高 DPI 下
# 会出现「字变大、行高没变」的挤压（标题被裁、按钮文字贴边）。
_PX_KEYS = (
    "left", "right", "titlebar", "row_height", "scrollbar",
    "card_radius", "card_pad", "card_margin", "card_shadow",
    "shell_gap", "shell_gap_top",
    "left_min", "left_max", "right_min", "right_max", "center_min",
    "splitter_size", "left_drag_min", "right_drag_min",
    "video_min_height", "state_min_height", "split_sash", "video_min_width",
    "window_margin", "window_min_w", "window_min_h",
    "left_btn_full", "left_btn_half", "left_input_width",
    "left_text_gutter", "wrap_min",
    "table_gutter", "table_col_min",
    "metrics_cols_min_width", "run_cols_min_width", "badge_pad",
)

if UI_SCALE > 1.001:
    for _key in _PX_KEYS:
        LAYOUT[_key] = px(float(LAYOUT[_key]))  # type: ignore[assignment]
    for _key, _value in list(SPACING.items()):
        SPACING[_key] = px(float(_value))
    for _key, _value in list(RADIUS.items()):
        RADIUS[_key] = px(float(_value)) if _value < 100 else _value


def font(name: str) -> Tuple:
    """按层级名取字体元组，未命中时回退正文。"""
    value = FONTS.get(name)
    return value if isinstance(value, tuple) else FONTS["body"]  # type: ignore[return-value]