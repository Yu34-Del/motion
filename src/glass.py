"""明亮玻璃质感皮肤引擎（纯 tkinter + Pillow，不引入额外依赖）。

设计说明
--------
tkinter 没有 alpha 通道、也没有 backdrop-filter，无法直接做「毛玻璃」。这里的做法是
把玻璃效果**预渲染成位图**，再由 Canvas 贴出来：

1. 背景：一张「浅蓝渐变 + 大范围光斑」的图，铺满窗口，随窗口尺寸重建；
2. 卡片：先裁出卡片所在位置的背景，再在裁片上叠一层半透明的卡片底色（带一点纵向
   渐变）、一层向下的柔和阴影和两道 1px 白色内高光，圆角之外保留背景本身。
   因为圆角处透出的是真实背景，"玻璃"看起来就是浮在背景上的；
3. 卡片内部是**纯色**（和卡片底色一致），所以内部的普通 tk 控件（Frame / Label /
   Entry / ttk）可以直接放上去，接缝看不出来，也不需要接管输入法。

这样既有玻璃的视觉层次，又保住了原生控件的可用性，代价是模糊是静态的
（视频、动画后面不会实时模糊）。
"""

from __future__ import annotations

import tkinter as tk
from typing import Optional, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageTk

RGB = Tuple[int, int, int]


# ---------------------------------------------------------------------- #
# 颜色小工具
# ---------------------------------------------------------------------- #
def to_rgb(color: str) -> RGB:
    """#RRGGBB -> (r, g, b)。"""
    value = color.lstrip("#")
    if len(value) != 6:
        return (255, 255, 255)
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


def to_hex(rgb: RGB) -> str:
    return "#%02X%02X%02X" % (max(0, min(255, int(rgb[0]))),
                              max(0, min(255, int(rgb[1]))),
                              max(0, min(255, int(rgb[2]))))


def lighten(color: str, amount: int) -> str:
    r, g, b = to_rgb(color)
    return to_hex((r + amount, g + amount, b + amount))


def mix(color_a: str, color_b: str, ratio: float) -> str:
    """按比例混合两个颜色（ratio=0 取 a，1 取 b）。"""
    a, b = to_rgb(color_a), to_rgb(color_b)
    return to_hex(tuple(a[i] + (b[i] - a[i]) * ratio for i in range(3)))


# ---------------------------------------------------------------------- #
# 背景
# ---------------------------------------------------------------------- #
# 光斑：(中心x, 中心y, 半径, 颜色, 不透明度)  坐标都是相对比例
_BLOBS = (
    (0.08, 0.04, 0.30, "#3F7BF0", 132),
    (0.92, 0.08, 0.36, "#4FB6F5", 110),
    (0.74, 1.02, 0.42, "#3E7BEA", 96),
    (0.24, 0.78, 0.26, "#8FC2FB", 118),
    (1.02, 0.62, 0.20, "#67E0F0", 84),
)


def build_backdrop(width: int, height: int,
                   top: str = "#D3E5FB",
                   mid: str = "#F5FAFF",
                   bottom: str = "#DCEAFC") -> Image.Image:
    """生成渐变 + 光斑背景。

    为了速度，光斑在 1/4 分辨率上绘制并模糊，再放大回目标尺寸——放大本身就会
    让过渡更柔和，比在大图上做大半径高斯模糊快得多。
    """
    width = max(64, int(width))
    height = max(64, int(height))
    scale = 0.25
    w = max(48, int(width * scale))
    h = max(48, int(height * scale))

    base = Image.new("RGB", (w, h), to_rgb(mid))
    draw = ImageDraw.Draw(base)
    c_top, c_mid, c_bottom = to_rgb(top), to_rgb(mid), to_rgb(bottom)
    split = 0.58
    for y in range(h):
        t = y / max(1, h - 1)
        if t < split:
            k = t / split
            color = tuple(int(c_top[i] + (c_mid[i] - c_top[i]) * k) for i in range(3))
        else:
            k = (t - split) / (1.0 - split)
            color = tuple(int(c_mid[i] + (c_bottom[i] - c_mid[i]) * k) for i in range(3))
        draw.line([(0, y), (w, y)], fill=color)

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    blur = max(5, int(w * 0.05))
    for cx, cy, r, color, alpha in _BLOBS:
        radius = r * w
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        ld.ellipse([cx * w - radius, cy * h - radius * 0.86,
                    cx * w + radius, cy * h + radius * 0.86],
                   fill=to_rgb(color) + (alpha,))
        layer = layer.filter(ImageFilter.GaussianBlur(blur))
        overlay = Image.alpha_composite(overlay, layer)

    composited = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    return composited.resize((width, height), Image.BICUBIC)


# ---------------------------------------------------------------------- #
# 卡片
# ---------------------------------------------------------------------- #
def rounded_rect(width: int, height: int, radius: int, fill: str,
                 border: Optional[str] = None, border_width: int = 1) -> Image.Image:
    """不带背景的圆角块（用于卡片内部的浅色指标砖）。"""
    width = max(4, int(width))
    height = max(4, int(height))
    radius = max(1, min(int(radius), min(width, height) // 2))
    scale = 4  # 画大 4 倍再缩小，圆角边缘才干净
    image = Image.new("RGBA", (width * scale, height * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle([0, 0, width * scale - 1, height * scale - 1],
                           radius=radius * scale, fill=to_rgb(fill) + (255,),
                           outline=(to_rgb(border) + (255,)) if border else None,
                           width=border_width * scale if border else 0)
    return image.resize((width, height), Image.LANCZOS)


def build_card(backdrop: Image.Image, box: Tuple[int, int, int, int],
               radius: int, fill: str, margin: int,
               shadow: int = 16, border_alpha: int = 205) -> Image.Image:
    """在背景裁片上渲染一张玻璃卡片，返回带外留白的图（留白用于投影）。

    box     : 卡片本体在背景图里的位置 (x, y, w, h)
    margin  : 卡片四周额外的留白（同时也是投影可见范围）
    """
    x, y, w, h = (int(v) for v in box)
    w = max(8, w)
    h = max(8, h)
    radius = max(1, min(int(radius), min(w, h) // 2))
    margin = max(0, int(margin))
    total_w, total_h = w + margin * 2, h + margin * 2

    # 1) 背景裁片（窗口比图大时裁片会越界，crop 会自动补黑边，这里先统一填充）
    canvas = Image.new("RGBA", (total_w, total_h), to_rgb(fill) + (255,))
    left, top = x - margin, y - margin
    src = backdrop.convert("RGBA")
    crop_box = (max(0, left), max(0, top),
                min(src.width, left + total_w), min(src.height, top + total_h))
    if crop_box[2] > crop_box[0] and crop_box[3] > crop_box[1]:
        patch = src.crop(crop_box)
        canvas.paste(patch, (crop_box[0] - left, crop_box[1] - top))

    # 2) 投影：圆角矩形下移一点再高斯模糊，叠在背景上
    if margin > 0 and shadow > 0:
        shadow_layer = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))
        sd = ImageDraw.Draw(shadow_layer)
        sd.rounded_rectangle([margin, margin + shadow * 0.35,
                              margin + w, margin + h + shadow * 0.35],
                             radius=radius, fill=(24, 68, 148, 64))
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(max(2, shadow * 0.42)))
        canvas = Image.alpha_composite(canvas, shadow_layer)

    # 3) 卡片本体：底色 + 很轻的纵向渐变（顶部略亮，模拟斜上方来光）
    card = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))
    cd = ImageDraw.Draw(card)
    fill_rgb = to_rgb(fill)
    top_rgb = to_rgb(lighten(fill, 6))
    for row in range(h):
        t = row / max(1, h - 1)
        color = tuple(int(top_rgb[i] + (fill_rgb[i] - top_rgb[i]) * t) for i in range(3))
        cd.line([(margin, margin + row), (margin + w - 1, margin + row)],
                fill=color + (255,))
    mask = Image.new("L", (total_w, total_h), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [margin, margin, margin + w - 1, margin + h - 1], radius=radius, fill=255)
    card.putalpha(mask)
    canvas = Image.alpha_composite(canvas, card)

    # 4) 描边与内高光：1px 亮边 + 1px 更淡的内圈，撑起"玻璃厚度"
    edge = ImageDraw.Draw(canvas)
    edge.rounded_rectangle([margin, margin, margin + w - 1, margin + h - 1],
                           radius=radius, outline=(255, 255, 255, border_alpha), width=1)
    if radius > 4:
        edge.rounded_rectangle([margin + 1, margin + 1, margin + w - 2, margin + h - 2],
                               radius=radius - 1, outline=(255, 255, 255, 92), width=1)
    return canvas.convert("RGB")


# ---------------------------------------------------------------------- #
# tk 组件
# ---------------------------------------------------------------------- #
class Skin:
    """窗口级皮肤：负责铺背景图，并在尺寸变化后通知卡片重绘。"""

    def __init__(self, master: tk.Misc,
                 top: str = "#D3E5FB", mid: str = "#F5FAFF", bottom: str = "#DCEAFC") -> None:
        self.master = master
        self._colors = (top, mid, bottom)
        self.image: Optional[Image.Image] = None
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._size: Tuple[int, int] = (0, 0)
        self._pending: Optional[str] = None

        self.canvas = tk.Canvas(master, bd=0, highlightthickness=0, bg=mid)
        self.canvas.place(x=0, y=0, relwidth=1.0, relheight=1.0)
        self._item = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<Configure>", self._on_configure)

    # -- 背景 ---------------------------------------------------------- #
    def _on_configure(self, event: "tk.Event") -> None:
        width, height = int(event.width), int(event.height)
        if width < 32 or height < 32:
            return
        if (width, height) == self._size:
            return
        self._size = (width, height)
        if self._pending is not None:
            try:
                self.master.after_cancel(self._pending)
            except Exception:
                pass
        # 拖拽窗口时连续触发 Configure，做一点防抖，避免每帧都重建整张背景
        self._pending = self.master.after(110, self._rebuild)

    def _rebuild(self) -> None:
        self._pending = None
        width, height = self._size
        if width < 32 or height < 32:
            return
        top, mid, bottom = self._colors
        self.image = build_backdrop(width, height, top, mid, bottom)
        self._photo = ImageTk.PhotoImage(self.image)
        self.canvas.itemconfigure(self._item, image=self._photo)
        for card in list(_CARDS):
            if card.winfo_exists():
                card.redraw()

    def origin(self) -> Tuple[int, int]:
        try:
            return int(self.master.winfo_rootx()), int(self.master.winfo_rooty())
        except tk.TclError:
            return 0, 0

    def refresh(self) -> None:
        """强制立刻重建（自检 / 截图脚本用，避免等防抖）。"""
        if self._pending is not None:
            try:
                self.master.after_cancel(self._pending)
            except Exception:
                pass
            self._pending = None
        self._rebuild()


_CARDS: "list" = []


class GlassCard(tk.Canvas):
    """玻璃卡片容器。

    用法：
        card = GlassCard(parent, skin, fill=BG, radius=18, pad=14)
        card.pack(...) / grid(...)
        把控件放进 card.body
    """

    def __init__(self, master: tk.Misc, skin: Skin, fill: str,
                 radius: int = 18, pad: int = 14, margin: int = 14,
                 shadow: int = 16, **kwargs) -> None:
        super().__init__(master, bd=0, highlightthickness=0, bg=fill, **kwargs)
        self.skin = skin
        self.fill = fill
        self.radius = radius
        self.pad = pad
        self.margin = margin
        self.shadow = shadow
        self.body = tk.Frame(self, bg=fill, bd=0, highlightthickness=0)
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._last_size: Tuple[int, int] = (0, 0)
        self._item = self.create_image(0, 0, anchor="nw")
        self.bind("<Configure>", self._on_configure)
        _CARDS.append(self)

    # -- 绘制 ---------------------------------------------------------- #
    def _on_configure(self, _event: "tk.Event") -> None:
        self.redraw()

    def redraw(self) -> None:
        width = int(self.winfo_width())
        height = int(self.winfo_height())
        if width < 8 or height < 8:
            return
        self._last_size = (width, height)
        total_w = width - self.margin * 2
        total_h = height - self.margin * 2
        self.body.place(x=self.margin + self.pad, y=self.margin + self.pad,
                        width=max(1, total_w - self.pad * 2),
                        height=max(1, total_h - self.pad * 2))

        backdrop = self.skin.image
        if backdrop is None:
            return
        root_x, root_y = self.skin.origin()
        try:
            box = (int(self.winfo_rootx()) - root_x,
                   int(self.winfo_rooty()) - root_y,
                   total_w, total_h)
        except tk.TclError:
            return
        image = build_card(backdrop, box, self.radius, self.fill,
                           self.margin, self.shadow)
        self._photo = ImageTk.PhotoImage(image)
        self.itemconfigure(self._item, image=self._photo)