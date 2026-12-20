# -*- coding: utf-8 -*-
"""影像處理核心函式（不依賴 Streamlit，可單獨測試）。
所有函式輸入輸出皆為 RGB、uint8 的 NumPy 陣列 (H, W, 3)。
"""
import io
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 1280  # 太大的圖先縮小，避免雲端記憶體不足或操作卡頓


# ------------------------------------------------------------------ 輸入／輸出
def load_image_bytes(data: bytes, max_side: int = MAX_SIDE):
    """從位元組讀圖 → (RGB 陣列, 是否被縮小)。讀不了就丟 ValueError。"""
    try:
        pil = Image.open(io.BytesIO(data))
        pil.load()
    except Exception as e:  # 非圖片、檔案損毀、格式不支援
        raise ValueError("無法讀取這個檔案，請確認它是 PNG、JPG、BMP 或 WebP 圖片。") from e
    pil = ImageOps.exif_transpose(pil).convert("RGB")
    resized = False
    if max(pil.size) > max_side:
        pil.thumbnail((max_side, max_side), Image.LANCZOS)
        resized = True
    return np.array(pil), resized


def to_png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def gray_to_rgb(g: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)


def odd(k: int, minimum: int = 1) -> int:
    k = max(int(k), minimum)
    return k if k % 2 == 1 else k + 1


# ------------------------------------------------------------------ 內建範例圖
def _noise(img, sigma, seed):
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def sample_shapes() -> np.ndarray:
    """彩色圖形：適合示範濾波、邊緣、HSV 色彩分割。"""
    h, w = 420, 640
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([xx / w * 120 + 100, yy / h * 100 + 120, 170 + 40 * np.sin(xx / 45)], -1)
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.circle(img, (140, 140), 80, (255, 205, 0), -1)
    cv2.rectangle(img, (260, 60), (420, 220), (220, 30, 30), -1)
    cv2.fillPoly(img, [np.array([[470, 220], [560, 60], [620, 220]])], (30, 160, 60))
    cv2.ellipse(img, (190, 330), (130, 55), 0, 0, 360, (40, 80, 220), -1)
    cv2.circle(img, (450, 330), 50, (150, 60, 170), -1)
    cv2.putText(img, "Image Filter Toolbox", (230, 405), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return _noise(img, 5, 1)


def sample_lowcontrast() -> np.ndarray:
    """偏暗、低對比的風景：適合示範亮度／對比／Gamma 與直方圖等化。"""
    h, w = 420, 640
    yy, _ = np.mgrid[0:h, 0:w]
    sky = np.stack([120 + yy / h * 80, 160 + yy / h * 60, 230 - yy / h * 20], -1).astype(np.uint8)
    cv2.circle(sky, (500, 100), 45, (255, 240, 180), -1)
    cv2.fillPoly(sky, [np.array([[0, 300], [120, 170], [260, 290], [380, 190], [520, 300], [640, 230], [640, 420], [0, 420]])], (50, 90, 60))
    cv2.fillPoly(sky, [np.array([[0, 360], [200, 300], [400, 350], [640, 310], [640, 420], [0, 420]])], (30, 60, 40))
    low = (60 + sky.astype(np.float32) * 0.35)  # 壓縮動態範圍 → 灰濛濛
    return _noise(low, 3, 2)


def sample_document() -> np.ndarray:
    """有陰影的文件：全域閾值（Otsu）會失敗，自適應閾值可以救回來。"""
    h, w = 420, 600
    page = np.full((h, w, 3), 235, np.uint8)
    lines = ["Digital Image Processing", "Thresholding & Morphology", "Adaptive vs Otsu", "Shadows break global methods", "Local statistics fix it"]
    for i, t in enumerate(lines):
        cv2.putText(page, t, (30, 70 + i * 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (35, 35, 35), 2)
    shade = np.linspace(0.35, 1.0, w)[None, :, None]
    return _noise(page * shade, 4, 3)


SAMPLES = {"彩色圖形（濾波／邊緣／色彩分割）": sample_shapes,
           "低對比風景（亮度／直方圖）": sample_lowcontrast,
           "有陰影的文件（二值化／形態學）": sample_document}


# ------------------------------------------------------------------ 功能 1：亮度・對比・Gamma
def adjust(rgb, contrast=1.0, brightness=0, gamma=1.0, equalize=False):
    """g = α·f + β，再做 Gamma 校正；可選擇對 Y（亮度）通道做直方圖等化。"""
    out = np.clip(rgb.astype(np.float32) * contrast + brightness, 0, 255).astype(np.uint8)
    if abs(gamma - 1.0) > 1e-6:
        lut = (np.linspace(0, 1, 256) ** (1.0 / gamma) * 255).astype(np.uint8)
        out = cv2.LUT(out, lut)
    if equalize:
        yuv = cv2.cvtColor(out, cv2.COLOR_RGB2YUV)
        yuv[..., 0] = cv2.equalizeHist(yuv[..., 0])
        out = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
    return out


def luminance(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


# ------------------------------------------------------------------ 功能 2：濾波（模糊／銳化）
def smooth(rgb, mode="高斯模糊", ksize=5, sigma_color=50, amount=1.0):
    if mode == "高斯模糊":
        k = odd(ksize)
        return cv2.GaussianBlur(rgb, (k, k), 0)
    if mode == "中值濾波":
        return cv2.medianBlur(rgb, odd(ksize, 3))
    if mode == "雙邊濾波":
        return cv2.bilateralFilter(rgb, int(min(max(ksize, 1), 15)), sigma_color, sigma_color)
    if mode == "銳化 (Unsharp Mask)":
        blur = cv2.GaussianBlur(rgb, (0, 0), max(ksize / 3.0, 0.5))
        return cv2.addWeighted(rgb, 1 + amount, blur, -amount, 0)
    raise ValueError(f"未知的濾波模式：{mode}")


# ------------------------------------------------------------------ 功能 3：邊緣偵測
def edges(rgb, mode="Canny", low=80, high=160, ksize=3, overlay=False):
    gray = cv2.GaussianBlur(luminance(rgb), (5, 5), 0)
    if mode == "Canny":
        e = cv2.Canny(gray, low, max(high, low + 1))
        if overlay:
            out = rgb.copy(); out[e > 0] = (255, 0, 0); return out
        return gray_to_rgb(e)
    if mode == "Sobel":
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=odd(ksize, 3)); gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=odd(ksize, 3))
        mag = cv2.magnitude(gx, gy)
    elif mode == "Laplacian":
        mag = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=odd(ksize, 1)))
    else:
        raise ValueError(f"未知的邊緣模式：{mode}")
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray_to_rgb(mag)


# ------------------------------------------------------------------ 功能 4：二值化與形態學
MORPH_OPS = {"無": None, "侵蝕 (Erode)": cv2.MORPH_ERODE, "膨脹 (Dilate)": cv2.MORPH_DILATE,
             "開運算 (去小白點)": cv2.MORPH_OPEN, "閉運算 (補小黑洞)": cv2.MORPH_CLOSE}
MORPH_SHAPES = {"矩形": cv2.MORPH_RECT, "橢圓": cv2.MORPH_ELLIPSE, "十字": cv2.MORPH_CROSS}


def binarize(rgb, method="Otsu 自動閾值", thresh=127, block=11, c=5, morph="無", mk=3, shape="矩形", invert=False):
    """回傳 (二值影像 RGB, 實際使用的閾值或 None)。"""
    gray = cv2.GaussianBlur(luminance(rgb), (3, 3), 0)
    used = None
    if method == "手動閾值":
        used, b = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    elif method == "Otsu 自動閾值":
        used, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "自適應閾值":
        b = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, odd(block, 3), c)
    else:
        raise ValueError(f"未知的二值化方法：{method}")
    if invert:
        b = cv2.bitwise_not(b)
    op = MORPH_OPS[morph]
    if op is not None:
        k = cv2.getStructuringElement(MORPH_SHAPES[shape], (odd(mk), odd(mk)))
        b = cv2.morphologyEx(b, op, k)
    return gray_to_rgb(b), (None if used is None else float(used))


# ------------------------------------------------------------------ 功能 5：HSV 色彩分割
HUE_PRESETS = {"紅": [(0, 10), (170, 179)], "橙": [(11, 22)], "黃": [(23, 33)], "綠": [(34, 85)],
               "青": [(86, 99)], "藍": [(100, 130)], "紫": [(131, 160)]}


def color_segment(rgb, color="紅", hue_range=(0, 179), s_min=70, v_min=50, background="灰階", clean=True):
    """回傳 (結果影像, 遮罩 RGB, 命中像素比例)。"""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    ranges = [tuple(hue_range)] if color == "自訂" else HUE_PRESETS[color]
    mask = np.zeros(rgb.shape[:2], np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array([lo, s_min, v_min], np.uint8), np.array([hi, 255, 255], np.uint8))
    if clean:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    bg = gray_to_rgb(luminance(rgb)) if background == "灰階" else np.zeros_like(rgb)
    out = np.where(mask[..., None] > 0, rgb, bg)
    return out, gray_to_rgb(mask), float((mask > 0).mean())


# ------------------------------------------------------------------ 功能 6：人臉偵測與隱私遮蔽
def cascade_available() -> bool:
    return hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data")


@lru_cache(maxsize=1)
def get_cascade():
    if not cascade_available():
        raise RuntimeError(f"目前的 OpenCV {cv2.__version__} 不含 Haar 人臉偵測，需要 opencv-python-headless 4.x。")
    clf = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if clf.empty():
        raise RuntimeError("無法載入 Haar 人臉模型檔。")
    return clf


def face_privacy(rgb, action="馬賽克", scale=1.1, neighbors=5, min_size=40, strength=12, draw_box=True):
    """回傳 (結果影像, 人臉清單)。清單每筆含座標與信心分數 (levelWeight)。"""
    gray = cv2.equalizeHist(luminance(rgb))
    boxes, _, weights = get_cascade().detectMultiScale3(
        gray, scaleFactor=scale, minNeighbors=int(neighbors), minSize=(int(min_size), int(min_size)), outputRejectLevels=True)
    out = rgb.copy(); found = []
    for (x, y, w, h), s in zip(boxes, np.ravel(weights)):
        roi = out[y:y + h, x:x + w]
        if action == "馬賽克":
            small = cv2.resize(roi, (max(1, w // int(strength)), max(1, h // int(strength))), interpolation=cv2.INTER_LINEAR)
            roi[:] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        elif action == "高斯模糊":
            k = odd(max(3, int(w * strength / 40)))
            roi[:] = cv2.GaussianBlur(roi, (k, k), 0)
        if draw_box or action == "只標框":
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), max(2, rgb.shape[1] // 400))
        found.append({"x": int(x), "y": int(y), "寬": int(w), "高": int(h), "信心分數": round(float(s), 2)})
    return out, found
