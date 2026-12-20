# -*- coding: utf-8 -*-
"""影像濾鏡工具箱 Image Filter Toolbox — Streamlit 版
執行：streamlit run app.py
"""
import glob
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

import processing as P

st.set_page_config(page_title="影像濾鏡工具箱", page_icon="🎨", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------ 共用小工具
def show_image(container, im, caption):
    """相容不同 Streamlit 版本的 st.image 寬度參數。"""
    try:
        container.image(im, caption=caption, width="stretch")
    except Exception:
        container.image(im, caption=caption, use_container_width=True)


@st.cache_data(show_spinner=False)
def make_sample(name: str):
    return P.SAMPLES[name]()


def asset_images():
    files = []
    for ext in ("jpg", "jpeg", "png", "bmp", "webp"):
        files += glob.glob(os.path.join(HERE, "assets", f"*.{ext}"))
    return sorted(files)


def get_input():
    """回傳 (RGB 陣列, 來源名稱)。沒有圖片時顯示提示並停止，不會空白或當掉。"""
    src = st.sidebar.radio("① 選擇輸入來源", ["範例圖片", "上傳圖片", "相機拍照"])
    data, name = None, "sample"
    if src == "範例圖片":
        extra = {f"assets/{os.path.basename(p)}": p for p in asset_images()}
        choice = st.sidebar.selectbox("範例", list(P.SAMPLES) + list(extra))
        if choice in P.SAMPLES:
            return make_sample(choice), "sample"
        with open(extra[choice], "rb") as f:
            data, name = f.read(), os.path.basename(extra[choice])
    elif src == "上傳圖片":
        up = st.sidebar.file_uploader("選擇圖片（PNG / JPG / BMP / WebP）", type=["png", "jpg", "jpeg", "bmp", "webp"])
        if up is None:
            st.info("👈 請先在左側上傳一張圖片，或切換成「範例圖片」馬上體驗。")
            st.stop()
        data, name = up.getvalue(), up.name
    else:
        cam = st.sidebar.camera_input("拍一張照片")
        if cam is None:
            st.info("👈 請允許瀏覽器使用相機後拍照，或改用其他輸入來源。")
            st.stop()
        data, name = cam.getvalue(), "camera"
    try:
        rgb, resized = P.load_image_bytes(data)
    except ValueError as e:
        st.error(f"❌ {e}")
        st.stop()
    if resized:
        st.sidebar.caption(f"圖片較大，已自動縮小到最長邊 {P.MAX_SIDE}px 以加快處理。")
    return rgb, name


# ------------------------------------------------------------------ 各功能的介面（回傳：結果影像, 說明文字, 額外內容函式）
def ui_adjust(rgb):
    c = st.sidebar.slider("對比 α", 0.2, 3.0, 1.0, 0.05, key="adj_c")
    b = st.sidebar.slider("亮度 β", -100, 100, 0, key="adj_b")
    g = st.sidebar.slider("Gamma（>1 變亮、<1 變暗）", 0.3, 3.0, 1.0, 0.05, key="adj_g")
    eq = st.sidebar.checkbox("亮度通道直方圖等化", key="adj_eq")
    out = P.adjust(rgb, c, b, g, eq)

    def extra():
        if st.checkbox("顯示亮度直方圖（處理前 vs 處理後）", value=True, key="adj_hist"):
            fig, ax = plt.subplots(figsize=(7, 2.6))
            for im, label, col in [(rgb, "before", "#94a3b8"), (out, "after", "#2563eb")]:
                ax.plot(np.bincount(P.luminance(im).ravel(), minlength=256), color=col, label=label, lw=1.2)
            ax.set_xlim(0, 255); ax.set_xlabel("Intensity (0-255)"); ax.set_ylabel("Pixel count"); ax.legend()
            fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    return out, f"亮度/對比/Gamma 調整後（α={c}, β={b}, γ={g}{'，已等化' if eq else ''}）", extra


def ui_smooth(rgb):
    mode = st.sidebar.selectbox("濾波方式", ["高斯模糊", "中值濾波", "雙邊濾波", "銳化 (Unsharp Mask)"], key="sm_mode")
    if mode == "雙邊濾波":
        k = st.sidebar.slider("鄰域直徑 d", 1, 15, 9, key="sm_d")
        sc = st.sidebar.slider("色彩/空間 σ", 10, 150, 50, key="sm_sc")
        out = P.smooth(rgb, mode, k, sc)
    elif mode == "銳化 (Unsharp Mask)":
        k = st.sidebar.slider("模糊半徑（越大越強調粗邊緣）", 1, 31, 7, key="sm_r")
        amt = st.sidebar.slider("銳化強度", 0.0, 4.0, 1.5, 0.1, key="sm_amt")
        out = P.smooth(rgb, mode, k, amount=amt)
    else:
        k = st.sidebar.slider("核大小（奇數）", 1, 31, 7, 2, key="sm_k")
        out = P.smooth(rgb, mode, k)
    return out, f"{mode}（參數 = {k}）", None


def ui_edges(rgb):
    mode = st.sidebar.selectbox("邊緣演算法", ["Canny", "Sobel", "Laplacian"], key="ed_mode")
    low, high, k, ov = 80, 160, 3, False
    if mode == "Canny":
        low = st.sidebar.slider("低閾值", 0, 255, 80, key="ed_lo")
        high = st.sidebar.slider("高閾值", 0, 400, 160, key="ed_hi")
        ov = st.sidebar.checkbox("把邊緣以紅色疊在原圖上", key="ed_ov")
    else:
        k = st.sidebar.slider("核大小（奇數）", 3, 7, 3, 2, key="ed_k")
    out = P.edges(rgb, mode, low, high, k, ov)
    return out, f"{mode} 邊緣偵測結果", None


def ui_binary(rgb):
    method = st.sidebar.selectbox("二值化方法", ["Otsu 自動閾值", "手動閾值", "自適應閾值"], key="bn_m")
    th, blk, c = 127, 11, 5
    if method == "手動閾值":
        th = st.sidebar.slider("閾值", 0, 255, 127, key="bn_t")
    elif method == "自適應閾值":
        blk = st.sidebar.slider("鄰域大小（奇數）", 3, 101, 31, 2, key="bn_b")
        c = st.sidebar.slider("常數 C（越大越偏白）", -10, 30, 10, key="bn_c")
    inv = st.sidebar.checkbox("反相（黑白對調）", key="bn_inv")
    st.sidebar.markdown("**形態學後處理**")
    mo = st.sidebar.selectbox("運算", list(P.MORPH_OPS), key="bn_mo")
    mk, sh = 3, "矩形"
    if mo != "無":
        mk = st.sidebar.slider("結構元素大小", 1, 21, 3, 2, key="bn_mk")
        sh = st.sidebar.selectbox("結構元素形狀", list(P.MORPH_SHAPES), key="bn_sh")
    out, used = P.binarize(rgb, method, th, blk, c, mo, mk, sh, inv)

    def extra():
        if used is not None:
            st.metric("實際使用的閾值", f"{used:.0f}")
        st.caption("提示：切到「有陰影的文件」範例，比較 Otsu 與自適應閾值的差別。")
    return out, f"{method}" + ("" if mo == "無" else f" + {mo}"), extra


def ui_color(rgb):
    color = st.sidebar.selectbox("目標顏色", list(P.HUE_PRESETS) + ["自訂"], key="cl_c")
    hr = (0, 179)
    if color == "自訂":
        hr = st.sidebar.slider("色相 H 範圍 (0–179)", 0, 179, (100, 130), key="cl_h")
    smin = st.sidebar.slider("最低飽和度 S", 0, 255, 70, key="cl_s")
    vmin = st.sidebar.slider("最低明度 V", 0, 255, 50, key="cl_v")
    bg = st.sidebar.radio("其他區域", ["灰階", "黑色"], horizontal=True, key="cl_bg")
    clean = st.sidebar.checkbox("開運算去除雜點", value=True, key="cl_cl")
    out, mask, ratio = P.color_segment(rgb, color, hr, smin, vmin, bg, clean)

    def extra():
        st.metric("命中像素比例", f"{ratio * 100:.1f}%")
        show_image(st, mask, "遮罩（白色 = 被選中的顏色）")
    return out, f"只保留「{color}」色", extra


def ui_face(rgb):
    action = st.sidebar.radio("遮蔽方式", ["馬賽克", "高斯模糊", "只標框"], key="fc_a")
    strength = st.sidebar.slider("遮蔽強度", 4, 40, 12, key="fc_s")
    scale = st.sidebar.slider("scaleFactor（越小越細緻、越慢）", 1.03, 1.5, 1.1, 0.01, key="fc_sc")
    nb = st.sidebar.slider("minNeighbors（越大越嚴格）", 1, 10, 5, key="fc_nb")
    ms = st.sidebar.slider("最小人臉尺寸 (px)", 20, 200, 40, key="fc_ms")
    box = st.sidebar.checkbox("畫出邊界框", value=True, key="fc_box")
    try:
        out, faces = P.face_privacy(rgb, action, scale, nb, ms, strength, box)
    except RuntimeError as e:
        st.error(f"❌ 人臉偵測模組無法使用：{e}")
        return rgb, "（人臉偵測未執行）", None

    def extra():
        st.metric("偵測到的人臉數", len(faces))
        if faces:
            st.dataframe(faces, hide_index=True)
        else:
            st.warning("沒有偵測到人臉。請改用含正面清晰人臉的照片，或調低 minNeighbors／最小尺寸。（內建範例圖不含人臉）")
    return out, f"人臉{action}結果", extra


TOOLS = {
    "🎚️ 亮度・對比・Gamma": (ui_adjust, "**線性點運算** g = α·f + β 調整對比與亮度；**Gamma 校正** 以 255·(f/255)^(1/γ) 非線性提亮暗部或壓暗亮部；"
                             "**直方圖等化** 重新分配亮度通道 (Y) 的灰階分布以拉開對比。對照下方直方圖可以看到分布如何被拉伸或平移。"),
    "🌫️ 模糊與銳化": (ui_smooth, "**高斯模糊** 以高斯權重做加權平均，抑制高頻雜訊；**中值濾波** 取鄰域中位數，對椒鹽雜訊特別有效；"
                      "**雙邊濾波** 同時考慮空間與色彩距離，模糊平坦區但保留邊緣；**Unsharp Mask** 以 原圖+強度×(原圖−模糊圖) 強化細節。"),
    "✏️ 邊緣偵測": (ui_edges, "先灰階並高斯去噪。**Canny**：計算梯度 → 非極大值抑制 → 雙閾值與滯後連接，低閾值決定『可能是邊』、高閾值決定『一定是邊』；"
                   "**Sobel** 以一階導數核估計 x/y 梯度並取振幅；**Laplacian** 以二階導數找亮度劇變處。"),
    "⚫ 二值化與形態學": (ui_binary, "**手動閾值** 由使用者決定；**Otsu** 自動找出使前景／背景類間變異最大的全域閾值；**自適應閾值** 以每個像素鄰域的高斯加權平均決定局部閾值，"
                       "能處理光照不均。**形態學** 以結構元素做侵蝕（縮小白區）、膨脹（擴大白區）、開運算（先侵蝕再膨脹，去小白點）、閉運算（先膨脹再侵蝕，補小黑洞）。"),
    "🎨 HSV 色彩分割": (ui_color, "把影像由 RGB 轉到 **HSV**（色相 H、飽和度 S、明度 V），用 `cv2.inRange` 選出指定色相範圍並限制 S、V 下限，得到遮罩後保留該顏色、其餘變灰或變黑。"
                       "HSV 讓『顏色』與『亮度』分離，比直接在 RGB 設門檻更穩定；紅色色相跨越 0°，因此用兩段範圍合併。"),
    "🙂 人臉偵測與隱私遮蔽": (ui_face, "使用 **Haar-Cascade**（Viola–Jones）：以積分圖快速計算 Haar 特徵，AdaBoost 挑選有效特徵，並以多級串接分類器快速排除非人臉區域。"
                          "偵測到的人臉區域（ROI）可做**馬賽克**（縮小再以最近鄰放大）或**高斯模糊**，用於隱私保護。信心分數為最後一級的 levelWeight，並非 0–1 機率。"),
}


# ------------------------------------------------------------------ 主畫面
st.title("🎨 影像濾鏡工具箱")
st.caption("上傳圖片（或用範例／相機）→ 選擇功能 → 拖動左側參數 → 即時比較處理前後，並可下載結果。")

rgb, src_name = get_input()
st.sidebar.markdown("---")
tool = st.sidebar.radio("② 選擇功能", list(TOOLS))
st.sidebar.markdown("---")
st.sidebar.subheader("③ 調整參數")

fn, explain = TOOLS[tool]
t0 = time.perf_counter()
try:
    out, caption, extra = fn(rgb)
except Exception as e:  # 最後一道防線：任何意外都用訊息提示，而不是整頁崩潰
    st.error(f"處理時發生錯誤：{e}")
    st.stop()
ms = (time.perf_counter() - t0) * 1000

st.subheader(tool)
c1, c2 = st.columns(2)
show_image(c1, rgb, f"處理前（{rgb.shape[1]}×{rgb.shape[0]}）")
show_image(c2, out, f"處理後：{caption}")

m1, m2 = st.columns([1, 3])
m1.metric("處理時間", f"{ms:.0f} ms")
m2.download_button("⬇️ 下載處理結果 (PNG)", P.to_png_bytes(out), file_name=f"result_{os.path.splitext(src_name)[0]}.png", mime="image/png")

if extra:
    extra()
with st.expander("📖 這個功能的原理"):
    st.markdown(explain)
