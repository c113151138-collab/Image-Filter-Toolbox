"""快速自我檢查：python test_processing.py"""
import numpy as np, cv2
import processing as P

def ok(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name, detail); assert cond, name

for n, f in P.SAMPLES.items():
    im = f(); ok(f"sample {n}", im.dtype == np.uint8 and im.ndim == 3 and im.shape[2] == 3, im.shape)
shapes, low, doc = (f() for f in P.SAMPLES.values())

o = P.adjust(low, 2.0, 0, 1.0, False); ok("對比增加 → 標準差變大", o.std() > low.std(), f"{low.std():.1f}->{o.std():.1f}")
o = P.adjust(low, 1, 0, 2.0); ok("Gamma>1 變亮", o.mean() > low.mean())
o = P.adjust(low, 1, 0, 1.0, True); ok("直方圖等化 → 動態範圍擴大", np.ptp(P.luminance(o)) > np.ptp(P.luminance(low)))
for m in ["高斯模糊", "中值濾波", "雙邊濾波", "銳化 (Unsharp Mask)"]:
    o = P.smooth(shapes, m, 7, 50, 1.5); ok(f"smooth {m}", o.shape == shapes.shape and o.dtype == np.uint8)
ok("高斯模糊降低高頻", cv2.Laplacian(P.luminance(P.smooth(shapes, "高斯模糊", 9)), cv2.CV_64F).var() < cv2.Laplacian(P.luminance(shapes), cv2.CV_64F).var())
for m in ["Canny", "Sobel", "Laplacian"]:
    o = P.edges(shapes, m, 80, 160, 3); ok(f"edges {m}", o.shape == shapes.shape)
ok("Canny overlay", P.edges(shapes, "Canny", overlay=True).shape == shapes.shape)
ok("Canny 低閾值邊緣較多", (P.edges(shapes, "Canny", 20, 40)[..., 0] > 0).sum() >= (P.edges(shapes, "Canny", 150, 300)[..., 0] > 0).sum())
b, t = P.binarize(doc, "Otsu 自動閾值"); ok("Otsu 回傳閾值", t is not None and 0 <= t <= 255, f"t={t}")
b2, t2 = P.binarize(doc, "自適應閾值", block=31, c=10); ok("自適應 無閾值", t2 is None)
w_otsu, w_ad = (b[..., 0] > 0).mean(), (b2[..., 0] > 0).mean()
print(f"  文件白色比例 Otsu={w_otsu:.2f} 自適應={w_ad:.2f}")
ok("陰影文件：自適應保留更多白底", w_ad > w_otsu)
for mo in P.MORPH_OPS:
    for sh in P.MORPH_SHAPES:
        o, _ = P.binarize(doc, "手動閾值", 120, morph=mo, mk=5, shape=sh, invert=True); assert o.shape == doc.shape
ok("形態學全組合", True)
out, mask, r = P.color_segment(shapes, "紅"); ok("紅色分割有命中", r > 0.01, f"{r:.3f}")
ok("遮罩外變灰", np.all(out[mask[..., 0] == 0][:5, 0] == out[mask[..., 0] == 0][:5, 1]))
for c in P.HUE_PRESETS: _, _, r = P.color_segment(shapes, c); print(f"  {c} 命中 {r:.3f}")
_, _, r = P.color_segment(shapes, "自訂", (100, 130), 70, 50, "黑色"); ok("自訂藍色", r > 0.01, f"{r:.3f}")
try:
    P.load_image_bytes(b"not an image"); ok("壞檔應丟 ValueError", False)
except ValueError as e: ok("壞檔 → ValueError", True, str(e))
big = np.zeros((3000, 2000, 3), np.uint8); import io; from PIL import Image
bb = io.BytesIO(); Image.fromarray(big).save(bb, "PNG"); a, rs = P.load_image_bytes(bb.getvalue()); ok("大圖自動縮小", rs and max(a.shape[:2]) <= P.MAX_SIDE, a.shape)
ok("PNG 輸出", P.to_png_bytes(shapes)[:4] == b"\x89PNG")
try:
    out, faces = P.face_privacy(shapes); ok("人臉偵測可執行（合成圖應為 0 張）", isinstance(faces, list), len(faces))
except RuntimeError as e:
    ok("此環境無 Haar 模型 → RuntimeError（App 會顯示提示；請在 OpenCV 4.x 驗證）", True, str(e))
print("ALL DONE")
