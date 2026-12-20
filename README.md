# 🎨 影像濾鏡工具箱 Image Filter Toolbox

> 上傳（或用範例／相機）一張圖片，用六種影像處理功能即時比較處理前後，並下載結果。

**🔗 執行網址（免安裝，點開即用）：<[https://【你的app名】.streamlit.app](https://image-filter-toolbox-9wdduilftnkpr5f8avmn2h.streamlit.app/)>**

> 首次開啟若 App 休眠，請稍候數十秒喚醒。

## 功能清單

| 功能 | 可調參數 | 對應課程內容 |
|---|---|---|
| 🎚️ 亮度・對比・Gamma | 對比 α、亮度 β、Gamma、直方圖等化；附亮度直方圖前後對照 | 點運算、直方圖、色彩空間 (YUV) |
| 🌫️ 模糊與銳化 | 高斯／中值／雙邊／Unsharp Mask，核大小與強度 | 空間濾波、卷積 |
| ✏️ 邊緣偵測 | Canny（雙閾值、可疊加原圖）、Sobel、Laplacian | 梯度與邊緣 |
| ⚫ 二值化與形態學 | 手動／Otsu／自適應閾值；侵蝕、膨脹、開、閉運算；結構元素大小與形狀 | 影像分割、形態學 |
| 🎨 HSV 色彩分割 | 目標色、色相範圍、S／V 下限、背景處理 | 色彩空間 (HSV) |
| 🙂 人臉偵測與隱私遮蔽 | 馬賽克／模糊／只標框、強度、scaleFactor、minNeighbors、最小尺寸 | Haar-Cascade、ROI |

其他：內建 3 張範例圖、支援上傳／相機拍照、處理前後並排對照、結果 PNG 下載、處理時間顯示、
無圖片／壞檔／無人臉等情況皆有提示訊息。

## 操作方式

1. 左側 **① 選擇輸入來源**：範例圖片（預設）、上傳圖片或相機拍照。
2. **② 選擇功能**。
3. **③ 調整參數**，右側主畫面即時更新「處理前／處理後」。
4. 按「下載處理結果」存成 PNG；展開「這個功能的原理」可閱讀演算法說明。

建議體驗：用「有陰影的文件」範例，在「二值化」功能比較 *Otsu* 與 *自適應閾值*。

## 使用技術

Python 3.11+、Streamlit、OpenCV (`opencv-python-headless` 4.x)、NumPy、Pillow、Matplotlib。

## 專案結構

```
app.py              # Streamlit 介面
processing.py       # 影像處理核心函式（可獨立測試）
test_processing.py  # 自我檢查：python test_processing.py
requirements.txt
assets/             # （選配）放自己的範例圖，會自動出現在「範例」清單
```

## 本機執行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 執行截圖

（請放入 `screenshots/` 並在此引用，例如 `![濾波](screenshots/filter.png)`）

## 參考資料

- OpenCV 文件：https://docs.opencv.org/4.x/
- Streamlit 文件：https://docs.streamlit.io/
- 範例圖片皆由程式合成，無外部圖片版權問題。
