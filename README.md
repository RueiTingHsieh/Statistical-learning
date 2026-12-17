# Statistical learning

統計學習期末報告：茶葉產地鑑別（臺灣 vs 非臺灣）與混茶比例估計。

## 資料

`2026SL_projectDATA.csv`：480 筆茶葉樣本，22 個元素濃度（E1–E22），標籤為產地（Taiwan / 非 Taiwan）。
編號 302 與編號 17 的 22 個元素完全相同，刪除 302 後剩 479 筆。

## 1. 產地鑑別模型（`tea_origin_classify.R`）

- 前處理：刪除重複資料、元素濃度取 `log(x + 0.0001)`、`set.seed(121)` 分成 80% 訓練集與 20% 測試集
- 模型（11 個）：
  - Logistic regression
  - KNN（用 stepwise AIC 選變數）
  - LDA、QDA
  - Classification tree（cross-validation 修剪）
  - SVM：hard margin、soft margin、radial kernel、polynomial kernel
  - K-means clustering、Hierarchical clustering（分群後用多數決當分類器）
- 評估：10-fold cross-validation 的準確率、標準差，以及「臺灣被判成非臺灣」的筆數；測試集的 accuracy、sensitivity、specificity、混淆矩陣
- 選模型的標準（依老師要求）：先讓臺灣被判成非臺灣的筆數越少越好，再讓準確率越高越好 → 選出 SVM radial kernel
- 預測測試資料：用全部 479 筆重新建 SVM radial，讀入 `47Testing0.csv`，在原檔最後加一欄 `Prediction`（`Taiwan` / `non-Taiwan`），輸出成 `47Testing0_prediction.csv`
- 使用套件：`MASS`、`tree`、`e1071`、`class`

執行方式：把 `tea_origin_classify.R`、`2026SL_projectDATA.csv`、`47Testing0.csv` 放在同一個資料夾，工作目錄設在該資料夾後執行整份程式。

## 2. 混茶鑑別與混茶比例估計

待補
