# Statistical learning

統計學習期末報告：茶葉產地鑑別（臺灣 / 非臺灣）

資料：480 筆茶樣，22 種元素（E1–E22）

## 1. 產地鑑別模型

### LDA、QDA、Tree、Hierarchical clustering、SVM kernel（`tea_origin_models.R`）

- 前處理：元素濃度取 log；80% 訓練、20% 測試
- 模型：
  - LDA
  - QDA
  - 分類樹（以 CV 決定剪枝大小）
  - SVM（radial、polynomial kernel，以 CV 選參數）
  - 階層式分群（average linkage，依各群多數類別判斷產地）
- 評估：10-fold CV 準確率、測試集準確率、混淆矩陣、sensitivity / specificity
- 程式最後可讀入新的 testing data 直接預測

使用套件：MASS、tree、e1071、class

### Logistic、KNN、K-means clustering、SVM（hard / soft margin）

待補

## 2. 混茶鑑別與混茶比例估計

待補
