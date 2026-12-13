df <- read.csv("2026SL_projectDATA.csv")
summary(df)

df <- df[, -1]

# 1 = Taiwan, 0 = non-Taiwan
df$y <- ifelse(df$Country == "Taiwan", 1, 0)
df$Country <- NULL

# log transformation
df[, 1:22] <- log(df[, 1:22] + 0.0001)
df$y <- factor(df$y)

# 80% training data
set.seed(121)
n <- nrow(df)
train_idx <- sample(1:n, size = round(0.8 * n))

train_df <- df[train_idx, ]
test_df  <- df[-train_idx, ]

library(MASS)
library(tree)
library(e1071)
library(class)

# null classifier
mean(test_df$y == 1)


# ===== Tree =====
set.seed(121)
tree_fit <- tree(y ~ ., data = train_df)
summary(tree_fit)
cv_tree <- cv.tree(tree_fit, FUN = prune.misclass)
cv_tree
plot(cv_tree$size, cv_tree$dev, type = "b")
best_size <- cv_tree$size[which.min(cv_tree$dev)]
prune_fit <- prune.misclass(tree_fit, best = best_size)
plot(prune_fit)
text(prune_fit, pretty = 0)


# ===== SVM (radial / polynomial kernel) =====
set.seed(121)
tune_rad <- tune(svm, y ~ ., data = train_df, kernel = "radial",
                 ranges = list(cost = c(0.1, 1, 10, 100, 1000),
                               gamma = c(0.01, 0.05, 0.1, 0.5, 1)))
summary(tune_rad)
best_rad <- tune_rad$best.parameters

set.seed(121)
tune_poly <- tune(svm, y ~ ., data = train_df, kernel = "polynomial",
                  ranges = list(cost = c(0.1, 1, 10, 100),
                                degree = c(2, 3)))
summary(tune_poly)
best_poly <- tune_poly$best.parameters


# ===== Hierarchical clustering =====
hc_predict <- function(train, test, k) {
  sd_train <- scale(train[, 1:22])
  sd_test  <- scale(test[, 1:22], center = attr(sd_train, "scaled:center"),
                    scale = attr(sd_train, "scaled:scale"))
  hc_out <- hclust(dist(sd_train), method = "average")
  hc_clusters <- cutree(hc_out, k)
  hc_label <- tapply(train$y, hc_clusters, function(v) names(which.max(table(v))))
  test_clusters <- knn(sd_train, sd_test, hc_clusters, k = 1)
  factor(hc_label[as.character(test_clusters)], levels = c("0", "1"))
}

sd_train <- scale(train_df[, 1:22])
hc_out <- hclust(dist(sd_train), method = "average")
plot(hc_out, labels = train_df$y, main = "Average Linkage", xlab = "", sub = "", ylab = "")


# 10-Fold Cross-Validation
K <- 10
set.seed(121)
folds <- sample(rep(1:K, length.out = nrow(train_df)))

# choose number of clusters
k_list <- seq(2, 40, by = 2)
hc_cv <- matrix(0, nrow = K, ncol = length(k_list))
for (k in 1:K) {
  tr <- train_df[folds != k, ]
  va <- train_df[folds == k, ]
  for (j in 1:length(k_list)) {
    hc_cv[k, j] <- mean(hc_predict(tr, va, k_list[j]) == va$y)
  }
}
plot(k_list, colMeans(hc_cv), type = "b", xlab = "number of clusters", ylab = "CV accuracy")
best_k <- k_list[which.max(colMeans(hc_cv))]
best_k

# compare models
cv_acc <- matrix(0, nrow = K, ncol = 6)
colnames(cv_acc) <- c("LDA", "QDA", "Tree", "SVM_radial", "SVM_poly", "HClust")

for (k in 1:K) {
  tr <- train_df[folds != k, ]
  va <- train_df[folds == k, ]

  lda_cv <- lda(y ~ ., data = tr)
  qda_cv <- qda(y ~ ., data = tr)
  tree_cv <- prune.misclass(tree(y ~ ., data = tr), best = best_size)
  rad_cv <- svm(y ~ ., data = tr, kernel = "radial", cost = best_rad$cost, gamma = best_rad$gamma)
  poly_cv <- svm(y ~ ., data = tr, kernel = "polynomial", cost = best_poly$cost, degree = best_poly$degree)

  cv_acc[k, 1] <- mean(predict(lda_cv, va)$class == va$y)
  cv_acc[k, 2] <- mean(predict(qda_cv, va)$class == va$y)
  cv_acc[k, 3] <- mean(predict(tree_cv, va, type = "class") == va$y)
  cv_acc[k, 4] <- mean(predict(rad_cv, va) == va$y)
  cv_acc[k, 5] <- mean(predict(poly_cv, va) == va$y)
  cv_acc[k, 6] <- mean(hc_predict(tr, va, best_k) == va$y)
}
cat("=== 10-Fold CV 準確率 (%) ===\n")
print(round(colMeans(cv_acc) * 100, 2))


# ===== Test data =====
lda_fit  <- lda(y ~ ., data = train_df)
qda_fit  <- qda(y ~ ., data = train_df)
rad_fit  <- svm(y ~ ., data = train_df, kernel = "radial", cost = best_rad$cost, gamma = best_rad$gamma)
poly_fit <- svm(y ~ ., data = train_df, kernel = "polynomial", cost = best_poly$cost, degree = best_poly$degree)

pred_1 <- predict(lda_fit, test_df)$class
pred_2 <- predict(qda_fit, test_df)$class
pred_3 <- predict(prune_fit, test_df, type = "class")
pred_4 <- predict(rad_fit, test_df)
pred_5 <- predict(poly_fit, test_df)
pred_6 <- hc_predict(train_df, test_df, best_k)

pred_list <- list(LDA = pred_1, QDA = pred_2, Tree = pred_3,
                  SVM_radial = pred_4, SVM_poly = pred_5, HClust = pred_6)

result <- sapply(pred_list, function(p) c(
  Accuracy    = mean(p == test_df$y),
  Sensitivity = mean(p[test_df$y == 1] == 1),
  Specificity = mean(p[test_df$y == 0] == 0)))
cat("=== 六種模型在 Test Data (n = 96) 的表現 (%) ===\n")
print(round(result * 100, 2))

for (i in 1:6) {
  cat("\n[", i, "]", names(pred_list)[i], "混淆矩陣:\n")
  print(table(Predicted = pred_list[[i]], Actual = test_df$y))
}


# ===== 期末報告當天: 用全部 480 筆重新建模, 預測新資料 =====
new_df <- read.csv("testing_data.csv")
new_df[, paste0("E", 1:22)] <- log(new_df[, paste0("E", 1:22)] + 0.0001)

lda_all  <- lda(y ~ ., data = df)
qda_all  <- qda(y ~ ., data = df)
tree_all <- prune.misclass(tree(y ~ ., data = df), best = best_size)
rad_all  <- svm(y ~ ., data = df, kernel = "radial", cost = best_rad$cost, gamma = best_rad$gamma)
poly_all <- svm(y ~ ., data = df, kernel = "polynomial", cost = best_poly$cost, degree = best_poly$degree)

new_pred <- data.frame(
  LDA        = predict(lda_all, new_df)$class,
  QDA        = predict(qda_all, new_df)$class,
  Tree       = predict(tree_all, new_df, type = "class"),
  SVM_radial = predict(rad_all, new_df),
  SVM_poly   = predict(poly_all, new_df),
  HClust     = hc_predict(df, new_df[, paste0("E", 1:22)], best_k))
new_pred
