df <- read.csv("2026SL_projectDATA.csv")
summary(df)

# remove duplicated observation (ID 302 = ID 17)
df <- df[df[, 1] != 302, ]
df <- df[, -1]

# 1 = Taiwan, 0 = non-Taiwan
df$y <- ifelse(df$Country == "Taiwan", 1, 0)
df$Country <- NULL

# log transformation
ele <- paste0("E", 1:22)
df[, ele] <- log(df[, ele] + 0.0001)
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
nrow(df)
mean(test_df$y == 1)

# 10-fold CV folds
K <- 10
set.seed(121)
folds <- sample(rep(1:K, length.out = nrow(train_df)))


# ===== Logistic regression =====
logit_fit <- glm(y ~ ., data = train_df, family = binomial)
summary(logit_fit)

logit_predict <- function(fit, newdata) {
  factor(ifelse(predict(fit, newdata = newdata, type = "response") > 0.5, 1, 0),
         levels = c("0", "1"))
}
pred_logit <- logit_predict(logit_fit, test_df)
table(Predicted = pred_logit, Actual = test_df$y)


# ===== KNN (variables chosen by stepwise AIC) =====
aic_vars <- function(train) {
  full_m <- glm(y ~ ., data = train, family = binomial)
  null_m <- glm(y ~ 1, data = train, family = binomial)
  step_m <- step(null_m, scope = list(lower = null_m, upper = full_m),
                 direction = "both", trace = 0)
  names(coef(step_m))[-1]
}

knn_predict <- function(train, test, k, vars) {
  sd_train <- scale(train[, vars, drop = FALSE])
  sd_test  <- scale(test[, vars, drop = FALSE], center = attr(sd_train, "scaled:center"),
                    scale = attr(sd_train, "scaled:scale"))
  set.seed(121)
  knn(sd_train, sd_test, train$y, k = k)
}

sel_vars <- aic_vars(train_df)
sel_vars

# AIC selection is redone inside each fold
fold_vars <- list()
for (k in 1:K) fold_vars[[k]] <- aic_vars(train_df[folds != k, ])

k_grid <- c(1, 3, 5, 7, 9, 11, 15)
knn_cv <- matrix(0, nrow = K, ncol = length(k_grid))
for (k in 1:K) {
  tr <- train_df[folds != k, ]
  va <- train_df[folds == k, ]
  for (j in 1:length(k_grid)) {
    knn_cv[k, j] <- mean(knn_predict(tr, va, k_grid[j], fold_vars[[k]]) == va$y)
  }
}
plot(k_grid, colMeans(knn_cv), type = "b", xlab = "k", ylab = "CV accuracy")
best_knn_k <- k_grid[which.max(colMeans(knn_cv))]
best_knn_k

pred_knn <- knn_predict(train_df, test_df, best_knn_k, sel_vars)
table(Predicted = pred_knn, Actual = test_df$y)


# ===== LDA =====
lda_fit <- lda(y ~ ., data = train_df)
pred_lda <- predict(lda_fit, test_df)$class
table(Predicted = pred_lda, Actual = test_df$y)


# ===== QDA =====
qda_fit <- qda(y ~ ., data = train_df)
pred_qda <- predict(qda_fit, test_df)$class
table(Predicted = pred_qda, Actual = test_df$y)


# ===== Classification tree =====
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

pred_tree <- predict(prune_fit, test_df, type = "class")
table(Predicted = pred_tree, Actual = test_df$y)


# ===== SVM: hard margin (cost = 1e5) =====
hard_cost <- 1e5
hard_fit <- svm(y ~ ., data = train_df, kernel = "linear", cost = hard_cost, scale = TRUE)
mean(predict(hard_fit, train_df) == train_df$y)
pred_hard <- predict(hard_fit, test_df)
table(Predicted = pred_hard, Actual = test_df$y)


# ===== SVM: soft margin (linear kernel) =====
set.seed(121)
tune_soft <- tune(svm, y ~ ., data = train_df, kernel = "linear", scale = TRUE,
                  ranges = list(cost = c(0.001, 0.01, 0.1, 1, 5, 10, 50, 100)))
summary(tune_soft)
best_cost <- tune_soft$best.parameters$cost
soft_fit <- svm(y ~ ., data = train_df, kernel = "linear", cost = best_cost, scale = TRUE)
mean(predict(soft_fit, train_df) == train_df$y)
pred_soft <- predict(soft_fit, test_df)
table(Predicted = pred_soft, Actual = test_df$y)


# ===== SVM: radial kernel =====
set.seed(121)
tune_rad <- tune(svm, y ~ ., data = train_df, kernel = "radial",
                 ranges = list(cost = c(0.1, 1, 10, 100, 1000), gamma = c(0.01, 0.05, 0.1, 0.5, 1)))
summary(tune_rad)
best_rad <- tune_rad$best.parameters
rad_fit <- svm(y ~ ., data = train_df, kernel = "radial",
               cost = best_rad$cost, gamma = best_rad$gamma)
pred_rad <- predict(rad_fit, test_df)
table(Predicted = pred_rad, Actual = test_df$y)


# ===== SVM: polynomial kernel =====
set.seed(121)
tune_poly <- tune(svm, y ~ ., data = train_df, kernel = "polynomial",
                  ranges = list(cost = c(0.1, 1, 10, 100), degree = c(2, 3)))
summary(tune_poly)
best_poly <- tune_poly$best.parameters
poly_fit <- svm(y ~ ., data = train_df, kernel = "polynomial",
                cost = best_poly$cost, degree = best_poly$degree)
pred_poly <- predict(poly_fit, test_df)
table(Predicted = pred_poly, Actual = test_df$y)


# ===== K-means clustering =====
sd_train <- scale(train_df[, ele])

# elbow plot
set.seed(121)
wss <- rep(0, 8)
for (k in 1:8) wss[k] <- kmeans(sd_train, centers = k, nstart = 25)$tot.withinss
plot(1:8, wss, type = "b", xlab = "Number of clusters (K)", ylab = "Total within-cluster SS")

# K = 2 vs. true origin
set.seed(121)
km2 <- kmeans(sd_train, centers = 2, nstart = 25)
table(Cluster = km2$cluster, Actual = train_df$y)

# project onto PC1 & PC2
pr_out <- prcomp(sd_train)
summary(pr_out)$importance[2, 1:2]
plot(pr_out$x[, 1:2], col = km2$cluster + 1, pch = ifelse(train_df$y == 1, 17, 1),
     main = "K-means (K = 2) on PC1 & PC2")
legend("topright", c("Cluster 1", "Cluster 2", "Non-Taiwan", "Taiwan"),
       col = c(2, 3, 1, 1), pch = c(15, 15, 1, 17))

km_predict <- function(train, test, k) {
  sd_train <- scale(train[, ele])
  sd_test  <- scale(test[, ele], center = attr(sd_train, "scaled:center"),
                    scale = attr(sd_train, "scaled:scale"))
  set.seed(121)
  km_out <- kmeans(sd_train, centers = k, nstart = 25)
  km_label <- tapply(train$y, km_out$cluster, function(v) names(which.max(table(v))))
  test_clusters <- knn(km_out$centers, sd_test, 1:k, k = 1)
  factor(km_label[as.character(test_clusters)], levels = c("0", "1"))
}

km_list <- seq(2, 40, by = 2)
km_cv <- matrix(0, nrow = K, ncol = length(km_list))
for (k in 1:K) {
  tr <- train_df[folds != k, ]
  va <- train_df[folds == k, ]
  for (j in 1:length(km_list)) {
    km_cv[k, j] <- mean(km_predict(tr, va, km_list[j]) == va$y)
  }
}
plot(km_list, colMeans(km_cv), type = "b", xlab = "Number of clusters", ylab = "CV accuracy")
best_km_k <- km_list[which.max(colMeans(km_cv))]
best_km_k

pred_km <- km_predict(train_df, test_df, best_km_k)
table(Predicted = pred_km, Actual = test_df$y)


# ===== Hierarchical clustering =====
hc_out <- hclust(dist(sd_train), method = "average")
plot(hc_out, labels = train_df$y, main = "Average Linkage")

hc_predict <- function(train, test, k) {
  sd_train <- scale(train[, ele])
  sd_test  <- scale(test[, ele], center = attr(sd_train, "scaled:center"),
                    scale = attr(sd_train, "scaled:scale"))
  hc_out <- hclust(dist(sd_train), method = "average")
  hc_clusters <- cutree(hc_out, k)
  hc_label <- tapply(train$y, hc_clusters, function(v) names(which.max(table(v))))
  test_clusters <- knn(sd_train, sd_test, hc_clusters, k = 1)
  factor(hc_label[as.character(test_clusters)], levels = c("0", "1"))
}

hc_list <- seq(2, 40, by = 2)
hc_cv <- matrix(0, nrow = K, ncol = length(hc_list))
for (k in 1:K) {
  tr <- train_df[folds != k, ]
  va <- train_df[folds == k, ]
  for (j in 1:length(hc_list)) {
    hc_cv[k, j] <- mean(hc_predict(tr, va, hc_list[j]) == va$y)
  }
}
plot(hc_list, colMeans(hc_cv), type = "b", xlab = "Number of clusters", ylab = "CV accuracy")
best_hc_k <- hc_list[which.max(colMeans(hc_cv))]
best_hc_k

pred_hc <- hc_predict(train_df, test_df, best_hc_k)
table(Predicted = pred_hc, Actual = test_df$y)


# ===== 10-fold CV: compare all models =====
model_names <- c("Logistic", "KNN", "LDA", "QDA", "Tree", "SVM_hard", "SVM_soft",
                 "SVM_radial", "SVM_poly", "K_means", "HClust")
cv_acc <- matrix(0, nrow = K, ncol = 11)
colnames(cv_acc) <- model_names

for (k in 1:K) {
  tr <- train_df[folds != k, ]
  va <- train_df[folds == k, ]

  fit_logit <- glm(y ~ ., data = tr, family = binomial)
  fit_lda   <- lda(y ~ ., data = tr)
  fit_qda   <- qda(y ~ ., data = tr)
  fit_tree  <- prune.misclass(tree(y ~ ., data = tr), best = best_size)
  fit_hard  <- svm(y ~ ., data = tr, kernel = "linear", cost = hard_cost, scale = TRUE)
  fit_soft  <- svm(y ~ ., data = tr, kernel = "linear", cost = best_cost, scale = TRUE)
  fit_rad   <- svm(y ~ ., data = tr, kernel = "radial", cost = best_rad$cost, gamma = best_rad$gamma)
  fit_poly  <- svm(y ~ ., data = tr, kernel = "polynomial", cost = best_poly$cost, degree = best_poly$degree)

  cv_acc[k, 1]  <- mean(logit_predict(fit_logit, va) == va$y)
  cv_acc[k, 2]  <- mean(knn_predict(tr, va, best_knn_k, fold_vars[[k]]) == va$y)
  cv_acc[k, 3]  <- mean(predict(fit_lda, va)$class == va$y)
  cv_acc[k, 4]  <- mean(predict(fit_qda, va)$class == va$y)
  cv_acc[k, 5]  <- mean(predict(fit_tree, va, type = "class") == va$y)
  cv_acc[k, 6]  <- mean(predict(fit_hard, va) == va$y)
  cv_acc[k, 7]  <- mean(predict(fit_soft, va) == va$y)
  cv_acc[k, 8]  <- mean(predict(fit_rad, va) == va$y)
  cv_acc[k, 9]  <- mean(predict(fit_poly, va) == va$y)
  cv_acc[k, 10] <- mean(km_predict(tr, va, best_km_k) == va$y)
  cv_acc[k, 11] <- mean(hc_predict(tr, va, best_hc_k) == va$y)
}
cat("=== 10-Fold CV 準確率 (%) ===\n")
cv_table <- data.frame(Mean = colMeans(cv_acc), SD = apply(cv_acc, 2, sd))
print(round(cv_table * 100, 2))


# ===== Test data =====
pred_list <- list(Logistic = pred_logit, KNN = pred_knn, LDA = pred_lda, QDA = pred_qda,
                  Tree = pred_tree, SVM_hard = pred_hard, SVM_soft = pred_soft,
                  SVM_radial = pred_rad, SVM_poly = pred_poly, K_means = pred_km, HClust = pred_hc)

result <- sapply(pred_list, function(p) c(
  Accuracy    = mean(p == test_df$y),
  Sensitivity = mean(p[test_df$y == 1] == 1),
  Specificity = mean(p[test_df$y == 0] == 0)))
cat("=== 11 種模型在 Test Data (n =", nrow(test_df), ") 的表現 (%) ===\n")
print(round(t(result) * 100, 2))


# ===== Overall comparison (sorted by CV accuracy) =====
compare <- data.frame(CV = cv_table$Mean, Test = result["Accuracy", ], row.names = model_names)
print(round(compare[order(-compare$CV), ] * 100, 2))


# ===== 期末報告當天: 用全部 479 筆重新建模, 預測新資料 =====
new_df <- read.csv("testing_data.csv")
new_df[, ele] <- log(new_df[, ele] + 0.0001)

logit_all <- glm(y ~ ., data = df, family = binomial)
lda_all   <- lda(y ~ ., data = df)
qda_all   <- qda(y ~ ., data = df)
set.seed(121)
tree_all  <- prune.misclass(tree(y ~ ., data = df), best = best_size)
hard_all  <- svm(y ~ ., data = df, kernel = "linear", cost = hard_cost, scale = TRUE)
soft_all  <- svm(y ~ ., data = df, kernel = "linear", cost = best_cost, scale = TRUE)
rad_all   <- svm(y ~ ., data = df, kernel = "radial", cost = best_rad$cost, gamma = best_rad$gamma)
poly_all  <- svm(y ~ ., data = df, kernel = "polynomial", cost = best_poly$cost, degree = best_poly$degree)

new_pred <- data.frame(
  Logistic   = logit_predict(logit_all, new_df),
  KNN        = knn_predict(df, new_df, best_knn_k, aic_vars(df)),
  LDA        = predict(lda_all, new_df)$class,
  QDA        = predict(qda_all, new_df)$class,
  Tree       = predict(tree_all, new_df, type = "class"),
  SVM_hard   = predict(hard_all, new_df),
  SVM_soft   = predict(soft_all, new_df),
  SVM_radial = predict(rad_all, new_df),
  SVM_poly   = predict(poly_all, new_df),
  K_means    = km_predict(df, new_df, best_km_k),
  HClust     = hc_predict(df, new_df, best_hc_k))
new_pred

# 如果 testing_data.csv 有 Country 欄位, 可以算每個模型的準確率
# new_y <- ifelse(new_df$Country == "Taiwan", 1, 0)
# colMeans(new_pred == new_y)
