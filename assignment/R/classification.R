# Classification task: Lucene 2.4
# Run from the root of the repository: Rscript assignment/R/classification.R
library(rpart)          # classification tree
library(rpart.plot)
library(randomForest)
library(e1071)          # Support Vector Machine
library(parallel)
source("assignment/R/common.R")
RNGkind("L'Ecuyer-CMRG"); set.seed(2027)

## 1. Data preparation ------------------------------------------------------
# The first three columns are project, version and class name
lucene <- read.csv("lucene-2.4.csv", check.names = FALSE)[, -(1:3)]
X <- lucene[names(lucene) != "bug"]
y <- factor(ifelse(lucene$bug > 0, "buggy", "clean"), levels = c("clean", "buggy"))
rho <- mean(y == "buggy")

## 2. Performance metrics ----------------------------------------------------
confusion <- function(actual, estimated) c(
  TP = sum(actual == "buggy" & estimated == "buggy"),
  FP = sum(actual == "clean" & estimated == "buggy"),
  FN = sum(actual == "buggy" & estimated == "clean"),
  TN = sum(actual == "clean" & estimated == "clean"))
metrics <- function(m) {
  TP <- m[["TP"]]; FP <- m[["FP"]]; FN <- m[["FN"]]; TN <- m[["TN"]]
  c(Precision = TP / (TP + FP), Recall = TP / (TP + FN),
    F1 = 2 * TP / (2 * TP + FP + FN),
    phi = (TP * TN - FP * FN) / sqrt((TP + FN) * (FP + TN) * (TP + FP) * (FN + TN)))
}
# AUC: probability that a random buggy class has a higher score than a clean one
auc <- function(actual, score) {
  r <- rank(score); P <- sum(actual == "buggy"); N <- sum(actual == "clean")
  (sum(r[actual == "buggy"]) - P * (P + 1) / 2) / (P * N)
}

## 3. Learners ----------------------------------------------------------------
# Every learner has a grid of hyperparameters and a function that is trained on
# (X, y) and returns the scores of new instances; buggy if score > threshold
tree <- list(threshold = 0.5,
  grid = expand.grid(cp = c(0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1),
                     minbucket = c(5, 10, 20)),
  score = function(X, y, new, g) {
    model <- rpart(y ~ ., data.frame(X, y = y), method = "class",
                   control = rpart.control(cp = g$cp, minbucket = g$minbucket, xval = 0))
    predict(model, new)[, "buggy"]
  })
forest <- list(threshold = 0.5,
  grid = expand.grid(mtry = c(2, 4, 7, 10)),
  score = function(X, y, new, g)
    predict(randomForest(X, y, mtry = g$mtry, ntree = 500), new, type = "prob")[, "buggy"])
svmScore <- function(X, y, new, g) {   # signed distance from the decision border
  model <- svm(X, y, kernel = as.character(g$kernel), cost = g$cost, gamma = g$gamma)
  d <- attr(predict(model, new, decision.values = TRUE), "decision.values")
  if (colnames(d) == "buggy/clean") d[, 1] else -d[, 1]
}
svmachine <- list(threshold = 0, score = svmScore,
  grid = rbind(expand.grid(kernel = "linear", cost = 2^seq(-5, 5, 2), gamma = 1),
               expand.grid(kernel = "radial", cost = 2^seq(-3, 7, 2),
                           gamma = 2^seq(-9, -1, 2))))
learners <- list(Tree = tree, "Random Forest" = forest, SVM = svmachine)

# Hyperparameters with the largest mean AUC in an inner 5-fold cross-validation
tune <- function(learner, X, y, k = 5) {
  fold <- stratifiedFolds(y, k)
  a <- sapply(seq_len(nrow(learner$grid)), function(i) mean(sapply(1:k, function(j)
    auc(y[fold == j], learner$score(X[fold != j, ], y[fold != j], X[fold == j, ],
                                    learner$grid[i, , drop = FALSE])))))
  cbind(learner$grid, AUC = a)
}
best <- function(tuned) tuned[which.max(tuned$AUC), ]

## 4. Nested cross-validation: 10 outer folds, repeated 10 times ---------------
K <- 10; repeats <- 10
folds <- replicate(repeats, stratifiedFolds(y, K))
crossValidate <- function(X) {
  jobs <- expand.grid(k = 1:K, r = 1:repeats)
  results <- mclapply(seq_len(nrow(jobs)), function(j) {
    set.seed(j)   # same results with any number of cores
    test <- folds[, jobs$r[j]] == jobs$k[j]
    do.call(rbind, lapply(names(learners), function(name) {
      l <- learners[[name]]
      g <- best(tune(l, X[!test, ], y[!test]))
      data.frame(jobs[j, ], model = name, id = which(test), actual = y[test],
                 score = l$score(X[!test, ], y[!test], X[test, ], g),
                 threshold = l$threshold, setting = paste(sapply(g[names(g) != "AUC"],
                                                          as.character), collapse = " / "))
    }))
  }, mc.cores = cores)
  do.call(rbind, results)
}
# Confusion matrix on the entire dataset for each repetition; AUC for each fold
evaluate <- function(cv) {
  cv$estimated <- ifelse(cv$score > cv$threshold, "buggy", "clean")
  byRepeat <- do.call(rbind, lapply(split(cv, list(cv$r, cv$model)), function(z) {
    m <- confusion(z$actual, z$estimated)
    data.frame(model = z$model[1], r = z$r[1], t(m), t(metrics(m)))
  }))
  byFold <- do.call(rbind, lapply(split(cv, list(cv$k, cv$r, cv$model)), function(z)
    data.frame(model = z$model[1], r = z$r[1], k = z$k[1], AUC = auc(z$actual, z$score),
               t(metrics(confusion(z$actual, z$estimated))))))
  byRepeat$AUC <- aggregate(AUC ~ r + model, byFold, mean)$AUC[
    match(paste(byRepeat$model, byRepeat$r),
          with(aggregate(AUC ~ r + model, byFold, mean), paste(model, r)))]
  columns <- c("Precision", "Recall", "F1", "AUC", "phi", "TP", "FP", "FN", "TN")
  list(byFold = byFold, byRepeat = byRepeat,
       mean = t(sapply(names(learners), function(m) colMeans(byRepeat[byRepeat$model == m, columns]))),
       sd = t(sapply(names(learners), function(m) apply(byRepeat[byRepeat$model == m, columns], 2, sd))))
}

cv <- crossValidate(X)
result <- evaluate(cv)
print(round(result$mean, 3)); print(round(result$sd, 3))
write.csv(cv, "assignment/results/classification_predictions.csv", row.names = FALSE)
write.csv(cbind(result$mean, sd = result$sd), "assignment/results/classification_summary.csv")

# Reference classifiers without any feature
n <- length(y); AP <- sum(y == "buggy"); AN <- n - AP
print(rbind(AllBuggy = metrics(c(TP = AP, FP = AN, FN = 0, TN = 0)),
            Random = metrics(c(TP = rho * AP, FP = rho * AN,
                               FN = (1 - rho) * AP, TN = (1 - rho) * AN))))

# In how many of the 10 repetitions is A better than B?
pairs <- list(c("Random Forest", "Tree"), c("Random Forest", "SVM"), c("SVM", "Tree"))
wins <- function(z, p, metric) sum(z[z$model == p[1], metric] > z[z$model == p[2], metric])
for (p in pairs)
  cat(p[1], "better than", p[2], ":", paste(c("Precision", "Recall", "F1", "AUC", "phi"),
      sapply(c("Precision", "Recall", "F1", "AUC", "phi"), wins, z = result$byRepeat, p = p)),
      "\n")
cat("F1 above the all buggy classifier:", sapply(names(learners), function(m)
  sum(result$byRepeat$F1[result$byRepeat$model == m] > 2 * AP / (n + AP))), "\n")
# Smallest and largest AUC over the repetitions
print(aggregate(AUC ~ model, result$byRepeat, range))

for (m in names(learners)) {
  z <- unique(cv[cv$model == m, c("k", "r", "setting")])
  cat(m, ":\n"); print(head(sort(table(z$setting), decreasing = TRUE), 6))
}

## 5. Robustness: thresholds, and logarithms of the skewed metrics --------------
atRho <- cv[cv$model != "SVM", ]; atRho$threshold <- rho
for (m in c("Tree", "Random Forest")) {
  z <- atRho[atRho$model == m, ]
  cat(m, "threshold = rho:", round(rowMeans(sapply(1:repeats, function(r) with(z[z$r == r, ],
    metrics(confusion(actual, ifelse(score > threshold, "buggy", "clean")))))), 3), "\n")
}
skewed <- setdiff(names(X), c("lcom3", "dam", "mfa", "cam"))
Xlog <- X; Xlog[skewed] <- log(X[skewed] + 1)
print(round(evaluate(crossValidate(Xlog))$mean, 3))

## 6. Models trained on the entire dataset ---------------------------------------
set.seed(2027)
tuned <- lapply(learners, function(l) tune(l, X, y, k = 10))
print(lapply(tuned, best))
g <- best(tuned$Tree)
finalTree <- rpart(y ~ ., data.frame(X, y = y), method = "class",
                   control = rpart.control(cp = g$cp, minbucket = g$minbucket))
print(finalTree)
cat("Leaves:", sum(finalTree$frame$var == "<leaf>"), "\n")
finalForest <- randomForest(X, y, mtry = best(tuned$`Random Forest`)$mtry,
                            ntree = 2000)
print(finalForest)
# Total reduction of Gini's impurity obtained with each metric, as a percentage
importanceRF <- sort(importance(finalForest)[, "MeanDecreaseGini"], decreasing = TRUE)
importanceRF <- 100 * importanceRF / sum(importanceRF)
print(round(importanceRF, 1))
g <- best(tuned$SVM)
finalSVM <- svm(X, y, kernel = as.character(g$kernel), cost = g$cost, gamma = g$gamma)
print(summary(finalSVM))
cat("Training F1: tree", metrics(confusion(y, predict(finalTree, X, type = "class")))["F1"],
    "forest", metrics(confusion(y, predict(finalForest, X)))["F1"],
    "SVM", metrics(confusion(y, predict(finalSVM, X)))["F1"], "\n")

## 7. Figures ------------------------------------------------------------------
openFigure("cls_target", mfrow = c(1, 3), height = 2.8)
barplot(table(factor(pmin(lucene$bug, 8), 0:8, c(0:7, "8+"))), col = blue, border = NA,
        ylim = c(0, 140), xlab = "Number of bugs", ylab = "Java classes", main = "Bug count")
for (v in c("rfc", "loc"))
  boxplot(X[[v]] + 1 ~ y, log = "y", col = c("#c3c2b7", blue), xlab = "", boxwex = 0.5,
          ylab = paste(v, "+ 1 (log scale)"), main = v, outpch = 16, outcex = 0.5)
invisible(dev.off())

openFigure("cls_correlation", width = 6, height = 5)
o <- hclust(as.dist(1 - abs(cor(X, method = "spearman"))))$order
r <- cor(X, method = "spearman")[o, o]
par(mar = c(4, 4, 0.5, 5), xpd = NA)
ramp <- colorRampPalette(c("#dc3c3d", "#efefef", "#1757ac"))(41)
plot.new(); plot.window(c(0.5, 20.5), c(0.5, 20.5), asp = 1, xaxs = "i", yaxs = "i")
i <- as.vector(row(r)); j <- as.vector(col(r))   # row i is drawn at height 21 - i
rect(j - 0.5, 20.5 - i, j + 0.5, 21.5 - i, col = ramp[round(20 * (r + 1)) + 1],
     border = "white", lwd = 0.8)
text(0.2, 20:1, rownames(r), adj = c(1, 0.5), cex = 0.85)
text(1:20, 0.2, colnames(r), adj = c(1, 0.5), srt = 90, cex = 0.85)
z <- seq(5.5, 15.5, length.out = 42)             # colour scale
rect(21.7, z[-42], 22.5, z[-1], col = ramp, border = ramp)
text(22.9, c(5.5, 8, 10.5, 13, 15.5), c("-1", "-0.5", "0", "+0.5", "+1"), adj = c(0, 0.5),
     cex = 0.85)
text(21.7, 16.6, "Spearman", adj = c(0, 0.5), cex = 0.85)
invisible(dev.off())

# ROC curves: vertical average of the curves of the 100 outer test sets
x <- seq(0, 1, 0.01)
rocCurve <- function(actual, score) {
  t <- c(Inf, sort(unique(score), decreasing = TRUE))
  fpr <- sapply(t, function(s) mean(score[actual == "clean"] >= s))
  tpr <- sapply(t, function(s) mean(score[actual == "buggy"] >= s))
  # the tiny shift keeps the order of the points on the vertical segments, so that
  # each curve goes through all its points and its area is the AUC
  approx(fpr - 1e-9 * rev(seq_along(fpr)), tpr, x, rule = 2)$y
}
openFigure("cls_roc", width = 4.6, height = 4.4)
plot(0:1, 0:1, type = "l", lty = 2, col = grey, xlab = "False positive rate, FP/AN",
     ylab = "True positive rate (Recall), TP/AP")
colours <- c(Tree = orange, "Random Forest" = blue, SVM = aqua)
for (m in names(colours)) {
  z <- cv[cv$model == m, ]
  curves <- sapply(split(z, list(z$k, z$r)), function(f) rocCurve(f$actual, f$score))
  average <- rowMeans(curves)
  lines(x, average, col = colours[m], lwd = 2, lty = match(m, names(colours)))
  cat("Area under the average ROC curve,", m, ":",
      round(sum(diff(x) * (average[-1] + average[-101]) / 2), 3), "\n")
}
legend("bottomright", sprintf("%s (AUC %.2f)", names(colours), result$mean[names(colours), "AUC"]),
       col = colours, lwd = 2, lty = 1:3, bty = "n", cex = 0.9)
invisible(dev.off())

# The complete tree has too many leaves to be readable: show its main splits
openFigure("cls_tree", height = 3.6)
rpart.plot(prune(finalTree, cp = 0.03), type = 2, extra = 104, branch.lty = 1,
           shadow.col = 0, box.palette = list("#e1e0d9", "#9dc8f7"), roundint = FALSE)
invisible(dev.off())

openFigure("cls_importance", width = 5.5, height = 3.8)
par(mar = c(4, 5, 1, 1))
barplot(rev(importanceRF), xlim = c(0, 10), horiz = TRUE, col = blue, border = NA, cex.names = 0.8,
        xlab = "Reduction of Gini's impurity (% of the total)")
invisible(dev.off())

openFigure("cls_svm", width = 5.2, height = 3.4)
z <- tuned$SVM[tuned$SVM$kernel == "radial", ]
gammas <- sort(unique(z$gamma)); shades <- c("#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e")
plot(NA, xlim = range(log2(tuned$SVM$cost)), ylim = c(0.7, 0.79), ylab = "Cross-validation AUC",
     xlab = expression(log[2](cost)))
for (i in seq_along(gammas)) with(z[z$gamma == gammas[i], ],
  lines(log2(cost), AUC, type = "o", pch = 16, lwd = 2, col = shades[i]))
with(tuned$SVM[tuned$SVM$kernel == "linear", ],
     lines(log2(cost), AUC, type = "o", pch = 17, lwd = 2, lty = 2, col = orange))
legend("bottomleft", as.expression(c(lapply(log2(gammas), function(e)
         bquote("radial, " * gamma == 2^.(e))), "linear")), lwd = 2, cex = 0.75,
       col = c(shades, orange), pch = c(rep(16, 5), 17), lty = c(rep(1, 5), 2), bty = "n", ncol = 2)
invisible(dev.off())
