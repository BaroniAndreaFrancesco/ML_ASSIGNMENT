# Regression task: Communities and Crime Unnormalized
# Run from the root of the repository: Rscript assignment/R/regression.R
library(glmnet)     # Ridge regression and LASSO
library(lmtest)     # Breusch-Pagan test
library(parallel)
source("assignment/R/common.R")
RNGkind("L'Ecuyer-CMRG"); set.seed(2027)

## 1. Data preparation ------------------------------------------------------
attributes <- read.csv("CommViolPredUnnormalizedData_attributes.csv")
communities <- read.csv("CommViolPredUnnormalizedData.txt", header = FALSE,
                        na.strings = "?", col.names = attributes$name)
target <- "ViolentCrimesPerPop"
communities <- communities[!is.na(communities[[target]]), ]

police <- attributes$name[attributes$missing == 1872 |
                            attributes$name == "LemasPctOfficDrugUn"]
# Exact differences of two other columns (e.g., upper minus lower quartile)
redundant <- c("OwnOccQrange", "RentQrange")
predictors <- setdiff(attributes$name[attributes$role == "predictive"],
                      c("state", police, redundant))
X <- as.matrix(communities[predictors])
y <- communities[[target]]

# The only missing value is imputed with the median of the training set
imputeMedian <- function(train, new) {
  m <- apply(train, 2, median, na.rm = TRUE)
  for (j in which(colSums(is.na(new)) > 0)) new[is.na(new[, j]), j] <- m[j]
  new
}

## 2. Learners --------------------------------------------------------------
# Every learner is a function (X, y) -> prediction function
fitConstant <- function(X, y) { m <- mean(y); function(new) rep(m, nrow(new)) }
fitOLS <- function(X, y) {
  model <- lm.fit(cbind(1, X), y)
  function(new) drop(cbind(1, new) %*% coef(model))
}
# alpha = 0: Ridge, alpha = 1: LASSO. Features are standardized by glmnet;
# lambda minimizes the MSE of an inner 10-fold cross-validation
# (the grid is proportional to the standard deviation of the target)
lambdaGrid <- function(alpha, y)
  sd(y) * 10^seq(if (alpha == 0) 1 else 0, -4, length.out = 100)
fitGlmnet <- function(alpha, rule = "lambda.min") function(X, y) {
  model <- cv.glmnet(X, y, alpha = alpha, lambda = lambdaGrid(alpha, y),
                     foldid = stratifiedFolds(y, 10))
  function(new) drop(predict(model, new, s = rule))
}
learners <- list(Constant = fitConstant, OLS = fitOLS,
                 Ridge = fitGlmnet(0), LASSO = fitGlmnet(1))

# Variants used to check the robustness of the results
logTarget <- function(fit) function(X, y) {
  f <- fit(X, log(y + 1))
  function(new) pmax(exp(f(new)) - 1, 0)
}
# Remove the instance with the largest Cook's distance, one at a time, while
# it exceeds 4/n and at most 5% of the training instances have been removed
withoutOutliers <- function(fit) function(X, y) {
  limit <- floor(0.95 * length(y))
  while (length(y) > limit) {
    model <- lm.fit(cbind(1, X), y)
    h <- rowSums(qr.Q(model$qr)^2)
    p <- ncol(X) + 1
    s2 <- sum(model$residuals^2) / (length(y) - p)
    cook <- model$residuals^2 * h / (p * s2 * (1 - h)^2)
    if (max(cook) < 4 / length(y)) break
    X <- X[-which.max(cook), ]; y <- y[-which.max(cook)]
  }
  fit(X, y)
}
main <- learners[c("OLS", "Ridge", "LASSO")]
logModels <- lapply(main, logTarget)
cleanModels <- lapply(main, withoutOutliers)
names(logModels) <- paste(names(main), "log")
names(cleanModels) <- paste(names(main), "no outliers")
variants <- c(logModels, cleanModels,
              list("LASSO 1se" = fitGlmnet(1, "lambda.1se")))

## 3. Nested cross-validation: 10 outer folds, repeated 5 times --------------
K <- 10; repeats <- 5
folds <- replicate(repeats, stratifiedFolds(y, K))

crossValidate <- function(learners) {
  jobs <- expand.grid(k = 1:K, r = 1:repeats)
  results <- mclapply(seq_len(nrow(jobs)), function(j) {
    set.seed(j)   # same results with any number of cores
    test <- folds[, jobs$r[j]] == jobs$k[j]
    train <- imputeMedian(X[!test, ], X[!test, ])
    new <- imputeMedian(X[!test, ], X[test, ])
    rows <- lapply(names(learners), function(name) {
      e <- y[test] - learners[[name]](train, y[!test])(new)
      data.frame(jobs[j, ], model = name, RMSE = sqrt(mean(e^2)),
                 MAE = mean(abs(e)),
                 R2 = 1 - sum(e^2) / sum((y[test] - mean(y[!test]))^2))
    })
    do.call(rbind, rows)
  }, mc.cores = cores)
  do.call(rbind, results)
}
cv <- crossValidate(c(learners, variants))
write.csv(cv, "assignment/results/regression_folds.csv", row.names = FALSE)

summarize <- function(models) t(sapply(models, function(m) {
  z <- cv[cv$model == m, ]
  c(RMSE = mean(z$RMSE), RMSE.sd = sd(z$RMSE), MAE = mean(z$MAE),
    MAE.sd = sd(z$MAE), R2 = mean(z$R2), R2.sd = sd(z$R2))
}))
print(round(summarize(unique(cv$model)), 3))
write.csv(summarize(unique(cv$model)), "assignment/results/regression_summary.csv")

pairs <- list(c("OLS", "Ridge"), c("OLS", "LASSO"), c("Ridge", "LASSO"),
              c("Constant", "OLS"))
tests <- do.call(rbind, lapply(c("RMSE", "MAE"), function(metric)
  do.call(rbind, lapply(pairs, function(p) data.frame(metric, A = p[1], B = p[2],
    t(correctedTest(cv[cv$model == p[1], metric] - cv[cv$model == p[2], metric],
                    K)))))))
print(tests, digits = 3)
write.csv(tests, "assignment/results/regression_tests.csv", row.names = FALSE)

## 4. Models trained on the entire dataset ------------------------------------
set.seed(2027)
full <- imputeMedian(X, X)
ols <- lm(y ~ ., data = data.frame(full, y = y))
inner <- stratifiedFolds(y, 10)
ridge <- cv.glmnet(full, y, alpha = 0, lambda = lambdaGrid(0, y),
                   foldid = inner)
lasso <- cv.glmnet(full, y, alpha = 1, lambda = lambdaGrid(1, y),
                   foldid = inner)
trainingR2 <- function(p) 1 - sum((y - p)^2) / sum((y - mean(y))^2)
print(c(OLS = trainingR2(fitted(ols)),
        Ridge = trainingR2(predict(ridge, full, s = "lambda.min")),
        LASSO = trainingR2(predict(lasso, full, s = "lambda.min"))))
print(c(ridge = ridge$lambda.min, lasso = lasso$lambda.min, lasso1se = lasso$lambda.1se))

# Coefficients per standard deviation of each feature, to compare the models
s <- apply(full, 2, function(x) sqrt(mean((x - mean(x))^2)))
std <- data.frame(OLS = coef(ols)[-1],
                  Ridge = as.numeric(coef(ridge, s = "lambda.min"))[-1],
                  LASSO = as.numeric(coef(lasso, s = "lambda.min"))[-1],
                  LASSO1se = as.numeric(coef(lasso, s = "lambda.1se"))[-1]) * s
std$OLS.p <- coef(summary(ols))[-1, 4]
std$VIF <- diag(solve(cor(full)))
std <- std[order(-abs(std$LASSO)), ]
write.csv(std, "assignment/results/regression_coefficients.csv")
print(round(head(std, 15), 3))
print(colSums(std[1:4] != 0)); print(sapply(std[1:4], function(b) sum(abs(b))))
cat("Significant OLS coefficients:", sum(std$OLS.p < 0.05),
    " VIF > 10:", sum(std$VIF > 10), "\n")

# OLS assumptions
print(shapiro.test(residuals(ols))); print(bptest(ols))
print(cor.test(fitted(ols), abs(residuals(ols)), method = "spearman", exact = FALSE))
cook <- cooks.distance(ols)
cat("Cook > 4/n:", sum(cook > 4 / length(y)), " Cook > 1:", sum(cook > 1),
    communities$communityname[cook > 1], "\n")

## 5. Figures -----------------------------------------------------------------
openFigure("reg_target", mfrow = c(1, 2))
hist(y, breaks = 40, col = blue, border = "white", main = "Target variable",
     xlab = "Violent crimes per 100,000 inhabitants", ylab = "Communities")
hist(log(y + 1), breaks = 40, col = blue, border = "white", ylab = "Communities",
     main = "After a logarithmic transformation", xlab = "log(violent crimes + 1)")
invisible(dev.off())

openFigure("reg_scatter", mfrow = c(1, 3))
for (v in c("PctKidsBornNeverMar", "PctKids2Par", "pctWInvInc")) {
  plot(full[, v], y, pch = 16, cex = 0.5, col = adjustcolor(blue, 0.35), xlab = v,
       ylab = "Violent crimes per 100,000",
       main = sprintf("r = %.2f", cor(full[, v], y)))
  abline(lm(y ~ full[, v]), col = ink, lwd = 1.5)
}
invisible(dev.off())

openFigure("reg_diagnostics", height = 5.4, mfrow = c(2, 2))
for (i in 1:4)
  plot(ols, which = i, pch = 16, cex = 0.5, col = adjustcolor(blue, 0.5),
       sub.caption = "", id.n = c(1, 1, 1, 3)[i], labels.id = communities$communityname)
invisible(dev.off())

openFigure("reg_lambda", mfrow = c(1, 2))
for (m in list(list(ridge, "Ridge"), list(lasso, "LASSO"))) {
  z <- m[[1]]; x <- log10(z$lambda)
  plot(x, sqrt(z$cvm), type = "l", lwd = 2, col = blue, ylim = c(350, 480),
       main = m[[2]], xlab = expression(log[10](lambda)), ylab = "Inner CV RMSE")
  abline(v = log10(z$lambda.min), lty = 2, col = ink)
  if (m[[2]] == "LASSO") {
    abline(v = log10(z$lambda.1se), lty = 3, col = ink)
    at <- pretty(x); axis(3, at, z$nzero[sapply(at, function(a) which.min(abs(x - a)))],
                          tick = FALSE, line = -1.2, cex.axis = 0.8)
  }
}
invisible(dev.off())

openFigure("reg_paths", mfrow = c(1, 2))
for (m in list(list(ridge, "Ridge"), list(lasso, "LASSO"))) {
  b <- as.matrix(m[[1]]$glmnet.fit$beta) * s
  top <- rownames(std)[1:3]
  colours <- setNames(c(blue, aqua, orange), top)
  matplot(log10(m[[1]]$lambda), t(b), type = "l", lty = 1, col = "#c3c2b7", main = m[[2]],
          ylim = c(-320, 200), xlab = expression(log[10](lambda)),
          ylab = "Coefficient (per st. dev.)")
  for (v in top) lines(log10(m[[1]]$lambda), b[v, ], col = colours[v], lwd = 2)
  abline(v = log10(m[[1]]$lambda.min), lty = 2, col = ink)
  legend("bottomright", top, col = colours, lwd = 2, bty = "n", cex = 0.75)
}
invisible(dev.off())

openFigure("reg_coefficients", height = 4)
par(mar = c(4, 11, 1, 1))
top <- rev(rownames(std)[1:14])
plot(NA, xlim = range(0, std[top, 1:3]), ylim = c(1, 14), yaxt = "n", ylab = "",
     xlab = "Change in violent crimes per 100,000 for one st. dev. of the feature")
abline(h = 1:14, col = light); abline(v = 0, col = grey)
axis(2, 1:14, top, tick = FALSE, cex.axis = 0.85)
for (i in 1:3) points(std[top, i], 1:14, pch = c(17, 15, 16)[i], cex = 1.2,
                      col = c(orange, aqua, blue)[i])
legend("bottomright", names(std)[1:3], pch = c(17, 15, 16), col = c(orange, aqua, blue),
       bg = "white", box.col = light)
invisible(dev.off())
