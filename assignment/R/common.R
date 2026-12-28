# Functions shared by the regression and the classification analysis

# Stratified assignment of instances to k folds: instances are sorted by the
# target (ties in random order) and every block of k consecutive instances is
# spread over the k folds, so all folds have a similar target distribution
stratifiedFolds <- function(y, k) {
  ord <- order(y, runif(length(y)))
  blocks <- ceiling(seq_along(y) / k)
  fold <- integer(length(y))
  fold[ord] <- ave(seq_along(y), blocks, FUN = function(i) sample(k)[seq_along(i)])
  fold
}

# Parallel execution relies on forking, which is not available on Windows
cores <- if (.Platform$OS.type == "windows") 1 else parallel::detectCores()

# Colours and common graphical parameters of the figures
blue <- "#257de0"; aqua <- "#00b894"; orange <- "#f47230"
ink <- "#0b0b0b"; grey <- "#8a8984"; light <- "#e1e0d9"
openFigure <- function(name, width = 7, height = 3.2, ...) {
  pdf(file.path("assignment/figures", paste0(name, ".pdf")), width, height,
      pointsize = 10)
  par(mar = c(4.2, 4.8, 2, 1), mgp = c(3, 0.7, 0), las = 1, bty = "l",
      col.axis = "#52514e", fg = grey, col = ink, cex.main = 1, font.main = 1, ...)
}
