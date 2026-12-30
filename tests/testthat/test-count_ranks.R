test_that("integer count ranks preserve thresholds, groups, ties and order", {
  set.seed(78)
  x <- matrix(sample(c(0, 0, 1:5, 15, 16, 42, 2^32 - 1), 840, TRUE), 20)
  x[1, ] <- 0
  x[2, ] <- 16
  dimnames(x) <- list(paste0("g", 1:20), paste0("c", 1:42))
  path <- tempfile()
  on.exit(unlink(path, recursive = TRUE))
  dm <- write_disk_matrix(
    methods::as(x, "dgCMatrix"),
    path,
    block_cols = 9L,
    dtype = "uint32"
  )
  rows <- c(20:14, 1:9)
  cols <- c(42:30, 5:17, 5, 8, 14)
  view <- dm[rows, cols, drop = FALSE]
  groups <- factor(rep(c(1, 2, NA, 1), length.out = length(cols)))
  hist <- disk_count_distribution(view, cores = 3L)
  expect_identical(hist, disk_count_distribution(view, cores = 1L))
  for (i in seq_along(rows)) {
    counts <- table(x[rows[i], cols])
    counts <- counts[names(counts) != "0"]
    k <- seq_len(hist$p[i + 1L] - hist$p[i]) + hist$p[i]
    expect_identical(hist$value[k], as.numeric(names(counts)))
    expect_identical(hist$freq[k], as.numeric(counts))
  }
  for (cut in c(0, 2.5, 15, 16, 2^32)) {
    fun <- function(band) {
      disk_wilcox_values(
        view,
        groups,
        c(1:12, 2L),
        reference = 0L,
        band_rows = band,
        cores = 3L,
        min_expression = cut
      )
    }
    result <- fun(0L)
    expected <- fun(2L)
    expect_identical(result[, 1L], expected[, 1L])
    expect_identical(result[, 2L], expected[, 2L])
    for (j in 1:2) {
      data <- x[rows[c(1:12, 2L)], cols[which(groups == j)], drop = FALSE]
      data[data <= cut] <- 0
      expect_identical(attr(result, "count_stats")[, j], unname(rowSums(data)))
      expect_identical(
        attr(result, "count_stats")[, j + 2L],
        unname(rowSums(data > 0))
      )
    }
  }
})
