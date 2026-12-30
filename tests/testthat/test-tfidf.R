test_that("TFIDF views freeze fitted weights across projections and preserve source counts", {
  set.seed(87)
  x <- Matrix::Matrix(matrix(stats::rpois(97 * 111, 0.7), 97), sparse = TRUE)
  x[1, ] <- 0
  x[, 9] <- 0
  dimnames(x) <- list(paste0("p", 1:97), paste0("c", 1:111))
  path <- tempfile()
  on.exit(unlink(path, recursive = TRUE), add = TRUE)
  d <- write_disk_matrix(x, path, block_cols = 13L)
  before <- list.files(path, recursive = TRUE)
  v <- normalize_disk_matrix(d, "TFIDF", scale_factor = 333)
  ref <- log1p(
    sweep(
      sweep(as.matrix(x), 2, pmax(1, Matrix::colSums(x)), "/"),
      1,
      ncol(x) / pmax(1, Matrix::rowSums(x)),
      "*"
    ) *
      333
  )
  expect_identical(v@path, d@path)
  expect_identical(v@dtype, "float64")
  expect_identical(d@transform, "none")
  expect_identical(list.files(path, recursive = TRUE), before)
  expect_equal(as.matrix(v), ref, tolerance = 1e-12)
  i <- c(39, 1, 17, 4, 39)
  j <- c(79, 3, 9, 79, 34, 52)
  y <- v[i, , drop = FALSE][, j, drop = FALSE]
  z <- ref[i, j, drop = FALSE]
  expect_equal(as.matrix(y), z, tolerance = 1e-12)
  expect_equal(rowSums(y), base::rowSums(z), tolerance = 1e-12)
  expect_equal(colSums(y), base::colSums(z), tolerance = 1e-12)
  expect_equal(as.matrix(d), as.matrix(x), tolerance = 0)
  expect_error(normalize_disk_matrix(v, "TFIDF"), "raw counts")
})
