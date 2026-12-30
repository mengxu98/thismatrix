test_that("narrow uint32 projections retain duplicates, scale and varint boundaries", {
  x <- matrix(
    0,
    512L,
    17L,
    dimnames = list(paste0("g", 1:512), paste0("c", 1:17))
  )
  x[c(1, 2, 130, 511, 512), 1:16] <- c(2^32 - 1, 128, 4095, 1, 127)
  x[2, 5] <- 0
  dm <- write_disk_matrix(
    x,
    withr::local_tempdir(),
    dtype = "uint32",
    block_cols = 5L,
    overwrite = TRUE
  )
  for (v in list(
    dm,
    normalize_disk_matrix(dm, "RC"),
    normalize_disk_matrix(dm)
  )) {
    ref <- as.matrix(v)
    for (rows in list(c(512, 1, 130, 1, 17), c(2, 130, 511), 20:45)) {
      cols <- c(17, 1, 6, 2, 1, 11, 13)
      sub <- v[rows, cols, drop = FALSE]
      y <- ref[rows, cols, drop = FALSE]
      expect_identical(as.matrix(sub), y)
      expect_equal(Matrix::colSums(sub), colSums(y), tolerance = 1e-14)
      expect_equal(Matrix::rowSums(sub), rowSums(y), tolerance = 1e-14)
      weights <- cbind(seq_along(rows), rev(seq_along(rows)))
      expect_equal(
        Matrix::crossprod(sub, weights),
        crossprod(y, weights),
        tolerance = 1e-14
      )
    }
  }
})

test_that("projected decoding validates discarded rows and values", {
  for (kind in c("index", "value")) {
    path <- withr::local_tempdir()
    x <- matrix(0, 64, 1)
    x[1, 1] <- 2^32 - 1
    dm <- write_disk_matrix(x, path, dtype = "uint32", overwrite = TRUE)
    file <- file.path(path, "data.bin")
    raw <- readBin(file, "raw", 100L)
    raw[if (kind == "index") 1L else 6L] <- as.raw(
      if (kind == "index") 64L else 16L
    )
    writeBin(raw, file)
    v <- dm[63L, , drop = FALSE]
    expect_error(as.matrix(v), "DiskMatrix")
    expect_error(Matrix::colSums(v), "DiskMatrix")
    expect_error(Matrix::crossprod(v, matrix(1)), "DiskMatrix")
  }
})

test_that("column-only uint32 views preserve reordered and repeated statistics", {
  x <- matrix(
    c(2^32 - 1, 1, 0, 0, 0, 0, 7, 0, 9),
    3L,
    dimnames = list(paste0("g", 1:3), paste0("c", 1:3))
  )
  dm <- write_disk_matrix(
    x,
    withr::local_tempdir(),
    dtype = "uint32",
    overwrite = TRUE
  )
  v <- dm[, c(3, 2, 1, 3), drop = FALSE]
  for (z in list(
    v,
    v > 0,
    normalize_disk_matrix(dm)[, c(3, 2, 1, 3), drop = FALSE]
  )) {
    expect_equal(Matrix::colSums(z), colSums(as.matrix(z)), tolerance = 1e-14)
    expect_equal(Matrix::colMeans(z), colMeans(as.matrix(z)), tolerance = 1e-14)
  }
  v@col_idx[1] <- 10L
  expect_error(Matrix::colSums(v), "out of bounds")
})
