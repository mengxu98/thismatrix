test_that("Projected physical blocks retain the correct CSC offsets", {
  x <- methods::as(
    Matrix::Matrix(matrix(c(0, 1:6, 0, 0, 5, 0, 3), 6, 12), sparse = TRUE),
    "dgCMatrix"
  )
  dimnames(x) <- list(paste0("r", 1:6), paste0("c", 1:12))
  x[1, ] <- 0
  path <- tempfile()
  on.exit(unlink(path, recursive = TRUE))
  dm <- write_disk_matrix(x, path, block_cols = 5L)
  expect_identical(
    disk_info_impl(path, blocks_only = TRUE)$block_ends,
    c(5L, 10L, 12L)
  )
  for (rows in list(2:6, 1:3, 3:6, c(6L, 4L, 1L))) {
    for (cols in list(1:5, 6:10, 11:12, 5:1, c(1:4, 4L))) {
      y <- methods::as(dm[rows, cols, drop = FALSE], "dgCMatrix")
      expect_true(methods::validObject(y))
      expect_identical(as.matrix(y), as.matrix(x[rows, cols, drop = FALSE]))
    }
  }
})

test_that("transformed CSC decoding preserves repeated columns and compacts zeros", {
  x <- Matrix::sparseMatrix(
    i = c(1, 2, 3, 1, 4),
    j = c(1, 1, 2, 4, 5),
    x = c(0, 3, 2, 5, 7),
    dims = c(4, 6),
    dimnames = list(letters[1:4], LETTERS[1:6])
  )
  d <- write_disk_matrix(x, tempfile(), block_cols = 2L)
  for (v in list(
    d > 0,
    normalize_disk_matrix(d),
    normalize_disk_matrix(d, "RC"),
    normalize_disk_matrix(d, "TFIDF")
  )) {
    for (j in list(c(5L, 3L, 1L, 4L, 1L, 6L), c(3L, 6L))) {
      y <- v[, j, drop = FALSE]
      out <- methods::as(y, "dgCMatrix")
      expect_true(methods::validObject(out))
      expect_identical(as.matrix(out), as.matrix(y) * 1)
      expect_false(any(out@x == 0))
      decode <- function(n) {
        disk_slice_dgc_impl(
          y@path,
          y@row_idx,
          y@col_idx,
          disk_transform_code(y),
          y@col_scale,
          n
        )
      }
      expect_identical(decode(1L), decode(8L))
    }
  }
})
