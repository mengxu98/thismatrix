test_that("Column bounds track stored zeros and projected indices", {
  x <- Matrix::sparseMatrix(
    i = c(1, 4, 7, 1, 6),
    j = c(1, 1, 1, 3, 3),
    x = c(0, 5, 7, 1, 8),
    dims = c(7L, 5L)
  )
  dimnames(x) <- list(paste0("r", 1:7), paste0("c", 1:5))
  d <- write_disk_matrix(x, tempfile(), block_cols = 2L)
  expect_identical(disk_column_sizes(d), diff(x@p))
  for (z in list(d, normalize_disk_matrix(d))) {
    i <- c(3L, 2L, 1L, 1L, 5L)
    expect_identical(disk_column_sizes(z[, i, drop = FALSE]), diff(x@p)[i])
    for (r in list(7:1, c(1, 6), c(1, 1, 1, 1, 6))) {
      v <- z[r, i, drop = FALSE]
      expect_true(all(
        disk_column_sizes(v) >= diff(methods::as(v, "dgCMatrix")@p)
      ))
    }
    expect_identical(disk_column_sizes(z[, integer(), drop = FALSE]), integer())
    expect_identical(
      disk_column_sizes(z[integer(), , drop = FALSE]),
      integer(5)
    )
  }
  d@col_idx <- c(1L, 2L, 3L, 4L, NA_integer_)
  expect_error(disk_column_sizes(d), "out of bounds")
})
