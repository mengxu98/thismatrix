test_that("ordered blocks restore sparse columns without accessing the source", {
  set.seed(318)
  m <- matrix(sample(c(0, 1, 2, 128, 2^32 - 1), 139 * 39, TRUE), 139)
  m[, 4:8] <- 0
  path <- tempfile()
  tmp <- tempfile()
  dir.create(tmp)
  on.exit(unlink(c(path, tmp), recursive = TRUE))
  dm <- write_disk_matrix(methods::as(m, "dgCMatrix"), path, block_cols = 4L)
  cols <- sort(c(1:39, 3, 4, 17))
  for (x in list(dm, normalize_disk_matrix(dm))) {
    view <- x[139:1, cols, drop = FALSE]
    stage <- disk_ordered_counts(view, tmp, 3L, replay = TRUE)
    for (j in seq_len(length(stage$blocks) - 1L)) {
      part <- seq.int(stage$blocks[j] + 1L, stage$blocks[j + 1L])
      expected <- methods::as(view[, part, drop = FALSE], "dgCMatrix")
      actual <- stage$replay(j)
      expect_true(methods::validObject(actual))
      expect_identical(actual@p, expected@p)
      expect_identical(actual@i, expected@i)
      expect_identical(actual@x, expected@x)
    }
    writeBin(raw(0), file.path(tmp, "0"))
    expect_error(stage$replay(1L), "Invalid temporary count block length")
  }
})
