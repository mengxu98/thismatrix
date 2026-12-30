test_that("packed raw counts restore extreme gaps, repeated cells and full uint32 values", {
  m <- matrix(0, 10, 4096)
  m[1, ] <- 1
  m[2, c(1, 4096)] <- c(1, 2^32 - 1)
  m[3, 4096] <- 256
  m[4, 1:1024] <- rep(2^(0:31), 32)
  m[5, 1:2048] <- 1
  m[6, 1:1024] <- 1
  path <- tempfile()
  tmp <- tempfile()
  dir.create(tmp)
  on.exit(unlink(c(path, tmp), recursive = TRUE))
  dm <- write_disk_matrix(methods::as(m, "dgCMatrix"), path, block_cols = 4096L)
  stage <- disk_ordered_counts(dm, tmp, 2L, replay = TRUE)
  x <- stage$read(1:10)
  expected <- methods::as(t(m), "dgCMatrix")
  expect_identical(x$x, expected@x)
  expect_identical(x$p, expected@p)
  expect_identical(unname(as.matrix(stage$replay(1L))), m)
  writeBin(raw(file.size(file.path(tmp, "0"))), file.path(tmp, "0"))
  expect_error(stage$read(1:10), "packed count")
  expect_error(stage$replay(1L), "packed count")
})
