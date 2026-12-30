test_that("relocation checks the physical store across renamed lazy views", {
  x <- Matrix::sparseMatrix(
    i = c(1L, 2L, 2L),
    j = c(1L, 1L, 2L),
    x = c(1, 2, 7),
    dimnames = list(c("a", "b"), c("A", "B"))
  )
  d <- write_disk_matrix(x, tempfile())
  v <- normalize_disk_matrix(d)[2:1, c(2, 1, 2), drop = FALSE]
  dimnames(v) <- list(c("u", "v"), letters[1:3])
  ref <- as.matrix(v)
  wrong <- write_disk_matrix(x[, 2:1], tempfile())
  expect_error(relocate_disk_matrix(v, wrong@path), "same DiskMatrix")
  other <- write_disk_matrix(x * 2, tempfile())
  expect_error(relocate_disk_matrix(v, other@path), "same DiskMatrix")
  moved <- tempfile()
  expect_true(file.rename(d@path, moved))
  restored <- relocate_disk_matrix(v, moved)
  expect_identical(as.matrix(restored), ref)
  writeLines(c("B", "A"), file.path(moved, "colnames.txt"))
  expect_error(relocate_disk_matrix(v, moved), "ordered axes")
})

test_that("automatic persistence preserves integer and transformed values", {
  store <- function(x, id) {
    write_disk_matrix(
      Matrix::sparseMatrix(
        i = 1:2,
        j = c(1, 1),
        x = x,
        dimnames = list(c("a", "b"), id)
      ),
      tempfile()
    )
  }
  a <- store(c(2^24 + 1, 2^32 - 1), "c1")
  b <- store(c(0.5, 1.25), "c2")
  z <- merge_disk_matrices(list(a, b), tempfile())
  expect_identical(z@dtype, "float64")
  expect_identical(as.matrix(z), cbind(as.matrix(a), as.matrix(b)))
  v <- normalize_disk_matrix(a)
  expect_identical(as.matrix(write_disk_matrix(v, tempfile())), as.matrix(v))
})

test_that("legacy stores are read without mutation and copies are verified", {
  x <- Matrix::sparseMatrix(i = c(1, 2), j = c(1, 2), x = c(1, 3))
  origin <- write_disk_matrix(x, tempfile())@path
  expect_true(file.remove(file.path(origin, "store.id")))
  d <- open_disk_matrix(origin)
  expect_false(file.exists(file.path(origin, "store.id")))
  copy <- tempfile()
  dir.create(copy)
  expect_true(all(file.copy(list.files(origin, full.names = TRUE), copy)))
  expect_equal(as.matrix(relocate_disk_matrix(d, copy)), as.matrix(x))
  changed <- write_disk_matrix(x * 2, tempfile())
  expect_error(relocate_disk_matrix(d, changed@path), "legacy")
})

test_that("merging stores preserves reordered features and lazy values", {
  x <- Matrix::sparseMatrix(
    i = c(1, 2, 3, 3),
    j = c(1, 2, 3, 4),
    x = c(3, 1, 2, 4),
    dimnames = list(c("g1", "g2", "g3"), letters[1:4])
  )
  a <- normalize_disk_matrix(write_disk_matrix(x[, 1:2], tempfile()))
  y <- x[3:1, 3:4]
  rownames(y)[2] <- "g4"
  b <- normalize_disk_matrix(write_disk_matrix(y, tempfile()))
  for (how in c("union", "intersect")) {
    z <- merge_disk_matrices(
      list(a, b),
      tempfile(),
      align_features = how,
      chunk_cols = 1L
    )
    genes <- match.fun(how)(rownames(a), rownames(b))
    ref <- matrix(0, length(genes), 4, dimnames = list(genes, letters[1:4]))
    for (m in list(a, b)) {
      r <- intersect(genes, rownames(m))
      ref[r, colnames(m)] <- as.matrix(m)[r, , drop = FALSE]
    }
    expect_identical(as.matrix(z), ref)
  }
  expect_error(
    merge_disk_matrices(
      list(a[1, , drop = FALSE], b[1, , drop = FALSE]),
      tempfile(),
      align_features = "intersect"
    ),
    "No features"
  )
})

test_that("mixed disk and memory merges retain double values in later chunks", {
  x <- matrix(
    c(1, 0, pi, 1 / 3),
    2,
    dimnames = list(letters[1:2], LETTERS[1:2])
  )
  a <- write_disk_matrix(
    thisutils::as_dgc_matrix(x),
    tempfile(),
    dtype = "float32"
  )
  colnames(x) <- LETTERS[3:4]
  for (b in list(x, thisutils::as_dgc_matrix(x))) {
    m <- merge_disk_matrices(list(a, b), tempfile(), chunk_cols = 1L)
    expect_identical(m@dtype, "float64")
    expect_identical(as.matrix(m)[, 3:4], x)
  }
})
