test_that("Seurat names and sparse generics agree on filtered disk views", {
  skip_if_not_installed("SeuratObject")
  x <- methods::as(
    matrix(c(1, 0, 2, 3, 0, 2, 1, 0, 0, 0, 0, 0), 4),
    "dgCMatrix"
  )
  dimnames(x) <- list(c("a_b", "c|d", "e", "f"), paste0("c", 1:3))
  d <- write_disk_matrix(x, tempfile())
  create <- function(y) {
    suppressWarnings(SeuratObject::CreateSeuratObject(
      y,
      min.features = 1,
      min.cells = 1
    ))
  }
  s <- create(d)
  expect_true(methods::validObject(s))
  expect_identical(dimnames(s), dimnames(create(x)))
  expect_identical(rownames(d), rownames(x))
  v <- d[4:1, c(2, 1, 2), drop = FALSE]
  m <- x[4:1, c(2, 1, 2), drop = FALSE]
  for (f in list(
    thisutils::col_nnz,
    thisutils::row_nnz,
    thisutils::col_maxs,
    thisutils::row_maxs
  )) {
    expect_equal(f(v), f(m))
  }
  for (f in list(
    thisutils::sum_columns_by_group,
    thisutils::mean_columns_by_group
  )) {
    expect_equal(
      as.matrix(f(v, c("b", "a", "b"))),
      as.matrix(f(m, c("b", "a", "b")))
    )
  }
})

test_that("adding a disk assay preserves counts and detection metadata", {
  skip_if_not_installed("SeuratObject")
  x <- methods::as(
    matrix(
      c(1, 2, 3, 0, 0, 4),
      2L,
      dimnames = list(c("a", "b"), paste0("c", 1:3))
    ),
    "dgCMatrix"
  )
  d <- write_disk_matrix(x, tempfile())
  paired <- SeuratObject::CreateSeuratObject(d)
  paired[["ATAC"]] <- SeuratObject::CreateSeuratObject(d, assay = "ATAC")[[
    "ATAC"
  ]]
  expect_true(methods::validObject(paired))
  expect_s4_class(
    SeuratObject::LayerData(paired, assay = "ATAC", layer = "counts"),
    "DiskMatrix"
  )
  expect_equal(paired$nCount_ATAC, Matrix::colSums(x))
  expect_equal(paired$nFeature_ATAC, Matrix::colSums(x > 0))
})

test_that("floating stores preserve tied count means across writer batches", {
  x <- methods::as(rbind(c(3, 6, 2, 4, 5, 1), c(3, 5, 6, 4, 1, 2)), "dgCMatrix")
  dimnames(x) <- list(c("a", "b"), paste0("c", seq_len(ncol(x))))
  for (type in c("float32", "float64")) {
    w <- open_disk_matrix_writer(
      tempfile(),
      nrow = nrow(x),
      dtype = type,
      block_cols = 2L
    )
    for (j in list(1:3, 4:6)) {
      append_disk_matrix(w, x[, j])
    }
    d <- finalize_disk_matrix(w, rownames = rownames(x), colnames = colnames(x))
    expected <- unname(Matrix::rowSums(x)) / ncol(x)
    for (cached in c(TRUE, FALSE)) {
      observed <- disk_vst_pass1(d, use_cached_stats = cached, cores = 2L)
      expect_true(identical(observed$mean, expected, num.eq = FALSE))
    }
  }
})
