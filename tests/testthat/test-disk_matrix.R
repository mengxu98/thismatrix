test_that("DiskMatrix round-trips uint32, float32, float64 and streaming writes", {
  set.seed(101)
  nr <- 80L
  nc <- 250L
  m <- Matrix::rsparsematrix(nr, nc, density = 0.15)
  m_int <- m
  m_int@x <- round(abs(m_int@x) * 20) + 1
  rownames(m_int) <- paste0("G", seq_len(nr))
  colnames(m_int) <- paste0("C", seq_len(nc))

  for (dt in c("uint32", "float32", "float64")) {
    d <- tempfile(paste0("tm_", dt, "_"))
    on.exit(unlink(d, recursive = TRUE, force = TRUE), add = TRUE)
    dm <- write_disk_matrix(
      m_int,
      d,
      dtype = dt,
      block_cols = 64L,
      overwrite = TRUE
    )
    expect_s4_class(dm, "DiskMatrix")
    expect_identical(dim(dm), c(nr, nc))
    expect_identical(rownames(dm), rownames(m_int))
    expect_identical(colnames(dm), colnames(m_int))
    expect_equal(
      as(dm, "dgCMatrix"),
      m_int,
      tolerance = if (dt == "float32") 1e-6 else 0
    )
    expect_equal(
      colSums(dm),
      Matrix::colSums(m_int),
      tolerance = if (dt == "float32") 1e-5 else 1e-12
    )
    expect_equal(
      rowSums(dm),
      Matrix::rowSums(m_int),
      tolerance = if (dt == "float32") 1e-5 else 1e-12
    )
    expect_equal(colSums(dm > 0), Matrix::colSums(m_int > 0))
    expect_equal(rowSums(dm > 0), Matrix::rowSums(m_int > 0))
  }

  d_stream <- tempfile("tm_stream_")
  on.exit(unlink(d_stream, recursive = TRUE, force = TRUE), add = TRUE)
  w <- open_disk_matrix_writer(
    d_stream,
    nrow = nr,
    dtype = "uint32",
    block_cols = 64L,
    overwrite = TRUE
  )
  append_disk_matrix(w, m_int[, 1:100])
  append_disk_matrix(w, m_int[, 101:250])
  dm_s <- finalize_disk_matrix(
    w,
    rownames = rownames(m_int),
    colnames = colnames(m_int)
  )
  expect_equal(as(dm_s, "dgCMatrix"), m_int)

  dm_norm <- normalize_disk_matrix(
    dm_s,
    method = "LogNormalize",
    scale_factor = 10000
  )
  sub_idx_r <- c(1L, 5L, 20L, 79L)
  sub_idx_c <- c(3L, 65L, 128L, 250L)
  sub_disk <- as(dm_norm[sub_idx_r, sub_idx_c], "dgCMatrix")
  cs <- Matrix::colSums(m_int)
  m_norm <- m_int
  m_norm@x <- log1p(m_norm@x * 10000 / rep(cs, diff(m_norm@p)))
  expect_equal(sub_disk, m_norm[sub_idx_r, sub_idx_c], tolerance = 1e-12)
})

test_that("DiskMatrix VST cached and cold scans match exactly and Gram PCA matches", {
  set.seed(202)
  nr <- 60L
  nc <- 180L
  m <- Matrix::rsparsematrix(nr, nc, density = 0.2)
  m@x <- round(abs(m@x) * 15) + 1
  rownames(m) <- paste0("Gene", seq_len(nr))
  colnames(m) <- paste0("Cell", seq_len(nc))

  d <- tempfile("tm_vst_")
  on.exit(unlink(d, recursive = TRUE, force = TRUE), add = TRUE)
  dm <- write_disk_matrix(
    m,
    d,
    dtype = "uint32",
    block_cols = 32L,
    overwrite = TRUE
  )

  p1_cached <- disk_vst_pass1(dm, use_cached_stats = TRUE, cores = 2L)
  p1_cold <- disk_vst_pass1(dm, use_cached_stats = FALSE, cores = 2L)
  expect_equal(p1_cached$mean, p1_cold$mean, tolerance = 1e-14)
  expect_equal(p1_cached$m2, p1_cold$m2, tolerance = 1e-12)

  dm_norm <- normalize_disk_matrix(
    dm,
    method = "LogNormalize",
    scale_factor = 10000
  )
  mom <- disk_vst_pass1(dm_norm, use_cached_stats = FALSE, cores = 2L)
  mu <- as.numeric(mom$mean)
  sd_vec <- sqrt(pmax(as.numeric(mom$m2) / (nc - 1.0), 0.0))
  keep <- which(sd_vec > 0)[1:20]
  dm_sub <- dm_norm[keep, ]
  g <- disk_pca_gram(dm_sub, mu = mu[keep], sd = sd_vec[keep], cores = 2L)

  dense_sub <- as.matrix(dm_sub)
  scaled <- t(scale(t(dense_sub)))
  scaled[scaled > 10] <- 10
  scaled[scaled < -10] <- -10
  expect_equal(g$gram, unname(tcrossprod(scaled)), tolerance = 1e-10)
})

test_that("DiskMatrix integrates seamlessly with SeuratObject Assay5", {
  skip_if_not_installed("SeuratObject")
  set.seed(303)
  m <- Matrix::rsparsematrix(40L, 90L, density = 0.2)
  m@x <- round(abs(m@x) * 10) + 1
  rownames(m) <- paste0("G", seq_len(40L))
  colnames(m) <- paste0("C", seq_len(90L))

  d <- tempfile("tm_seurat_")
  on.exit(unlink(d, recursive = TRUE, force = TRUE), add = TRUE)
  dm <- write_disk_matrix(
    m,
    d,
    dtype = "uint32",
    block_cols = 32L,
    overwrite = TRUE
  )

  obj <- SeuratObject::CreateSeuratObject(
    counts = dm,
    assay = "RNA",
    project = "tm"
  )
  expect_s4_class(obj, "Seurat")
  expect_s4_class(
    SeuratObject::LayerData(obj, assay = "RNA", layer = "counts"),
    "DiskMatrix"
  )
  expect_equal(unname(obj$nCount_RNA), unname(Matrix::colSums(m)))
  expect_equal(unname(obj$nFeature_RNA), unname(Matrix::colSums(m > 0)))
})

test_that("is_disk_matrix and thisutils generics match in-memory matrices on DiskMatrix", {
  set.seed(11)
  m <- Matrix::rsparsematrix(25, 40, density = 0.25)
  m@x <- abs(round(m@x * 5)) + 1
  m <- methods::as(m, "dgCMatrix")
  rownames(m) <- paste0("G", seq_len(25L))
  colnames(m) <- paste0("C", seq_len(40L))

  d <- tempfile("tm_generics_")
  on.exit(unlink(d, recursive = TRUE, force = TRUE), add = TRUE)
  dm <- write_disk_matrix(m, d, dtype = "float64", overwrite = TRUE)

  expect_true(is_disk_matrix(dm))
  expect_false(is_disk_matrix(m))
  expect_identical(thisutils::row_nnz(dm), thisutils::row_nnz(m))
  expect_identical(thisutils::col_nnz(dm), thisutils::col_nnz(m))
  expect_identical(
    thisutils::row_nnz(dm, positive_only = FALSE),
    thisutils::row_nnz(m, positive_only = FALSE)
  )
  expect_identical(
    thisutils::col_nnz(dm, positive_only = FALSE),
    thisutils::col_nnz(m, positive_only = FALSE)
  )

  g <- rep(c("B", "A", "C", "A"), each = 10L)
  expect_equal(
    thisutils::sum_columns_by_group(dm, g),
    as.matrix(thisutils::sum_columns_by_group(m, g)),
    tolerance = 1e-12
  )
  expect_equal(
    thisutils::mean_columns_by_group(dm, g),
    as.matrix(thisutils::mean_columns_by_group(m, g)),
    tolerance = 1e-12
  )
  expect_equal(thisutils::as_dgc_matrix(dm), m, tolerance = 1e-12)
  expect_equal(
    thisutils::as_matrix(dm, return_sparse = TRUE),
    m,
    tolerance = 1e-12
  )

  dm_empty <- dm[, integer(0L), drop = FALSE]
  res_sum_empty <- thisutils::sum_columns_by_group(dm_empty, character(0L))
  res_mean_empty <- thisutils::mean_columns_by_group(dm_empty, character(0L))
  expect_identical(dim(res_sum_empty), c(25L, 0L))
  expect_identical(dim(res_mean_empty), c(25L, 0L))
  expect_identical(rownames(res_sum_empty), rownames(dm))
})
