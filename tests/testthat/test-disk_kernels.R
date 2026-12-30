test_that("VST pass1, pass2, and stats are bit-exact across thread counts", {
  set.seed(707)
  nr <- 120L
  nc <- 420L
  m <- Matrix::rsparsematrix(nr, nc, density = 0.14)
  m@x <- round(abs(m@x) * 8) + 1
  m[10, ] <- m[9, ]
  m[12, ] <- m[11, ]
  rownames(m) <- paste0("G", seq_len(nr))
  colnames(m) <- paste0("C", seq_len(nc))

  d <- tempfile("tm_det_")
  on.exit(unlink(d, recursive = TRUE, force = TRUE), add = TRUE)
  dm <- write_disk_matrix(
    m,
    d,
    dtype = "uint32",
    block_cols = 32L,
    overwrite = TRUE,
    cores = 4L
  )
  dm_norm <- normalize_disk_matrix(
    dm,
    method = "LogNormalize",
    scale_factor = 10000,
    cores = 4L
  )

  st1 <- disk_matrix_stats(dm, use_cached_stats = FALSE, cores = 1L)
  st4 <- disk_matrix_stats(dm, use_cached_stats = FALSE, cores = 4L)
  expect_identical(st1$row_sums, st4$row_sums)
  expect_identical(st1$col_sums, st4$col_sums)

  stn1 <- disk_matrix_stats(dm_norm, use_cached_stats = FALSE, cores = 1L)
  stn4 <- disk_matrix_stats(dm_norm, use_cached_stats = FALSE, cores = 4L)
  expect_identical(stn1$row_sums, stn4$row_sums)
  expect_identical(stn1$col_sums, stn4$col_sums)

  p1_1 <- disk_vst_pass1(dm, use_cached_stats = FALSE, cores = 1L)
  p1_4 <- disk_vst_pass1(dm, use_cached_stats = FALSE, cores = 4L)
  expect_identical(p1_1$mean, p1_4$mean)
  expect_identical(p1_1$m2, p1_4$m2)
  expect_identical(p1_1$nnz, p1_4$nnz)

  p1n_1 <- disk_vst_pass1(dm_norm, use_cached_stats = FALSE, cores = 1L)
  p1n_4 <- disk_vst_pass1(dm_norm, use_cached_stats = FALSE, cores = 4L)
  expect_identical(p1n_1$mean, p1n_4$mean)
  expect_identical(p1n_1$m2, p1n_4$m2)
  expect_identical(p1n_1$nnz, p1n_4$nnz)

  sd_v <- sqrt(pmax(p1_1$m2 / (nc - 1), 0))
  p2_1 <- disk_vst_pass2(
    dm,
    mu = p1_1$mean,
    sd = sd_v,
    vmax = sqrt(nc),
    cores = 1L
  )
  p2_4 <- disk_vst_pass2(
    dm,
    mu = p1_1$mean,
    sd = sd_v,
    vmax = sqrt(nc),
    cores = 4L
  )
  expect_identical(p2_1, p2_4)
})

test_that("hybrid sparse-delta and dense Gram PCA match reference across sparsity regimes", {
  set.seed(808)
  for (dens in c(0.05, 0.45)) {
    nr <- 160L
    nc <- 320L
    m <- Matrix::rsparsematrix(nr, nc, density = dens)
    m@x <- round(abs(m@x) * 10) + 1
    rownames(m) <- paste0("G", seq_len(nr))
    colnames(m) <- paste0("C", seq_len(nc))

    d <- tempfile("tm_pca_hyb_")
    on.exit(unlink(d, recursive = TRUE, force = TRUE), add = TRUE)
    dm <- write_disk_matrix(
      m,
      d,
      dtype = "uint32",
      block_cols = 64L,
      overwrite = TRUE,
      cores = 4L
    )
    dm_norm <- normalize_disk_matrix(
      dm,
      method = "LogNormalize",
      scale_factor = 10000,
      cores = 4L
    )
    mom <- disk_vst_pass1(dm_norm, use_cached_stats = FALSE, cores = 4L)
    mu <- as.numeric(mom$mean)
    sd_v <- sqrt(pmax(as.numeric(mom$m2) / (nc - 1), 0))
    keep <- which(sd_v > 0)
    if (length(keep) > 90L) {
      keep <- keep[seq_len(90L)]
    }

    for (sub_rows in list(keep, rev(keep), c(keep[1:10], keep[1:5]))) {
      dm_sub <- dm_norm[sub_rows, ]
      g <- disk_pca_gram(
        dm_sub,
        mu = mu[sub_rows],
        sd = sd_v[sub_rows],
        do_center = TRUE,
        do_scale = TRUE,
        scale_max = 10,
        cores = 4L
      )
      dense_sub <- as.matrix(dm_sub)
      scaled <- (dense_sub - mu[sub_rows]) / sd_v[sub_rows]
      scaled[scaled > 10] <- 10
      expect_equal(g$gram, unname(tcrossprod(scaled)), tolerance = 1e-10)
      expect_equal(g$row_sum, unname(rowSums(scaled)), tolerance = 1e-10)
    }
  }
})

test_that("peak-banded CSC LSI cache matches exact A^T(AQ) across methods and views", {
  set.seed(909)
  nr <- 150L
  nc <- 180L
  m <- Matrix::rsparsematrix(nr, nc, density = 0.18)
  m@x <- round(abs(m@x) * 6) + 1
  m[5, ] <- 0
  m[, 7] <- 0
  rownames(m) <- paste0("P", seq_len(nr))
  colnames(m) <- paste0("C", seq_len(nc))

  d <- tempfile("tm_lsicache_")
  on.exit(unlink(d, recursive = TRUE, force = TRUE), add = TRUE)
  dm <- write_disk_matrix(
    m,
    d,
    dtype = "uint32",
    block_cols = 32L,
    overwrite = TRUE,
    cores = 4L
  )

  col_perm <- c(seq(1L, nc, by = 2L), seq(2L, nc, by = 2L))
  dm_perm <- dm[, col_perm]
  m_perm <- m[, col_perm]

  for (method in 1:4) {
    cs <- as.numeric(Matrix::colSums(m_perm))
    rs <- as.numeric(Matrix::rowSums(m_perm))
    keep <- which(rs > 0)
    rmap <- rep.int(-1L, nr)
    rmap[keep] <- seq_len(length(keep)) - 1L
    idf_raw <- ifelse(rs > 0, nc / rs, 0)
    idf_use <- if (method %in% c(2L, 3L)) {
      ifelse(rs > 0, log1p(idf_raw), 0)
    } else {
      idf_raw
    }

    dense_sub <- as.matrix(m_perm)[keep, , drop = FALSE]
    tf <- sweep(dense_sub, 2, pmax(1, cs), "/")
    tf[, cs == 0] <- 0
    A <- switch(
      method,
      log1p(tf * idf_use[keep] * 10000),
      tf * idf_use[keep],
      log1p(tf * 10000) * idf_use[keep],
      dense_sub * idf_use[keep]
    )
    Qt <- matrix(rnorm(8L * nc), nrow = 8L, ncol = nc)
    ref_Zt <- unname(t(crossprod(A, A %*% t(Qt))))

    for (inp in list(dm_perm, m_perm)) {
      cdir <- tempfile("lsi_csr_test_")
      on.exit(unlink(cdir, recursive = TRUE, force = TRUE), add = TRUE)
      files <- disk_lsi_cache_build(
        inp,
        col_sums = cs,
        idf_full = idf_use,
        row_map = rmap,
        n_kept = length(keep),
        method = method,
        scale_factor = 10000,
        cache_dir = cdir,
        row_nnz_kept = Matrix::rowSums(m_perm > 0)[keep],
        cores = 4L
      )
      Zt1 <- disk_lsi_cache_aat(files, n_cells = nc, qt = Qt, cores = 1L)
      Zt4 <- disk_lsi_cache_aat(files, n_cells = nc, qt = Qt, cores = 4L)
      expect_equal(Zt1, ref_Zt, tolerance = 1e-11)
      expect_equal(Zt4, ref_Zt, tolerance = 1e-11)
    }
  }
})

test_that("Wilcoxon preserves both tails down to the smallest doubles", {
  unit <- .Machine$double.xmin * .Machine$double.eps
  for (n in c(64L, 720L, 740L, 746L)) {
    g <- rep(1:2, each = n)
    m <- rbind(positive = as.numeric(g == 1L), negative = as.numeric(g == 2L))
    colnames(m) <- paste0("c", seq_along(g))
    dm <- write_disk_matrix(methods::as(m, "dgCMatrix"), tempfile())
    for (ref in 0:3) {
      p <- disk_wilcox_markers(dm, g, reference = ref, cores = 1L)
      expect_identical(
        p,
        disk_wilcox_markers(dm, g, reference = ref, cores = 8L)
      )
      expect_true(all(p == p[1, 1]))
      if (n == 64L) {
        expect_equal(p[1, 1] / 1.91669169254207e-29, 1, tolerance = 1e-12)
      } else {
        steps <- switch(
          as.character(n),
          "720" = 1429388781,
          "740" = 3,
          "746" = 0
        )
        expect_identical(p[1, 1] / unit, steps)
      }
    }
  }
})

test_that("subset counts agree with sparse sums across blocks and workers", {
  set.seed(124)
  m <- Matrix::rsparsematrix(137, 789, 0.11)
  m@x <- sample(c(0, 1:50, 127, 128, 65535, 2^32 - 1), length(m@x), TRUE)
  path <- tempfile()
  on.exit(unlink(path, recursive = TRUE), add = TRUE)
  d <- write_disk_matrix(m, path, dtype = "uint32", block_cols = 17L)
  for (rows in list(c(99, 2, 1, 53), 1:45, c(21, 2, 21), 137, 137:1)) {
    for (cols in list(1:789, sample(789, 899, TRUE))) {
      g <- factor(sample(c(1:5, NA), length(cols), TRUE), levels = 1:6)
      keep <- which(!is.na(g))
      design <- Matrix::sparseMatrix(
        i = keep,
        j = as.integer(g[keep]),
        x = 1,
        dims = c(length(cols), 6)
      )
      ref <- as.matrix(m[rows, cols, drop = FALSE] %*% design)
      for (k in c(1L, 8L)) {
        a <- disk_group_reduce(d[rows, cols, drop = FALSE], g, cores = k)
        expect_identical(unname(a$sum), unname(ref))
        expect_identical(unname(a$n_cells), tabulate(g, 6))
      }
    }
  }
})

test_that("sum_columns_by_group and mean_columns_by_group use lean reduce_only path across dtypes and transforms", {
  set.seed(125)
  m_cnt <- Matrix::rsparsematrix(80, 120, 0.18)
  m_cnt@x <- as.numeric(sample(1:25, length(m_cnt@x), TRUE))
  dimnames(m_cnt) <- list(paste0("g", 1:80), paste0("c", 1:120))
  p1 <- tempfile()
  p2 <- tempfile()
  on.exit(unlink(c(p1, p2), recursive = TRUE), add = TRUE)

  dm_u32 <- write_disk_matrix(m_cnt, p1, dtype = "uint32", block_cols = 24L)
  dm_log <- normalize_disk_matrix(
    dm_u32,
    method = "LogNormalize",
    scale_factor = 1e4
  )
  dm_rc <- normalize_disk_matrix(dm_u32, method = "RC", scale_factor = 1e4)
  m_flt <- m_cnt
  m_flt@x <- m_flt@x * 0.4 - 1.2
  dm_f64 <- write_disk_matrix(m_flt, p2, dtype = "float64", block_cols = 24L)
  grps <- sample(c("B", "A", "C"), 120, TRUE)

  views <- list(
    list(dm = dm_u32, g = grps),
    list(dm = dm_u32[seq(1, 80, 2), 1:90, drop = FALSE], g = grps[1:90]),
    list(dm = dm_log, g = grps),
    list(dm = dm_log[5:60, 20:100, drop = FALSE], g = grps[20:100]),
    list(dm = dm_rc, g = grps),
    list(dm = dm_f64, g = grps),
    list(dm = dm_f64[c(4, 1, 12, 4), 1:60, drop = FALSE], g = grps[1:60])
  )
  for (v in views) {
    ref_s <- as.matrix(thisutils::sum_columns_by_group(
      methods::as(v$dm, "dgCMatrix"),
      v$g
    ))
    ref_m <- as.matrix(thisutils::mean_columns_by_group(
      methods::as(v$dm, "dgCMatrix"),
      v$g
    ))
    got_s <- thisutils::sum_columns_by_group(v$dm, v$g)
    got_m <- thisutils::mean_columns_by_group(v$dm, v$g)
    expect_identical(dimnames(got_s), dimnames(ref_s))
    expect_identical(dimnames(got_m), dimnames(ref_m))
    expect_equal(got_s, ref_s, tolerance = 1e-10)
    expect_equal(got_m, ref_m, tolerance = 1e-10)
  }
})
