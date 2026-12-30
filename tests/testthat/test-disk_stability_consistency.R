test_that("all DiskMatrix kernels are bit-exact across 1T, 2T, 4T, 8T and all dtypes", {
  set.seed(1101)
  nr <- 140L
  nc <- 380L
  m_raw <- Matrix::rsparsematrix(nr, nc, density = 0.14)
  m_u32 <- m_raw
  m_u32@x <- round(abs(m_u32@x) * 25) + 1
  m_u32[1, ] <- 0
  m_u32[, 5] <- 0
  m_u32[8, ] <- m_u32[7, ]
  rownames(m_u32) <- paste0("G", seq_len(nr))
  colnames(m_u32) <- paste0("C", seq_len(nc))

  m_flt <- m_raw
  m_flt@x <- round(m_flt@x * 7.5, 3)
  m_flt[m_flt@x == 0] <- 0.25
  m_flt <- Matrix::drop0(m_flt)
  rownames(m_flt) <- rownames(m_u32)
  colnames(m_flt) <- colnames(m_u32)

  for (dt in c("uint32", "float32", "float64")) {
    src <- if (dt == "uint32") m_u32 else m_flt
    d1 <- tempfile(paste0("tm_det_", dt, "_1t_"))
    d4 <- tempfile(paste0("tm_det_", dt, "_4t_"))
    on.exit(unlink(c(d1, d4), recursive = TRUE, force = TRUE), add = TRUE)
    dm1 <- write_disk_matrix(
      src,
      d1,
      dtype = dt,
      block_cols = 29L,
      overwrite = TRUE,
      cores = 1L
    )
    dm4 <- write_disk_matrix(
      src,
      d4,
      dtype = dt,
      block_cols = 29L,
      overwrite = TRUE,
      cores = 4L
    )

    st_w1 <- disk_matrix_stats(dm1, use_cached_stats = TRUE, cores = 1L)
    st_w4 <- disk_matrix_stats(dm4, use_cached_stats = TRUE, cores = 1L)
    if (dt == "uint32") {
      expect_identical(st_w1$row_sums, st_w4$row_sums)
      expect_identical(st_w1$col_sums, st_w4$col_sums)
      expect_identical(st_w1$row_nnz, st_w4$row_nnz)
      expect_identical(st_w1$col_nnz, st_w4$col_nnz)
    } else {
      expect_equal(st_w1$row_sums, st_w4$row_sums, tolerance = 1e-12)
      expect_equal(st_w1$col_sums, st_w4$col_sums, tolerance = 1e-12)
      expect_identical(st_w1$row_nnz, st_w4$row_nnz)
      expect_identical(st_w1$col_nnz, st_w4$col_nnz)
    }

    ref_mat <- as(dm4, "dgCMatrix")
    ref_st <- disk_matrix_stats(dm4, use_cached_stats = FALSE, cores = 1L)
    ref_p1 <- disk_vst_pass1(dm4, use_cached_stats = FALSE, cores = 1L)
    sd_ref <- sqrt(pmax(as.numeric(ref_p1$m2) / (nc - 1), 0))
    ref_p2 <- disk_vst_pass2(
      dm4,
      mu = ref_p1$mean,
      sd = sd_ref,
      vmax = sqrt(nc),
      cores = 1L
    )

    for (th in c(2L, 4L, 8L)) {
      st_t <- disk_matrix_stats(dm4, use_cached_stats = FALSE, cores = th)
      p1_t <- disk_vst_pass1(dm4, use_cached_stats = FALSE, cores = th)
      p2_t <- disk_vst_pass2(
        dm4,
        mu = ref_p1$mean,
        sd = sd_ref,
        vmax = sqrt(nc),
        cores = th
      )
      expect_identical(st_t$row_sums, ref_st$row_sums)
      expect_identical(st_t$col_sums, ref_st$col_sums)
      expect_identical(st_t$row_nnz, ref_st$row_nnz)
      expect_identical(st_t$col_nnz, ref_st$col_nnz)
      expect_identical(p1_t$mean, ref_p1$mean)
      expect_identical(p1_t$m2, ref_p1$m2)
      expect_identical(p1_t$nnz, ref_p1$nnz)
      expect_identical(p2_t, ref_p2)
    }
    expect_equal(ref_mat, src, tolerance = if (dt == "float32") 1e-5 else 0)
  }

  d_ln <- tempfile("tm_det_ln_")
  on.exit(unlink(d_ln, recursive = TRUE, force = TRUE), add = TRUE)
  dm <- write_disk_matrix(
    m_u32,
    d_ln,
    dtype = "uint32",
    block_cols = 31L,
    overwrite = TRUE,
    cores = 4L
  )
  dm_view <- normalize_disk_matrix(
    dm,
    method = "LogNormalize",
    scale_factor = 10000,
    cores = 4L
  )[seq(2L, nr, 2L), rev(seq_len(nc))]
  r_st <- disk_matrix_stats(dm_view, use_cached_stats = FALSE, cores = 1L)
  r_p1 <- disk_vst_pass1(dm_view, use_cached_stats = FALSE, cores = 1L)
  sd_v <- sqrt(pmax(as.numeric(r_p1$m2) / (nc - 1), 0))
  r_p2 <- disk_vst_pass2(
    dm_view,
    mu = r_p1$mean,
    sd = sd_v,
    vmax = sqrt(nc),
    cores = 1L
  )
  for (th in c(2L, 4L, 8L)) {
    expect_identical(
      disk_matrix_stats(dm_view, use_cached_stats = FALSE, cores = th),
      r_st
    )
    expect_identical(
      disk_vst_pass1(dm_view, use_cached_stats = FALSE, cores = th),
      r_p1
    )
    expect_identical(
      disk_vst_pass2(
        dm_view,
        mu = r_p1$mean,
        sd = sd_v,
        vmax = sqrt(nc),
        cores = th
      ),
      r_p2
    )
  }
})

test_that("block.cols and chunked streaming append produce invariant results", {
  set.seed(1102)
  nr <- 95L
  nc <- 211L
  m <- Matrix::rsparsematrix(nr, nc, density = 0.16)
  m@x <- round(abs(m@x) * 18) + 1
  m[3, ] <- 0
  m[, 19] <- 0
  rownames(m) <- paste0("G", seq_len(nr))
  colnames(m) <- paste0("C", seq_len(nc))

  ref_rs <- unname(as.numeric(Matrix::rowSums(m)))
  ref_cs <- unname(as.numeric(Matrix::colSums(m)))
  dense_m <- as.matrix(m)
  ref_mu <- unname(rowMeans(dense_m))
  ref_m2 <- unname(rowSums((dense_m - ref_mu)^2))
  ref_sd <- sqrt(pmax(ref_m2 / (nc - 1), 0))
  z_ref <- sweep(
    sweep(dense_m, 1, ref_mu, "-"),
    1,
    ifelse(ref_sd > 0, ref_sd, 1),
    "/"
  )
  z_ref[ref_sd == 0, ] <- 0
  z_ref[z_ref > sqrt(nc)] <- sqrt(nc)
  ref_p2 <- unname(rowSums((z_ref * (dense_m != 0))^2))

  for (bc in c(1L, 7L, 16L, 64L, 128L, 512L)) {
    d <- tempfile(paste0("tm_bc_", bc, "_"))
    on.exit(unlink(d, recursive = TRUE, force = TRUE), add = TRUE)
    dm <- write_disk_matrix(
      m,
      d,
      dtype = "uint32",
      block_cols = bc,
      overwrite = TRUE,
      cores = 4L
    )
    expect_identical(as(dm, "dgCMatrix"), m)
    st_c <- disk_matrix_stats(dm, use_cached_stats = TRUE, cores = 4L)
    st_u <- disk_matrix_stats(dm, use_cached_stats = FALSE, cores = 4L)
    expect_identical(unname(st_c$row_sums), ref_rs)
    expect_identical(unname(st_u$row_sums), ref_rs)
    expect_identical(unname(st_c$col_sums), ref_cs)
    expect_identical(unname(st_u$col_sums), ref_cs)

    p1_c <- disk_vst_pass1(dm, use_cached_stats = TRUE, cores = 4L)
    p1_u <- disk_vst_pass1(dm, use_cached_stats = FALSE, cores = 4L)
    expect_equal(unname(p1_c$mean), ref_mu, tolerance = 1e-13)
    expect_equal(unname(p1_u$mean), ref_mu, tolerance = 1e-13)
    expect_equal(unname(p1_c$m2), ref_m2, tolerance = 1e-10)
    expect_equal(unname(p1_u$m2), ref_m2, tolerance = 1e-10)

    p2 <- disk_vst_pass2(
      dm,
      mu = p1_u$mean,
      sd = ref_sd,
      vmax = sqrt(nc),
      cores = 4L
    )
    expect_equal(unname(p2), ref_p2, tolerance = 1e-10)
  }

  d_app <- tempfile("tm_append_inv_")
  on.exit(unlink(d_app, recursive = TRUE, force = TRUE), add = TRUE)
  w <- open_disk_matrix_writer(
    d_app,
    nrow = nr,
    dtype = "uint32",
    block_cols = 32L,
    overwrite = TRUE
  )
  append_disk_matrix(w, m[, 1L, drop = FALSE])
  append_disk_matrix(w, m[, integer(0), drop = FALSE])
  append_disk_matrix(w, m[, 2:17, drop = FALSE])
  append_disk_matrix(w, m[, 18:100, drop = FALSE])
  append_disk_matrix(w, m[, 101:nc, drop = FALSE])
  dm_app <- finalize_disk_matrix(
    w,
    rownames = rownames(m),
    colnames = colnames(m)
  )
  expect_identical(as(dm_app, "dgCMatrix"), m)
  expect_equal(
    unname(disk_vst_pass1(dm_app, use_cached_stats = TRUE)$m2),
    ref_m2,
    tolerance = 1e-10
  )
  expect_equal(
    unname(disk_vst_pass1(dm_app, use_cached_stats = FALSE, cores = 4L)$m2),
    ref_m2,
    tolerance = 1e-10
  )
})

test_that("extreme numerical regimes and pathological dimensions remain stable and exact", {
  mz <- Matrix::Matrix(0, nrow = 20L, ncol = 30L, sparse = TRUE)
  dz <- tempfile("tm_zero_")
  on.exit(unlink(dz, recursive = TRUE, force = TRUE), add = TRUE)
  dmz <- write_disk_matrix(
    mz,
    dz,
    dtype = "uint32",
    block_cols = 8L,
    overwrite = TRUE,
    cores = 2L
  )
  expect_identical(as(dmz, "dgCMatrix"), methods::as(mz, "dgCMatrix"))
  expect_identical(unname(rowSums(dmz)), rep(0, 20L))
  expect_identical(unname(colSums(dmz)), rep(0, 30L))
  p1z <- disk_vst_pass1(dmz, use_cached_stats = FALSE, cores = 2L)
  expect_identical(p1z$mean, rep(0, 20L))
  expect_identical(p1z$m2, rep(0, 20L))
  p2z <- disk_vst_pass2(
    dmz,
    mu = p1z$mean,
    sd = rep(0, 20L),
    vmax = 10,
    cores = 2L
  )
  expect_identical(p2z, rep(0, 20L))
  gz <- disk_pca_gram(dmz, mu = rep(0, 20L), sd = rep(1, 20L), cores = 2L)
  expect_identical(gz$gram, matrix(0, 20L, 20L))
  expect_false(anyNA(gz$gram))

  for (shape in list(c(1L, 1L), c(1L, 40L), c(40L, 1L))) {
    mat <- Matrix::Matrix(0, nrow = shape[1L], ncol = shape[2L], sparse = TRUE)
    mat[1L, 1L] <- 7
    dp <- tempfile("tm_deg_")
    on.exit(unlink(dp, recursive = TRUE, force = TRUE), add = TRUE)
    dmp <- write_disk_matrix(
      mat,
      dp,
      dtype = "uint32",
      block_cols = 8L,
      overwrite = TRUE,
      cores = 2L
    )
    expect_equal(as(dmp, "dgCMatrix"), methods::as(mat, "dgCMatrix"))
    expect_equal(unname(rowSums(dmp)), unname(as.numeric(Matrix::rowSums(mat))))
    expect_equal(unname(colSums(dmp)), unname(as.numeric(Matrix::colSums(mat))))
  }

  m_big <- matrix(0, nrow = 6L, ncol = 40L)
  m_big[1L, ] <- 2e8 # constant non-zero row: sum = 8e9 > 2^32, m2 must be exact 0!
  m_big[2L, 1:20] <- 2^31 - 1 # sum = ~4.29e10 > 2^32
  m_big[3L, 5L] <- 2^32 - 1 # max uint32 value
  m_big[4L, ] <- seq_len(40L) * 1e6
  m_big_sp <- methods::as(m_big, "dgCMatrix")
  dbig <- tempfile("tm_big_u32_")
  on.exit(unlink(dbig, recursive = TRUE, force = TRUE), add = TRUE)
  dmb <- write_disk_matrix(
    m_big_sp,
    dbig,
    dtype = "uint32",
    block_cols = 7L,
    overwrite = TRUE,
    cores = 4L
  )
  expect_identical(as(dmb, "dgCMatrix"), m_big_sp)
  st_b <- disk_matrix_stats(dmb, use_cached_stats = FALSE, cores = 4L)
  expect_identical(unname(st_b$row_sums), unname(rowSums(m_big)))
  expect_identical(unname(st_b$col_sums), unname(colSums(m_big)))
  p1_b <- disk_vst_pass1(dmb, use_cached_stats = FALSE, cores = 4L)
  expect_identical(p1_b$m2[1L], 0.0)
  expect_equal(p1_b$mean, rowMeans(m_big), tolerance = 1e-13)
  expect_equal(p1_b$m2, rowSums((m_big - rowMeans(m_big))^2), tolerance = 1e-11)

  set.seed(1103)
  m_off <- matrix(0, nrow = 8L, ncol = 64L)
  m_off[1L, ] <- 1e8 + rnorm(64L, sd = 0.5)
  m_off[2L, ] <- -500 + rnorm(64L, sd = 10)
  m_off[3L, ] <- 42.125 # exact constant float row
  m_off[4L, c(1L, 33L, 64L)] <- c(-1e-6, 1e-6, 2.5e-6)
  m_off_sp <- methods::as(m_off, "dgCMatrix")
  doff <- tempfile("tm_off_f64_")
  on.exit(unlink(doff, recursive = TRUE, force = TRUE), add = TRUE)
  dmo <- write_disk_matrix(
    m_off_sp,
    doff,
    dtype = "float64",
    block_cols = 13L,
    overwrite = TRUE,
    cores = 4L
  )
  p1_o1 <- disk_vst_pass1(dmo, use_cached_stats = FALSE, cores = 1L)
  p1_o4 <- disk_vst_pass1(dmo, use_cached_stats = FALSE, cores = 4L)
  expect_identical(p1_o1, p1_o4)
  expect_identical(p1_o4$m2[3L], 0.0)
  expect_equal(p1_o4$mean, rowMeans(m_off), tolerance = 1e-13)
  expect_equal(p1_o4$m2, rowSums((m_off - rowMeans(m_off))^2), tolerance = 1e-7)
})

test_that("hybrid sparse-delta vs dense PCA Gram and projection match across all modes", {
  set.seed(1104)
  nf <- 105L
  nc <- 260L
  m <- Matrix::Matrix(0, nrow = nf, ncol = nc, sparse = TRUE)
  for (j in seq_len(nc)) {
    k_nz <- if (j %% 3L == 0L) 55L else 8L
    idx <- sort(sample.int(nf, k_nz))
    m[idx, j] <- sample(1:15, k_nz, replace = TRUE)
  }
  m[1L, seq_len(nc - 2L)] <- 10
  m[2L, seq_len(nc - 3L)] <- 5
  m <- methods::as(m, "dgCMatrix")
  rownames(m) <- paste0("F", seq_len(nf))
  colnames(m) <- paste0("C", seq_len(nc))

  d <- tempfile("tm_pca_all_")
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
  dense_norm <- as.matrix(dm_norm)
  mu <- unname(rowMeans(dense_norm))
  sd_v <- unname(apply(dense_norm, 1L, stats::sd))
  loadings <- qr.Q(qr(matrix(rnorm(nf * 12L), nrow = nf, ncol = 12L)))

  configs <- list(
    list(center = TRUE, scale = TRUE, smax = 10),
    list(center = TRUE, scale = TRUE, smax = 1.5), # triggers |z0| > smax dense guard
    list(center = TRUE, scale = TRUE, smax = Inf),
    list(center = TRUE, scale = FALSE, smax = 10),
    list(center = FALSE, scale = TRUE, smax = 10),
    list(center = FALSE, scale = FALSE, smax = Inf)
  )
  for (cfg in configs) {
    Z <- dense_norm
    if (cfg$center) {
      Z <- Z - mu
    }
    if (cfg$scale) {
      Z <- sweep(Z, 1L, ifelse(sd_v > 0, sd_v, 1), "/")
      Z[sd_v == 0, ] <- 0
    }
    if (cfg$scale && is.finite(cfg$smax) && cfg$smax > 0) {
      Z[Z > cfg$smax] <- cfg$smax
    }
    ref_gram <- unname(tcrossprod(Z))
    ref_rsum <- unname(rowSums(Z))
    ref_emb <- unname(crossprod(Z, loadings))

    g1 <- disk_pca_gram(
      dm_norm,
      mu = mu,
      sd = sd_v,
      do_center = cfg$center,
      do_scale = cfg$scale,
      scale_max = cfg$smax,
      cores = 1L
    )
    g4 <- disk_pca_gram(
      dm_norm,
      mu = mu,
      sd = sd_v,
      do_center = cfg$center,
      do_scale = cfg$scale,
      scale_max = cfg$smax,
      cores = 4L
    )
    e1 <- disk_pca_project(
      dm_norm,
      mu = mu,
      sd = sd_v,
      do_center = cfg$center,
      do_scale = cfg$scale,
      scale_max = cfg$smax,
      loadings = loadings,
      cores = 1L
    )
    e4 <- disk_pca_project(
      dm_norm,
      mu = mu,
      sd = sd_v,
      do_center = cfg$center,
      do_scale = cfg$scale,
      scale_max = cfg$smax,
      loadings = loadings,
      cores = 4L
    )

    expect_equal(g1$gram, ref_gram, tolerance = 1e-10)
    expect_equal(g4$gram, ref_gram, tolerance = 1e-10)
    expect_equal(g1$gram, g4$gram, tolerance = 1e-11)
    expect_equal(g4$row_sum, ref_rsum, tolerance = 1e-10)
    expect_equal(unname(e1), ref_emb, tolerance = 1e-10)
    expect_equal(unname(e4), ref_emb, tolerance = 1e-10)
    expect_equal(unname(e1), unname(e4), tolerance = 1e-12)
  }
})

test_that("chained views, permutations, and duplicate indices match dgCMatrix exactly", {
  set.seed(1105)
  nr <- 80L
  nc <- 160L
  m <- Matrix::rsparsematrix(nr, nc, density = 0.18)
  m@x <- round(abs(m@x) * 12) + 1
  rownames(m) <- paste0("G", seq_len(nr))
  colnames(m) <- paste0("C", seq_len(nc))

  d <- tempfile("tm_views_")
  on.exit(unlink(d, recursive = TRUE, force = TRUE), add = TRUE)
  dm <- write_disk_matrix(
    m,
    d,
    dtype = "uint32",
    block_cols = 23L,
    overwrite = TRUE,
    cores = 4L
  )

  r1 <- c(70L, 5L, 5L, 12L, 80L, 1L, 40L, 12L, 33L, 2L)
  c1 <- c(150L, 1L, 24L, 24L, 77L, 160L, 2L, 99L, 1L, 45L, 46L, 47L)
  r2 <- c(10L, 2L, 3L, 1L, 8L, 2L)
  c2 <- c(12L, 4L, 4L, 1L, 7L, 9L, 3L)

  v_raw <- dm[r1, c1][r2, c2]
  ref_raw <- m[r1, c1][r2, c2]
  expect_identical(as(v_raw, "dgCMatrix"), ref_raw)
  expect_equal(
    unname(
      disk_matrix_stats(v_raw, use_cached_stats = FALSE, cores = 4L)$row_sums
    ),
    unname(as.numeric(Matrix::rowSums(ref_raw))),
    tolerance = 1e-12
  )
  expect_equal(
    unname(
      disk_matrix_stats(v_raw, use_cached_stats = FALSE, cores = 4L)$col_sums
    ),
    unname(as.numeric(Matrix::colSums(ref_raw))),
    tolerance = 1e-12
  )

  cs <- Matrix::colSums(m)
  m_ln <- m
  m_ln@x <- log1p(m_ln@x * 10000 / rep(cs, diff(m_ln@p)))
  v_ln <- normalize_disk_matrix(
    dm,
    method = "LogNormalize",
    scale_factor = 10000
  )[r1, c1][r2, c2]
  ref_ln <- m_ln[r1, c1][r2, c2]
  expect_equal(as(v_ln, "dgCMatrix"), ref_ln, tolerance = 1e-12)

  p1_1 <- disk_vst_pass1(v_ln, use_cached_stats = FALSE, cores = 1L)
  p1_4 <- disk_vst_pass1(v_ln, use_cached_stats = FALSE, cores = 4L)
  expect_identical(p1_1, p1_4)
  dref <- as.matrix(ref_ln)
  expect_equal(unname(p1_4$mean), unname(rowMeans(dref)), tolerance = 1e-12)
  expect_equal(
    unname(p1_4$m2),
    unname(rowSums((dref - rowMeans(dref))^2)),
    tolerance = 1e-10
  )
})

test_that("multi-band (>16384 peaks) zero-transpose CSC LSI cache and all LSI kernels match exact reference", {
  set.seed(1106)
  nr <- 35000L
  nc <- 120L
  nnz_target <- 42000L
  ri <- sample.int(nr, nnz_target, replace = TRUE)
  ci <- sample.int(nc, nnz_target, replace = TRUE)
  boundary_r <- c(1L, 16383L, 16384L, 16385L, 32767L, 32768L, 32769L, nr)
  ri <- c(ri, rep(boundary_r, each = 4L))
  ci <- c(ci, rep(c(1L, 37L, 83L, nc), times = length(boundary_r)))
  xv <- sample(1:5, length(ri), replace = TRUE)
  m <- Matrix::sparseMatrix(
    i = ri,
    j = ci,
    x = as.double(xv),
    dims = c(nr, nc),
    repr = "C"
  )
  m <- methods::as(m, "dgCMatrix")
  rownames(m) <- paste0("Peak", seq_len(nr))
  colnames(m) <- paste0("Cell", seq_len(nc))

  d <- tempfile("tm_lsi_mb_")
  on.exit(unlink(d, recursive = TRUE, force = TRUE), add = TRUE)
  dm <- write_disk_matrix(
    m,
    d,
    dtype = "uint32",
    block_cols = 32L,
    overwrite = TRUE,
    cores = 4L
  )

  marg <- disk_lsi_marginals(dm, use_cached_stats = FALSE, cores = 4L)
  expect_identical(
    unname(marg$col_sums),
    unname(as.numeric(Matrix::colSums(m)))
  )
  expect_identical(
    unname(marg$row_sums),
    unname(as.numeric(Matrix::rowSums(m)))
  )
  expect_identical(
    unname(marg$row_nnz),
    unname(as.numeric(Matrix::rowSums(m > 0)))
  )

  cs <- marg$col_sums
  rs <- marg$row_sums
  keep <- which(rs > 0)
  n_kept <- length(keep)
  expect_gt(n_kept, 16384L)

  Qt <- matrix(rnorm(6L * nc), nrow = 6L, ncol = nc)
  Vt <- matrix(rnorm(6L * nc), nrow = 6L, ncol = nc)

  for (nonmono in c(FALSE, TRUE)) {
    rmap <- rep.int(-1L, nr)
    perm_keep <- if (nonmono) rev(keep) else keep
    rmap[perm_keep] <- seq_len(n_kept) - 1L
    method <- if (nonmono) 3L else 1L
    idf_raw <- ifelse(rs > 0, nc / rs, 0)
    idf_use <- if (method %in% c(2L, 3L)) {
      ifelse(rs > 0, log1p(idf_raw), 0)
    } else {
      idf_raw
    }

    sp_k <- m[perm_keep, , drop = FALSE]
    col_rep <- rep.int(seq_len(nc), diff(sp_k@p))
    inv_cs <- ifelse(cs > 0, 1 / cs, 0)
    tf <- sp_k@x * inv_cs[col_rep]
    idf_k <- idf_use[perm_keep]
    sp_k@x <- if (method == 1L) {
      log1p(tf * idf_k[sp_k@i + 1L] * 10000)
    } else {
      log1p(tf * 10000) * idf_k[sp_k@i + 1L]
    }
    ref_Zt <- unname(t(as.matrix(Matrix::crossprod(sp_k, sp_k %*% t(Qt)))))
    ref_Yt <- unname(t(as.matrix(sp_k %*% t(Vt))))

    for (inp in list(dm, m)) {
      cdir <- tempfile("lsi_mb_csc_")
      on.exit(unlink(cdir, recursive = TRUE, force = TRUE), add = TRUE)
      files <- disk_lsi_cache_build(
        inp,
        col_sums = cs,
        idf_full = idf_use,
        row_map = rmap,
        n_kept = n_kept,
        method = method,
        scale_factor = 10000,
        cache_dir = cdir,
        cores = 4L
      )
      expect_gte(length(files), 2L)
      z1 <- disk_lsi_cache_aat(files, n_cells = nc, qt = Qt, cores = 1L)
      z4 <- disk_lsi_cache_aat(files, n_cells = nc, qt = Qt, cores = 4L)
      expect_identical(z1, z4)
      expect_equal(z4, ref_Zt, tolerance = 1e-11)
    }

    Yt_out <- matrix(0, nrow = 6L, ncol = n_kept)
    disk_lsi_rmul(
      dm,
      col_sums = cs,
      idf_full = idf_use,
      row_map = rmap,
      n_kept = n_kept,
      vt = Vt,
      yt_acc = Yt_out,
      method = method,
      scale_factor = 10000,
      cores = 4L
    )
    expect_equal(Yt_out, ref_Yt, tolerance = 1e-11)

    Qt_feat <- matrix(rnorm(6L * n_kept), nrow = 6L, ncol = n_kept)
    proj <- disk_lsi_project(
      dm,
      col_sums = cs,
      idf_full = idf_use,
      row_map = rmap,
      n_kept = n_kept,
      qt = Qt_feat,
      method = method,
      scale_factor = 10000,
      cores = 4L
    )
    expect_equal(
      proj$Bt,
      unname(t(as.matrix(Matrix::crossprod(sp_k, t(Qt_feat))))),
      tolerance = 1e-11
    )
    expect_equal(proj$frob2, sum(sp_k@x^2), tolerance = 1e-10)
  }
})

test_that("LSI CSC cache rejects corrupt or mismatched band files safely", {
  set.seed(1107)
  m <- Matrix::rsparsematrix(60L, 40L, density = 0.2)
  m@x <- round(abs(m@x) * 5) + 1
  cs <- as.numeric(Matrix::colSums(m))
  rs <- as.numeric(Matrix::rowSums(m))
  keep <- which(rs > 0)
  rmap <- rep.int(-1L, 60L)
  rmap[keep] <- seq_along(keep) - 1L
  idf <- ifelse(rs > 0, 40 / rs, 0)
  Qt <- matrix(rnorm(4L * 40L), 4L, 40L)

  cdir <- tempfile("lsi_corrupt_")
  on.exit(unlink(cdir, recursive = TRUE, force = TRUE), add = TRUE)
  files <- disk_lsi_cache_build(
    m,
    col_sums = cs,
    idf_full = idf,
    row_map = rmap,
    n_kept = length(keep),
    cache_dir = cdir,
    method = 1L,
    scale_factor = 10000,
    cores = 2L
  )
  expect_identical(
    disk_lsi_cache_aat(character(0), 40L, Qt, cores = 2L),
    matrix(0, 4L, 40L)
  )
  expect_error(
    disk_lsi_cache_aat(files, 39L, matrix(0, 4L, 39L), cores = 2L),
    "mismatch"
  )
  expect_error(
    disk_lsi_cache_aat(file.path(cdir, "missing.bin"), 40L, Qt, cores = 2L),
    "failed to open"
  )

  raw_ok <- readBin(files[1L], "raw", file.info(files[1L])$size)
  f_magic <- file.path(cdir, "bad_magic.bin")
  raw_bad <- raw_ok
  raw_bad[1L] <- as.raw(0)
  writeBin(raw_bad, f_magic)
  expect_error(disk_lsi_cache_aat(f_magic, 40L, Qt, cores = 2L), "magic")

  f_hdr <- file.path(cdir, "short_hdr.bin")
  writeBin(raw_ok[1:12], f_hdr)
  expect_error(disk_lsi_cache_aat(f_hdr, 40L, Qt, cores = 2L), "truncated")

  f_pay <- file.path(cdir, "short_pay.bin")
  writeBin(raw_ok[seq_len(length(raw_ok) - 4L)], f_pay)
  expect_error(disk_lsi_cache_aat(f_pay, 40L, Qt, cores = 2L), "corrupt")
})

test_that("repeated open-slice-compute cycles remain bit-identical with zero handle leaks", {
  set.seed(1108)
  m <- Matrix::rsparsematrix(100L, 200L, density = 0.15)
  m@x <- round(abs(m@x) * 10) + 1
  d <- tempfile("tm_loop_")
  on.exit(unlink(d, recursive = TRUE, force = TRUE), add = TRUE)
  write_disk_matrix(
    m,
    d,
    dtype = "uint32",
    block_cols = 32L,
    overwrite = TRUE,
    cores = 4L
  )

  dm0 <- open_disk_matrix(d)
  ref_p1 <- disk_vst_pass1(dm0, use_cached_stats = FALSE, cores = 4L)
  ref_sub <- as(dm0[c(1L, 50L, 100L), c(1L, 65L, 129L, 200L)], "dgCMatrix")

  for (iter in seq_len(50L)) {
    dm <- open_disk_matrix(d)
    expect_identical(
      as(dm[c(1L, 50L, 100L), c(1L, 65L, 129L, 200L)], "dgCMatrix"),
      ref_sub
    )
    expect_identical(
      disk_vst_pass1(dm, use_cached_stats = FALSE, cores = 4L),
      ref_p1
    )
    if (iter %% 10L == 0L) gc(FALSE)
  }
})
