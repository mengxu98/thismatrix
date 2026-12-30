test_that("rowMeans, colMeans, row_vars, col_vars, head, tail, and show match dense reference", {
  set.seed(101)
  nr <- 45L
  nc <- 60L
  x <- Matrix::rsparsematrix(nr, nc, density = 0.25)
  x@x <- round(abs(x@x) * 8) + 1
  x <- methods::as(x, "dgCMatrix")
  rownames(x) <- paste0("G", seq_len(nr))
  colnames(x) <- paste0("C", seq_len(nc))

  d <- tempfile("dm_ergo_")
  on.exit(unlink(d, recursive = TRUE), add = TRUE)
  dm <- write_disk_matrix(
    x,
    d,
    dtype = "uint32",
    block_cols = 16L,
    overwrite = TRUE
  )

  xd <- as.matrix(x)
  expect_equal(rowMeans(dm), rowMeans(xd), tolerance = 1e-12)
  expect_equal(colMeans(dm), colMeans(xd), tolerance = 1e-12)
  expect_equal(
    row_vars(dm, cores = 2L),
    apply(xd, 1L, stats::var),
    tolerance = 1e-11
  )
  expect_equal(
    col_vars(dm, chunk_cols = 17L, cores = 2L),
    apply(xd, 2L, stats::var),
    tolerance = 1e-11
  )

  dm_norm <- normalize_disk_matrix(
    dm,
    method = "LogNormalize",
    scale_factor = 1e4
  )
  xd_norm <- as.matrix(dm_norm)
  expect_equal(rowMeans(dm_norm), rowMeans(xd_norm), tolerance = 1e-12)
  expect_equal(colMeans(dm_norm), colMeans(xd_norm), tolerance = 1e-12)
  expect_equal(
    row_vars(dm_norm, cores = 2L),
    apply(xd_norm, 1L, stats::var),
    tolerance = 1e-11
  )
  expect_equal(
    col_vars(dm_norm, chunk_cols = 13L, cores = 2L),
    apply(xd_norm, 2L, stats::var),
    tolerance = 1e-11
  )

  expect_equal(as.matrix(utils::head(dm, 5L)), utils::head(xd, 5L))
  expect_equal(as.matrix(utils::tail(dm, 4L)), utils::tail(xd, 4L))
  expect_equal(dim(utils::head(dm, 0L)), c(0L, nc))
  expect_equal(dim(utils::tail(dm, -40L)), c(5L, nc))

  out_txt <- paste(utils::capture.output(methods::show(dm)), collapse = "\n")
  expect_true(grepl("KiB|MiB|GiB", out_txt))
  expect_true(grepl("45 x 60", out_txt))
})

test_that("streaming SpMM (%*%, crossprod, tcrossprod) matches dense reference and is thread-deterministic", {
  set.seed(202)
  nr <- 80L
  nc <- 135L
  x <- Matrix::rsparsematrix(nr, nc, density = 0.2)
  x@x <- round(abs(x@x) * 10) + 1
  x <- methods::as(x, "dgCMatrix")
  rownames(x) <- paste0("Gene", seq_len(nr))
  colnames(x) <- paste0("Cell", seq_len(nc))

  d <- tempfile("dm_spmm_")
  on.exit(unlink(d, recursive = TRUE), add = TRUE)
  dm <- write_disk_matrix(
    x,
    d,
    dtype = "uint32",
    block_cols = 16L,
    overwrite = TRUE
  )
  dm_norm <- normalize_disk_matrix(
    dm,
    method = "LogNormalize",
    scale_factor = 1e4
  )

  B_right <- matrix(stats::rnorm(nc * 7L), nrow = nc, ncol = 7L)
  colnames(B_right) <- paste0("K", seq_len(7L))
  v_right <- stats::rnorm(nc)

  B_left <- matrix(stats::rnorm(nr * 5L), nrow = nr, ncol = 5L)
  colnames(B_left) <- paste0("PC", seq_len(5L))
  v_left <- stats::rnorm(nr)

  B_tcross <- matrix(stats::rnorm(4L * nc), nrow = 4L, ncol = nc)
  rownames(B_tcross) <- paste0("R", seq_len(4L))

  for (obj in list(dm, dm_norm)) {
    xd <- as.matrix(obj)
    expect_equal(obj %*% B_right, xd %*% B_right, tolerance = 1e-10)
    expect_equal(obj %*% v_right, xd %*% v_right, tolerance = 1e-10)
    expect_equal(
      Matrix::crossprod(obj, B_left),
      crossprod(xd, B_left),
      tolerance = 1e-10
    )
    expect_equal(
      Matrix::crossprod(obj, v_left),
      crossprod(xd, v_left),
      tolerance = 1e-10
    )
    expect_equal(
      Matrix::tcrossprod(B_tcross, obj),
      tcrossprod(B_tcross, xd),
      tolerance = 1e-10
    )
  }

  r_sub <- c(10L, 2L, 10L, 45L, 77L, 1L)
  c_sub <- c(100L, 5L, 33L, 100L, 120L, 18L, 1L, 64L)
  dm_sub <- dm_norm[r_sub, c_sub]
  xd_sub <- as.matrix(dm_sub)
  B_r2 <- matrix(
    stats::rnorm(length(c_sub) * 3L),
    nrow = length(c_sub),
    ncol = 3L
  )
  B_l2 <- matrix(
    stats::rnorm(length(r_sub) * 3L),
    nrow = length(r_sub),
    ncol = 3L
  )
  expect_equal(dm_sub %*% B_r2, xd_sub %*% B_r2, tolerance = 1e-10)
  expect_equal(
    Matrix::crossprod(dm_sub, B_l2),
    crossprod(xd_sub, B_l2),
    tolerance = 1e-10
  )

  old_opt <- options(mc.cores = 1L)
  r1 <- dm_norm %*% B_right
  l1 <- Matrix::crossprod(dm_norm, B_left)
  options(mc.cores = 4L)
  r4 <- dm_norm %*% B_right
  l4 <- Matrix::crossprod(dm_norm, B_left)
  options(old_opt)
  expect_identical(r1, r4)
  expect_identical(l1, l4)
})

test_that("disk_group_stats matches exact per-group sum, mean, nnz, expm1, and m2 across threads", {
  set.seed(303)
  nr <- 60L
  nc <- 180L
  x <- Matrix::rsparsematrix(nr, nc, density = 0.22)
  x@x <- round(abs(x@x) * 6) + 1
  x <- methods::as(x, "dgCMatrix")
  rownames(x) <- paste0("G", seq_len(nr))
  colnames(x) <- paste0("C", seq_len(nc))

  d <- tempfile("dm_gstats_")
  on.exit(unlink(d, recursive = TRUE), add = TRUE)
  dm <- write_disk_matrix(
    x,
    d,
    dtype = "uint32",
    block_cols = 16L,
    overwrite = TRUE
  )
  dm_norm <- normalize_disk_matrix(
    dm,
    method = "LogNormalize",
    scale_factor = 1e4
  )

  grp <- factor(
    sample(
      c("T", "B", "Mono", NA_character_),
      nc,
      replace = TRUE,
      prob = c(0.4, 0.3, 0.2, 0.1)
    ),
    levels = c("T", "B", "Mono", "Empty")
  )

  gs1 <- disk_group_stats(
    dm_norm,
    grp,
    compute_expm1 = TRUE,
    compute_m2 = TRUE,
    cores = 1L
  )
  gs4 <- disk_group_stats(
    dm_norm,
    grp,
    compute_expm1 = TRUE,
    compute_m2 = TRUE,
    cores = 4L
  )
  expect_identical(gs1$sum, gs4$sum)
  expect_identical(gs1$mean, gs4$mean)
  expect_identical(gs1$nnz, gs4$nnz)
  expect_identical(gs1$sum_expm1, gs4$sum_expm1)
  expect_identical(gs1$m2, gs4$m2)

  xd <- as.matrix(dm_norm)
  for (lv in levels(grp)) {
    idx <- which(grp == lv)
    expect_equal(unname(gs1$n_cells[[lv]]), length(idx))
    if (length(idx) == 0L) {
      expect_equal(unname(gs1$sum[, lv]), rep(0, nr))
      expect_equal(unname(gs1$mean[, lv]), rep(0, nr))
      expect_equal(unname(gs1$nnz[, lv]), rep(0L, nr))
      expect_equal(unname(gs1$sum_expm1[, lv]), rep(0, nr))
      expect_equal(unname(gs1$m2[, lv]), rep(0, nr))
    } else {
      sub <- xd[, idx, drop = FALSE]
      ref_sum <- rowSums(sub)
      ref_mean <- ref_sum / length(idx)
      ref_nnz <- rowSums(sub != 0)
      ref_expm1 <- rowSums(expm1(sub))
      ref_m2 <- rowSums((sub - ref_mean)^2)
      expect_equal(unname(gs1$sum[, lv]), unname(ref_sum), tolerance = 1e-11)
      expect_equal(unname(gs1$mean[, lv]), unname(ref_mean), tolerance = 1e-11)
      expect_equal(unname(gs1$nnz[, lv]), as.integer(ref_nnz))
      expect_equal(
        unname(gs1$sum_expm1[, lv]),
        unname(ref_expm1),
        tolerance = 1e-10
      )
      expect_equal(unname(gs1$m2[, lv]), unname(ref_m2), tolerance = 1e-10)
    }
  }

  sub_rows <- c(5L, 12L, 5L, 50L)
  sub_cols <- seq.int(1L, nc, by = 2L)
  gs_sub <- disk_group_stats(
    dm[sub_rows, sub_cols],
    grp[sub_cols],
    compute_m2 = TRUE,
    cores = 2L
  )
  xd_raw_sub <- as.matrix(dm[sub_rows, sub_cols])
  idx_t <- which(grp[sub_cols] == "T")
  expect_equal(
    unname(gs_sub$sum[, "T"]),
    unname(rowSums(xd_raw_sub[, idx_t, drop = FALSE])),
    tolerance = 1e-12
  )
})

test_that("disk_wilcox_markers matches exact tie-corrected Wilcoxon p-values across references and bands", {
  set.seed(404)
  nr <- 36L
  nc <- 120L
  x <- Matrix::rsparsematrix(nr, nc, density = 0.25)
  x@x <- round(abs(x@x) * 4) + 1
  x <- methods::as(x, "dgCMatrix")
  x[1L, ] <- 0
  x[2L, ] <- 3
  rownames(x) <- paste0("G", seq_len(nr))
  colnames(x) <- paste0("C", seq_len(nc))

  d <- tempfile("dm_wilcox_")
  on.exit(unlink(d, recursive = TRUE), add = TRUE)
  dm <- write_disk_matrix(
    x,
    d,
    dtype = "float64",
    block_cols = 16L,
    overwrite = TRUE
  )
  dm_norm <- normalize_disk_matrix(
    dm,
    method = "LogNormalize",
    scale_factor = 1e4
  )

  grp <- factor(
    c(rep("A", 35L), rep("B", 40L), rep("C", 35L), rep(NA_character_, 10L)),
    levels = c("A", "B", "C")
  )

  ref_wilcox_p <- function(v, g, reference) {
    keep <- !is.na(g)
    v <- v[keep]
    g <- g[keep]
    n_tot <- length(v)
    lvls <- levels(g)
    out <- rep(1, length(lvls))
    names(out) <- lvls
    rk <- rank(v, ties.method = "average")
    tt <- rle(sort(v))$lengths
    tie_term <- sum(as.numeric(tt)^3 - as.numeric(tt))
    for (k in seq_along(lvls)) {
      in_g <- g == lvls[[k]]
      n1 <- sum(in_g)
      n2 <- n_tot - n1
      if (n1 == 0L || n2 == 0L) {
        out[[k]] <- 1
        next
      }
      u <- sum(rk[in_g]) - n1 * (n1 + 1) / 2
      mu <- n1 * n2 / 2
      sigma <- sqrt(
        n1 * n2 / 12 * ((n1 + n2 + 1) - tie_term / ((n1 + n2) * (n1 + n2 - 1)))
      )
      if (!is.finite(sigma) || sigma <= 0) {
        out[[k]] <- 1
        next
      }
      diff_u <- u - mu
      if (reference == 0L) {
        z <- (abs(diff_u) - 0.5) / sigma
        out[[k]] <- if (z <= 0) 1 else 2 * stats::pnorm(-z)
      } else if (reference == 1L) {
        corr <- if (diff_u > 0) {
          0.5
        } else if (diff_u < 0) {
          -0.5
        } else {
          0
        }
        z <- (diff_u - corr) / sigma
        out[[k]] <- min(
          1,
          2 * min(stats::pnorm(z), stats::pnorm(z, lower.tail = FALSE))
        )
      } else if (reference == 2L) {
        corr <- if (diff_u > 0) {
          0.5
        } else if (diff_u < 0) {
          -0.5
        } else {
          0
        }
        z <- (diff_u - corr) / sigma
        low <- stats::pnorm(z)
        out[[k]] <- min(1, 2 * min(low, 1 - low))
      } else {
        corr <- if (diff_u > 0) {
          0.5
        } else if (diff_u < 0) {
          -0.5
        } else {
          0
        }
        z <- (diff_u - corr) / sigma
        out[[k]] <- 2 * stats::pnorm(-abs(z))
      }
    }
    out
  }

  xd <- as.matrix(dm_norm)
  for (ref_mode in c(0L, 1L, 2L, 3L)) {
    got_1t <- disk_wilcox_markers(
      dm_norm,
      grp,
      reference = ref_mode,
      band_rows = 7L,
      cores = 1L
    )
    got_4t <- disk_wilcox_markers(
      dm_norm,
      grp,
      reference = ref_mode,
      band_rows = 7L,
      cores = 4L
    )
    expect_identical(got_1t, got_4t)

    expected <- t(vapply(
      seq_len(nr),
      function(r) ref_wilcox_p(xd[r, ], grp, ref_mode),
      numeric(3L)
    ))
    rownames(expected) <- rownames(x)
    expect_equal(got_1t, expected, tolerance = 1e-12)
  }

  sel_feats <- c("G10", "G1", "G2", "G36")
  got_sub <- disk_wilcox_markers(
    dm_norm,
    grp,
    features = sel_feats,
    reference = 3L,
    cores = 2L
  )
  got_all <- disk_wilcox_markers(dm_norm, grp, reference = 3L, cores = 2L)
  expect_identical(got_sub, got_all[sel_feats, , drop = FALSE])

  got_empty <- disk_wilcox_markers(
    dm_norm,
    grp,
    features = integer(0L),
    reference = 3L
  )
  expect_equal(dim(got_empty), c(0L, 3L))

  x_neg <- x
  x_neg@x <- x_neg@x - 3.5
  d_neg <- tempfile("dm_wneg_")
  on.exit(unlink(d_neg, recursive = TRUE), add = TRUE)
  dm_neg <- write_disk_matrix(
    x_neg,
    d_neg,
    dtype = "float64",
    block_cols = 16L,
    overwrite = TRUE
  )
  got_neg <- disk_wilcox_markers(
    dm_neg,
    grp,
    reference = 3L,
    band_rows = 5L,
    cores = 2L
  )
  xd_neg <- as.matrix(x_neg)
  exp_neg <- t(vapply(
    seq_len(nr),
    function(r) ref_wilcox_p(xd_neg[r, ], grp, 3L),
    numeric(3L)
  ))
  rownames(exp_neg) <- rownames(x_neg)
  expect_equal(got_neg, exp_neg, tolerance = 1e-12)
})

test_that("import_mtx handles plain, gzipped, unsorted, symmetric, pattern, and 10x directory inputs atomically", {
  set.seed(505)
  nr <- 25L
  nc <- 30L
  x <- Matrix::rsparsematrix(nr, nc, density = 0.25)
  x@x <- round(abs(x@x) * 9) + 1
  x <- methods::as(x, "dgCMatrix")
  rownames(x) <- paste0("Gene", seq_len(nr))
  colnames(x) <- paste0("Cell", seq_len(nc))

  tmp_root <- tempfile("mtx_test_")
  dir.create(tmp_root, recursive = TRUE)
  on.exit(unlink(tmp_root, recursive = TRUE), add = TRUE)

  mtx_plain <- file.path(tmp_root, "mat.mtx")
  Matrix::writeMM(x, mtx_plain)
  out_plain <- file.path(tmp_root, "dm_plain")
  dm_plain <- import_mtx(
    mtx_plain,
    out_plain,
    features = rownames(x),
    barcodes = colnames(x),
    block_cols = 8L,
    overwrite = TRUE
  )
  expect_equal(as.matrix(dm_plain), as.matrix(x))
  expect_identical(dm_plain@dtype, "uint32")

  tenx_dir <- file.path(tmp_root, "10x_dir")
  dir.create(tenx_dir)
  gz_mtx <- file.path(tenx_dir, "matrix.mtx.gz")
  con_in <- file(mtx_plain, "rb")
  con_gz <- gzfile(gz_mtx, "wb")
  writeBin(readBin(con_in, "raw", n = file.info(mtx_plain)$size), con_gz)
  close(con_in)
  close(con_gz)
  feat_names <- c("DupGene", "DupGene", paste0("Gene", seq.int(3L, nr)))
  feat_con <- gzfile(file.path(tenx_dir, "features.tsv.gz"), "wt")
  writeLines(
    paste(
      paste0("ENSG", seq_len(nr)),
      feat_names,
      "Gene Expression",
      sep = "\t"
    ),
    feat_con
  )
  close(feat_con)
  bc_con <- gzfile(file.path(tenx_dir, "barcodes.tsv.gz"), "wt")
  writeLines(colnames(x), bc_con)
  close(bc_con)

  out_10x <- file.path(tmp_root, "dm_10x")
  dm_10x <- import_mtx(tenx_dir, out_10x, block_cols = 8L, overwrite = TRUE)
  expect_equal(unname(as.matrix(dm_10x)), unname(as.matrix(x)))
  expect_identical(rownames(dm_10x), make.unique(feat_names))
  expect_identical(colnames(dm_10x), colnames(x))

  tr <- methods::as(x, "TsparseMatrix")
  perm <- sample.int(length(tr@i))
  mtx_unsorted <- file.path(tmp_root, "unsorted.mtx")
  lines_u <- c(
    "%%MatrixMarket matrix coordinate real general",
    sprintf("%d %d %d", nr, nc, length(perm)),
    sprintf("%d %d %.4f", tr@i[perm] + 1L, tr@j[perm] + 1L, tr@x[perm] + 0.25)
  )
  writeLines(lines_u, mtx_unsorted)
  out_u <- file.path(tmp_root, "dm_unsorted")
  dm_u <- import_mtx(
    mtx_unsorted,
    out_u,
    dtype = "auto",
    block_cols = 8L,
    overwrite = TRUE
  )
  x_ref_u <- x
  x_ref_u@x <- x_ref_u@x + 0.25
  expect_equal(
    unname(as.matrix(dm_u)),
    unname(as.matrix(x_ref_u)),
    tolerance = 1e-6
  )
  expect_identical(dm_u@dtype, "float32")

  mtx_sym <- file.path(tmp_root, "sym.mtx")
  writeLines(
    c(
      "%%MatrixMarket matrix coordinate integer symmetric",
      "5 5 4",
      "1 1 2",
      "3 1 5",
      "4 2 7",
      "5 5 1"
    ),
    mtx_sym
  )
  dm_sym <- import_mtx(
    mtx_sym,
    file.path(tmp_root, "dm_sym"),
    block_cols = 4L,
    overwrite = TRUE
  )
  ref_sym <- matrix(0, 5L, 5L)
  ref_sym[1L, 1L] <- 2
  ref_sym[3L, 1L] <- 5
  ref_sym[1L, 3L] <- 5
  ref_sym[4L, 2L] <- 7
  ref_sym[2L, 4L] <- 7
  ref_sym[5L, 5L] <- 1
  expect_equal(unname(as.matrix(dm_sym)), ref_sym)

  mtx_pat <- file.path(tmp_root, "pat.mtx")
  writeLines(
    c(
      "%%MatrixMarket matrix coordinate pattern general",
      "4 4 3",
      "1 2",
      "3 2",
      "4 4"
    ),
    mtx_pat
  )
  dm_pat <- import_mtx(
    mtx_pat,
    file.path(tmp_root, "dm_pat"),
    block_cols = 4L,
    overwrite = TRUE
  )
  ref_pat <- matrix(0, 4L, 4L)
  ref_pat[1L, 2L] <- 1
  ref_pat[3L, 2L] <- 1
  ref_pat[4L, 4L] <- 1
  expect_equal(unname(as.matrix(dm_pat)), ref_pat)

  bad_mtx <- file.path(tmp_root, "bad.mtx")
  writeLines(
    c("%%MatrixMarket matrix coordinate real general", "not_a_header"),
    bad_mtx
  )
  expect_error(import_mtx(bad_mtx, out_plain, overwrite = TRUE))
  expect_equal(as.matrix(open_disk_matrix(out_plain)), as.matrix(x))
})

test_that("merge_disk_matrices aligns union and intersect features cleanly across mixed inputs", {
  set.seed(606)
  x1 <- Matrix::rsparsematrix(18L, 20L, density = 0.3)
  x1@x <- round(abs(x1@x) * 5) + 1
  x1 <- methods::as(x1, "dgCMatrix")
  rownames(x1) <- paste0("G", seq_len(18L))
  colnames(x1) <- paste0("C", seq_len(20L))

  x2 <- Matrix::rsparsematrix(15L, 16L, density = 0.3)
  x2@x <- round(abs(x2@x) * 5) + 1
  x2 <- methods::as(x2, "dgCMatrix")
  rownames(x2) <- paste0("G", seq.int(6L, 20L))
  colnames(x2) <- paste0("C", seq_len(16L))

  x3 <- Matrix::rsparsematrix(12L, 10L, density = 0.3)
  x3@x <- round(abs(x3@x) * 5) + 1
  x3 <- methods::as(x3, "dgCMatrix")
  rownames(x3) <- paste0("G", seq.int(10L, 21L))
  colnames(x3) <- paste0("C", seq_len(10L))

  tmp_root <- tempfile("merge_test_")
  dir.create(tmp_root, recursive = TRUE)
  on.exit(unlink(tmp_root, recursive = TRUE), add = TRUE)

  d1 <- file.path(tmp_root, "d1")
  d2 <- file.path(tmp_root, "d2")
  dm1 <- write_disk_matrix(
    x1,
    d1,
    dtype = "uint32",
    block_cols = 8L,
    overwrite = TRUE
  )
  write_disk_matrix(x2, d2, dtype = "uint32", block_cols = 8L, overwrite = TRUE)

  dm_union <- merge_disk_matrices(
    list(dm1, d2, x3),
    out_dir = file.path(tmp_root, "merged_union"),
    align_features = "union",
    add_cell_ids = c("S1", "S2", "S3"),
    block_cols = 8L,
    chunk_cols = 7L,
    overwrite = TRUE
  )
  all_genes <- paste0("G", seq_len(21L))
  expect_identical(rownames(dm_union), all_genes)
  expect_identical(
    colnames(dm_union),
    c(
      paste0("S1_", colnames(x1)),
      paste0("S2_", colnames(x2)),
      paste0("S3_", colnames(x3))
    )
  )
  m_u <- as.matrix(dm_union)
  expect_equal(unname(m_u[rownames(x1), 1:20]), unname(as.matrix(x1)))
  expect_equal(unname(m_u[rownames(x2), 21:36]), unname(as.matrix(x2)))
  expect_equal(unname(m_u[rownames(x3), 37:46]), unname(as.matrix(x3)))

  dm_inter <- merge_disk_matrices(
    list(dm1, d2, x3),
    out_dir = file.path(tmp_root, "merged_inter"),
    align_features = "intersect",
    add_cell_ids = c("S1", "S2", "S3"),
    block_cols = 8L,
    chunk_cols = 9L,
    overwrite = TRUE
  )
  common_genes <- paste0("G", 10:18)
  expect_identical(rownames(dm_inter), common_genes)
  ref_inter <- cbind(
    as.matrix(x1[common_genes, ]),
    as.matrix(x2[common_genes, ]),
    as.matrix(x3[common_genes, ])
  )
  expect_equal(unname(as.matrix(dm_inter)), unname(ref_inter))
})

test_that("import_10x_h5 and import_h5ad round-trip accurately when hdf5r is installed", {
  testthat::skip_if_not_installed("hdf5r")
  set.seed(707)
  nr <- 24L
  nc <- 35L
  x <- Matrix::rsparsematrix(nr, nc, density = 0.25)
  x@x <- round(abs(x@x) * 7) + 1
  x <- methods::as(x, "dgCMatrix")
  rownames(x) <- paste0("Gene", seq_len(nr))
  colnames(x) <- paste0("Cell", seq_len(nc))

  tmp_root <- tempfile("h5_test_")
  dir.create(tmp_root, recursive = TRUE)
  on.exit(unlink(tmp_root, recursive = TRUE), add = TRUE)

  h5_10x <- file.path(tmp_root, "tenx.h5")
  f10 <- hdf5r::H5File$new(h5_10x, mode = "w")
  mgrp <- f10$create_group("matrix")
  mgrp$create_dataset("data", robj = as.integer(x@x))
  mgrp$create_dataset("indices", robj = as.integer(x@i))
  mgrp$create_dataset("indptr", robj = as.integer(x@p))
  mgrp$create_dataset("shape", robj = as.integer(dim(x)))
  mgrp$create_dataset("barcodes", robj = colnames(x))
  fgrp <- mgrp$create_group("features")
  fgrp$create_dataset("name", robj = rownames(x))
  f10$close_all()

  dm_10x <- import_10x_h5(
    h5_10x,
    file.path(tmp_root, "dm_10x"),
    block_cols = 8L,
    chunk_cols = 11L,
    overwrite = TRUE
  )
  expect_equal(as.matrix(dm_10x), as.matrix(x))

  xt <- Matrix::t(x)
  xr <- methods::as(xt, "RsparseMatrix")
  h5ad_csr <- file.path(tmp_root, "adata_csr.h5ad")
  fa <- hdf5r::H5File$new(h5ad_csr, mode = "w")
  xgrp <- fa$create_group("X")
  xgrp$create_attr("encoding-type", robj = "csr_matrix")
  xgrp$create_attr("shape", robj = as.integer(c(nc, nr)))
  xgrp$create_dataset("data", robj = as.numeric(xr@x))
  xgrp$create_dataset("indices", robj = as.integer(xr@j))
  xgrp$create_dataset("indptr", robj = as.integer(xr@p))
  vgrp <- fa$create_group("var")
  vgrp$create_dataset("_index", robj = rownames(x))
  ogrp <- fa$create_group("obs")
  ogrp$create_dataset("_index", robj = colnames(x))
  fa$close_all()

  dm_ad <- import_h5ad(
    h5ad_csr,
    file.path(tmp_root, "dm_ad_csr"),
    block_cols = 8L,
    chunk_cells = 11L,
    overwrite = TRUE
  )
  expect_equal(as.matrix(dm_ad), as.matrix(x))

  h5ad_dense <- file.path(tmp_root, "adata_dense.h5ad")
  fd <- hdf5r::H5File$new(h5ad_dense, mode = "w")
  fd$create_dataset("X", robj = as.matrix(x))
  v2 <- fd$create_group("var")
  v2$create_dataset("_index", robj = rownames(x))
  o2 <- fd$create_group("obs")
  o2$create_dataset("_index", robj = colnames(x))
  fd$close_all()

  dm_ad_d <- import_h5ad(
    h5ad_dense,
    file.path(tmp_root, "dm_ad_dense"),
    block_cols = 8L,
    chunk_cells = 10L,
    overwrite = TRUE
  )
  expect_equal(as.matrix(dm_ad_d), as.matrix(x))

  h5_v2 <- file.path(tmp_root, "tenx_v2.h5")
  fv2 <- hdf5r::H5File$new(h5_v2, mode = "w")
  g2 <- fv2$create_group("hg19")
  g2$create_dataset("data", robj = c(2, 3, 5, 7))
  g2$create_dataset("indices", robj = c(2L, 0L, 2L, 1L))
  g2$create_dataset("indptr", robj = c(0L, 3L, 3L, 4L))
  g2$create_dataset("shape", robj = c(4L, 3L))
  g2$create_dataset("gene_names", robj = c("A", "B", "A", "D"))
  g2$create_dataset("barcodes", robj = c("C1", "C2", "C3"))
  fv2$close_all()

  dm_v2 <- import_10x_h5(
    h5_v2,
    file.path(tmp_root, "dm_v2"),
    group = "hg19",
    block_cols = 2L,
    chunk_cols = 2L,
    overwrite = TRUE
  )
  ref_v2 <- matrix(
    c(3, 0, 7, 0, 0, 0, 0, 0, 0, 7, 0, 0),
    nrow = 4L,
    ncol = 3L,
    dimnames = list(c("A", "B", "A.1", "D"), c("C1", "C2", "C3"))
  )
  expect_equal(as.matrix(dm_v2), ref_v2)

  n_late <- 50010L
  vals_late <- rep(1.0, n_late)
  vals_late[[50005L]] <- 2.25
  idx_late <- rep(0L, n_late)
  p_late <- c(0L, seq_len(n_late))
  h5_late <- file.path(tmp_root, "late_frac.h5")
  fl <- hdf5r::H5File$new(h5_late, mode = "w")
  ml <- fl$create_group("matrix")
  ml$create_dataset("data", robj = vals_late)
  ml$create_dataset("indices", robj = idx_late)
  ml$create_dataset("indptr", robj = p_late)
  ml$create_dataset("shape", robj = c(2L, n_late))
  fl$close_all()

  dm_late <- import_10x_h5(
    h5_late,
    file.path(tmp_root, "dm_late"),
    dtype = "auto",
    block_cols = 256L,
    chunk_cols = 20000L,
    overwrite = TRUE
  )
  expect_identical(dm_late@dtype, "float32")
  expect_equal(
    as.numeric(as.matrix(dm_late[1L, 50005L])),
    2.25,
    tolerance = 1e-6
  )

  h5_u32 <- file.path(tmp_root, "native_u32.h5")
  fu <- hdf5r::H5File$new(h5_u32, mode = "w")
  mu <- fu$create_group("matrix")
  mu$create_dataset(
    "data",
    robj = as.integer(x@x),
    dtype = hdf5r::h5types$H5T_NATIVE_UINT32
  )
  mu$create_dataset("indices", robj = as.integer(x@i))
  mu$create_dataset("indptr", robj = as.integer(x@p))
  mu$create_dataset("shape", robj = as.integer(dim(x)))
  fu$close_all()
  dm_u32 <- import_10x_h5(
    h5_u32,
    file.path(tmp_root, "dm_u32"),
    dtype = "auto",
    overwrite = TRUE
  )
  expect_identical(dm_u32@dtype, "uint32")
  expect_equal(unname(as.matrix(dm_u32)), unname(as.matrix(x)))

  x_float <- x
  x_float@x <- x_float@x + 0.5
  x_csc_ad <- methods::as(Matrix::t(x_float), "dgCMatrix")
  h5ad_full <- file.path(tmp_root, "adata_full.h5ad")
  ff <- hdf5r::H5File$new(h5ad_full, mode = "w")
  xg <- ff$create_group("X")
  xg$create_attr("encoding-type", robj = "csc_matrix")
  xg$create_attr("shape", robj = as.integer(c(nc, nr)))
  xg$create_dataset("data", robj = as.numeric(x_csc_ad@x))
  xg$create_dataset("indices", robj = as.integer(x_csc_ad@i))
  xg$create_dataset("indptr", robj = as.integer(x_csc_ad@p))

  lgrp <- ff$create_group("layers")
  lc <- lgrp$create_group("counts")
  lc$create_attr("encoding-type", robj = "csr_matrix")
  lc$create_attr("shape", robj = as.integer(c(nc, nr)))
  lc$create_dataset("data", robj = as.numeric(xr@x))
  lc$create_dataset("indices", robj = as.integer(xr@j))
  lc$create_dataset("indptr", robj = as.integer(xr@p))

  rgrp <- ff$create_group("raw")
  x_raw <- x[1:12, , drop = FALSE]
  xr_raw <- methods::as(Matrix::t(x_raw), "RsparseMatrix")
  rx <- rgrp$create_group("X")
  rx$create_attr("encoding-type", robj = "csr_matrix")
  rx$create_attr("shape", robj = as.integer(c(nc, 12L)))
  rx$create_dataset("data", robj = as.numeric(xr_raw@x))
  rx$create_dataset("indices", robj = as.integer(xr_raw@j))
  rx$create_dataset("indptr", robj = as.integer(xr_raw@p))
  rv <- rgrp$create_group("var")
  rv$create_attr("_index", robj = "raw_gene_id")
  rv$create_dataset("raw_gene_id", robj = paste0("RawG", seq_len(12L)))

  vg <- ff$create_group("var")
  vg$create_attr("_index", robj = "gene_sym")
  vg$create_dataset("gene_sym", robj = rownames(x))
  og <- ff$create_group("obs")
  og$create_attr("_index", robj = "cell_id")
  og$create_dataset("cell_id", robj = colnames(x))
  ff$close_all()

  dm_csc <- import_h5ad(
    h5ad_full,
    file.path(tmp_root, "dm_ad_csc"),
    layer = "X",
    block_cols = 8L,
    chunk_cells = 7L,
    overwrite = TRUE
  )
  expect_identical(dm_csc@dtype, "float32")
  expect_equal(as.matrix(dm_csc), as.matrix(x_float), tolerance = 1e-6)
  expect_equal(colSums(dm_csc), colSums(as.matrix(x_float)), tolerance = 1e-5)

  dm_layer <- import_h5ad(
    h5ad_full,
    file.path(tmp_root, "dm_ad_layer"),
    layer = "layers/counts",
    block_cols = 8L,
    chunk_cells = 9L,
    overwrite = TRUE
  )
  expect_equal(as.matrix(dm_layer), as.matrix(x))

  dm_raw <- import_h5ad(
    h5ad_full,
    file.path(tmp_root, "dm_ad_raw"),
    layer = "raw/X",
    block_cols = 8L,
    chunk_cells = 9L,
    overwrite = TRUE
  )
  expect_identical(rownames(dm_raw), paste0("RawG", seq_len(12L)))
  expect_equal(unname(as.matrix(dm_raw)), unname(as.matrix(x_raw)))

  m_d65 <- matrix(1, nrow = 4L, ncol = 70L)
  m_d65[2L, 68L] <- -3.5
  h5ad_d65 <- file.path(tmp_root, "adata_d65.h5ad")
  fd65 <- hdf5r::H5File$new(h5ad_d65, mode = "w")
  fd65$create_dataset("X", robj = m_d65)
  fd65$close_all()
  dm_d65 <- import_h5ad(
    h5ad_d65,
    file.path(tmp_root, "dm_ad_d65"),
    dtype = "auto",
    block_cols = 8L,
    chunk_cells = 1L,
    overwrite = TRUE
  )
  expect_identical(dm_d65@dtype, "float32")
  expect_equal(unname(as.matrix(dm_d65)), m_d65, tolerance = 1e-6)

  h5_bad <- file.path(tmp_root, "bad_oob.h5")
  fb <- hdf5r::H5File$new(h5_bad, mode = "w")
  mb <- fb$create_group("matrix")
  mb$create_dataset("data", robj = c(1, 2))
  mb$create_dataset("indices", robj = c(0L, 99L))
  mb$create_dataset("indptr", robj = c(0L, 2L))
  mb$create_dataset("shape", robj = c(5L, 1L))
  fb$close_all()
  bad_out <- file.path(tmp_root, "dm_bad_out")
  expect_error(import_10x_h5(h5_bad, bad_out), "out of bounds")
  expect_false(dir.exists(bad_out))

  h5_badp <- file.path(tmp_root, "bad_indptr.h5")
  fp <- hdf5r::H5File$new(h5_badp, mode = "w")
  mp <- fp$create_group("matrix")
  mp$create_dataset("data", robj = c(1, 2))
  mp$create_dataset("indices", robj = c(0L, 1L))
  mp$create_dataset("indptr", robj = c(0L, 5L))
  mp$create_dataset("shape", robj = c(5L, 1L))
  fp$close_all()
  expect_error(
    import_10x_h5(h5_badp, file.path(tmp_root, "dm_badp")),
    "exceeds dataset length"
  )

  expect_error(
    import_h5ad(
      h5ad_full,
      file.path(tmp_root, "dm_nolayer"),
      layer = "layers/missing"
    ),
    "not found"
  )
  expect_error(
    import_10x_h5(h5_10x, file.path(tmp_root, "dm_10x"), overwrite = FALSE),
    "already exists"
  )
})

test_that("as_disk_seurat and relocate_disk_matrix work cleanly on DiskMatrix and Seurat Assay5", {
  testthat::skip_if_not_installed("SeuratObject")
  set.seed(808)
  x <- Matrix::rsparsematrix(25L, 30L, density = 0.25)
  x@x <- round(abs(x@x) * 6) + 1
  x <- methods::as(x, "dgCMatrix")
  rownames(x) <- paste0("Gene", seq_len(25L))
  colnames(x) <- paste0("Cell", seq_len(30L))

  tmp_root <- tempfile("srt_reloc_")
  dir.create(tmp_root, recursive = TRUE)
  on.exit(unlink(tmp_root, recursive = TRUE), add = TRUE)

  srt_mem <- SeuratObject::CreateSeuratObject(counts = x, assay = "RNA")
  dir1 <- file.path(tmp_root, "store_a")
  dir2 <- file.path(tmp_root, "store_b")

  srt_disk <- as_disk_seurat(
    srt_mem,
    path = dir1,
    layers = "counts",
    block_cols = 8L,
    overwrite = TRUE
  )
  ly <- SeuratObject::LayerData(srt_disk[["RNA"]], layer = "counts")
  expect_s4_class(ly, "DiskMatrix")
  expect_equal(as.matrix(ly), as.matrix(x))

  file.rename(dir1, dir2)
  srt_reloc <- relocate_disk_matrix(srt_disk, dir2)
  ly2 <- SeuratObject::LayerData(srt_reloc[["RNA"]], layer = "counts")
  expect_s4_class(ly2, "DiskMatrix")
  expect_equal(as.matrix(ly2), as.matrix(x))

  dm_direct <- open_disk_matrix(file.path(dir2, "RNA_counts"))
  dir3 <- file.path(tmp_root, "store_c")
  file.rename(file.path(dir2, "RNA_counts"), dir3)
  dm_direct2 <- relocate_disk_matrix(dm_direct, dir3)
  expect_equal(as.matrix(dm_direct2), as.matrix(x))
})

test_that("merging transformed views preserves double precision", {
  dir <- tempfile()
  dir.create(dir)
  on.exit(unlink(dir, recursive = TRUE), add = TRUE)
  x <- matrix(as.numeric(1:12), 3, dimnames = list(letters[1:3], LETTERS[1:4]))
  d <- write_disk_matrix(methods::as(x, "dgCMatrix"), file.path(dir, "counts"))
  log_view <- normalize_disk_matrix(d)
  out <- merge_disk_matrices(
    list(log_view[, 1:2], log_view[, 3:4]),
    file.path(dir, "merged")
  )
  expect_identical(out@dtype, "float64")
  expect_identical(as.matrix(out), as.matrix(log_view))
})

test_that("integer count transforms preserve exact group statistics without moments", {
  set.seed(804)
  x <- matrix(sample(c(0:17, 42, 2^32 - 1), 1024L * 31L, TRUE), 1024L)
  x[, 1] <- 0
  x[1:1018, 2] <- 0
  dimnames(x) <- list(paste0("g", 1:1024), paste0("c", 1:31))
  m <- methods::as(x, "dgCMatrix")
  m@x[20:25] <- 0
  path <- tempfile()
  on.exit(unlink(path, recursive = TRUE), add = TRUE)
  d <- write_disk_matrix(m, path, dtype = "uint32", block_cols = 8L)
  i <- c(21L, 2L, 1L, 2L, 3:31)
  g <- factor(
    rep(c("a", "b", NA), length.out = length(i)),
    levels = c("a", "b", "c")
  )
  for (z in list(d[, i], normalize_disk_matrix(d)[, i])) {
    e <- identical(z@transform, "log1p_norm")
    full <- disk_group_stats(
      z,
      g,
      compute_expm1 = e,
      compute_m2 = TRUE,
      cores = 1L
    )
    fast <- disk_group_stats(z, g, compute_expm1 = e, cores = 4L)
    expect_identical(fast, full[names(fast)])
    expect_identical(
      disk_matrix_stats(z, cores = 1L),
      disk_matrix_stats(z, cores = 4L)
    )
    expect_equal(
      unname(rowSums(z)),
      unname(rowSums(as.matrix(z))),
      tolerance = 1e-12
    )
  }
})

test_that("projected count products and grouped sums retain repeated indices", {
  set.seed(813L)
  x <- matrix(sample(0:25, 1024 * 65, TRUE), 1024)
  x[, 1L] <- 0
  x[20:1024, 3L] <- 0
  dimnames(x) <- list(paste0("g", 1:1024), paste0("c", 1:65))
  path <- tempfile()
  on.exit(unlink(path, recursive = TRUE), add = TRUE)
  d <- normalize_disk_matrix(write_disk_matrix(
    methods::as(x, "dgCMatrix"),
    path,
    block_cols = 8L
  ))
  cols <- c(3L, 1L, 1:65, 8L, 8L)
  groups <- factor(
    rep(c("B", "A", NA), length.out = length(cols)),
    levels = c("A", "B", "C")
  )
  for (rows in list(1:500, c(1000:700, 3L, 300:1, 3L, 300:1))) {
    z <- d[rows, cols]
    dense <- as.matrix(z)
    b <- matrix(rnorm(length(rows) * 4L), ncol = 4L)
    expect_equal(
      Matrix::crossprod(z, b),
      crossprod(dense, b),
      tolerance = 1e-12
    )
    one <- disk_group_stats(z, groups, compute_expm1 = TRUE, cores = 1L)
    many <- disk_group_stats(z, groups, compute_expm1 = TRUE, cores = 8L)
    expect_identical(one, many)
    for (g in levels(groups)) {
      sub <- dense[, which(groups == g), drop = FALSE]
      expect_equal(one$sum[, g], rowSums(sub), tolerance = 1e-12)
      expect_equal(one$sum_expm1[, g], rowSums(expm1(sub)), tolerance = 1e-12)
    }
  }
})
