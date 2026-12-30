test_that("corrupt blocks fail as R errors", {
  for (kind in c("header", "index", "short", "row", "high", "varint")) {
    path <- tempfile()
    x <- write_disk_matrix(
      matrix(c(2^32 - 1, 0, 1, 0), 2),
      path,
      block_cols = 1
    )
    file <- file.path(
      path,
      switch(kind, header = "header.bin", index = "blocks.idx", "data.bin")
    )
    bytes <- readBin(file, "raw", 1000)
    if (kind == "high") {
      bytes[6] <- as.raw(16)
    }
    if (kind == "row") {
      bytes[7] <- as.raw(3)
    }
    if (kind == "varint") {
      bytes[8] <- as.raw(128)
    }
    if (kind %in% c("short", "header", "index")) {
      bytes <- bytes[-length(bytes)]
    }
    writeBin(bytes, file)
    expect_error(as.matrix(open_disk_matrix(path)), "DiskMatrix")
  }
})

test_that("views keep logical values and empty dimensions", {
  m <- matrix(c(0, 1, 3, 0, 4, 5), 2)
  x <- write_disk_matrix(m, tempfile(), block_cols = .Machine$integer.max)
  expect_equal(unname(as.matrix(x > 0)), m > 0)
  expect_equal(
    unname(as.matrix((x > 0)[c(2, 1, 2), c(3, 1)])),
    (m > 0)[c(2, 1, 2), c(3, 1)]
  )
  expect_identical(dim(as.matrix(x[0, ])), c(0L, 3L))
  expect_identical(
    dim(as.matrix(normalize_disk_matrix(x)[, integer()])),
    c(2L, 0L)
  )
  expect_identical(dim(x[NULL, ]), c(0L, 3L))
  expect_length(x[, 1:3]@col_idx, 0)
  expect_error(disk_lsi_marginals(normalize_disk_matrix(x)), "raw counts")
  expect_error(disk_lsi_sketch(
    x,
    colSums(m),
    c(1, 1),
    c(0L, 2L),
    2L,
    yt_acc = matrix(0, 2, 2)
  ))
})

test_that("statistics track stored precision and writer validation permits safe retries", {
  x <- write_disk_matrix(
    matrix(c(2^24 + 1, 1.3, 0, 3), 2),
    tempfile(),
    dtype = "float32"
  )
  expect_equal(
    disk_matrix_stats(x)$col_sums,
    disk_matrix_stats(x, use_cached_stats = FALSE)$col_sums,
    tolerance = 0
  )
  expect_error(
    write_disk_matrix(matrix(1e300), tempfile(), dtype = "float32"),
    "float32"
  )
  w <- open_disk_matrix_writer(tempfile(), 2)
  m <- Matrix::sparseMatrix(i = 1, j = 1, x = 1, dims = c(2, 1))
  append_disk_matrix(w, m)
  expect_error(finalize_disk_matrix(w, rownames = "bad"))
  append_disk_matrix(w, m)
  expect_equal(
    unname(as.matrix(finalize_disk_matrix(w))),
    matrix(c(1, 0, 1, 0), 2)
  )
  expect_error(append_disk_matrix(w, m))

  p_orig <- tempfile("tm_atomic_")
  on.exit(unlink(p_orig, recursive = TRUE, force = TRUE), add = TRUE)
  m_orig <- matrix(c(2, 0, 5, 7), 2)
  write_disk_matrix(m_orig, p_orig, dtype = "uint32", overwrite = TRUE)
  expect_error(
    write_disk_matrix(
      matrix(1e300),
      p_orig,
      dtype = "float32",
      overwrite = TRUE
    ),
    "float32"
  )
  expect_equal(unname(as.matrix(open_disk_matrix(p_orig))), m_orig)

  dm_orig <- open_disk_matrix(p_orig)
  st_cached <- disk_matrix_stats(dm_orig, use_cached_stats = TRUE)
  st_cold <- disk_matrix_stats(dm_orig, use_cached_stats = FALSE)
  expect_identical(st_cached$row_sums, st_cold$row_sums)
  expect_identical(st_cached$col_sums, st_cold$col_sums)

  p_def <- tempfile("tm_defbc_")
  on.exit(unlink(p_def, recursive = TRUE, force = TRUE), add = TRUE)
  w_def <- open_disk_matrix_writer(p_def, nrow = 2L)
  append_disk_matrix(w_def, m)
  finalize_disk_matrix(w_def)
  expect_identical(disk_info_impl(p_def)$block_cols, 128L)
})

test_that("LSI cache and CSC builders reject corrupt band indices, duplicates, and bad CSC rows", {
  m_bad <- Matrix::sparseMatrix(i = 1, j = 1, x = 1, dims = c(2, 1))
  m_bad@i[1L] <- 5L
  expect_error(
    disk_lsi_cache_build(
      m_bad,
      col_sums = 1,
      idf_full = c(1, 1),
      row_map = 0:1,
      n_kept = 2L,
      cache_dir = tempfile("bad_csc_")
    ),
    "row indices"
  )
  expect_error(
    write_disk_matrix(m_bad, tempfile("bad_csc_w_"), overwrite = TRUE),
    "row indices"
  )

  m_unsorted <- Matrix::sparseMatrix(
    i = c(1, 2),
    j = c(1, 1),
    x = c(1, 2),
    dims = c(3, 1)
  )
  m_unsorted@i <- c(1L, 0L)
  expect_error(
    disk_lsi_cache_build(
      m_unsorted,
      col_sums = 3,
      idf_full = c(1, 1, 1),
      row_map = 0:2,
      n_kept = 3L,
      cache_dir = tempfile("unsorted_csc_")
    ),
    "strictly increasing"
  )

  m_ok <- Matrix::sparseMatrix(
    i = c(1, 2, 1, 2),
    j = c(1, 1, 2, 2),
    x = c(2, 3, 4, 5),
    dims = c(2, 2)
  )
  cdir <- tempfile("lsi_corrupt_")
  on.exit(unlink(cdir, recursive = TRUE, force = TRUE), add = TRUE)
  bfiles <- disk_lsi_cache_build(
    m_ok,
    col_sums = c(5, 9),
    idf_full = c(1, 1),
    row_map = 0:1,
    n_kept = 2L,
    cache_dir = cdir
  )
  bf <- bfiles[[1L]]
  orig_raw <- readBin(bf, "raw", n = file.info(bf)$size)
  qt <- matrix(c(1, 2, 3, 4), nrow = 2L, ncol = 2L)
  expect_true(all(is.finite(disk_lsi_cache_aat(bf, n_cells = 2L, qt = qt))))

  hdr_bytes <- 40L
  corrupt_oob <- orig_raw
  corrupt_oob[hdr_bytes + 8L + 16L + 1L] <- as.raw(99L)
  bf_oob <- file.path(cdir, "oob.bin")
  writeBin(corrupt_oob, bf_oob)
  expect_error(
    disk_lsi_cache_aat(bf_oob, n_cells = 2L, qt = qt),
    "invalid or unsorted row index"
  )

  corrupt_unsorted <- orig_raw
  corrupt_unsorted[hdr_bytes + 8L + 16L + 1L] <- as.raw(1L)
  corrupt_unsorted[hdr_bytes + 8L + 16L + 3L] <- as.raw(0L)
  bf_uns <- file.path(cdir, "uns.bin")
  writeBin(corrupt_unsorted, bf_uns)
  expect_error(
    disk_lsi_cache_aat(bf_uns, n_cells = 2L, qt = qt),
    "invalid or unsorted row index"
  )

  corrupt_dupcol <- orig_raw
  second_rec_off <- hdr_bytes + 8L + 16L + 8L
  corrupt_dupcol[second_rec_off + 1L] <- as.raw(0L)
  bf_dup <- file.path(cdir, "dup.bin")
  writeBin(corrupt_dupcol, bf_dup)
  expect_error(
    disk_lsi_cache_aat(bf_dup, n_cells = 2L, qt = qt),
    "duplicate column record"
  )

  corrupt_peaks <- orig_raw
  corrupt_peaks[9:12] <- writeBin(70000L, raw(), size = 4L, endian = "little")
  bf_pk <- file.path(cdir, "peaks.bin")
  writeBin(corrupt_peaks, bf_pk)
  expect_error(
    disk_lsi_cache_aat(bf_pk, n_cells = 2L, qt = qt),
    "invalid band header dimensions"
  )

  corrupt_off <- orig_raw
  n_sz <- length(corrupt_off)
  corrupt_off[(n_sz - 15L):(n_sz - 8L)] <- rep(as.raw(0xF8), 8L)
  bf_off <- file.path(cdir, "off.bin")
  writeBin(corrupt_off, bf_off)
  expect_error(
    disk_lsi_cache_aat(bf_off, n_cells = 2L, qt = qt),
    "corrupt column header"
  )
})

test_that("Wilcoxon handles all-negative float rows under RC and raw without skipping", {
  set.seed(909)
  m <- matrix(0, nrow = 4L, ncol = 40L)
  m[1L, 1:20] <- -5 - stats::runif(20L)
  m[1L, 21:40] <- -1 - stats::runif(20L)
  m[2L, ] <- c(rep(2, 20L), rep(4, 20L))
  m[3L, ] <- 0
  m[4L, 1:20] <- -2
  m[4L, 21:40] <- -8
  rownames(m) <- paste0("R", 1:4)
  colnames(m) <- paste0("C", 1:40)

  d <- tempfile("dm_neg_rc_")
  on.exit(unlink(d, recursive = TRUE, force = TRUE), add = TRUE)
  dm <- write_disk_matrix(
    m,
    d,
    dtype = "float64",
    block_cols = 8L,
    overwrite = TRUE
  )
  dm_rc <- dm
  dm_rc@transform <- "rc_norm"
  dm_rc@col_scale <- rep(2.0, 40L)
  grp <- factor(rep(c("A", "B"), each = 20L))

  p_raw <- disk_wilcox_markers(dm, grp, reference = 3L, cores = 2L)
  p_rc <- disk_wilcox_markers(dm_rc, grp, reference = 3L, cores = 2L)
  expect_lt(p_raw["R1", "A"], 1e-4)
  expect_lt(p_rc["R1", "A"], 1e-4)
  expect_lt(p_rc["R4", "A"], 1e-4)
  expect_equal(unname(p_rc["R3", ]), c(1, 1))
  expect_equal(p_raw, p_rc, tolerance = 1e-12)
})

test_that("import_mtx rejects index overflow, nnz mismatch, trailing garbage, and upgrades late fractions", {
  tmp <- tempfile("mtx_adv_")
  dir.create(tmp, recursive = TRUE)
  on.exit(unlink(tmp, recursive = TRUE, force = TRUE), add = TRUE)

  f_oob <- file.path(tmp, "oob.mtx")
  writeLines(
    c(
      "%%MatrixMarket matrix coordinate integer general",
      "3 3 1",
      "4294967297 1 7"
    ),
    f_oob
  )
  expect_error(
    import_mtx(f_oob, file.path(tmp, "d_oob"), overwrite = TRUE),
    "out of bounds"
  )

  f_extra <- file.path(tmp, "extra.mtx")
  writeLines(
    c(
      "%%MatrixMarket matrix coordinate integer general",
      "3 3 0",
      "1 1 7"
    ),
    f_extra
  )
  expect_error(
    import_mtx(f_extra, file.path(tmp, "d_extra"), overwrite = TRUE),
    "header nnz"
  )

  f_short <- file.path(tmp, "short.mtx")
  writeLines(
    c(
      "%%MatrixMarket matrix coordinate integer general",
      "3 3 2",
      "1 1 7"
    ),
    f_short
  )
  expect_error(
    import_mtx(f_short, file.path(tmp, "d_short"), overwrite = TRUE),
    "header nnz"
  )

  f_junk <- file.path(tmp, "junk.mtx")
  writeLines(
    c(
      "%%MatrixMarket matrix coordinate integer general",
      "3 3 1",
      "1 1 7 trailing"
    ),
    f_junk
  )
  expect_error(
    import_mtx(f_junk, file.path(tmp, "d_junk"), overwrite = TRUE),
    "trailing"
  )

  f_late <- file.path(tmp, "late_frac.mtx")
  n_ent <- 50005L
  rows_i <- ((seq_len(n_ent) - 1L) %% 100L) + 1L
  cols_i <- ((seq_len(n_ent) - 1L) %/% 100L) + 1L
  vals_x <- rep(2, n_ent)
  vals_x[n_ent] <- 0.5
  lines_late <- c(
    "%%MatrixMarket matrix coordinate real general",
    sprintf("100 %d %d", max(cols_i), n_ent),
    sprintf("%d %d %.1f", rows_i, cols_i, vals_x)
  )
  writeLines(lines_late, f_late)
  dm_late <- import_mtx(
    f_late,
    file.path(tmp, "d_late"),
    dtype = "auto",
    block_cols = 32L,
    overwrite = TRUE
  )
  expect_identical(dm_late@dtype, "float32")
  expect_equal(
    as.numeric(as.matrix(dm_late[rows_i[n_ent], cols_i[n_ent]])),
    0.5,
    tolerance = 1e-6
  )
})
