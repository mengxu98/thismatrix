`%||%` <- function(x, y) if (is.null(x)) y else x

.disk_core_cache <- new.env(parent = emptyenv())

resolve_disk_cores <- function(cores = NULL) {
  env_key <- paste(
    Sys.getenv("OMP_NUM_THREADS", ""),
    Sys.getenv("OMP_THREAD_LIMIT", ""),
    as.character(getOption("mc.cores", "")),
    sep = "|"
  )
  if (
    !identical(.disk_core_cache$key, env_key) ||
      is.null(.disk_core_cache$max_avail)
  ) {
    avail <- thisutils::detect_cores(max_threads = 1024L)
    tlim_raw <- trimws(Sys.getenv("OMP_THREAD_LIMIT", ""))
    if (nzchar(tlim_raw)) {
      tlim_val <- suppressWarnings(as.integer(tlim_raw))
      if (!is.na(tlim_val) && tlim_val >= 1L) {
        avail <- min(avail, tlim_val)
      }
    }
    .disk_core_cache$max_avail <- max(1L, avail)
    .disk_core_cache$key <- env_key
  }
  cap <- .disk_core_cache$max_avail
  if (is.null(cores) || length(cores) == 0L || is.na(cores[[1L]])) {
    return(min(8L, cap))
  }
  val <- suppressWarnings(as.integer(cores[[1L]]))
  if (is.na(val) || val < 1L) {
    return(min(8L, cap))
  }
  min(val, cap)
}

validate_block_cols <- function(block_cols) {
  if (
    length(block_cols) != 1L ||
      !is.numeric(block_cols) ||
      !is.finite(block_cols) ||
      block_cols < 1 ||
      block_cols > .Machine$integer.max ||
      block_cols != floor(block_cols)
  ) {
    thisutils::log_message(
      "{.arg block_cols} must be a positive integer within the R integer range",
      message_type = "error"
    )
  }
  as.integer(block_cols)
}

validate_raw_disk_matrix <- function(x, fn_name) {
  if (!inherits(x, "DiskMatrix")) {
    thisutils::log_message(
      "{.fn {fn_name}} requires a {.cls DiskMatrix} input",
      message_type = "error"
    )
  }
  if (!identical(x@transform, "none")) {
    thisutils::log_message(
      "{.fn {fn_name}} requires raw counts without a lazy transform",
      message_type = "error"
    )
  }
}

disk_transform_code <- function(x) {
  switch(
    x@transform,
    none = 0L,
    log1p_norm = 1L,
    rc_norm = 2L,
    gt_zero = 3L,
    tfidf = 4L,
    thisutils::log_message(
      "Unknown {.cls DiskMatrix} transform: {.val {x@transform}}",
      message_type = "error"
    )
  )
}

disk_infer_dtype <- function(x, dtype) {
  if (!identical(dtype, "auto")) {
    return(match.arg(dtype, c("uint32", "float32", "float64")))
  }
  vals <- if (inherits(x, "dgCMatrix")) x@x else as.numeric(x)
  if (
    length(vals) == 0L ||
      (all(is.finite(vals)) &&
        all(vals >= 0) &&
        all(vals <= 4294967295) &&
        all(vals == trunc(vals)))
  ) {
    "uint32"
  } else if (any(abs(vals) > 3.4028234663852886e38, na.rm = TRUE)) {
    "float64"
  } else {
    "float32"
  }
}

#' @title Native 64-bit block-parallel out-of-core sparse matrix
#'
#' @description
#' `DiskMatrix` stores column-compressed sparse matrices in a 64-bit directory
#' format alongside persisted row and column marginal statistics. It supports
#' lazy subsetting, lazy normalization transforms, and streaming out-of-core
#' kernels past the 32-bit `dgCMatrix` non-zero limit.
#'
#' @md
#' @slot path Character directory path containing matrix binary files.
#' @slot dim Integer vector of length 2 (`nrow`, `ncol`) for the current view.
#' @slot dimnames List of length 2 (`rownames`, `colnames`) for the current view.
#' @slot base_dim Integer vector of length 2 for the underlying on-disk matrix.
#' @slot dtype Value type, float64 for TF-IDF views (`"uint32"`, `"float32"`, or `"float64"`).
#' @slot nnz Numeric scalar total stored non-zeros in the underlying matrix.
#' @slot row_idx Integer 1-based row indices into the base matrix (`integer(0)` for all rows).
#' @slot col_idx Integer 1-based column indices into the base matrix (`integer(0)` for all columns).
#' @slot transform Character lazy transform (`"none"`, `"log1p_norm"`, `"rc_norm"`, `"tfidf"`, or `"gt_zero"`).
#' @slot scale_factor Numeric scale factor for lazy normalization.
#' @slot col_scale Per-column scales or TF-IDF depths with fitted IDF weights. Subsetting preserves the fitted normalization.
#'
#' @name DiskMatrix-class
#' @rdname DiskMatrix-class
#' @exportClass DiskMatrix
methods::setClass(
  "DiskMatrix",
  slots = c(
    path = "character",
    dim = "integer",
    dimnames = "list",
    base_dim = "integer",
    dtype = "character",
    nnz = "numeric",
    row_idx = "integer",
    col_idx = "integer",
    transform = "character",
    scale_factor = "numeric",
    col_scale = "numeric"
  ),
  prototype = list(
    path = "",
    dim = c(0L, 0L),
    dimnames = list(NULL, NULL),
    base_dim = c(0L, 0L),
    dtype = "uint32",
    nnz = 0,
    row_idx = integer(0L),
    col_idx = integer(0L),
    transform = "none",
    scale_factor = 10000,
    col_scale = numeric(0L)
  )
)

#' @title Write a sparse matrix to disk
#'
#' @description
#' Persist a sparse matrix, dense matrix, or `DiskMatrix` view into a directory
#' with block compression and persisted row and column marginal statistics. Automatic storage preserves transformed DiskMatrix values as float64.
#'
#' @md
#' @param x A `dgCMatrix`, `Matrix`, base `matrix`, or `DiskMatrix`.
#' @param path Output directory path.
#' @param dtype Storage type: `"auto"` (`"uint32"` for non-negative integers,
#'   `"float64"` beyond float32 range, `"float32"` otherwise), `"uint32"`,
#'   `"float32"`, or `"float64"`.
#' @param block_cols Positive integer number of columns per compressed block.
#'   Default is `128L`.
#' @param overwrite Logical; overwrite an existing directory at `path`.
#' @param cores Optional integer number of CPU threads.
#'
#' @return A `DiskMatrix` referencing `path`.
#'
#' @seealso [open_disk_matrix()], [open_disk_matrix_writer()]
#' @export
#' @examples
#' x <- Matrix::rsparsematrix(20, 30, density = 0.2)
#' x@x <- round(abs(x@x) * 10) + 1
#' dir_path <- tempfile("dm_")
#' dm <- write_disk_matrix(x, dir_path, overwrite = TRUE)
#' dim(dm)
#' unlink(dir_path, recursive = TRUE)
write_disk_matrix <- function(
  x,
  path,
  dtype = c("auto", "uint32", "float32", "float64"),
  block_cols = 128L,
  overwrite = FALSE,
  cores = NULL
) {
  dtype <- match.arg(dtype)
  block_cols <- validate_block_cols(block_cols)
  if (
    !is.character(path) || length(path) != 1L || is.na(path) || !nzchar(path)
  ) {
    thisutils::log_message(
      "{.arg path} must be a non-empty character scalar",
      message_type = "error"
    )
  }
  if (
    inherits(x, "DiskMatrix") &&
      dir.exists(path) &&
      identical(normalizePath(path), normalizePath(x@path))
  ) {
    thisutils::log_message(
      "{.fn write_disk_matrix} cannot replace its own input directory {.path {path}}",
      message_type = "error"
    )
  }
  has_existing <- dir.exists(path)
  if (has_existing && !isTRUE(overwrite)) {
    thisutils::log_message(
      "Target directory {.path {path}} already exists; set {.arg overwrite} = {.val TRUE} to replace",
      message_type = "error"
    )
  }
  parent_dir <- dirname(path)
  if (!dir.exists(parent_dir)) {
    dir.create(parent_dir, recursive = TRUE, showWarnings = FALSE)
  }
  norm_parent <- normalizePath(parent_dir, mustWork = TRUE)
  write_path <- if (has_existing) {
    tempfile(".thismatrix_stage_", tmpdir = norm_parent)
  } else {
    path
  }
  dir.create(write_path, recursive = TRUE, showWarnings = FALSE)
  success <- FALSE
  on.exit(
    if (!success && dir.exists(write_path)) {
      unlink(write_path, recursive = TRUE, force = TRUE)
    },
    add = TRUE
  )
  n_threads <- resolve_disk_cores(cores)

  if (inherits(x, "DiskMatrix")) {
    dt_use <- if (identical(dtype, "auto")) {
      if (identical(x@transform, "none")) x@dtype else "float64"
    } else {
      dtype
    }
    writer <- disk_writer_open_impl(write_path, nrow(x), dt_use, block_cols)
    nc <- ncol(x)
    step <- max(block_cols * 4, 16384)
    if (nc > 0L) {
      for (s in seq.int(1L, nc, by = step)) {
        e <- min(nc, s + step - 1L)
        sub <- methods::as(x[, s:e, drop = FALSE], "dgCMatrix")
        disk_writer_append_csc_impl(
          writer,
          sub@p,
          sub@i,
          sub@x,
          ncol(sub),
          n_threads
        )
      }
    }
    rn <- rownames(x) %||% character(0L)
    cn <- colnames(x) %||% character(0L)
    disk_writer_finalize_impl(writer, rn, cn)
  } else {
    x <- as_dgc_matrix(x)
    dt_use <- disk_infer_dtype(x, dtype)
    rn <- rownames(x) %||% character(0L)
    cn <- colnames(x) %||% character(0L)
    disk_write_dgc_impl(
      path = write_path,
      p = x@p,
      i = x@i,
      x = x@x,
      nrow = nrow(x),
      ncol = ncol(x),
      dtype = dt_use,
      block_cols = block_cols,
      rownames = rn,
      colnames = cn,
      n_threads = n_threads
    )
  }

  types <- attr(x, "feature_type", exact = TRUE)
  if (!is.null(types)) {
    writeLines(types, file.path(write_path, "feature_types.txt"))
  }
  disk_stamp_store(write_path)
  if (has_existing) {
    backup_path <- tempfile(".thismatrix_backup_", tmpdir = norm_parent)
    moved_old <- file.rename(path, backup_path)
    if (!moved_old) {
      thisutils::log_message(
        "Failed to stage replacement of existing directory {.path {path}}",
        message_type = "error"
      )
    }
    moved_new <- file.rename(write_path, path)
    if (!moved_new) {
      file.rename(backup_path, path)
      thisutils::log_message(
        "Failed to commit new directory into {.path {path}}",
        message_type = "error"
      )
    }
    unlink(backup_path, recursive = TRUE, force = TRUE)
  }
  success <- TRUE
  open_disk_matrix(path)
}

#' @title Open a `DiskMatrix` directory
#'
#' @description
#' Lazily open a directory created by [write_disk_matrix()] or
#' [finalize_disk_matrix()] without loading count blocks into memory.
#'
#' @md
#' @param path Directory path containing `DiskMatrix` files.
#'
#' @return A `DiskMatrix` S4 object.
#'
#' @seealso [write_disk_matrix()]
#' @export
#' @examples
#' x <- Matrix::rsparsematrix(10, 15, density = 0.2)
#' x@x <- round(abs(x@x) * 5) + 1
#' dir_path <- tempfile("dm_")
#' write_disk_matrix(x, dir_path, overwrite = TRUE)
#' dm <- open_disk_matrix(dir_path)
#' dim(dm)
#' unlink(dir_path, recursive = TRUE)
open_disk_matrix <- function(path) {
  if (
    !is.character(path) ||
      length(path) != 1L ||
      is.na(path) ||
      !dir.exists(path)
  ) {
    thisutils::log_message(
      "Directory does not exist: {.path {path}}",
      message_type = "error"
    )
  }
  norm_path <- normalizePath(path, mustWork = TRUE)
  info <- disk_info_impl(norm_path)
  rn <- if (length(info$rownames) == info$nrow && info$nrow > 0L) {
    info$rownames
  } else {
    NULL
  }
  cn <- if (length(info$colnames) == info$ncol && info$ncol > 0L) {
    info$colnames
  } else {
    NULL
  }
  result <- methods::new(
    "DiskMatrix",
    path = norm_path,
    dim = c(as.integer(info$nrow), as.integer(info$ncol)),
    dimnames = list(rn, cn),
    base_dim = c(as.integer(info$nrow), as.integer(info$ncol)),
    dtype = as.character(info$dtype),
    nnz = as.double(info$nnz),
    row_idx = integer(0L),
    col_idx = integer(0L),
    transform = "none",
    scale_factor = 10000,
    col_scale = numeric(0L)
  )
  types <- file.path(norm_path, "feature_types.txt")
  if (file.exists(types)) {
    labels <- readLines(types, warn = FALSE)
    if (length(labels) != nrow(result)) {
      stop("Invalid DiskMatrix feature types.")
    }
    attr(result, "feature_type") <- labels
  }
  stamp <- file.path(norm_path, "store.id")
  if (file.exists(stamp)) {
    id <- readLines(stamp, warn = FALSE)
    if (length(id) != 2L || any(!nzchar(id))) {
      stop("Invalid DiskMatrix store.id")
    }
    attr(result, "store_id") <- id
  }
  result
}

#' @title Stream column chunks into a `DiskMatrix` directory
#'
#' @description
#' Create a streaming writer handle, append column chunks under bounded memory,
#' and finalize into an immutable `DiskMatrix` directory supporting more than
#' `2^31 - 1` non-zeros.
#'
#' @md
#' @param path Output directory path.
#' @param nrow Number of rows (features).
#' @param dtype Storage type (`"uint32"`, `"float32"`, or `"float64"`).
#' @param block_cols Positive integer number of columns per block.
#'   Default is `128L`.
#' @param overwrite Logical; overwrite an existing directory at `path`.
#'
#' @return `open_disk_matrix_writer()` and `append_disk_matrix()` return a
#'   writer handle; `finalize_disk_matrix()` returns a `DiskMatrix`.
#'
#' @seealso [write_disk_matrix()], [open_disk_matrix()]
#' @export
#' @examples
#' x <- Matrix::rsparsematrix(20, 40, density = 0.2)
#' x@x <- round(abs(x@x) * 5) + 1
#' dir_path <- tempfile("dm_stream_")
#' w <- open_disk_matrix_writer(dir_path, nrow = nrow(x), block_cols = 16L)
#' append_disk_matrix(w, x[, 1:20])
#' append_disk_matrix(w, x[, 21:40])
#' dm <- finalize_disk_matrix(w)
#' dim(dm)
#' unlink(dir_path, recursive = TRUE)
open_disk_matrix_writer <- function(
  path,
  nrow,
  dtype = c("uint32", "float32", "float64"),
  block_cols = 128L,
  overwrite = FALSE
) {
  dtype <- match.arg(dtype)
  block_cols <- validate_block_cols(block_cols)
  if (
    !is.character(path) || length(path) != 1L || is.na(path) || !nzchar(path)
  ) {
    thisutils::log_message(
      "{.arg path} must be a non-empty character scalar",
      message_type = "error"
    )
  }
  if (dir.exists(path)) {
    if (!isTRUE(overwrite)) {
      thisutils::log_message(
        "Target directory {.path {path}} already exists; set {.arg overwrite} = {.val TRUE} to replace",
        message_type = "error"
      )
    }
    unlink(path, recursive = TRUE, force = TRUE)
  }
  dir.create(path, recursive = TRUE, showWarnings = FALSE)
  list(
    nrow = as.double(nrow),
    xptr = disk_writer_open_impl(path, as.double(nrow), dtype, block_cols),
    path = path
  )
}

#' @rdname open_disk_matrix_writer
#' @md
#' @param writer Writer handle returned by [open_disk_matrix_writer()].
#' @param chunk A `dgCMatrix` column chunk or list with `p`, `i`, `x`, and `ncol`.
#' @param cores Optional integer number of CPU threads.
#' @export
append_disk_matrix <- function(writer, chunk, cores = NULL) {
  n_threads <- resolve_disk_cores(cores)
  if (length(dim(chunk)) == 2L && nrow(chunk) != writer$nrow) {
    thisutils::log_message(
      "Chunk row count {.val {nrow(chunk)}} does not match writer {.arg nrow} {.val {writer$nrow}}",
      message_type = "error"
    )
  }
  if (inherits(chunk, "dgCMatrix")) {
    disk_writer_append_csc_impl(
      writer$xptr,
      chunk@p,
      chunk@i,
      chunk@x,
      ncol(chunk),
      n_threads
    )
  } else if (
    is.list(chunk) && all(c("p", "i", "x", "ncol") %in% names(chunk))
  ) {
    disk_writer_append_csc_impl(
      writer$xptr,
      chunk$p,
      chunk$i,
      chunk$x,
      as.integer(chunk$ncol),
      n_threads
    )
  } else {
    sp <- as_dgc_matrix(chunk)
    disk_writer_append_csc_impl(
      writer$xptr,
      sp@p,
      sp@i,
      sp@x,
      ncol(sp),
      n_threads
    )
  }
  invisible(writer)
}

#' @rdname open_disk_matrix_writer
#' @md
#' @param rownames Optional character vector of row names.
#' @param colnames Optional character vector of column names.
#' @export
finalize_disk_matrix <- function(
  writer,
  rownames = character(0L),
  colnames = character(0L)
) {
  disk_writer_finalize_impl(
    writer$xptr,
    if (is.null(rownames)) character(0L) else as.character(rownames),
    if (is.null(colnames)) character(0L) else as.character(colnames)
  )
  disk_stamp_store(writer$path)
  open_disk_matrix(writer$path)
}

#' @title Construct a lazy normalized `DiskMatrix` view
#'
#' @description
#' Attach per-column scaling factors to a `DiskMatrix` without writing a new
#' matrix to disk. Downstream slicing and streaming kernels apply
#' `log1p(x * scale_factor / col_sum)` (`"LogNormalize"`) or
#' `x * scale_factor / col_sum` (`"RC"`) on the fly.
#'
#' @md
#' @param x A `DiskMatrix` containing untransformed non-negative values.
#' @param method Normalization transform: `"LogNormalize"`, `"RC"`, or `"TFIDF"` (method 1).
#' @param scale_factor Positive numeric scale factor. Default is `10000`.
#' @param cores Optional integer number of CPU threads.
#'
#' @return A `DiskMatrix` with the lazy normalization view attached.
#'
#' @seealso [write_disk_matrix()], [disk_matrix_stats()]
#' @export
#' @examples
#' x <- Matrix::rsparsematrix(20, 30, density = 0.2)
#' x@x <- round(abs(x@x) * 10) + 1
#' dir_path <- tempfile("dm_norm_")
#' dm <- write_disk_matrix(x, dir_path, overwrite = TRUE)
#' dm_norm <- normalize_disk_matrix(dm, method = "LogNormalize")
#' dim(dm_norm)
#' unlink(dir_path, recursive = TRUE)
normalize_disk_matrix <- function(
  x,
  method = c("LogNormalize", "RC", "TFIDF"),
  scale_factor = 10000,
  cores = NULL
) {
  validate_raw_disk_matrix(x, "normalize_disk_matrix")
  if (
    length(scale_factor) != 1L ||
      !is.numeric(scale_factor) ||
      !is.finite(scale_factor) ||
      scale_factor <= 0
  ) {
    thisutils::log_message(
      "{.arg scale_factor} must be a positive finite number",
      message_type = "error"
    )
  }
  method <- match.arg(method)
  st <- disk_matrix_stats(x, cores = cores)
  cs <- as.numeric(st$col_sums)
  out <- x
  if (identical(method, "TFIDF")) {
    totals <- as.numeric(st$row_sums)
    idf <- numeric(x@base_dim[1L])
    rows <- if (length(x@row_idx)) x@row_idx else seq_len(nrow(x))
    idf[rows] <- ifelse(totals > 0, ncol(x) / totals, 0)
    attr(out, "storage_dtype") <- x@dtype
    out@dtype <- "float64"
    out@transform <- "tfidf"
    out@scale_factor <- as.numeric(scale_factor)
    out@col_scale <- structure(cs, idf = idf, scale_factor = out@scale_factor)
    return(out)
  }
  out@transform <- if (identical(method, "LogNormalize")) {
    "log1p_norm"
  } else {
    "rc_norm"
  }
  out@scale_factor <- as.numeric(scale_factor)
  out@col_scale <- as.numeric(ifelse(cs > 0, as.numeric(scale_factor) / cs, 0))
  out
}

#' @title Out-of-core streaming kernels for `DiskMatrix`
#'
#' @description
#' Streaming computational primitives operating directly on `DiskMatrix`
#' directories: marginal statistics (`disk_matrix_stats()`), row/column
#' variances (`row_vars()`, `col_vars()`), grouped summaries
#' (`disk_group_stats()`), grouped Wilcoxon rank-sum tests
#' (`disk_wilcox_markers()`), variance-stabilizing moments (`disk_vst_pass1()`,
#' `disk_vst_pass2()`), Gram PCA (`disk_pca_gram()`, `disk_pca_project()`), and
#' TF-IDF / block Krylov LSI (`disk_lsi_marginals()`, `disk_lsi_sketch()`,
#' `disk_lsi_fused_aat()`, `disk_lsi_project()`, `disk_lsi_rmul()`,
#' `disk_lsi_cache_build()`, `disk_lsi_cache_aat()`).
#'
#' @md
#' @param x A `DiskMatrix` S4 object (or `dgCMatrix` for [disk_lsi_cache_build()]).
#' @param use_cached_stats Logical; reuse persisted `stats.bin` when valid for
#'   the current view.
#' @param cores Optional integer number of CPU threads.
#'
#' @return Kernel-specific numeric matrices, vectors, or lists.
#'
#' @name disk-kernels
#' @rdname disk-kernels
#' @export disk_matrix_stats disk_column_sizes
#' @examples
#' x <- Matrix::rsparsematrix(20, 30, density = 0.25)
#' x@x <- round(abs(x@x) * 10) + 1
#' dir_path <- tempfile("dm_kern_")
#' dm <- write_disk_matrix(x, dir_path, overwrite = TRUE)
#' st <- disk_matrix_stats(dm)
#' length(st$row_sums)
#' unlink(dir_path, recursive = TRUE)
disk_matrix_stats <- function(x, use_cached_stats = TRUE, cores = NULL) {
  disk_stats_impl(
    path = x@path,
    row_idx = x@row_idx,
    col_idx = x@col_idx,
    transform_code = disk_transform_code(x),
    col_scale = x@col_scale,
    use_cached_stats = isTRUE(use_cached_stats),
    n_threads = resolve_disk_cores(cores)
  )
}

disk_column_sizes <- function(x) {
  if (!is_disk_matrix(x)) {
    stop("Expected a DiskMatrix")
  }
  if (!ncol(x)) {
    return(integer())
  }
  if (!nrow(x)) {
    return(integer(ncol(x)))
  }
  sizes <- disk_info_impl(x@path, columns = x@col_idx)$column_sizes
  if (length(sizes) != ncol(x)) {
    stop("DiskMatrix: inconsistent column count")
  }
  if (anyDuplicated(x@row_idx)) {
    return(rep.int(nrow(x), ncol(x)))
  }
  pmin.int(sizes, nrow(x))
}

#' @rdname disk-kernels
#' @export
disk_vst_pass1 <- function(x, use_cached_stats = TRUE, cores = NULL) {
  disk_vst_pass1_impl(
    path = x@path,
    row_idx = x@row_idx,
    col_idx = x@col_idx,
    transform_code = disk_transform_code(x),
    col_scale = x@col_scale,
    use_cached_stats = isTRUE(use_cached_stats),
    n_threads = resolve_disk_cores(cores)
  )
}

#' @rdname disk-kernels
#' @md
#' @param mu Numeric vector of per-row means.
#' @param sd Numeric vector of per-row standard deviations.
#' @param vmax Numeric upper clipping bound for standardized values.
#' @export
disk_vst_pass2 <- function(x, mu, sd, vmax, cores = NULL) {
  disk_vst_pass2_impl(
    path = x@path,
    row_idx = x@row_idx,
    col_idx = x@col_idx,
    transform_code = disk_transform_code(x),
    col_scale = x@col_scale,
    mu = as.numeric(mu),
    sd = as.numeric(sd),
    vmax = as.numeric(vmax),
    n_threads = resolve_disk_cores(cores)
  )
}

#' @rdname disk-kernels
#' @md
#' @param do_center Logical; center rows by `mu`.
#' @param do_scale Logical; scale rows by `sd`.
#' @param scale_max Numeric upper clipping bound applied when `do_scale = TRUE`.
#' @export
disk_pca_gram <- function(
  x,
  mu,
  sd,
  do_center = TRUE,
  do_scale = TRUE,
  scale_max = 10,
  cores = NULL
) {
  disk_pca_gram_impl(
    path = x@path,
    row_idx = x@row_idx,
    col_idx = x@col_idx,
    transform_code = disk_transform_code(x),
    col_scale = x@col_scale,
    mu = as.numeric(mu),
    sd = as.numeric(sd),
    do_center = isTRUE(do_center),
    do_scale = isTRUE(do_scale),
    scale_max = as.numeric(scale_max),
    n_threads = resolve_disk_cores(cores)
  )
}

#' @rdname disk-kernels
#' @md
#' @param loadings Numeric row-by-component loadings matrix.
#' @export
disk_pca_project <- function(
  x,
  mu,
  sd,
  loadings,
  do_center = TRUE,
  do_scale = TRUE,
  scale_max = 10,
  cores = NULL
) {
  disk_pca_project_impl(
    path = x@path,
    row_idx = x@row_idx,
    col_idx = x@col_idx,
    transform_code = disk_transform_code(x),
    col_scale = x@col_scale,
    mu = as.numeric(mu),
    sd = as.numeric(sd),
    do_center = isTRUE(do_center),
    do_scale = isTRUE(do_scale),
    scale_max = as.numeric(scale_max),
    loadings_mat = loadings,
    n_threads = resolve_disk_cores(cores)
  )
}

#' @rdname disk-kernels
#' @export
disk_lsi_marginals <- function(x, use_cached_stats = TRUE, cores = NULL) {
  validate_raw_disk_matrix(x, "disk_lsi_marginals")
  disk_lsi_marginals_impl(
    path = x@path,
    row_idx = x@row_idx,
    col_idx = x@col_idx,
    use_cached_stats = isTRUE(use_cached_stats),
    n_threads = resolve_disk_cores(cores)
  )
}

#' @rdname disk-kernels
#' @md
#' @param col_sums Numeric vector of per-column sums.
#' @param idf_full Numeric vector of per-row IDF weights.
#' @param row_map Integer 0-based kept-row map (`-1L` for dropped rows).
#' @param n_kept Integer count of retained rows.
#' @param yt_acc Numeric matrix accumulator updated in place (`b x n_kept`).
#' @param method Integer TF-IDF variant (`1L` to `4L`).
#' @param scale_factor Numeric TF-IDF scale factor.
#' @param seed Integer random seed for deterministic Gaussian sketching.
#' @param batch_blocks Integer number of blocks per read batch.
#' @export
disk_lsi_sketch <- function(
  x,
  col_sums,
  idf_full,
  row_map,
  n_kept,
  yt_acc,
  method = 1L,
  scale_factor = 10000,
  seed = 42L,
  batch_blocks = 16L,
  cores = NULL
) {
  validate_raw_disk_matrix(x, "disk_lsi_sketch")
  disk_lsi_sketch_impl(
    path = x@path,
    row_idx = x@row_idx,
    col_idx = x@col_idx,
    col_sums = as.numeric(col_sums),
    idf_full = as.numeric(idf_full),
    row_map = as.integer(row_map),
    n_kept = as.integer(n_kept),
    method = as.integer(method),
    scale_factor = as.numeric(scale_factor),
    seed = as.integer(seed),
    Yt_acc = yt_acc,
    batch_blocks = as.integer(batch_blocks),
    n_threads = resolve_disk_cores(cores)
  )
}

#' @rdname disk-kernels
#' @md
#' @param qt Numeric matrix holding the transposed basis (`b x n_kept` or `b x ncol`).
#' @param zt_acc Numeric matrix accumulator updated in place (`b x n_kept`).
#' @export
disk_lsi_fused_aat <- function(
  x,
  col_sums,
  idf_full,
  row_map,
  n_kept,
  qt,
  zt_acc,
  method = 1L,
  scale_factor = 10000,
  batch_blocks = 16L,
  cores = NULL
) {
  validate_raw_disk_matrix(x, "disk_lsi_fused_aat")
  disk_lsi_fused_aat_impl(
    path = x@path,
    row_idx = x@row_idx,
    col_idx = x@col_idx,
    col_sums = as.numeric(col_sums),
    idf_full = as.numeric(idf_full),
    row_map = as.integer(row_map),
    n_kept = as.integer(n_kept),
    method = as.integer(method),
    scale_factor = as.numeric(scale_factor),
    Qt = qt,
    Zt_acc = zt_acc,
    batch_blocks = as.integer(batch_blocks),
    n_threads = resolve_disk_cores(cores)
  )
}

#' @rdname disk-kernels
#' @export
disk_lsi_project <- function(
  x,
  col_sums,
  idf_full,
  row_map,
  n_kept,
  qt,
  method = 1L,
  scale_factor = 10000,
  cores = NULL
) {
  validate_raw_disk_matrix(x, "disk_lsi_project")
  disk_lsi_project_impl(
    path = x@path,
    row_idx = x@row_idx,
    col_idx = x@col_idx,
    col_sums = as.numeric(col_sums),
    idf_full = as.numeric(idf_full),
    row_map = as.integer(row_map),
    n_kept = as.integer(n_kept),
    method = as.integer(method),
    scale_factor = as.numeric(scale_factor),
    Qt = qt,
    n_threads = resolve_disk_cores(cores)
  )
}

#' @rdname disk-kernels
#' @md
#' @param vt Numeric matrix holding transposed right singular vectors (`k x ncol`).
#' @export
disk_lsi_rmul <- function(
  x,
  col_sums,
  idf_full,
  row_map,
  n_kept,
  vt,
  yt_acc,
  method = 1L,
  scale_factor = 10000,
  batch_blocks = 16L,
  cores = NULL
) {
  validate_raw_disk_matrix(x, "disk_lsi_rmul")
  disk_lsi_rmul_impl(
    path = x@path,
    row_idx = x@row_idx,
    col_idx = x@col_idx,
    col_sums = as.numeric(col_sums),
    idf_full = as.numeric(idf_full),
    row_map = as.integer(row_map),
    n_kept = as.integer(n_kept),
    method = as.integer(method),
    scale_factor = as.numeric(scale_factor),
    Vt = vt,
    Yt_acc = yt_acc,
    batch_blocks = as.integer(batch_blocks),
    n_threads = resolve_disk_cores(cores)
  )
}

#' @rdname disk-kernels
#' @md
#' @param cache_dir Directory path for temporary row-banded binary CSC cache files.
#' @param row_nnz_kept Optional numeric vector of per-row non-zero counts.
#' @export
disk_lsi_cache_build <- function(
  x,
  col_sums,
  idf_full,
  row_map,
  n_kept,
  cache_dir,
  method = 1L,
  scale_factor = 10000,
  row_nnz_kept = numeric(0L),
  cores = NULL
) {
  n_threads <- resolve_disk_cores(cores)
  if (inherits(x, "DiskMatrix")) {
    validate_raw_disk_matrix(x, "disk_lsi_cache_build")
    return(disk_lsi_cache_build_impl(
      path = x@path,
      row_idx = x@row_idx,
      col_idx = x@col_idx,
      col_sums = as.numeric(col_sums),
      idf_full = as.numeric(idf_full),
      row_map = as.integer(row_map),
      n_kept = as.integer(n_kept),
      method = as.integer(method),
      scale_factor = as.numeric(scale_factor),
      cache_dir = as.character(cache_dir)[1L],
      row_nnz_kept = as.numeric(row_nnz_kept),
      n_threads = n_threads
    ))
  }
  x <- as_dgc_matrix(x)
  dgc_lsi_cache_build_impl(
    p = x@p,
    i = x@i,
    x = x@x,
    nrow = nrow(x),
    ncol = ncol(x),
    col_sums = as.numeric(col_sums),
    idf_full = as.numeric(idf_full),
    row_map = as.integer(row_map),
    n_kept = as.integer(n_kept),
    method = as.integer(method),
    scale_factor = as.numeric(scale_factor),
    cache_dir = as.character(cache_dir)[1L],
    row_nnz_kept = as.numeric(row_nnz_kept),
    n_threads = n_threads
  )
}

#' @rdname disk-kernels
#' @md
#' @param band_files Character vector of row-banded CSC file paths returned by
#'   [disk_lsi_cache_build()].
#' @param n_cells Integer number of columns.
#' @export
disk_lsi_cache_aat <- function(band_files, n_cells, qt, cores = NULL) {
  disk_lsi_cache_aat_impl(
    band_files = as.character(band_files),
    n_cells = as.integer(n_cells),
    Qt = qt,
    n_threads = resolve_disk_cores(cores)
  )
}

#' @rdname disk-kernels
#' @export
row_vars <- function(x, use_cached_stats = TRUE, cores = NULL) {
  if (!inherits(x, "DiskMatrix")) {
    thisutils::log_message(
      "{.fn row_vars} requires a {.cls DiskMatrix} input",
      message_type = "error"
    )
  }
  nc <- ncol(x)
  nr <- nrow(x)
  out <- if (nc <= 1L) {
    rep(NA_real_, nr)
  } else {
    p1 <- disk_vst_pass1(
      x,
      use_cached_stats = isTRUE(use_cached_stats),
      cores = cores
    )
    as.numeric(p1$m2) / (as.numeric(nc) - 1.0)
  }
  if (!is.null(rownames(x))) {
    names(out) <- rownames(x)
  }
  out
}

#' @rdname disk-kernels
#' @md
#' @param chunk_cols Positive integer columns per streaming chunk for [col_vars()].
#' @export
col_vars <- function(x, chunk_cols = 8192L, cores = NULL) {
  if (!inherits(x, "DiskMatrix")) {
    thisutils::log_message(
      "{.fn col_vars} requires a {.cls DiskMatrix} input",
      message_type = "error"
    )
  }
  nr <- nrow(x)
  nc <- ncol(x)
  out <- rep(NA_real_, nc)
  if (nr > 1L && nc > 0L) {
    step <- validate_block_cols(chunk_cols)
    nt <- resolve_disk_cores(cores)
    tcode <- disk_transform_code(x)
    for (s in seq.int(1L, nc, by = step)) {
      e <- min(nc, s + step - 1L)
      sub_dm <- x[, s:e, drop = FALSE]
      res <- disk_slice_dgc_impl(
        path = sub_dm@path,
        row_idx = sub_dm@row_idx,
        col_idx = sub_dm@col_idx,
        transform_code = tcode,
        col_scale = sub_dm@col_scale,
        n_threads = nt
      )
      sub <- methods::new(
        "dgCMatrix",
        Dim = c(as.integer(res$nrow), as.integer(res$ncol)),
        p = as.integer(res$p),
        i = as.integer(res$i),
        x = as.double(res$x)
      )
      nnz_c <- diff(sub@p)
      sum_c <- as.numeric(Matrix::colSums(sub))
      mean_c <- sum_c / as.numeric(nr)
      if (length(sub@x) > 0L) {
        col_id <- rep.int(seq_len(ncol(sub)), nnz_c)
        d <- sub@x - mean_c[col_id]
        ss_nz <- as.numeric(rowsum(d * d, col_id, reorder = FALSE))
        nz_cols <- which(nnz_c > 0L)
        ss <- numeric(ncol(sub))
        ss[nz_cols] <- ss_nz
      } else {
        ss <- numeric(ncol(sub))
      }
      ss <- ss + mean_c * mean_c * (as.numeric(nr) - as.numeric(nnz_c))
      out[s:e] <- ss / (as.numeric(nr) - 1.0)
    }
  }
  if (!is.null(colnames(x))) {
    names(out) <- colnames(x)
  }
  out
}

#' @rdname disk-kernels
#' @md
#' @param groups Factor, character, or integer vector of length `ncol(x)`
#'   assigning each column to a group (`NA` entries are excluded).
#' @param compute_expm1 Logical; also accumulate per-group `expm1(x)` sums.
#' @param compute_m2 Logical; also accumulate per-group centered sums of squares.
#' @export
disk_group_stats <- function(
  x,
  groups,
  compute_expm1 = FALSE,
  compute_m2 = FALSE,
  cores = NULL
) {
  disk_group_reduce(x, groups, compute_expm1, compute_m2, cores, FALSE)
}

disk_group_reduce <- function(
  x,
  groups,
  compute_expm1 = FALSE,
  compute_m2 = FALSE,
  cores = NULL,
  reduce_only = TRUE
) {
  if (!inherits(x, "DiskMatrix")) {
    thisutils::log_message(
      "{.fn disk_group_stats} requires a {.cls DiskMatrix} input",
      message_type = "error"
    )
  }
  if (length(groups) != ncol(x)) {
    thisutils::log_message(
      "Length of {.arg groups} ({.val {length(groups)}}) must match {.fn ncol} ({.val {ncol(x)}})",
      message_type = "error"
    )
  }
  g_fac <- if (is.factor(groups)) {
    groups
  } else {
    factor(
      as.character(groups),
      levels = unique(as.character(groups[!is.na(groups)]))
    )
  }
  lvls <- levels(g_fac)
  if (length(lvls) == 0L) {
    thisutils::log_message(
      "{.arg groups} must contain at least one non-missing level",
      message_type = "error"
    )
  }
  g_idx <- as.integer(g_fac) - 1L
  g_idx[is.na(g_idx)] <- -1L
  res <- disk_group_stats_impl(
    path = x@path,
    row_idx = x@row_idx,
    col_idx = x@col_idx,
    transform_code = disk_transform_code(x),
    col_scale = x@col_scale,
    group_idx = g_idx,
    n_groups = length(lvls),
    compute_expm1 = isTRUE(compute_expm1),
    compute_m2 = isTRUE(compute_m2),
    n_threads = resolve_disk_cores(cores),
    reduce_only = reduce_only
  )
  if (reduce_only) {
    return(res)
  }
  rn <- rownames(x)
  dimnames(res$sum) <- list(rn, lvls)
  dimnames(res$mean) <- list(rn, lvls)
  dimnames(res$nnz) <- list(rn, lvls)
  names(res$n_cells) <- lvls
  if (isTRUE(compute_expm1)) {
    dimnames(res$sum_expm1) <- list(rn, lvls)
  }
  if (isTRUE(compute_m2)) {
    dimnames(res$m2) <- list(rn, lvls)
  }
  res
}

#' @rdname disk-kernels
#' @md
#' @param features Optional character or 1-based integer vector of rows to
#'   test (`NULL` tests all rows).
#' @param reference Integer Wilcoxon variance and continuity-correction
#'   convention (`3L` uses two-sided normal approximation with continuity
#'   correction; `0L`–`2L` match base R variants).
#' @param band_rows Optional positive integer number of rows per streaming
#'   memory band (`0L` chooses automatically under bounded memory).
#' @export
disk_wilcox_markers <- function(
  x,
  groups,
  features = NULL,
  reference = 3L,
  band_rows = 0L,
  cores = NULL
) {
  p <- disk_wilcox_values(x, groups, features, reference, band_rows, cores)
  tiny <- which(p < 0)
  if (length(tiny)) {
    p[tiny] <- exp(p[tiny])
  }
  p
}

#' @rdname disk-kernels
#' @param min_expression Optional expression threshold for Wilcoxon testing.
#' @export
disk_wilcox_values <- function(
  x,
  groups,
  features = NULL,
  reference = 3L,
  band_rows = 0L,
  cores = NULL,
  min_expression = -1
) {
  if (!inherits(x, "DiskMatrix")) {
    thisutils::log_message(
      "{.fn disk_wilcox_markers} requires a {.cls DiskMatrix} input",
      message_type = "error"
    )
  }
  if (length(groups) != ncol(x)) {
    thisutils::log_message(
      "Length of {.arg groups} ({.val {length(groups)}}) must match {.fn ncol} ({.val {ncol(x)}})",
      message_type = "error"
    )
  }
  g_fac <- if (is.factor(groups)) {
    groups
  } else {
    factor(
      as.character(groups),
      levels = unique(as.character(groups[!is.na(groups)]))
    )
  }
  lvls <- levels(g_fac)
  if (length(lvls) < 2L) {
    thisutils::log_message(
      "{.fn disk_wilcox_markers} requires at least two group levels",
      message_type = "error"
    )
  }
  g_idx <- as.integer(g_fac) - 1L
  g_idx[is.na(g_idx)] <- -1L

  target_idx <- if (is.null(features)) {
    seq_len(nrow(x))
  } else if (is.character(features)) {
    if (is.null(rownames(x))) {
      thisutils::log_message(
        "Cannot match character {.arg features} without {.fn rownames}",
        message_type = "error"
      )
    }
    m <- match(features, rownames(x))
    if (anyNA(m)) {
      thisutils::log_message(
        "{.arg features} contains names not present in {.cls DiskMatrix}",
        message_type = "error"
      )
    }
    as.integer(m)
  } else {
    as.integer(features)
  }

  p_mat <- NULL
  if (
    length(lvls) == 2L &&
      band_rows == 0L &&
      reference %in% 0:3 &&
      identical(x@transform, "log1p_norm") &&
      length(target_idx) &&
      !anyNA(target_idx) &&
      all(target_idx >= 1L & target_idx <= nrow(x)) &&
      !anyDuplicated(target_idx)
  ) {
    p_mat <- disk_ordered_wilcox(
      x[target_idx, , drop = FALSE],
      g_idx,
      min_expression,
      cores,
      reference
    )
    if (!is.null(p_mat)) attr(p_mat, "count_stats") <- NULL
  }
  if (is.null(p_mat)) {
    p_mat <- disk_wilcox_markers_impl(
      path = x@path,
      row_idx = x@row_idx,
      col_idx = x@col_idx,
      transform_code = disk_transform_code(x),
      col_scale = x@col_scale,
      group_idx = g_idx,
      n_groups = length(lvls),
      target_rows = target_idx,
      reference = as.integer(reference),
      band_rows = as.integer(band_rows),
      n_threads = resolve_disk_cores(cores),
      min_expression = min_expression
    )
  }
  rn <- if (!is.null(rownames(x))) rownames(x)[target_idx] else NULL
  dimnames(p_mat) <- list(rn, lvls)
  p_mat
}

disk_count_distribution <- function(x, cores = NULL) {
  if (!identical(x@dtype, "uint32") || !identical(x@transform, "none")) {
    return(NULL)
  }
  module <- Rcpp::Module("count_ranks", PACKAGE = "thismatrix")
  module$distribution(x@path, x@row_idx, x@col_idx, resolve_disk_cores(cores))
}

disk_ordered_counts <- function(x, path, cores = NULL, replay = FALSE) {
  if (
    !identical(x@dtype, "uint32") ||
      !x@transform %in% c("none", "log1p_norm") ||
      anyDuplicated(x@row_idx) ||
      !nrow(x) ||
      !ncol(x)
  ) {
    return(NULL)
  }
  positions <- identical(x@transform, "log1p_norm")
  if (
    positions &&
      (length(x@col_scale) != ncol(x) ||
        any(
          !is.finite(x@col_scale) |
            x@col_scale < 0 |
            x@col_scale > .Machine$double.xmax / (2^32 - 1)
        ))
  ) {
    return(NULL)
  }
  module <- Rcpp::Module("count_ranks", PACKAGE = "thismatrix")
  threads <- resolve_disk_cores(cores)
  index <- module$stage(
    x@path,
    x@row_idx,
    x@col_idx,
    path,
    positions,
    threads,
    replay
  )
  if (!length(index)) {
    return(NULL)
  }
  counts <- rowSums(index$count)
  bands <- unname(split(seq_along(counts), cumsum(counts) %/% 16000000))
  read <- function(rows) {
    module$read_band(
      index,
      path,
      rows[1L],
      rows[length(rows)],
      x@col_scale,
      threads
    )
  }
  out <- list(bands = bands, read = read)
  if (replay) {
    out$blocks <- index$blocks
    out$replay <- function(block) {
      module$replay(index, path, block, x@col_scale, threads)
    }
  }
  out
}

disk_ordered_wilcox <- function(
  x,
  groups,
  min_expression,
  cores = NULL,
  reference = 0L
) {
  if (!identical(x@transform, "log1p_norm")) {
    return(NULL)
  }
  path <- tempfile("thismatrix-ranks-")
  if (!dir.create(path, mode = "0700")) {
    stop("Cannot create rank scratch directory.")
  }
  on.exit(unlink(path, recursive = TRUE))
  stage <- disk_ordered_counts(x, path, cores)
  if (is.null(stage)) {
    return(NULL)
  }
  module <- Rcpp::Module("count_ranks", PACKAGE = "thismatrix")
  out <- matrix(0, nrow(x), 6L)
  for (rows in stage$bands) {
    out[rows, ] <- module$test_band(
      stage$read(rows),
      groups,
      min_expression,
      min_expression >= 0,
      reference,
      resolve_disk_cores(cores)
    )
  }
  p <- out[, 1:2, drop = FALSE]
  rownames(p) <- rownames(x)
  attr(p, "count_stats") <- out[, 3:6, drop = FALSE]
  p
}
