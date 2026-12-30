disk_prepare_atomic_dir <- function(path, overwrite) {
  if (
    !is.character(path) || length(path) != 1L || is.na(path) || !nzchar(path)
  ) {
    thisutils::log_message(
      "{.arg out_dir} must be a non-empty character scalar",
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
  list(
    target = path,
    write_path = write_path,
    has_existing = has_existing,
    norm_parent = norm_parent
  )
}

disk_axis_id <- function(path) {
  files <- file.path(
    path,
    c("rownames.txt", "colnames.txt", "feature_types.txt")
  )
  paste(unname(tools::md5sum(files[file.exists(files)])), collapse = "/")
}

disk_stamp_store <- function(path) {
  id <- paste(
    format(Sys.time(), "%Y%m%d%H%M%OS6"),
    basename(tempfile()),
    sep = "-"
  )
  writeLines(c(id, disk_axis_id(path)), file.path(path, "store.id"))
}

disk_commit_atomic_dir <- function(stage) {
  disk_stamp_store(stage$write_path)
  if (!stage$has_existing) {
    return(invisible(TRUE))
  }
  backup_path <- tempfile(".thismatrix_backup_", tmpdir = stage$norm_parent)
  moved_old <- file.rename(stage$target, backup_path)
  if (!moved_old) {
    thisutils::log_message(
      "Failed to stage replacement of existing directory {.path {stage$target}}",
      message_type = "error"
    )
  }
  moved_new <- file.rename(stage$write_path, stage$target)
  if (!moved_new) {
    file.rename(backup_path, stage$target)
    thisutils::log_message(
      "Failed to commit new directory into {.path {stage$target}}",
      message_type = "error"
    )
  }
  unlink(backup_path, recursive = TRUE, force = TRUE)
  invisible(TRUE)
}

disk_read_tsv_col <- function(path, col = 1L) {
  con <- if (grepl("\\.gz$", path, ignore.case = TRUE)) {
    gzfile(path, open = "rt")
  } else {
    file(path, open = "rt")
  }
  on.exit(close(con), add = TRUE)
  lines <- readLines(con, warn = FALSE)
  if (length(lines) == 0L) {
    return(character(0L))
  }
  parts <- strsplit(lines, "\t", fixed = TRUE)
  vapply(
    parts,
    function(p) {
      if (length(p) >= col) p[[col]] else p[[1L]]
    },
    character(1L)
  )
}

disk_decompress_gz <- function(src_gz, dst_plain) {
  in_con <- gzfile(src_gz, open = "rb")
  on.exit(close(in_con), add = TRUE)
  out_con <- file(dst_plain, open = "wb")
  on.exit(close(out_con), add = TRUE)
  chunk_size <- 4L * 1024L * 1024L
  repeat {
    raw_bytes <- readBin(in_con, what = "raw", n = chunk_size)
    if (length(raw_bytes) == 0L) {
      break
    }
    writeBin(raw_bytes, out_con)
  }
  invisible(dst_plain)
}

#' @title Stream-import MatrixMarket or HDF5 sparse files into `DiskMatrix`
#'
#' @description
#' Import large sparse matrices directly from MatrixMarket (`.mtx`/`.mtx.gz` or
#' directory bundles) and compressed HDF5 (`.h5`, `.h5ad`) files into a 64-bit
#' `DiskMatrix` directory under bounded memory, bypassing the 32-bit sparse
#' matrix non-zero limit. A 10x H5 feature_type vector is retained when available and follows row views.
#'
#' @md
#' @param path Input file path (or directory bundle for [import_mtx()]).
#' @param out_dir Output directory path for the new `DiskMatrix`.
#' @param features Optional character vector of row names or path to a
#'   tab-delimited row-name file.
#' @param barcodes Optional character vector of column names or path to a
#'   line-delimited column-name file.
#' @param feature_col Integer column index to extract from a tab-delimited
#'   row-name file. Default is `2L` (falling back to column 1).
#' @param dtype Storage type (`"auto"`, `"uint32"`, `"float32"`, or `"float64"`).
#' @param block_cols Positive integer number of columns per block.
#'   Default is `128L`.
#' @param overwrite Logical; overwrite an existing directory at `out_dir`.
#' @param cores Optional integer number of CPU threads.
#'
#' @return A `DiskMatrix` referencing `out_dir`.
#'
#' @seealso [write_disk_matrix()], [open_disk_matrix()], [merge_disk_matrices()]
#' @name disk-import
#' @rdname disk-import
#' @export
#' @examples
#' x <- Matrix::rsparsematrix(20, 30, density = 0.25)
#' x@x <- round(abs(x@x) * 8) + 1
#' mtx_file <- tempfile(fileext = ".mtx")
#' Matrix::writeMM(x, mtx_file)
#' out_dir <- tempfile("dm_mtx_")
#' dm <- import_mtx(mtx_file, out_dir, overwrite = TRUE)
#' dim(dm)
#' unlink(c(mtx_file, out_dir), recursive = TRUE)
import_mtx <- function(
  path,
  out_dir,
  features = NULL,
  barcodes = NULL,
  feature_col = 2L,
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
      "{.arg path} must be a non-empty file or directory path",
      message_type = "error"
    )
  }

  mtx_file <- path
  if (dir.exists(path)) {
    cand_mtx <- file.path(path, c("matrix.mtx.gz", "matrix.mtx"))
    hit_mtx <- cand_mtx[file.exists(cand_mtx)]
    if (length(hit_mtx) == 0L) {
      thisutils::log_message(
        "No {.file matrix.mtx} or {.file matrix.mtx.gz} found in {.path {path}}",
        message_type = "error"
      )
    }
    mtx_file <- hit_mtx[[1L]]
    if (is.null(features)) {
      cand_f <- file.path(
        path,
        c("features.tsv.gz", "features.tsv", "genes.tsv.gz", "genes.tsv")
      )
      hit_f <- cand_f[file.exists(cand_f)]
      if (length(hit_f) > 0L) {
        features <- hit_f[[1L]]
      }
    }
    if (is.null(barcodes)) {
      cand_b <- file.path(path, c("barcodes.tsv.gz", "barcodes.tsv"))
      hit_b <- cand_b[file.exists(cand_b)]
      if (length(hit_b) > 0L) {
        barcodes <- hit_b[[1L]]
      }
    }
  }
  if (!file.exists(mtx_file)) {
    thisutils::log_message(
      "MatrixMarket file does not exist: {.path {mtx_file}}",
      message_type = "error"
    )
  }

  rn <- character(0L)
  if (!is.null(features)) {
    if (length(features) == 1L && file.exists(features)) {
      rn <- make.unique(disk_read_tsv_col(
        features,
        col = as.integer(feature_col)
      ))
    } else {
      rn <- as.character(features)
    }
  }
  cn <- character(0L)
  if (!is.null(barcodes)) {
    if (length(barcodes) == 1L && file.exists(barcodes)) {
      cn <- disk_read_tsv_col(barcodes, col = 1L)
    } else {
      cn <- as.character(barcodes)
    }
  }

  stage <- disk_prepare_atomic_dir(out_dir, overwrite = overwrite)
  success <- FALSE
  on.exit(
    if (!success && dir.exists(stage$write_path)) {
      unlink(stage$write_path, recursive = TRUE, force = TRUE)
    },
    add = TRUE
  )

  plain_mtx <- mtx_file
  if (grepl("\\.gz$", mtx_file, ignore.case = TRUE)) {
    tmp_plain <- tempfile(
      "tm_mtx_",
      tmpdir = stage$norm_parent,
      fileext = ".mtx"
    )
    on.exit(unlink(tmp_plain, force = TRUE), add = TRUE)
    disk_decompress_gz(mtx_file, tmp_plain)
    plain_mtx <- tmp_plain
  }

  disk_import_mtx_impl(
    mtx_path = normalizePath(plain_mtx, mustWork = TRUE),
    out_dir = stage$write_path,
    dtype = dtype,
    block_cols = block_cols,
    rownames = rn,
    colnames = cn,
    n_threads = resolve_disk_cores(cores)
  )
  disk_commit_atomic_dir(stage)
  success <- TRUE
  open_disk_matrix(out_dir)
}

disk_h5_read_vec <- function(ds) {
  as.vector(ds$read())
}

disk_h5_ds_type_info <- function(ds) {
  tryCatch(
    {
      dt <- ds$get_type()
      cls <- as.character(dt$get_class())[[1L]]
      sz <- as.integer(dt$get_size())
      sgn <- tryCatch(
        as.character(dt$get_sign())[[1L]],
        error = function(e) NA_character_
      )
      list(
        is_uint32_native = identical(cls, "H5T_INTEGER") &&
          identical(sgn, "H5T_SGN_NONE") &&
          !is.na(sz) &&
          sz <= 4L,
        is_float32_native = identical(cls, "H5T_FLOAT") &&
          !is.na(sz) &&
          sz <= 4L
      )
    },
    error = function(e) {
      list(is_uint32_native = FALSE, is_float32_native = FALSE)
    }
  )
}

disk_h5_update_dtype <- function(vals, current) {
  if (length(vals) == 0L) {
    return(current)
  }
  v <- as.numeric(vals)
  if (any(!is.finite(v) | abs(v) > 3.4028234663852886e38)) {
    return("float64")
  }
  if (
    identical(current, "uint32") &&
      any(v < 0 | v > 4294967295 | v != trunc(v))
  ) {
    return("float32")
  }
  current
}

disk_h5_infer_dtype_1d <- function(ds, total_len, dtype, slab_size = 2000000L) {
  if (!identical(dtype, "auto")) {
    return(match.arg(dtype, c("uint32", "float32", "float64")))
  }
  if (total_len <= 0) {
    return("uint32")
  }
  info <- disk_h5_ds_type_info(ds)
  if (isTRUE(info$is_uint32_native)) {
    return("uint32")
  }
  need <- "uint32"
  s <- 1
  while (s <= total_len) {
    e <- min(total_len, s + slab_size - 1)
    need <- disk_h5_update_dtype(ds[seq.int(s, e)], need)
    if (identical(need, "float64")) {
      return("float64")
    }
    s <- e + 1
  }
  need
}

disk_h5_infer_dtype_dense <- function(ds, n_cells, dtype, chunk_cols = 4096L) {
  if (!identical(dtype, "auto")) {
    return(match.arg(dtype, c("uint32", "float32", "float64")))
  }
  if (n_cells <= 0L) {
    return("uint32")
  }
  info <- disk_h5_ds_type_info(ds)
  if (isTRUE(info$is_uint32_native)) {
    return("uint32")
  }
  need <- "uint32"
  for (s in seq.int(1L, n_cells, by = chunk_cols)) {
    e <- min(n_cells, s + chunk_cols - 1L)
    need <- disk_h5_update_dtype(ds[, s:e, drop = FALSE], need)
    if (identical(need, "float64")) {
      return("float64")
    }
  }
  need
}

disk_h5_validate_indptr <- function(
  indptr,
  n_ptrs,
  indices_ds,
  data_ds,
  fn_label
) {
  if (
    length(indptr) != n_ptrs + 1L ||
      any(!is.finite(indptr)) ||
      indptr[[1L]] != 0 ||
      any(diff(indptr) < 0) ||
      any(indptr != trunc(indptr))
  ) {
    thisutils::log_message(
      "{.fn {fn_label}}: invalid or non-monotonic {.field indptr}",
      message_type = "error"
    )
  }
  total_nnz <- indptr[[n_ptrs + 1L]]
  idx_len <- as.numeric(indices_ds$dims[[1L]])
  dat_len <- as.numeric(data_ds$dims[[1L]])
  if (total_nnz > idx_len || total_nnz > dat_len) {
    thisutils::log_message(
      "{.fn {fn_label}}: {.field indptr} total ({total_nnz}) exceeds dataset length",
      message_type = "error"
    )
  }
  total_nnz
}

disk_h5_canonicalize_csc_chunk <- function(
  p_local,
  i_local,
  x_local,
  nrow,
  ncol_chunk,
  fn_label
) {
  if (length(i_local) > 0L) {
    if (anyNA(i_local) || any(i_local < 0L | i_local >= nrow)) {
      thisutils::log_message(
        "{.fn {fn_label}}: sparse row index out of bounds [0, {nrow})",
        message_type = "error"
      )
    }
    if (length(i_local) > 1L) {
      bad <- which(diff(i_local) <= 0L)
      if (length(bad) > 0L) {
        col_ends <- p_local[-1L]
        if (any(!(bad %in% col_ends))) {
          col_id <- rep.int(seq_len(ncol_chunk), diff(p_local))
          sp <- Matrix::sparseMatrix(
            i = i_local + 1L,
            j = col_id,
            x = x_local,
            dims = c(nrow, ncol_chunk),
            repr = "C"
          )
          return(list(
            p = sp@p,
            i = sp@i,
            x = sp@x,
            ncol = as.integer(ncol_chunk)
          ))
        }
      }
    }
  }
  list(
    p = p_local,
    i = i_local,
    x = x_local,
    ncol = as.integer(ncol_chunk)
  )
}

disk_h5_stream_csc <- function(
  writer,
  indptr,
  indices_ds,
  data_ds,
  nrow,
  ncol,
  chunk_cols,
  n_threads,
  fn_label,
  max_chunk_nnz = 100000000
) {
  if (ncol <= 0L) {
    return(invisible(NULL))
  }
  s <- 1L
  while (s <= ncol) {
    e_max <- min(ncol, s + chunk_cols - 1L)
    nz_start <- indptr[[s]]
    e <- e_max
    if (indptr[[e + 1L]] - nz_start > max_chunk_nnz) {
      while (e > s && indptr[[e + 1L]] - nz_start > max_chunk_nnz) {
        e <- s + as.integer((e - s) %/% 2L)
      }
    }
    nz_end <- indptr[[e + 1L]]
    if (nz_end - nz_start > .Machine$integer.max) {
      thisutils::log_message(
        "{.fn {fn_label}}: single column exceeds 32-bit CSC chunk limit",
        message_type = "error"
      )
    }
    p_slice <- indptr[s:(e + 1L)]
    p_local <- as.integer(p_slice - nz_start)
    if (nz_end > nz_start) {
      slab_idx <- seq.int(nz_start + 1, nz_end)
      i_local <- as.integer(indices_ds[slab_idx])
      x_local <- as.numeric(data_ds[slab_idx])
    } else {
      i_local <- integer(0L)
      x_local <- numeric(0L)
    }
    chunk_obj <- disk_h5_canonicalize_csc_chunk(
      p_local = p_local,
      i_local = i_local,
      x_local = x_local,
      nrow = nrow,
      ncol_chunk = as.integer(e - s + 1L),
      fn_label = fn_label
    )
    append_disk_matrix(writer, chunk_obj, cores = n_threads)
    s <- e + 1L
  }
  invisible(NULL)
}

#' @rdname disk-import
#' @md
#' @param group Optional HDF5 top-level group name inside a CSC `.h5` file
#'   (`NULL` auto-detects `"matrix"` or the first group).
#' @param chunk_cols Positive integer number of columns streamed per HDF5 slab.
#'   Default is `16384L`.
#' @export
import_10x_h5 <- function(
  path,
  out_dir,
  group = NULL,
  dtype = c("auto", "uint32", "float32", "float64"),
  block_cols = 128L,
  chunk_cols = 16384L,
  overwrite = FALSE,
  cores = NULL
) {
  thisutils::check_r("hdf5r", install = FALSE, strict = TRUE, verbose = FALSE)
  h5file_cls <- thisutils::get_namespace_fun("hdf5r", "H5File")
  dtype <- match.arg(dtype)
  block_cols <- validate_block_cols(block_cols)
  chunk_cols <- validate_block_cols(chunk_cols)
  if (!file.exists(path)) {
    thisutils::log_message(
      "10x HDF5 file does not exist: {.path {path}}",
      message_type = "error"
    )
  }

  h5 <- h5file_cls$new(normalizePath(path, mustWork = TRUE), mode = "r")
  on.exit(h5$close_all(), add = TRUE)
  top_names <- names(h5)
  grp_name <- if (!is.null(group)) {
    if (!h5$exists(group)) {
      thisutils::log_message(
        "HDF5 group {.val {group}} not found in {.path {path}}",
        message_type = "error"
      )
    }
    group
  } else if ("matrix" %in% top_names) {
    "matrix"
  } else if (length(top_names) > 0L) {
    top_names[[1L]]
  } else {
    thisutils::log_message(
      "No HDF5 groups found in {.path {path}}",
      message_type = "error"
    )
  }
  grp <- h5[[grp_name]]
  for (req_ds in c("shape", "indptr", "indices", "data")) {
    if (!grp$exists(req_ds)) {
      thisutils::log_message(
        "{.fn import_10x_h5}: missing dataset {.field {req_ds}} in group {.val {grp_name}}",
        message_type = "error"
      )
    }
  }
  shp <- as.numeric(grp[["shape"]]$read())
  if (
    length(shp) != 2L ||
      any(!is.finite(shp)) ||
      any(shp < 0) ||
      any(shp > .Machine$integer.max) ||
      any(shp != trunc(shp))
  ) {
    thisutils::log_message(
      "{.fn import_10x_h5}: invalid {.field shape} dataset",
      message_type = "error"
    )
  }
  nr <- as.integer(shp[[1L]])
  nc <- as.integer(shp[[2L]])
  indptr <- as.numeric(grp[["indptr"]]$read())
  indices_ds <- grp[["indices"]]
  data_ds <- grp[["data"]]
  total_nnz <- disk_h5_validate_indptr(
    indptr,
    nc,
    indices_ds,
    data_ds,
    "import_10x_h5"
  )

  rn <- if (grp$exists("features") && grp[["features"]]$exists("name")) {
    make.unique(as.character(disk_h5_read_vec(grp[["features"]][["name"]])))
  } else if (grp$exists("features") && grp[["features"]]$exists("id")) {
    make.unique(as.character(disk_h5_read_vec(grp[["features"]][["id"]])))
  } else if (grp$exists("gene_names")) {
    make.unique(as.character(disk_h5_read_vec(grp[["gene_names"]])))
  } else if (grp$exists("genes")) {
    make.unique(as.character(disk_h5_read_vec(grp[["genes"]])))
  } else {
    character(0L)
  }
  cn <- if (grp$exists("barcodes")) {
    as.character(disk_h5_read_vec(grp[["barcodes"]]))
  } else {
    character(0L)
  }

  dt_use <- disk_h5_infer_dtype_1d(data_ds, total_nnz, dtype)

  stage <- disk_prepare_atomic_dir(out_dir, overwrite = overwrite)
  success <- FALSE
  writer <- NULL
  on.exit(
    if (!success && dir.exists(stage$write_path)) {
      if (!is.null(writer)) {
        writer <- NULL
        gc(FALSE)
      }
      unlink(stage$write_path, recursive = TRUE, force = TRUE)
    },
    add = TRUE
  )

  writer <- open_disk_matrix_writer(
    stage$write_path,
    nrow = nr,
    dtype = dt_use,
    block_cols = block_cols,
    overwrite = TRUE
  )
  n_threads <- resolve_disk_cores(cores)
  disk_h5_stream_csc(
    writer = writer,
    indptr = indptr,
    indices_ds = indices_ds,
    data_ds = data_ds,
    nrow = nr,
    ncol = nc,
    chunk_cols = chunk_cols,
    n_threads = n_threads,
    fn_label = "import_10x_h5"
  )
  disk_writer_finalize_impl(writer$xptr, rn, cn)
  if (grp$exists("features") && grp[["features"]]$exists("feature_type")) {
    types <- as.character(disk_h5_read_vec(grp[["features"]][["feature_type"]]))
    if (
      length(types) != nr ||
        anyNA(types) ||
        any(!nzchar(types)) ||
        any(grepl("[\r\n]", types))
    ) {
      stop("Invalid 10x feature_type metadata.", call. = FALSE)
    }
    writeLines(types, file.path(stage$write_path, "feature_types.txt"))
  }
  disk_commit_atomic_dir(stage)
  success <- TRUE
  open_disk_matrix(out_dir)
}

disk_h5ad_read_index <- function(grp) {
  if (is.null(grp)) {
    return(character(0L))
  }
  if (inherits(grp, "H5D")) {
    df <- tryCatch(grp$read(), error = function(e) NULL)
    if (is.data.frame(df)) {
      for (col_nm in c("_index", "index")) {
        if (col_nm %in% names(df)) {
          return(as.character(df[[col_nm]]))
        }
      }
    }
    return(character(0L))
  }
  idx_col <- tryCatch(
    grp$attr_exists("_index"),
    error = function(e) FALSE
  )
  idx_name <- if (isTRUE(idx_col)) {
    as.character(grp$attr_open("_index")$read())[[1L]]
  } else if (grp$exists("_index")) {
    "_index"
  } else if (grp$exists("index")) {
    "index"
  } else {
    NULL
  }
  if (!is.null(idx_name) && grp$exists(idx_name)) {
    return(as.character(disk_h5_read_vec(grp[[idx_name]])))
  }
  character(0L)
}

#' @rdname disk-import
#' @md
#' @param layer Matrix dataset or group path inside `.h5ad` (e.g., `"X"`,
#'   `"raw/X"`, or `"layers/counts"`). Default is `"X"`.
#' @param chunk_cells Positive integer number of columns streamed per slab for
#'   [import_h5ad()]. Default is `16384L`.
#' @export
import_h5ad <- function(
  path,
  out_dir,
  layer = "X",
  dtype = c("auto", "uint32", "float32", "float64"),
  block_cols = 128L,
  chunk_cells = 16384L,
  overwrite = FALSE,
  cores = NULL
) {
  thisutils::check_r("hdf5r", install = FALSE, strict = TRUE, verbose = FALSE)
  h5file_cls <- thisutils::get_namespace_fun("hdf5r", "H5File")
  dtype <- match.arg(dtype)
  block_cols <- validate_block_cols(block_cols)
  chunk_cells <- validate_block_cols(chunk_cells)
  if (!file.exists(path)) {
    thisutils::log_message(
      "AnnData file does not exist: {.path {path}}",
      message_type = "error"
    )
  }

  h5 <- h5file_cls$new(normalizePath(path, mustWork = TRUE), mode = "r")
  on.exit(h5$close_all(), add = TRUE)
  if (!h5$exists(layer)) {
    thisutils::log_message(
      "Layer {.val {layer}} not found in {.path {path}}",
      message_type = "error"
    )
  }
  x_obj <- h5[[layer]]
  var_grp <- if (startsWith(layer, "raw/") && h5$exists("raw/var")) {
    h5[["raw/var"]]
  } else if (h5$exists("var")) {
    h5[["var"]]
  } else {
    NULL
  }
  obs_grp <- if (h5$exists("obs")) h5[["obs"]] else NULL
  rn <- disk_h5ad_read_index(var_grp)
  if (length(rn) > 0L) {
    rn <- make.unique(rn)
  }
  cn <- disk_h5ad_read_index(obs_grp)

  is_group <- inherits(x_obj, "H5Group")
  enc_type <- if (is_group && x_obj$attr_exists("encoding-type")) {
    as.character(x_obj$attr_open("encoding-type")$read())[[1L]]
  } else if (is_group) {
    "csr_matrix"
  } else {
    "array"
  }

  stage <- disk_prepare_atomic_dir(out_dir, overwrite = overwrite)
  success <- FALSE
  writer <- NULL
  on.exit(
    if (!success && dir.exists(stage$write_path)) {
      if (!is.null(writer)) {
        writer <- NULL
        gc(FALSE)
      }
      unlink(stage$write_path, recursive = TRUE, force = TRUE)
    },
    add = TRUE
  )
  n_threads <- resolve_disk_cores(cores)

  if (identical(enc_type, "csr_matrix")) {
    for (req_ds in c("indptr", "indices", "data")) {
      if (!x_obj$exists(req_ds)) {
        thisutils::log_message(
          "{.fn import_h5ad}: missing dataset {.field {req_ds}} in {.val {layer}}",
          message_type = "error"
        )
      }
    }
    shp <- if (x_obj$attr_exists("shape")) {
      as.numeric(x_obj$attr_open("shape")$read())
    } else {
      c(length(cn), length(rn))
    }
    if (
      length(shp) != 2L ||
        any(!is.finite(shp)) ||
        any(shp < 0) ||
        any(shp > .Machine$integer.max) ||
        any(shp != trunc(shp))
    ) {
      thisutils::log_message(
        "{.fn import_h5ad}: invalid sparse {.field shape} attribute",
        message_type = "error"
      )
    }
    n_cells <- as.integer(shp[[1L]])
    n_genes <- as.integer(shp[[2L]])
    indptr <- as.numeric(x_obj[["indptr"]]$read())
    indices_ds <- x_obj[["indices"]]
    data_ds <- x_obj[["data"]]
    total_nnz <- disk_h5_validate_indptr(
      indptr,
      n_cells,
      indices_ds,
      data_ds,
      "import_h5ad"
    )
    dt_use <- disk_h5_infer_dtype_1d(data_ds, total_nnz, dtype)

    writer <- open_disk_matrix_writer(
      stage$write_path,
      nrow = n_genes,
      dtype = dt_use,
      block_cols = block_cols,
      overwrite = TRUE
    )
    disk_h5_stream_csc(
      writer = writer,
      indptr = indptr,
      indices_ds = indices_ds,
      data_ds = data_ds,
      nrow = n_genes,
      ncol = n_cells,
      chunk_cols = chunk_cells,
      n_threads = n_threads,
      fn_label = "import_h5ad"
    )
    if (length(rn) != n_genes) {
      rn <- character(0L)
    }
    if (length(cn) != n_cells) {
      cn <- character(0L)
    }
    disk_writer_finalize_impl(writer$xptr, rn, cn)
  } else if (identical(enc_type, "csc_matrix")) {
    for (req_ds in c("indptr", "indices", "data")) {
      if (!x_obj$exists(req_ds)) {
        thisutils::log_message(
          "{.fn import_h5ad}: missing dataset {.field {req_ds}} in {.val {layer}}",
          message_type = "error"
        )
      }
    }
    shp <- if (x_obj$attr_exists("shape")) {
      as.numeric(x_obj$attr_open("shape")$read())
    } else {
      c(length(cn), length(rn))
    }
    if (
      length(shp) != 2L ||
        any(!is.finite(shp)) ||
        any(shp < 0) ||
        any(shp > .Machine$integer.max) ||
        any(shp != trunc(shp))
    ) {
      thisutils::log_message(
        "{.fn import_h5ad}: invalid sparse {.field shape} attribute",
        message_type = "error"
      )
    }
    n_cells <- as.integer(shp[[1L]])
    n_genes <- as.integer(shp[[2L]])
    indptr <- as.numeric(x_obj[["indptr"]]$read())
    indices_ds <- x_obj[["indices"]]
    data_ds <- x_obj[["data"]]
    total_nnz <- disk_h5_validate_indptr(
      indptr,
      n_genes,
      indices_ds,
      data_ds,
      "import_h5ad"
    )
    dt_use <- disk_h5_infer_dtype_1d(data_ds, total_nnz, dtype)

    writer <- open_disk_matrix_writer(
      stage$write_path,
      nrow = n_genes,
      dtype = dt_use,
      block_cols = block_cols,
      overwrite = TRUE
    )
    if (n_cells > 0L) {
      stripe_cols <- min(
        n_cells,
        max(
          1L,
          min(
            chunk_cells,
            as.integer(ceiling(n_cells / max(1, ceiling(total_nnz / 40000000))))
          )
        )
      )
      gene_slab_nnz <- 4000000
      for (c_lo in seq.int(1L, n_cells, by = stripe_cols)) {
        c_hi <- min(n_cells, c_lo + stripe_cols - 1L)
        n_scols <- as.integer(c_hi - c_lo + 1L)
        if (total_nnz == 0 || n_genes == 0L) {
          append_disk_matrix(
            writer,
            list(
              p = integer(n_scols + 1L),
              i = integer(0L),
              x = numeric(0L),
              ncol = n_scols
            ),
            cores = n_threads
          )
          next
        }
        g_parts <- list()
        c_parts <- list()
        x_parts <- list()
        part_k <- 0L
        g_s <- 1L
        while (g_s <= n_genes) {
          g_e <- g_s
          nz_s <- indptr[[g_s]]
          while (
            g_e < n_genes &&
              indptr[[g_e + 2L]] - nz_s <= gene_slab_nnz
          ) {
            g_e <- g_e + 1L
          }
          nz_e <- indptr[[g_e + 1L]]
          if (nz_e > nz_s) {
            slab_idx <- seq.int(nz_s + 1, nz_e)
            c_idx <- as.integer(indices_ds[slab_idx])
            if (anyNA(c_idx) || any(c_idx < 0L | c_idx >= n_cells)) {
              thisutils::log_message(
                "{.fn import_h5ad}: sparse cell index out of bounds [0, {n_cells})",
                message_type = "error"
              )
            }
            keep <- c_idx >= (c_lo - 1L) & c_idx <= (c_hi - 1L)
            if (any(keep)) {
              g_counts <- as.integer(diff(indptr[g_s:(g_e + 1L)]))
              g_ids <- rep.int(seq.int(g_s, g_e), g_counts)
              vals <- as.numeric(data_ds[slab_idx])
              part_k <- part_k + 1L
              g_parts[[part_k]] <- g_ids[keep]
              c_parts[[part_k]] <- c_idx[keep] - (c_lo - 1L) + 1L
              x_parts[[part_k]] <- vals[keep]
            }
          }
          g_s <- g_e + 1L
        }
        if (part_k == 0L) {
          append_disk_matrix(
            writer,
            list(
              p = integer(n_scols + 1L),
              i = integer(0L),
              x = numeric(0L),
              ncol = n_scols
            ),
            cores = n_threads
          )
        } else {
          sub <- Matrix::sparseMatrix(
            i = unlist(g_parts, use.names = FALSE),
            j = unlist(c_parts, use.names = FALSE),
            x = unlist(x_parts, use.names = FALSE),
            dims = c(n_genes, n_scols),
            repr = "C"
          )
          append_disk_matrix(writer, sub, cores = n_threads)
        }
      }
    }
    if (length(rn) != n_genes) {
      rn <- character(0L)
    }
    if (length(cn) != n_cells) {
      cn <- character(0L)
    }
    disk_writer_finalize_impl(writer$xptr, rn, cn)
  } else if (identical(enc_type, "array")) {
    dims <- as.integer(x_obj$dims)
    if (length(dims) != 2L || anyNA(dims) || any(dims < 0L)) {
      thisutils::log_message(
        "{.fn import_h5ad}: dense layer {.val {layer}} must be a 2D array",
        message_type = "error"
      )
    }
    n_genes <- dims[[1L]]
    n_cells <- dims[[2L]]
    dt_use <- disk_h5_infer_dtype_dense(x_obj, n_cells, dtype)
    writer <- open_disk_matrix_writer(
      stage$write_path,
      nrow = n_genes,
      dtype = dt_use,
      block_cols = block_cols,
      overwrite = TRUE
    )
    if (n_cells > 0L) {
      for (s in seq.int(1L, n_cells, by = chunk_cells)) {
        e <- min(n_cells, s + chunk_cells - 1L)
        slab <- matrix(
          as.numeric(x_obj[, s:e, drop = FALSE]),
          nrow = n_genes,
          ncol = as.integer(e - s + 1L)
        )
        append_disk_matrix(writer, slab, cores = n_threads)
      }
    }
    if (length(rn) != n_genes) {
      rn <- character(0L)
    }
    if (length(cn) != n_cells) {
      cn <- character(0L)
    }
    disk_writer_finalize_impl(writer$xptr, rn, cn)
  } else {
    thisutils::log_message(
      "Unsupported {.file h5ad} encoding-type {.val {enc_type}}; expected {.val csr_matrix}, {.val csc_matrix}, or dense {.val array}",
      message_type = "error"
    )
  }

  disk_commit_atomic_dir(stage)
  success <- TRUE
  open_disk_matrix(out_dir)
}

#' @title Merge multiple `DiskMatrix` or sparse matrices into one `DiskMatrix`
#'
#' @description
#' Stream-concatenate multiple `DiskMatrix` objects, directory paths, or
#' in-memory sparse matrices column-wise into a single unified `DiskMatrix`
#' directory under bounded memory, aligning rows by union or intersection. Automatic storage uses float64 for mixed storage types or transformed inputs.
#'
#' @md
#' @param matrices Non-empty list of `DiskMatrix` objects, directory paths, or
#'   sparse/dense matrices.
#' @param out_dir Output directory path for the merged `DiskMatrix`.
#' @param align_features Row alignment rule: `"union"` or `"intersect"`.
#' @param add_cell_ids Optional character vector of per-input column name
#'   prefixes (same length as `matrices`).
#' @param dtype Storage type (`"auto"`, `"uint32"`, `"float32"`, or `"float64"`).
#' @param block_cols Positive integer number of columns per block.
#'   Default is `128L`.
#' @param chunk_cols Positive integer columns streamed per chunk.
#'   Default is `16384L`.
#' @param overwrite Logical; overwrite an existing directory at `out_dir`.
#' @param cores Optional integer number of CPU threads.
#'
#' @return A `DiskMatrix` referencing `out_dir`.
#'
#' @seealso [write_disk_matrix()], [open_disk_matrix()]
#' @export
#' @examples
#' x1 <- Matrix::rsparsematrix(15, 20, density = 0.25)
#' x1@x <- round(abs(x1@x) * 5) + 1
#' rownames(x1) <- paste0("G", 1:15)
#' colnames(x1) <- paste0("C", 1:20)
#' x2 <- x1[3:15, 1:10]
#' d1 <- tempfile("m1_")
#' d2 <- tempfile("m2_")
#' dm1 <- write_disk_matrix(x1, d1, overwrite = TRUE)
#' dm2 <- write_disk_matrix(x2, d2, overwrite = TRUE)
#' d_out <- tempfile("merged_")
#' dm <- merge_disk_matrices(
#'   list(dm1, dm2),
#'   d_out,
#'   add_cell_ids = c("S1", "S2"),
#'   overwrite = TRUE
#' )
#' dim(dm)
#' unlink(c(d1, d2, d_out), recursive = TRUE)
merge_disk_matrices <- function(
  matrices,
  out_dir,
  align_features = c("union", "intersect"),
  add_cell_ids = NULL,
  dtype = c("auto", "uint32", "float32", "float64"),
  block_cols = 128L,
  chunk_cols = 16384L,
  overwrite = FALSE,
  cores = NULL
) {
  align_features <- match.arg(align_features)
  dtype <- match.arg(dtype)
  block_cols <- validate_block_cols(block_cols)
  chunk_cols <- validate_block_cols(chunk_cols)
  if (!is.list(matrices) || length(matrices) == 0L) {
    thisutils::log_message(
      "{.arg matrices} must be a non-empty list",
      message_type = "error"
    )
  }
  if (!is.null(add_cell_ids) && length(add_cell_ids) != length(matrices)) {
    thisutils::log_message(
      "Length of {.arg add_cell_ids} must match length of {.arg matrices}",
      message_type = "error"
    )
  }

  objs <- lapply(matrices, function(m) {
    if (is.character(m) && length(m) == 1L) open_disk_matrix(m) else m
  })
  rn_list <- lapply(objs, rownames)
  has_rn <- vapply(rn_list, function(r) !is.null(r), logical(1L))
  if (any(has_rn) && !all(has_rn)) {
    thisutils::log_message(
      "All inputs to {.fn merge_disk_matrices} must either have {.fn rownames} or none",
      message_type = "error"
    )
  }
  target_rn <- if (all(has_rn)) {
    if (identical(align_features, "union")) {
      unique(unlist(rn_list, use.names = FALSE))
    } else {
      Reduce(intersect, rn_list)
    }
  } else {
    nrows <- vapply(objs, nrow, integer(1L))
    if (length(unique(nrows)) != 1L) {
      thisutils::log_message(
        "Unnamed inputs to {.fn merge_disk_matrices} must have identical {.fn nrow}",
        message_type = "error"
      )
    }
    character(0L)
  }
  if (all(has_rn) && !length(target_rn)) {
    stop("No features remain after alignment")
  }
  target_nrow <- if (length(target_rn) > 0L) {
    length(target_rn)
  } else {
    nrow(objs[[1L]])
  }

  merge_width <- function(m) {
    min(chunk_cols, max(1, floor(2^24 / max(1, nrow(m)))))
  }
  dt_use <- if (identical(dtype, "auto")) {
    dtypes <- vapply(
      objs,
      function(m) {
        if (inherits(m, "DiskMatrix")) {
          if (identical(m@transform, "none")) m@dtype else "float64"
        } else {
          if (!ncol(m)) {
            return("uint32")
          }
          width <- merge_width(m)
          for (start in seq.int(1, ncol(m), by = width)) {
            end <- min(ncol(m), start + as.double(width) - 1)
            block <- m[, start:end, drop = FALSE]
            if (!is.matrix(block)) {
              block <- as_dgc_matrix(block)
            }
            if (disk_infer_dtype(block, "auto") != "uint32") return("float64")
          }
          "uint32"
        }
      },
      character(1L)
    )
    if ("float64" %in% dtypes || length(unique(dtypes)) > 1L) {
      "float64"
    } else if ("float32" %in% dtypes) {
      "float32"
    } else {
      "uint32"
    }
  } else {
    dtype
  }

  stage <- disk_prepare_atomic_dir(out_dir, overwrite = overwrite)
  success <- FALSE
  writer <- NULL
  on.exit(
    if (!success && dir.exists(stage$write_path)) {
      if (!is.null(writer)) {
        writer <- NULL
        gc(FALSE)
      }
      unlink(stage$write_path, recursive = TRUE, force = TRUE)
    },
    add = TRUE
  )

  writer <- open_disk_matrix_writer(
    stage$write_path,
    nrow = target_nrow,
    dtype = dt_use,
    block_cols = block_cols,
    overwrite = TRUE
  )
  n_threads <- resolve_disk_cores(cores)
  all_cn <- list()
  any_cn <- FALSE

  for (idx in seq_along(objs)) {
    m <- objs[[idx]]
    nc <- ncol(m)
    cn_i <- colnames(m)
    if (!is.null(cn_i)) {
      any_cn <- TRUE
    } else if (nc > 0L) {
      cn_i <- paste0("Cell", seq_len(nc))
    } else {
      cn_i <- character(0L)
    }
    if (!is.null(add_cell_ids) && length(cn_i) > 0L) {
      cn_i <- paste0(add_cell_ids[[idx]], "_", cn_i)
    }
    all_cn[[idx]] <- cn_i
    if (nc == 0L) {
      next
    }

    rn_i <- rownames(m)
    row_map <- if (length(target_rn) > 0L) {
      match(rn_i, target_rn)
    } else {
      seq_len(target_nrow)
    }
    same_order <- identical(row_map, seq_len(target_nrow))

    width <- merge_width(m)
    if (!same_order) {
      source_rows <- order(row_map, na.last = NA)
      target_rows <- row_map[source_rows]
      duplicates <- anyDuplicated(target_rows) > 0L
    }
    for (s in seq.int(1, nc, by = width)) {
      e <- min(nc, s + as.double(width) - 1)
      sub <- if (inherits(m, "DiskMatrix")) {
        methods::as(m[, s:e, drop = FALSE], "dgCMatrix")
      } else {
        as_dgc_matrix(m[, s:e, drop = FALSE])
      }
      if (!same_order) {
        sub <- sub[source_rows, , drop = FALSE]
        mapped <- target_rows[sub@i + 1L] - 1L
        if (duplicates) {
          sub <- Matrix::sparseMatrix(
            i = mapped,
            p = sub@p,
            x = sub@x,
            index1 = FALSE,
            dims = c(target_nrow, ncol(sub)),
            repr = "C"
          )
        } else {
          sub@Dimnames <- list(NULL, NULL)
          sub@Dim[1L] <- as.integer(target_nrow)
          sub@i <- mapped
        }
      }
      append_disk_matrix(writer, sub, cores = n_threads)
    }
  }

  final_cn <- if (any_cn || !is.null(add_cell_ids)) {
    make.unique(unlist(all_cn, use.names = FALSE))
  } else {
    character(0L)
  }
  disk_writer_finalize_impl(writer$xptr, target_rn, final_cn)
  disk_commit_atomic_dir(stage)
  success <- TRUE
  open_disk_matrix(out_dir)
}

#' @title Relocate `DiskMatrix` backing paths and convert assay layers
#'
#' @description
#' `relocate_disk_matrix()` updates the backing directory path of a
#' `DiskMatrix` (or container holding `DiskMatrix` layers) after moving files
#' across directories or machines. Copy the entire directory including store.id. New stores verify identity and ordered axes. Legacy stores require the original directory for a file comparison before moving. `as_disk_seurat()` persists selected matrix
#' layers to disk as `DiskMatrix` objects to reduce in-memory footprint.
#'
#' @md
#' @param object A container object supporting assay layers.
#' @param path Directory path for storing converted `DiskMatrix` layers (or the
#'   new target path in [relocate_disk_matrix()]).
#' @param assay Optional assay name (`NULL` uses the default assay).
#' @param layers Character vector of layer names to convert. Default is
#'   `"counts"`.
#' @param dtype Storage type (`"auto"`, `"uint32"`, `"float32"`, or `"float64"`).
#' @param block_cols Positive integer number of columns per block.
#'   Default is `128L`.
#' @param overwrite Logical; overwrite existing layer directories under `path`.
#' @param cores Optional integer number of CPU threads.
#'
#' @return The updated object (or updated `DiskMatrix` for
#'   `relocate_disk_matrix()` on a `DiskMatrix`).
#'
#' @seealso [write_disk_matrix()], [open_disk_matrix()]
#' @name disk-seurat-helpers
#' @rdname disk-seurat-helpers
#' @export
#' @examples
#' x <- Matrix::rsparsematrix(15, 20, density = 0.25)
#' x@x <- round(abs(x@x) * 5) + 1
#' d1 <- tempfile("reloc1_")
#' d2 <- tempfile("reloc2_")
#' dm <- write_disk_matrix(x, d1, overwrite = TRUE)
#' file.rename(d1, d2)
#' dm2 <- relocate_disk_matrix(dm, d2)
#' dim(dm2)
#' unlink(d2, recursive = TRUE)
as_disk_seurat <- function(
  object,
  path,
  assay = NULL,
  layers = "counts",
  dtype = c("auto", "uint32", "float32", "float64"),
  block_cols = 128L,
  overwrite = FALSE,
  cores = NULL
) {
  thisutils::check_r(
    "SeuratObject",
    install = FALSE,
    strict = TRUE,
    verbose = FALSE
  )
  default_assay_fn <- thisutils::get_namespace_fun(
    "SeuratObject",
    "DefaultAssay"
  )
  layers_fn <- thisutils::get_namespace_fun("SeuratObject", "Layers")
  layer_data_fn <- thisutils::get_namespace_fun("SeuratObject", "LayerData")
  dtype <- match.arg(dtype)
  block_cols <- validate_block_cols(block_cols)

  assay_name <- assay %||% default_assay_fn(object)
  assay_obj <- object[[assay_name]]
  if (!inherits(assay_obj, "Assay5")) {
    thisutils::log_message(
      "{.fn as_disk_seurat} requires a {.cls SeuratObject} {.cls Assay5} assay",
      message_type = "error"
    )
  }
  avail <- layers_fn(assay_obj)
  target_layers <- intersect(as.character(layers), avail)
  if (length(target_layers) == 0L) {
    thisutils::log_message(
      "None of the requested layers ({.val {layers}}) exist in assay {.val {assay_name}}",
      message_type = "error"
    )
  }

  dir.create(path, recursive = TRUE, showWarnings = FALSE)
  for (ly in target_layers) {
    mat <- layer_data_fn(assay_obj, layer = ly)
    if (inherits(mat, "DiskMatrix")) {
      next
    }
    ly_dir <- file.path(path, paste0(assay_name, "_", ly))
    dm <- write_disk_matrix(
      mat,
      path = ly_dir,
      dtype = dtype,
      block_cols = block_cols,
      overwrite = overwrite,
      cores = cores
    )
    dimnames(dm) <- NULL
    methods::slot(assay_obj, "layers")[[ly]] <- dm
    rm(mat)
  }
  methods::validObject(assay_obj)
  object[[assay_name]] <- assay_obj
  invisible(gc(FALSE))
  object
}

#' @rdname disk-seurat-helpers
#' @md
#' @param x A `DiskMatrix` (or container holding `DiskMatrix` layers) whose
#'   backing directory moved.
#' @export
relocate_disk_matrix <- function(x, path, assay = NULL) {
  if (inherits(x, "DiskMatrix")) {
    if (!dir.exists(path)) {
      thisutils::log_message(
        "Target directory does not exist: {.path {path}}",
        message_type = "error"
      )
    }
    fresh <- open_disk_matrix(path)
    if (
      !identical(fresh@base_dim, x@base_dim) ||
        !identical(fresh@dtype, x@dtype)
    ) {
      thisutils::log_message(
        "Relocated directory {.path {path}} does not match original dimensions or dtype",
        message_type = "error"
      )
    }
    id <- attr(x, "store_id", exact = TRUE)
    if (!is.null(id)) {
      if (
        !identical(id, attr(fresh, "store_id", exact = TRUE)) ||
          !identical(id[[2L]], disk_axis_id(fresh@path))
      ) {
        stop(
          "Relocation requires the same DiskMatrix store and ordered axes.",
          call. = FALSE
        )
      }
    } else {
      files <- c(
        "header.bin",
        "data.bin",
        "colnnz.bin",
        "rownames.txt",
        "colnames.txt"
      )
      original <- file.path(x@path, files)
      copy <- file.path(fresh@path, files)
      if (
        !all(file.exists(original[1:3])) ||
          !identical(
            unname(tools::md5sum(original)),
            unname(tools::md5sum(copy))
          )
      ) {
        stop(
          "Cannot verify legacy DiskMatrix relocation. Keep the original directory available while relocating.",
          call. = FALSE
        )
      }
    }
    x@path <- fresh@path
    return(x)
  }

  if (inherits(x, "Seurat")) {
    thisutils::check_r(
      "SeuratObject",
      install = FALSE,
      strict = TRUE,
      verbose = FALSE
    )
    assays_fn <- thisutils::get_namespace_fun("SeuratObject", "Assays")
    assay_names <- if (is.null(assay)) assays_fn(x) else as.character(assay)
    for (an in assay_names) {
      aobj <- x[[an]]
      if (!inherits(aobj, "Assay5") || !methods::.hasSlot(aobj, "layers")) {
        next
      }
      lys <- methods::slot(aobj, "layers")
      changed <- FALSE
      for (ly in names(lys)) {
        if (!inherits(lys[[ly]], "DiskMatrix")) {
          next
        }
        new_p <- if (is.list(path) || length(path) > 1L) {
          if (ly %in% names(path)) {
            path[[ly]]
          } else {
            file.path(path[[1L]], basename(lys[[ly]]@path))
          }
        } else if (file.exists(file.path(path, "header.bin"))) {
          path
        } else {
          cand <- file.path(path, basename(lys[[ly]]@path))
          if (dir.exists(cand)) cand else path
        }
        lys[[ly]] <- relocate_disk_matrix(lys[[ly]], new_p)
        changed <- TRUE
      }
      if (changed) {
        methods::slot(aobj, "layers") <- lys
        x[[an]] <- aobj
      }
    }
    return(x)
  }

  thisutils::log_message(
    "{.fn relocate_disk_matrix} requires a {.cls DiskMatrix} or {.cls Seurat} object",
    message_type = "error"
  )
}
