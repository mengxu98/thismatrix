disk_resolve_index <- function(idx, n, names_vec) {
  if (missing(idx) || is.null(idx)) {
    return(seq_len(n))
  }
  if (is.logical(idx)) {
    if (length(idx) == 0L) {
      return(integer(0L))
    }
    idx <- rep_len(idx, n)
    return(which(idx & !is.na(idx)))
  }
  if (is.character(idx)) {
    if (is.null(names_vec)) {
      thisutils::log_message(
        "Cannot subset {.cls DiskMatrix} by character without dimnames",
        message_type = "error"
      )
    }
    m <- match(idx, names_vec)
    if (anyNA(m)) {
      thisutils::log_message(
        "Character subset on {.cls DiskMatrix} contains unknown names",
        message_type = "error"
      )
    }
    return(as.integer(m))
  }
  idx <- as.integer(idx)
  if (length(idx) == 0L) {
    return(integer(0L))
  }
  if (anyNA(idx)) {
    thisutils::log_message(
      "{.val NA} subscripts are not supported for {.cls DiskMatrix}",
      message_type = "error"
    )
  }
  if (all(idx <= 0L)) {
    neg <- -idx[idx < 0L]
    if (length(neg) == 0L) {
      return(integer())
    }
    return(setdiff(seq_len(n), neg))
  }
  if (any(idx < 0L)) {
    thisutils::log_message(
      "Cannot mix positive and negative subscripts for {.cls DiskMatrix}",
      message_type = "error"
    )
  }
  idx <- idx[idx > 0L]
  if (any(idx > n)) {
    thisutils::log_message(
      "Subscript out of bounds for {.cls DiskMatrix}",
      message_type = "error"
    )
  }
  idx
}

disk_subset_impl <- function(x, i, j, drop = FALSE) {
  nr <- x@dim[[1L]]
  nc <- x@dim[[2L]]
  r_sel <- if (missing(i) || is.null(i)) {
    NULL
  } else {
    disk_resolve_index(i, nr, x@dimnames[[1L]])
  }
  c_sel <- if (missing(j) || is.null(j)) {
    NULL
  } else {
    disk_resolve_index(j, nc, x@dimnames[[2L]])
  }

  if (identical(r_sel, seq_len(nr))) {
    r_sel <- NULL
  }
  if (identical(c_sel, seq_len(nc))) {
    c_sel <- NULL
  }
  out <- x
  if (!is.null(r_sel)) {
    if (length(x@row_idx) == 0L) {
      out@row_idx <- as.integer(r_sel)
    } else {
      out@row_idx <- as.integer(x@row_idx[r_sel])
    }
    if (!length(r_sel)) {
      out@row_idx <- 0L
    }
    out@dim[[1L]] <- length(r_sel)
    types <- attr(x, "feature_type", exact = TRUE)
    if (!is.null(types)) {
      attr(out, "feature_type") <- types[r_sel]
    }
    if (!is.null(x@dimnames[[1L]])) {
      out@dimnames[[1L]] <- x@dimnames[[1L]][r_sel]
    }
  }
  if (!is.null(c_sel)) {
    if (length(x@col_idx) == 0L) {
      out@col_idx <- as.integer(c_sel)
    } else {
      out@col_idx <- as.integer(x@col_idx[c_sel])
    }
    if (!length(c_sel)) {
      out@col_idx <- 0L
    }
    out@dim[[2L]] <- length(c_sel)
    if (!is.null(x@dimnames[[2L]])) {
      out@dimnames[[2L]] <- x@dimnames[[2L]][c_sel]
    }
    if (length(x@col_scale) > 0L) {
      out@col_scale <- x@col_scale[c_sel]
      if (identical(x@transform, "tfidf")) {
        attributes(out@col_scale) <- attributes(x@col_scale)
      }
    }
  }
  if (isTRUE(drop) && (out@dim[[1L]] == 1L || out@dim[[2L]] == 1L)) {
    return(drop(as.matrix(out)))
  }
  out
}

disk_to_dgc <- function(from) {
  res <- disk_slice_dgc_impl(
    path = from@path,
    row_idx = from@row_idx,
    col_idx = from@col_idx,
    transform_code = disk_transform_code(from),
    col_scale = from@col_scale,
    n_threads = resolve_disk_cores(NULL)
  )
  methods::new(
    "dgCMatrix",
    Dim = c(as.integer(res$nrow), as.integer(res$ncol)),
    Dimnames = list(from@dimnames[[1L]], from@dimnames[[2L]]),
    p = as.integer(res$p),
    i = as.integer(res$i),
    x = as.double(res$x)
  )
}

disk_col_sums <- function(x, na.rm = FALSE, dims = 1, ...) {
  if (
    !length(x@row_idx) &&
      length(x@col_idx) &&
      ncol(x) > 0L &&
      identical(x@dtype, "uint32") &&
      (identical(x@transform, "none") ||
        (identical(x@transform, "gt_zero") && all(x@col_scale > 0))) &&
      file.exists(file.path(x@path, "stats.bin"))
  ) {
    st <- disk_cached_stats_impl(x@path)
    if (
      length(x@col_idx) != ncol(x) ||
        anyNA(x@col_idx) ||
        min(x@col_idx) < 1L ||
        max(x@col_idx) > length(st$col_sums)
    ) {
      stop("DiskMatrix: column index out of bounds")
    }
    values <- if (identical(x@transform, "none")) {
      st$col_sums
    } else {
      st$col_pos_nnz
    }
    out <- as.numeric(values[x@col_idx])
    names(out) <- colnames(x)
    return(out)
  }
  if (identical(x@transform, "gt_zero") && all(x@col_scale > 0)) {
    st <- disk_stats_impl(
      path = x@path,
      row_idx = x@row_idx,
      col_idx = x@col_idx,
      transform_code = 0L,
      col_scale = numeric(0L),
      use_cached_stats = TRUE,
      n_threads = resolve_disk_cores(NULL)
    )
    out <- as.numeric(st$col_pos_nnz)
    if (!is.null(x@dimnames[[2L]])) {
      names(out) <- x@dimnames[[2L]]
    }
    return(out)
  }
  st <- disk_matrix_stats(x)
  out <- as.numeric(st$col_sums)
  if (!is.null(x@dimnames[[2L]])) {
    names(out) <- x@dimnames[[2L]]
  }
  out
}

disk_row_sums <- function(x, na.rm = FALSE, dims = 1, ...) {
  if (identical(x@transform, "gt_zero") && all(x@col_scale > 0)) {
    st <- disk_stats_impl(
      path = x@path,
      row_idx = x@row_idx,
      col_idx = x@col_idx,
      transform_code = 0L,
      col_scale = numeric(0L),
      use_cached_stats = TRUE,
      n_threads = resolve_disk_cores(NULL)
    )
    out <- as.numeric(st$row_pos_nnz)
    if (!is.null(x@dimnames[[1L]])) {
      names(out) <- x@dimnames[[1L]]
    }
    return(out)
  }
  st <- disk_stats_impl(
    x@path,
    x@row_idx,
    x@col_idx,
    disk_transform_code(x),
    x@col_scale,
    n_threads = resolve_disk_cores(NULL),
    rows_only = TRUE
  )
  out <- as.numeric(st$row_sums)
  if (!is.null(x@dimnames[[1L]])) {
    names(out) <- x@dimnames[[1L]]
  }
  out
}

#' @rdname DiskMatrix-class
#' @md
#' @param x A `DiskMatrix` object.
#' @export
methods::setMethod("dim", "DiskMatrix", function(x) x@dim)

#' @rdname DiskMatrix-class
#' @export
methods::setMethod("dimnames", "DiskMatrix", function(x) x@dimnames)

#' @rdname DiskMatrix-class
#' @md
#' @param value Replacement dimension names (a list of length 2 or `NULL`).
#' @export
methods::setMethod(
  "dimnames<-",
  signature(x = "DiskMatrix", value = "list"),
  function(x, value) {
    if (length(value) != 2L) {
      thisutils::log_message(
        "{.arg dimnames} must be a list of length {.val 2}",
        message_type = "error"
      )
    }
    rn <- if (is.null(value[[1L]])) NULL else as.character(value[[1L]])
    cn <- if (is.null(value[[2L]])) NULL else as.character(value[[2L]])
    if (!is.null(rn) && length(rn) != x@dim[[1L]]) {
      thisutils::log_message(
        "Length of {.arg rownames} does not match {.fn nrow}",
        message_type = "error"
      )
    }
    if (!is.null(cn) && length(cn) != x@dim[[2L]]) {
      thisutils::log_message(
        "Length of {.arg colnames} does not match {.fn ncol}",
        message_type = "error"
      )
    }
    x@dimnames <- list(rn, cn)
    x
  }
)

#' @rdname DiskMatrix-class
#' @export
methods::setMethod(
  "dimnames<-",
  signature(x = "DiskMatrix", value = "NULL"),
  function(x, value) {
    x@dimnames <- list(NULL, NULL)
    x
  }
)

#' @rdname DiskMatrix-class
#' @md
#' @param object A `DiskMatrix` object.
#' @export
methods::setMethod("show", "DiskMatrix", function(object) {
  disk_bytes <- if (nzchar(object@path) && dir.exists(object@path)) {
    sum(
      file.info(list.files(object@path, full.names = TRUE))$size,
      na.rm = TRUE
    )
  } else {
    NA_real_
  }
  size_txt <- if (is.na(disk_bytes)) {
    "missing"
  } else if (disk_bytes >= 1024^3) {
    sprintf("%.2f GiB", disk_bytes / 1024^3)
  } else if (disk_bytes >= 1024^2) {
    sprintf("%.2f MiB", disk_bytes / 1024^2)
  } else {
    sprintf("%.1f KiB", disk_bytes / 1024)
  }
  cat(sprintf(
    "<DiskMatrix> %d x %d (%s, %s, transform=%s, base_nnz=%.0f)\n  path: %s\n",
    object@dim[[1L]],
    object@dim[[2L]],
    object@dtype,
    size_txt,
    object@transform,
    object@nnz,
    object@path
  ))
  invisible(NULL)
})

#' @rdname DiskMatrix-class
#' @md
#' @param i Row subscripts.
#' @param j Column subscripts.
#' @param drop Logical; drop length-1 dimensions when `TRUE`.
#' @param ... Additional parameters to other functions.
#' @export
methods::setMethod(
  "[",
  signature(x = "DiskMatrix", i = "ANY", j = "ANY", drop = "ANY"),
  function(x, i, j, ..., drop = FALSE) {
    disk_subset_impl(
      x,
      i = if (missing(i)) NULL else i %||% integer(),
      j = if (missing(j)) NULL else j %||% integer(),
      drop = drop
    )
  }
)

#' @rdname DiskMatrix-class
#' @export
methods::setMethod(
  "[",
  signature(x = "DiskMatrix", i = "missing", j = "ANY", drop = "ANY"),
  function(x, i, j, ..., drop = FALSE) {
    disk_subset_impl(
      x,
      i = NULL,
      j = if (missing(j)) NULL else j %||% integer(),
      drop = drop
    )
  }
)

#' @rdname DiskMatrix-class
#' @export
methods::setMethod(
  "[",
  signature(x = "DiskMatrix", i = "ANY", j = "missing", drop = "ANY"),
  function(x, i, j, ..., drop = FALSE) {
    disk_subset_impl(
      x,
      i = if (missing(i)) NULL else i %||% integer(),
      j = NULL,
      drop = drop
    )
  }
)

#' @rdname DiskMatrix-class
#' @export
methods::setMethod(
  "[",
  signature(x = "DiskMatrix", i = "missing", j = "missing", drop = "ANY"),
  function(x, i, j, ..., drop = FALSE) {
    disk_subset_impl(x, i = NULL, j = NULL, drop = drop)
  }
)

methods::setAs("DiskMatrix", "dgCMatrix", disk_to_dgc)
methods::setAs("DiskMatrix", "CsparseMatrix", disk_to_dgc)
methods::setAs("DiskMatrix", "sparseMatrix", disk_to_dgc)
methods::setAs("DiskMatrix", "matrix", function(from) {
  as.matrix.DiskMatrix(from)
})

#' @rdname DiskMatrix-class
#' @method as.matrix DiskMatrix
#' @export
as.matrix.DiskMatrix <- function(x, ...) {
  out <- as.matrix(disk_to_dgc(x))
  if (x@transform == "gt_zero") out > 0 else out
}

#' @rdname DiskMatrix-class
#' @exportS3Method SeuratObject::as.sparse
as.sparse.DiskMatrix <- function(x, ...) {
  disk_to_dgc(x)
}

#' @rdname DiskMatrix-class
#' @exportS3Method SeuratObject::IsMatrixEmpty
IsMatrixEmpty.DiskMatrix <- function(x) {
  any(x@dim == 0L)
}

#' @rdname DiskMatrix-class
#' @md
#' @param e1 A `DiskMatrix` object.
#' @param e2 Numeric threshold.
#' @export
methods::setMethod(
  ">",
  signature(e1 = "DiskMatrix", e2 = "numeric"),
  function(e1, e2) {
    if (length(e2) == 1L && isTRUE(e2 == 0)) {
      out <- e1
      out@transform <- "gt_zero"
      if (!length(out@col_scale)) {
        out@col_scale <- rep(1, ncol(out))
      }
      return(out)
    }
    disk_to_dgc(e1) > e2
  }
)

#' @rdname DiskMatrix-class
#' @md
#' @param na.rm Logical; kept for generic compatibility.
#' @param dims Integer; kept for generic compatibility.
#' @export
methods::setMethod("colSums", "DiskMatrix", disk_col_sums)

#' @rdname DiskMatrix-class
#' @export
methods::setMethod("rowSums", "DiskMatrix", disk_row_sums)

#' @rdname DiskMatrix-class
#' @export
methods::setMethod(
  "colMeans",
  "DiskMatrix",
  function(x, na.rm = FALSE, dims = 1, ...) {
    nr <- nrow(x)
    out <- if (nr == 0L) {
      rep(NaN, ncol(x))
    } else {
      disk_col_sums(x) / as.numeric(nr)
    }
    if (!is.null(x@dimnames[[2L]])) {
      names(out) <- x@dimnames[[2L]]
    }
    out
  }
)

#' @rdname DiskMatrix-class
#' @export
methods::setMethod(
  "rowMeans",
  "DiskMatrix",
  function(x, na.rm = FALSE, dims = 1, ...) {
    nc <- ncol(x)
    out <- if (nc == 0L) {
      rep(NaN, nrow(x))
    } else {
      disk_row_sums(x) / as.numeric(nc)
    }
    if (!is.null(x@dimnames[[1L]])) {
      names(out) <- x@dimnames[[1L]]
    }
    out
  }
)

#' @rdname DiskMatrix-class
#' @md
#' @param y Dense numeric matrix or vector for matrix multiplication.
#' @export
methods::setMethod(
  "%*%",
  signature(x = "DiskMatrix", y = "matrix"),
  function(x, y) {
    storage.mode(y) <- "double"
    out <- disk_spmm_right_impl(
      path = x@path,
      row_idx = x@row_idx,
      col_idx = x@col_idx,
      transform_code = disk_transform_code(x),
      col_scale = x@col_scale,
      B = y,
      n_threads = resolve_disk_cores(NULL)
    )
    dimnames(out) <- list(x@dimnames[[1L]], colnames(y))
    out
  }
)

#' @rdname DiskMatrix-class
#' @export
methods::setMethod(
  "%*%",
  signature(x = "DiskMatrix", y = "numeric"),
  function(x, y) {
    ym <- matrix(as.double(y), ncol = 1L)
    out <- disk_spmm_right_impl(
      path = x@path,
      row_idx = x@row_idx,
      col_idx = x@col_idx,
      transform_code = disk_transform_code(x),
      col_scale = x@col_scale,
      B = ym,
      n_threads = resolve_disk_cores(NULL)
    )
    dimnames(out) <- list(x@dimnames[[1L]], NULL)
    out
  }
)

#' @rdname DiskMatrix-class
#' @export
methods::setMethod(
  "crossprod",
  signature(x = "DiskMatrix", y = "matrix"),
  function(x, y) {
    storage.mode(y) <- "double"
    out <- disk_spmm_left_impl(
      path = x@path,
      row_idx = x@row_idx,
      col_idx = x@col_idx,
      transform_code = disk_transform_code(x),
      col_scale = x@col_scale,
      B = y,
      n_threads = resolve_disk_cores(NULL)
    )
    dimnames(out) <- list(x@dimnames[[2L]], colnames(y))
    out
  }
)

#' @rdname DiskMatrix-class
#' @export
methods::setMethod(
  "crossprod",
  signature(x = "DiskMatrix", y = "numeric"),
  function(x, y) {
    ym <- matrix(as.double(y), ncol = 1L)
    out <- disk_spmm_left_impl(
      path = x@path,
      row_idx = x@row_idx,
      col_idx = x@col_idx,
      transform_code = disk_transform_code(x),
      col_scale = x@col_scale,
      B = ym,
      n_threads = resolve_disk_cores(NULL)
    )
    dimnames(out) <- list(x@dimnames[[2L]], NULL)
    out
  }
)

#' @rdname DiskMatrix-class
#' @export
methods::setMethod(
  "tcrossprod",
  signature(x = "matrix", y = "DiskMatrix"),
  function(x, y) {
    out <- t(y %*% t(x))
    dimnames(out) <- list(rownames(x), y@dimnames[[1L]])
    out
  }
)

#' @rdname DiskMatrix-class
#' @md
#' @param n Integer number of leading or trailing rows to return.
#' @method head DiskMatrix
#' @export
head.DiskMatrix <- function(x, n = 6L, ...) {
  nr <- nrow(x)
  n <- as.integer(n)
  k <- if (n < 0L) max(nr + n, 0L) else min(n, nr)
  if (k == 0L) x[integer(0L), , drop = FALSE] else x[seq_len(k), , drop = FALSE]
}

#' @rdname DiskMatrix-class
#' @method tail DiskMatrix
#' @export
tail.DiskMatrix <- function(x, n = 6L, ...) {
  nr <- nrow(x)
  n <- as.integer(n)
  k <- if (n < 0L) max(nr + n, 0L) else min(n, nr)
  if (k == 0L) {
    x[integer(0L), , drop = FALSE]
  } else {
    x[seq.int(nr - k + 1L, nr), , drop = FALSE]
  }
}

#' @rdname DiskMatrix-class
#' @md
#' @param counts A `DiskMatrix` of raw counts. Seurat object creation replaces underscores and pipes in feature names with dashes and makes the resulting names unique.
#' @param assay Assay name.
#' @param names.field Field index in cell names for initial identity.
#' @param names.delim Field delimiter in cell names.
#' @param meta.data Optional cell metadata data frame.
#' @param project Project name for the `Seurat` object.
#' @param min.cells Minimum number of cells expressing a feature.
#' @param min.features Minimum number of detected features per cell.
#' @exportS3Method SeuratObject::CreateSeuratObject
CreateSeuratObject.DiskMatrix <- function(
  counts,
  assay = "RNA",
  names.field = 1,
  names.delim = "_",
  meta.data = NULL,
  project = "CreateSeuratObject",
  min.cells = 0,
  min.features = 0,
  ...
) {
  thisutils::check_r(
    "SeuratObject",
    install = FALSE,
    strict = TRUE,
    verbose = FALSE
  )
  empty_df_fn <- thisutils::get_namespace_fun("SeuratObject", "EmptyDF")
  key_fn <- thisutils::get_namespace_fun("SeuratObject", "Key")
  create_srt_fn <- thisutils::get_namespace_fun(
    "SeuratObject",
    "CreateSeuratObject"
  )

  if (nrow(counts) == 0L || ncol(counts) == 0L) {
    thisutils::log_message(
      "Cannot create a {.cls Seurat} object from an empty {.cls DiskMatrix}",
      message_type = "error"
    )
  }
  feat_names <- rownames(counts)
  if (is.null(feat_names)) {
    feat_names <- paste0("Feature", seq_len(nrow(counts)))
  }
  cell_names <- colnames(counts)
  if (is.null(cell_names)) {
    cell_names <- paste0("Cell_", seq_len(ncol(counts)))
  }
  if (anyDuplicated(feat_names)) {
    feat_names <- make.unique(feat_names)
  }
  if (anyDuplicated(cell_names)) {
    cell_names <- make.unique(cell_names)
  }
  dimnames(counts) <- list(feat_names, cell_names)

  st <- disk_matrix_stats(counts)
  if (min.features > 0) {
    keep_c <- which(st$col_pos_nnz >= min.features)
    if (!length(keep_c)) {
      thisutils::log_message(
        "No cells passed {.arg min.features} >= {.val {min.features}}",
        message_type = "error"
      )
    }
    counts <- counts[, keep_c, drop = FALSE]
    cell_names <- cell_names[keep_c]
    st <- disk_matrix_stats(counts)
  }
  if (min.cells > 0) {
    keep_r <- which(st$row_pos_nnz >= min.cells)
    if (!length(keep_r)) {
      thisutils::log_message(
        "No features passed {.arg min.cells} >= {.val {min.cells}}",
        message_type = "error"
      )
    }
    counts <- counts[keep_r, , drop = FALSE]
    feat_names <- feat_names[keep_r]
    st <- disk_matrix_stats(counts)
  }

  counts <- SeuratObject::CheckFeaturesNames(counts)
  feat_names <- make.unique(rownames(counts))
  dimnames(counts) <- list(feat_names, cell_names)
  layer_mat <- counts
  dimnames(layer_mat) <- NULL
  fm_mat <- matrix(
    TRUE,
    nrow = length(feat_names),
    ncol = 1L,
    dimnames = list(feat_names, "counts")
  )
  cm_mat <- matrix(
    TRUE,
    nrow = length(cell_names),
    ncol = 1L,
    dimnames = list(cell_names, "counts")
  )
  assay_obj <- methods::new(
    "Assay5",
    layers = list(counts = layer_mat),
    cells = methods::new("LogMap", .Data = cm_mat),
    features = methods::new("LogMap", .Data = fm_mat),
    default = 1L,
    assay.orig = character(0L),
    meta.data = empty_df_fn(n = length(feat_names)),
    misc = list(calcN = FALSE),
    key = key_fn(assay, quiet = TRUE)
  )
  methods::validObject(assay_obj)

  srt <- create_srt_fn(
    counts = assay_obj,
    assay = assay,
    names.field = names.field,
    names.delim = names.delim,
    meta.data = meta.data,
    project = project
  )
  srt@assays[[assay]]@misc$calcN <- TRUE
  srt[[paste0("nCount_", assay)]] <- as.numeric(st$col_sums)
  srt[[paste0("nFeature_", assay)]] <- as.integer(st$col_pos_nnz)
  srt
}

#' @title Test whether an object is a `DiskMatrix`
#'
#' @md
#' @param x Any R object.
#'
#' @return Logical scalar indicating whether `x` inherits from `"DiskMatrix"`.
#' @export
is_disk_matrix <- function(x) {
  inherits(x, "DiskMatrix")
}

disk_stored_nnz <- function(x, by_row = TRUE) {
  out <- if (by_row) numeric(nrow(x)) else numeric(ncol(x))
  if (ncol(x) > 0L) {
    width <- max(1, min(1024, floor(2^24 / max(1, nrow(x)))))
    for (start in seq.int(1, ncol(x), by = width)) {
      cols <- start:min(ncol(x), start + width - 1)
      m <- Matrix::drop0(disk_to_dgc(x[, cols, drop = FALSE]))
      if (by_row) {
        out <- out + tabulate(m@i + 1L, nbins = nrow(x))
      } else {
        out[cols] <- diff(m@p)
      }
    }
  }
  names(out) <- if (by_row) rownames(x) else colnames(x)
  out
}

#' @rdname DiskMatrix-class
#' @param positive_only Logical; count only strictly positive entries when `TRUE`.
#' @exportS3Method thisutils::row_nnz
row_nnz.DiskMatrix <- function(x, positive_only = TRUE) {
  if (!isTRUE(positive_only)) {
    return(disk_stored_nnz(x, by_row = TRUE))
  }
  st <- disk_matrix_stats(x)
  out <- as.numeric(st$row_pos_nnz)
  names(out) <- rownames(x)
  out
}

#' @rdname DiskMatrix-class
#' @exportS3Method thisutils::col_nnz
col_nnz.DiskMatrix <- function(x, positive_only = TRUE) {
  if (!isTRUE(positive_only)) {
    return(disk_stored_nnz(x, by_row = FALSE))
  }
  st <- disk_matrix_stats(x)
  out <- as.numeric(st$col_pos_nnz)
  names(out) <- colnames(x)
  out
}

disk_validate_group_labels <- function(x, groups) {
  groups <- as.character(groups)
  if (length(groups) != ncol(x) || anyNA(groups) || any(!nzchar(groups))) {
    thisutils::log_message(
      "{.arg groups} must contain one non-missing, non-empty label per column of {.arg x}",
      message_type = "error"
    )
  }
  groups
}

#' @rdname DiskMatrix-class
#' @param groups Character or factor vector of group labels, one per column.
#' @exportS3Method thisutils::sum_columns_by_group
sum_columns_by_group.DiskMatrix <- function(x, groups) {
  groups <- disk_validate_group_labels(x, groups)
  if (ncol(x) == 0L) {
    return(matrix(
      numeric(0L),
      nrow = nrow(x),
      ncol = 0L,
      dimnames = list(rownames(x), character(0L))
    ))
  }
  group_levels <- unique(groups)
  res <- disk_group_reduce(
    x,
    groups = factor(groups, levels = group_levels),
    compute_expm1 = FALSE,
    compute_m2 = FALSE,
    reduce_only = TRUE
  )
  out <- res$sum
  dimnames(out) <- list(rownames(x), group_levels)
  out
}

#' @rdname DiskMatrix-class
#' @exportS3Method thisutils::mean_columns_by_group
mean_columns_by_group.DiskMatrix <- function(x, groups) {
  groups <- disk_validate_group_labels(x, groups)
  if (ncol(x) == 0L) {
    return(matrix(
      numeric(0L),
      nrow = nrow(x),
      ncol = 0L,
      dimnames = list(rownames(x), character(0L))
    ))
  }
  group_levels <- unique(groups)
  res <- disk_group_reduce(
    x,
    groups = factor(groups, levels = group_levels),
    compute_expm1 = FALSE,
    compute_m2 = FALSE,
    reduce_only = TRUE
  )
  out <- res$sum
  n_cells <- as.numeric(res$n_cells)
  rm(res)
  for (j in seq_along(n_cells)) {
    out[, j] <- out[, j] / n_cells[[j]]
  }
  dimnames(out) <- list(rownames(x), group_levels)
  out
}

disk_maxima <- function(x, by_row, na_rm) {
  out <- if (by_row) {
    stats::setNames(rep(-Inf, nrow(x)), rownames(x))
  } else {
    stats::setNames(rep(-Inf, ncol(x)), colnames(x))
  }
  if (!nrow(x) || !ncol(x)) {
    return(out)
  }
  width <- max(1L, min(4096L, floor(2^21 / nrow(x))))
  for (start in seq.int(1L, ncol(x), by = width)) {
    cols <- start:min(ncol(x), start + width - 1L)
    block <- disk_to_dgc(x[, cols, drop = FALSE])
    if (by_row) {
      out <- pmax(out, thisutils::row_maxs(block, na_rm = na_rm))
    } else {
      out[cols] <- thisutils::col_maxs(block, na_rm = na_rm)
    }
  }
  out
}

#' @exportS3Method thisutils::row_maxs
row_maxs.DiskMatrix <- function(x, na_rm = TRUE) {
  disk_maxima(x, TRUE, na_rm)
}

#' @exportS3Method thisutils::col_maxs
col_maxs.DiskMatrix <- function(x, na_rm = TRUE) {
  disk_maxima(x, FALSE, na_rm)
}
