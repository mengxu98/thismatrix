test_that("ordered log counts retain ranks and tie corrections across physical blocks", {
  set.seed(872)
  x <- matrix(sample(c(0, 0, 1, 2, 255, 256, 2^32 - 1), 35 * 111, TRUE), 35)
  x[, 2] <- 0
  x[1, ] <- 0
  dimnames(x) <- list(paste0("g", 1:35), paste0("c", 1:111))
  path <- tempfile()
  on.exit(unlink(path, recursive = TRUE))
  dm <- normalize_disk_matrix(write_disk_matrix(
    methods::as(x, "dgCMatrix"),
    path,
    dtype = "uint32",
    block_cols = 11L
  ))
  cells <- c(111:55, 2, 15:38, 97, 15, 30)
  view <- dm[35:1, cells, drop = FALSE]
  groups <- factor(rep(c(1L, 2L, 2L, NA_integer_), length.out = length(cells)))
  for (ref in 0:3) {
    for (thr in c(-1, 0, 1.5, 12)) {
      score <- function(band, cores) {
        disk_wilcox_values(
          view,
          groups,
          reference = ref,
          band_rows = band,
          cores = cores,
          min_expression = thr
        )
      }
      baseline <- score(4L, 1L)
      expect_identical(score(0L, 1L), baseline)
      expect_identical(score(0L, 4L), baseline)
    }
  }
  sparse <- methods::as(view, "dgCMatrix")
  for (thr in c(0, 2.1)) {
    p <- disk_ordered_wilcox(
      view,
      replace(as.integer(groups) - 1L, is.na(groups), -1L),
      thr,
      cores = 2L
    )
    for (g in 1:2) {
      m <- as.matrix(sparse[, which(groups == g), drop = FALSE])
      m[m <= thr] <- 0
      expected <- apply(m, 1L, function(v) Reduce(`+`, expm1(v), init = 0))
      expect_identical(attr(p, "count_stats")[, g], unname(expected))
      expect_identical(attr(p, "count_stats")[, g + 2L], unname(rowSums(m > 0)))
    }
  }
})

test_that("ordered blocks reject truncated temporary payloads", {
  path <- tempfile()
  tmp <- tempfile()
  dir.create(tmp)
  on.exit(unlink(c(path, tmp), recursive = TRUE))
  x <- methods::as(matrix(1:80, 8), "dgCMatrix")
  dm <- write_disk_matrix(x, path, block_cols = 3L)
  stage <- disk_ordered_counts(dm, tmp, cores = 2L)
  writeBin(raw(0), file.path(tmp, "0"))
  expect_error(stage$read(1:8), "Incomplete temporary count block")
})
