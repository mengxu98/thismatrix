# **thismatrix** <img src="man/figures/logo.svg" align="right" width="120" alt="thismatrix logo"/>

## **Overview**

[thismatrix](https://github.com/mengxu98/thismatrix) provides an out-of-core
64-bit disk-backed sparse matrix representation (`DiskMatrix`) and streaming
numerical kernels. Matrices are stored as compressed column blocks with
persisted row and column summary statistics, supporting lazy slicing, lazy
column-scaled transforms, matrix products, grouped summaries, and
bounded-memory workflows past the 32-bit `dgCMatrix` non-zero limit
($2^{31}-1$).

`write_disk_matrix()` defaults to `block_cols = 128L` for balanced random
slicing and streaming scans; `open_disk_matrix_writer()` defaults to
`block_cols = 4096L` for sequential ingestion. Use
`disk_matrix_stats(x, use_cached_stats = FALSE)` to force a full scan. LSI
kernels require raw non-negative inputs.

## **Installation**

``` r
if (!requireNamespace("pak", quietly = TRUE)) {
  install.packages("pak")
}
pak::pkg_install("mengxu98/thismatrix")
```

## **Quick Start**

``` r
library(Matrix)
library(thismatrix)

# Sparse matrix input (rows x columns)
x <- rsparsematrix(2000, 5000, density = 0.05)
x@x <- round(abs(x@x) * 10)
rownames(x) <- paste0("Row", seq_len(nrow(x)))
colnames(x) <- paste0("Col", seq_len(ncol(x)))

dir_path <- tempfile("dm_")
dm <- write_disk_matrix(x, dir_path, dtype = "uint32", overwrite = TRUE)
dm

# Cached marginals, lazy slicing, and lazy log1p normalization
cs <- colSums(dm)
rv <- row_vars(dm)
dm_norm <- normalize_disk_matrix(dm, method = "LogNormalize", scale_factor = 10000)
sub_dgc <- as(dm_norm[1:50, 1:100], "dgCMatrix")

# Streaming matrix products, grouped statistics, and exact rank-sum tests
proj <- crossprod(dm_norm, matrix(rnorm(nrow(dm_norm) * 5), ncol = 5))
grp <- factor(rep(c("A", "B"), length.out = ncol(dm_norm)))
gs <- disk_group_stats(dm_norm, grp, compute_expm1 = TRUE, compute_m2 = TRUE)
wk <- disk_wilcox_markers(dm_norm, grp)

# Streaming import from MatrixMarket or HDF5 sparse files
# dm_mtx <- import_mtx("matrix.mtx.gz", out_dir = "mtx_disk")
# dm_h5  <- import_10x_h5("matrix.h5", out_dir = "h5_disk")
# dm_ad  <- import_h5ad("matrix.h5ad", out_dir = "h5ad_disk")

# Streaming chunked write past the 32-bit dgCMatrix non-zero limit
w <- open_disk_matrix_writer(tempfile("stream_"), nrow = nrow(x), dtype = "uint32")
append_disk_matrix(w, x[, 1:2500])
append_disk_matrix(w, x[, 2501:5000])
dm2 <- finalize_disk_matrix(w, rownames = rownames(x), colnames = colnames(x))
```

For the installed function reference and examples, run `help(package = "thismatrix")`.
