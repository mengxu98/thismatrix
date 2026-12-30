# thismatrix 0.1.0

* **feat**:
  * Store sparse matrices with more than 2^31 − 1 nonzero entries on disk and
    open them in R as `DiskMatrix` objects.
  * Write matrices in one pass or in batches, import Matrix Market, 10x HDF5
    and H5AD files, and merge or relocate existing stores.
  * Subset and normalize matrices lazily, preserving the original cell depths
    and peak weights when subsetting TF-IDF data.
  * Use disk-backed assays in Seurat and compute grouped summaries, Wilcoxon
    tests, variable features, PCA and LSI without loading the full input matrix.
* **perf**: Reuse stored row and column statistics and process matrix blocks
  in parallel on supported systems.
