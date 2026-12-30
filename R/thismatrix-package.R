#' @title Out-of-Core 64-Bit Sparse Matrices
#'
#' @useDynLib thismatrix, .registration = TRUE
#' @importFrom Matrix colMeans colSums crossprod rowMeans rowSums tcrossprod
#' @importFrom methods show
#' @importFrom Rcpp sourceCpp
#' @importFrom thisutils as_dgc_matrix col_nnz mean_columns_by_group row_nnz sum_columns_by_group
#' @importFrom utils head tail
#'
#' @description
#' Provides a 64-bit disk-backed sparse matrix representation and out-of-core
#' numerical routines for large-scale sparse matrices exceeding standard 32-bit
#' sparse matrix limits.
#'
#' @author Meng Xu (Maintainer), <mengxu98@qq.com>
#'
#' @source <https://mengxu98.github.io/thismatrix/>
#'
#' @md
#' @docType package
#' @name thismatrix-package
"_PACKAGE"

#' @title The logo of thismatrix
#'
#' @description
#' The thismatrix logo, using ASCII or Unicode characters.
#' Use [cli::ansi_strip()] to remove colors.
#'
#' @md
#' @param unicode Logical; use Unicode symbols on UTF-8 platforms.
#'   Default is [cli::is_utf8_output()].
#'
#' @return A character vector with class `thismatrix_logo`.
#'
#' @export
#' @examples
#' thismatrix_logo()
thismatrix_logo <- function(unicode = cli::is_utf8_output()) {
  logo <- c(
    "          0          1        2             3     4
      __  __    _                        __       _
     / /_/ /_  (_)_____ ____ ___  ____ _/ /______(_)_  __
    / __/ __ ./ // ___// __ `__ ./ __ `/ __/ ___/ /| |/_/
   / /_/ / / / /(__  )/ / / / / / /_/ / /_/ /  / /_>  <
   .__/_/ /_/_//____//_/ /_/ /_/.__,_/.__/_/  /_//_/|_|
      5               6      7        8          9"
  )

  hexa <- c("*", ".", "o", "*", ".", "o", "*", ".", "o", "*")
  if (unicode) {
    hexa <- c("*" = "\u2b22", "o" = "\u2b21", "." = ".")[hexa]
  }

  cols <- c(
    "cyan",
    "yellow",
    "green",
    "magenta",
    "blue",
    "yellow",
    "green",
    "white",
    "magenta",
    "cyan"
  )

  col_hexa <- mapply(
    function(x, y) cli::make_ansi_style(y)(x),
    hexa,
    cols,
    SIMPLIFY = FALSE
  )

  for (i in 0:9) {
    pat <- paste0("\\b", i, "\\b")
    logo <- sub(pat, col_hexa[[i + 1]], logo)
  }

  structure(
    cli::col_cyan(logo),
    class = "thismatrix_logo"
  )
}

#' @title Print logo
#'
#' @md
#' @param x A `thismatrix_logo` object.
#' @param ... Additional parameters to other functions.
#'
#' @return Invisibly returns `x`.
#'
#' @method print thismatrix_logo
#'
#' @export
print.thismatrix_logo <- function(x, ...) {
  cat(x, ..., sep = "\n")
  invisible(x)
}

.onAttach <- function(libname, pkgname) {
  if (!interactive()) {
    return(invisible())
  }
  verbose <- thisutils::get_verbose()
  if (isTRUE(verbose)) {
    version <- utils::packageVersion(pkgname)
    date <- utils::packageDate(pkgname)
    url <- utils::packageDescription(
      pkgname,
      fields = "URL"
    )

    msg <- paste0(
      cli::col_grey(strrep("-", 60)),
      "\n",
      cli::col_cyan("Version: ", version, " (", date, " update)"),
      "\n",
      cli::col_cyan("Website: ", cli::style_italic(url)),
      "\n\n",
      cli::col_grey("This message can be suppressed by:"),
      "\n",
      cli::col_grey("  suppressPackageStartupMessages(library(thismatrix))"),
      "\n",
      cli::col_grey("  or options(log_message.verbose = FALSE)"),
      "\n",
      cli::col_grey(strrep("-", 60))
    )

    packageStartupMessage(thismatrix_logo())
    packageStartupMessage(msg)
  }
}
