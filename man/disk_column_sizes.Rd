\name{disk_column_sizes}
\alias{disk_column_sizes}
\title{Bound sparse column storage for a DiskMatrix view}
\usage{disk_column_sizes(x)}
\arguments{\item{x}{A DiskMatrix or a lazy view of one.}}
\value{An integer vector in view column order giving an upper bound on stored entries per column, including explicitly stored zeros.}
\description{Reads the validated column index without decoding expression values. Unfiltered columns report their stored sizes. Row subsets may have fewer entries. For repeated rows the bound is the number of rows in the view.}
