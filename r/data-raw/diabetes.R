# Builds data/diabetes.rda from the data file of Efron, Hastie, Johnstone
# and Tibshirani (2004), as its authors distribute it.
#
# Usage, from r/: Rscript data-raw/diabetes.R

url <- "https://hastie.su.domains/Papers/LARS/diabetes.data"
diabetes <- utils::read.delim(url)
names(diabetes) <- tolower(names(diabetes))
diabetes[] <- lapply(diabetes, as.double)
stopifnot(
  identical(dim(diabetes), c(442L, 11L)),
  !anyNA(diabetes)
)
save(diabetes, file = "data/diabetes.rda", compress = "xz", version = 3)
