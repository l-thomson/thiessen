#' Diabetes progression
#'
#' Ten baseline measurements on 442 patients with diabetes and a measure of
#' disease progression one year later: the data of Efron, Hastie,
#' Johnstone and Tibshirani (2004).
#'
#' @format A data frame with 442 rows and 11 numeric columns:
#' \describe{
#'   \item{age}{Age in years.}
#'   \item{sex}{Sex, coded 1 and 2.}
#'   \item{bmi}{Body mass index.}
#'   \item{bp}{Average blood pressure.}
#'   \item{s1}{Total serum cholesterol (tc).}
#'   \item{s2}{Low-density lipoproteins (ldl).}
#'   \item{s3}{High-density lipoproteins (hdl).}
#'   \item{s4}{Total cholesterol over high-density lipoproteins (tch).}
#'   \item{s5}{Serum triglycerides on the log scale (ltg).}
#'   \item{s6}{Blood glucose (glu).}
#'   \item{y}{A quantitative measure of disease progression one year after
#'     baseline.}
#' }
#'
#' @source The data file of the paper,
#'   <https://hastie.su.domains/Papers/LARS/diabetes.data>. The same values
#'   ship with scikit-learn as `sklearn.datasets.load_diabetes(scaled =
#'   False)`.
#'
#' @references
#' Efron, B., Hastie, T., Johnstone, I. and Tibshirani, R. (2004). Least
#' angle regression. *The Annals of Statistics* 32(2), 407-499.
#' \doi{10.1214/009053604000000067}
#'
#' @examples
#' str(diabetes)
"diabetes"
