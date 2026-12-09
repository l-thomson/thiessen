# Diabetes progression

Ten baseline measurements on 442 patients with diabetes and a measure of
disease progression one year later: the data of Efron, Hastie, Johnstone
and Tibshirani (2004).

## Usage

``` r
diabetes
```

## Format

A data frame with 442 rows and 11 numeric columns:

- age:

  Age in years.

- sex:

  Sex, coded 1 and 2.

- bmi:

  Body mass index.

- bp:

  Average blood pressure.

- s1:

  Total serum cholesterol (tc).

- s2:

  Low-density lipoproteins (ldl).

- s3:

  High-density lipoproteins (hdl).

- s4:

  Total cholesterol over high-density lipoproteins (tch).

- s5:

  Serum triglycerides on the log scale (ltg).

- s6:

  Blood glucose (glu).

- y:

  A quantitative measure of disease progression one year after baseline.

## Source

The data file of the paper,
<https://hastie.su.domains/Papers/LARS/diabetes.data>. The same values
ship with scikit-learn as
`sklearn.datasets.load_diabetes(scaled = False)`.

## References

Efron, B., Hastie, T., Johnstone, I. and Tibshirani, R. (2004). Least
angle regression. *The Annals of Statistics* 32(2), 407-499.
[doi:10.1214/009053604000000067](https://doi.org/10.1214/009053604000000067)

## Examples

``` r
str(diabetes)
#> 'data.frame':    442 obs. of  11 variables:
#>  $ age: num  59 48 72 24 50 23 36 66 60 29 ...
#>  $ sex: num  2 1 2 1 1 1 2 2 2 1 ...
#>  $ bmi: num  32.1 21.6 30.5 25.3 23 22.6 22 26.2 32.1 30 ...
#>  $ bp : num  101 87 93 84 101 89 90 114 83 85 ...
#>  $ s1 : num  157 183 156 198 192 139 160 255 179 180 ...
#>  $ s2 : num  93.2 103.2 93.6 131.4 125.4 ...
#>  $ s3 : num  38 70 41 40 52 61 50 56 42 43 ...
#>  $ s4 : num  4 3 4 5 4 2 3 4.55 4 4 ...
#>  $ s5 : num  4.86 3.89 4.67 4.89 4.29 ...
#>  $ s6 : num  87 69 85 89 80 68 82 92 94 88 ...
#>  $ y  : num  151 75 141 206 135 97 138 63 110 310 ...
```
