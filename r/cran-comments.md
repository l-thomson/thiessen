## Submission

This is a new submission. thiessen fits AddiVortes, Bayesian additive
Voronoi tessellations (Stone and Gosling, 2025,
<doi:10.1080/10618600.2024.2414104>), and the heteroscedastic and binary
models that extend it, through a Rust core.

## Rust

The package follows the CRAN policy on using Rust.

* The third-party crates are vendored in `src/rust/vendor.tar.xz`, and
  cargo builds offline.
* cargo runs with `--jobs 2` and a `CARGO_HOME` inside the build
  directory, which the build removes afterwards.
* `configure` prints the versions of cargo and rustc to the install log.
* SystemRequirements states the minimum, rustc 1.74, which a CI job
  builds and checks.
* The authors of the vendored crates are listed in `inst/AUTHORS` and
  as a copyright holder in Authors@R.
* GNU ld before 2.44, as in Rtools45, cannot link the thread-local
  storage that rustc 1.101 and later emit on Windows. When it finds such
  a linker, `configure.win` links with the rust-lld that ships with
  rustc.

## Test environments

* Ubuntu 24.04, R 4.6.1 (local).
* GitHub Actions: Ubuntu (R release, devel and oldrel-1), macOS (R
  release), Windows (R release, rustc 1.101), and Ubuntu with rustc 1.74.

## R CMD check results

0 errors | 0 warnings | 1 note

* New submission.
