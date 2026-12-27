probe <- function(which) {
  switch(which,
    const_cell = .Call(C_const_cell),
    lazy_string = .Call(C_lazy_string),
    aligned = .Call(C_aligned),
    stop("unknown probe")
  )
}
