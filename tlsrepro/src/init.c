#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

int tls_const_cell(void);
int tls_lazy_string(void);
int tls_aligned(void);

static SEXP C_const_cell(void) { return Rf_ScalarInteger(tls_const_cell()); }
static SEXP C_lazy_string(void) { return Rf_ScalarInteger(tls_lazy_string()); }
static SEXP C_aligned(void) { return Rf_ScalarInteger(tls_aligned()); }

static const R_CallMethodDef calls[] = {
  {"C_const_cell", (DL_FUNC) &C_const_cell, 0},
  {"C_lazy_string", (DL_FUNC) &C_lazy_string, 0},
  {"C_aligned", (DL_FUNC) &C_aligned, 0},
  {NULL, NULL, 0}
};

void R_init_tlsrepro(DllInfo *dll) {
  R_registerRoutines(dll, NULL, calls, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);
  R_forceSymbols(dll, TRUE);
}
