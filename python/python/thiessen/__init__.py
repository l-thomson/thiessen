"""Bayesian additive Voronoi tessellations (AddiVortes).

An implementation of Stone and Gosling (2025), *Journal of Computational and
Graphical Statistics* 34(3), 859-871: Bayesian regression on a sum of
Voronoi tessellations, with Gaussian errors.

The outcome model is a family object from `gaussian`, or the one the
response selects; the two ensembles are `TermParams` groups. The
names are those of the stored configuration and of the R package. The
further families of `thiessen.families`, the variance ensemble
(`variance_params` with a positive tessellation count) and the component
options `soft_membership`, `weighted_inclusion`, `dart_inclusion`,
`dirichlet_inclusion` and ``CellParams(basis='linear')`` are experimental
and need an extension built with the core's ``experimental`` feature; a
configuration naming one otherwise raises `RequiresFeatureError`.

The reproducibility contract, the input-data contract and the testing
strategy are those of the core crate: the same seed, package version and
target give identical draws, and draws do not depend on thread count.
"""

from __future__ import annotations

from importlib import metadata as _metadata

from ._native import CORE_VERSION, RequiresFeatureError, ThiessenError
from .families import (
    aft,
    gaussian,
    interval_censored,
    laplace,
    nominal,
    ordinal,
    probit,
    student_t,
    tobit,
)
from .model import FittedModel, Model
from .params import (
    CellParams,
    GeometryParams,
    MomentumParams,
    StructureParams,
    TermParams,
    dart_inclusion,
    dirichlet_inclusion,
    soft_membership,
    weighted_inclusion,
)

__all__ = [
    "CORE_VERSION",
    "CellParams",
    "FittedModel",
    "GeometryParams",
    "Model",
    "MomentumParams",
    "RequiresFeatureError",
    "StructureParams",
    "TermParams",
    "ThiessenError",
    "__version__",
    "aft",
    "dart_inclusion",
    "dirichlet_inclusion",
    "gaussian",
    "interval_censored",
    "laplace",
    "nominal",
    "ordinal",
    "probit",
    "soft_membership",
    "student_t",
    "tobit",
    "weighted_inclusion",
]

try:
    __version__: str = _metadata.version("thiessen")
except _metadata.PackageNotFoundError:  # not installed, as in a source tree
    __version__ = CORE_VERSION
