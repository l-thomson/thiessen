"""The outcome families.

An outcome family is made by its constructor function, the idiom of
``glm(family = binomial())`` in R and of ``family=`` in statsmodels:
`gaussian` for the Gaussian and heteroscedastic models, `probit` for
binary classification. The returned object carries its parameters and
serialises as the configuration's ``outcome`` group, so the constructor
arguments and the stored form share one set of names.

`gaussian` is the published model of Stone and Gosling (2025). Its
heteroscedastic extension and the families below it are experimental and
need a core with the ``experimental`` Cargo feature. The constructors exist
in every build, but a configuration naming a gated item is rejected with
`RequiresFeatureError` unless the extension was built with
``--features experimental``. An experimental family sits outside semantic
versioning, its configuration and the values it draws may change in any
release, and ``docs/experimental.md`` in the repository is the table of
gated items.

The response selects the family where `thiessen.Model` names none, and a
named family is checked against the response: a numeric array is the
Gaussian family, a boolean array or two-category ``Categorical`` the
probit family, any other unordered ``Categorical`` the nominal family, an
ordered ``Categorical`` the ordinal family, a structured survival array the
AFT family and a two-column array of bounds the interval-censored family.
"""

from __future__ import annotations

from collections.abc import Sequence

from ._params import Outcome

__all__ = [
    "Aft",
    "Gaussian",
    "IntervalCensored",
    "Laplace",
    "Nominal",
    "Ordinal",
    "Outcome",
    "Probit",
    "StudentT",
    "Tobit",
    "aft",
    "gaussian",
    "interval_censored",
    "laplace",
    "nominal",
    "ordinal",
    "probit",
    "student_t",
    "tobit",
]


class Gaussian(Outcome):
    """The Gaussian outcome, returned by `gaussian`.

    Parameters
    ----------
    nu : float, default=6.0
        sigma^2 prior degrees of freedom nu. A variance ensemble requires
        nu > 2.
    q : float, default=0.85
        sigma^2 prior calibration quantile q, Pr(sigma < sigma_hat) = q.
    sigma_hat : str, optional
        The estimate the sigma^2 prior is calibrated to:
        ``'least_squares'`` or ``'lasso'``. `None` is ``'least_squares'``.
    """

    _tag = "gaussian"

    def __init__(
        self, nu: float = 6.0, q: float = 0.85, sigma_hat: str | None = None
    ) -> None:
        self.nu = nu
        self.q = q
        self.sigma_hat = sigma_hat


class Probit(Outcome):
    """The binary probit outcome, returned by `probit`. Experimental.

    Parameters
    ----------
    offset : float, optional
        A fixed value of the intercept c. `None` samples it.
    offset_sd : float, default=1.0
        The prior standard deviation of c.
    tau : float, optional
        A fixed value of tau. `None` samples it. 3 / k is the prior of
        BART's ``pbart``, whose ``k`` is 2.
    tau_shape : float, default=2.0
        The shape of the inverse gamma prior of tau^2.
    tau_scale : float, default=1.0
        The scale of the inverse gamma prior of tau^2, whose mean is
        tau_scale / (tau_shape - 1).
    joint_updates : bool, default=True
        Whether tau and c also move jointly with the cell values (Liu and
        Sabatti, 2000), for mixing. The posterior is the same either way.
    """

    _tag = "probit"

    def __init__(
        self,
        offset: float | None = None,
        offset_sd: float = 1.0,
        tau: float | None = None,
        tau_shape: float = 2.0,
        tau_scale: float = 1.0,
        joint_updates: bool = True,
    ) -> None:
        self.offset = offset
        self.offset_sd = offset_sd
        self.tau = tau
        self.tau_shape = tau_shape
        self.tau_scale = tau_scale
        self.joint_updates = joint_updates


class Tobit(Outcome):
    """The tobit outcome, returned by `tobit`. Experimental.

    Parameters
    ----------
    lower : float, optional
        The lower censoring limit. `None` is no lower limit.
    upper : float, optional
        The upper censoring limit. `None` is no upper limit.
    nu : float, default=6.0
        sigma^2 prior degrees of freedom nu.
    q : float, default=0.85
        sigma^2 prior calibration quantile q.
    """

    _tag = "tobit"

    def __init__(
        self,
        lower: float | None = None,
        upper: float | None = None,
        nu: float = 6.0,
        q: float = 0.85,
    ) -> None:
        self.lower = lower
        self.upper = upper
        self.nu = nu
        self.q = q


class Aft(Outcome):
    """The accelerated failure time outcome, returned by `aft`. Experimental.

    Parameters
    ----------
    nu : float, default=6.0
        sigma^2 prior degrees of freedom nu on the log-time scale.
    q : float, default=0.85
        sigma^2 prior calibration quantile q.
    """

    _tag = "aft"

    def __init__(self, nu: float = 6.0, q: float = 0.85) -> None:
        self.nu = nu
        self.q = q


class IntervalCensored(Outcome):
    """The interval-censored outcome, returned by `interval_censored`.

    Experimental.

    Parameters
    ----------
    nu : float, default=6.0
        sigma^2 prior degrees of freedom nu.
    q : float, default=0.85
        sigma^2 prior calibration quantile q.
    """

    _tag = "interval_censored"

    def __init__(self, nu: float = 6.0, q: float = 0.85) -> None:
        self.nu = nu
        self.q = q


class Ordinal(Outcome):
    """The ordinal outcome, returned by `ordinal`. Experimental.

    Parameters
    ----------
    categories : int, optional
        Number of ordered categories K, at least 2. `None` takes the
        category count of an ordered ``Categorical`` response, and is an
        error over integer codes.
    offset : float, optional
        The offset c. `None` resolves at fit to Phi^-1 of the share of
        rows above the first category.
    cutpoint_sd : float, default=1.0
        Standard deviation of the prior on the log-gaps between interior
        cutpoints.
    """

    _tag = "ordinal"

    def __init__(
        self,
        categories: int | None = None,
        offset: float | None = None,
        cutpoint_sd: float = 1.0,
    ) -> None:
        self.categories = categories
        self.offset = offset
        self.cutpoint_sd = cutpoint_sd


class Nominal(Outcome):
    """The nominal outcome, returned by `nominal`. Experimental.

    Parameters
    ----------
    categories : int, optional
        Number of classes K, at least 2. `None` takes the category count of
        a ``Categorical`` response, and is an error over integer codes.
    tau : float, default=1.0
        The prior standard deviation of each contrast.
    sample_tau : bool, default=False
        Whether tau is sampled in place of the value `tau`.
    tau_shape, tau_scale : float
        Shape and scale of the inverse gamma prior of a sampled tau^2.
        Default 2 and 1.
    joint_updates : bool, default=True
        Whether a sampled tau also moves jointly with the cell values.
    """

    _tag = "nominal"

    def __init__(
        self,
        categories: int | None = None,
        tau: float = 1.0,
        sample_tau: bool = False,
        tau_shape: float = 2.0,
        tau_scale: float = 1.0,
        joint_updates: bool = True,
    ) -> None:
        self.categories = categories
        self.tau = tau
        self.sample_tau = sample_tau
        self.tau_shape = tau_shape
        self.tau_scale = tau_scale
        self.joint_updates = joint_updates


class StudentT(Outcome):
    """The Student-t outcome, returned by `student_t`. Experimental.

    Parameters
    ----------
    df : float or sequence of float, default=4.0
        The error degrees of freedom: one value, or a grid of at least
        two strictly increasing values drawn over.
    nu : float, default=6.0
        sigma^2 prior degrees of freedom nu.
    q : float, default=0.85
        sigma^2 prior calibration quantile q.
    """

    _tag = "student_t"

    def __init__(
        self,
        df: float | Sequence[float] = 4.0,
        nu: float = 6.0,
        q: float = 0.85,
    ) -> None:
        self.df = df
        self.nu = nu
        self.q = q


class Laplace(Outcome):
    """The Laplace outcome, returned by `laplace`. Experimental.

    Parameters
    ----------
    nu : float, default=6.0
        sigma^2 prior degrees of freedom nu.
    q : float, default=0.85
        sigma^2 prior calibration quantile q.
    """

    _tag = "laplace"

    def __init__(self, nu: float = 6.0, q: float = 0.85) -> None:
        self.nu = nu
        self.q = q


def gaussian(
    nu: float = 6.0, q: float = 0.85, sigma_hat: str | None = None
) -> Gaussian:
    """Return the Gaussian outcome family.

    One sigma^2 is drawn per sweep. Attaching a variance ensemble
    (``variance_params`` with a positive tessellation count) makes the
    model heteroscedastic, so the residual variance varies with x; that
    model is experimental.

    Parameters
    ----------
    nu : float, default=6.0
        sigma^2 prior degrees of freedom nu. A variance ensemble requires
        nu > 2.
    q : float, default=0.85
        sigma^2 prior calibration quantile q, Pr(sigma < sigma_hat) = q.
    sigma_hat : str, optional
        The estimate the sigma^2 prior is calibrated to:
        ``'least_squares'``, the residual standard deviation of a
        least-squares fit, or the standard deviation of y where there are
        not enough rows for one; or ``'lasso'``, the ten-fold
        cross-validated root mean squared error of a Lasso fit at its best
        penalty, for designs with more columns than rows. The second is
        experimental. `None` is ``'least_squares'``.

    Returns
    -------
    Gaussian
        The family object.

    Examples
    --------
    >>> from thiessen import gaussian
    >>> gaussian(nu=3.0)
    gaussian(nu=3.0)
    """
    return Gaussian(nu=nu, q=q, sigma_hat=sigma_hat)


def probit(
    offset: float | None = None,
    offset_sd: float = 1.0,
    tau: float | None = None,
    tau_shape: float = 2.0,
    tau_scale: float = 1.0,
    joint_updates: bool = True,
) -> Probit:
    """Return the binary probit outcome family. Experimental.

    Binary AddiVortes (Stone, Ogundimu and Gosling, 2025):
    P(y = 1 | x) = Phi(c + f(x)) with Albert and Chib (1993) augmentation.
    The latent scale is fixed at 1 for identification, so a variance
    ensemble is not available under this family.

    tau is the prior standard deviation of f(x): each cell value has the
    prior N(0, tau^2 / m), with tau^2 ~ Inv-Gamma(tau_shape, tau_scale). The
    intercept has the prior c ~ N(0, offset_sd^2). Both are sampled, and
    ``k`` of `TermParams` is rejected.

    Parameters
    ----------
    offset : float, optional
        A fixed value of the intercept c. `None` samples it.
    offset_sd : float, default=1.0
        The prior standard deviation of c.
    tau : float, optional
        A fixed value of tau. `None` samples it. 3 / k is the prior of
        BART's ``pbart``, whose ``k`` is 2.
    tau_shape : float, default=2.0
        The shape of the inverse gamma prior of tau^2.
    tau_scale : float, default=1.0
        The scale of the inverse gamma prior of tau^2, whose mean is
        tau_scale / (tau_shape - 1).
    joint_updates : bool, default=True
        Whether tau and c also move jointly with the cell values (Liu and
        Sabatti, 2000), for mixing. The posterior is the same either way.

    Returns
    -------
    Probit
        The family object.

    References
    ----------
    Liu, J. S. and Sabatti, C. (2000). Generalised Gibbs sampler and
    multigrid Monte Carlo for Bayesian computation. Biometrika 87(2),
    353-369.

    Examples
    --------
    >>> from thiessen import probit
    >>> probit()
    probit()
    >>> probit(tau=1.5)
    probit(tau=1.5)
    """
    return Probit(
        offset=offset,
        offset_sd=offset_sd,
        tau=tau,
        tau_shape=tau_shape,
        tau_scale=tau_scale,
        joint_updates=joint_updates,
    )


def tobit(
    lower: float | None = None,
    upper: float | None = None,
    nu: float = 6.0,
    q: float = 0.85,
) -> Tobit:
    """Return the tobit outcome family. Experimental.

    The type-I tobit model (Tobin 1958) for a response censored at known
    limits: a response value equal to a limit is read as censored on that
    side, and the latent value behind it is drawn by the augmentation of
    Chib (1992). At least one limit is required, and a response value
    beyond a limit is rejected at fit.

    Parameters
    ----------
    lower : float, optional
        The lower censoring limit. `None` is no lower limit.
    upper : float, optional
        The upper censoring limit. `None` is no upper limit.
    nu : float, default=6.0
        sigma^2 prior degrees of freedom nu.
    q : float, default=0.85
        sigma^2 prior calibration quantile q.

    Returns
    -------
    Tobit
        The family object.

    Examples
    --------
    >>> from thiessen import tobit
    >>> tobit(lower=0.0)
    tobit(lower=0.0)
    """
    return Tobit(lower=lower, upper=upper, nu=nu, q=q)


def aft(nu: float = 6.0, q: float = 0.85) -> Aft:
    """Return the accelerated failure time outcome family. Experimental.

    The lognormal accelerated failure time model (Wei 1992) for a
    right-censored time to event, the model of the BART package's
    ``abart``. The response is a structured array of a boolean event
    indicator and a time, the layout of ``sksurv.util.Surv.from_arrays``;
    `predict` is on the log-time scale.

    Parameters
    ----------
    nu : float, default=6.0
        sigma^2 prior degrees of freedom nu on the log-time scale.
    q : float, default=0.85
        sigma^2 prior calibration quantile q.

    Returns
    -------
    Aft
        The family object.

    Examples
    --------
    >>> from thiessen import aft
    >>> aft()
    aft()
    """
    return Aft(nu=nu, q=q)


def interval_censored(nu: float = 6.0, q: float = 0.85) -> IntervalCensored:
    """Return the interval-censored outcome family. Experimental.

    The interval-censoring observation scheme (Sun 2006) for a response
    known only to lie between two row-specific bounds. The response is an
    `(n, 2)` array of lower and upper bounds, an infinite bound for
    one-sided censoring and an equal pair for an exact value.

    Parameters
    ----------
    nu : float, default=6.0
        sigma^2 prior degrees of freedom nu.
    q : float, default=0.85
        sigma^2 prior calibration quantile q.

    Returns
    -------
    IntervalCensored
        The family object.

    Examples
    --------
    >>> from thiessen import interval_censored
    >>> interval_censored()
    interval_censored()
    """
    return IntervalCensored(nu=nu, q=q)


def ordinal(
    categories: int | None = None,
    offset: float | None = None,
    cutpoint_sd: float = 1.0,
) -> Ordinal:
    """Return the ordinal outcome family. Experimental.

    The ordered probit model of Albert and Chib (1993),
    P(y <= k | x) = Phi(gamma_(k+1) - c - f(x)), for an ordered
    ``Categorical`` response or integer codes 0 to K - 1. The latent
    variance is fixed at 1 and the first cutpoint at 0 for
    identification, and the interior cutpoints are drawn on the log-gap
    scale of Albert and Chib (2001). At K = 2 the model is `probit`.
    `FittedModel.predict_proba` gives the category probabilities.

    Parameters
    ----------
    categories : int, optional
        Number of ordered categories K, at least 2. `None` takes the
        category count of an ordered ``Categorical`` response.
    offset : float, optional
        The offset c. `None` resolves at fit to Phi^-1 of the share of
        rows above the first category.
    cutpoint_sd : float, default=1.0
        Standard deviation of the prior on the log-gaps between interior
        cutpoints.

    Returns
    -------
    Ordinal
        The family object.

    Examples
    --------
    >>> from thiessen import ordinal
    >>> ordinal(categories=4)
    ordinal(categories=4)
    """
    return Ordinal(categories=categories, offset=offset, cutpoint_sd=cutpoint_sd)


def nominal(
    categories: int | None = None,
    tau: float = 1.0,
    sample_tau: bool = False,
    tau_shape: float = 2.0,
    tau_scale: float = 1.0,
    joint_updates: bool = True,
) -> Nominal:
    """Return the nominal outcome family. Experimental.

    The label-symmetric multinomial probit model of Stone and Gosling (in
    preparation), for an unordered ``Categorical`` response or integer codes
    0 to K - 1. Each class has a latent utility, normal with unit variance
    about its mean G_k(x), and the class of the largest is observed. The K
    means are the K - 1 normalised Helmert contrasts of one ensemble whose
    cells hold vectors, so the classes share their tessellations and none of
    them is a reference: the posterior does not depend on the order of the
    classes.

    Each contrast of a cell has the prior N(0, tau^2 / m), so that tau is the
    prior standard deviation of a contrast, and ``k`` of `TermParams` is
    rejected. At K = 2 the model is ``probit(offset=0.0)``. A variance
    ensemble, soft membership and the linear basis are not available under
    this family.

    `FittedModel.predict` gives the class probabilities, one column per
    class, and `FittedModel.predict_draws` and `FittedModel.predict_latent`
    have the classes as their last dimension.

    Parameters
    ----------
    categories : int, optional
        Number of classes K, at least 2. `None` takes the category count of
        a ``Categorical`` response.
    tau : float, default=1.0
        The value of tau.
    sample_tau : bool, default=False
        Whether tau is sampled in place of the value `tau`.
    tau_shape, tau_scale : float
        Shape and scale of the inverse gamma prior of a sampled tau^2.
        Default 2 and 1.
    joint_updates : bool, default=True
        Whether a sampled tau also moves jointly with the cell values, as in
        `probit`.

    Returns
    -------
    Nominal
        The family object.

    Examples
    --------
    >>> from thiessen import nominal
    >>> nominal(categories=3)
    nominal(categories=3)
    """
    return Nominal(
        categories=categories,
        tau=tau,
        sample_tau=sample_tau,
        tau_shape=tau_shape,
        tau_scale=tau_scale,
        joint_updates=joint_updates,
    )


def student_t(
    df: float | Sequence[float] = 4.0,
    nu: float = 6.0,
    q: float = 0.85,
) -> StudentT:
    """Return the Student-t outcome family. Experimental.

    The independent Student-t model of Geweke (1993) for a continuous
    response with outliers, drawn through its scale-mixture
    representation. The degrees of freedom are fixed at a value, or drawn
    each sweep over a grid carrying a uniform prior; no continuous
    sampler over them exists, df being weakly identified.

    Parameters
    ----------
    df : float or sequence of float, default=4.0
        The error degrees of freedom: one value, or a grid of at least
        two strictly increasing values drawn over.
    nu : float, default=6.0
        sigma^2 prior degrees of freedom nu.
    q : float, default=0.85
        sigma^2 prior calibration quantile q.

    Returns
    -------
    StudentT
        The family object.

    Examples
    --------
    >>> from thiessen import student_t
    >>> student_t(df=[3.0, 6.0, 12.0])
    student_t(df=[3.0, 6.0, 12.0])
    """
    return StudentT(df=df, nu=nu, q=q)


def laplace(nu: float = 6.0, q: float = 0.85) -> Laplace:
    """Return the Laplace outcome family. Experimental.

    The Laplace model for a continuous response with outliers, drawn
    through the normal-exponential mixture of Park and Casella (2008).
    The errors have exponential tails, so a wild observation is
    discounted at rate 1/|r| against the Student-t model's 1/r^2.

    Parameters
    ----------
    nu : float, default=6.0
        sigma^2 prior degrees of freedom nu.
    q : float, default=0.85
        sigma^2 prior calibration quantile q.

    Returns
    -------
    Laplace
        The family object.

    Examples
    --------
    >>> from thiessen import laplace
    >>> laplace()
    laplace()
    """
    return Laplace(nu=nu, q=q)
