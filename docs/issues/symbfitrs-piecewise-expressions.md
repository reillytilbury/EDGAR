# Support piecewise expressions: comparisons, `where(condition, a, b)` and `clip`

**What I was doing.** Fitting orientation-tuning-curve models from neuroscience with
symbfitrs 0.3.4 (Python 3.12, macOS arm64, installed from PyPI). One model is an asymmetric
double generalized Gaussian where each lobe has independent left and right widths:

```python
d = wrap(theta - centre)  # circular distance, in [-pi, pi]
width = where(d >= 0, width_right, width_left)
peak = amplitude * exp(-0.5 * (abs(d) / width) ** exponent)
```

**What happens.** `compile` rejects it: comparisons and `where` are not in the grammar. The
supported list is `+ - * / ^ (or **), exp, log, sqrt, sin, cos, sinh, cosh, tanh, asin, acos,
atan, abs, sign, erf, erfc, max, min, pow and pi`.

**Workarounds and why they are not enough.**

- `0.5*(left+right) + 0.5*(right-left)*sign(d)` is exact away from `d = 0`, but `sign` is
  piecewise constant, so the derivative with respect to `left`/`right` is zero. `d = 0` is the
  peak of the tuning curve - exactly where the fit needs a gradient - so the widths cannot be
  learned from a start that is symmetric.
- `max`/`min` select between values, but not between parameters based on the sign of another
  variable: `max(left, right)` picks the larger width, not the width on the correct flank.
- Splitting the model into one expression per flank is not possible because `fit` fits all
  parameters jointly on one expression.

**Request.** Please support piecewise selection, at minimum:

1. Comparisons `(a < b)`, `(a <= b)`, `(a > b)`, `(a >= b)` evaluating to 0 or 1.
2. `where(condition, a, b)` (or an equivalent `if`/`select` function).
3. Optionally `clip(x, low, high)`, which several tuning models use to keep widths positive.

An exact step is fine; a smooth step (for example an optional steepness argument) would be
even better for gradient-based fitting, since the `sign` workaround has zero gradient at the
switch point.

**Example.** With this support the model above compiles as
`a*exp(-0.5*(abs(d)/where(d >= 0, w_r, w_l))**p)` and can be benchmarked against its Gaussian
special case (`w_l == w_r`, `p == 2`) - exactly the kind of nested-model comparison
symbfitrs is fast at.
