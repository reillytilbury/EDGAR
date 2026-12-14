# Frontier session report

Run on 14 Dec 2026 from 03:04 to 09:00 UTC, with `muse-ember-1.1` proposing equations and
`symbfitrs` 0.3.4 fitting them. One run of 180 episodes on the pinned Stringer gratings
recording, strict-holdout-v1 split, 10 starts per fit.

## Outcome

- Status: complete, 180 of 180 episodes.
- 280 distinct fitted equations, every one a distinct structural family.
- 8 distinct idea mechanisms.
- 76 equations interpreted in neuroscience terms by Muse.
- 5 fits confirmed of 51 tested: lower whole-curve MSE than the double Gaussian and every
  used parent, with no 30-degree bin regressing over 5%.

The double Gaussian scores MSE 2.8603 on the exploration cohort and 2.9824 on the confirmation
cohort. The best exploratory family reaches 2.8297 (9 parameters).

## Confirmed equations (confirmation cohort)

| Node | MSE | Params | Equation |
| --- | ---: | ---: | --- |
| idea-54 | 2.9722 | 6 | `b+(a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/(1+q*(a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2))))` |
| idea-16 | 2.9769 | 6 | `b + a1*((1-w)*exp(-0.5*(wrap(theta-m)/s)**2) + w*exp(-abs(wrap(theta-m))/s)) + a2*((1-w)*exp(-0.5*(wrap(theta-m-pi)/s)**2) + w*exp(-abs(wrap(theta-m-pi))/s))` |
| idea-10 | 2.9778 | 6 | `b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi-d)/s)**2)` |
| idea-51 | 2.9783 | 7 | `b + c*cos(theta-p) + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))` |
| idea-2 | 2.9797 | 6 | `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)` |

## What the interpretations say

Across the 76 interpreted equations the recurring reading is: `b` is the spontaneous rate,
`a1`/`a2` are the peak gains at the preferred and opposite orientation, `m` is the preferred
orientation, and `s` is the tuning width. Most additional shape parameters (`p`, `k`, `q`,
`w`, mixture weights) were judged degenerate with width or amplitude: the extra freedom
rarely buys held-out accuracy. Several fits were flagged as biologically implausible because a
mixture or saturation weight left its valid range (for example `w > 1` or `q < 0`), which the
parameter meanings make visible even when the fit score looks fine.

## Files

- `families.md` / `families.jsonl`: every family with its best equation, MSE, score and count.
- `interpretations.jsonl`: Muse's parameter-by-parameter reading of each equation.
- `status.md`: the final session status.
