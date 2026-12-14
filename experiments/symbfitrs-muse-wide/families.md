# Equation families

## Accuracy and complexity front

- MSE 2.82647, score 28.3847, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks*(cos(theta-m-ds1)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks*(cos(theta-m-pi-d-ds2)-1))`
- MSE 2.83025, score 28.4125, 11 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`
- MSE 2.83096, score 28.4096, 10 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - surr*exp(ks*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - surr*ratio*exp(ks*(cos(theta-m-pi-d)-1))`
- MSE 2.83242, score 28.4142, 9 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`
- MSE 2.83729, score 28.4429, 7 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`
- MSE 2.85152, score 28.5652, 5 parameters: `b + exp(c0 + c1*cos(theta-m) + c2*cos(2*(theta-m)))`

## 1. MSE 2.82647 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks*(cos(theta-m-ds1)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks*(cos(theta-m-pi-d-ds2)-1))`

## 2. MSE 2.82702 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d+ds)-1))`

## 3. MSE 2.82730 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks*(cos(theta-m-ds1)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks*(cos(theta-m-pi-d-ds1*r)-1))`

## 4. MSE 2.82740 · 12 parameters · 1 equation(s)

`b + a1*(1+q*sin(theta-m)*(1-cos(theta-m)))*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*(1+q*sin(theta-m-pi-d)*(1-cos(theta-m-pi-d)))*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`

## 5. MSE 2.82810 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)+q*sin(theta-m)*(1-cos(theta-m))) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)+q*sin(theta-m-pi-d)*(1-cos(theta-m-pi-d))) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`

## 6. MSE 2.82815 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks*(cos(theta-m-ds1)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks*(cos(theta-m-pi-d+ds2)-1))`

## 7. MSE 2.82819 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d-ds)-1))`

## 8. MSE 2.82888 · 12 parameters · 1 equation(s)

`b + a1*exp(k*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds1)-1)) + a2*exp(k*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d-ds2)-1))`

## 9. MSE 2.82894 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - sa*exp(ks1*(cos(theta-m-ds1)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - sa*exp(ks2*(cos(theta-m-pi-d-ds2)-1))`

## 10. MSE 2.82898 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d-0.5*ds)-1))`

## 11. MSE 2.82980 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds*(sqrt(k2)/sqrt(k1)))-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d-ds)-1))`

## 12. MSE 2.83025 · 11 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`

**Family:** Asymmetric double von Mises with a difference-of-Gaussians anti-preferred lobe

The family claims each neuron has a narrow preferred von Mises lobe plus an opposite lobe formed by a narrow excitatory and broad suppressive von Mises, allowing asymmetric orientation/direction tuning. Fitted values are broadly plausible, with a small d and sharp preferred tuning, but as1/ks1 and as2/ks2 are centered identically and trade off degenerately, and the 11-parameter fit barely improves held-out error over a double-Gaussian baseline, suggesting overparameterization.

- `b`: Baseline spontaneous firing rate.
- `a1`: Peak excitatory gain at the preferred orientation.
- `k1`: Concentration, inversely related to tuning width, of the preferred excitatory lobe.
- `as1`: Amplitude of a broad suppressive von Mises component centered at the anti-preferred orientation; degenerate with as2.
- `ks1`: Concentration, inversely related to width, of the as1 suppressive component; degenerate with ks2.
- `a2`: Peak excitatory gain of the anti-preferred, opposite lobe.
- `k2`: Concentration, inversely related to tuning width, of the anti-preferred excitatory lobe.
- `as2`: Amplitude of a broad suppressive von Mises component at the anti-preferred orientation; degenerate with as1.
- `ks2`: Concentration, inversely related to width, of the as2 suppressive component; degenerate with ks1.
- `m`: Preferred orientation.
- `d`: Deviation of the anti-preferred lobe from exactly pi radians opposite the preferred orientation.

## 13. MSE 2.83046 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)+h*(cos(theta-m)-1)**3) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)+h*(cos(theta-m-pi-d)-1)**3) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`

## 14. MSE 2.83057 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds/sqrt(k1))-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d+ds/sqrt(k2))-1))`

## 15. MSE 2.83096 · 10 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - surr*exp(ks*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - surr*ratio*exp(ks*(cos(theta-m-pi-d)-1))`

**Family:** Double von Mises with shared surround suppression

This family claims each neuron has a primary preferred-orientation peak and a weaker, slightly offset opposite-orientation peak, each flanked by a shared suppressive surround. Fitted values are broadly plausible for sharp V1 tuning but show strong a/surr and k/ks degeneracies, very narrow peaks, and barely improve held-out error over the double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate in the absence of oriented stimulation.
- `a1`: Peak excitatory gain of the primary preferred-orientation response.
- `k1`: Inverse tuning width (sharpness) of the primary peak, with larger values meaning narrower tuning.
- `surr`: Amplitude of broad surround suppression centered on the preferred orientation, degenerate with a1 at the peak.
- `ks`: Inverse width of the shared surround suppression, with larger values meaning a narrower surround.
- `a2`: Peak excitatory gain of the secondary opposite-orientation response.
- `k2`: Inverse tuning width (sharpness) of the secondary peak.
- `ratio`: Relative strength of surround suppression at the secondary peak compared with the primary peak.
- `m`: Preferred orientation of the primary peak.
- `d`: Angular offset of the secondary peak from exactly opposite the preferred orientation.

## 16. MSE 2.83149 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)+h*(cos(theta-m)-1)**2) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)+h*(cos(theta-m-pi-d)-1)**2) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`

## 17. MSE 2.83170 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds/sqrt(k1))-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d-ds/sqrt(k2))-1))`

## 18. MSE 2.83242 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`

**Family:** Difference-of-von-Mises with opposite secondary lobe

The family claims a neuron has a sharp main von Mises peak sharpened by a broader subtractive component at the same orientation, plus a substantial secondary peak almost exactly opposite, implying largely bidirectional/non-direction-selective tuning with slight asymmetry. The fitted values are qualitatively plausible (baseline ~1.3, net peak ~3.8, d~4.5 degrees), but k1=53 and k2=36 imply very narrow lobes and a1/as1 and b trade off degenerately in a difference-of-von-Mises, so individual amplitudes/widths are poorly identified and the negligible held-out gain over the double-Gaussian baseline (2.83 vs 2.86) suggests overparameterization.

- `b`: Baseline spontaneous firing rate far from preferred orientation.
- `a1`: Peak gain/amplitude of the main excitatory von Mises lobe at the preferred orientation.
- `k1`: Concentration, i.e. inverse tuning width, of the main excitatory lobe; larger means narrower tuning.
- `as1`: Amplitude of a broad subtractive/suppressive von Mises component centered at the same preferred orientation, sharpening the net peak.
- `ks1`: Concentration, i.e. inverse width, of the subtractive component; smaller than k1 means it is broader than the excitatory lobe.
- `a2`: Amplitude of a secondary excitatory lobe near the opposite orientation/direction.
- `k2`: Concentration, i.e. inverse tuning width, of the secondary opposite lobe.
- `m`: Preferred orientation (or direction) of the main peak.
- `d`: Angular deviation of the secondary lobe from exactly opposite the preferred orientation, m+pi.

## 19. MSE 2.83246 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds/sqrt(ks1))-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d-ds/sqrt(ks2))-1))`

## 20. MSE 2.83275 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1))*(1+h*(1-cos(theta-m))**2) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))*(1+h*(1-cos(theta-m-pi-d))**2) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`

## 21. MSE 2.83296 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(1+q1*tanh(3*sin(theta-m)))*(cos(theta-m)-1)) + a2*exp(k2*(1+q2*tanh(3*sin(theta-m-pi-d)))*(cos(theta-m-pi-d)-1))`

**Family:** Skewed double von Mises

This family claims each neuron has a primary orientation lobe and a second, independently scaled, skewed and slightly misaligned opposite lobe, i.e. imperfect pi-periodicity with asymmetric flanks. The fit is only marginally plausible, with very narrow tuning (k~46), a large 0.43 rad opposite-lobe offset and near-zero skews that make q1/q2 and partly a/k degenerate while barely beating the double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate far from preferred orientations.
- `a1`: Peak gain/amplitude of the primary orientation lobe above baseline.
- `a2`: Peak gain/amplitude of the opposite orientation lobe above baseline.
- `k1`: Concentration controlling primary lobe width/sharpness, larger meaning narrower tuning.
- `k2`: Concentration controlling opposite lobe width/sharpness, larger meaning narrower tuning.
- `m`: Preferred orientation of the primary lobe.
- `d`: Deviation of the second lobe from exactly pi opposite the preferred orientation.
- `q1`: Skew/asymmetry of the primary lobe flanks, tilting one side versus the other.
- `q2`: Skew/asymmetry of the opposite lobe flanks, tilting one side versus the other.

## 22. MSE 2.83314 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*exp(q*sin(theta-m))*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*exp(q*sin(theta-m-pi-d))*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`

## 23. MSE 2.83369 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*exp(q*sin(theta-m))*(cos(theta-m)-1)) - as1*exp(ks1*exp(q*sin(theta-m))*(cos(theta-m)-1)) + a2*exp(k2*exp(q*sin(theta-m-pi-d))*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*exp(q*sin(theta-m-pi-d))*(cos(theta-m-pi-d)-1))`

## 24. MSE 2.83391 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*exp(q*sin(theta-m))*(cos(theta-m)-1)) - as1*exp(ks1*exp(q*sin(theta-m)**3)*(cos(theta-m)-1)) + a2*exp(k2*exp(q*sin(theta-m-pi-d))*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*exp(q*sin(theta-m-pi-d)**3)*(cos(theta-m-pi-d)-1))`

## 25. MSE 2.83401 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*(1+cos(theta-m))/2 + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*(1+cos(theta-m-pi-d))/2`

**Family:** Double von Mises with broad cosine pedestals

The family claims the neuron has two narrow von Mises peaks about 180 degrees apart, each on a broad cosine pedestal, allowing asymmetric double-peaked orientation tuning. The fit is biologically implausible and degenerate, with negative baseline and negative suppression amplitudes, extremely large k1 and k2 implying implausibly narrow peaks, a near-equal opposite peak offset by d=0.252 rad, and b/as/k trade-offs, yielding almost no held-out improvement over the double-Gaussian baseline.

- `b`: Baseline spontaneous firing-rate offset.
- `a1`: Peak gain/amplitude of the primary preferred-orientation component.
- `k1`: Concentration/sharpness of the primary peak, inversely related to tuning width and degenerate with a1 and as1.
- `as1`: Amplitude of a broad cosine pedestal/suppression aligned with the primary peak, degenerate with b, a1, and k1.
- `a2`: Peak gain/amplitude of the secondary, roughly opposite-orientation component.
- `k2`: Concentration/sharpness of the secondary peak, inversely related to its tuning width and degenerate with a2 and as2.
- `as2`: Amplitude of a broad cosine pedestal/suppression aligned with the secondary peak, degenerate with b, a2, and k2.
- `m`: Preferred orientation, the center angle of the primary peak.
- `d`: Angular offset of the secondary peak from exactly pi radians opposite the primary.

## 26. MSE 2.83433 · 9 parameters · 1 equation(s)

`b + a1*(1+t1*sin(theta-m))*exp(k1*(cos(theta-m)-1)) + a2*(1+t2*sin(theta-m-pi-d))*exp(k2*(cos(theta-m-pi-d)-1))`

**Family:** Skewed double von Mises

This family claims a neuron has two von Mises lobes roughly 180 degrees apart, each with independent amplitude, width, and skew. Most fitted values are plausible for sharp orientation tuning, but k1~37 and k2~33 imply very narrow ~10 degree tuning, d~0.20 rad is a modest offset, and t1~-1.38 is implausibly large and likely degenerate with m, consistent with barely improved held-out error over the double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate when unstimulated.
- `a1`: Peak gain/amplitude of the preferred-orientation lobe, degenerate with k1 in trading peak height against width.
- `a2`: Peak gain/amplitude of the opposite-orientation lobe, degenerate with k2 in trading peak height against width.
- `k1`: Concentration/inverse tuning width of the preferred lobe, with larger values meaning narrower tuning.
- `k2`: Concentration/inverse tuning width of the opposite lobe, with larger values meaning narrower tuning.
- `m`: Preferred orientation/mean direction of the main lobe, partly degenerate with t1 which shifts its apparent peak.
- `d`: Angular deviation of the second lobe from exactly opposite the preferred orientation.
- `t1`: Sinusoidal skew/asymmetry of the preferred lobe, with |t1|>1 allowing non-physical negative modulation.
- `t2`: Sinusoidal skew/asymmetry of the opposite lobe.

## 27. MSE 2.83503 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*exp(q*sin(theta-m))*(cos(theta-m)-1)) - as1*exp(ks1*exp(0.5*q*sin(theta-m))*(cos(theta-m)-1)) + a2*exp(k2*exp(q*sin(theta-m-pi-d))*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*exp(0.5*q*sin(theta-m-pi-d))*(cos(theta-m-pi-d)-1))`

## 28. MSE 2.83539 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*exp(q*sin(theta-m))*(cos(theta-m)-1)) - as1*exp(ks1*exp(-q*sin(theta-m))*(cos(theta-m)-1)) + a2*exp(k2*exp(q*sin(theta-m-pi-d))*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*exp(-q*sin(theta-m-pi-d))*(cos(theta-m-pi-d)-1))`

## 29. MSE 2.83563 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*exp(q*sin(theta-m))*(cos(theta-m)-1)) - as1*exp(ks1*exp(q*(ks1/k1)*sin(theta-m))*(cos(theta-m)-1)) + a2*exp(k2*exp(q*sin(theta-m-pi-d))*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*exp(q*(ks2/k2)*sin(theta-m-pi-d))*(cos(theta-m-pi-d)-1))`

## 30. MSE 2.83646 · 9 parameters · 1 equation(s)

`b + exp(c0 + c1*cos(theta-m-p1) + c2*cos(2*(theta-m-p2)) + c3*cos(3*(theta-m-p3)))`

## 31. MSE 2.83729 · 7 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1))`

**Family:** Offset double von Mises

The family claims each neuron has a narrow primary tuning lobe plus a substantial secondary lobe displaced from the exact antipode, breaking strict pi-periodicity/opposite symmetry. The fitted baseline and gains are plausible, but k1~k2~28 implies implausibly sharp ~25 degree FWHM tuning, d~0.41 rad is a large asymmetry, and k1/k2 and m/d are partly degenerate, with held-out error barely better than baseline suggesting overfitting.

- `b`: Baseline spontaneous firing rate in the absence of a preferred stimulus.
- `a1`: Peak gain/amplitude of the primary lobe at the preferred direction/orientation.
- `a2`: Peak gain/amplitude of the secondary lobe near the opposite direction.
- `m`: Preferred orientation/direction, i.e. the location of the primary peak.
- `d`: Deviation of the secondary peak from exactly opposite the primary peak, measuring antipodal asymmetry.
- `k1`: Concentration of the primary von Mises lobe, inversely related to its tuning width.
- `k2`: Concentration of the secondary von Mises lobe, inversely related to its tuning width.

## 32. MSE 2.83983 · 7 parameters · 1 equation(s)

`b + exp(c0 + c1*cos(theta-m) + c2*cos(2*(theta-m)) + s1*sin(theta-m) + s2*sin(2*(theta-m)))`

## 33. MSE 2.84223 · 12 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*exp(q*sin(theta-m))*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*exp(q*sin(theta-m-pi-d))*(cos(theta-m-pi-d)-1))`

## 34. MSE 2.84359 · 9 parameters · 1 equation(s)

`b + a1*((1+r1)/2*exp(-wrap(theta-m-d1)**2/(2*s**2))+(1-r1)/2*exp(-wrap(theta-m+d1)**2/(2*s**2))) + a2*((1+r2)/2*exp(-wrap(theta-m-pi-d2)**2/(2*s**2))+(1-r2)/2*exp(-wrap(theta-m-pi+d2)**2/(2*s**2)))`

**Family:** Split double-Gaussian direction tuning

This family claims direction tuning consists of preferred and opposite lobes 180 degrees apart, each split into two narrow sub-Gaussians of shared width and possibly unequal weight. The fit is biologically implausible and degenerate, with s≈0.09 rad and d1≈0.19 rad implying a notched, bimodal preferred lobe, sign-degenerate d2/r2, and s trading off against d1/d2, while held-out error barely improves over a simple double Gaussian.

- `m`: Preferred direction, the center of the primary tuning lobe.
- `b`: Spontaneous baseline firing rate in the absence of stimulus drive.
- `a1`: Peak response gain of the preferred-direction lobe.
- `a2`: Peak response gain of the opposite-direction lobe, indexing direction selectivity.
- `s`: Shared width (standard deviation) of each narrow sub-Gaussian.
- `d1`: Half-separation between the two subpeaks making up the preferred lobe.
- `d2`: Half-separation between the two subpeaks making up the opposite lobe.
- `r1`: Asymmetry in weighting between the two preferred-lobe subpeaks.
- `r2`: Asymmetry in weighting between the two opposite-lobe subpeaks.

## 35. MSE 2.84363 · 8 parameters · 1 equation(s)

`b + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)) + a3*exp(-wrap(theta-m2)**2/(2*s**2)) + a4*exp(-wrap(theta-m2-pi)**2/(2*s**2))`

## 36. MSE 2.84378 · 11 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - c1*exp(k1/r1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - c2*exp(k2/r2*(cos(theta-m-pi-d)-1))`

## 37. MSE 2.84452 · 10 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) - c1*exp(k1*r*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - c2*exp(k2*r*(cos(theta-m-pi-d)-1))`

**Family:** Double difference-of-von-Mises (opposite-lobe Mexican-hat)

The family claims each neuron has two opposite orientation lobes, each formed by a broad von Mises excitation minus a narrower von Mises suppression centered at the same angle. The fit is biologically implausible and degenerate: large a1/a2 and c1/c2 largely cancel, k1*r and k2*r imply an unrealistically sharp central dip, and held-out error barely improves on the double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate.
- `a1`: Peak gain of the excitatory lobe at the preferred orientation.
- `a2`: Peak gain of the excitatory lobe opposite the preferred orientation.
- `c1`: Amplitude of the narrow subtractive component at the preferred orientation.
- `c2`: Amplitude of the narrow subtractive component at the opposite orientation.
- `m`: Preferred orientation angle.
- `d`: Deviation of the second lobe from exactly pi radians opposite the preferred orientation.
- `k1`: Concentration, i.e. inverse tuning width, of the primary excitatory lobe.
- `k2`: Concentration, i.e. inverse tuning width, of the opposite excitatory lobe.
- `r`: Ratio of subtractive to excitatory concentration, controlling how much narrower suppression is than excitation.

## 38. MSE 2.84969 · 8 parameters · 1 equation(s)

`b + a1*(w*exp(-wrap(theta-m-dl)**2/(2*s**2))+(1-w)*exp(-wrap(theta-m-dr)**2/(2*s**2))) + a2*(w*exp(-wrap(theta-m-pi-dl)**2/(2*s**2))+(1-w)*exp(-wrap(theta-m-pi+dr)**2/(2*s**2)))`

**Family:** Mirrored split-peak double Gaussian

The family claims each of two opposite-direction peaks is a mirrored mixture of two narrow Gaussians offset from a common center, producing asymmetric tuning. The fit is biologically implausible and degenerate: s=0.09 rad is compensated by a large dr=-0.38 rad crossing dl=0.05 rad to fake a broader skewed peak, a2 nearly equals a1 implying little direction selectivity, and held-out error barely improves over a double Gaussian.

- `m`: Preferred direction of the primary peak.
- `b`: Baseline spontaneous firing rate.
- `a1`: Peak gain/amplitude of the preferred-direction component.
- `a2`: Peak gain/amplitude of the opposite-direction component, indexing direction selectivity.
- `s`: Shared Gaussian tuning width (sigma) of the subcomponents.
- `dl`: Offset of the w-weighted subcomponent from m, repeated at m+pi.
- `dr`: Offset of the (1-w)-weighted subcomponent from m, sign-mirrored at m+pi; its large negative fitted value trades off degenerately with dl, w, and s.
- `w`: Mixture weight between the two offset subcomponents, controlling peak asymmetry/skew and degenerately trading off with dl, dr, and s.

## 39. MSE 2.85152 · 5 parameters · 1 equation(s)

`b + exp(c0 + c1*cos(theta-m) + c2*cos(2*(theta-m)))`

## 40. MSE 2.85205 · 6 parameters · 1 equation(s)

`b + (1+g*cos(4*theta))*(a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))`

