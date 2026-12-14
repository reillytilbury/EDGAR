# Equation families

## Accuracy and complexity front

- MSE 2.82972, score 28.3872, 9 parameters: `b + a1*exp(k1*(cos(theta-m1)-1)*(1+q1*sin(theta-m1))) + a2*exp(k2*(cos(theta-m2)-1)*(1+q2*sin(theta-m2)))`
- MSE 2.84599, score 28.5299, 7 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-d)-1))`
- MSE 2.85017, score 28.5617, 6 parameters: `b+(a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/sqrt(1+(q*(a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2))))**2)`

## 1. MSE 2.82972 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m1)-1)*(1+q1*sin(theta-m1))) + a2*exp(k2*(cos(theta-m2)-1)*(1+q2*sin(theta-m2)))`

**Family:** Skewed double von Mises

This family claims the neuron has a dominant skewed von Mises tuning peak plus a weaker skewed secondary peak roughly opposite in direction, on a spontaneous baseline. The starting values are biologically plausible for a direction-selective cell, but skew, width, centre, amplitude and baseline parameters are partly degenerate and the negligible held-out gain over the symmetric double-Gaussian suggests overfitting rather than a real asymmetry.

- `b`: Baseline spontaneous firing rate when no orientation drives the cell.
- `a1`: Peak response amplitude or gain of the primary tuning component.
- `a2`: Peak response amplitude or gain of the weaker secondary tuning component.
- `m1`: Preferred orientation or direction of the primary component.
- `m2`: Preferred orientation or direction of the secondary component.
- `k1`: Concentration controlling the tuning width of the primary component, with larger values giving narrower tuning.
- `k2`: Concentration controlling the tuning width of the secondary component, with larger values giving narrower tuning.
- `q1`: Skewness or asymmetry of the primary tuning curve flanks.
- `q2`: Skewness or asymmetry of the secondary tuning curve flanks.

## 2. MSE 2.84599 · 7 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-d)-1))`

## 3. MSE 2.84830 · 8 parameters · 1 equation(s)

`b + c*cos(theta-p) + d*cos(theta-p)**3 + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`

## 4. MSE 2.85017 · 6 parameters · 1 equation(s)

`b+(a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/sqrt(1+(q*(a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2))))**2)`

## 5. MSE 2.85148 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m1)/s1)**p1) + a2*exp(-0.5*abs(wrap(theta-m2)/s2)**p2)`

## 6. MSE 2.85457 · 9 parameters · 1 equation(s)

`b + c*cos(theta-p) + d*cos(2*theta-q) + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`

## 7. MSE 2.85552 · 9 parameters · 1 equation(s)

`b + c*cos(theta-p) + d*(exp(cos(theta-q))-1.718281828) + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`

## 8. MSE 2.85594 · 6 parameters · 1 equation(s)

`b+(a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))*exp(-q*(a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2))))`

**Family:** Double-Gaussian with exponential saturation

The family claims the neuron has two opposite orientation peaks pi apart with a shared width, passed through an activity-dependent exponential nonlinearity G*exp(-qG) representing saturation or gain control. The fitted mean q=-1.34 is biologically implausible because it implies explosive superlinear amplification rather than saturation, and q is strongly degenerate with a1 and a2, consistent with essentially no held-out improvement over the double-Gaussian baseline.

- `m`: Preferred orientation, the center of the primary tuning peak.
- `b`: Baseline or spontaneous firing rate in the absence of stimulation.
- `a1`: Peak amplitude/gain of the Gaussian at the preferred orientation m.
- `a2`: Peak amplitude/gain of the opposite Gaussian at m+pi, allowing unequal opposite peaks.
- `s`: Shared tuning width (sigma) of both Gaussian peaks.
- `q`: Strength of exponential gain control/saturation applied to total Gaussian drive, with positive values compressing responses.

## 9. MSE 2.85608 · 7 parameters · 1 equation(s)

`b + c*cos(theta-p) + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`

**Family:** Double-Gaussian plus cosine modulation

This family claims the neuron is orientation-tuned with equal-width Gaussian peaks at opposite orientations plus a weak 360-degree sinusoidal modulation. The fitted near-equal a1 and a2, small negative c, and narrow s are broadly plausible for an orientation-selective cell, but c and p are degenerate and the cosine term is redundant with the a1-a2 difference, explaining the negligible improvement over the double-Gaussian baseline.

- `m`: Preferred orientation, the location of the primary tuning peak.
- `b`: Baseline or spontaneous firing rate in the absence of tuning.
- `a1`: Peak response gain above baseline at the preferred orientation.
- `a2`: Peak response gain above baseline at the opposite orientation.
- `s`: Tuning width, the shared Gaussian standard deviation of both peaks.
- `c`: Amplitude of the 360-degree cosine modulation, indexing direction-selective asymmetry.
- `p`: Phase of the cosine modulation, indicating where its maximum occurs.

## 10. MSE 2.85733 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi-dm)/(s+ds))**p)`

## 11. MSE 2.85782 · 7 parameters · 1 equation(s)

`b + c*cos(theta) + d*sin(theta) + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`

**Family:** Double-Gaussian orientation tuning with first-harmonic directional modulation

The family claims an orientation-tuned neuron with two equal-width peaks pi apart, plus a weak sinusoidal directional bias on a baseline. The fitted values are broadly plausible, with a1 approximately equal to a2 and c and d near zero indicating orientation rather than direction selectivity, but b is degenerate with a1/a2 and c/d are redundant with a1-a2, and the very narrow s=0.13 rad and negligible held-out improvement over the double-Gaussian baseline suggest overparameterization.

- `m`: Preferred orientation, the center of the primary Gaussian peak in radians.
- `b`: Baseline or spontaneous firing rate offset present at all orientations.
- `a1`: Peak response gain above baseline at the preferred orientation m.
- `a2`: Peak response gain above baseline at the opposite orientation m+pi.
- `s`: Shared tuning width (standard deviation) of both Gaussian peaks.
- `c`: Cosine first-harmonic coefficient, encoding directional modulation along the cos(theta) axis.
- `d`: Sine first-harmonic coefficient, encoding directional modulation along the sin(theta) axis.

## 12. MSE 2.85797 · 8 parameters · 1 equation(s)

`b + c*cos(theta-p) + d*cos(2*(theta-p)) + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`

**Family:** Double-Gaussian plus cosine harmonics

This family claims the neuron combines narrow double-peaked Gaussian tuning with broad sinusoidal direction and orientation modulation. The fitted values are largely plausible but the harmonics are near zero, making p degenerate and unidentifiable, and the negligible held-out improvement over the double-Gaussian baseline suggests the extra terms add no real biological signal.

- `m`: Preferred orientation of the primary tuning peak.
- `b`: Baseline spontaneous firing rate offset.
- `a1`: Peak response gain at the preferred orientation.
- `a2`: Peak response gain at the opposite orientation (m+pi).
- `s`: Shared Gaussian tuning width of both peaks.
- `c`: Amplitude of the 360-degree (direction-selective) cosine modulation.
- `p`: Shared phase of the cosine modulations.
- `d`: Amplitude of the 180-degree (orientation-selective) cosine modulation.

## 13. MSE 2.85805 · 9 parameters · 1 equation(s)

`b + a1*exp(k1*(cos(wrap(theta-m1)-q1*sin(wrap(theta-m1)))-1)) + a2*exp(k2*(cos(wrap(theta-m2)-q2*sin(wrap(theta-m2)))-1))`

## 14. MSE 2.85905 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m2)/(s*(1+abs(r))))**p)`

## 15. MSE 2.85918 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi-dm)/sqrt(s**2+ds**2))**p)`

## 16. MSE 2.85922 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi-dm)/(s*r))**p)`

## 17. MSE 2.85925 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi-dm)/(s*r))**p2)`

## 18. MSE 2.85928 · 7 parameters · 1 equation(s)

`b*exp(c*cos(theta-p)) + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`

**Family:** Double Gaussian with von Mises baseline

This family claims the neuron combines two narrow unequal Gaussian peaks pi apart on a broad sinusoidally modulated baseline. The fit is biologically dubious because the peaks are implausibly narrow, the baseline peak is misaligned with the preferred orientation, b and c trade off, and held-out error is essentially unchanged from the double-Gaussian baseline.

- `m`: Preferred orientation of the primary tuning peak.
- `b`: Overall scale of the broad baseline or spontaneous activity component.
- `a1`: Peak gain or amplitude of the primary Gaussian tuning peak.
- `a2`: Peak gain or amplitude of the secondary peak opposite in direction at m plus pi.
- `s`: Shared tuning width of the two Gaussian peaks.
- `c`: Modulation depth or concentration of the baseline component, degenerate with b when small.
- `p`: Preferred orientation of the broad baseline component, potentially degenerate with m and the peaks.

## 19. MSE 2.85929 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s*(1+abs(u))))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*(1+abs(v))))**2)`

## 20. MSE 2.85957 · 6 parameters · 1 equation(s)

`b+a1*exp(-wrap(theta-m)**2/(2*s**2))/(1+q*a1*exp(-wrap(theta-m)**2/(2*s**2)))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2))/(1+q*a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))`

## 21. MSE 2.85988 · 6 parameters · 1 equation(s)

`b + a1*((1-w)*exp(-0.5*(wrap(theta-m)/s)**2) + w*exp(-abs(wrap(theta-m))/s)) + a2*((1-w)*exp(-0.5*(wrap(theta-m-pi)/s)**2) + w*exp(-abs(wrap(theta-m-pi))/s))`

**Family:** Double Gaussian-Laplace mixture

The family claims the neuron has peaks at m and m+pi with shared width s and Gaussian/Laplace shape mix w, amplitudes a1 and a2, and baseline b. Fitted m, b, s and a1 approximately equal to a2 are plausible for a pi-periodic orientation cell, but w=-0.66 lies outside [0,1], so it is not a true mixture and a1, a2 and w trade off to sharpen the peak with essentially no held-out improvement over baseline.

- `m`: Preferred orientation (or direction) of the main tuning peak.
- `b`: Spontaneous/baseline firing rate in the absence of a stimulus.
- `a1`: Peak gain/amplitude of the component at the preferred orientation.
- `a2`: Peak gain/amplitude of the component at the opposite orientation, indexing direction selectivity.
- `s`: Shared tuning width of both peaks.
- `w`: Mixture weight between Gaussian and Laplace shapes, controlling peakiness and tail heaviness, and degenerate with a1/a2 when negative.

## 22. MSE 2.85995 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi-dm)/(s*exp(w)))**p)`

## 23. MSE 2.85999 · 8 parameters · 1 equation(s)

`b + c*cos(theta-m) + d*cos(2*(theta-m)) + e*sin(2*(theta-m)) + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)`

## 24. MSE 2.86004 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m2)/(s*exp(r**2)))**p)`

## 25. MSE 2.86050 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/s))))**2) + a2*exp(-0.5*(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/s))))**2)`

**Family:** skewed double-Gaussian

The family claims each neuron has two pi-periodic lobes with shared width and skew but different amplitudes, producing a direction-selective and asymmetric orientation tuning curve. The starting amplitudes and width are biologically plausible for visual cortex, but held-out error is essentially identical to the symmetric double-Gaussian baseline, suggesting k is near zero or degenerate with s and provides no plausible improvement.

- `b`: Baseline spontaneous firing rate in the absence of a preferred stimulus.
- `a1`: Peak response gain of the primary lobe at the preferred orientation.
- `a2`: Peak response gain of the secondary lobe at the opposite orientation, allowing direction selectivity.
- `m`: Preferred orientation, the center of the primary tuning lobe.
- `s`: Base tuning width, the geometric-mean Gaussian sigma of the flanks.
- `k`: Skewness controlling asymmetric broadening or narrowing of the flanks via side-dependent width.

## 26. MSE 2.86053 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*(1+k1*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*(1+k2*tanh(wrap(theta-m-pi)/s2))))**p)`

**Family:** Skewed double generalized-Gaussian

This family claims each neuron has two antipodal lobes pi apart, each independently wide and skewed with a shared non-Gaussian shape. It is biologically plausible in form, but held-out MSE is essentially identical to the double-Gaussian baseline (2.86053 vs 2.86027), suggesting s1/s2, k1/k2, and p are degenerate and overfit, and with fitted values unrecorded plausibility cannot be verified.

- `m`: Preferred orientation, the location of the primary tuning peak.
- `b`: Spontaneous firing rate or baseline response.
- `a1`: Peak gain or amplitude of the primary orientation lobe.
- `a2`: Peak gain or amplitude of the opposite, pi-shifted orientation lobe.
- `s1`: Tuning width of the primary lobe.
- `s2`: Tuning width of the opposite lobe.
- `p`: Shared exponent controlling tuning sharpness and peakedness, with p=2 being Gaussian.
- `k1`: Skewness or asymmetry of the primary lobe.
- `k2`: Skewness or asymmetry of the opposite lobe.

## 27. MSE 2.86066 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi-dm)/(s*(1+tanh(w))))**p)`

## 28. MSE 2.86133 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**(p1+q1*tanh(wrap(theta-m)/s1))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**(p2+q2*tanh(wrap(theta-m-pi)/s2)))`

**Family:** Asymmetric double generalized Gaussian

This family claims each neuron has a dominant tuned peak and a smaller opposite peak, each with independently flexible width, peakedness, and flank asymmetry on top of a spontaneous baseline. The starting values are biologically plausible, but the extra shape and skew parameters are highly degenerate and give no held-out improvement over a double Gaussian (2.86133 vs 2.86027), suggesting the fitted p and q values are likely unidentifiable rather than meaningful neural properties.

- `m`: Preferred orientation/direction of the primary peak.
- `b`: Baseline spontaneous firing rate far from the preferred orientation.
- `a1`: Peak gain/amplitude of the primary tuned response above baseline.
- `a2`: Peak gain/amplitude of the secondary response pi radians opposite the primary peak.
- `s1`: Tuning width/scale of the primary peak, degenerate with a1 and p1 in setting its area and sharpness.
- `s2`: Tuning width/scale of the secondary peak, degenerate with a2 and p2 in setting its area and sharpness.
- `p1`: Shape exponent of the primary peak controlling peakedness versus flat-toppedness relative to a Gaussian, largely degenerate with s1 and a1.
- `p2`: Shape exponent of the secondary peak controlling peakedness versus flat-toppedness relative to a Gaussian, largely degenerate with s2 and a2.
- `q1`: Skew/asymmetry of the primary peak flanks, weakly identified and degenerate with m and s1.
- `q2`: Skew/asymmetry of the secondary peak flanks, weakly identified and degenerate with m and s2.

## 29. MSE 2.86149 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k*tanh(wrap(theta-m)/1.5/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k*tanh(wrap(theta-m-pi)/1.5/s2))))**p)`

**Family:** Skewed double super-Gaussian with pi-shifted lobe

The family claims each neuron has two pi-opposite generalized-Gaussian lobes that may differ in gain and width and share a common shape exponent and flank asymmetry. The fitted baseline, gains, widths of about 15-20 degrees, and p=2.43 are broadly plausible, but k is essentially zero, a1/a2 and s1/s2 break pi-symmetry, s and p trade off, and held-out error is no better than the double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate in the absence of a stimulus.
- `a1`: Peak response amplitude above baseline at the preferred orientation.
- `a2`: Peak response amplitude above baseline at the opposite, pi-shifted orientation.
- `m`: Preferred orientation, the center angle of the primary lobe.
- `s1`: Tuning width (sigma) of the primary lobe.
- `s2`: Tuning width (sigma) of the opposite lobe.
- `p`: Shared shape exponent, with p=2 Gaussian and p>2 flatter-topped with sharper falloff.
- `k`: Shared skewness parameter asymmetrically widening one flank of each lobe, fitted near zero and thus effectively degenerate.

## 30. MSE 2.86184 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/s1))))**p1) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/s2))))**p2)`

**Family:** Double skewed generalized Gaussian

This family claims orientation tuning is pi-periodic with two independently skewed, non-Gaussian lobes whose widths, peak heights, flank exponents and asymmetries can all differ. The starting values are biologically plausible for a V1 neuron, but the held-out error is no better than the simpler double-Gaussian baseline, indicating the extra shape and skew parameters are largely degenerate and unsupported.

- `m`: Preferred orientation, the location of the primary tuning peak.
- `b`: Baseline or spontaneous firing rate in the absence of a preferred stimulus.
- `a1`: Peak gain or amplitude of the primary lobe at the preferred orientation.
- `a2`: Peak gain or amplitude of the opposite lobe half a cycle away.
- `s1`: Tuning width of the primary lobe.
- `s2`: Tuning width of the opposite lobe.
- `p1`: Flank exponent or sharpness of the primary lobe, with 2 being Gaussian.
- `p2`: Flank exponent or sharpness of the opposite lobe, with 2 being Gaussian.
- `k1`: Asymmetry or skew of the primary lobe, widening one flank and narrowing the other.
- `k2`: Asymmetry or skew of the opposite lobe, widening one flank and narrowing the other.

## 31. MSE 2.86208 · 10 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s1)**p1*(1+k1*tanh(wrap(theta-m)/s1))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s2)**p2*(1+k2*tanh(wrap(theta-m-pi)/s2)))`

**Family:** Skewed double generalized-Gaussian orientation tuning

The family claims an orientation-tuned neuron has two pi-periodic lobes, each a skewed generalized Gaussian that can be broader, sharper, or asymmetric independently. Starting values are biologically plausible, but with no held-out improvement over the double-Gaussian baseline and strong degeneracies between s, p, and k within each lobe, the extra shape and skew parameters appear unidentifiable and not supported by the data.

- `m`: Preferred orientation, the center angle of the primary tuning lobe.
- `b`: Baseline or spontaneous firing rate present at all orientations.
- `a1`: Peak gain or amplitude of the primary preferred-orientation lobe.
- `a2`: Peak gain or amplitude of the secondary lobe pi radians opposite the preferred orientation.
- `s1`: Tuning width or scale of the primary lobe.
- `s2`: Tuning width or scale of the secondary lobe.
- `p1`: Shape exponent of the primary lobe, controlling sharpness versus flat-toppedness relative to a Gaussian.
- `p2`: Shape exponent of the secondary lobe, controlling sharpness versus flat-toppedness relative to a Gaussian.
- `k1`: Skew or asymmetry of the primary lobe, making its flanks fall off unequally.
- `k2`: Skew or asymmetry of the secondary lobe, making its flanks fall off unequally.

## 32. MSE 2.86211 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s*exp(k*tanh(wrap(theta-m)/(2*s)))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s*exp(k*tanh(wrap(theta-m-pi)/(2*s)))))**p)`

**Family:** Skewed double generalized Gaussian

The family claims orientation tuning consists of two pi-separated generalized-Gaussian lobes of unequal height but shared width, shape, and flank skew. The starting values are biologically plausible for a direction-selective cell, but held-out error is no better than the double-Gaussian baseline and s/p and s/k are largely degenerate, so the extra shape and skew complexity is not supported.

- `m`: Preferred orientation, the center angle of the main tuning lobe.
- `b`: Baseline or spontaneous firing rate far from the preferred orientation.
- `a1`: Peak response amplitude above baseline at the preferred orientation.
- `a2`: Peak response amplitude above baseline at the opposite orientation, allowing direction selectivity.
- `s`: Base tuning width, controlling the overall sharpness of both lobes.
- `p`: Shape exponent controlling peakedness and flank falloff, with p=2 giving a Gaussian.
- `k`: Skew parameter making tuning width asymmetric between the two flanks of each lobe.

## 33. MSE 2.86222 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*(wrap(theta-m-d/2)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi+d/2)/s)**2)`

**Family:** Pi-periodic double Gaussian

The family claims the neuron has two equal-width Gaussian lobes roughly pi apart, with unequal heights implying modest direction selectivity on top of orientation tuning. The fitted values are biologically plausible (low baseline, sigma about 10 degrees, a1 greater than a2, d near zero), but m and d are partially degenerate in setting peak positions and the near-zero d and baseline-level MSE show no real departure from a standard pi-periodic double Gaussian.

- `m`: Preferred orientation, the midpoint between the two opposite tuning peaks.
- `b`: Spontaneous baseline firing rate in the absence of a stimulus.
- `a1`: Peak evoked gain above baseline at the preferred direction.
- `a2`: Peak evoked gain above baseline at the opposite direction.
- `s`: Shared Gaussian tuning width (sigma) of both lobes.
- `d`: Deviation from exact pi separation between the two peaks.

## 34. MSE 2.86223 · 6 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)`

**Family:** Asymmetric double generalized Gaussian

This family claims the neuron is direction-tuned with a dominant generalized-Gaussian lobe at its preferred orientation and a smaller antipodal lobe of identical width and shape, plus a baseline. The starting values are biologically plausible for a direction-selective cortical cell, but the held-out error is essentially identical to the p=2 double-Gaussian baseline, suggesting the extra shape parameter is degenerate with width and adds no predictive benefit.

- `b`: Baseline spontaneous firing rate in the absence of oriented stimulation.
- `a1`: Peak evoked gain at the preferred orientation and direction.
- `a2`: Peak evoked gain at the opposite, antipodal direction.
- `m`: Preferred orientation and direction of the dominant lobe.
- `s`: Tuning width shared by both lobes.
- `p`: Shape exponent controlling Gaussian versus boxier or cuspier tuning, with p=2 being Gaussian.

## 35. MSE 2.86280 · 7 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p*exp(k*tanh(wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p*exp(k*tanh(wrap(theta-m-pi)/s)))`

**Family:** Asymmetric super-Gaussian double-peak tuning curve

This family claims the neuron has a flat-topped, potentially skewed tuning peak at its preferred direction and a weaker opposite-direction peak on a constant baseline. The fitted values are only weakly plausible, with a high baseline, near-zero skew, and an extreme exponent that trades off with width and gives no held-out improvement over a double Gaussian.

- `b`: Baseline spontaneous firing rate when far from the preferred orientation.
- `a1`: Peak evoked gain above baseline at the preferred direction m.
- `a2`: Peak evoked gain above baseline at the opposite direction m+pi.
- `m`: Preferred orientation or direction angle of maximal response.
- `s`: Tuning width scale controlling how broadly responses fall off from the peak.
- `p`: Shape exponent controlling flatness of the peak and steepness of the flanks, with 2 being Gaussian and larger values being boxier and degenerate with s.
- `k`: Asymmetry or skew parameter making tuning narrower on one side of the peak than the other.

## 36. MSE 2.86308 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k*tanh(wrap(theta-m)/s1))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k*tanh(wrap(theta-m-pi)/s2))))**p)`

**Family:** Skewed double super-Gaussian

This family claims each neuron has two pi-periodic lobes with super-Gaussian shape and potentially skewed flanks, sharing exponent and skew. Fitted values are implausible/degenerate: k~0 so skew is unused, s1~s2 and a2<<a1 with high baseline b>a1, and p~5.7 gives unnaturally flat-topped tuning, with no held-out improvement over the double-Gaussian.

- `b`: Baseline spontaneous firing rate far from the preferred orientation.
- `a1`: Peak evoked gain/amplitude of the primary tuning lobe at the preferred orientation.
- `a2`: Peak evoked gain/amplitude of the opposite lobe, pi radians away.
- `m`: Preferred orientation, the peak of the primary lobe.
- `s1`: Width (sigma) of the primary tuning lobe.
- `s2`: Width (sigma) of the opposite tuning lobe.
- `p`: Shared exponent controlling lobe flatness/sharpness, with p=2 Gaussian and p>2 super-Gaussian.
- `k`: Skew/asymmetry parameter that stretches one flank and compresses the other via tanh warping.

## 37. MSE 2.86313 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/s1)/(1+abs(tanh(wrap(theta-m)/s1))))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/s2)/(1+abs(tanh(wrap(theta-m-pi)/s2))))))**p)`

## 38. MSE 2.86316 · 8 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/s)**(p+k1*tanh(3*wrap(theta-m)/s))) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**(p+k2*tanh(3*wrap(theta-m-pi)/s)))`

**Family:** Skewed double super-Gaussian tuning

This family claims each neuron has a primary peak and a weaker orthogonal peak pi away, each with a flat-topped super-Gaussian shape whose left and right flanks can have different steepnesses. The fitted values are biologically implausible and degenerate, with p around 6.8 and large negative k1 and k2 trading off against s to give unnaturally flat tops and sharp skewed cutoffs, and held-out error is no better than the simpler double-Gaussian baseline.

- `b`: Baseline spontaneous firing rate in the absence of a stimulus.
- `a1`: Peak evoked gain at the preferred orientation m.
- `a2`: Peak evoked gain at the opposite orientation m+pi, indexing direction selectivity versus pure orientation tuning.
- `m`: Preferred orientation (or direction) of the main peak, on the circle.
- `s`: Tuning width scale controlling how rapidly responses fall from the peaks, degenerate with p.
- `p`: Shared super-Gaussian exponent controlling flatness of the top and sharpness of the flanks, degenerate with s and k1/k2.
- `k1`: Skew of the main peak, making its two flanks fall at different rates, degenerate with p.
- `k2`: Skew of the opposite peak, making its two flanks fall at different rates, degenerate with p.

## 39. MSE 2.86320 · 9 parameters · 1 equation(s)

`b + a1*exp(-0.5*abs(wrap(theta-m)/(s1*exp(k1*tanh(wrap(theta-m)/(0.7*s1)))))**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/(s2*exp(k2*tanh(wrap(theta-m-pi)/(0.7*s2)))))**p)`

**Family:** Skewed double super-Gaussian tuning

This family claims a neuron has two super-Gaussian lobes pi apart with independently adjustable amplitudes, widths and skews, allowing direction selectivity and non-Gaussian tuning. The widths are plausible but the high baseline relative to a2, the very boxy p near 6 trading off with s1, s2, b and a1, the near-zero k1 and k2, and held-out error slightly worse than the double-Gaussian baseline indicate degenerate overparameterization rather than a biologically compelling improvement.

- `b`: Baseline spontaneous firing rate in the absence of a preferred stimulus.
- `a1`: Peak response gain above baseline for the primary preferred-orientation lobe.
- `a2`: Peak response gain above baseline for the opposite-orientation lobe pi radians away.
- `m`: Preferred orientation, the center angle of the primary lobe.
- `s1`: Tuning width of the primary lobe.
- `s2`: Tuning width of the opposite lobe.
- `p`: Shared shape exponent controlling flatness of the peak and steepness of the flanks, with p=2 being Gaussian.
- `k1`: Asymmetry or skew of the primary lobe, making its two flanks have different widths.
- `k2`: Asymmetry or skew of the opposite lobe, making its two flanks have different widths.

## 40. MSE 2.86335 · 11 parameters · 1 equation(s)

`b + c*cos(theta-m) + d*sin(theta-m) + e*cos(2*(theta-m)) + f*sin(2*(theta-m)) + g*cos(3*(theta-m)) + h*sin(3*(theta-m)) + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)`

