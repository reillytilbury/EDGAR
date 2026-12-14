# Frontier session status

- Run: `results/runs/session-a`
- Episodes: 180 of 180 planned
- Status: complete
- Distinct fitted equations: 280
- Families: 280
- Distinct idea mechanisms: 8
- Families per parameter count: {6: 21, 7: 34, 8: 37, 9: 51, 10: 32, 11: 52, 12: 53}
- Interpreted equations: 76
- Best family score: 28.3872 (double-Gaussian baseline 28.6527)

## Best equations

- MSE 2.82972, 9 parameters: `b + a1*exp(k1*(cos(theta-m1)-1)*(1+q1*sin(theta-m1))) + a2*exp(k2*(cos(theta-m2)-1)*(1+q2*sin(theta-m2)))`
- MSE 2.84599, 7 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-d)-1))`
- MSE 2.84830, 8 parameters: `b + c*cos(theta-p) + d*cos(theta-p)**3 + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`
- MSE 2.85017, 6 parameters: `b+(a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/sqrt(1+(q*(a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2))))**2)`
- MSE 2.85148, 9 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m1)/s1)**p1) + a2*exp(-0.5*abs(wrap(theta-m2)/s2)**p2)`
- MSE 2.85457, 9 parameters: `b + c*cos(theta-p) + d*cos(2*theta-q) + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`
- MSE 2.85552, 9 parameters: `b + c*cos(theta-p) + d*(exp(cos(theta-q))-1.718281828) + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`
- MSE 2.85594, 6 parameters: `b+(a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))*exp(-q*(a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2))))`
- MSE 2.85608, 7 parameters: `b + c*cos(theta-p) + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`
- MSE 2.85733, 8 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi-dm)/(s+ds))**p)`
- MSE 2.85782, 7 parameters: `b + c*cos(theta) + d*sin(theta) + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`
- MSE 2.85797, 8 parameters: `b + c*cos(theta-p) + d*cos(2*(theta-p)) + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`
- MSE 2.85805, 9 parameters: `b + a1*exp(k1*(cos(wrap(theta-m1)-q1*sin(wrap(theta-m1)))-1)) + a2*exp(k2*(cos(wrap(theta-m2)-q2*sin(wrap(theta-m2)))-1))`
- MSE 2.85905, 8 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m2)/(s*(1+abs(r))))**p)`
- MSE 2.85918, 8 parameters: `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi-dm)/sqrt(s**2+ds**2))**p)`

Confirmed fits: 5 of 51.

## Confirmed equations

- MSE 2.97220, 6 parameters (`idea-54`): `b+(a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2)))/(1+q*(a1*exp(-wrap(theta-m)**2/(2*s**2))+a2*exp(-wrap(theta-m-pi)**2/(2*s**2))))`
- MSE 2.97686, 6 parameters (`idea-16`): `b + a1*((1-w)*exp(-0.5*(wrap(theta-m)/s)**2) + w*exp(-abs(wrap(theta-m))/s)) + a2*((1-w)*exp(-0.5*(wrap(theta-m-pi)/s)**2) + w*exp(-abs(wrap(theta-m-pi))/s))`
- MSE 2.97776, 6 parameters (`idea-10`): `b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi-d)/s)**2)`
- MSE 2.97831, 7 parameters (`idea-51`): `b + c*cos(theta-p) + a1*exp(-wrap(theta-m)**2/(2*s**2)) + a2*exp(-wrap(theta-m-pi)**2/(2*s**2))`
- MSE 2.97973, 6 parameters (`idea-2`): `b + a1*exp(-0.5*abs(wrap(theta-m)/s)**p) + a2*exp(-0.5*abs(wrap(theta-m-pi)/s)**p)`

Double-Gaussian baseline MSE: 2.86027

