# Frontier session status

- Run: `results/runs/wide-b`
- Episodes: 191 of 320 planned
- Status: exploring
- Distinct fitted equations: 672
- Families: 672
- Distinct idea mechanisms: 11
- Families per parameter count: {5: 1, 6: 32, 7: 79, 8: 82, 9: 119, 10: 76, 11: 95, 12: 188}
- Interpreted equations: 186
- Best family score: 28.3847 (double-Gaussian baseline 28.6520)

## Best equations

- MSE 2.82647, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks*(cos(theta-m-ds1)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks*(cos(theta-m-pi-d-ds2)-1))`
- MSE 2.82702, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d+ds)-1))`
- MSE 2.82730, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks*(cos(theta-m-ds1)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks*(cos(theta-m-pi-d-ds1*r)-1))`
- MSE 2.82740, 12 parameters: `b + a1*(1+q*sin(theta-m)*(1-cos(theta-m)))*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*(1+q*sin(theta-m-pi-d)*(1-cos(theta-m-pi-d)))*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`
- MSE 2.82810, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)+q*sin(theta-m)*(1-cos(theta-m))) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)+q*sin(theta-m-pi-d)*(1-cos(theta-m-pi-d))) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`
- MSE 2.82815, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks*(cos(theta-m-ds1)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks*(cos(theta-m-pi-d+ds2)-1))`
- MSE 2.82819, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d-ds)-1))`
- MSE 2.82888, 12 parameters: `b + a1*exp(k*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds1)-1)) + a2*exp(k*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d-ds2)-1))`
- MSE 2.82894, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - sa*exp(ks1*(cos(theta-m-ds1)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - sa*exp(ks2*(cos(theta-m-pi-d-ds2)-1))`
- MSE 2.82898, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d-0.5*ds)-1))`
- MSE 2.82980, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds*(sqrt(k2)/sqrt(k1)))-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d-ds)-1))`
- MSE 2.83025, 11 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`
- MSE 2.83046, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)+h*(cos(theta-m)-1)**3) - as1*exp(ks1*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)+h*(cos(theta-m-pi-d)-1)**3) - as2*exp(ks2*(cos(theta-m-pi-d)-1))`
- MSE 2.83057, 12 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - as1*exp(ks1*(cos(theta-m-ds/sqrt(k1))-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - as2*exp(ks2*(cos(theta-m-pi-d+ds/sqrt(k2))-1))`
- MSE 2.83096, 10 parameters: `b + a1*exp(k1*(cos(theta-m)-1)) - surr*exp(ks*(cos(theta-m)-1)) + a2*exp(k2*(cos(theta-m-pi-d)-1)) - surr*ratio*exp(ks*(cos(theta-m-pi-d)-1))`

Double-Gaussian baseline MSE: 2.86020

