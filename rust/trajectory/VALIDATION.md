# Validation of `golf-trajectory`

All numbers below were produced by this crate (`golf-traj validate`, `golf-traj fit`,
`cargo test --release --test legacy_baseline -- --nocapture`) on 2026-12-16, last re-run after the low-spin revision of section 11. Reference data,
split and assumed atmosphere are those of RESEARCH.md section 11. TrackMan rows are simulated at
25 degC, sea level (ISA 101 325 Pa), 50% RH, calm, level ground, zero HLA and spin axis (the
tables give none). Carry, apex and landing angle are flight-only and do not depend on any ground
parameter.

## 1. Fit procedure and the fit / held-out split

- Split: fixed in RESEARCH.md 11.1 before any fitting: 11 fit rows (PGA driver, 5-wood, 3, 5, 7, 9-iron;
  LPGA 3-wood, hybrid, 5, 7, 9-iron), 12 held-out 2023 rows, plus 9 circa-2019 rows never used in fitting.
- Objective: sum over the fit rows of squared relative errors of carry, apex and landing angle,
  equally weighted (RESEARCH.md 5.5). Nelder-Mead with box bounds, several starts.
- Not fitted: spin decay (c = 2.0e-5), atmosphere, the measured (Re, S) reference table.
- Lift-anchor constraint (added by me, uses no reference rows): the lift curve must stay within
  0.02 of the measured CL of the patent table (RESEARCH.md 5.2) at all 8 points. Without it, form C
  drove its lift onset to the lower bound and overshot the measured CL by 0.035 at S = 0.284.

| Form | Free parameters | Fit objective | Result |
|---|---|---|---|
| A (linear drag slope) | b = 0.3923, CL_max = 0.60 (at upper bound) | 0.2703 | not selected |
| B (split slope, RESEARCH.md form B) | b_lo = 0.1607, b_hi = 2.277, s_sat = 0.02645, CL_max = 0.3398 | 0.2005 | not selected |
| C unconstrained (first run, before section 11) | b_hi 1.416, s_sat 0.0886, CL_max 0.4505, s0 0.12 (at bound) | 0.1638 | rejected: violates measured lift (gap 0.035) |
| **C (selected)** | b_lo = 0.18 fixed (prior), **b_hi = 1.4647, s_sat = 0.05864, CL_max = 0.3735, s0 = 0.1606** | **0.1738** (0.1773 before section 11) | lowest objective that satisfies the anchor (gap 0.0201) |

Form C is form B with b_lo fixed at its Smits/Bearman prior of 0.18 (the B fit gave 0.174), freeing
the slot for the one optional lift-shape parameter RESEARCH.md allows (the lift saturation onset
s0, default 0.28). It still has 4 free parameters.

**Honesty note on held-out status.** Parameter values were fitted on the fit rows only. However, I
printed held-out errors for forms A and B (and unconstrained C) before I tried form C and before I
added the anchor constraint. The *selection rule* (lowest fit objective, subject to the measured-lift
anchor) uses no held-out data, and constrained C also happens to be best on held-out rows. Still,
the choice of model form was made after seeing held-out numbers, so the held-out errors below are
best read as "held out for parameter values, not fully blind for model form".

## 2. Summary: fit vs held-out (selected form C)

| Set | n | Carry RMS % | Carry bias % | Carry max abs % | Apex RMS yd | Land RMS deg |
|---|---|---|---|---|---|---|
| Fit | 11 | 2.64 | +0.27 | 5.17 | 2.13 | 4.21 |
| HeldOut | 12 | 3.59 | +0.25 | 7.76 | 1.86 | 3.21 |
| HeldOut2019 | 9 | 3.61 | +1.61 | 7.18 | 2.16 | 4.18 |


| Set | Tour | n | Carry RMS % | Carry bias % | Apex RMS yd | Land RMS deg |
|---|---|---|---|---|---|---|
| Fit | PGA | 6 | 1.62 | -0.30 | 1.85 | 4.03 |
| Fit | LPGA | 5 | 3.48 | +0.94 | 2.43 | 4.42 |
| HeldOut | PGA | 6 | 3.93 | -0.06 | 1.92 | 3.83 |
| HeldOut | LPGA | 6 | 3.21 | +0.55 | 1.79 | 2.44 |
| HeldOut2019 | PGA-2019 | 6 | 3.20 | +1.79 | 2.07 | 2.79 |
| HeldOut2019 | LPGA-2019 | 3 | 4.32 | +1.25 | 2.35 | 6.07 |

For comparison (same tables, other parameter sets; carry RMS % / bias % / apex RMS yd / landing RMS deg):

| Parameters | Fit rows | Held-out 2023 | Held-out 2019 |
|---|---|---|---|
| Unfitted prior (form A, b = 0.18, CL_max 0.34) | 7.96 / +7.16 / 3.80 / 4.38 | 7.53 / +6.70 / 3.90 / 3.24 | 5.15 / +4.58 / 2.36 / 4.25 |
| Form A fitted | 5.85 / +2.74 / 3.28 / 3.92 | 6.38 / +1.37 / 3.40 / 2.65 | 6.40 / +0.26 / 2.27 / 3.85 |
| Form B fitted | 3.22 / +1.47 / 2.12 / 4.81 | 3.81 / +1.58 / 1.79 / 3.92 | 3.73 / +2.88 / 1.80 / 4.79 |
| **Form C fitted (built in, user low-spin calibration on, section 12)** | **2.64 / +0.27 / 2.13 / 4.21** | **3.59 / +0.25 / 1.86 / 3.21** | **3.61 / +1.61 / 2.16 / 4.18** |
| Form C, evidence-based low-spin lift (section 11, calibration off) | 2.63 / +0.25 / 2.19 / 4.22 | 3.59 / +0.25 / 1.86 / 3.21 | 3.61 / +1.61 / 2.16 / 4.18 |
| Form C before section 11 | 2.63 / +0.23 / 2.25 / 4.24 | 3.59 / +0.25 / 1.86 / 3.21 | 3.61 / +1.60 / 2.15 / 4.18 |

The unfitted prior reproduces RESEARCH.md section 13 to the stated precision (PGA fit rows
8.2% / +7.2% / 4.2 yd / 4.0 deg; LPGA 7.7% / +7.1% / 3.2 / 4.8), which cross-checks the
implementation against the research's independent script.

Held-out carry error is about 1 percentage point worse than fit error: no sign of severe
over-fitting, but the model is not better than about +-4% per club.

## 3. Per club: reference vs predicted (selected parameters)

| Tour | Club | Set | Carry ref | Carry pred | Err % | Apex ref yd | Apex pred | Err yd | Land ref deg | Land pred | Err deg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PGA | Driver | fit | 282 | 283.5 | +0.5 | 35 | 32.5 | -2.5 | 39 | 37.4 | -1.6 |
| PGA | 3-wood | held-out | 249 | 268.3 | +7.8 | 32 | 35.7 | +3.7 | 44 | 41.4 | -2.6 |
| PGA | 5-wood | fit | 236 | 236.4 | +0.2 | 33 | 35.0 | +2.0 | 48 | 44.9 | -3.1 |
| PGA | Hybrid | held-out | 231 | 220.3 | -4.6 | 31 | 32.9 | +1.9 | 49 | 44.6 | -4.4 |
| PGA | 3-iron | fit | 218 | 215.7 | -1.0 | 30 | 30.5 | +0.5 | 48 | 43.0 | -5.0 |
| PGA | 4-iron | held-out | 209 | 203.3 | -2.7 | 31 | 29.6 | -1.4 | 49 | 43.3 | -5.7 |
| PGA | 5-iron | fit | 199 | 193.5 | -2.8 | 33 | 30.2 | -2.8 | 50 | 44.2 | -5.8 |
| PGA | 6-iron | held-out | 188 | 185.3 | -1.4 | 32 | 33.2 | +1.2 | 50 | 46.5 | -3.5 |
| PGA | 7-iron | fit | 176 | 174.1 | -1.1 | 34 | 33.7 | -0.3 | 51 | 47.3 | -3.7 |
| PGA | 8-iron | held-out | 164 | 165.9 | +1.2 | 33 | 33.9 | +0.9 | 51 | 47.9 | -3.1 |
| PGA | 9-iron | fit | 152 | 155.6 | +2.4 | 32 | 33.4 | +1.4 | 52 | 48.3 | -3.7 |
| PGA | PW | held-out | 142 | 141.3 | -0.5 | 32 | 32.9 | +0.9 | 52 | 49.2 | -2.8 |
| LPGA | Driver | held-out | 223 | 229.9 | +3.1 | 26 | 25.5 | -0.5 | 36 | 34.2 | -1.8 |
| LPGA | 3-wood | fit | 200 | 210.0 | +5.0 | 25 | 20.7 | -4.3 | 38 | 30.8 | -7.2 |
| LPGA | 5-wood | held-out | 189 | 190.0 | +0.6 | 25 | 26.4 | +1.4 | 43 | 41.1 | -1.9 |
| LPGA | Hybrid | fit | 178 | 179.8 | +1.0 | 25 | 26.9 | +1.9 | 45 | 42.2 | -2.8 |
| LPGA | 4-iron | held-out | 175 | 165.5 | -5.4 | 25 | 23.2 | -1.8 | 43 | 40.0 | -3.0 |
| LPGA | 5-iron | fit | 166 | 157.4 | -5.2 | 25 | 22.7 | -2.3 | 45 | 40.1 | -4.9 |
| LPGA | 6-iron | held-out | 155 | 153.2 | -1.2 | 25 | 25.5 | +0.5 | 46 | 43.0 | -3.0 |
| LPGA | 7-iron | fit | 143 | 145.0 | +1.4 | 26 | 25.8 | -0.2 | 47 | 43.9 | -3.1 |
| LPGA | 8-iron | held-out | 133 | 138.4 | +4.1 | 27 | 26.9 | -0.1 | 47 | 45.4 | -1.6 |
| LPGA | 9-iron | fit | 123 | 126.0 | +2.4 | 27 | 25.7 | -1.3 | 48 | 45.8 | -2.2 |
| LPGA | PW | held-out | 111 | 113.4 | +2.2 | 27 | 23.3 | -3.7 | 48 | 45.2 | -2.8 |
| PGA-2019 | Driver | held-out 2019 | 275 | 279.2 | +1.5 | 32 | 33.4 | +1.4 | 38 | 38.4 | +0.4 |
| PGA-2019 | 3-wood | held-out 2019 | 243 | 260.4 | +7.2 | 30 | 33.2 | +3.2 | 43 | 40.2 | -2.8 |
| PGA-2019 | 7-iron | held-out 2019 | 172 | 169.2 | -1.6 | 32 | 31.9 | -0.1 | 50 | 46.6 | -3.4 |
| PGA-2019 | 8-iron | held-out 2019 | 160 | 160.9 | +0.6 | 31 | 32.2 | +1.2 | 50 | 47.3 | -2.7 |
| PGA-2019 | 9-iron | held-out 2019 | 148 | 150.6 | +1.7 | 30 | 31.7 | +1.7 | 51 | 47.7 | -3.3 |
| PGA-2019 | PW | held-out 2019 | 136 | 137.8 | +1.3 | 29 | 32.0 | +3.0 | 52 | 49.0 | -3.0 |
| LPGA-2019 | Driver | held-out 2019 | 218 | 226.7 | +4.0 | 25 | 26.6 | +1.6 | 37 | 35.5 | -1.5 |
| LPGA-2019 | 3-wood | held-out 2019 | 195 | 203.5 | +4.4 | 23 | 19.4 | -3.6 | 39 | 30.0 | -9.0 |
| LPGA-2019 | 5-iron | held-out 2019 | 161 | 153.6 | -4.6 | 23 | 22.1 | -0.9 | 45 | 39.8 | -5.2 |

## 4. Old Python model vs new model (carry, apex, landing angle)

The old model was ported literally (bugs included: swapped restitution branches, HLA rotated about
the target axis, Euler at 10 ms, no carry interpolation, fixed density 1.225) into
`tests/legacy_baseline.rs`, a test-only file. Python is not installed, so the port was not run
side by side with the Python code; the port reproduces the HLA defect RESEARCH.md describes
(0.37 deg start line for VLA 10.4 / HLA 2), which the test checks. The old model always uses
rho = 1.225 (its constant), the new one the assumed 25 degC atmosphere (1.177). Apex for the old
model is its max height in ft / 3, including its 0.05 m start height.

| Tour | Club | Set | TrackMan carry | Old carry | Old err % | New carry | New err % | TrackMan apex yd | Old apex yd | New apex yd | TrackMan land | Old land | New land |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PGA | Driver | Fit | 282 | 267.6 | -5.1 | 283.5 | +0.5 | 35 | 31.7 | 32.5 | 39 | 44.9 | 37.4 |
| PGA | 3-wood | HeldOut | 249 | 256.4 | +3.0 | 268.3 | +7.8 | 32 | 40.4 | 35.7 | 44 | 54.3 | 41.4 |
| PGA | 5-wood | Fit | 236 | 243.5 | +3.2 | 236.4 | +0.2 | 33 | 44.8 | 35.0 | 48 | 58.3 | 44.9 |
| PGA | Hybrid | HeldOut | 231 | 232.4 | +0.6 | 220.3 | -4.6 | 31 | 43.8 | 32.9 | 49 | 58.9 | 44.6 |
| PGA | 3-iron | Fit | 218 | 228.9 | +5.0 | 215.7 | -1.0 | 30 | 40.5 | 30.5 | 48 | 57.0 | 43.0 |
| PGA | 4-iron | HeldOut | 209 | 218.3 | +4.4 | 203.3 | -2.7 | 31 | 40.4 | 29.6 | 49 | 58.3 | 43.3 |
| PGA | 5-iron | Fit | 199 | 205.6 | +3.3 | 193.5 | -2.8 | 33 | 40.8 | 30.2 | 50 | 60.3 | 44.2 |
| PGA | 6-iron | HeldOut | 188 | 188.4 | +0.2 | 185.3 | -1.4 | 32 | 41.4 | 33.2 | 50 | 64.3 | 46.5 |
| PGA | 7-iron | Fit | 176 | 169.3 | -3.8 | 174.1 | -1.1 | 34 | 37.2 | 33.7 | 51 | 65.4 | 47.3 |
| PGA | 8-iron | HeldOut | 164 | 154.3 | -5.9 | 165.9 | +1.2 | 33 | 32.0 | 33.9 | 51 | 64.0 | 47.9 |
| PGA | 9-iron | Fit | 152 | 137.6 | -9.5 | 155.6 | +2.4 | 32 | 27.0 | 33.4 | 52 | 60.6 | 48.3 |
| PGA | PW | HeldOut | 142 | 116.0 | -18.3 | 141.3 | -0.5 | 32 | 23.0 | 32.9 | 52 | 58.6 | 49.2 |
| LPGA | Driver | HeldOut | 223 | 230.1 | +3.2 | 229.9 | +3.1 | 26 | 27.7 | 25.5 | 36 | 43.1 | 34.2 |
| LPGA | 3-wood | Fit | 200 | 215.6 | +7.8 | 210.0 | +5.0 | 25 | 23.0 | 20.7 | 38 | 39.1 | 30.8 |
| LPGA | 5-wood | HeldOut | 189 | 204.4 | +8.2 | 190.0 | +0.6 | 25 | 34.9 | 26.4 | 43 | 54.5 | 41.1 |
| LPGA | Hybrid | Fit | 178 | 192.6 | +8.2 | 179.8 | +1.0 | 25 | 35.3 | 26.9 | 45 | 55.8 | 42.2 |
| LPGA | 4-iron | HeldOut | 175 | 178.8 | +2.2 | 165.5 | -5.4 | 25 | 30.4 | 23.2 | 43 | 53.2 | 40.0 |
| LPGA | 5-iron | Fit | 166 | 168.3 | +1.4 | 157.4 | -5.2 | 25 | 29.2 | 22.7 | 45 | 53.7 | 40.1 |
| LPGA | 6-iron | HeldOut | 155 | 154.7 | -0.2 | 153.2 | -1.2 | 25 | 30.1 | 25.5 | 46 | 57.5 | 43.0 |
| LPGA | 7-iron | Fit | 143 | 138.8 | -2.9 | 145.0 | +1.4 | 26 | 27.2 | 25.8 | 47 | 57.8 | 43.9 |
| LPGA | 8-iron | HeldOut | 133 | 124.4 | -6.5 | 138.4 | +4.1 | 27 | 24.8 | 26.9 | 47 | 58.0 | 45.4 |
| LPGA | 9-iron | Fit | 123 | 106.6 | -13.4 | 126.0 | +2.4 | 27 | 21.7 | 25.7 | 48 | 56.8 | 45.8 |
| LPGA | PW | HeldOut | 111 | 85.5 | -23.0 | 113.4 | +2.2 | 27 | 16.0 | 23.3 | 48 | 51.7 | 45.2 |
| PGA-2019 | Driver | HeldOut2019 | 275 | 264.0 | -4.0 | 279.2 | +1.5 | 32 | 34.1 | 33.4 | 38 | 47.5 | 38.4 |
| PGA-2019 | 3-wood | HeldOut2019 | 243 | 252.2 | +3.8 | 260.4 | +7.2 | 30 | 38.3 | 33.2 | 43 | 53.3 | 40.2 |
| PGA-2019 | 7-iron | HeldOut2019 | 172 | 164.5 | -4.3 | 169.2 | -1.6 | 32 | 34.9 | 31.9 | 50 | 63.9 | 46.6 |
| PGA-2019 | 8-iron | HeldOut2019 | 160 | 149.1 | -6.8 | 160.9 | +0.6 | 31 | 30.1 | 32.2 | 50 | 62.4 | 47.3 |
| PGA-2019 | 9-iron | HeldOut2019 | 148 | 132.1 | -10.7 | 150.6 | +1.7 | 30 | 25.6 | 31.7 | 51 | 59.3 | 47.7 |
| PGA-2019 | PW | HeldOut2019 | 136 | 111.6 | -18.0 | 137.8 | +1.3 | 29 | 22.1 | 32.0 | 52 | 57.7 | 49.0 |
| LPGA-2019 | Driver | HeldOut2019 | 218 | 225.7 | +3.5 | 226.7 | +4.0 | 25 | 29.2 | 26.6 | 37 | 45.2 | 35.5 |
| LPGA-2019 | 3-wood | HeldOut2019 | 195 | 210.2 | +7.8 | 203.5 | +4.4 | 23 | 21.8 | 19.4 | 39 | 38.4 | 30.0 |
| LPGA-2019 | 5-iron | HeldOut2019 | 161 | 163.3 | +1.4 | 153.6 | -4.6 | 23 | 28.0 | 22.1 | 45 | 53.3 | 39.8 |
Carry RMS error over all 32 rows: old 8.20%, new 3.30%

The old model is in the right range for long irons by coincidence but has strong structure: wedges
20 to 23% short (its lift polynomial turns negative at high spin ratio) and landing angles 8 to 14 deg
too steep.

## 5. Independent simulation cross-checks


| Case | Carry ref | Carry pred | Total ref | Total pred [min to max] | Land speed ref mph | pred | Land angle ref | pred | Land spin ref | pred |
|---|---|---|---|---|---|---|---|---|---|---|
| USGA ODS launch (R04) | - | 299.2 | - | 311.2 [304.3 to 323.5] | 66 | 64.1 | 36 | 39.0 | 1950 | 1928 |
| R&A R07 167/10.9/2686 | 272 | 278.8 | 291 | 291.8 [284.7 to 304.0] | - | 62.8 | - | 38.6 | - | 2093 |
| R&A R07 140/13.2/2611 | 223 | 226.6 | 244 | 247.9 [239.0 to 262.1] | - | 60.9 | - | 35.7 | - | 2133 |

Driver landing speed, angle and spin agree with the USGA simulation within 2 mph, 3.0 deg and
22 rpm (1.7 deg before section 11, 2.4 deg with the evidence-based low-spin lift), supporting the spin-decay constant and the reference table. Carry for the two R&A R07
launches is 2.5% and 1.6% longer than the R&A simulation (which used a 2019 conforming ball). Total
for R07 matches within 0.8 yd and 3.9 yd, but note the R07 *roll* is 19 and 21 yd while ours is
13.0 and 21.3 yd (our carry is longer).

## 6. Integrator convergence


| Method | Carry yd | Apex yd | Hang s | Landing deg |
|---|---|---|---|---|
| DP45 rtol 1e-6 | 283.535646 | 32.466182 | 6.856103 | 37.376865 |
| DP45 rtol 1e-9 | 283.535545 | 32.466077 | 6.856095 | 37.376792 |
| DP45 rtol 1e-12 | 283.535583 | 32.466072 | 6.856095 | 37.376787 |
| RK4 dt 0.01 | 283.535576 | 32.466068 | 6.856095 | 37.376785 |
| RK4 dt 0.001 | 283.535583 | 32.466072 | 6.856095 | 37.376787 |
| RK4 dt 0.0001 | 283.535583 | 32.466072 | 6.856095 | 37.376787 |

Default (DP45, rtol 1e-9, max step 0.05 s) differs from the tightest setting by 4e-5 yd in carry;
step-size error is negligible. Fixed-step RK4 at 10 ms already agrees to 1e-5 yd. The old model's
carry error came from Euler integration and from taking the first sample below ground.

## 7. Environmental effects


| Case | Carry yd | Change yd |
|---|---|---|
| calm 25 C sea level 50% RH | 283.5 | |
| 20 mph headwind (log profile, 10 m ref) | 241.3 | -42.2 |
| 20 mph tailwind (log profile, 10 m ref) | 306.7 | +23.2 |
| head loss / tail gain (log profile, 10 m ref) | 1.82 | |
| 20 mph headwind (uniform) | 244.8 | -38.7 |
| 20 mph tailwind (uniform) | 307.5 | +24.0 |
| head loss / tail gain (uniform) | 1.61 | |
| 155 mph / 11 deg / 2700 rpm at 50 F | 253.7 | |
| 155 mph / 11 deg / 2700 rpm at 70 F | 254.8 | |
| 155 mph / 11 deg / 2700 rpm at 90 F | 255.4 | |
| altitude 0 ft (ISA pressure, 25 C) | 283.5 | +0.0 (+0.00% per 1000 ft) |
| altitude 1000 ft (ISA pressure, 25 C) | 285.9 | +2.4 (+0.85% per 1000 ft) |
| altitude 5000 ft (ISA pressure, 25 C) | 292.5 | +9.0 (+0.63% per 1000 ft) |
| RH 10% | 283.2 | -0.34 |
| RH 90% | 283.9 | +0.33 |

Against RESEARCH.md section 12:

- Wind: 20 mph head costs 42.2 yd, tail gains 23.2 yd (log profile); ratio 1.82 (1.61 uniform), inside
  the 1.5 to 2.5 expectation. The published 300 -> 259 / 333 (41 / 33 yd) has a smaller ratio (1.24);
  our tailwind gain is lower than TrackMan's.
- Humidity: 0.7 yd from 10 to 90% RH, under the 1 yd expectation.
- Altitude: +0.8% for the first 1000 ft and +0.6% per 1000 ft up to 5000 ft. The published figures
  conflict (2.5 and 4.5 yd per 1000 ft); we match the lower one (2.3 yd) but fall **below** the
  1 to 1.8% per 1000 ft band RESEARCH.md suggests. See weak spots.
- Temperature: only +1.8 yd from 50 to 90 degF at 155 mph, against a published 8 yd. Launch data
  are measured, so the ball-speed effect of temperature (likely most of the published figure) is
  deliberately not applied; the air-only effect is small in this model. See weak spots.

## 8. Bounce and roll


| Shot | Surface | Firmness | Carry yd | Total yd [min to max] | Roll yd | Bounces |
|---|---|---|---|---|---|---|
| PGA driver | Fairway | 0.25 | 283.5 | 292.8 [287.4 to 302.4] | +9.3 | 5 |
| PGA driver | Fairway | 0.5 | 283.5 | 299.7 [291.9 to 313.7] | +16.2 | 5 |
| PGA driver | Fairway | 0.75 | 283.5 | 309.3 [298.0 to 327.0] | +25.8 | 7 |
| PGA driver | Rough | 0.5 | 283.5 | 284.2 [283.6 to 288.0] | +0.7 | 3 |
| LPGA driver 143/12.6/2506 | Fairway | 0.5 | 229.9 | 255.5 [245.6 to 271.1] | +25.6 | 6 |
| PGA 7-iron | Green | 0.5 | 174.1 | 177.3 [174.3 to 188.5] | +3.1 | 5 |
| PGA PW | Green | 0.5 | 141.3 | 140.7 [136.0 to 143.0] | -0.5 | 4 |
| PGA PW | Green | 0.9 | 141.3 | 146.5 [141.5 to 152.0] | +5.3 | 6 |

- PGA driver on a firmness-0.5 fairway rolls 16.2 yd (target 17; the calibration was not redone after section 12, it would move the anchor from 0.96 to 0.944): this is the **one calibration** of the ground
  model (see below), so it is not a validation.
- Firmness 0.25 to 0.75 gives 9.3 to 25.8 yd of roll; R&A R04 measured 4 to 31 yd across sites.
- LPGA driver rolls 25.6 yd (R&A R07 simulation for 140 mph: 21 yd).
- Full PW (9300 rpm) on a normal green: -0.5 yd (checks back slightly); R04 sand wedge on greens:
  -1 to +1.5 yd.
- The min to max band for a driver is roughly -8 / +14 yd around nominal, in line with the
  RESEARCH.md expectation of about +-8 yd on a 17 yd run, but asymmetric.

**Ground calibration (deviation from RESEARCH.md).** RESEARCH.md says to calibrate the fairway
rolling resistance so the tour driver rolls about 17 yd at firmness 0.5. That is impossible with
its firmness mapping: with Penner's constants at firmness 0.5, the hops alone carry the ball
21.6 yd past the landing point (later shallow bounces keep about 7 m/s), and even rho_g = 0.26
leaves 36 yd. I kept rho_g = 0.25 and the mapping's slopes, and calibrated instead the firmness at
which Penner's constants apply: 0.96 (bisection, `golf-traj calibrate-roll`; 0.99 before the
section 11 revision changed the driver flight slightly). This matches
RESEARCH.md 8.2's own cross-check that Penner's constants describe firm turf (they reproduce the
8.2 MPa R04 site). On greens Penner's constants stay at firmness 0.5, because Penner fitted them
to Haake's green impacts; with the fairway anchor a full wedge spun back about 9 yd on a normal green.

## 9. Known weak spots

1. **Landing angles are 3 to 4 deg too shallow** throughout (fit 4.2, held-out 3.2 deg RMS, almost
   all negative). No allowed parameter combination removed this without wrecking carry. Either the
   drag/lift shape at descent (S 0.3 to 0.7, outside all measured data) is wrong, or TrackMan's
   landing angle definition differs. RESEARCH.md expected 2 to 3 deg; we do not reach that.
2. **Fairway woods and low-spin long clubs**: PGA 3-wood +7.8%, PGA-2019 3-wood +7.2%, LPGA 3-wood
   +5% with landing 7 to 9 deg too shallow. This is the Re 150k to 200k, S 0.12 to 0.2 region where
   RESEARCH.md found no measurements. Mid irons at the LPGA end are 5% short.
3. **Density sensitivity** (altitude, temperature) is on the low side, because the measured
   reference curve is used as a function of Re: lower density lowers Re, which raises the table CD
   and offsets the density drop. The 8 measured points lie on one spin curve and cannot separate Re
   from S dependence (RESEARCH.md 5.2). Treat altitude and temperature predictions as +-50% uncertain.
4. **Spin ratio above 0.31** (every iron and wedge after launch) and **Re below 60 000** (wedge
   descent, chips) are extrapolations; flagged in every result.
5. **Bounce and roll**: Penner's equations are from memory [M]; all fairway/rough/bunker/path numbers
   and the firmness and moisture mappings are assumptions, calibrated on one number. Roll is very
   sensitive to landing angle: a 15 mph tailwind drive rolls 56 yd, a 5280 ft drive 37 yd. Expect
   +-50% on run; carry is the reliable number.
6. Reference data are tour averages of launch and of carry (mean launch gives a longer carry than
   mean carry by perhaps 1 to 3 yd), the atmosphere is assumed, and apex and landing angle are rounded
   to 1 yd and 1 deg. +-3% carry and +-2 deg landing is the realistic floor.
7. **Low-spin drives (S below 0.074)** are not anchored by any measurement; see section 11. They are
   flagged `SpinRatioBelowRange`. By default their lift follows the user's judgement (section 12), not data.
8. The spin axis is built perpendicular to the launch velocity (no gyro spin), a small deviation from
   RESEARCH.md 3 (rotation about the horizontal x axis); irrelevant at zero tilt, which all reference
   rows have.

## 10. Tests (as run)

`cargo test`: 52 passed, 0 failed (33 unit, 17 physics, 2 legacy baseline). Covered: vacuum
against the closed form (1e-6 relative on range, apex, time), left/right mirror symmetry, mechanical
energy (translational + potential + spin) never increasing without wind over the whole shot,
headwind shorter than tailwind with loss/gain ratio in 1.5..2.5, crosswind directions, higher
altitude carries farther, humidity under 1 yd, firmer ground rolls more (monotone over 5 firmness
levels), faster green rolls more, uphill landing shortens carry, slopes steer the roll, range flags,
waypoint completeness and ordering, integrator step error, sign conventions (axis, sidespin, HLA),
pressure conversions (ISA, altimeter <-> station round trip, kinds distinguished), density and
viscosity reference values, Penner cross-check against RESEARCH.md 8.2, invalid inputs
(NaN, out-of-range, unit mistakes such as mph passed as m/s or psi as Pa, conflicting spin inputs).
`cargo clippy --all-targets -- -D warnings`: clean. `cargo fmt --check`: clean.

## 11. Low-spin revision (2026-12-16, after the FlightScope comparison)

**Trigger.** In a 15-shot comparison with FlightScope's Trajectory Optimizer
(`comparison/FLIGHTSCOPE_COMPARISON.md`), a 167 mph, 10.9 deg, 1800 rpm drive (sea level, 77 F, 50% RH)
gave 252.2 yd carry / 66 ft apex here against FlightScope's 280.5 yd / 82.7 ft. At 2686 rpm the two
agree within 4 yd. The launch spin ratio is 0.054, below every reference row, and no flag was raised.
A golfer judged about 280 yd realistic. That judgement and FlightScope's number are **not** data,
and nothing was fitted to them.

**Cause.** The shot is lift-limited. Below S = 0.085 (the lowest point of the measured modern-ball
table) the built model used the Lyu quadratic, which falls almost linearly to zero: CL = 0.098 at
S = 0.054 against 0.139 at S = 0.080 (the 2686 rpm shot), 30% less lift for 33% less spin. Carry is
very sensitive here: a 20% lift increase gives +19 yd, a 5% drag decrease +8 yd. Drag is not the
problem: below the reference curve CD drops only with slope b_lo = 0.18, and the evidence below gives
a spinning-to-static drag ratio consistent with that.

**Evidence found** (tags as in RESEARCH.md):

| Source | What it gives | Tag | Use |
|---|---|---|---|
| Lyu et al. 2018 (MDPI Proceedings 2(6):238) | lift tests at 32 to 91 m/s and 1500 to 4500 rpm; 2nd-order polynomial fits, coefficients not printed; nothing stated about lift below S = 0.1 | [S] | The fit range may reach S of about 0.037 (1500 rpm at 91 m/s) [C], but whether low-S points exist is not stated, so the quadratic is unverified below 0.085 |
| US 7,594,867 Table 3 | lowest measured point S = 0.085, CL = 0.144 | [S] | Level anchor of the continuation |
| Smits & Smith 1994, as quoted in patents | `CL = 0.54 S^0.4`, valid S 0.08 to 0.20, 1990s ball | [S2] | Shape (exponent 0.4) |
| Bearman & Harvey 1976, as summarised in RESEARCH.md 5.3 | CL about 0.08 at S 0.02 rising to 0.25 at S 0.3 (exponent ln(0.25/0.08)/ln 15 = 0.42 [C]); at S 0.13 CL 0.16, at S 0.15 CL about 0.18 and CD about 8% above static | [S2] | Shape; drag ratio |
| arXiv 1806.00378 (CFD, Re 150k) and Li et al. 2015/2017 CFD quoted there | static CD 0.247 (Re 150k) and 0.217 (Re 110k); at S 0.1 CD 0.238, CL 0.134 (Re 110k) | [S2] | Drag slope at low S of about 0.1 to 0.2: supports b_lo = 0.18, no drag change |
| Golf Digest robot test (McIlroy delivery, about 186.7 mph, 10.5 deg): 2000 rpm carried 333.4 yd, 2560 rpm 325.3 yd | figures seen only in a search-result summary; the page returned 403. Carry is from a GCQuad, a camera unit whose carry is computed by its own model | [S2, unverified] | Not data: a second commercial model that, like FlightScope, loses no carry at low spin. This model gives 295.7 and 312.1 yd for those launches |

No measured CL or CD for a modern ball at S of about 0.03 to 0.06 was found, and no radar-tracked
carry for low-spin drives with known launch conditions (R&A R07 has TrackMan long-drive data, but
the PDF could not be read here).

**Change.** (1) New flag `SpinRatioBelowRange` when S < 0.074, the lowest launch spin ratio among the
reference rows (PGA 2023 driver, S = 0.0744). It is raised in single-shot and batch output. (2) Below
S = 0.085 the lift is now `CL(0.085) (S/0.085)^0.4`: the Smits/Bearman shape, anchored on the
modern-table value at 0.085. Continuous, unchanged at and above 0.085 (`low_spin_lift_exponent = 0`
restores the old quadratic). Drag unchanged. The fit was re-run with the same split and the same
objective, and the roll calibration was redone (Penner firmness 0.99 -> 0.96).

**What anchors the low-spin region now:** the measured table level at S = 0.085 [S] and the curve
shape from two 1970s to 1990s datasets [S2]. Not FlightScope, not GCQuad, not the 280 yd judgement.

**Before / after:**

| | Before | After |
|---|---|---|
| 167 / 10.9 / 1800 carry, apex | 252.2 yd, 66.4 ft, no flag | 259.8 yd, 76.6 ft, `SpinRatioBelowRange` |
| 167 / 10.9 / 2686 carry | 279.0 yd | 279.1 yd |
| Fit objective (form C) | 0.1773 | 0.1738 |
| Fit rows: carry RMS / apex RMS / land RMS | 2.63% / 2.25 yd / 4.24 deg | 2.63% / 2.19 yd / 4.22 deg |
| Held-out 2023 | 3.59% / 1.86 yd / 3.21 deg | 3.59% / 1.86 yd / 3.21 deg (unchanged) |
| Held-out 2019 | 3.61% / 2.15 yd / 4.18 deg | 3.61% / 2.16 yd / 4.18 deg |
| USGA ODS landing angle (ref 36 deg) | 37.7 | 38.4 (slightly worse) |
| 15-shot FlightScope comparison, carry RMS / MAE | 9.1 / 6.4 yd | 7.6 / 5.9 yd |
| Same without the 1800 rpm shot | 5.6 / 4.9 yd | 5.6 / 4.8 yd |

Only rows with launch S below 0.085 change (the two PGA drivers, by 0.5 yd and 0.1 yd). Held-out
results are not worse. The fitted parameters moved only in the 7th significant digit.

**Still uncertain.** The 1800 rpm shot is still 21 yd short of FlightScope. The remaining gap cannot
be settled with data: it would need either more low-spin lift than the old-ball shape gives
(about +20 to 30% at S of about 0.05 to 0.07), or less drag, and no measurement supports either.
Treat any carry with `SpinRatioBelowRange` as uncertain by roughly +-15 yd for a tour-speed driver.
The most useful next step would be radar-tracked (not camera-computed) carry for drives with
1600 to 2200 rpm at known launch conditions.

## 12. User low-spin calibration (2026-12-16, on by default)

**What it is.** The user (a golfer) judged from playing experience that the 1800 rpm drive above should
carry about 280 yd, and chose to calibrate the low-spin region to that judgement. **Source: the user's
experience, not a measurement.** Implementation: `AeroParams::user_low_spin_calibration = true`
(default). Below S = 0.085, CL is held at its S = 0.085 value (0.142 with the fitted parameters).
That is the most lift that keeps CL monotonic in S. Everything at S >= 0.085 is unchanged. The
`SpinRatioBelowRange` flag is kept.

**280 yd was not reachable** under the constraints the user accepted (S >= 0.085 unchanged, monotonic
lift, smooth carry-vs-spin curve). With constant lift below 0.085 the shot reaches 266.0 yd. Reaching 280
would need either lift that increases as spin falls, or drag below static-ball CFD values with a
U-shaped carry curve (1500 rpm longest). Both were rejected.

**Which shots it affects:** only those whose spin ratio drops below 0.085 at some point in flight,
in practice low-spin drives (at 167 mph, below about 2840 rpm launch; at 171 mph, below about 2900).
Irons and wedges are unaffected. Of the reference rows, only the PGA 2023 driver (fit row, carry
283.1 -> 283.5 yd) and the PGA 2019 driver (held-out, 279.1 -> 279.2 yd) move.

**How to switch back:** `user_low_spin_calibration: false` in `AeroParams`. On the CLI use
`--user-low-spin-calibration false` (shot and batch), or put `"user_low_spin_calibration": false` in
a shot JSON. That restores the evidence-based power law of section 11.

**Carry vs spin, 167 mph / 10.9 deg, 14.69 psi, 77 F, 50% RH, flight only:**

| rpm (launch S) | Calibrated: carry yd / apex ft / land deg | Evidence-based (section 11) |
|---|---|---|
| 1500 (0.045) | 264.3 / 87.5 / 35.3 | 253.0 / 71.0 / 30.4 |
| 1800 (0.054) | 266.0 / 87.1 / 34.8 | 259.8 / 76.6 / 31.8 |
| 2000 (0.060) | 268.3 / 87.7 / 34.9 | 264.6 / 80.6 / 33.0 |
| 2200 (0.066) | 271.2 / 89.4 / 35.4 | 269.3 / 85.2 / 34.4 |
| 2400 (0.072) | 274.5 / 92.7 / 36.4 | 273.7 / 90.7 / 35.9 |
| 2686 (0.080) | 279.2 / 100.3 / 38.4 | 279.1 / 100.0 / 38.3 |

Carry is monotonic in spin in both versions. With the calibration the apex is nearly flat
(87 to 88 ft) below 2000 rpm, with a 0.4 ft dip at 1800. With constant CL the lift force no longer
depends on spin until S rises above 0.085 late in the flight. FlightScope's
apex for 1800 rpm is 82.7 ft. A known artefact: as S tends to 0 the calibrated lift stays at 0.142
instead of falling to zero, so a near-knuckleball drive (well under 1000 rpm) would get unrealistic
lift. Such shots are flagged (`SpinRatioBelowRange`, and `ReverseMagnusRisk` at low Re).

Golf Digest launch (186.7 mph, 10.5 deg; information only, GCQuad-computed 333.4 / 325.3 yd):
calibrated 307.4 yd at 2000 rpm and 314.0 yd at 2560 rpm; evidence-based 302.3 and 313.1 yd.
(The 295.7 / 312.1 yd quoted in section 11 were computed before the section 11 revision.)

**Errors:** fit rows 2.64% / 2.13 yd / 4.21 deg (was 2.63% / 2.19 / 4.22). Held-out 2023 and 2019
unchanged to two decimals. The fitted parameters were not refitted. The 15-shot FlightScope comparison
goes from RMS 7.6 / MAE 5.9 yd to RMS 6.6 / MAE 5.5 yd, but the 1800 rpm shot's agreement is now partly
built in, so it is no longer an independent comparison point.
