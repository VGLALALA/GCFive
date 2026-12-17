# Golf ball trajectory model: research notes for the implementer

Status: research only. No Rust code exists yet in `rust/trajectory/`. This file is written so the crate can be built from it without access to the sources. Every number is tagged:

- **[S]** sourced, and I read the value in the source (URL in section 16)
- **[S2]** sourced second-hand (a patent or review quoting the primary paper; primary not read)
- **[M]** from my memory of a paper I could not open; verify before relying on it
- **[A]** my assumption or engineering choice
- **[C]** computed by me from sourced numbers (a throwaway Node script, not part of the deliverable)

Read section 13 before writing the aerodynamics: the unfitted literature coefficients do **not** reproduce tour carry data well, and a carry-only fit gives a wrong trajectory shape.

---

## 1. Summary of the recommendation

| Part | Recommendation | Confidence |
|---|---|---|
| Flight | 3D point mass, drag + Magnus lift, coefficients as functions of Reynolds number and spin ratio, anchored on an 8-point measured (Re, S) curve; 2 to 4 free parameters fitted jointly to carry, apex and landing angle | Medium. Driver flight agrees with USGA/R&A simulations unfitted; irons need the fit |
| Spin decay | `dω/dt = -c·(ρ/ρ_ref)·|u|·ω/R`, c = 2.0e-5 to 2.5e-5 | Good (two independent radar/tunnel sources) |
| Atmosphere | Humid-air density (ideal gas mixture, Tetens), Sutherland viscosity, ISA pressure from altitude, NWS altimeter-to-station conversion, log wind profile | Good |
| Integrator | Adaptive RK45 (Dormand-Prince) with dense output and root-finding for apex and ground contact | Good |
| Bounce | Penner's rotated-rigid-surface model, with firmness scaling the effective angle and restitution | Low to medium. Reproduces R&A firm-fairway measurements roughly; ±50% on run |
| Roll | Constant rolling deceleration `(5/7)·ρ_g·g` plus slope term; `ρ_g = 0.784 / Stimp_ft` on greens | Greens good; fairway and rough values are assumptions |

---

## 2. Check of the existing Python model (`trajectory_simulation/ball.py`, `flightDataCalculation.py`)

I read the code; Python is not installed so nothing was run. Findings against the weaknesses listed in the brief:

| Claim | Verdict | Detail |
|---|---|---|
| Explicit Euler at 0.01 s | Confirmed | `update()` does `velocity += a*dt` then `position += velocity*dt` (semi-implicit Euler), default `delta=0.01` |
| Fixed air density | Confirmed | `rho = 1.225`, `mu = 1.802e-5` are dataclass constants; no temperature, pressure, altitude or humidity input |
| No wind | Confirmed | forces use `self.velocity` directly |
| Lift linear in spin ratio | **Not correct** | `S = 0.5·ρ·A·R·(1.99 − 3.25·s)` and `F = S·(ω × v)` give `CL = 1.99·s − 3.25·s²`, a quadratic. This is the Lyu et al. 2018 fit (section 5.3). The real defects: it is used far outside its measured range (it peaks at s = 0.306 and goes negative above s = 0.612, so a slow, high-spin wedge shot gets downward "lift"), and it has no Reynolds dependence |
| Cd piecewise in Re only | Confirmed, and worse | Cd is discontinuous: 0.60 below Re 50 000, then 0.698 at 50 000 (jump), 0.519 just below 87 500 and 0.252 just above (jump of 0.27). Minimum 0.209 at Re 135 000, rising to 0.29 at Re 200 000. No spin dependence at all |
| Carry at first sample below ground, no interpolation | Confirmed | `next(i for ... if pos[1] <= 0.0 and i > 0)`; error up to one step (about 0.3 m at landing speed). Also the ball starts at y = 0.05 m, and `position_list` stores the pre-bounce position |
| HLA rotates about the x (target) axis | Confirmed bug | velocity is `Rx(HLA)·Rz(VLA)·(v,0,0)`. The resulting horizontal direction is `atan(tan(VLA)·sin(HLA))`; for VLA 10.4°, HLA 2° the ball starts 0.37° offline instead of 2°. It should rotate about the vertical (y) axis |
| Hard-coded ground | Confirmed | flat y = 0, `u_k = 0.4`, `u_kr = 0.2`, `nu_g = 0.0012`, no surface types |

Additional defects found:

1. **Restitution branches are swapped.** The code uses `e = 0.12` when the normal speed is below 20 m/s and the quadratic `0.510 − 0.0375v + 0.000903v²` above it. The quadratic equals 0.121 at v = 20, so it is clearly the low-speed branch that joins a constant 0.12 above 20 m/s (Penner's form, section 8). As coded, every realistic landing (normal speed 12 to 18 m/s) gets e = 0.12 instead of 0.19 to 0.26, so bounces are too dead.
2. `time_of_flight` returned to the caller is the total simulated time including bounce and roll, not hang time.
3. The bounce uses `length(omg_norm)` (spin about the ground normal) in the tangential-velocity formula where Penner uses the backspin component; sidespin and backspin are not treated correctly.
4. `angle_between(velocity, normal)` returns an angle above 90° for a descending ball; the formula then works only by trigonometric accident for the sine term and feeds an oversized angle into `theta_c`.
5. Spin decay in flight is a viscous torque `8πμR³ω`, which is negligible (time constant of hours); real spin decay is about 3 to 4% per second.
6. On-ground detection is `y < 0.022`, so "rolling" forces switch on during low bounces.

Use it only as a comparison baseline. If the old-vs-new comparison is required and Python stays unavailable, port `update()` and `bounce()` literally (including the bugs) as a test-only module and say so.

---

## 3. Units, axes and sign conventions [A]

Internal units are SI (m, s, kg, rad). Public inputs may be given in the unit systems launch monitors use; convert at the boundary.

**Axes.** Internally use a right-handed frame: `x` downrange along the target line, `y` to the golfer's **left**, `z` up (x forward with y right and z up would be left-handed). The public API reports lateral values as **right positive**, i.e. `lateral_right = -y`. State this in the README and test it. (x forward, y up, z right is also right-handed and matches the old Python layout; either is fine, pick one and test it.)

**Launch inputs:**

| Quantity | Unit | Sign |
|---|---|---|
| Ball speed | m/s (accept mph: ×0.44704) | positive |
| Vertical launch angle (VLA) | degrees above horizontal | up positive |
| Horizontal launch angle (HLA) | degrees from target line | **right positive** |
| Total spin | rpm (×2π/60) | positive |
| Spin axis tilt | degrees | **positive = axis tilted right = ball curves right** (fade/slice for a right-hander). This is the TrackMan and GCQuad convention |
| Backspin / sidespin | rpm | sidespin positive = curves right |

Conversions: `backspin = total·cos(axis)`, `sidespin = total·sin(axis)`, `total = hypot(back, side)`, `axis = atan2(side, back)`.

**Velocity** (x forward, y left, z up): with `h = HLA`, `v = VLA`

```
vx =  V·cos(v)·cos(h)
vy = -V·cos(v)·sin(h)        (right positive HLA gives negative y-left)
vz =  V·sin(v)
```

**Spin vector.** Lift acts along `ω × u`. For a ball moving along +x, pure backspin is `ω = (0, -ω, 0)` in the x-forward, y-left, z-up frame (the vector points to the golfer's right), which gives `ω × u` along +z. Build the general case as: start from `(0, -ω, 0)`, rotate about the x axis by the spin-axis tilt in the sense that makes positive tilt produce a rightward lift component, then rotate about z by the HLA so the axis stays perpendicular to the horizontal launch direction. Do not trust a derivation on paper; write these tests first:

- axis = 0: lift acceleration has zero lateral component and positive vertical component
- axis = +10°: ball finishes right of its start line
- HLA = +2°, axis = 0: lateral offset at carry ≈ carry·tan(2°), to the right
- mirror test: (HLA, axis) → (−HLA, −axis) mirrors the trajectory exactly

**Outputs:** carry = horizontal distance from the launch point to first ground contact (straight line, not along the target line; also report downrange and lateral separately). Lateral offset right positive. Curve = lateral offset at landing minus the offset the start direction alone would give. Landing angle = angle below horizontal of the velocity at first contact, positive number. Apex = maximum height above the launch point. Hang time = time to first contact.

**Measured launch data.** Ball speed, launch angles and spin from the camera are post-impact measured values. Temperature affects ball speed through ball and club stiffness at impact, which is already contained in a measured speed. Apply temperature only through air density and viscosity. Do not add any "cold ball" speed correction to measured data; offer it only as an explicitly separate, off-by-default option for hypothetical "what if I hit this same swing in cold weather" queries.

---

## 4. Atmosphere

### 4.1 Pressure

Three different pressures exist [S, NWS]:

- **Station pressure**: the real pressure at the site. This is what the physics needs.
- **Altimeter setting (QNH)**: station pressure reduced to sea level with the standard atmosphere. Aviation METARs report this.
- **Mean sea level pressure**: reduced with observed temperature. Weather apps usually show this or QNH. At 1600 m it reads about 1013 hPa while the real pressure is about 835 hPa.

API: take `pressure` plus an enum `{Station, SeaLevelCorrected}`; if none is given, derive from altitude.

**From altitude only (ISA troposphere)** [S, Wikipedia "Density of air"]:

```
p = p0 · (1 − L·h/T0)^(g·M/(R·L))
p0 = 101325 Pa, T0 = 288.15 K, L = 0.0065 K/m, g = 9.80665, M = 0.0289652 kg/mol, R = 8.31446 J/(mol·K)
exponent g·M/(R·L) = 5.25588
```

**Sea-level-corrected to station** (NWS/MetPy altimeter formula) [S]:

```
p_station_hPa = (A^n − p0^n · L · h / T0)^(1/n) + 0.3
n = 0.190284, p0 = 1013.25 hPa, T0 = 288 K (NWS uses 288), L = 0.0065 K/m, h in metres, A = altimeter setting in hPa
```

Test values [C]: A = 1013.25, h = 0 gives 1013.25 + 0.3 − 0.3 (the 0.3 hPa is a sensor-height offset; the round trip `station → altimeter → station` must be exact). A = 1013.25, h = 1609 m gives about 835 hPa. Treating an MSL pressure as QNH adds an error below about 0.5% in density for normal temperatures; document it.

### 4.2 Humid-air density [S]

```
p_sat = 610.78 · exp(17.27·Tc / (Tc + 237.3))     Pa, Tc in °C   (Tetens)
p_v   = RH · p_sat                                 RH in 0..1
ρ     = (p − p_v)/(R_d·T) + p_v/(R_v·T)            T in K
R_d = 287.058, R_v = 461.495 J/(kg·K)
```

Stated accuracy better than 0.2% from −10 to 50 °C. Test values [C]: 15 °C, 101325 Pa, RH 0 gives 1.2250; 25 °C, 101325 Pa, RH 0.5 gives 1.1769; 23.9 °C (75 °F), 101592 Pa (30 inHg), RH 0.5 gives 1.1848 (USGA standard test atmosphere). Humid air is **less** dense than dry air; test that.

### 4.3 Viscosity [S]

Sutherland, US Standard Atmosphere 1976 form: `μ = 1.458e-6 · T^1.5 / (T + 110.4)` Pa·s, T in K. 15 °C gives 1.789e-5. Humidity changes μ by under 1% in the playing range; ignore it [A].

`Re = ρ·|u|·D/μ`, D = ball diameter.

### 4.4 Wind profile [S for the formula and roughness range, A for the defaults]

Wind is usually reported at 10 m. Neutral log law:

```
U(z) = U_ref · ln((z + z0)/z0) / ln((z_ref + z0)/z0)      for z ≥ 0
z_ref = 10 m default; z0 = 0.03 m default (open grassland range 0.01 to 0.05 m)
```

The `+z0` keeps the profile finite and zero at the ground [A]. With z0 = 0.03, wind at 1 m is 60% and at 30 m is 119% of the 10 m value. A 1/7 power law is an acceptable alternative (equivalent near 10 m over open land) but the log law is more reliable in the lowest 20 m. Expose `z0` and a `Uniform` option. Trees and terrain make real course wind far messier; say so.

Wind direction input: degrees, meteorological "from" convention relative to the target line is error-prone, so define explicitly [A]: `wind_from_deg`, 0 = pure headwind (blowing from the target toward the golfer), 90 = from the right (pushes the ball left), 180 = tailwind. Wind vector is horizontal. Test head vs tail and left vs right.

Aerodynamic forces use the air-relative velocity `u = v − w(z)`; spin ratio and Reynolds number use `|u|`.

---

## 5. Flight model

### 5.1 Equations of motion

State: position `r`, velocity `v`, spin vector `ω` (keep the vector; its direction is fixed in flight, only magnitude decays [A, standard]).

```
u   = v − w(z)
q   = ½·ρ·A·|u|²            A = π·D²/4
S   = |ω_perp|·R/|u|         ω_perp = component of ω perpendicular to u (gyro component gives no lift) [A]
F_D = −q·CD·û
F_L =  q·CL·(ω × u)/|ω × u|
m·dv/dt = F_D + F_L − m·g·ẑ
```

Use `g = 9.80665`. Ball defaults [S, Rules of Golf limits]: mass ≤ 45.93 g, diameter ≥ 42.67 mm; use m = 0.04593 kg, D = 0.04267 m. Moment of inertia: uniform sphere 0.4·m·R² = 8.36e-6 kg·m² (83.6 g·cm²); patents quote real balls at 82 to 90 g·cm² [S2], so 0.4·m·R² is a fair default. Moment of inertia matters only in bounce and roll.

Guard `|u| → 0` and `|ω × u| → 0` (no lift).

### 5.2 Primary anchor data: measured (Re, S) curve [S]

US patent 7,594,867 (Acushnet, "Surface pattern for golf balls"), Table 3, ball 1.68 in / 1.62 oz, gives aerodynamic force magnitude `Cmag = sqrt(CL² + CD²)` and angle `atan(CL/CD)` at eight (Re, spin ratio) pairs, as low / median / high of an acceptable band. Converting the **median** column [C]:

| Re | S | Cmag | angle | CD | CL |
|---|---|---|---|---|---|
| 230 000 | 0.085 | 0.265 | 33° | 0.2222 | 0.1443 |
| 207 000 | 0.095 | 0.271 | 36° | 0.2192 | 0.1593 |
| 184 000 | 0.106 | 0.280 | 38° | 0.2206 | 0.1724 |
| 161 000 | 0.122 | 0.291 | 40° | 0.2229 | 0.1871 |
| 138 000 | 0.142 | 0.311 | 41° | 0.2347 | 0.2040 |
| 115 000 | 0.170 | 0.344 | 42° | 0.2556 | 0.2302 |
| 92 000 | 0.213 | 0.390 | 43° | 0.2852 | 0.2660 |
| 69 000 | 0.284 | 0.440 | 42° | 0.3270 | 0.2944 |

Band half-width is about ±0.015 in Cmag and ±2° in angle. All eight points lie on one curve of roughly constant spin (about 3000 rpm at sea level: `S·Re` is constant at about 19 600), i.e. a driver-like flight from launch (Re 230 000) to apex (Re 69 000). **They therefore cannot separate the Re dependence from the S dependence.** That is the central modelling difficulty; see 5.4 and 13.

Independent check, US patent 6,945,880, Tables 11 and 12, measured on commercial balls (average of two orientations) [S]:

| Ball | CL at Re 70 000, S 0.188 | CL at Re 180 000, S 0.110 | CD at Re 70 000, S 0.188 | CD at Re 180 000, S 0.110 |
|---|---|---|---|---|
| Pinnacle Gold | 0.216 | 0.158 | 0.276 | 0.225 |
| Pro V1 | 0.209 | 0.168 | 0.274 | 0.227 |
| Pro 2p | 0.232 | 0.174 | 0.288 | 0.231 |
| HX Red | 0.215 | 0.179 | 0.282 | 0.228 |
| Rule 35 Red | 0.227 | 0.177 | 0.284 | 0.227 |

The Re 180 000 point agrees with the table above (CD 0.221 vs 0.227, CL 0.176 vs 0.168). The Re 70 000, S 0.188 point is **off** the 3000 rpm curve (it is about 2000 rpm) and is the only measured off-curve point I found: versus Re 69 000, S 0.284 it gives `ΔCD/ΔS ≈ 0.53` and `ΔCL/ΔS ≈ 0.85` at Re 70 000 [C]. Ball-to-ball spread is about ±3% in CD and ±8% in CL.

### 5.3 Other published coefficient information

- **Lyu, Kensrud, Smith, Tosaya 2018** (13 production balls fired through still air, 18 to 91 m/s, 1500 to 4500 rpm) [S]: CL is a second-order polynomial in S; CD is two polynomials in Re. The paper does not print the coefficients. The average lift fit `CL = 1.99·S − 3.25·S²` is quoted by two open-source projects and the old Python code [S2]. It matches the patent table within 0.01 for S from 0.085 to 0.284. Measured range of S is at most about 0.31 (4500 rpm at 32 m/s) [C]. Non-spinning CD is about 0.5 at Re 50 000 and about 0.2 at Re 100 000. Model-to-model difference about 0.02 in CD and CL; simulated carry spread 18 m across models for one driver launch. Lift was not measured below 32 m/s because of reverse Magnus effect.
- **Smits & Smith 1994** (wind tunnel) [S2, from a patent quoting it]: `CD = 0.24 + 0.18·S + 0.06·sin(π(Re − 90 000)/200 000)`, `CL = 0.54·S^0.4`, valid 70 000 < Re < 210 000, 0.08 < S < 0.20. This describes a 1990s ball; its CD at Re 184 000, S 0.106 is 0.319 against 0.221 for modern balls. Do not use its drag. Its `∂CD/∂S = 0.18` at fixed Re is the only published fixed-Re spin slope found.
- **Bearman & Harvey 1976** (large spinning model, Re 40 000 to 240 000, S 0.02 to 0.3) [S2]: CL rises monotonically from about 0.08 to 0.25; CD rises from about 0.27 to 0.32 for S above 0.1; trends independent of Re between 126 000 and 238 000. Reverse Magnus seen at 13.7 m/s and below 1500 rpm. An older quoted data set gives CL about 0.3 and CD 0.27 to 0.34 at S = 0.4, Re 1e5. Old ball geometry: use for shape, not level. It implies `∂CD/∂S ≈ 0.18 to 0.25` and lift saturating near 0.25 to 0.30 at high S.

No public data were found for S above 0.31 on modern balls. Short irons and wedges fly at S from 0.3 at launch to 0.6 at landing, so that region is an extrapolation whatever is chosen.

### 5.4 Recommended coefficient functions

**Lift**

```
CL(S) = 1.99·S − 3.25·S²                       for S ≤ S0 = 0.28        [S2, checked against 5.2]
CL(S) = CL0 + (CL_max − CL0)·(1 − exp(−(S − S0)·k0/(CL_max − CL0)))   for S > S0   [A]
CL0 = 0.3024 (value at S0), k0 = 0.17 (slope at S0), CL_max = fit parameter, prior 0.34, must stay above 0.31
```

This is C1-continuous at S0. A guard is needed: `CL_max ≤ CL0` makes the expression blow up (I hit this in the scratch check). The carry results are insensitive to CL_max between 0.34 and 0.38 [C].

**Drag**, form A (start here):

```
CD(Re, S) = CD_ref(Re) + B·(S − S_ref(Re))
CD_ref(Re), S_ref(Re): linear interpolation in Re of the 5.2 table; clamp to the end values outside 69 000..230 000
B: fit parameter, prior range 0.18 (Smits/Bearman fixed-Re slope) to 0.55 (the one off-curve modern measurement)
```

Form B (try if form A leaves structured residuals, which section 13 suggests it will): let the slope differ on the two sides of the reference curve, `B_lo` for `S < S_ref(Re)` and `B_hi` for `S > S_ref(Re)`, or make it decay with S, for example `B_hi·S_sat·tanh((S − S_ref)/S_sat)`. Choose between forms on the fit set only.

Optional single ball multipliers `k_D`, `k_L` (default 1.0) exposed in the ball struct for different ball models; the data support roughly ±3% drag and ±8% lift between balls [S]. No per-brand presets are justified by public data.

**Supported range and flags.** Return warnings (not errors) when the trajectory leaves:

- Re below 60 000: drag crisis region, CD rises toward 0.5 and lift can reverse at low spin; the model clamps CD_ref at its Re 69 000 value [A], which underestimates drag for chips and pitches
- Re above 230 000 (ball speed above about 80 m/s / 180 mph at sea level): clamped
- S above 0.31: beyond measured lift data
- S below 0.05 at Re below 100 000: reverse-Magnus risk

### 5.5 Free parameters and fitting rules

Fit at most: `B` (or `B_lo`, `B_hi`), `CL_max`, and optionally one lift-shape parameter. Do **not** fit the spin-decay constant, atmosphere or the reference table. Objective must combine carry, apex **and** landing angle (for example sum of squared relative errors with apex and landing angle weighted equal to carry); section 13 shows a carry-only objective is satisfied by a physically wrong model. Report fit-set and held-out errors separately, per metric. If held-out error is much worse than fit error, say so rather than adding parameters.

---

## 6. Spin decay [S]

Both radar (Tavares et al. 1998) and wind-tunnel (Smits & Smith 1994) data fit `SRD = (dω/dt)·R²/v² = −c·S`, hence

```
dω/dt = −c·|u|·ω/R            c = 2.0e-5 (Smits), 2.5e-5 (Tavares)
```

(read in A. Nathan's note "The spin decay of a baseball", which reproduces both). Time constant `R/(c·v)`: 23.8 s (Smits) or 19.1 s (Tavares) at 44.7 m/s. Tavares' torque model `I·dω/dt = −R·ρ·A·CM·v²`, `CM = β·S`, β = 0.010 to 0.012 shows the decay scales with air density, so use

```
dω/dt = −c·(ρ/ρ_ref)·|u|·ω/R      ρ_ref = 1.18 kg/m³, default c = 2.0e-5, expose c
```

Check [C]: 180 mph, 10°, 2520 rpm with c = 2.0e-5 lands at 1937 to 1961 rpm; the USGA simulation for the same launch gives 1950 rpm (section 12). That supports c = 2.0e-5. A commonly used constant "4% per second" (used in the Lyu et al. simulation) is consistent for a driver.

---

## 7. Numerical method

- Dormand-Prince RK45 with adaptive step, relative tolerance 1e-9 on position and velocity, max step 0.05 s. A hand-written implementation is about 60 lines; no crate needed. (`serde`/`serde_json` for export is the only dependency I would add.)
- Events by root-finding on the dense-output interpolant (or bisection on a re-integrated last step): apex is `vz = 0` crossing from positive; ground contact is `z − ground(x, y) = 0` crossing downward. Landing elevation difference: the ground plane for the first contact is at `z = Δh` relative to the tee.
- Convergence evidence to reproduce [C]: fixed-step RK4 for a 171 mph driver gives carry 297.4520 yd at dt = 0.01 s, 297.4521 at 0.001 s and 297.4521 at 0.0001 s. Step error is below 1e-4 yd even at 10 ms with RK4; the old model's error comes from Euler and from not interpolating the landing.
- Waypoints: resample the dense output at the requested spacing (default 0.01 s in flight is plenty; allow distance-based spacing), and always include the exact apex, first-contact, each bounce and rest points, tagged with phase `Flight`, `Bounce`, `Roll`, `Rest`.
- Vacuum test: with ρ = 0 the range is `V²·sin(2θ)/g`, apex `V²·sin²θ/(2g)`, time `2V·sinθ/g`; require agreement to 1e-6 relative.
- Energy test: with no wind, `½mv² + mgz` must be non-increasing at every waypoint (lift does no work, drag removes energy).

---

## 8. Bounce

### 8.1 What the measurements say

- **Haake 1989** (PhD thesis; 721 photographed impacts on 16 greens, 17 to 28 m/s, 35° to 55°, backspin 0 to about 6500 rpm) [S]: rebound speed rises with incident speed and falls with backspin and steeper incidence; many balls leave with topspin close to the rolling value `v/R`; above a backspin of about 350 rad/s (3300 rpm) greens split into "rolling" greens (ball leaves rolling whatever the backspin) and "slipping" greens (ball keeps backspin, checks or screws back). Pitch-mark depth scales with normal velocity squared. Typical regressions for a two-piece ball on one test green: `V_out = 2.79 + 0.20·V_in + 0.0045·ω_in`, `angle_out = 28.4 + 0.9·V_in + 0.035·ω_in`, `ω_out = 100.1 + 9.3·V_in + 0.26·ω_in` (m/s, degrees, rad/s, backspin negative). A 22 m/s, 45°, no-spin impact rebounds at 6.4 to 7.9 m/s, 39° to 55°, with 270 to 330 rad/s topspin.
- **R&A report R04, Johnson et al. 2008** (pitching-machine impacts filmed at 5 fairways and 6 greens characterised with the USGA TruFirm) [S]:
  - Landing conditions used (elite players): driver 64 mph, 36°, 2250 rpm; 5-iron 56.5 mph, 44°, 4550 rpm; sand wedge 52.5 mph, 51°, 9000 rpm. Targets from USGA data: 66 mph / 36° / 1950 rpm, 56 / 44° / 4440, 49 / 51° / 9060.
  - TruFirm ranges across sites: stiffness 2.2 to 8.7 MPa, resilience 0.12 to 0.34, penetration 8.8 to 15.4 mm, moisture 15 to 50%. Fairways: 4.7, 8.2, 2.2, 4.2, 3.0 MPa. Greens: 5.7, 7.8, 8.7, 2.4, 4.5, 5.3 MPa.
  - Driver on fairway, read from the charts (±1 unit) [S, chart reading]:

    | Stiffness MPa | V_out mph | Spin change rpm | Bounce + roll yd |
    |---|---|---|---|
    | 2.2 | 21 | 3350 to 4000 | 12 to 14 |
    | 3.0 | 10 | 3930 | 4 to 5 |
    | 4.2 | 24 | 3330 to 3570 | 30 to 31 |
    | 4.7 | 20 | 5600 to 5750 | 22 to 26 |
    | 8.2 | 24 | 5200 to 5700 | 26 |

    Outbound angle 35° to 65° (steeper on soft turf). Vertical coefficient of restitution 0.20 to 0.45. Every driver impact reversed the spin (left with topspin).
  - Stiffer turf: ball leaves faster, shallower, with more topspin, and runs further. Restitution correlates with TruFirm resilience more than with stiffness. 5-iron on greens: outbound speed 4 to 16 mph. Sand wedge on greens: bounce and roll about −1 to +1.5 yd (it can spin back). Urethane vs Surlyn cover changes wedge results measurably.
  - Previous work cited there found negligible effect of rain on TruFirm readings.
- **Biber, Champneys, Szalai 2023** (over 1000 filmed bounces, artificial and real tee turf) [S]: a rigid bounce with Coulomb friction predicts horizontal velocity and spin with about 19 to 25% error; Penner's rotated-surface extension improves that to about 9 to 16%; a constant effective angle fits slightly better than Penner's speed-and-angle-dependent one. Two bounce regimes (slip throughout vs grip) are clearly visible. Their best purely empirical fit is piecewise-affine and non-physical; not recommended here. Two turfs with similar TruFirm or Clegg readings can still behave differently.

### 8.2 Recommended model: Penner's rotated rigid surface [M for the constants, cross-checked below]

I could not open Penner's papers (AJP 2001 "optimum loft of a driver", Can. J. Phys. 2002 "The run of a golf ball"; the author's site has an expired certificate). The equations below are from memory and agree with the constants embedded in the old Python code, and the restitution polynomial is self-consistent (0.121 at 20 m/s joining the 0.120 constant). **Verify against the paper if it becomes available.**

Work in the vertical plane containing the incident velocity (handle sidespin separately, below). Incident speed `v_i`, angle below horizontal `φ_i`, backspin `ω_i` (positive = backspin, rad/s). Ground normal `n`.

```
v_t = v_i·cos φ_i        (tangential, forward positive)
v_n = v_i·sin φ_i        (into the ground, positive)

θ_c = k_θ · 15.4° · (v_i / 18.6) · (φ_i / 44.4°)          effective surface tilt toward the ball

v_t' = v_t·cos θ_c − v_n·sin θ_c
v_n' = v_t·sin θ_c + v_n·cos θ_c

e = k_e · (0.510 − 0.0375·v_n' + 0.000903·v_n'²)   for v_n' ≤ 20 m/s
e = k_e · 0.120                                     for v_n' > 20 m/s

μ_c = 2·(v_t' + R·ω_i) / (7·(1 + e)·v_n')           friction needed to reach rolling during contact

if μ ≥ μ_c (ball grips and leaves rolling):
    v_t'_out = (5·v_t' − 2·R·ω_i) / 7
    ω_out    = −v_t'_out / R             (negative = topspin)
else (slides throughout):
    v_t'_out = v_t' − μ·v_n'·(1 + e)
    ω_out    = ω_i − 5·μ·v_n'·(1 + e) / (2·R)
v_n'_out = e·v_n'

rotate back:
v_t_out = v_t'_out·cos θ_c − v_n'_out·sin θ_c
v_n_out = v_t'_out·sin θ_c + v_n'_out·cos θ_c       (upward)
```

Penner's values: μ = 0.40 (Haake's greens), `k_θ = k_e = 1`. If `v_t'_out` is negative the ball bounces backward, which is how high-backspin wedge shots check and spin back. Clamp `θ_c` to at most about 45° [A].

Cross-check against R04 [C]: driver impact 28.6 m/s, 36°, 2250 rpm gives θ_c = 19.2°, e = 0.12, μ_c = 0.23 (grips), outbound 10.6 m/s (23.7 mph) at 34.6°, vertical restitution 0.36, topspin 4580 rpm (spin change 6800 rpm). Measured on the firmer fairways: 20 to 24 mph, 35° to 50°, restitution 0.20 to 0.45, spin change 3300 to 5750 rpm. Speed and angle agree with firm turf; spin reversal is over-predicted because real impacts do not all reach rolling. Penner's defaults therefore represent a **medium-firm to firm** surface.

Sidespin and 3D [A]: decompose spin into the component about the horizontal axis perpendicular to the incident plane (the "backspin" above), the component about the ground normal (keep, multiply by 0.5), and the component about the travel direction (apply the same grip/slide rule laterally, which gives a small sideways kick). For a sloped surface, do everything relative to the local normal.

End of bouncing: when the computed rebound normal speed is below 0.3 m/s or the apex of the next hop would be below 5 mm, switch to roll with the tangential velocity [A].

### 8.3 Firmness, moisture and surface parameters [A unless marked]

Published data give the direction and rough size of the firmness effect but no calibrated mapping. Proposed parameterisation, all of it assumption tuned to the R04 ranges:

`firmness` in 0..1 (0 = very soft, 0.5 = normal, 1 = very firm, roughly TruFirm stiffness 2 to 9 MPa):

```
k_θ = 1.45 − 0.9·firmness        (soft 1.45, normal 1.0, firm 0.55)
k_e = 0.75 + 0.5·firmness        (soft 0.75, normal 1.0, firm 1.25)
```

`moisture` in 0..1 (0 = dry, 1 = saturated): `firmness_eff = firmness − 0.3·moisture` clamped to 0..1, and rolling resistance ×(1 + 0.5·moisture). Published support is weak (R04 cites negligible rain effect on TruFirm; moisture of 15 to 50% showed no clean trend). Label it an assumption in the API docs.

| Surface | μ (bounce) | k_e multiplier | k_θ multiplier | Rolling resistance ρ_g | Basis |
|---|---|---|---|---|---|
| Green | 0.40 [S2, Haake via Penner] | 1.0 | 1.0 | from Stimpmeter, section 9 | sourced |
| Fairway | 0.40 | 1.0 | 1.0 | 0.25 (equivalent Stimp about 3 ft) | [A], calibrate to section 12 roll targets |
| Tee | as fairway | | | | [A] |
| First cut / light rough | 0.45 | 0.8 | 1.2 | 0.50 | [A] |
| Rough | 0.50 | 0.6 | 1.5 | 1.0 | [A] |
| Bunker (sand) | 0.60 | 0.15 | 2.0 | 2.5 | [A]; ball essentially plugs or stops within about a metre |
| Cart path / hardpan | 0.30 | 2.5 (cap e at 0.75) | 0.2 | 0.05 | [A] |

The fairway and rough numbers have no measurement behind them. Calibrate the fairway `ρ_g` once so that a tour-average drive on `firmness = 0.5` rolls about 17 yd (section 12), then leave it.

### 8.4 Uncertainty to expose

Total distance must come with a range. Recommended: run the bounce and roll at `firmness ± 0.25` and `ρ_g × {0.7, 1.4}` and report `total_min`, `total_nominal`, `total_max`. For a driver expect roughly ±8 yd on a 17 yd run. State in the README that carry is the reliable number and total is an estimate.

---

## 9. Roll and Stimpmeter

Rolling without slipping on a surface inclined at angle α along the direction of travel (α positive uphill) [S2 for the form, patent quoting putting literature]:

```
dv/dt = −(5/7)·g·(ρ_g·cos α + sin α)
```

On a general slope use the vector form: deceleration `(5/7)·g·ρ_g·cos α` opposite to the velocity plus `(5/7)·g` times the downhill component of gravity; integrate in 2D on the surface (the path curves on side slopes). The ball stops when speed reaches zero and stays stopped if `tan α ≤ ρ_g`; otherwise it keeps rolling downhill. Reported `ρ_g` on greens is 0.065 to 0.196, mean 0.131 [S2]; the retarding force rises slightly at low speed (about 10% over a 14 ft putt), which can be ignored.

**Stimpmeter** [S]: the ball leaves the ramp at 1.83 m/s (6.00 ft/s) and the reading is the roll-out distance in feet on a level green. Then

```
ρ_g = 7·v0² / (10·g·d) = 0.2390 / d_metres = 0.784 / Stimp_feet        [C]
```

Stimp 8 gives 0.098, 10 gives 0.078, 12 gives 0.065, 14 gives 0.056. The published 0.065 to 0.196 range corresponds exactly to Stimp 12 down to 4 ft, which confirms the conversion. USGA guidance: 8 ft slow, 10 medium, 12 fast (US Open 10 / 12 / 14). Sloped measurement correction (Brede): `2·S_up·S_down/(S_up + S_down)`.

Transition from bounce to roll: if the ball still has backspin when hopping ends, apply sliding friction (`μ·g` deceleration, spin torque `5·μ·g/(2R)`) until `v = −ω·R`, then roll [A, standard].

---

## 10. Course inputs summary

`surface` (enum above), `firmness` 0..1, `moisture` 0..1, `stimp_ft` (greens only; overrides the table), `slope` as (grade along target, cross grade) or a unit normal, `landing_elevation_m` (landing zone height minus tee height; uphill positive). Validate: Stimp 3 to 16, firmness and moisture in 0..1, slope below about 30°.

---

## 11. Reference dataset and the fit / held-out split

### 11.1 TrackMan Tour Averages 2023 [S, read from TrackMan's own table images]

Men: 40+ events, 200+ players (mostly PGA Tour). Women: 30+ events, 150+ players. Competition and range data. Columns: ball speed mph, launch angle °, spin rpm, max height yd, land angle °, carry yd. **Split decided before any fitting** (F = fit, H = held out), alternating clubs so both sets span the bag and each tour's wedge end is held out:

PGA 2023

| Club | Ball mph | Launch ° | Spin rpm | Max height yd | Land ° | Carry yd | Set |
|---|---|---|---|---|---|---|---|
| Driver | 171 | 10.4 | 2545 | 35 | 39 | 282 | F |
| 3-wood | 162 | 9.3 | 3663 | 32 | 44 | 249 | H |
| 5-wood | 156 | 9.7 | 4322 | 33 | 48 | 236 | F |
| Hybrid | 149 | 10.2 | 4587 | 31 | 49 | 231 | H |
| 3-iron | 145 | 10.3 | 4404 | 30 | 48 | 218 | F |
| 4-iron | 140 | 10.8 | 4782 | 31 | 49 | 209 | H |
| 5-iron | 135 | 11.9 | 5280 | 33 | 50 | 199 | F |
| 6-iron | 130 | 14.0 | 6204 | 32 | 50 | 188 | H |
| 7-iron | 123 | 16.1 | 7124 | 34 | 51 | 176 | F |
| 8-iron | 118 | 17.8 | 8078 | 33 | 51 | 164 | H |
| 9-iron | 112 | 20.0 | 8793 | 32 | 52 | 152 | F |
| PW | 104 | 23.7 | 9316 | 32 | 52 | 142 | H |

LPGA 2023

| Club | Ball mph | Launch ° | Spin rpm | Max height yd | Land ° | Carry yd | Set |
|---|---|---|---|---|---|---|---|
| Driver | 143 | 12.6 | 2506 | 26 | 36 | 223 | H |
| 3-wood | 135 | 11.6 | 2595 | 25 | 38 | 200 | F |
| 5-wood | 130 | 12.3 | 4320 | 25 | 43 | 189 | H |
| Hybrid | 125 | 13.9 | 4504 | 25 | 45 | 178 | F |
| 4-iron | 118 | 13.9 | 4608 | 25 | 43 | 175 | H |
| 5-iron | 114 | 14.6 | 4966 | 25 | 45 | 166 | F |
| 6-iron | 111 | 16.7 | 5904 | 25 | 46 | 155 | H |
| 7-iron | 106 | 18.5 | 6630 | 26 | 47 | 143 | F |
| 8-iron | 102 | 20.8 | 7413 | 27 | 47 | 133 | H |
| 9-iron | 95 | 23.5 | 7605 | 27 | 48 | 123 | F |
| PW | 88 | 25.2 | 8465 | 27 | 48 | 111 | H |

Fit set: 11 rows. Held out: 12 rows. The carry figures for both tables were cross-checked against a Golf Monthly reprint.

### 11.2 Fully held-out second dataset: earlier TrackMan Tour Averages (circa 2019) [S, rows confirmed from indexed text of TrackMan's PDF]

| Tour | Club | Ball mph | Launch ° | Spin rpm | Max height yd | Land ° | Carry yd |
|---|---|---|---|---|---|---|---|
| PGA | Driver | 167 | 10.9 | 2686 | 32 | 38 | 275 |
| PGA | 3-wood | 158 | 9.2 | 3655 | 30 | 43 | 243 |
| PGA | 7-iron | 120 | 16.3 | 7097 | 32 | 50 | 172 |
| PGA | 8-iron | 115 | 18.1 | 7998 | 31 | 50 | 160 |
| PGA | 9-iron | 109 | 20.4 | 8647 | 30 | 51 | 148 |
| PGA | PW | 102 | 24.2 | 9304 | 29 | 52 | 136 |
| LPGA | Driver | 140 | 13.2 | 2611 | 25 | 37 | 218 |
| LPGA | 3-wood | 132 | 11.2 | 2704 | 23 | 39 | 195 |
| LPGA | 5-iron | 112 | 14.8 | 5081 | 23 | 45 | 161 |

Not independent of 11.1 in the statistical sense (same instrument, similar players), so treat agreement here as a consistency check. Other rows of that table exist (TrackMan support PDF, over 10 MB, could not be fetched) and can be added if someone transcribes them; do not type them from memory.

### 11.3 Simulation cross-checks (independent of TrackMan) [S]

| Launch | Reference | Source |
|---|---|---|
| 180 mph, 10°, 2520 rpm (Overall Distance Standard launch) | lands at 66 mph (29.5 m/s), 36°, 1950 rpm | USGA Indoor Test Range simulation, quoted in R&A R04 |
| 167 mph, 10.9°, 2686 rpm | carry 272 yd, total 291 yd | R&A R07, simulated for a 2019 conforming ball |
| 140 mph, 13.2°, 2611 rpm | carry 223 yd, total 244 yd | R&A R07 |

Use atmosphere 75 °F, 30.0 inHg, 50% RH (USGA standard, density 1.1848) for these [M for the standard conditions].

### 11.4 Caveats that limit achievable accuracy

- These are **averages of launch conditions and averages of carry**. Carry is a nonlinear function of launch, and real shots include spin-axis tilt and mishits, so the carry of the mean launch exceeds the mean carry by perhaps 1 to 3 yd. No correction is possible from the published table.
- The atmosphere is not stated. TrackMan's normalisation default is 77 °F at sea level, but the tour table is described as real competition and range data. Assume 25 °C, sea level, 50% RH, no wind, level ground, and say so. A 10 °C error is about 1.5% in density, about 2 yd on a drive.
- Ball models are unknown and differ by a few yards.
- Max height and land angle are rounded to 1 yd and 1°.

Given these, carry agreement within about ±3% and landing angle within ±2° is the realistic target; claiming better would be over-fitting.

---

## 12. Published environmental and roll effects to validate against

| Effect | Published figure | Source and quality |
|---|---|---|
| Headwind 20 mph, tour driver | 300 yd calm carry becomes 259 | Andrew Rice with TrackMan, via Golf.com [S]; launch conditions not stated |
| Tailwind 20 mph | 300 becomes 333 | same; headwind hurts about twice as much as tailwind helps (TrackMan also states this for a 6-iron) |
| Temperature | about 2 to 2.5 yd of driver carry per 10 °F at 155 mph ball speed (250 yd at 70 °F, 254 at 90 °F, 246 at 50 °F) | same study, two articles |
| Altitude | 2.5 yd per 1000 ft in one article, 4.5 yd per 1000 ft in another, same study | conflicting; treat 1 to 1.8% per 1000 ft as the acceptable band |
| Humidity | "almost no effect" | same; model should give under 1 yd from 10% to 90% RH |
| Drive roll on tour | total minus carry averaged 16.9 yd over 2007 to 2019 (range 13.9 to 22.9 by season; 15.1 for 2014 to 2019), ShotLink | [S] via G. Shackelford's tabulation of PGA Tour data |
| Drive roll, simulation | 19 yd (291 − 272) and 21 yd (244 − 223) | R&A R07 [S] |
| Drive bounce + roll, measured by site | 4 to 31 yd across fairway stiffness 2.2 to 8.2 MPa | R&A R04 [S] |
| Sand wedge on a green | −1 to +1.5 yd | R&A R04 [S] |

Tests should assert direction and rough magnitude (for example headwind loss between 1.5 and 2.5 times the tailwind gain; altitude gain between 1 and 2% per 1000 ft for a driver), not exact values.

---

## 13. Unfitted prior check (what the literature coefficients give)

Done with a throwaway Node script (RK4, 1 ms, 25 °C sea level 50% RH, c = 2.0e-5), **without tuning**, to see whether the recommended starting model is sane. It is not a substitute for the fit the implementer must do, and it is not the deliverable validation.

**Driver against the USGA / R&A simulations (form A, B = 0.18 to 0.30, Lyu lift):**

| Case | Model | Reference |
|---|---|---|
| 180 mph / 10° / 2520: landing angle, speed, spin | 37.3 to 37.7°, 28.6 to 29.0 m/s, 1937 rpm | 36°, 29.5 m/s, 1950 rpm |
| 167 / 10.9 / 2686 carry | 279 to 282 yd | 272 (R&A sim), 275 (TrackMan) |
| 140 / 13.2 / 2611 carry | 227 yd | 223 (R&A sim), 218 (TrackMan) |
| PGA 2023 driver 171 / 10.4 / 2545 carry | 283 yd | 282 |

Driver flight is within about 1 to 3% with no fitting, and landing speed and spin match the USGA simulation closely. That supports the reference table and the spin-decay constant.

**Whole bag, fit rows only, carry error RMS (percent) / mean bias / apex RMS (yd) / landing-angle RMS (°):**

| Variant | PGA fit rows | LPGA fit rows |
|---|---|---|
| Form A, B = 0.18, Lyu lift | 8.2% / +7.2% / 4.2 / 4.0 | 7.7% / +7.1% / 3.2 / 4.8 |
| Form A, B = 0.35 | 6.1% / +2.8% / 3.8 / 3.4 | 5.2% / +2.9% / 3.2 / 4.3 |
| Form A, B = 0.55 | 8.2% / −1.8% / 4.1 / 3.1 | 6.9% / −1.5% / 3.6 / 4.0 |
| CD = (0.156 + 0.019·((Re − 150 000)/80 000)²) + 0.55·S (all of the curve's variation attributed to spin) | 15.9 yd RMS: drivers and woods 6 to 10% long, wedges 15 to 20% short | 12.7 yd RMS, same pattern |
| Lift capped at 0.22 (`CL = 0.22·(1 − exp(−13.9·S))`), B = 0.18 | **2.5%** / 0.0% / **6.4** / **9.7** | (pooled with PGA) |

Readings:

1. No single linear spin slope fits. With form A the woods and long irons fly 5 to 12% too far and too high, the short irons are about right or short, and landing angles are 3 to 5° too shallow throughout. The error is structured, not noise, so the functional form is missing something in the region S 0.12 to 0.30 at Re 100 000 to 190 000 (high-speed, mid-spin: fairway woods and long irons), exactly where no public measurement exists.
2. Capping the lift coefficient drives carry error down to 2.5% but makes apex 5 to 9 yd too low and landing 9 to 13° too shallow. **A carry-only fit therefore selects a wrong model.** Apex and landing angle must be in the objective. This is the reason for the rule in 5.5.
3. The measured shape (higher apex, steeper landing, shorter carry than form A predicts for mid clubs) says: more drag at mid spin ratio and high Reynolds number, with lift kept near the Lyu level. That is what form B (a larger slope above the reference curve that saturates with S) is meant to capture. I have not fitted it.
4. Some of the residual cannot be removed by any coefficient choice (section 11.4).

Honest expectation for the implementer: fit-set carry RMS around 2 to 3% with apex within about 2 yd and landing angle within about 2 to 3° is plausible with form B; if it cannot be reached without more than about four parameters, report the residual instead of adding parameters.

---

## 14. Existing open-source models and licences

| Project | What it uses | Licence | Use |
|---|---|---|---|
| libgolf (C++, gdifiore) | Nathan-style flight, Bearman-fit lift bins, Hill-type saturation, pluggable bounce and roll | **GPL-3.0** | Do not copy code or constants tables; ideas only |
| opengolfcoach (Rust crate) | Lyu quadratic lift to S = 0.25 then linear 0.3625 slope; logistic drag crisis (0.5 to 0.225 around Re 80 000) plus `0.18·(1 − exp(−3S²))`; spin decay `exp(−0.001·v·dt)` (equivalent to c = 2.1e-5); fixed 2 ms step; no bounce or roll | not stated on docs.rs; check the repository before reuse | Formulas are from published papers and may be re-derived from those |
| golfsim (Python, Zenodo preprint CC BY 4.0) | Lyu lift; four-regime drag; cites Smits & Smith | no licence file found | ideas only |
| A. Nathan's trajectory spreadsheet (Illinois) | 3D, lift and drag from the Washington State (Lyu) data, averaged over ball types | none stated; academic | cite as a comparison |
| jcole/golf-shot-simulation, esba1ley/golfball | simple drag/lift or drag-only teaching models | not checked | not needed |
| JaySimG (source of the old Python port) | section 2 | check upstream licence before redistributing a literal port, even test-only |

Everything recommended here is taken from papers, patents (facts and measured data, not code) and reports, and written fresh. Cite the source of each formula in code comments.

---

## 15. Sourced versus assumed, in one place

Sourced: atmosphere formulas; reference (Re, S) coefficient table and the commercial-ball check points; Lyu lift polynomial (second-hand but verified against the table); spin-decay law and constants; Stimpmeter release speed and the derived `ρ_g`; green friction 0.40 (second-hand); all reference launch, carry, landing and roll data; TruFirm ranges and the direction of firmness effects.

From memory, unverified: Penner's bounce equations and constants (15.4°, 18.6 m/s, 44.4°, the restitution polynomial); USGA standard test atmosphere.

Assumed by me: lift above S = 0.28; drag away from the reference curve (the fit parameters); clamping outside Re 69 000 to 230 000; firmness and moisture mappings; every fairway, rough, bunker and path parameter; sidespin handling in the bounce; bounce-to-roll thresholds; wind profile defaults; the uncertainty band recipe.

Not found: lift and drag for S above 0.31 on modern balls; any coefficient data off the roughly 3000 rpm curve other than one point; measured rolling resistance on fairway or rough; a quantitative moisture effect; the full text of Penner 2002, Quintavalla 2002 ("A generally applicable model for the aerodynamic behavior of golf balls", the USGA model, which would be the best single source if obtainable), Smits & Smith 1994 and Tavares 1998.

---

## 16. Sources

Aerodynamics
- Lyu, Kensrud, Smith, Tosaya, "Aerodynamics of Golf Balls in Still Air", Proceedings 2(6):238, 2018. https://www.mdpi.com/2504-3900/2/6/238
- US 7,594,867 B2, "Surface pattern for golf balls", Table 3. https://patents.google.com/patent/US7594867B2/en
- US 6,945,880 B2, "Golf ball with improved flight performance", Tables 11 and 12. https://patents.google.com/patent/US6945880B2/en
- US 7,815,528 B2 (same Re/S grid, weight-normalised). https://patents.google.com/patent/US7815528B2/en
- Smits & Smith 1994 and Bearman & Harvey 1976, as quoted in US 10,118,696 B1 and related patents. https://patents.google.com/patent/US10118696B1/en
- A. Nathan, "The Spin Decay of a Baseball" (reproduces the Smits and Tavares golf data). https://baseball.physics.illinois.edu/spindown-rev1.pdf
- A. Nathan, golf trajectory calculator. https://baseball.physics.illinois.edu/trajectory-calculator-golf.html

Ground
- Johnson, Otto, Richardson, Isaac, "An Investigation into Ball-Turf Impact Characteristics", R&A report R04, 2008. https://assets.randa.org/c42c7bf4-dca7-00ea-4f2e-373223f80f76/2887f275-0659-4812-a1be-30ab00a8472c/R04%20-%20An%20Investigation%20into%20Ball-Turf%20Impact%20Characteristics%20_Master%20Copy_%20_5.pdf
- S. J. Haake, PhD thesis 1989, chapter 3. https://archive.lib.msu.edu/tic/thesdiss/haake1989c.pdf
- Biber, Champneys, Szalai, "Measurements and linearized models for golf ball bounce on a green", Sports Engineering 2023. https://link.springer.com/article/10.1007/s12283-023-00442-4
- Biber et al., "Analysis of point-contact models of the bounce of a hard spinning ball on a compliant frictional surface". https://arxiv.org/pdf/2208.11685
- Penner, "The run of a golf ball", Can. J. Phys. 80:931-940, 2002 (not obtained).
- Stimpmeter. https://en.wikipedia.org/wiki/Stimpmeter
- Green rolling resistance range, quoted in US 8,282,499. https://patents.justia.com/patent/8282499

Reference data
- TrackMan, "Introducing updated Tour Averages" (2023 tables as images). https://www.trackman.com/blog/introducing-updated-tour-averages
- TrackMan support PDFs of the earlier averages. https://support.trackmangolf.com/hc/en-us/article_attachments/7349802113051 and https://support.trackmangolf.com/hc/en-us/article_attachments/7349801987483
- Golf Monthly reprints. https://www.golfmonthly.com/tour/how-far-pga-tour-players-hit-every-club-in-the-bag and https://golfmonthly.com/features/the-game/how-far-lpga-tour-players-hit-every-club-in-the-bag
- R&A report R07, "Analysis of Trackman data gathered at World Long Drive events", 2019. https://assets.randa.org/c42c7bf4-dca7-00ea-4f2e-373223f80f76/550ab9f6-5dd3-45b0-b58c-7563d4256c04/R07%20-%20Analysis%20of%20Trackman%20data%20gathered%20at%20World%20Long%20Drive.pdf
- Weather effects (A. Rice with TrackMan). https://golf.com/instruction/weather-conditions-effect-golf-ball/ and https://golf.com/instruction/heat-altitude-affect-golf-ball-distance/
- TrackMan normalisation defaults. https://www.trackman.com/blog/golf/normalization-feature-explained
- PGA Tour carry vs total by season. https://www.geoffshackelford.com/homepage/2020/8/24/all-carry-and-no-roll-idea-that-agronomy-fuels-distance-isnt-backed-by-numbers

Atmosphere
- Density of air (humid-air formula, Tetens, ISA). https://en.wikipedia.org/wiki/Density_of_air
- NWS pressure definitions. https://www.weather.gov/bou/pressure_definitions
- MetPy altimeter to station pressure. https://unidata.github.io/MetPy/latest/api/generated/metpy.calc.altimeter_to_station_pressure.html
- Log wind profile and roughness lengths. https://en.wikipedia.org/wiki/Log_wind_profile
- Sutherland viscosity, US Standard Atmosphere 1976 form. https://www.pdas.com/programs/atmos76.f90

Open-source models
- https://github.com/gdifiore/libgolf (GPL-3.0)
- https://docs.rs/crate/opengolfcoach/0.3.0/source/src/trajectory.rs
- https://github.com/avrybrdly93/golfsim and https://zenodo.org/records/17499904

---

## Implementation notes (added after implementation, 2026-12-16)

The crate in this directory implements the recommendation above. Deviations and findings, details in `VALIDATION.md`:

- **Fitted aerodynamics.** Forms A and B were fitted as specified. A third form C (form B with `B_lo` fixed at its 0.18 prior, lift saturation onset `S0` free as the one optional lift-shape parameter; still 4 parameters) had the lowest fit-set objective, but only after adding a constraint that the lift curve stays within 0.02 of the measured CL of the 5.2 table (unconstrained, `S0` ran to its bound and overshot the table by 0.035). Built-in values: `b_lo = 0.18`, `b_hi = 1.4647`, `s_sat = 0.05864`, `CL_max = 0.3735`, `S0 = 0.1606`. Fit-set carry RMS 2.6%, held-out 3.6%; apex RMS about 2 yd; landing angle RMS 4.2 / 3.2 deg, consistently too shallow. Held-out numbers for A and B were seen before form C and the anchor constraint were added, which I state in VALIDATION.md.
- **Section 13 reproduced.** The unfitted prior gives exactly the section 13 figures (PGA fit rows 8.2% / +7.2% / 4.2 yd / 4.0 deg).
- **Lyu vs table.** The largest gap between `1.99 S - 3.25 S^2` and the 5.2 table is 0.014 (S = 0.17), slightly above the "within 0.01" stated in 5.3.
- **Ground calibration.** Calibrating the fairway `rho_g` to a 17 yd driver roll at firmness 0.5 is impossible with the 8.3 mapping: with Penner's constants the hops alone take the ball about 22 yd past landing. `rho_g = 0.25` was kept and the firmness at which Penner's constants apply was calibrated instead (0.99 on non-green surfaces, consistent with 8.2's remark that they describe firm turf); greens keep 0.5.
- **Altimeter formula.** At h = 0 the NWS/MetPy formula gives station = A + 0.3 hPa (the sensor-height offset), not A; round trips are exact.
- **Spin axis.** Built perpendicular to the launch velocity (rotation about the launch direction) rather than about the horizontal x axis; identical at zero tilt.
- **Density sensitivity.** Using the reference curve as a function of Re makes altitude and temperature effects small (about 0.6 to 0.8% carry per 1000 ft; 1.8 yd from 50 to 90 degF), below the band suggested in section 12.
- **Uncertainty band.** When a Stimpmeter reading is given the rolling-resistance multipliers are +-10% instead of x{0.7, 1.4}.
- **Build note.** In this deep workspace path the MSVC linker fails (LNK1104, path length); build with a short `CARGO_TARGET_DIR`.
- **Low-spin revision (after a FlightScope comparison).** A 167 mph / 10.9 deg / 1800 rpm drive (S = 0.054) carried 252 yd here vs 280 yd in FlightScope's model, unflagged. Cause: the Lyu quadratic falls almost linearly to zero below the lowest measured table point (S = 0.085). No modern-ball CL/CD at S of about 0.03 to 0.06 was found. Below 0.085 lift is now `CL(0.085) (S/0.085)^0.4` (shape from Smits & Smith and Bearman & Harvey [S2]); new flag `SpinRatioBelowRange` for S < 0.074 (lowest launch S in the reference rows). Result 259.8 yd; fit and held-out errors unchanged; Penner firmness recalibrated to 0.96. Details in VALIDATION.md section 11.
- **User low-spin calibration (default on).** At the user's request, below S = 0.085 lift is held at CL(0.085), the most lift that stays monotonic in S. The source is the user's playing experience, not a measurement. The 1800 rpm drive goes to 266.0 yd (280 yd was not reachable without non-monotonic lift or sub-static drag). It can be switched off (`user_low_spin_calibration = false`). VALIDATION.md section 12.
