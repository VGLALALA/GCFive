# golf-trajectory

Golf ball flight, bounce and roll for the launch monitor's Rust rewrite. Library crate
`golf_trajectory` plus the CLI `golf-traj`. Built from `RESEARCH.md`; validation is in
`VALIDATION.md`. Dependencies: `serde`, `serde_json` only. MIT.

**Carry is the reliable number.** Carry, apex, hang time and landing angle come from the fitted
flight model (about +-3 to 4% carry per club against TrackMan tour averages). Total and roll depend
on assumed ground parameters, are reported with a min to max band, and should be treated as
estimates (+-50% on run).

## Build

```
cd rust/trajectory
cargo build --release          # binary: target/release/golf-traj(.exe)
cargo test
```

On Windows, if linking fails with `LNK1104` the path is too long; set a short target directory,
e.g. `set CARGO_TARGET_DIR=C:\tmp\tgt`.

## CLI

Single shot from flags (imperial is the default input and output unit system):

```
golf-traj shot --ball-speed 171 --vla 10.4 --hla 0 --total-spin 2545 --spin-axis 0 \
  --temperature 77 --humidity-pct 50 --pressure 29.92 --pressure-kind station \
  --wind-speed 10 --wind-from-deg 0 --surface fairway --firmness 0.5 --out-dir out
```

From a JSON file (one shot, an array, or `{"shots": [...]}`; several shots are overlaid in one graph):

```
golf-traj shot --input example_input/driver_conditions.json --out-dir example_output/driver_conditions
```

Writes `metrics.json`, `waypoints.json`, `waypoints.csv` (suffixed `_N` for several shots) and
`graph.html` (self-contained, offline: side view and top view, carry point, bounces, roll and rest
marked, hover tooltips). Options: `--out-units imperial|metric`, `--dt 0.01` (waypoint spacing, s) or
`--ds 1` (spacing along the path, yd or m), `--no-ground`, `--title`. Run `golf-traj help` for all flags.

Batch (for comparison with FlightScope Trajectory Optimizer):

```
golf-traj batch --in example_input/batch_shots.csv --out example_output/batch_results.csv
```

Input columns, matched loosely by header name (or in this order if there is no header):
`ball mph, VLA, HLA, spin rpm, spin axis deg, wind mph, wind dir deg, pressure psi, temperature F, humidity %`.
Output per row: `carry, roll, total, lateral (at landing), lateral_total (at rest), flight_time_s,
apex (ft), landing_angle_deg, landing_speed, total_min, total_max, flags, error`, in yd/ft/mph
(`--units metric` for m/m/s). Options: `--pressure-kind station|sea_level` (default station),
`--altitude-ft` (only needed to reduce a sea-level pressure), `--wind-profile log|uniform`
(default log), `--wind-dir-toward` (if the wind column is the direction the wind blows toward),
`--surface`, `--firmness`, `--moisture`, `--stimp-ft`. A row with invalid input gets an error message
and no numbers; the other rows still run.

Check FlightScope's wind direction and height conventions before comparing: this crate's default is
the log profile with the wind speed taken at 10 m and the direction it blows **from**
(0 = headwind). Use `--wind-profile uniform` if the other tool applies the same wind at all heights.

Other commands: `golf-traj validate` (reference tables), `golf-traj fit` (refit the aerodynamic
parameters on the fit rows), `golf-traj calibrate-roll` (the one ground calibration).

## Library

```rust
use golf_trajectory::{simulate, Launch, ShotInput, units::MPH};
let mut input = ShotInput::new(Launch::new(171.0 * MPH, 10.4, 0.0, 2545.0, 0.0));
input.atmosphere.temperature_c = 15.0;
let r = simulate(&input)?;           // Err(InputError) for invalid input
println!("{} m carry, flags {:?}", r.metrics.carry_m, r.flags);
```

`ShotInput` = `Launch` + `Atmosphere` + `Ball` + `Course` + `AeroParams` + `SimOptions`; all are
serde-serialisable. The library is SI throughout; `spec::ShotSpec` is the unit-tagged input used by
the CLI.

## Conventions

- Internal frame: x downrange along the target line, y to the golfer's **left**, z up (right-handed).
  **All public outputs report lateral values right positive** (`lateral_right = -y`).
- VLA: degrees above horizontal. HLA: degrees from the target line, **right positive**.
- Spin axis tilt: degrees, **positive = tilted right = curves right** (fade/slice for a right-hander;
  TrackMan/GCQuad convention). Sidespin: rpm, positive = curves right.
  `backspin = total cos(axis)`, `sidespin = total sin(axis)`. Backspin must be >= 0.
- The spin axis is perpendicular to the launch velocity (no gyro spin). RESEARCH.md rotates about the
  horizontal x axis instead; the two differ only by a small gyro component when both tilt and VLA
  are non-zero.
- Wind: speed at the reference height (10 m), direction it blows **from**: 0 = headwind, 90 = from the
  golfer's right (pushes the ball left), 180 = tailwind, 270 = from the left. Horizontal only.
- Pressure: `Station` (actual pressure at the site, what the physics needs) or `SeaLevel`
  (altimeter setting / QNH, reduced to station pressure with the NWS formula and the site altitude).
  A true mean-sea-level reading treated as QNH adds under about 0.5% density error. With no pressure,
  the ISA pressure for the altitude is used. Units on the CLI: inHg (imperial default), hPa (metric
  default), or `--pressure-unit psi|kpa|pa|mb`.
- Slopes: `slope_along_deg` positive = ground rises downrange; `slope_cross_deg` positive = ground
  rises to the golfer's right. `landing_elevation` = ground height at the landing point minus tee
  height (uphill positive). The ground is a plane through the first-contact point; first contact is
  where the descending ball reaches the landing elevation.
- Metrics: carry = horizontal straight-line distance tee to first contact (downrange and lateral also
  given); total = same to rest; roll = total - carry (negative if the ball spins back); apex = height
  above the launch point; hang time = flight only (to first contact); landing angle = below
  horizontal, positive; curve = lateral at landing minus `downrange * tan(HLA)` (includes wind drift).
- Waypoints: time-stamped position, velocity and spin with phase `flight`, `bounce`, `roll`, `rest`;
  events `launch`, `apex`, `landing`, `bounce`, `roll_start`, `rest` are always included exactly.
  Waypoint units follow the output unit system (yd / ft / mph or m / m / m/s).

## Measured launch data and temperature

Ball speed, launch angles and spin are measured post-impact values. Temperature changes ball speed
through ball and club stiffness at impact, and that effect is already inside a measured speed. The
model therefore applies temperature **only** through air density and viscosity, never to ball
speed. There is no "cold ball" correction (no sourced coefficient was available).

## Model (summary)

- Flight: 3D point mass, drag along -u and Magnus lift along w x u, u = air-relative velocity with a
  log-law wind profile. CD and CL are functions of Reynolds number and spin ratio, anchored on the
  measured 8-point (Re, S) table of US 7,594,867. Lift: Lyu et al. quadratic between S = 0.085 (lowest measured
  modern-ball point) and s0, saturating above; below 0.085 a power-law continuation `CL ~ S^0.4`
  (shape from Smits & Smith and Bearman & Harvey, level from the measured table).
  The low-spin region is not anchored by any modern measurement (VALIDATION.md section 11).
- **User low-spin calibration (on by default; source: the user's playing experience, not a
  measurement).** Below S = 0.085 lift is held at its S = 0.085 value (the most lift that stays
  monotonic in S) instead of the power law. It affects only shots whose spin ratio drops below 0.085,
  in practice low-spin drives (at 167 mph, below about 2840 rpm). Example: 167 mph / 10.9 deg /
  1800 rpm carries 266.0 yd with it and 259.8 yd without. Turn it off with
  `--user-low-spin-calibration false` (shot and batch), `"user_low_spin_calibration": false` in shot
  JSON, or `AeroParams::user_low_spin_calibration = false`. See VALIDATION.md section 12. Drag: table value plus a spin slope away from the table curve (0.18 below, saturating
  1.46 x 0.059 tanh above). Four parameters fitted jointly to carry, apex and landing angle on the 11
  fit rows (see VALIDATION.md). Spin decays as `dw/dt = -2.0e-5 (rho/1.18) |u| w / R`.
- Atmosphere: humid-air density (Tetens), Sutherland viscosity, ISA pressure from altitude, NWS
  altimeter-to-station conversion. Density is constant over the flight (height change < 40 m).
- Integration: Dormand-Prince RK5(4), rtol 1e-9, max step 0.05 s; apex and ground contact are found
  by root-finding on a re-integrated step (error about 5e-5 yd in carry).
- Bounce: Penner's rotated-rigid-surface model with grip/slide friction; sidespin handled laterally.
  Roll: sliding until rolling, then constant rolling resistance `(5/7) g rho_g cos(a)` plus the slope
  component of gravity, on the inclined plane.

## Supported range and flags

Results carry warnings (not errors) when the flight leaves the measured range: Re below 60 000
(drag crisis, CD likely underestimated), Re above 230 000 (clamped), spin ratio above 0.31
(extrapolated lift and drag; every iron and wedge triggers this), spin ratio below 0.074 (the lowest
launch spin ratio in the reference data, e.g. a 167 mph drive below about 2500 rpm or any drive into a
headwind with low spin: carry uncertain by roughly +-15 yd for a tour-speed driver), spin ratio below 0.05 at
Re < 100 000 (reverse Magnus risk). Inputs outside the validated ranges (for example ball speed
above 105 m/s, humidity outside 0..100%, Stimp outside 3..16 ft, slope above 30 deg, mph passed where
m/s is expected) are rejected with an `InputError`.

## Assumptions (not sourced)

- Lift above s0 and drag away from the measured curve (the fitted forms); CD floor 0.10; clamping
  outside Re 69 000..230 000.
- Atmosphere of the TrackMan tour tables (25 degC, sea level, 50% RH, calm) used for the fit; it is
  also the default atmosphere.
- Penner's bounce equations and constants are from memory in RESEARCH.md and unverified.
- Firmness mapping (`k_theta = 1 - 0.9 (f - f_P)`, `k_e = 1 + 0.5 (f - f_P)`), moisture mapping,
  all fairway/rough/bunker/cart-path parameters, the bounce-to-roll threshold (rebound below 0.31 m/s),
  lateral bounce handling, the wind-profile defaults (z0 = 0.03 m, 10 m reference), and the
  uncertainty band recipe (firmness +-0.25; rolling resistance x0.7..1.4, or +-10% when a Stimpmeter
  reading is given).
- Calibrated once: the firmness at which Penner's constants apply on non-green surfaces,
  f_P = 0.96, so that a tour driver rolls 17 yd on a firmness-0.5 fairway. Greens keep f_P = 0.5.
- No ball-model presets: public data support only about +-3% drag and +-8% lift between balls
  (`drag_multiplier`, `lift_multiplier`).

Course wind is messier than any profile (trees, terrain, gusts).

## Files

- `src/`: `aero` (coefficients, flags), `atmosphere`, `ball`, `launch`, `course`, `ode`
  (integrator, events), `flight`, `ground` (bounce, roll), `shot` (whole shot, metrics, waypoints),
  `spec` (unit-tagged input), `export` (JSON/CSV), `plot` (HTML/SVG), `reference` (datasets and split),
  `fit` (fitting and validation tables), `main.rs` (CLI).
- `tests/physics.rs`: physics and convention tests. `tests/legacy_baseline.rs`: test-only port of the
  old Python model and the old-vs-new comparison.
- `example_input/`, `example_output/`: a 5-condition driver overlay, a 7-iron to a sloped downhill
  green, and batch input/output (imperial and metric).
