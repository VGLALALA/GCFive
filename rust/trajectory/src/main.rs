//! `golf-traj` command-line interface. Run `golf-traj help`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use golf_trajectory::course::Surface;
use golf_trajectory::export::{metrics_json, waypoints_csv, waypoints_json};
use golf_trajectory::fit::{self, Form};
use golf_trajectory::plot::render_html;
use golf_trajectory::reference::{self, Set};
use golf_trajectory::shot::{simulate, ShotInput, ShotResult, SimOptions, Spacing};
use golf_trajectory::spec::{pressure_to_pa, ShotSpec};
use golf_trajectory::units::{f_to_c, UnitSystem, FOOT, MPH, YARD};
use golf_trajectory::{AeroParams, Atmosphere, Launch, Pressure, Wind, WindProfile};
use serde_json::{Map, Value};

const HELP: &str = r#"golf-traj: golf ball flight, bounce and roll

USAGE
  golf-traj shot  [--input shot.json ...] [shot flags] [output flags]
  golf-traj batch --in shots.csv --out results.csv [batch flags]
  golf-traj fit                 fit drag/lift parameters on the fit rows (prints tables)
  golf-traj validate            reference vs predicted with the built-in parameters
  golf-traj calibrate-roll      calibrate the fairway rolling resistance (driver ~17 yd roll)
  golf-traj help

SHOT FLAGS (each is also a key in the JSON file; flags override the file)
  --units imperial|metric   input units (default imperial: mph, degF, ft, inHg)
  --ball-speed N  --vla DEG  --hla DEG (right +)
  --total-spin RPM --spin-axis DEG (right + = curves right)  |  --backspin RPM --sidespin RPM (right +)
  --temperature T  --humidity-pct H  --altitude A
  --pressure P [--pressure-unit inhg|psi|hpa|mb|kpa|pa] [--pressure-kind station|sea_level]
      (no pressure: ISA pressure from altitude)
  --wind-speed W  --wind-from-deg D (0 = headwind, 90 = from the right, 180 = tailwind)
  --wind-profile log|uniform  --wind-z0-m 0.03  --wind-ref-height-m 10
  --surface green|fairway|tee|light_rough|rough|bunker|cart_path  --firmness 0..1  --moisture 0..1
  --stimp-ft S  --slope-along-deg D  --slope-cross-deg D (rises to the right +)  --landing-elevation E
  --ball-mass-g  --ball-diameter-mm  --moi-g-cm2  --drag-multiplier  --lift-multiplier  --label TEXT
  --user-low-spin-calibration true|false   (default true: lift held at its S = 0.085 value below
      S = 0.085, chosen by the user, no measured basis; false = evidence-based power law)
  An input file may hold one shot object, an array of shots, or {"shots": [...]}; several shots
  are overlaid in one graph.

OUTPUT FLAGS
  --out-dir DIR (default ./trajectory_out)  --out-units imperial|metric (default = --units)
  --dt SECONDS (waypoint spacing, default 0.01) | --ds DIST (spacing in yd/m of path)
  --title TEXT  --no-ground (flight only)
  Writes metrics.json, waypoints.json, waypoints.csv (one set per shot, suffixed _N when several)
  and graph.html.

BATCH
  CSV columns (header names matched loosely, else this order):
    ball mph, VLA, HLA, spin rpm, spin axis deg, wind mph, wind dir deg, pressure psi,
    temperature F, humidity %
  --units imperial|metric (output units; input columns are imperial as listed unless the header
    names inHg/hPa or C)  --pressure-kind station|sea_level (default station)
  --altitude-ft A (only used to reduce a sea-level pressure)  --wind-profile log|uniform (default log)
  --wind-dir-toward (wind dir column is the direction the wind blows TOWARD; default FROM)
  --surface, --firmness, --moisture, --stimp-ft as above.
  --user-low-spin-calibration true|false as above.
"#;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("shot") => cmd_shot(&args[1..]),
        Some("batch") => cmd_batch(&args[1..]),
        Some("fit") => cmd_fit(),
        Some("validate") => cmd_validate(),
        Some("calibrate-roll") => cmd_calibrate_roll(),
        Some("help") | Some("--help") | Some("-h") | None => {
            print!("{HELP}");
            Ok(())
        }
        Some(other) => Err(format!("unknown command `{other}`; try `golf-traj help`")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

const BOOL_FLAGS: [&str; 3] = ["no-ground", "wind-dir-toward", "no-uncertainty"];

/// Parse `--key value` pairs; repeated keys are kept in order.
fn parse_flags(args: &[String]) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let key = a
            .strip_prefix("--")
            .ok_or_else(|| format!("expected a --flag, got `{a}`"))?;
        if BOOL_FLAGS.contains(&key) {
            out.push((key.to_string(), "true".to_string()));
            i += 1;
            continue;
        }
        let v = args
            .get(i + 1)
            .ok_or_else(|| format!("flag --{key} needs a value"))?;
        out.push((key.to_string(), v.clone()));
        i += 2;
    }
    Ok(out)
}

const OUTPUT_KEYS: [&str; 8] = [
    "input",
    "out-dir",
    "out-units",
    "dt",
    "ds",
    "title",
    "no-ground",
    "no-uncertainty",
];

fn json_value(s: &str) -> Value {
    match s {
        "true" => return Value::Bool(true),
        "false" => return Value::Bool(false),
        _ => {}
    }
    match s.parse::<f64>() {
        Ok(v) => serde_json::json!(v),
        Err(_) => Value::String(s.to_string()),
    }
}

fn load_specs(path: &Path) -> Result<Vec<Map<String, Value>>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    let v: Value =
        serde_json::from_str(&text).map_err(|e| format!("parsing {}: {e}", path.display()))?;
    let list = match v {
        Value::Array(a) => a,
        Value::Object(mut o) if o.contains_key("shots") => match o.remove("shots") {
            Some(Value::Array(a)) => a,
            _ => return Err("`shots` must be an array".into()),
        },
        Value::Object(o) => vec![Value::Object(o)],
        _ => return Err("input file must hold a shot object or an array of shots".into()),
    };
    list.into_iter()
        .map(|x| match x {
            Value::Object(o) => Ok(o),
            _ => Err("each shot must be a JSON object".to_string()),
        })
        .collect()
}

fn units_of(s: &str) -> Result<UnitSystem, String> {
    match s {
        "imperial" => Ok(UnitSystem::Imperial),
        "metric" => Ok(UnitSystem::Metric),
        o => Err(format!("unknown units `{o}` (imperial or metric)")),
    }
}

fn cmd_shot(args: &[String]) -> Result<(), String> {
    let flags = parse_flags(args)?;
    let get = |k: &str| {
        flags
            .iter()
            .rev()
            .find(|(a, _)| a == k)
            .map(|(_, v)| v.as_str())
    };
    let mut bases: Vec<Map<String, Value>> = Vec::new();
    for (k, v) in &flags {
        if k == "input" {
            bases.extend(load_specs(Path::new(v))?);
        }
    }
    if bases.is_empty() {
        bases.push(Map::new());
    }
    let mut overrides = Map::new();
    for (k, v) in &flags {
        if OUTPUT_KEYS.contains(&k.as_str()) {
            continue;
        }
        let key = k.replace('-', "_");
        let val = if key == "units" || key == "label" {
            Value::String(v.clone())
        } else {
            json_value(v)
        };
        overrides.insert(key, val);
    }
    let mut inputs: Vec<(String, ShotInput, UnitSystem)> = Vec::new();
    for (i, mut b) in bases.into_iter().enumerate() {
        for (k, v) in &overrides {
            b.insert(k.clone(), v.clone());
        }
        let spec: ShotSpec =
            serde_json::from_value(Value::Object(b)).map_err(|e| format!("shot {}: {e}", i + 1))?;
        let label = spec
            .label
            .clone()
            .unwrap_or_else(|| format!("shot {}", i + 1));
        let input = spec.to_input().map_err(|e| format!("{label}: {e}"))?;
        inputs.push((label, input, spec.units.unwrap_or_default()));
    }
    let out_units = match get("out-units") {
        Some(s) => units_of(s)?,
        None => inputs[0].2,
    };
    let spacing = match (get("dt"), get("ds")) {
        (Some(_), Some(_)) => return Err("give --dt or --ds, not both".into()),
        (_, Some(ds)) => {
            let d: f64 = ds.parse().map_err(|_| "bad --ds")?;
            Spacing::Distance {
                ds_m: if out_units == UnitSystem::Imperial {
                    d * YARD
                } else {
                    d
                },
            }
        }
        (Some(dt), None) => Spacing::Time {
            dt_s: dt.parse().map_err(|_| "bad --dt")?,
        },
        (None, None) => Spacing::Time { dt_s: 0.01 },
    };
    let out_dir = PathBuf::from(get("out-dir").unwrap_or("trajectory_out"));
    fs::create_dir_all(&out_dir).map_err(|e| format!("creating {}: {e}", out_dir.display()))?;
    let mut results: Vec<(String, ShotResult)> = Vec::new();
    for (label, mut input, _) in inputs {
        input.options.spacing = spacing;
        if get("no-ground").is_some() {
            input.options.ground = false;
            input.options.uncertainty = false;
        }
        if get("no-uncertainty").is_some() {
            input.options.uncertainty = false;
        }
        let res = simulate(&input).map_err(|e| format!("{label}: {e}"))?;
        results.push((label, res));
    }
    let many = results.len() > 1;
    for (i, (label, res)) in results.iter().enumerate() {
        let suffix = if many {
            format!("_{}", i + 1)
        } else {
            String::new()
        };
        let mut m = metrics_json(res, out_units);
        if let Value::Object(o) = &mut m {
            o.insert("label".into(), Value::String(label.clone()));
            o.insert("units".into(), serde_json::json!(out_units));
        }
        write(
            &out_dir.join(format!("metrics{suffix}.json")),
            &serde_json::to_string_pretty(&m).unwrap(),
        )?;
        let wp = serde_json::json!({"label": label, "units": out_units, "frame": "downrange, lateral right positive, height above tee", "waypoints": waypoints_json(&res.waypoints, out_units)});
        write(
            &out_dir.join(format!("waypoints{suffix}.json")),
            &serde_json::to_string_pretty(&wp).unwrap(),
        )?;
        write(
            &out_dir.join(format!("waypoints{suffix}.csv")),
            &waypoints_csv(&res.waypoints, out_units),
        )?;
        println!("{label}:");
        println!("{}", serde_json::to_string_pretty(&m).unwrap());
    }
    let refs: Vec<(String, &ShotResult)> = results.iter().map(|(l, r)| (l.clone(), r)).collect();
    let html = render_html(
        get("title").unwrap_or("Golf shot trajectory"),
        &refs,
        out_units,
    );
    write(&out_dir.join("graph.html"), &html)?;
    println!("wrote {}", out_dir.display());
    Ok(())
}

fn write(p: &Path, s: &str) -> Result<(), String> {
    fs::write(p, s).map_err(|e| format!("writing {}: {e}", p.display()))
}

// ---------------------------------------------------------------- batch

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Col {
    Ball,
    Vla,
    Hla,
    Spin,
    Axis,
    WindSpeed,
    WindDir,
    Pressure,
    Temp,
    Humidity,
}

const ORDER: [Col; 10] = [
    Col::Ball,
    Col::Vla,
    Col::Hla,
    Col::Spin,
    Col::Axis,
    Col::WindSpeed,
    Col::WindDir,
    Col::Pressure,
    Col::Temp,
    Col::Humidity,
];

fn classify(h: &str) -> Option<Col> {
    let s: String = h
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    Some(if s.contains("wind") && s.contains("dir") {
        Col::WindDir
    } else if s.contains("wind") {
        Col::WindSpeed
    } else if s.contains("axis") {
        Col::Axis
    } else if s.contains("spin") {
        Col::Spin
    } else if s.contains("hla") || s.contains("horizontal") || s.contains("direction") {
        // Before VLA: "Horizontal Launch Angle" also contains "launchangle".
        Col::Hla
    } else if s.contains("vla") || s.contains("launchangle") || s.contains("vertical") {
        Col::Vla
    } else if s.contains("ball") || s.contains("speed") {
        Col::Ball
    } else if s.contains("press") {
        Col::Pressure
    } else if s.contains("temp") {
        Col::Temp
    } else if s.contains("humid") || s == "rh" {
        Col::Humidity
    } else {
        return None;
    })
}

/// Format with one decimal, never printing "-0.0".
fn f1(x: f64) -> String {
    let s = format!("{x:.1}");
    if s == "-0.0" {
        "0.0".into()
    } else {
        s
    }
}

fn split_csv(line: &str) -> Vec<String> {
    line.split(',')
        .map(|s| s.trim().trim_matches('"').to_string())
        .collect()
}

fn cmd_batch(args: &[String]) -> Result<(), String> {
    let flags = parse_flags(args)?;
    let get = |k: &str| {
        flags
            .iter()
            .rev()
            .find(|(a, _)| a == k)
            .map(|(_, v)| v.as_str())
    };
    let inp = get("in").ok_or("batch needs --in FILE.csv")?;
    let outp = get("out").ok_or("batch needs --out FILE.csv")?;
    let units = units_of(get("units").unwrap_or("imperial"))?;
    let kind = get("pressure-kind").unwrap_or("station");
    if kind != "station" && kind != "sea_level" {
        return Err(format!("--pressure-kind `{kind}` (station or sea_level)"));
    }
    let altitude_m = match get("altitude-ft") {
        Some(a) => a.parse::<f64>().map_err(|_| "bad --altitude-ft")? * FOOT,
        None => 0.0,
    };
    let profile = match get("wind-profile").unwrap_or("log") {
        "log" => WindProfile::default(),
        "uniform" => WindProfile::Uniform,
        o => return Err(format!("--wind-profile `{o}`")),
    };
    let toward = get("wind-dir-toward").is_some();
    let user_low_spin = match get("user-low-spin-calibration").unwrap_or("true") {
        "true" => true,
        "false" => false,
        o => return Err(format!("--user-low-spin-calibration `{o}` (true or false)")),
    };
    let mut course = golf_trajectory::Course::default();
    if let Some(s) = get("surface") {
        course.surface = Surface::parse(s).ok_or(format!("unknown surface `{s}`"))?;
    }
    for (k, slot) in [
        ("firmness", &mut course.firmness),
        ("moisture", &mut course.moisture),
    ] {
        if let Some(v) = get(k) {
            *slot = v.parse().map_err(|_| format!("bad --{k}"))?;
        }
    }
    if let Some(v) = get("stimp-ft") {
        course.stimp_ft = Some(v.parse().map_err(|_| "bad --stimp-ft")?);
    }

    let text = fs::read_to_string(inp).map_err(|e| format!("reading {inp}: {e}"))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty()).peekable();
    let first = lines.peek().map(|l| split_csv(l)).unwrap_or_default();
    let has_header = first.iter().any(|f| f.parse::<f64>().is_err());
    let mut pressure_unit = "psi".to_string();
    let mut temp_c = false;
    let cols: Vec<Option<Col>> = if has_header {
        let h = first.clone();
        lines.next();
        for name in &h {
            let l = name.to_ascii_lowercase();
            if classify(name) == Some(Col::Pressure) {
                if l.contains("inhg") {
                    pressure_unit = "inhg".into();
                } else if l.contains("hpa") || l.contains("mb") {
                    pressure_unit = "hpa".into();
                }
            }
            if classify(name) == Some(Col::Temp)
                && (l.ends_with(" c")
                    || l.contains("(c)")
                    || l.contains("degc")
                    || l.contains("celsius"))
            {
                temp_c = true;
            }
        }
        h.iter().map(|n| classify(n)).collect()
    } else {
        ORDER.iter().map(|c| Some(*c)).collect()
    };
    for need in [Col::Ball, Col::Vla, Col::Spin] {
        if !cols.contains(&Some(need)) {
            return Err(format!("CSV has no {need:?} column"));
        }
    }
    let dl = units.dist_label();
    let hl = units.height_label();
    let sl = units.speed_label().replace('/', "");
    let mut out = format!(
        "row,carry_{dl},roll_{dl},total_{dl},lateral_{dl},lateral_total_{dl},flight_time_s,apex_{hl},landing_angle_deg,landing_speed_{sl},total_min_{dl},total_max_{dl},flags,error\n"
    );
    for (i, line) in lines.enumerate() {
        let f = split_csv(line);
        let mut v: BTreeMap<u8, f64> = BTreeMap::new();
        let mut err = String::new();
        for (c, s) in cols.iter().zip(&f) {
            if let Some(c) = c {
                if s.is_empty() {
                    continue;
                }
                match s.parse::<f64>() {
                    Ok(x) => {
                        v.insert(*c as u8, x);
                    }
                    Err(_) => err = format!("bad number `{s}`"),
                }
            }
        }
        let g = |c: Col| v.get(&(c as u8)).copied();
        let row = i + 1;
        if err.is_empty() {
            match batch_input(
                &g,
                &pressure_unit,
                temp_c,
                kind,
                altitude_m,
                profile,
                toward,
                course,
                user_low_spin,
            ) {
                Ok(input) => match simulate(&input) {
                    Ok(r) => {
                        let m = &r.metrics;
                        let flags: Vec<String> =
                            r.flags.iter().map(|x| format!("{:?}", x.kind)).collect();
                        out.push_str(&format!(
                            "{row},{},{},{},{},{},{:.2},{:.1},{:.1},{:.1},{:.1},{:.1},{},\n",
                            f1(units.dist(m.carry_m)),
                            f1(units.dist(m.roll_m)),
                            f1(units.dist(m.total_m)),
                            f1(units.dist(m.carry_lateral_m)),
                            f1(units.dist(m.total_lateral_m)),
                            m.hang_time_s,
                            units.height(m.apex_m),
                            m.landing_angle_deg,
                            units.speed(m.landing_speed_mps),
                            units.dist(m.total_min_m),
                            units.dist(m.total_max_m),
                            flags.join(";")
                        ));
                        continue;
                    }
                    Err(e) => err = e.to_string(),
                },
                Err(e) => err = e,
            }
        }
        out.push_str(&format!(
            "{row},,,,,,,,,,,,,\"{}\"\n",
            err.replace('"', "'")
        ));
    }
    write(Path::new(outp), &out)?;
    println!("wrote {outp}");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn batch_input(
    g: &dyn Fn(Col) -> Option<f64>,
    pressure_unit: &str,
    temp_c: bool,
    kind: &str,
    altitude_m: f64,
    profile: WindProfile,
    toward: bool,
    course: golf_trajectory::Course,
    user_low_spin: bool,
) -> Result<ShotInput, String> {
    let ball = g(Col::Ball).ok_or("missing ball speed")?;
    let vla = g(Col::Vla).ok_or("missing VLA")?;
    let spin = g(Col::Spin).ok_or("missing spin")?;
    let mut atm = Atmosphere {
        altitude_m,
        ..Atmosphere::default()
    };
    if let Some(t) = g(Col::Temp) {
        atm.temperature_c = if temp_c { t } else { f_to_c(t) };
    }
    if let Some(h) = g(Col::Humidity) {
        atm.relative_humidity = h / 100.0;
    }
    if let Some(p) = g(Col::Pressure) {
        let pa = pressure_to_pa(p, pressure_unit).map_err(|e| e.to_string())?;
        atm.pressure = Some(if kind == "station" {
            Pressure::Station(pa)
        } else {
            Pressure::SeaLevel(pa)
        });
    }
    let dir = g(Col::WindDir).unwrap_or(0.0);
    atm.wind = Wind {
        speed_mps: g(Col::WindSpeed).unwrap_or(0.0) * MPH,
        from_deg: if toward { dir + 180.0 } else { dir },
        profile,
    };
    if atm.wind.from_deg > 360.0 {
        atm.wind.from_deg -= 360.0;
    }
    let mut input = ShotInput::new(Launch::new(
        ball * MPH,
        vla,
        g(Col::Hla).unwrap_or(0.0),
        spin,
        g(Col::Axis).unwrap_or(0.0),
    ));
    input.atmosphere = atm;
    input.course = course;
    input.aero.user_low_spin_calibration = user_low_spin;
    input.options.waypoints = false;
    Ok(input)
}

// ---------------------------------------------------------------- fit / validate

fn print_summaries(aero: AeroParams) {
    let (table, sums) = fit::validation_table(aero);
    println!("{table}");
    println!(
        "| Set | n | Carry RMS % | Carry bias % | Carry max abs % | Apex RMS yd | Land RMS deg |"
    );
    println!("|---|---|---|---|---|---|---|");
    for (s, m) in sums {
        println!(
            "| {:?} | {} | {:.2} | {:+.2} | {:.2} | {:.2} | {:.2} |",
            s,
            m.n,
            m.carry_rms_pct,
            m.carry_bias_pct,
            m.carry_max_abs_pct,
            m.apex_rms_yd,
            m.land_rms_deg
        );
    }
    println!();
    println!("| Set | Tour | n | Carry RMS % | Carry bias % | Apex RMS yd | Land RMS deg |");
    println!("|---|---|---|---|---|---|---|");
    for set in [Set::Fit, Set::HeldOut, Set::HeldOut2019] {
        for (t, m) in fit::per_tour_summary(aero, set) {
            println!(
                "| {:?} | {} | {} | {:.2} | {:+.2} | {:.2} | {:.2} |",
                set, t, m.n, m.carry_rms_pct, m.carry_bias_pct, m.apex_rms_yd, m.land_rms_deg
            );
        }
    }
}

fn cmd_fit() -> Result<(), String> {
    let mut results = Vec::new();
    for form in [Form::A, Form::B, Form::C] {
        let r = fit::fit(form);
        println!(
            "## Form {:?}: objective {:.6} (fit rows only)",
            form, r.objective
        );
        println!("params: {:?}", r.params);
        println!(
            "x: {:?}  at bound: {:?}  lift anchor gap: {:.4}",
            r.x, r.at_bound, r.lift_anchor_gap
        );
        results.push(r);
    }
    let best = results
        .iter()
        .min_by(|a, b| a.objective.total_cmp(&b.objective))
        .expect("two fits");
    println!("\nSelected on the fit objective: form {:?}\n", best.form);
    print_summaries(best.params);
    for r in &results {
        if r.form != best.form {
            println!("\n## Not selected: form {:?}\n", r.form);
            print_summaries(r.params);
        }
    }
    let unfitted = AeroParams {
        drag: golf_trajectory::DragModel::Linear { b: 0.18 },
        cl_max: 0.34,
        lift_s0: golf_trajectory::aero::S0_LIFT,
        low_spin_lift_exponent: 0.0,
        user_low_spin_calibration: false,
        ..AeroParams::default()
    };
    println!("\n## Unfitted prior (form A, B = 0.18, CL_max 0.34)\n");
    print_summaries(unfitted);
    Ok(())
}

fn run_quick(launch: Launch, atm: Atmosphere, opts: SimOptions) -> ShotResult {
    let mut i = ShotInput::new(launch);
    i.atmosphere = atm;
    i.options = opts;
    simulate(&i).expect("valid")
}

fn cmd_validate() -> Result<(), String> {
    let aero = AeroParams::default();
    println!("Built-in parameters: {aero:?}\n");
    print_summaries(aero);

    println!("\n## Simulation cross-checks (USGA standard atmosphere 75 F, 30.00 inHg, 50% RH)\n");
    println!("| Case | Carry ref | Carry pred | Total ref | Total pred [min to max] | Land speed ref mph | pred | Land angle ref | pred | Land spin ref | pred |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    for c in reference::SIM_CHECKS.iter() {
        let r = run_quick(
            Launch::new(c.ball_mph * MPH, c.launch_deg, 0.0, c.spin_rpm, 0.0),
            Atmosphere::usga_standard(),
            SimOptions {
                waypoints: false,
                ..SimOptions::default()
            },
        );
        let m = &r.metrics;
        let o = |v: Option<f64>| v.map(|x| format!("{x:.0}")).unwrap_or("-".into());
        println!(
            "| {} | {} | {:.1} | {} | {:.1} [{:.1} to {:.1}] | {} | {:.1} | {} | {:.1} | {} | {:.0} |",
            c.name,
            o(c.carry_yd),
            m.carry_m / YARD,
            o(c.total_yd),
            m.total_m / YARD,
            m.total_min_m / YARD,
            m.total_max_m / YARD,
            o(c.land_speed_mph),
            m.landing_speed_mps / MPH,
            o(c.land_deg),
            m.landing_angle_deg,
            o(c.land_spin_rpm),
            m.landing_spin_rpm
        );
    }

    println!("\n## Integrator convergence (PGA 2023 driver, carry yd)\n");
    let drv = Launch::new(171.0 * MPH, 10.4, 0.0, 2545.0, 0.0);
    println!("| Method | Carry yd | Apex yd | Hang s | Landing deg |");
    println!("|---|---|---|---|---|");
    let mut cases: Vec<(String, SimOptions)> = Vec::new();
    for rtol in [1e-6, 1e-9, 1e-12] {
        cases.push((
            format!("DP45 rtol {rtol:e}"),
            SimOptions {
                rtol,
                ..SimOptions::flight_only()
            },
        ));
    }
    for dt in [0.01, 0.001, 0.0001] {
        cases.push((
            format!("RK4 dt {dt}"),
            SimOptions {
                fixed_rk4_dt_s: Some(dt),
                ..SimOptions::flight_only()
            },
        ));
    }
    for (name, o) in cases {
        let r = run_quick(drv, Atmosphere::default(), o);
        println!(
            "| {name} | {:.6} | {:.6} | {:.6} | {:.6} |",
            r.metrics.carry_m / YARD,
            r.metrics.apex_m / YARD,
            r.metrics.hang_time_s,
            r.metrics.landing_angle_deg
        );
    }

    println!("\n## Environmental effects (PGA 2023 driver unless noted, carry yd)\n");
    let base = run_quick(drv, Atmosphere::default(), SimOptions::flight_only())
        .metrics
        .carry_m
        / YARD;
    let with_wind = |mph: f64, from: f64, profile: WindProfile| {
        let atm = Atmosphere {
            wind: Wind {
                speed_mps: mph * MPH,
                from_deg: from,
                profile,
            },
            ..Atmosphere::default()
        };
        run_quick(drv, atm, SimOptions::flight_only())
            .metrics
            .carry_m
            / YARD
    };
    println!("| Case | Carry yd | Change yd |");
    println!("|---|---|---|");
    println!("| calm 25 C sea level 50% RH | {base:.1} | |");
    for (name, profile) in [
        ("log profile, 10 m ref", WindProfile::default()),
        ("uniform", WindProfile::Uniform),
    ] {
        let h = with_wind(20.0, 0.0, profile);
        let t = with_wind(20.0, 180.0, profile);
        println!("| 20 mph headwind ({name}) | {h:.1} | {:+.1} |", h - base);
        println!("| 20 mph tailwind ({name}) | {t:.1} | {:+.1} |", t - base);
        println!(
            "| head loss / tail gain ({name}) | {:.2} | |",
            (base - h) / (t - base)
        );
    }
    let t155 = Launch::new(155.0 * MPH, 11.0, 0.0, 2700.0, 0.0);
    for tf in [50.0, 70.0, 90.0] {
        let atm = Atmosphere {
            temperature_c: f_to_c(tf),
            ..Atmosphere::default()
        };
        let c = run_quick(t155, atm, SimOptions::flight_only())
            .metrics
            .carry_m
            / YARD;
        println!("| 155 mph / 11 deg / 2700 rpm at {tf} F | {c:.1} | |");
    }
    for ft in [0.0, 1000.0, 5000.0] {
        let atm = Atmosphere {
            altitude_m: ft * FOOT,
            ..Atmosphere::default()
        };
        let c = run_quick(drv, atm, SimOptions::flight_only())
            .metrics
            .carry_m
            / YARD;
        println!(
            "| altitude {ft} ft (ISA pressure, 25 C) | {c:.1} | {:+.1} ({:+.2}% per 1000 ft) |",
            c - base,
            if ft > 0.0 {
                100.0 * (c / base - 1.0) / (ft / 1000.0)
            } else {
                0.0
            }
        );
    }
    for rh in [0.1, 0.9] {
        let atm = Atmosphere {
            relative_humidity: rh,
            ..Atmosphere::default()
        };
        let c = run_quick(drv, atm, SimOptions::flight_only())
            .metrics
            .carry_m
            / YARD;
        println!("| RH {:.0}% | {c:.1} | {:+.2} |", rh * 100.0, c - base);
    }

    println!("\n## Bounce and roll (25 C sea level, level ground)\n");
    println!(
        "| Shot | Surface | Firmness | Carry yd | Total yd [min to max] | Roll yd | Bounces |"
    );
    println!("|---|---|---|---|---|---|---|");
    let pw = Launch::new(104.0 * MPH, 23.7, 0.0, 9316.0, 0.0);
    for (name, l, surf, firm) in [
        ("PGA driver", drv, Surface::Fairway, 0.25),
        ("PGA driver", drv, Surface::Fairway, 0.5),
        ("PGA driver", drv, Surface::Fairway, 0.75),
        ("PGA driver", drv, Surface::Rough, 0.5),
        (
            "LPGA driver 143/12.6/2506",
            Launch::new(143.0 * MPH, 12.6, 0.0, 2506.0, 0.0),
            Surface::Fairway,
            0.5,
        ),
        (
            "PGA 7-iron",
            Launch::new(123.0 * MPH, 16.1, 0.0, 7124.0, 0.0),
            Surface::Green,
            0.5,
        ),
        ("PGA PW", pw, Surface::Green, 0.5),
        ("PGA PW", pw, Surface::Green, 0.9),
    ] {
        let mut i = ShotInput::new(l);
        i.course.surface = surf;
        i.course.firmness = firm;
        i.options.waypoints = false;
        let r = simulate(&i).expect("valid");
        let m = &r.metrics;
        println!(
            "| {name} | {surf:?} | {firm} | {:.1} | {:.1} [{:.1} to {:.1}] | {:+.1} | {} |",
            m.carry_m / YARD,
            m.total_m / YARD,
            m.total_min_m / YARD,
            m.total_max_m / YARD,
            m.roll_m / YARD,
            m.bounce_count
        );
    }
    Ok(())
}

fn cmd_calibrate_roll() -> Result<(), String> {
    // Bisection on the firmness at which Penner's constants apply, so that the PGA 2023 driver
    // (a fit row) on a firmness-0.5 fairway with rho_g = 0.25 rolls 17 yd (ShotLink average).
    let drv = Launch::new(171.0 * MPH, 10.4, 0.0, 2545.0, 0.0);
    let roll_for = |pf: f64| {
        let mut i = ShotInput::new(drv);
        i.course.penner_firmness = Some(pf);
        i.options.waypoints = false;
        i.options.uncertainty = false;
        simulate(&i)
            .map(|r| r.metrics.roll_m / YARD)
            .map_err(|e| e.to_string())
    };
    let (mut lo, mut hi) = (0.5, 2.0);
    let (rlo, rhi) = (roll_for(lo)?, roll_for(hi)?);
    println!("roll with penner_firmness {lo}: {rlo:.2} yd, {hi}: {rhi:.2} yd");
    if !(rlo..=rhi).contains(&17.0) && !(rhi..=rlo).contains(&17.0) {
        println!("17 yd is not bracketed");
        return Ok(());
    }
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if (roll_for(mid)? > 17.0) == (rlo > 17.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let pf = 0.5 * (lo + hi);
    println!(
        "penner_firmness = {pf:.4} gives roll {:.2} yd",
        roll_for(pf)?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_angle_headers() {
        assert_eq!(classify("VLA"), Some(Col::Vla));
        assert_eq!(classify("Launch Angle"), Some(Col::Vla));
        assert_eq!(classify("Vertical Launch Angle"), Some(Col::Vla));
        assert_eq!(classify("HLA"), Some(Col::Hla));
        assert_eq!(classify("Launch Direction"), Some(Col::Hla));
        assert_eq!(classify("Horizontal Launch Angle"), Some(Col::Hla));
    }
}
