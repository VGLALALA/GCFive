//! Shot input, simulation and playback. All motion comes from `golf_trajectory`.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use bevy::prelude::*;
use golf_trajectory::course::Surface;
use golf_trajectory::shot::{simulate, ShotInput, ShotResult, Spacing};
use golf_trajectory::spec::ShotSpec;
use golf_trajectory::units::{f_to_c, MPH};
use golf_trajectory::{Launch, Spin};

use crate::layout::Layout;

/// What the operator edits. Speeds mph, angles deg, spin rpm, temperature degF, altitude ft.
#[derive(Debug, Clone, PartialEq)]
pub struct Form {
    pub label: String,
    pub ball_speed: f64,
    pub vla: f64,
    pub hla: f64,
    pub total_spin: f64,
    pub axis: f64,
    pub temperature: f64,
    pub humidity: f64,
    pub altitude: f64,
    pub wind: f64,
    pub wind_from: f64,
    pub firmness: f64,
    pub moisture: f64,
    /// Pick turf, green or sand from the landing spot.
    pub auto_surface: bool,
}

impl Default for Form {
    fn default() -> Self {
        Self {
            label: "Driver".into(),
            ball_speed: 167.0,
            vla: 10.9,
            hla: 0.0,
            total_spin: 2686.0,
            axis: 0.0,
            temperature: 77.0,
            humidity: 50.0,
            altitude: 0.0,
            wind: 0.0,
            wind_from: 0.0,
            firmness: 0.5,
            moisture: 0.0,
            auto_surface: true,
        }
    }
}

impl Form {
    pub fn to_input(&self) -> ShotInput {
        let mut input = ShotInput::new(Launch {
            ball_speed_mps: self.ball_speed * MPH,
            vla_deg: self.vla,
            hla_deg: self.hla,
            spin: Spin::TotalAxis {
                total_rpm: self.total_spin,
                axis_deg: self.axis,
            },
        });
        input.atmosphere.temperature_c = f_to_c(self.temperature);
        input.atmosphere.relative_humidity = self.humidity / 100.0;
        input.atmosphere.altitude_m = self.altitude * 0.3048;
        input.atmosphere.wind.speed_mps = self.wind * MPH;
        input.atmosphere.wind.from_deg = self.wind_from;
        input.course.firmness = self.firmness;
        input.course.moisture = self.moisture;
        input
    }

    /// Copy launch and conditions from a simulation input. Settings the form does not show
    /// (pressure, slopes, special balls) stay in the input itself.
    fn read(&mut self, label: String, input: &ShotInput) {
        let (total, axis) = input.launch.spin.total_axis();
        let a = &input.atmosphere;
        *self = Self {
            label,
            ball_speed: input.launch.ball_speed_mps / MPH,
            vla: input.launch.vla_deg,
            hla: input.launch.hla_deg,
            total_spin: total,
            axis,
            temperature: a.temperature_c * 1.8 + 32.0,
            humidity: a.relative_humidity * 100.0,
            altitude: a.altitude_m / 0.3048,
            wind: a.wind.speed_mps / MPH,
            wind_from: a.wind.from_deg,
            firmness: input.course.firmness,
            moisture: input.course.moisture,
            auto_surface: self.auto_surface,
        };
    }
}

/// A shot read from a file.
#[derive(Debug, Clone)]
pub struct Queued {
    pub label: String,
    pub input: ShotInput,
}

pub struct Flown {
    pub label: String,
    pub surface: Surface,
    pub result: ShotResult,
    pub color: Color,
    /// Ball attitude at each waypoint, from integrating the spin.
    pub attitude: Vec<Quat>,
}

/// World position of a waypoint: x right, y up, z towards the golfer.
pub fn place(w: &golf_trajectory::Waypoint) -> Vec3 {
    Vec3::new(
        w.lateral_right_m as f32,
        w.height_m as f32,
        -w.downrange_m as f32,
    )
}

impl Flown {
    pub fn end(&self) -> f32 {
        self.result.waypoints.last().map_or(0.0, |w| w.t_s as f32)
    }

    /// Index of the last waypoint at or before `t`, and the fraction towards the next one.
    pub fn locate(&self, t: f32) -> (usize, f32) {
        let w = &self.result.waypoints;
        let t = f64::from(t);
        let i = w.partition_point(|p| p.t_s <= t).saturating_sub(1);
        match w.get(i + 1) {
            Some(n) if n.t_s > w[i].t_s => {
                let f = ((t - w[i].t_s) / (n.t_s - w[i].t_s)).clamp(0.0, 1.0);
                (i, f as f32)
            }
            _ => (i, 0.0),
        }
    }

    pub fn position(&self, t: f32) -> Vec3 {
        let (i, f) = self.locate(t);
        let w = &self.result.waypoints;
        let a = place(&w[i]);
        w.get(i + 1).map_or(a, |n| a.lerp(place(n), f))
    }

    pub fn attitude(&self, t: f32) -> Quat {
        let (i, f) = self.locate(t);
        let w = &self.result.waypoints;
        let dt = w.get(i + 1).map_or(0.0, |n| (n.t_s - w[i].t_s) as f32) * f;
        Quat::from_scaled_axis(spin(&w[i]) * dt) * self.attitude[i]
    }
}

/// Spin vector in world axes, rad/s.
fn spin(w: &golf_trajectory::Waypoint) -> Vec3 {
    let k = std::f32::consts::TAU / 60.0;
    Vec3::new(
        w.spin_right_rpm as f32,
        w.spin_z_rpm as f32,
        -w.spin_x_rpm as f32,
    ) * k
}

/// Simulate a shot. With `auto_surface`, the flight decides where it lands and the bounce and
/// roll then use that surface.
pub fn fly(
    label: &str,
    input: &ShotInput,
    auto_surface: bool,
    layout: &Layout,
) -> Result<Flown, String> {
    let mut input = *input;
    input.options.spacing = Spacing::Time { dt_s: 0.005 };
    let mut result = simulate(&input).map_err(|e| e.to_string())?;
    if auto_surface {
        let m = &result.metrics;
        let s = layout.surface_at(m.carry_downrange_m as f32, m.carry_lateral_m as f32);
        if s != input.course.surface {
            input.course.surface = s;
            result = simulate(&input).map_err(|e| e.to_string())?;
        }
    }
    let mut q = Quat::from_euler(EulerRot::XYZ, 0.4, 0.7, 0.2);
    let mut attitude = Vec::with_capacity(result.waypoints.len());
    let mut last: Option<&golf_trajectory::Waypoint> = None;
    for w in &result.waypoints {
        if let Some(p) = last {
            q = (Quat::from_scaled_axis(spin(p) * (w.t_s - p.t_s) as f32) * q).normalize();
        }
        attitude.push(q);
        last = Some(w);
    }
    Ok(Flown {
        label: label.to_string(),
        surface: input.course.surface,
        result,
        color: Color::WHITE,
        attitude,
    })
}

#[derive(Resource)]
pub struct Range {
    pub layout: Layout,
    pub form: Form,
    pub presets: Vec<Queued>,
    /// Shots from a file, played one after another with the N key.
    pub queue: Vec<Queued>,
    pub next: usize,
    /// Input last loaded from a file or preset together with the form it produced. While the
    /// form is unchanged that exact input is flown, including fields the form does not show.
    loaded: Option<(Form, ShotInput)>,
    pub shots: Vec<Flown>,
    pub t: f32,
    pub speed: f32,
    pub paused: bool,
    pub error: Option<String>,
    pub watch: Option<(PathBuf, Option<SystemTime>)>,
}

impl Range {
    pub fn new() -> Self {
        let bag = include_str!("../../trajectory/example_input/pga_bag.json");
        let presets = parse_json(bag).expect("bundled club list is valid");
        Self {
            layout: Layout::default(),
            form: Form::default(),
            presets,
            queue: Vec::new(),
            next: 0,
            loaded: None,
            shots: Vec::new(),
            t: 0.0,
            speed: 1.0,
            paused: false,
            error: None,
            watch: None,
        }
    }

    pub fn load(&mut self, q: &Queued) {
        self.form.read(q.label.clone(), &q.input);
        self.loaded = Some((self.form.clone(), q.input));
    }

    pub fn hit(&mut self) {
        let same = |f: &Form| {
            Form {
                auto_surface: self.form.auto_surface,
                ..f.clone()
            } == self.form
        };
        let input = match &self.loaded {
            Some((form, input)) if same(form) => *input,
            _ => self.form.to_input(),
        };
        match fly(
            &self.form.label,
            &input,
            self.form.auto_surface,
            &self.layout,
        ) {
            Ok(mut f) => {
                const HUES: [f32; 8] = [18.0, 200.0, 50.0, 320.0, 130.0, 260.0, 0.0, 170.0];
                f.color = Color::hsl(HUES[self.shots.len() % HUES.len()], 0.95, 0.55);
                self.shots.push(f);
                self.t = 0.0;
                self.paused = false;
                self.error = None;
            }
            Err(e) => self.error = Some(e),
        }
    }

    pub fn hit_next(&mut self) {
        if let Some(q) = self.queue.get(self.next).cloned() {
            self.next = (self.next + 1) % self.queue.len();
            self.load(&q);
            self.hit();
        }
    }

    pub fn current(&self) -> Option<&Flown> {
        self.shots.last()
    }
}

/// Read shots from JSON (one shot, a list, or `{"shots": [...]}`) or from the CSV layout of
/// `golf-traj batch`.
pub fn read_file(path: &Path) -> Result<Vec<Queued>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let csv = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("csv"));
    let shots = if csv {
        parse_csv(&text)
    } else {
        parse_json(&text)
    };
    let shots = shots.map_err(|e| format!("{}: {e}", path.display()))?;
    if shots.is_empty() {
        return Err(format!("{}: no shots", path.display()));
    }
    Ok(shots)
}

fn parse_json(text: &str) -> Result<Vec<Queued>, String> {
    let mut v: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    if let Some(list) = v.get_mut("shots") {
        v = list.take();
    }
    let list = match v {
        serde_json::Value::Array(a) => a,
        one => vec![one],
    };
    list.into_iter()
        .enumerate()
        .map(|(i, v)| {
            let at = |e: String| format!("shot {}: {e}", i + 1);
            let spec: ShotSpec = serde_json::from_value(v).map_err(|e| at(e.to_string()))?;
            let input = spec.to_input().map_err(|e| at(e.to_string()))?;
            let label = spec.label.unwrap_or_else(|| format!("Shot {}", i + 1));
            Ok(Queued { label, input })
        })
        .collect()
}

/// Columns: ball mph, VLA, HLA, spin rpm, spin axis deg, then optionally wind mph, wind from
/// deg, pressure psi, temperature F, humidity %. A first line of headings is skipped.
fn parse_csv(text: &str) -> Result<Vec<Queued>, String> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let cells: Vec<&str> = line.split(',').map(str::trim).collect();
        if line.trim().is_empty() || (n == 0 && cells[0].parse::<f64>().is_err()) {
            continue;
        }
        let num = |i: usize| -> Result<Option<f64>, String> {
            match cells.get(i) {
                None | Some(&"") => Ok(None),
                Some(s) => s
                    .parse()
                    .map(Some)
                    .map_err(|_| format!("line {}: `{s}` is not a number", n + 1)),
            }
        };
        let spec = ShotSpec {
            ball_speed: num(0)?,
            vla: num(1)?,
            hla: num(2)?,
            total_spin: num(3)?,
            spin_axis: num(4)?,
            wind_speed: num(5)?,
            wind_from_deg: num(6)?,
            pressure: num(7)?,
            pressure_unit: num(7)?.map(|_| "psi".into()),
            temperature: num(8)?,
            humidity_pct: num(9)?,
            ..default()
        };
        let input = spec
            .to_input()
            .map_err(|e| format!("line {}: {e}", n + 1))?;
        out.push(Queued {
            label: format!("Shot {}", out.len() + 1),
            input,
        });
    }
    Ok(out)
}

pub fn advance(time: Res<Time>, mut range: ResMut<Range>) {
    if range.paused {
        return;
    }
    if let Some(end) = range.current().map(Flown::end) {
        let t = range.t + time.delta_secs() * range.speed;
        range.t = t.min(end);
    }
}

/// With `--watch`, play the last shot of the file every time the file changes.
pub fn watch(time: Res<Time>, mut wait: Local<f32>, mut range: ResMut<Range>) {
    *wait -= time.delta_secs();
    if *wait > 0.0 {
        return;
    }
    *wait = 0.25;
    let Some((path, seen)) = range.watch.clone() else {
        return;
    };
    let stamp = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
    if stamp.is_none() || stamp == seen {
        return;
    }
    match read_file(&path) {
        Ok(shots) => {
            range.watch = Some((path, stamp));
            if let Some(q) = shots.last() {
                range.load(q);
                range.hit();
            }
        }
        // The file may be half written; keep the old stamp and try again.
        Err(e) => range.error = Some(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_numbers_as_the_library() {
        let range = Range::new();
        let q = &range.presets[0];
        let direct = simulate(&q.input).unwrap().metrics;
        let shown = fly("", &q.input, false, &range.layout).unwrap();
        assert!((direct.carry_m - shown.result.metrics.carry_m).abs() < 1e-6);
        assert!((direct.total_m - shown.result.metrics.total_m).abs() < 1e-6);
        let last = shown.position(shown.end());
        assert!((f64::from(-last.z) - direct.total_downrange_m).abs() < 0.05);
    }

    #[test]
    fn ball_turns_by_its_spin() {
        let range = Range::new();
        let f = fly("", &range.presets[0].input, false, &range.layout).unwrap();
        let t = 0.001;
        let turned = (f.attitude(t) * f.attitude(0.0).inverse()).to_scaled_axis();
        let expect = 2686.0 / 60.0 * std::f32::consts::TAU * t;
        assert!((turned.length() - expect).abs() < 0.01 * expect);
        // Backspin: the top of the ball moves back towards the golfer (+z).
        assert!(turned.cross(Vec3::Y).z > 0.0);
    }

    #[test]
    fn landing_spot_sets_the_surface() {
        let range = Range::new();
        let mut form = Form {
            // Carries about 150 yd, the distance of the third target.
            ball_speed: 111.0,
            vla: 22.0,
            total_spin: 9304.0,
            ..default()
        };
        // Sweep the aim until the ball lands on the green.
        let hit = (-100..100).find_map(|k| {
            form.hla = f64::from(k) * 0.1;
            let f = fly("", &form.to_input(), true, &range.layout).unwrap();
            (f.surface == Surface::Green).then_some(f)
        });
        assert!(hit.is_some());
    }

    #[test]
    fn reads_both_file_kinds() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../trajectory/example_input");
        assert_eq!(read_file(&dir.join("pga_bag.json")).unwrap().len(), 6);
        let csv = std::fs::read_to_string(dir.join("batch_shots.csv")).unwrap();
        // Its last row is deliberately impossible (250 mph).
        assert!(parse_csv(&csv).is_err());
        let good: Vec<&str> = csv.lines().take(9).collect();
        assert_eq!(parse_csv(&good.join("\n")).unwrap().len(), 8);
        assert!(parse_json(r#"{"ballspeed": 150}"#).is_err());
    }
}
