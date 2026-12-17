//! JSON and CSV export with explicit units in every field name.

use serde_json::{json, Value};

use crate::shot::{Phase, ShotResult, Waypoint};
use crate::units::UnitSystem;

fn phase_str(p: Phase) -> &'static str {
    match p {
        Phase::Flight => "flight",
        Phase::Bounce => "bounce",
        Phase::Roll => "roll",
        Phase::Rest => "rest",
    }
}

fn r(x: f64, d: i32) -> f64 {
    let m = 10f64.powi(d);
    (x * m).round() / m + 0.0 // + 0.0 turns -0.0 into 0.0
}

/// Metrics as JSON in the chosen unit system (distances yd / m, heights ft / m, speeds mph / m/s).
pub fn metrics_json(res: &ShotResult, u: UnitSystem) -> Value {
    let m = &res.metrics;
    let (dl, hl, sl) = (u.dist_label(), u.height_label(), u.speed_label());
    let mut o = serde_json::Map::new();
    let mut put = |k: String, v: Value| {
        o.insert(k, v);
    };
    put(format!("carry_{dl}"), json!(r(u.dist(m.carry_m), 2)));
    put(
        format!("carry_downrange_{dl}"),
        json!(r(u.dist(m.carry_downrange_m), 2)),
    );
    put(
        format!("carry_lateral_right_{dl}"),
        json!(r(u.dist(m.carry_lateral_m), 2)),
    );
    put(format!("total_{dl}"), json!(r(u.dist(m.total_m), 2)));
    put(
        format!("total_min_{dl}"),
        json!(r(u.dist(m.total_min_m), 2)),
    );
    put(
        format!("total_max_{dl}"),
        json!(r(u.dist(m.total_max_m), 2)),
    );
    put(
        format!("total_downrange_{dl}"),
        json!(r(u.dist(m.total_downrange_m), 2)),
    );
    put(
        format!("total_lateral_right_{dl}"),
        json!(r(u.dist(m.total_lateral_m), 2)),
    );
    put(format!("roll_{dl}"), json!(r(u.dist(m.roll_m), 2)));
    put(format!("apex_{hl}"), json!(r(u.height(m.apex_m), 2)));
    put(format!("apex_{dl}"), json!(r(u.dist(m.apex_m), 2)));
    put("apex_time_s".into(), json!(r(m.apex_time_s, 3)));
    put("hang_time_s".into(), json!(r(m.hang_time_s, 3)));
    put("landing_angle_deg".into(), json!(r(m.landing_angle_deg, 2)));
    put(
        format!("landing_speed_{}", sl.replace('/', "")),
        json!(r(u.speed(m.landing_speed_mps), 2)),
    );
    put("landing_spin_rpm".into(), json!(r(m.landing_spin_rpm, 0)));
    put(format!("curve_right_{dl}"), json!(r(u.dist(m.curve_m), 2)));
    put("bounce_count".into(), json!(m.bounce_count));
    put("rest_time_s".into(), json!(r(m.rest_time_s, 3)));
    put("still_rolling_at_limit".into(), json!(m.still_rolling));
    put(
        "air_density_kg_m3".into(),
        json!(r(res.air.density_kg_m3, 4)),
    );
    put(
        "station_pressure_hpa".into(),
        json!(r(res.air.station_pressure_pa / 100.0, 2)),
    );
    put(
        "flags".into(),
        json!(res.flags.iter().map(|f| json!({"kind": f.kind, "message": f.message, "first_time_s": r(f.first_time_s, 3), "extreme_value": f.extreme_value})).collect::<Vec<_>>()),
    );
    Value::Object(o)
}

fn wp_fields(w: &Waypoint, u: UnitSystem) -> [f64; 11] {
    [
        w.t_s,
        u.dist(w.downrange_m),
        u.dist(w.lateral_right_m),
        u.height(w.height_m),
        u.speed(w.vx_mps),
        u.speed(w.v_right_mps),
        u.speed(w.vz_mps),
        u.speed(w.speed_mps),
        w.spin_rpm,
        w.spin_right_rpm,
        w.spin_z_rpm,
    ]
}

fn wp_names(u: UnitSystem) -> [String; 11] {
    let (dl, hl, sl) = (
        u.dist_label(),
        u.height_label(),
        u.speed_label().replace('/', ""),
    );
    [
        "t_s".into(),
        format!("downrange_{dl}"),
        format!("lateral_right_{dl}"),
        format!("height_{hl}"),
        format!("vx_{sl}"),
        format!("v_right_{sl}"),
        format!("vz_{sl}"),
        format!("speed_{sl}"),
        "spin_rpm".into(),
        "spin_axis_right_rpm".into(),
        "spin_axis_up_rpm".into(),
    ]
}

pub fn waypoints_csv(wps: &[Waypoint], u: UnitSystem) -> String {
    let names = wp_names(u);
    let mut s = format!("{},phase,event\n", names.join(","));
    for w in wps {
        let f = wp_fields(w, u);
        let vals: Vec<String> = f.iter().map(|v| format!("{v:.4}")).collect();
        s.push_str(&format!(
            "{},{},{}\n",
            vals.join(","),
            phase_str(w.phase),
            w.event
        ));
    }
    s
}

pub fn waypoints_json(wps: &[Waypoint], u: UnitSystem) -> Value {
    let names = wp_names(u);
    Value::Array(
        wps.iter()
            .map(|w| {
                let mut o = serde_json::Map::new();
                for (n, v) in names.iter().zip(wp_fields(w, u)) {
                    o.insert(n.clone(), json!(r(v, 4)));
                }
                o.insert("phase".into(), json!(phase_str(w.phase)));
                o.insert("event".into(), json!(w.event));
                Value::Object(o)
            })
            .collect(),
    )
}
