//! Self-contained offline HTML/SVG graphs: side view and top view, several shots overlaid.

use std::fmt::Write;

use crate::shot::{Phase, ShotResult};
use crate::units::UnitSystem;

/// Okabe-Ito colour-blind-safe categorical palette.
const COLORS: [&str; 7] = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000",
];

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn nice_step(range: f64, target_ticks: f64) -> f64 {
    let raw = (range / target_ticks).max(1e-9);
    let mag = 10f64.powf(raw.log10().floor());
    let n = raw / mag;
    let m = if n < 1.5 {
        1.0
    } else if n < 3.5 {
        2.0
    } else if n < 7.5 {
        5.0
    } else {
        10.0
    };
    m * mag
}

struct Axes {
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    left: f64,
    top: f64,
    w: f64,
    h: f64,
    /// true: larger y is drawn lower on the page (top view, right = down).
    y_down: bool,
}

impl Axes {
    fn px(&self, x: f64) -> f64 {
        self.left + (x - self.x0) / (self.x1 - self.x0) * self.w
    }
    fn py(&self, y: f64) -> f64 {
        let f = (y - self.y0) / (self.y1 - self.y0);
        if self.y_down {
            self.top + f * self.h
        } else {
            self.top + (1.0 - f) * self.h
        }
    }
}

fn frame(svg: &mut String, ax: &Axes, xlabel: &str, ylabel: &str) {
    let _ = write!(
        svg,
        r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="#fff" stroke="#999"/>"##,
        ax.left, ax.top, ax.w, ax.h
    );
    let xs = nice_step(ax.x1 - ax.x0, 8.0);
    let mut v = (ax.x0 / xs).ceil() * xs;
    while v <= ax.x1 + 1e-9 {
        let x = ax.px(v);
        let _ = write!(
            svg,
            r##"<line x1="{x:.1}" y1="{:.1}" x2="{x:.1}" y2="{:.1}" stroke="#e5e5e5"/><text x="{x:.1}" y="{:.1}" font-size="11" text-anchor="middle" fill="#444">{}</text>"##,
            ax.top,
            ax.top + ax.h,
            ax.top + ax.h + 14.0,
            v.round()
        );
        v += xs;
    }
    let ys = nice_step(ax.y1 - ax.y0, 5.0);
    let mut v = (ax.y0 / ys).ceil() * ys;
    while v <= ax.y1 + 1e-9 {
        let y = ax.py(v);
        let _ = write!(
            svg,
            r##"<line x1="{:.1}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" stroke="#e5e5e5"/><text x="{:.1}" y="{:.1}" font-size="11" text-anchor="end" fill="#444">{}</text>"##,
            ax.left,
            ax.left + ax.w,
            ax.left - 5.0,
            y + 4.0,
            (v * 10.0).round() / 10.0
        );
        v += ys;
    }
    let _ = write!(
        svg,
        r##"<text x="{:.1}" y="{:.1}" font-size="12" text-anchor="middle" fill="#222">{}</text><text transform="translate({:.1},{:.1}) rotate(-90)" font-size="12" text-anchor="middle" fill="#222">{}</text>"##,
        ax.left + ax.w / 2.0,
        ax.top + ax.h + 30.0,
        esc(xlabel),
        ax.left - 42.0,
        ax.top + ax.h / 2.0,
        esc(ylabel)
    );
}

fn polyline(
    svg: &mut String,
    pts: &[(f64, f64)],
    color: &str,
    width: f64,
    dash: Option<&str>,
    title: &str,
) {
    if pts.len() < 2 {
        return;
    }
    let mut d = String::new();
    for (x, y) in pts {
        let _ = write!(d, "{x:.1},{y:.1} ");
    }
    let dash = dash
        .map(|s| format!(r#" stroke-dasharray="{s}""#))
        .unwrap_or_default();
    let _ = write!(
        svg,
        r#"<polyline points="{}" fill="none" stroke="{color}" stroke-width="{width}"{dash} stroke-linejoin="round"><title>{}</title></polyline>"#,
        d.trim_end(),
        esc(title)
    );
}

fn marker(svg: &mut String, kind: &str, x: f64, y: f64, color: &str, title: &str) {
    let t = format!("<title>{}</title>", esc(title));
    let _ = match kind {
        "carry" => write!(
            svg,
            r##"<circle class="m-carry" cx="{x:.1}" cy="{y:.1}" r="5" fill="{color}" stroke="#fff" stroke-width="1.5">{t}</circle>"##
        ),
        "bounce" => write!(
            svg,
            r##"<circle class="m-bounce" cx="{x:.1}" cy="{y:.1}" r="3" fill="#fff" stroke="{color}" stroke-width="1.5">{t}</circle>"##
        ),
        "apex" => write!(
            svg,
            r##"<path class="m-apex" d="M{:.1},{:.1} l5,8 l-10,0 z" fill="{color}">{t}</path>"##,
            x,
            y - 5.0
        ),
        _ => write!(
            svg,
            r##"<rect class="m-rest" x="{:.1}" y="{:.1}" width="8" height="8" fill="{color}" stroke="#fff">{t}</rect>"##,
            x - 4.0,
            y - 4.0
        ),
    };
}

/// Render several labelled shots into one HTML page.
pub fn render_html(title: &str, shots: &[(String, &ShotResult)], u: UnitSystem) -> String {
    let dl = u.dist_label();
    let hl = u.height_label();
    // Ranges.
    let mut xmax: f64 = 10.0;
    let mut hmax: f64 = 1.0;
    let mut hmin: f64 = 0.0;
    let mut lmax: f64 = 5.0;
    for (_, r) in shots {
        for w in &r.waypoints {
            xmax = xmax.max(u.dist(w.downrange_m));
            hmax = hmax.max(u.height(w.height_m));
            hmin = hmin.min(u.height(w.height_m));
            lmax = lmax.max(u.dist(w.lateral_right_m).abs());
        }
    }
    let xmax = xmax * 1.04;
    let (width, side_h, top_h) = (960.0, 300.0, 240.0);
    let side = Axes {
        x0: 0.0,
        x1: xmax,
        y0: hmin.min(0.0),
        y1: hmax * 1.12,
        left: 60.0,
        top: 15.0,
        w: width - 80.0,
        h: side_h,
        y_down: false,
    };
    let top = Axes {
        x0: 0.0,
        x1: xmax,
        y0: -lmax * 1.2,
        y1: lmax * 1.2,
        left: 60.0,
        top: 15.0,
        w: width - 80.0,
        h: top_h,
        y_down: true,
    };
    let mut side_svg = format!(
        r#"<svg id="side-view" xmlns="http://www.w3.org/2000/svg" width="{width}" height="{}" viewBox="0 0 {width} {}" font-family="sans-serif">"#,
        side_h + 55.0,
        side_h + 55.0
    );
    frame(
        &mut side_svg,
        &side,
        &format!("downrange ({dl})"),
        &format!("height ({hl})"),
    );
    let mut top_svg = format!(
        r#"<svg id="top-view" xmlns="http://www.w3.org/2000/svg" width="{width}" height="{}" viewBox="0 0 {width} {}" font-family="sans-serif">"#,
        top_h + 55.0,
        top_h + 55.0
    );
    frame(
        &mut top_svg,
        &top,
        &format!("downrange ({dl})"),
        &format!("lateral ({dl}), right = down"),
    );
    let _ = write!(
        top_svg,
        r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#888" stroke-dasharray="6 4"><title>target line</title></line>"##,
        top.px(0.0),
        top.py(0.0),
        top.px(xmax),
        top.py(0.0)
    );
    let mut table = String::new();
    for (i, (label, r)) in shots.iter().enumerate() {
        let c = COLORS[i % COLORS.len()];
        for phase in [Phase::Flight, Phase::Bounce, Phase::Roll] {
            // Split each phase into contiguous runs (bounce hops are separate runs).
            let mut runs: Vec<Vec<usize>> = Vec::new();
            for (k, w) in r.waypoints.iter().enumerate() {
                let belongs = w.phase == phase
                    || (phase == Phase::Bounce && w.event == "landing")
                    || (phase == Phase::Roll && w.phase == Phase::Rest);
                if belongs {
                    let contiguous = runs
                        .last()
                        .and_then(|v| v.last())
                        .is_some_and(|&l| l + 1 == k);
                    match runs.last_mut() {
                        Some(run) if contiguous => {
                            run.push(k);
                            if w.event == "bounce" {
                                // End this hop at the bounce and start the next one there.
                                runs.push(vec![k]);
                            }
                        }
                        _ => runs.push(vec![k]),
                    }
                }
            }
            let (wd, dash, name) = match phase {
                Phase::Flight => (2.2, None, "flight"),
                Phase::Bounce => (1.4, None, "bounce"),
                _ => (2.0, Some("5 3"), "roll"),
            };
            for run in runs {
                let s: Vec<(f64, f64)> = run
                    .iter()
                    .map(|&k| {
                        let w = &r.waypoints[k];
                        (
                            side.px(u.dist(w.downrange_m)),
                            side.py(u.height(w.height_m)),
                        )
                    })
                    .collect();
                let t: Vec<(f64, f64)> = run
                    .iter()
                    .map(|&k| {
                        let w = &r.waypoints[k];
                        (
                            top.px(u.dist(w.downrange_m)),
                            top.py(u.dist(w.lateral_right_m)),
                        )
                    })
                    .collect();
                polyline(&mut side_svg, &s, c, wd, dash, &format!("{label}: {name}"));
                polyline(&mut top_svg, &t, c, wd, dash, &format!("{label}: {name}"));
            }
        }
        for w in &r.waypoints {
            let kind = match w.event.as_str() {
                "landing" => "carry",
                "bounce" => "bounce",
                "apex" => "apex",
                "rest" | "roll_limit" => "rest",
                _ => continue,
            };
            let tip = format!(
                "{label}: {} at t={:.2}s, {:.1} {dl} downrange, {:.1} {dl} right, {:.1} {hl} high",
                w.event,
                w.t_s,
                u.dist(w.downrange_m),
                u.dist(w.lateral_right_m),
                u.height(w.height_m)
            );
            marker(
                &mut side_svg,
                kind,
                side.px(u.dist(w.downrange_m)),
                side.py(u.height(w.height_m)),
                c,
                &tip,
            );
            if kind != "apex" {
                marker(
                    &mut top_svg,
                    kind,
                    top.px(u.dist(w.downrange_m)),
                    top.py(u.dist(w.lateral_right_m)),
                    c,
                    &tip,
                );
            }
        }
        let m = &r.metrics;
        let flags: Vec<String> = r.flags.iter().map(|f| format!("{:?}", f.kind)).collect();
        let _ = write!(
            table,
            "<tr><td><span class=\"sw\" style=\"background:{c}\"></span>{}</td><td>{:.1}</td><td>{:.1} [{:.1} to {:.1}]</td><td>{:.1}</td><td>{:.1}</td><td>{:.2}</td><td>{:.1}</td><td>{:.1}</td><td>{:+.1}</td><td>{:+.1}</td><td>{}</td><td class=\"flags\">{}</td></tr>",
            esc(label),
            u.dist(m.carry_m),
            u.dist(m.total_m),
            u.dist(m.total_min_m),
            u.dist(m.total_max_m),
            u.dist(m.roll_m),
            u.height(m.apex_m),
            m.hang_time_s,
            m.landing_angle_deg,
            u.speed(m.landing_speed_mps),
            u.dist(m.carry_lateral_m) + 0.0,
            u.dist(m.curve_m) + 0.0,
            m.bounce_count,
            esc(&flags.join(", "))
        );
    }
    side_svg.push_str("</svg>");
    top_svg.push_str("</svg>");
    let sl = u.speed_label();
    format!(
        r##"<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{t}</title>
<style>
body{{font-family:sans-serif;margin:20px;color:#222;max-width:1000px}}
table{{border-collapse:collapse;font-size:13px;margin:10px 0}}
td,th{{border:1px solid #ccc;padding:3px 6px;text-align:right}}
td:first-child{{text-align:left}} td.flags{{text-align:left;font-size:11px;color:#a33}}
.sw{{display:inline-block;width:12px;height:12px;margin-right:6px;vertical-align:middle}}
.note{{font-size:12px;color:#555}}
</style></head><body>
<h1 style="font-size:20px">{t}</h1>
<table><thead><tr><th>Shot</th><th>Carry {dl}</th><th>Total {dl} [min to max]</th><th>Roll {dl}</th><th>Apex {hl}</th><th>Hang s</th><th>Land deg</th><th>Land {sl}</th><th>Lateral R {dl}</th><th>Curve R {dl}</th><th>Bounces</th><th>Range flags</th></tr></thead>
<tbody>{table}</tbody></table>
<h2 style="font-size:16px">Side view</h2>
{side_svg}
<h2 style="font-size:16px">Top view (looking down, target to the right; golfer's right is down the page)</h2>
{top_svg}
<p class="note">Markers: triangle = apex, filled circle = carry (first contact), open circles = bounces, square = rest. Solid thick = flight, thin = bounce hops, dashed = roll. Vertical and lateral axes are not to the same scale as downrange. Carry is the reliable number; total depends on assumed ground parameters and is shown with a min to max band (firmness +-0.25, rolling resistance x0.7 to x1.4).</p>
</body></html>
"##,
        t = esc(title)
    )
}
