//! Panels: shot entry, results, profile plots, playback.

use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts, EguiPrimaryContextPass};
use golf_trajectory::course::Surface;
use golf_trajectory::shot::Phase;
use golf_trajectory::units::{MPH, YARD};

use crate::scene::Sky;
use crate::shot::{Flown, Form, Range};
use crate::view::{Eye, View};

#[derive(Resource, Default)]
pub struct Ui {
    pub hidden: bool,
    pub chinese: bool,
    /// A font with Chinese characters was found.
    cjk: bool,
    ready: bool,
}

pub struct UiPlugin;

impl Plugin for UiPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Ui>()
            .add_systems(EguiPrimaryContextPass, panels)
            .add_systems(Update, keys);
    }
}

fn keys(
    key: Res<ButtonInput<KeyCode>>,
    input: Res<bevy_egui::input::EguiWantsInput>,
    mut range: ResMut<Range>,
    mut eye: ResMut<Eye>,
    mut ui: ResMut<Ui>,
) {
    if input.wants_keyboard_input() {
        return;
    }
    if key.just_pressed(KeyCode::Space) {
        range.hit();
    }
    if key.just_pressed(KeyCode::KeyN) {
        range.hit_next();
    }
    if key.just_pressed(KeyCode::KeyR) {
        range.t = 0.0;
        range.paused = false;
    }
    if key.just_pressed(KeyCode::KeyP) {
        range.paused = !range.paused;
    }
    if key.just_pressed(KeyCode::Tab) {
        ui.hidden = !ui.hidden;
    }
    let digits = [
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
        KeyCode::Digit4,
        KeyCode::Digit5,
        KeyCode::Digit6,
    ];
    for (k, v) in digits.into_iter().zip(View::ALL) {
        if key.just_pressed(k) {
            eye.view = v;
            eye.cut = true;
        }
    }
}

fn prepare(ctx: &egui::Context, ui: &mut Ui) {
    ui.ready = true;
    for path in [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ] {
        if let Ok(bytes) = std::fs::read(path) {
            let mut fonts = egui::FontDefinitions::default();
            fonts
                .font_data
                .insert("cjk".into(), egui::FontData::from_owned(bytes).into());
            for family in fonts.families.values_mut() {
                family.push("cjk".into());
            }
            ctx.set_fonts(fonts);
            ui.cjk = true;
            ui.chinese = true;
            break;
        }
    }
    let mut style = (*ctx.style()).clone();
    style.visuals = egui::Visuals::dark();
    style.visuals.panel_fill = egui::Color32::from_rgba_unmultiplied(16, 20, 22, 242);
    style.visuals.window_fill = style.visuals.panel_fill;
    style.visuals.override_text_color = Some(egui::Color32::from_gray(222));
    style.spacing.slider_width = 130.0;
    ctx.set_style(style);
}

fn surface_name(s: Surface, zh: bool) -> &'static str {
    let (en, cn) = match s {
        Surface::Green => ("green", "果岭"),
        Surface::Fairway => ("fairway", "球道"),
        Surface::Bunker => ("bunker", "沙坑"),
        Surface::LightRough => ("light rough", "浅长草"),
        Surface::Rough => ("rough", "长草"),
        _ => ("other", "其他"),
    };
    if zh {
        cn
    } else {
        en
    }
}

fn panels(
    mut contexts: EguiContexts,
    mut ui_state: ResMut<Ui>,
    mut range: ResMut<Range>,
    mut eye: ResMut<Eye>,
    mut sky: ResMut<Sky>,
) -> Result {
    let ctx = contexts.ctx_mut()?;
    if !ui_state.ready {
        prepare(ctx, &mut ui_state);
        // New fonts are usable from the next frame on.
        return Ok(());
    }
    if ui_state.hidden {
        return Ok(());
    }
    let zh = ui_state.chinese;
    let tr = |en: &'static str, cn: &'static str| if zh { cn } else { en };

    egui::SidePanel::left("entry")
        .exact_width(262.0)
        .resizable(false)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.heading(tr("Shot", "击球数据"));
                    if ui_state.cjk {
                        let other = if zh { "English" } else { "中文" };
                        if ui.small_button(other).clicked() {
                            ui_state.chinese = !zh;
                        }
                    }
                });
                entry(ui, &mut range, &tr);
                ui.separator();
                ui.strong(tr("Light", "天光"));
                let mut s = sky.clone();
                row(ui, tr("Time", "时间"), &mut s.hour, 5.5..=18.8, " h", 1);
                row(ui, tr("Clouds", "云量"), &mut s.clouds, 0.0..=0.8, "", 2);
                sky.set_if_neq(s);
            });
        });

    egui::SidePanel::right("results")
        .exact_width(248.0)
        .resizable(false)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.add_space(6.0);
                ui.heading(tr("Result", "结果"));
                match range.current() {
                    Some(f) => results(ui, f, zh, &tr),
                    None => {
                        ui.label(tr("Press Space to hit.", "按空格键击球。"));
                    }
                }
                ui.separator();
                history(ui, &mut range, &tr);
            });
        });

    egui::TopBottomPanel::bottom("playback")
        .exact_height(214.0)
        .show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                for (k, v) in View::ALL.into_iter().enumerate() {
                    let name = match v {
                        View::Tee => tr("Tee", "发球区"),
                        View::Follow => tr("Follow", "跟球"),
                        View::Side => tr("Side", "侧面"),
                        View::Landing => tr("Landing", "落点"),
                        View::Ball => tr("Ball close-up", "球特写"),
                        View::Free => tr("Free", "自由"),
                    };
                    let picked = ui.selectable_label(eye.view == v, format!("{} {name}", k + 1));
                    if picked.clicked() {
                        eye.view = v;
                        eye.cut = true;
                    }
                }
                ui.separator();
                let pause = if range.paused {
                    tr("Play (P)", "播放 (P)")
                } else {
                    tr("Pause (P)", "暂停 (P)")
                };
                if ui.button(pause).clicked() {
                    range.paused = !range.paused;
                }
                if ui.button(tr("Replay (R)", "重放 (R)")).clicked() {
                    range.t = 0.0;
                    range.paused = false;
                }
                ui.label(tr("Speed", "速度"));
                ui.add(
                    egui::Slider::new(&mut range.speed, 0.001..=4.0)
                        .logarithmic(true)
                        .suffix("x"),
                );
                ui.checkbox(&mut eye.old_traces, tr("Old shots", "历史弹道"));
                ui.checkbox(&mut eye.enlarge, tr("Enlarge far ball", "放大远处的球"));
            });
            let end = range.current().map_or(0.0, Flown::end);
            if end > 0.0 {
                let mut t = range.t;
                ui.spacing_mut().slider_width = ui.available_width() - 70.0;
                let s = ui.add(
                    egui::Slider::new(&mut t, 0.0..=end)
                        .suffix(" s")
                        .fixed_decimals(2),
                );
                if s.changed() {
                    range.t = t;
                    range.paused = true;
                }
            }
            plots(ui, &range, &tr);
        });
    Ok(())
}

type Tr<'a> = &'a dyn Fn(&'static str, &'static str) -> &'static str;

fn row<T: egui::emath::Numeric>(
    ui: &mut egui::Ui,
    name: &str,
    value: &mut T,
    bounds: std::ops::RangeInclusive<T>,
    unit: &str,
    decimals: usize,
) {
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            egui::vec2(78.0, 18.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_min_width(78.0);
                ui.label(name);
            },
        );
        ui.spacing_mut().slider_width = 82.0;
        ui.add(
            egui::Slider::new(value, bounds)
                .suffix(unit)
                .max_decimals(decimals),
        );
    });
}

fn entry(ui: &mut egui::Ui, range: &mut Range, tr: Tr) {
    let mut pick = None;
    egui::ComboBox::from_id_salt("preset")
        .selected_text(tr("Tour averages", "职业平均数据"))
        .width(230.0)
        .show_ui(ui, |ui| {
            for q in &range.presets {
                if ui.selectable_label(false, &q.label).clicked() {
                    pick = Some(q.clone());
                }
            }
        });
    if let Some(q) = pick {
        range.load(&q);
    }
    let f: &mut Form = &mut range.form;
    ui.add(egui::TextEdit::singleline(&mut f.label).desired_width(230.0));
    row(
        ui,
        tr("Ball speed", "球速"),
        &mut f.ball_speed,
        20.0..=215.0,
        " mph",
        1,
    );
    row(ui, tr("Launch", "发射角"), &mut f.vla, 0.0..=55.0, "°", 1);
    row(
        ui,
        tr("Direction", "水平方向"),
        &mut f.hla,
        -20.0..=20.0,
        "°",
        1,
    );
    row(
        ui,
        tr("Spin", "总转速"),
        &mut f.total_spin,
        0.0..=13000.0,
        " rpm",
        0,
    );
    row(
        ui,
        tr("Spin axis", "旋转轴"),
        &mut f.axis,
        -60.0..=60.0,
        "°",
        1,
    );
    let a = f.axis.to_radians();
    let (b, s) = (f.total_spin * a.cos(), f.total_spin * a.sin());
    ui.small(format!(
        "{} {b:.0} rpm   {} {s:+.0} rpm",
        tr("back", "倒旋"),
        tr("side", "侧旋")
    ));
    ui.separator();
    ui.strong(tr("Weather", "天气"));
    row(
        ui,
        tr("Temp.", "气温"),
        &mut f.temperature,
        20.0..=115.0,
        " °F",
        0,
    );
    row(
        ui,
        tr("Humidity", "湿度"),
        &mut f.humidity,
        0.0..=100.0,
        " %",
        0,
    );
    row(
        ui,
        tr("Altitude", "海拔"),
        &mut f.altitude,
        0.0..=9000.0,
        " ft",
        0,
    );
    row(ui, tr("Wind", "风速"), &mut f.wind, 0.0..=40.0, " mph", 1);
    row(
        ui,
        tr("Wind from", "风向"),
        &mut f.wind_from,
        0.0..=360.0,
        "°",
        0,
    );
    ui.small(tr(
        "0° headwind, 90° from right, 180° tailwind",
        "0° 逆风，90° 右侧来风，180° 顺风",
    ));
    ui.separator();
    ui.strong(tr("Ground", "地面"));
    row(
        ui,
        tr("Firmness", "硬度"),
        &mut f.firmness,
        0.0..=1.0,
        "",
        2,
    );
    row(
        ui,
        tr("Moisture", "湿滑"),
        &mut f.moisture,
        0.0..=1.0,
        "",
        2,
    );
    ui.checkbox(
        &mut f.auto_surface,
        tr("Use the turf where it lands", "按落点自动选地面"),
    );
    ui.add_space(6.0);
    let hit = egui::Button::new(egui::RichText::new(tr("Hit (Space)", "击球（空格）")).size(17.0))
        .fill(egui::Color32::from_rgb(30, 110, 62));
    if ui.add_sized([238.0, 34.0], hit).clicked() {
        range.hit();
    }
    if !range.queue.is_empty() {
        let text = format!(
            "{} {}/{}",
            tr("Next from file (N)", "文件下一杆 (N)"),
            range.next + 1,
            range.queue.len()
        );
        if ui
            .add_sized([238.0, 24.0], egui::Button::new(text))
            .clicked()
        {
            range.hit_next();
        }
    }
    if let Some((p, _)) = &range.watch {
        ui.small(format!("{} {}", tr("Watching", "正在监听"), p.display()));
    }
    if let Some(e) = &range.error {
        ui.colored_label(egui::Color32::from_rgb(255, 120, 100), e);
    }
}

fn line(ui: &mut egui::Ui, name: &str, value: String) {
    ui.label(name);
    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
        ui.monospace(value);
    });
    ui.end_row();
}

fn side(yd: f64, tr: Tr) -> String {
    let word = if yd.abs() < 0.05 {
        ""
    } else if yd > 0.0 {
        tr(" R", " 右")
    } else {
        tr(" L", " 左")
    };
    format!("{:.1} yd{word}", yd.abs())
}

fn results(ui: &mut egui::Ui, f: &Flown, zh: bool, tr: Tr) {
    let m = &f.result.metrics;
    ui.label(&f.label);
    ui.horizontal(|ui| {
        for (name, v) in [
            (tr("Carry", "落点距离"), m.carry_m),
            (tr("Total", "总距离"), m.total_m),
        ] {
            ui.vertical(|ui| {
                ui.small(name);
                ui.label(
                    egui::RichText::new(format!("{:.1}", v / YARD))
                        .size(30.0)
                        .strong(),
                );
                ui.small("yd");
            });
            ui.add_space(18.0);
        }
    });
    egui::Grid::new("metrics")
        .num_columns(2)
        .min_col_width(100.0)
        .striped(true)
        .show(ui, |ui| {
            line(
                ui,
                tr("Total range", "总距离范围"),
                format!("{:.0}-{:.0} yd", m.total_min_m / YARD, m.total_max_m / YARD),
            );
            line(
                ui,
                tr("Carry offline", "落点偏移"),
                side(m.carry_lateral_m / YARD, tr),
            );
            line(
                ui,
                tr("Total offline", "停点偏移"),
                side(m.total_lateral_m / YARD, tr),
            );
            line(ui, tr("Curve", "曲线偏移"), side(m.curve_m / YARD, tr));
            line(
                ui,
                tr("Apex", "最高点"),
                format!("{:.1} ft", m.apex_m / 0.3048),
            );
            line(
                ui,
                tr("Hang time", "飞行时间"),
                format!("{:.2} s", m.hang_time_s),
            );
            line(
                ui,
                tr("Land angle", "落地角"),
                format!("{:.1}°", m.landing_angle_deg),
            );
            line(
                ui,
                tr("Land speed", "落地球速"),
                format!("{:.1} mph", m.landing_speed_mps / MPH),
            );
            line(
                ui,
                tr("Land spin", "落地转速"),
                format!("{:.0} rpm", m.landing_spin_rpm),
            );
            line(ui, tr("Roll", "滚动"), format!("{:.1} yd", m.roll_m / YARD));
            line(ui, tr("Bounces", "弹跳次数"), m.bounce_count.to_string());
            line(
                ui,
                tr("Landed on", "落在"),
                surface_name(f.surface, zh).into(),
            );
            line(
                ui,
                tr("Air density", "空气密度"),
                format!("{:.3} kg/m³", f.result.air.density_kg_m3),
            );
        });
    for flag in &f.result.flags {
        ui.colored_label(
            egui::Color32::from_rgb(240, 190, 90),
            format!(
                "{} {:?}",
                tr("Outside measured aerodynamics:", "超出实测气动数据范围："),
                flag.kind
            ),
        );
    }
}

fn history(ui: &mut egui::Ui, range: &mut Range, tr: Tr) {
    ui.horizontal(|ui| {
        ui.strong(tr("Shots", "历史"));
        if !range.shots.is_empty() && ui.small_button(tr("Clear", "清空")).clicked() {
            range.shots.clear();
            range.t = 0.0;
        }
    });
    egui::Grid::new("shots")
        .num_columns(4)
        .striped(true)
        .show(ui, |ui| {
            for f in range.shots.iter().rev().take(12) {
                let m = &f.result.metrics;
                ui.colored_label(egui_color(f.color), "■");
                let name: String = f.label.chars().take(12).collect();
                ui.label(name);
                ui.monospace(format!("{:.0}", m.carry_m / YARD));
                ui.monospace(format!("{:.0}", m.total_m / YARD));
                ui.end_row();
            }
        });
}

fn egui_color(c: Color) -> egui::Color32 {
    let c = c.to_srgba().to_u8_array();
    egui::Color32::from_rgb(c[0], c[1], c[2])
}

/// Side view and view from above, yards, same downrange scale.
fn plots(ui: &mut egui::Ui, range: &Range, tr: Tr) {
    let (w, h) = (ui.available_width(), ui.available_height() - 6.0);
    ui.horizontal(|ui| {
        for top_view in [false, true] {
            let size = egui::vec2(w / 2.0 - 6.0, h);
            let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
            let paint = ui.painter_at(rect);
            paint.rect_filled(rect, 4.0, egui::Color32::from_black_alpha(120));
            let shots = || range.shots.iter().rev().take(12);
            let reach = shots()
                .flat_map(|f| [f.result.metrics.total_m, f.result.metrics.carry_m])
                .fold(60.0, f64::max)
                / YARD
                * 1.04;
            let spread = if top_view {
                shots()
                    .flat_map(|f| {
                        let m = &f.result.metrics;
                        [m.carry_lateral_m.abs(), m.total_lateral_m.abs()]
                    })
                    .fold(12.0, f64::max)
                    / YARD
                    * 2.4
            } else {
                shots()
                    .map(|f| f.result.metrics.apex_m)
                    .fold(15.0, f64::max)
                    / YARD
                    * 1.2
            };
            let inner = rect.shrink2(egui::vec2(10.0, 14.0));
            let at = |x: f64, y: f64| {
                let u = inner.left() + (x / reach) as f32 * inner.width();
                let v = if top_view {
                    inner.center().y + (y / spread) as f32 * inner.height()
                } else {
                    inner.bottom() - (y / spread) as f32 * inner.height()
                };
                egui::pos2(u, v)
            };
            let grid = egui::Color32::from_white_alpha(28);
            let text = egui::Color32::from_white_alpha(130);
            let font = egui::FontId::monospace(10.0);
            let step = if reach > 160.0 { 50 } else { 25 };
            for x in (0..reach as i32).step_by(step) {
                let a = at(f64::from(x), 0.0).x;
                paint.vline(a, inner.y_range(), egui::Stroke::new(1.0f32, grid));
                let p = egui::pos2(a, rect.bottom() - 1.0);
                paint.text(p, egui::Align2::CENTER_BOTTOM, x, font.clone(), text);
            }
            paint.hline(
                inner.x_range(),
                at(0.0, 0.0).y,
                egui::Stroke::new(1.0f32, egui::Color32::from_white_alpha(70)),
            );
            let title = if top_view {
                tr("From above (yd, right is down)", "俯视（码，右侧朝下）")
            } else {
                tr("Side (yd)", "侧视（码）")
            };
            let font = egui::FontId::proportional(11.0);
            paint.text(
                rect.left_top() + egui::vec2(8.0, 2.0),
                egui::Align2::LEFT_TOP,
                title,
                font,
                text,
            );
            for (k, f) in shots().enumerate().collect::<Vec<_>>().into_iter().rev() {
                let c = egui_color(f.color);
                let c = if k == 0 { c } else { c.gamma_multiply(0.45) };
                for flying in [true, false] {
                    let pts: Vec<egui::Pos2> = f
                        .result
                        .waypoints
                        .iter()
                        .filter(|p| (p.phase == Phase::Flight) == flying)
                        .step_by(6)
                        .map(|p| {
                            let y = if top_view {
                                p.lateral_right_m
                            } else {
                                p.height_m
                            };
                            at(p.downrange_m / YARD, y / YARD)
                        })
                        .collect();
                    let width = if k == 0 && flying { 2.2f32 } else { 1.2 };
                    paint.add(egui::Shape::line(pts, egui::Stroke::new(width, c)));
                }
                if k == 0 {
                    let p = f.position(range.t);
                    let y = if top_view { p.x } else { p.y };
                    let dot = at(f64::from(-p.z) / YARD, f64::from(y) / YARD);
                    paint.circle_filled(dot, 4.0, egui::Color32::WHITE);
                }
            }
        }
    });
}
