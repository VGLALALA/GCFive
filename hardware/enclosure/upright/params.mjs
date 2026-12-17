// =====================================================================================
//  Golf launch monitor - UPRIGHT BOX version - ALL KEY DIMENSIONS (mm, degrees)
//  World frame: origin = ground point under the ball. X = toward target, Y = up,
//  Z = lateral, away from the golfer (right-handed golfer stands at -Z).
//  The box stands at +Z, forward of the ball (+X); its front face looks at the ball.
// =====================================================================================

// ---- scene ---------------------------------------------------------------------------
export const BALL = [0, 21.3, 0];          // ball centre at rest
export const BALL_R = 21.35;               // golf ball radius
export const AIM = [40, 30, 0];            // both optical axes are aimed here
export const VIEW_BOX = { min: [-100, 0, -40], max: [200, 120, 40] };   // club-approach / marker region (ray test)

// ---- box placement ---------------------------------------------------------------------
// BOX frame: horizontal unit b points from the ball to the box (azimuth PHI from +Z toward +X),
// w = horizontal "right" as seen from the box looking at the ball (toward +X / -Z), y = up.
export const PHI = 40;
const bvec = [Math.sin(PHI * Math.PI / 180), 0, Math.cos(PHI * Math.PI / 180)];
const wvec = [Math.cos(PHI * Math.PI / 180), 0, -Math.sin(PHI * Math.PI / 180)];
const at = (s, l, y) => [bvec[0] * s + wvec[0] * l, y, bvec[2] * s + wvec[2] * l];
export const BOXDIR = { b: bvec, w: wvec };

// ---- cameras (lens FRONT centre: s = horizontal distance from the ball along b, l = lateral along w)
// C1 low: as low as the D100 LED ring + 110 mm bezel + 3 mm floor allow.
// C2 high: as high as the 45 mm plug zone behind the (downward-looking) camera allows under the lid.
// C2 is shifted +L_OFF along w and C1 -L_OFF (adds ~1.8 deg of convergence vs. stacked; limited by the 180 mm width).
// C2 sits closer to the ball than C1 (more convergence); its window is in the forward-leaning upper facet.
export const CAM_S = [425, 413], L_OFF = 32, CAM_Y = [76, 240];
export const C1_POS = at(CAM_S[0], -L_OFF, CAM_Y[0]);
export const C2_POS = at(CAM_S[1], L_OFF, CAM_Y[1]);
export const C1_ROLL = 20;                // roll about optical axis (+ = image x-axis tilts up toward +X): follows the wedge flight in the 640x320 ROI
export const C2_ROLL = 5;
// MV-SUA33GM 4.0 um pixels, f = 5 mm: 640 px -> 28.7 deg, ROI 320 rows -> 14.6 deg, 480 rows -> 21.7 deg
export const PIX_UM = 4.0, F_MM = 5.0, SENSOR_PX = [640, 480], ROI_PX = [640, 320];

// ---- lens: 4-12 mm varifocal, C-mount (both cameras) -- same as v1 ----------------------
export const LENS = {
  D: 33.0, L: 42.85, THREAD_D: 25.4, THREAD_L: 4.5, GLASS_D: 22.8, FFD: 17.53,
  THUMB_FROM_REAR: [6.2, 15.5, 26.75], THUMB_PROTRUDE: 10.0, THUMB_HEAD_D: 6.0, THUMB_ANG: [200, 250, 300],
};
// 850 nm filter screwed/pushed onto the lens front (assumed envelope)
export const FILTER = { L: 5.0, D: 36.0 };

// ---- camera body: MindVision MV-SUA33GM-T1V-C (datasheet values, rear-part split ASSUMED) ----
export const CAM = { W: 29.0, BODY_L: 32.7, TOTAL_L: 52.2, SEAT_L: 6.5, SEAT_D: 28.0, REAR_CLEAR: 45.0, HOLE_PITCH: 20.0, SLOT: 3.0 };

// ---- LED ring board (hardware/led_ring) -- same as v1 --------------------------------------
export const RING = {
  R_OUT: 50.0, R_HOLE: 18.0, T: 1.6, R_LED: 26.5, LED_ANG: [30, 90, 150, 210, 270, 330],
  HOLE_R: 45.5, HOLE_ANG: [25, 145, 265],
  CAP_R: [25.4, 42.1], CAP_ANG: 0, CAP_SIZE: 10.0, CAP_H: 10.5,
  J1_R: 42.6, J1_ANG: 229, J1_SIZE: [18.0, 9.5, 7.0],
  OPTIC_D: 13.0, OPTIC_H: 9.0, CLOCK: [41, 221],    // ring rotation: J1 points to the box interior, electrolytics away from the window's near (top) side
};
// lens front stands this far proud of the LED optic tops. 2 mm (v1) + 5 mm 850 nm filter
export const LENS_PROUD = 2.0;

// ---- front window (polycarbonate 92 x 92 x 3) + baffle --------------------------------------
// 92 mm (v1: 100) so that the 4 bezel screws fit on the diagonals inside a 110 mm bezel.
export const WIN = { SIZE: 92, CHAMFER: 8, T: 3.0, GAP: [13, 15], TILT: 5.0, SPIDER_T: 2.0, APERTURE_D: 82, POCKET_CLR: 0.3, FRONT_WALL: 3.5 };
export const BAFFLE = { ID: 36.6, WALL: 1.2, GAP_TO_RING: 0.5, SPOKE_W: 2.5, SPOKE_ANG: [60, 180, 300] };
export const BEZEL = { HALF: 52, CORNER_R: 9, BOLT: 46, COLLAR: 4.0, RIM: 5.0 };

// ---- optical bench: ONE 6 mm aluminium plate (cut from a 300 x 80 stock plate) -------------
export const PLATE_T = 6.0;
export const PLATE_STOCK = [300, 80];
export const BENCH_OFFSET = 34.0;          // plane of both optical axes -> camera-side face of the plate
export const RING_KEEPOUT = { AX0: -40, AX1: 24.5, LAT: 48 };   // plate cut-back around each LED ring
export const PLATE_MARGIN = 14;            // plate edge beyond the outermost carrier/bracket screw

// ---- box -----------------------------------------------------------------------------------
export const BOX = {
  W: 180,                                  // outer width (along w)
  Y0: 12,                                  // underside of the box above the ground (feet at mid travel)
  Y1: 326,                                 // top of the lid
  DEPTH: 166,                              // lower body: outer depth from the (vertical) lower front face to the rear
  BETA: 10,                                // upper front facet leans forward by BETA (C2 window sits in it)
  ROUND: 9,                                // outer edge radius
};
export const WALL = 3.0;                   // all walls (front collars and bezels are thicker, >= 3.5)
export const FLOOR_T = 3.0;
export const FLANGE = { W: 8, T: 4.0, BOLT_SPACING: 62, BOLT_SPACING_LID: 95, INSERT_D: 4.0, CLEAR_D: 3.4, HEAD_D: 6.2 };
export const BED = [220, 220, 250];
export const SPLIT = { Y_MID: 160, LID_GAP: 3 };    // lower|upper at Y_MID; lid plane = top of C2 bezel collar + LID_GAP
export const MIN_BODY = 3000;

// ---- feet, level, sight groove, controller --------------------------------------------------
// feet in BOX-local coordinates (x along w, z from the front face backwards); all inside the footprint
export const FOOT = { THREAD: 6, BOSS_D: 18, BOSS_H: 9, INSERT_D: 8.0, INSERT_L: 9, TRAVEL: 8,
  LOCAL: [[-70, 24], [70, 24], [0, 146]] };
export const BUBBLE = { D: 12.5, DEPTH: 7, LOCAL: [-55, 125] };            // on the lid top (box-local x, z)
export const SIGHT = { REF_LOCAL: [-10, 60], HALF_L: 60, NOTCH_L: 30 };    // groove || target line on the lid top
export const CTRL = { W: 100, H: 70, HOLES: [[3.8, 3.8], [96.2, 3.8], [3.8, 66.2], [96.2, 66.2]],
  PICO_XY: [65, 15.4], XT30_XY: [8.6, 33.0], JST_Y: 64, STANDOFF: 6, TOP_H: 15 };
// controller lies flat on the floor at the back of the lower body, under the C1 camera: board x (100)
// runs backwards (Pico USB at the rear wall), board y (70) toward -x. See lib/box.mjs controllerFrame().
export const CTRL_LOCAL = { X0: -15, Z1: 161 };   // board corner (box-local x of bx=0 edge, z of the rear edge)
export const HATCH = { Z0: 4, Z1: 46, HALF_Y: 24 };   // C1 lens access hatch (axial range behind lens front), -w side wall
