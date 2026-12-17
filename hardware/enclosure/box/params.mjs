// =====================================================================================
//  Golf launch monitor housing - version "BOX" (flat horizontal box, cameras side by side)
//  ALL KEY DIMENSIONS (mm, degrees)
//  World frame: origin = ground point under the ball. X = toward target, Y = up,
//  Z = lateral, away from the golfer (right-handed golfer stands at -Z).
//  The housing sits at +Z, its front face (two windows) looks at the ball.
// =====================================================================================

// ---- scene ---------------------------------------------------------------------------
export const BALL = [0, 21.3, 0];
export const BALL_R = 21.35;
export const AIM = [33, 30, 0];            // un-tilted axes pass through this point (40,30,0 moved back 7 mm: keeps C1 axis <= 5 deg from the ball)
export const VIEW_BOX = { min: [-100, 0, -40], max: [200, 120, 40] };   // club / marker region (ray test)

// ---- layout (see lib/optics.mjs layoutScan: chosen from the trade-off table in report.json) ----
// The box long axis u is yawed by PSI from the target line (+X) so that both lenses stay 420-480 mm
// from the ball (a box exactly parallel to the target line cannot do that with a useful baseline).
export const PSI = 17.5;                   // box yaw: u = (cos PSI, 0, -sin PSI)
export const BASE = 255;                   // lens-front to lens-front distance along u
export const CAM_Y = 75;                   // optical-axis height at the lens front (both cameras)
export const C1_XZ = [50, 419];            // C1 lens front (X, Z); C2 = C1 + BASE * u
export const TILT = 1.0;                   // both axes pitched UP by this much from the line to AIM (see report.highLaunch)
export const ROLL = [0, 0];                // roll about each optical axis (deg) - see report.highLaunch
// Field of view (MV-SUA33GM 4.0 um pixels, f = 5 mm): 640 px -> 28.7 deg, ROI 320 rows -> 14.6 deg
export const PIX_UM = 4.0, F_MM = 5.0, SENSOR_PX = [640, 480], ROI_PX = [640, 320];
export const FPS = { roi: 1180, full: 791 };

// ---- lens: 4-12 mm varifocal, C-mount (same as v1) ---------------------------------------
export const LENS = {
  D: 33.0, L: 42.85, THREAD_D: 25.4, THREAD_L: 4.5, GLASS_D: 22.8, FFD: 17.53,
  THUMB_FROM_REAR: [6.2, 15.5, 26.75], THUMB_PROTRUDE: 10.0, THUMB_HEAD_D: 6.0, THUMB_ANG: [200, 250, 300],
};
export const FILTER = { D: 36, L: 5 };     // 850 nm filter screwed/clamped on the lens front (ASSUMED)

// ---- camera body: MindVision MV-SUA33GM-T1V-C (same as v1; rear split ASSUMED) -----------
export const CAM = { W: 29.0, BODY_L: 32.7, TOTAL_L: 52.2, SEAT_L: 6.5, SEAT_D: 28.0, REAR_CLEAR: 45.0, HOLE_PITCH: 20.0, SLOT: 3.0 };

// ---- LED ring board (same as v1) ---------------------------------------------------------
export const RING = {
  R_OUT: 50.0, R_HOLE: 18.0, T: 1.6, R_LED: 26.5, LED_ANG: [30, 90, 150, 210, 270, 330],
  HOLE_R: 45.5, HOLE_ANG: [25, 145, 265],
  CAP_R: [25.4, 42.1], CAP_ANG: 0, CAP_SIZE: 10.0, CAP_H: 10.5,
  J1_R: 42.6, J1_ANG: 229, J1_SIZE: [18.0, 9.5, 7.0],
  OPTIC_D: 13.0, OPTIC_H: 9.0, CLOCK: [0, 0],
};
// LED optic tops 2 mm behind the lens front (as v1; moving the ring back would hit the front lens
// thumbscrew). The 5 mm filter in front of the lens is shielded from the LEDs by the baffle tube.
export const LENS_PROUD = 2.0;

// ---- box (BX frame: origin on the ground, u along the box toward C2, y up, w toward the rear;
//      u = 0 midway between the lenses, w = 0 = outer front face) -------------------------------
export const W_LENS = 26;                  // lens FRONT (filter front = W_LENS - FILTER.L) behind the outer front face
export const WALL = 3.0;                   // side / rear / top walls
export const FRONT_WALL = 5.0;             // ball-facing wall (>= 3 everywhere incl. trim counterbore)
export const FLOOR_Y = 10;                 // underside of the box above the ground (feet at mid travel)
export const FLOOR_T = 3.0;
export const R_VERT = 22;                  // outer radius of the 4 vertical edges
export const R_EDGE = 7;                   // outer radius of the top/bottom edges
export const CLEAR = 3.0;                  // min gap between inner wall and any component keep-free zone
export const TOP_CLEAR = 6.0;              // ring top -> lid underside
export const LID_H = R_EDGE + 1;           // lid = everything above (top - LID_H)
export const SPLIT_U = 0;                  // left/right print split plane (u)

// ---- window, window block, spider/baffle, trim ring -----------------------------------------
export const WIN = { SIZE: 100, T: 3.0, POCKET_CLR: 0.3 };
export const APERTURE_D = 84;              // clear hole in the front wall
export const TRIM = { OD: 100, ID: APERTURE_D, DEPTH: 1.5, H: 1.5 };   // black trim ring in a counterbore
export const BLOCK = { HALF_U: 60, HALF_Y: 55, R: 8, T: 5.0 };        // local thickening behind the front wall
export const SPIDER = { T: 2.0, FLANGE_HALF: [60, 55], PRESS: 2.0, SCREWS: [[-55, -27], [-55, 27], [55, -27], [55, 27]] };
export const BAFFLE = { ID: 36.8, WALL: 1.2, GAP_TO_RING: 0.5, SPOKE_W: 3.0, SPOKE_ANG: [60, 180, 300], FLARE: 35 };

// ---- optical bench (aluminium) ----------------------------------------------------------------
export const PLATE_T = 6.0;
export const PLATE_Y0 = FLOOR_Y + FLOOR_T + 1.0;      // plate underside (1 mm pads on the floor)
export const PLATE_W = [25, 125];          // plate extent in w (100 wide: cut from a 6 x 400 x 100 bar)
export const PLATE_MARGIN_U = 6;           // plate end beyond the outermost cradle pad
export const FEET_INSET = 12;              // M6 feet: centre this far in from the plate edges
// 3 levelling feet, threaded into the plate: (u, w); u = null -> plate end
export const FEET = [[0, 'front'], ['left', 'rear'], ['right', 'rear']];
export const FOOT = { THREAD: 6, FLOOR_HOLE: 11, PAD_D: 28 };
export const PLATE_SCREWS_U = [-60, 60];   // M4 shell->plate screws (u), at both plate edges in w

// ---- cradle (printed, one per camera: holds camera + LED ring, bolts to the plate) ----------
export const CRADLE = { STANDOFF: 5, T: 5, R_IN: 31, R_OUT: 52, SADDLE_T: 6, PAD_T: 6, INSERT_D: 4.0, INSERT_L: 6 };

// ---- controller (100 x 70, Pico 2 on top) ----------------------------------------------------
export const CTRL = { W: 100, H: 70, HOLES: [[3.8, 3.8], [96.2, 3.8], [3.8, 66.2], [96.2, 66.2]],
  PICO_XY: [65, 15.4], XT30_XY: [8.6, 33.0], STANDOFF_Y: 30 };       // board underside at Y = 30
export const CTRL_W0 = 60;                 // board x=0 edge at this w; board x runs toward the rear

// ---- shell joints ----------------------------------------------------------------------------
export const FLANGE = { W: 9, T: 4.0, BOLT_SPACING: 32, INSERT_D: 4.0, CLEAR_D: 3.4, HEAD_D: 6.2 };
export const BED = [220, 220, 250];
export const BUBBLE = { D: 12.5, DEPTH: 6, UW: [130, 125] };   // vial pocket on the lid (u, w)
export const SIGHT = { REF_UW: [-95, 40], L: 120, NOTCH_L: 26 };  // groove on the lid, parallel to the target line
export const MIN_BODY = 3000;
