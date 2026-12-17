// =====================================================================================
//  Golf launch monitor housing - ALL KEY DIMENSIONS (mm, degrees)
//  World frame: origin = ground point under the ball. X = toward target, Y = up,
//  Z = lateral, away from the golfer (right-handed golfer stands at -Z).
//  The housing sits at +Z, forward of the ball (+X).
// =====================================================================================

// ---- scene ---------------------------------------------------------------------------
export const BALL = [0, 21.3, 0];          // ball centre at rest
export const BALL_R = 21.35;               // golf ball radius
export const AIM = [40, 30, 0];            // both optical axes are aimed here
// Marker / club-approach region that must stay visible from both lenses (ray test).
export const VIEW_BOX = { min: [-100, 0, -40], max: [200, 120, 40] };

// ---- cameras (lens FRONT centre positions) -------------------------------------------
// C1 is specified at Y=30 in the report. That is impossible with a D100 LED ring concentric
// with the lens (ring would go 20 mm into the ground), so C1 is raised. Y=78 is the lowest
// height that keeps ring + shell wall + floor + levelling-foot gap above the ground.
export const C1_POS = [225, 78, 390];
export const C1_ROLL = 12;                 // roll about optical axis (+ = image x-axis tilts up toward +X)
export const C2_POS = [225, 338, 194];
export const C2_ROLL = 0;
// Field of view (MV-SUA33GM 4.0 um pixels, f = 5 mm): 640 px -> 28.7 deg, ROI 320 rows -> 14.6 deg
export const PIX_UM = 4.0, F_MM = 5.0, SENSOR_PX = [640, 480], ROI_PX = [640, 320];

// ---- lens: 4-12 mm varifocal, C-mount (both cameras) ------------------------------------
export const LENS = {
  D: 33.0, L: 42.85,                       // body diameter x length (front glass to rear shoulder)
  THREAD_D: 25.4, THREAD_L: 4.5,           // C-mount 1"-32 thread behind the body
  GLASS_D: 22.8,                           // front optical element
  FFD: 17.53,                              // flange focal distance (C-mount)
  THUMB_FROM_REAR: [6.2, 15.5, 26.75],     // locking thumbscrews, distance from rear shoulder
  THUMB_PROTRUDE: 10.0, THUMB_HEAD_D: 6.0, // radial protrusion beyond the body, head dia
  THUMB_ANG: [200, 250, 300],              // drawn angle of each screw (they rotate with the rings!)
};

// ---- camera body: MindVision MV-SUA33GM (datasheet values, rear-part split ASSUMED) ----
export const CAM = {
  W: 29.0,                                 // square cross-section
  BODY_L: 32.7,                            // body length without lens seat and rear parts
  TOTAL_L: 52.2,                           // overall incl. C-mount seat + rear connectors (-T1V-C)
  SEAT_L: 6.5,                             // ASSUMED: C-mount seat in front of the body
  SEAT_D: 28.0,                            // ASSUMED
  REAR_CLEAR: 45.0,                        // free length behind the rear parts (Type-B plug + bend)
  HOLE_PITCH: 20.0,                        // 4x M3 on 20x20 on the bottom face (depth 4)
  SLOT: 3.0,                               // bracket slots allow +/-3 mm along the optical axis
};

// ---- LED ring board (hardware/led_ring/generate.py) ------------------------------------
export const RING = {
  R_OUT: 50.0, R_HOLE: 18.0, T: 1.6,       // aluminium MCPCB D100 x 1.6, centre hole D36
  R_LED: 26.5, LED_ANG: [30, 90, 150, 210, 270, 330],
  HOLE_R: 45.5, HOLE_ANG: [25, 145, 265],  // 3x M3, angles clockwise from board top seen from LED side
  CAP_R: [25.4, 42.1], CAP_ANG: 0, CAP_SIZE: 10.0, CAP_H: 10.5,  // CB1/CB2 10x10 electrolytics
  J1_R: 42.6, J1_ANG: 229, J1_SIZE: [18.0, 9.5, 7.0],              // JST S6B-XH-SM4-TB (tang x rad x h)
  OPTIC_D: 13.0, OPTIC_H: 9.0,             // LED (~1.5) + secondary optic (~7.5), ASSUMED
  CLOCK: [0, 0],                           // extra rotation of each ring about its axis (C1, C2)
};
export const LENS_PROUD = 2.0;             // lens front stands this far proud of the optic tops

// ---- front window (polycarbonate) + baffle -----------------------------------------------
export const WIN = {
  SIZE: 100, T: 3.0,                       // 100 x 100 x 3 PC sheet
  GAP: 7.0,                                // lens front -> window inner face, on axis
  TILT: 5.0,                               // tilt about the ring's horizontal axis (top leans toward ball)
  SPIDER_T: 2.0,                           // black baffle spider frame clamped behind the window
  APERTURE_D: 86,                          // clear opening in the bezel
  POCKET_CLR: 0.3,
  FRONT_WALL: 3.5,                         // bezel wall in front of the window (shot side, >= 3)
};
export const BAFFLE = { ID: 35.5, WALL: 1.5, GAP_TO_RING: 0.5, SPOKE_W: 2.5, SPOKE_ANG: [60, 180, 300] };

// ---- optical bench (user's 6 mm aluminium plates, stock 300 x 80) ------------------------
export const PLATE_T = 6.0;
export const PLATE_STOCK = [300, 80];
export const BENCH_OFFSET = 34.0;          // distance from the plane of both optical axes to the camera-plate face
export const BENCH_OVERLAP = 45;            // lap joint length camera plate <-> spine (4x M4)
export const RING_KEEPOUT = { AX0: -30, AX1: 24.5, LAT: 82 };  // plate cut-back around each LED ring

// ---- printed shell -------------------------------------------------------------------------
export const WALL = 3.0;                   // general wall
export const ROUND = 6.0;                  // outer edge rounding radius (sphere-swept hulls)
export const MODULE_HALF = 64;             // camera module housing: outer half-width (rounded square)
export const MODULE_REAR = 145;            // module housing length behind lens front (cable clearance)
export const FLANGE = { W: 9, T: 4.0, BOLT_SPACING: 35, INSERT_D: 4.0, CLEAR_D: 3.4, HEAD_D: 6.2 };
export const BED = [220, 220, 250];        // printer build volume (x, y, z)

// ---- base, feet, controller --------------------------------------------------------------
export const FLOOR_Y = 12;                 // underside of the floor above ground (feet at mid travel)
export const FLOOR_T = 4.0;
export const FOOT = { THREAD: 6, BOSS_D: 18, BOSS_H: 11, INSERT_D: 8.0, INSERT_L: 10, TRAVEL: 8 };   // M6 insert (or nut) from below
export const BUBBLE = { D: 12.5, DEPTH: 7 };   // D10-15 bubble vial (12 mm typical) - pocket on top
export const CTRL = { W: 100, H: 70, HOLES: [[3.8, 3.8], [96.2, 3.8], [3.8, 66.2], [96.2, 66.2]],
  PICO_XY: [65, 15.4], XT30_XY: [8.6, 33.0], JST_Y: 64, STANDOFF: 6, TOP_H: 15 };
export const PLATFORM_Y = 40;              // top of the base platform around the C1 module (rear feet)
export const ARM_Y = 40;                   // top of the low front arm (front foot, bubble level, sight groove)
// levelling feet (x, z) in world. Front foot sits under the C2 head, out of C1's view cone.
export const FEET = [[272, 236], [162, 468], [317, 479]];
// extra platform outline points (x, z): straight front edge parallel to the target line (X axis)
export const BASE_EXTRA = [[242, 222], [352, 222]];
// controller placement inside the C1 module floor: board starts CTRL_AXIAL0 behind the C1 lens front
// (horizontal), its right edge CTRL_RIGHT mm right of the C1 axis (seen from behind the camera)
export const CTRL_AXIAL0 = 36, CTRL_RIGHT = 12;
// lens access hatch on the left side wall of each module (ring frame z range = behind lens front)
export const HATCH = { Z0: 6, Z1: 46, HALF_Y: 26 };
BUBBLE.XZ = [335, 272];
// sight groove parallel to the target line on the platform top; notch at REF_X points at the ball
export const SIGHT = { Z: 232, X0: 262, X1: 352, REF_X: 300, NOTCH_L: 22 };
// bench anchors (bench-plane coords e1, e2 of the plate face): M4 from outside into tapped plate holes
export const ANCHORS = [
  { plate: 'spine', p: [8, -48] }, { plate: 'spine', p: [110, -70] }, { plate: 'spine', p: [190, -30] }, { plate: 'spine', p: [279, -48] },
];
// print split planes: horizontal split at Y1 (base | neck), front arm cut off at Z = ARM_Z, C1 module split
// perpendicular to the C1 axis C1_AX mm behind the lens front, neck|head split normal to the bench
// direction e1 at NECK_E1 mm from the C1 lens front
export const SPLIT = { Y1: 160, ARM_Z: 330, C1_AX: 52, NECK_E1: 250 };
export const MIN_BODY = 3000;           // disconnected slivers smaller than this (mm3) are dropped from a part
