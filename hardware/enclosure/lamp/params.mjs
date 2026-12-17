// =====================================================================================
//  Golf launch monitor housing, "balanced-arm desk lamp" version - ALL KEY DIMENSIONS (mm, deg)
//  World frame: origin = ground point under the ball. X = toward target, Y = up,
//  Z = lateral, away from the golfer. The lamp stands at +Z, forward of the ball (+X).
//
//  Lamp plane: everything is laid out in the vertical plane through the aim point and C2.
//  Plane coordinates (s, y, w):  s = horizontal distance from the aim point toward the lamp,
//  y = height above ground, w = lateral offset from the camera plane (toward the arm side).
// =====================================================================================

// ---- scene ---------------------------------------------------------------------------
export const BALL = [0, 21.3, 0];
export const BALL_R = 21.35;
export const AIM = [40, 30, 0];
export const VIEW_BOX = { min: [-100, 0, -40], max: [200, 120, 40] };

// lamp-plane direction (horizontal, from the aim point toward C2 of v1 = (225, 338, 194))
const dx = 185, dz = 194, dl = Math.hypot(dx, dz);
export const PLANE_D = [dx / dl, 0, dz / dl];                 // +s
export const PLANE_M = [-dz / dl, 0, dx / dl];                // +w  (= d x up: right-handed frame d, up, m)
export const plane = (s, y, w = 0) => [AIM[0] + PLANE_D[0] * s + PLANE_M[0] * w, y, AIM[2] + PLANE_D[2] * s + PLANE_M[2] * w];

// ---- cameras (lens FRONT centre) ------------------------------------------------------
// C2 = v1 pose (225, 338, 194). C1 sits in the lamp base, in the same vertical plane, 410 mm out.
export const C1_SY = [410, 82];
export const C2_SY = [dl, 338];
export const C1_POS = plane(...C1_SY), C2_POS = plane(...C2_SY);
export const C1_ROLL = 0, C2_ROLL = 0;
export const PIX_UM = 4.0, F_MM = 5.0, SENSOR_PX = [640, 480], ROI_PX = [640, 320];

// ---- lens / camera / LED ring (same values as hardware/enclosure/tower (v1)) --------------------
export const LENS = {
  D: 33.0, L: 42.85, THREAD_D: 25.4, THREAD_L: 4.5, GLASS_D: 22.8, FFD: 17.53,
  THUMB_FROM_REAR: [6.2, 15.5, 26.75], THUMB_PROTRUDE: 10.0, THUMB_HEAD_D: 6.0, THUMB_ANG: [200, 250, 300],
  FILTER_L: 5.0, FILTER_D: 36.0,         // 850 nm filter screwed on the front (ASSUMED +5 mm, <= D36)
};
export const CAM = { W: 29.0, BODY_L: 32.7, TOTAL_L: 52.2, SEAT_L: 6.5, SEAT_D: 28.0, REAR_CLEAR: 45.0, HOLE_PITCH: 20.0, SLOT: 3.0 };
export const RING = {
  R_OUT: 50.0, R_HOLE: 18.0, T: 1.6, R_LED: 26.5, LED_ANG: [30, 90, 150, 210, 270, 330],
  HOLE_R: 45.5, HOLE_ANG: [25, 145, 265], CAP_R: [25.4, 42.1], CAP_ANG: 0, CAP_SIZE: 10.0, CAP_H: 10.5,
  J1_R: 42.6, J1_ANG: 229, J1_SIZE: [18.0, 9.5, 7.0], OPTIC_D: 13.0, OPTIC_H: 9.0, CLOCK: [180, 180],   // ring clocked 180 deg: J1 plug at the top, clear of the tilted window rim
};
// the lens (incl. 5 mm filter) stands this far proud of the LED optic tops
export const LENS_PROUD = 2.0;

// ---- window: ROUND polycarbonate disc (the lamp mouth / base porthole) -------------------
export const WIN = { D: 104, T: 3.0, GAP: 7.0, TILT: 5.0, SPIDER_T: 2.0, APERTURE_D: 88, POCKET_CLR: 0.3, FRONT_WALL: 3.5 };
WIN.SIZE = WIN.D;   // compat
export const BAFFLE = { ID: 36.6, WALL: 1.2, GAP_TO_RING: 0.5, SPOKE_W: 2.5, SPOKE_ANG: [60, 180, 300] };

// ---- metal skeleton --------------------------------------------------------------------
// All aluminium plates lie in w = [PLATE_W0, PLATE_W0 + PLATE_T]; the square arm tubes lie on their
// outer face, w = [PLATE_W0 + PLATE_T, + TUBE].
export const PLATE_T = 6.0, PLATE_STOCK = [300, 80];
export const BENCH_OFFSET = 34.0;     // camera axis -> plate face (carrier foot / bracket direction = +w)
export const PLATE_W0 = BENCH_OFFSET;
export const TUBE = 16.0, TUBE_WALL = 1.5;
export const BOLT = { D: 4, HOLE: 4.3, HEAD_R: 3.6, HEAD_H: 2.4, NUT_R: 4.1, NUT_H: 3.2 };   // M4 arm-joint bolts (ISO 7380 button head + nyloc)
export const TUBE_W = PLATE_W0 + PLATE_T + TUBE / 2;      // tube centre plane (w = 50)
export const RING_KEEPOUT = { AX0: -30, AX1: 24.5, LAT: 82 };

// arm joints in plane coordinates (s, y); H is given in the C2 head frame (z back along axis, v "up")
export const ARM = {
  B: [505, 214],                 // base joint (keel ear), right above the base axis
  L: [300, 245],                 // lower / upper arm length (joint centre to joint centre); elbow found from these
  E: null,
  H_HEAD: [140, 6],              // head knuckle: z behind the lens front, v up (perpendicular to axis)
  RJ: { B: 24, E: 'auto', H: 24 },   // aluminium joint disc radii
  TUBE_END: { B: -12, E: 'auto', H: -10 },          // tube end offset from the joint centre (along the tube, + = toward the other end)
  BOLTS: { B: [-5, 16], E: 'auto', H: [-4, 16] },   // M5 bolt stations along each tube from its joint centre
  CAP_W: [PLATE_W0 + PLATE_T + 0.3, PLATE_W0 + PLATE_T + TUBE + 7.5],   // outer cosmetic cup (over disc + tube ends)
  INNER_CAP_W: [PLATE_W0 - 7.5, PLATE_W0 - 0.3],
  HUB_R: 8, HUB_H: 3.5,
  SLEEVE: 22.0, SLEEVE_R: 5.0, SLEEVE_CLR: 0.35, SLEEVE_GAP: 1.0,
  SPRING_OFF: 21, SPRING_D: 11, SPRING_WIRE: 2.6, SPRING_PITCH: 3.6,
};

// ---- printed shell -----------------------------------------------------------------------
export const WALL = 3.0;
export const BED = [220, 220, 250];
export const FLANGE = { W: 9, T: 4.0, BOLT_SPACING: 55, INSERT_D: 4.0, CLEAR_D: 3.4, HEAD_D: 6.5 };
export const SEAM_W = PLATE_W0 - 0.3;       // side caps are split off the main shells at this w plane

// head (lamp shade) - outer profile (z behind the lens front, radius), revolved about the C2 axis
export const SHADE = [[-9, 73.5], [-6, 73], [2, 69.5], [30, 61.5], [90, 52], [106, 49], [122, 42.5], [136, 34], [146, 25], [151, 19], [153, 16], [170, 14.5], [174, 12]];
export const BEZEL_R = 65.5;           // bezel outer radius (front ring)
export const BEZEL_BOLT_R = 58.2;

// base - outer profile (radius, y) revolved about a vertical axis at s = BASE_S
export const BASE_S = 505;
export const FLOOR_Y = 12, FLOOR_T = 4.0;
export const BASE_PROFILE = [[108, 12], [108, 25], [105, 30], [99, 31.5], [94, 34], [91, 40], [89.5, 60], [86.5, 90], [82, 115], [75, 134], [65, 149], [52, 158], [40, 162], [0, 163]];
export const TURRET = { R: 46, R_TOP: 38, TOP: 186, FILLET: 5 };   // arm turret on the base crown
export const BASE_BOSS_LEN = 46;     // C1 porthole boss: from the bezel back along the C1 axis

// feet (plane s, w) - two front, one rear, M6 levelling screws
export const FEET = [[BASE_S - 77, -64], [BASE_S - 77, 64], [BASE_S + 98, 0]];
export const FOOT = { THREAD: 6, BOSS_D: 18, BOSS_H: 11, INSERT_D: 8.0, INSERT_L: 10, TRAVEL: 8 };
export const BUBBLE = { D: 12.5, DEPTH: 7, SW: [BASE_S + 72, -62] };
export const SIGHT = { NOTCH_L: 18 };
export const BALLAST = { R0: 66, R1: 101, Y1: 48, ANG: [110, 250], MASS_G: 800 };   // rear sector pocket, ~165 cm3   // steel-shot / washer pockets in the plinth (rear sector, deg from -s)

// controller board on the base floor (plane s, w of its corner; long edge along s)
export const CTRL = { W: 100, H: 70, HOLES: [[3.8, 3.8], [96.2, 3.8], [3.8, 66.2], [96.2, 66.2]], STANDOFF: 6, S0: 440, W0: -52 };

// lens access hatch on the -w side of each module (round port + screwed cover)
export const HATCH = { R: 21, Z: 25, PAD_R: 28, COVER_T: 3 };

export const MIN_BODY = 3000;
