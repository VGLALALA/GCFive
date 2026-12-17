# Two-camera geometry, synchronisation, calibration and illumination for golf-ball launch measurement

Labels: **[CALC]** = my own calculation or simulation, not a published result. **[INFERENCE]** = engineering judgement. Everything else carries a source link. State as of December 2026.

## 1. Stereo fundamentals and error budget of candidate layouts

### Takeaway
A single camera using ball radius for depth is fine for speed and VLA but poor for HLA (about 0.7 deg at 0.3 px, worse with systematic radius drift). A second view fixes this. With equal pixel noise, a pair converging at 60-90 deg (horizontal, same side) or side + overhead gives about 0.04-0.06 deg random HLA error, against about 0.17-0.19 deg for a 200 mm baseline. Once the geometry is that good, extrinsic calibration and target-line alignment dominate.

### Cited Findings
- Parallel-stereo depth error: |dZ| = Z^2/(f B) * |dd| (f in px, B baseline, dd disparity error) — [Intel RealSense paper](https://arxiv.org/pdf/1705.05548) (read via search extract)
- Off-axis points have a shorter effective baseline, B' = B cos(theta), so range error grows — [Fisheye stereo depth/range error](https://arxiv.org/html/2602.02973v1) (search extract; fisheye context)
- Photogrammetry guidance is not unanimous on convergence (all three read only as search extracts, not full papers):
  - One ISPRS congress paper found an optimum near 60 deg, B/D about 1:1, for its particular project — [ISPRS XVII, Part B5](https://goobi.tib.eu/viewer/fulltext/1667398504/159). When I opened that page, the table values were missing from the OCR, so I could not confirm the figure.
  - Abdel-Aziz 1974 discusses normal-case geometry where possible, otherwise large convergence (90 deg or more) — [PE&RS 1974](https://asprs.org/wp-content/uploads/pers/1974journal/nov/1974_nov_1341-1346.pdf). The PDF returned 404 on fetch, and the extract was garbled.
  - CIPA base/distance ratios: 1:4 to 1:15 for parallel cases, 1:1 to 1:15 for convergent cases — reported in a search extract; the specific paper was not identified, so treat as unverified.
- Monte-Carlo benchmark: with 1/20 px noise, a stereo pair gives 0.02 mm XY / 0.14 mm Z at 1200 mm (height:base 4:1) and about 0.004 mm XYZ at 300 mm (1:1) — [Luhmann 2014, ISPRS](https://isprs-archives.copernicus.org/articles/XL-5/363/2014/isprsarchives-XL-5-363-2014.pdf)
- Commercial/patent geometry: Acushnet uses 10-30 deg between two lines of sight, 22 deg most preferred — [US 6,241,622](https://patents.google.com/patent/US6241622B1/en). A later Acushnet LED-strobe patent also uses about 10-30 deg, cameras symmetric about the unit axis — [US 12,382,156](https://patents.google.com/patent/US12382156B2/en)
- Golfzon describes two cameras triggered alternately (offset by half a period) in play mode, so two 450 fps cameras act like 900 fps, and synchronously at low speed (about 30 fps) in ready mode — [US 10,045,008](https://patents.google.com/patent/US10045008B2/en)

### Calculation method and assumptions [CALC]
- World axes: X downrange, Y up, Z lateral towards the side camera. Ball radius R = 21.335 mm.
- Every camera: f = 1218.5 px, 640x280 ROI, 1300 fps, aimed at one point on the path, 450 mm away unless stated.
- Fit: constant-velocity 3D line (6 unknowns) by weighted least squares to all frames where the whole ball is inside the ROI. Averaged over 10 frame phases.
- Noise: independent Gaussian, sigma on u, on v and (where used) on radius.
- Perfect intrinsics and timing in the random table. No gravity, drag or blur effects (gravity over 2.3 ms is about 0.03 mm).
- Monte-Carlo check (4000 trials, 0.3 px) agreed with the covariance: mono HLA 0.681 vs 0.688 deg; vertical B=200 0.187 vs 0.186; side+top 0.061 vs 0.062.

Hand formulas:
- Image scale at 450 mm: f/Z = 2.71 px/mm, so in-plane error = sigma * 0.369 mm/px.
- Depth from radius: r = fR/Z, so dZ = (Z/r) dr = **7.8 mm per px** of radius error.
- Depth from a pair: dZ = Z^2/(fB) * sqrt(2) * sigma = 235/B mm at 1 px. B=200 gives 1.18 mm/px, i.e. 0.35 mm at 0.3 px (the simulation gives 0.37 because tilted cameras sit slightly further away).
- Orthogonal views: dZ = the in-plane error, 0.369 mm/px.

### Table 1: random error, 70 m/s, VLA 15 deg, sigma = 0.3 px [CALC]
For sigma = 0.1 px divide every value by 3. X/Y/Z is for one synchronised frame; speed and angles use the whole track.

| Layout | Full-ball frames per camera | X mm | Y mm | Z mm | Speed m/s | VLA deg | HLA deg |
|---|---|---|---|---|---|---|---|
| (a) one side camera, depth from radius | 3.7 | 0.11 | 0.11 | 2.33 | 0.21 | 0.06 | **0.69** |
| (b) horizontal pair, B=100 | 3.8 | 0.08 | 0.08 | 0.71 | 0.08 | 0.04 | 0.29 |
| (b) horizontal pair, B=200 | 3.9 | 0.08 | 0.08 | 0.37 | 0.06 | 0.04 | 0.17 |
| (b) horizontal pair, B=300 | 4.3 | 0.09 | 0.08 | 0.26 | 0.05 | 0.04 | 0.11 |
| (b) vertical pair, B=100 | 3.8 | 0.08 | 0.08 | 0.71 | 0.08 | 0.04 | 0.29 |
| (b) vertical pair, B=200 | 3.8 | 0.08 | 0.08 | 0.37 | 0.06 | 0.04 | 0.19 |
| (b) vertical pair, B=300 | 4.0 | 0.08 | 0.09 | 0.26 | 0.05 | 0.04 | 0.12 |
| (c) side + overhead at 450 mm | 3.7 + 3.8 | 0.08 | 0.11 | 0.11 | 0.06 | 0.06 | **0.06** |
| (c) side + overhead at 900 mm, same lens | 3.7 + 8.3 | 0.10 | 0.11 | 0.22 | 0.04 | 0.06 | **0.04** |
| (c) side + overhead at 900 mm, 2x focal length | 3.7 + 3.8 | 0.08 | 0.11 | 0.11 | 0.06 | 0.06 | 0.06 |
| (d) horizontal convergent 60 deg (+/-30) | 4.4 | 0.09 | 0.08 | 0.16 | 0.05 | 0.03 | **0.06** |
| (d) horizontal convergent 90 deg (+/-45) | 4.8 | 0.11 | 0.08 | 0.11 | 0.06 | 0.03 | **0.04** |
| (d) side + 60 deg elevated | 3.7 | 0.08 | 0.11 | 0.14 | 0.06 | 0.06 | 0.08 |
| (d) side + 45 deg elevated | 3.7 | 0.08 | 0.11 | 0.19 | 0.06 | 0.06 | 0.11 |
| (e) two side cameras staggered 200 mm downrange, no shared view, radius depth | 3.7 + 3.7 | 0.08 | 0.08 | 0.33* | 0.03 | 0.02 | 0.18 |

*(e) the single-frame Z figure assumes one frame from each camera; in practice they see the ball at different times, so it is a track-level quantity, not a synchronised fix.

### Table 2: random (0.3 px) plus extrinsic error of 0.05 deg on each axis of camera 2 [CALC]
Root-sum-square. Camera 1 is taken as the reference; an error in the pose of the whole rig is extra (see below).

| Layout | Speed m/s | VLA deg | HLA deg |
|---|---|---|---|
| (a) mono (no pair extrinsics; radius drift not included) | 0.21 | 0.06 | 0.69 |
| (b) horizontal B=100 / 200 / 300 | 0.28 / 0.14 / 0.10 | 0.05 / 0.08 / 0.08 | 0.30 / 0.17 / 0.12 |
| (b) vertical B=100 / 200 / 300 | 0.29 / 0.15 / 0.14 | 0.05 / 0.05 / 0.06 | 0.33 / 0.21 / 0.14 |
| (c) overhead 450 mm | 0.08 | 0.08 | 0.08 |
| (c) overhead 900 mm, same lens | 0.05 | 0.15 | 0.06 |
| (d) horizontal convergent 60 deg | 0.06 | 0.08 | 0.08 |
| (d) horizontal convergent 90 deg | 0.06 | 0.08 | 0.06 |
| (d) side + 60 deg elevated | 0.08 | 0.06 | 0.10 |
| (d) side + 45 deg elevated | 0.09 | 0.06 | 0.13 |

Notable sensitivities to 0.05 deg on camera 2 [CALC]:
- Toe-in error of a short-baseline pair becomes a depth offset and therefore a speed scale error: B=100 gives 1.8 mm depth and 0.27 m/s; B=200 gives 0.9 mm and 0.13 m/s.
- Roll error of the second camera in a vertical pair leaks into HLA: 0.16 / 0.11 / 0.06 deg for B=100/200/300.
- Roll of the overhead camera maps 1:1 into HLA (0.05 deg).

### Frame-count limit [CALC]
Average full-ball frames for one side camera, path through the image centre:

| Speed | VLA 0 | 10 | 20 | 30 | 40 deg |
|---|---|---|---|---|---|
| 40 m/s | 6.3 | 6.4 | 5.8 | 4.0 | 3.0 |
| 70 m/s | 3.7 | 3.7 | 3.3 | 2.3 | 1.8 |
| 85 m/s | 2.9 | 3.0 | 2.8 | 1.9 | 1.5 |

- The 280 px ROI height is only 103 mm, leaving about 60 mm of travel for the ball centre. High-launch wedges leave through the top. At 45 m/s and VLA 40 deg the HLA random error rises to 4.5 deg (mono), 0.68 (horizontal B=200), 0.32 (60 deg convergent), 0.04 (side + overhead).
- At 85 m/s and VLA 12 deg: mono HLA 0.70, horizontal B=200 0.19, 60 deg convergent 0.07, 90 deg convergent 0.035, side + overhead 0.07 deg.
- Half-period interleaving of the two cameras (Golfzon style) changes errors by less than about 10% in all layouts when the offset is known. It doubles temporal sampling (useful for spin and for not missing the ball) without hurting the line fit.

### Inferences
- [INFERENCE] **Best same-side layout:** two cameras in the horizontal plane at +/-30 deg azimuth, 450 mm from the ball. Positions are about (X = +/-225 mm, Z = 390 mm), so baseline = 450 mm. It beats a 200 mm pair about 2.7x on random HLA, needs no overhead mount, and still has large surface overlap for spin.
- [INFERENCE] **Best for high-launch shots:** side + overhead, because the overhead camera keeps seeing the ball when it leaves the side ROI. A camera 450 mm directly above the ball would be in the path of the shaft, so it must be mounted high (longer lens) or moved to an elevated oblique position (45-60 deg).
- [INFERENCE] If the enclosure must be compact, choose B = 200-300 mm. Going from 100 to 300 mm improves HLA about 2.7x. Horizontal and vertical baselines have similar random error. They fail differently: horizontal pairs turn sync error into depth error, vertical pairs turn roll error into HLA error.
- [INFERENCE] Staggered cameras are the weakest use of a second camera for HLA, because depth still comes from radius. They are the best for speed and VLA (longest track). With overlapping fields they become a horizontal pair.
- [INFERENCE] Radius adds almost nothing to a working stereo pair (B=200: 0.186 to 0.183 deg) but is a good consistency check.
- [CALC] Mono radius drift is the real danger. If apparent radius changes by 0.25 / 0.5 / 1 px across a 162 mm track because of lighting, focus or blur, HLA shifts by 0.7 / 1.4 / 2.8 deg. Averaging does not remove it.
- [CALC] The repo's `data/calibration.json` shows this weakness. Per-sample focal length r*D/R from its five samples is 1105, 1329, 1223, 1219 and 1217 px; the stored 1218.5 is the mean. The +/-9% spread on two samples implies roughly 9% distance error at those points, which suggests integer radii and/or tape-measure error.

### Gaps
- No primary, modern source confirmed a universal "60-90 deg" rule. The recommendation here rests on my error model.
- My simple pair formula predicts larger errors than Luhmann's quoted Monte-Carlo values (about 2x at 1200 mm, about 4x at 300 mm, using f = 8 mm and 6 um pixels from his video-camera setup). I could not reconcile this, so my numbers may be conservative.
- No published accuracy found for a golf-ball stereo system at this exact scale.

## 2. Sphere projection: ellipse, centre bias and sub-pixel fitting

### Takeaway
At this geometry the ellipse-centre bias is up to 0.59 px at the ROI edge, larger than the target fitting noise. It is almost perfectly linear in image position, so it acts as a 0.2% scale error rather than noise. It is trivial to correct.

### Cited Findings
- A sphere images as an ellipse whose centre is displaced from the true centre along the major axis, away from the principal point. Correction: e = sqrt(a^2 - b^2) / sqrt(1 + (c/b)^2), moved towards the principal point (a, b semi-axes, c principal distance). The formula does not need the sphere radius — [Remote Sensing 13(16) 3269](https://mdpi.com/2072-4292/13/16/3269)
- In that study (50 mm radius sphere, 32 views) 3D error fell from about 3.5 mm to about 0.25 mm after correction — [same](https://mdpi.com/2072-4292/13/16/3269)
- Luhmann: sphere eccentricity can exceed 1 px in an SLR setup with 10 mm radius targets and must be compensated for high accuracy. In normal (parallel) stereo it mostly shifts X/Y; in convergent stereo it mainly shifts Z, and 3D errors are nearly twice as high — [Luhmann 2014](https://isprs-archives.copernicus.org/articles/XL-5/363/2014/isprsarchives-XL-5-363-2014.pdf)
- Published image precision for photogrammetric targets: better than 1/20 px for circular targets, with 1/50-1/100 px achievable — [Luhmann 2014](https://isprs-archives.copernicus.org/articles/XL-5/363/2014/isprsarchives-XL-5-363-2014.pdf)
- Spheres show blurred edges due to surface curvature, which reduces measurement accuracy — [Luhmann 2014](https://isprs-archives.copernicus.org/articles/XL-5/363/2014/isprsarchives-XL-5-363-2014.pdf)
- With known radius and calibrated intrinsics, a detected ellipse determines the 3D sphere position; one published method uses a rough estimate followed by numerical refinement — [Hajder et al. 2020](https://arxiv.org/pdf/2002.10217)

### Calculation for this rig [CALC]
Exact tangent-cone projection, Z = 450 mm, f = 1218.5 px. The published formula above reproduced these values to 0.001 px.

| Ball centre from principal point (px) | Centre bias (px) | Semi-major a | Semi-minor b |
|---|---|---|---|
| 50 | 0.11 | 57.88 | 57.84 |
| 100 | 0.23 | 58.03 | 57.84 |
| 150 | 0.34 | 58.27 | 57.84 |
| 200 | 0.45 | 58.61 | 57.84 |
| 262 (ball touching ROI edge) | 0.59 | 59.16 | 57.84 |

- Bias is about u * (R/Z)^2 = 0.225% of the off-axis distance. Uncorrected it reads speed about 0.2% high (0.16 m/s at 70 m/s) and leaves angles nearly unchanged.
- A circle fit at the ROI edge is ambiguous by up to 1.3 px in radius (a vs b). At 7.8 mm/px this is up to about 10 mm of depth if the fit follows the major axis. **For mono depth, use b or the full cone model, not a circle radius.**
- Naive r = fR/Z gives 57.77 px; the true on-axis value is 57.84 (0.11% effect, negligible).

### Inferences
- [INFERENCE] Recommended fit: threshold or template for a rough centre; cast 100-200 radial rays; find the sub-pixel gradient peak on each; reject outliers robustly; fit an ellipse or, better, fit the 3D sphere position directly to all edge points in both cameras.
- [INFERENCE] 0.1 px is a realistic best case and 0.3 px a conservative case for a dimpled, curved, unevenly lit ball. Simple Hough circles can be 0.5-1 px or worse.
- [INFERENCE] Lighting that darkens one limb moves the edge by the same sign in every frame. This mainly hurts absolute position and radius, less so velocity.

### Gaps
- I found no published sub-pixel precision measured specifically on golf balls with dimples. Measure it: image a static ball 100 times, then move it on a micrometer stage.

## 3. Calibration: intrinsics, extrinsics, target line and gravity

### Takeaway
Calibrate each camera's intrinsics first (ChArUco), then solve the pair extrinsics with intrinsics fixed, then refine with a ball or wand moved through the hitting zone. Validate against an independent known length or motion, because low reprojection error does not prove 3D accuracy.

### Cited Findings
- OpenCV recommends ChArUco corners over plain ArUco marker corners for calibration because they are more accurate — [OpenCV tutorial](https://docs.opencv.org/5.x/da/d13/tutorial_aruco_calibration.html)
- Common workflow: calibrate each camera separately, then stereo-calibrate with `CALIB_FIX_INTRINSIC`. One forum user saw 50 px error with a fix-intrinsics flag and 0.57 px without (anecdotal, possibly wrong inputs) — [OpenCV forum](https://forum.opencv.org/t/its-possible-to-do-cv2-stereocalibrate-with-charuco-board/2996)
- ChArUco intrinsic calibration reached about 0.115 px RMS over 23 views in one 2026 multi-camera study — [arXiv 2612.15574](https://arxiv.org/pdf/2612.15574) (search extract)
- Wand vs fused wand + chessboard bundle adjustment, cameras 3.7-6.6 m away — [Sensors 24(23) 7416](https://pmc.ncbi.nlm.nih.gov/articles/PMC11644320/):
  - Mean 3D error 2.33 mm (wand only) vs 2.14 mm (fused).
  - The fused result had a *higher* reprojection error (0.260 vs 0.231 px) but better 3D accuracy.
  - Authors advise an independent 3D ground-truth check, and adding a wand-length constraint only if the length is precisely measured.
- Patent precedent for a 3D fixture: 15 retro-reflective dots on three planes 1.5 in apart, coordinates pre-measured to 0.0001 in, with an optical level indicator on the fixture — [US 6,241,622](https://patents.google.com/patent/US6241622B1/en)

### Inferences
- [INFERENCE] **ROI cropping:** a hardware ROI (no binning or scaling) only shifts the principal point: cx' = cx - x_offset, cy' = cy - y_offset. Focal length and distortion coefficients do not change. Calibrate at full resolution, then subtract the offsets. Beware image flips: the repo calls `CameraFlipFrameBuffer` on Windows, which mirrors the row coordinate (cy' = H - 1 - cy).
- [INFERENCE] With a 640x280 ROI alone, cx, cy and distortion are weakly determined. Full-frame calibration is strongly preferred.
- [INFERENCE] Lock focus and aperture, and calibrate under the same 850/940 nm light used in play. Focal length and focus shift with wavelength.
- [INFERENCE] **Extrinsic accuracy:** 0.1 px at f = 1218 px is 0.005 deg per observation. 0.02-0.05 deg relative rotation after a good calibration is a reasonable planning range. This is not a published figure.
- [INFERENCE] **Target choice:** for 60-90 deg convergence, a flat board is seen obliquely by at least one camera. A golf ball on a thin stick, waved through the volume and bundle-adjusted, is visible from all directions and calibrates with the same detector used in play (apply the ellipse correction). Set scale with a measured bar holding two balls about 150-200 mm apart.
- [CALC] **Scale:** 0.1 mm error on a 200 mm bar = 0.05% = 0.035 m/s at 70 m/s.
- [CALC] **Target line:** whole-rig yaw error maps 1:1 into HLA. Two marks placed to 0.5 mm each give 0.14 deg at 300 mm separation and 0.04 deg at 1 m. Use a long alignment stick or laser line through the hitting zone; this error is often bigger than the stereo noise.
- [INFERENCE] **Gravity:** whole-rig roll/pitch error maps about 1:1 into VLA. Put a ChArUco board on a machinist-levelled plate, or image a plumb line in both cameras and define Y from it. A MEMS accelerometer works as a drift monitor after being zeroed against the plumb line.
- [INFERENCE] **Acceptance tests:** (1) ball on a linear stage at known steps; (2) ball rolled down a known straight rail; (3) free-fall drop, which checks gravity direction, time base and scale in one test (9.81 m/s^2 is known). Repeat a 2-ball bar check daily to catch bumped cameras.

### Gaps
- The OpenCV calib3d reference page returned HTTP 403, so stereoCalibrate guidance is from the tutorial and forum only.
- No source found quantifying sphere-target vs ChArUco extrinsic accuracy at about 0.5 m range.

## 4. Synchronisation and MindVision/HuaTeng SDK facts

### Takeaway
Use one external pulse generator to trigger both cameras and the strobe. Do not compute speed from `uiTimeStamp`: it has only 0.1 ms units. The SDK offers `CameraGetFrameTimeStamp` in microseconds, and a hardware trigger period is better still.

### Cited Findings
- `tSdkFrameHead.uiTimeStamp` is the frame acquisition time in **0.1 ms** units; `uiExpTime` is in microseconds — [CameraDefine.h, GitHub mirror](https://github.com/unnc-aim/Mindvision-SDK-For-Linux/blob/HEAD/include/CameraDefine.h); the same comment is in an independent [mvsdk.py copy](https://github.com/dddomodossola/nastroprint/blob/master/mvsdk.py) and in this repo's `camera/mvsdk.py` line 815
- `CameraGetFrameTimeStamp(hCamera, &L, &H)` returns the current frame's timestamp **in microseconds** as a 64-bit value (low/high words). `CameraRstTimeStamp` resets the acquisition timestamp to 0 — [CameraApi.h](https://github.com/unnc-aim/Mindvision-SDK-For-Linux/blob/HEAD/include/CameraApi.h). This repo's `mvsdk.py` already wraps both (lines 2164 and 2968)
- `CameraSetTriggerMode`: 0 = continuous, 1 = software trigger, 2 = hardware trigger. `CameraSetTriggerCount` sets frames per trigger, default 1 — [CameraApi.h](https://github.com/unnc-aim/Mindvision-SDK-For-Linux/blob/HEAD/include/CameraApi.h)
- External trigger delay (`CameraSetExtTrigDelayTime`) and debounce (`CameraSetExtTrigJitterTime`) are both in microseconds, default 0 — [CameraApi.h](https://github.com/unnc-aim/Mindvision-SDK-For-Linux/blob/HEAD/include/CameraApi.h)
- Strobe output (`CameraSetStrobeMode`) — [CameraApi.h](https://github.com/unnc-aim/Mindvision-SDK-For-Linux/blob/HEAD/include/CameraApi.h):
  - AUTO: the strobe signal is generated automatically during exposure after a trigger.
  - MANUAL: strobe fires after a set delay (`CameraSetStrobeDelayTime`, us) for a set width (`CameraSetStrobePulseWidth`, us).
  - Also constant high or constant low. Polarity is settable, default active high.
- Patent timing targets: inter-image time known to within 10 us, preferably 5 us, in one embodiment 3 us — [US 10,668,350](https://patents.google.com/patent/US10668350B2/en)

### Calculations [CALC]
Speed error from 0.1 ms timestamp quantisation at 70 m/s, 1300 fps (simulated, least-squares slope):

| Frames used | RMS error | Worst case |
|---|---|---|
| 2 | 4.5 m/s | 6.9 m/s |
| 3 | 2.1 m/s | 2.7 m/s |
| 4 | 0.9 m/s | 2.7 m/s |
| 6 | 0.55 m/s | 0.74 m/s |

With 1 us timestamps over 4 frames this falls by roughly 100x, below 0.03 m/s. **This is the largest avoidable speed error in the current code**, which divides `uiTimeStamp` by 10000 in `camera/MVSCamera.py`.

Sync error between cameras at 70 m/s: ball moves 0.07 mm per us.

| Offset | Ball travel | Note |
|---|---|---|
| 1 us | 0.07 mm | negligible |
| 10 us | 0.7 mm | about 1.9 px |
| 100 us | 7 mm | about 19 px |
| 385 us (half a frame, worst free-running case) | 27 mm | unusable without modelling |

Effect of a *constant, unmodelled* 10 us offset:

| Layout | Depth shift mm | Speed error m/s | HLA error deg | Largest residual px |
|---|---|---|---|---|
| Horizontal B=100 | -3.1 | 0.48 | 0.00 | 0.25 |
| Horizontal B=200 | -1.5 | 0.23 | 0.00 | 0.32 |
| Vertical B=200 | -0.4 | 0.07 | 0.00 | 0.90 |
| Side + overhead 450 | 0.0 | -0.04 | -0.02 | 1.10 |
| Convergent 60 deg | -0.6 | 0.10 | 0.00 | 0.33 |

(VLA shifts are 0.03 deg or less, except 0.08 deg for side + overhead. At 100 us multiply by about 10.)

### Inferences
- [INFERENCE] A constant offset is mostly a position shift, not a direction error. Vertical and orthogonal layouts expose it as a residual, so the offset can be solved as a seventh fit parameter. A horizontal pair hides it as false depth, so it needs real hardware sync.
- [INFERENCE] Target: under 5 us offset and under 1 us jitter. A microcontroller timer driving both trigger inputs achieves this easily. Software triggering over USB has millisecond-class, variable latency and should not be used for pairing.
- [INFERENCE] Suggested wiring: MCU timer at the frame rate -> both cameras (mode 2, rising edge, debounce 0) and -> LED driver with its own delay and width. Pair frames by trigger count, take dt from the MCU clock, and use the microsecond timestamps to detect dropped frames.
- [INFERENCE] Verify sync once: point both cameras at an LED lit for 1-2 us and sweep its delay, or film a fast-spinning disc.

### Gaps
- The header does not state the *accuracy* or clock drift of the microsecond timestamp, whether it marks exposure start or end, or whether it is taken in the camera or the host. Test it against a signal generator.
- I found no official MindVision page for trigger-input latency or for the maximum rate in hardware-trigger mode at 640x280. Many sensors run slower when triggered than free-running; confirm on the actual model.
- The header copies are GitHub mirrors of the vendor SDK, not a vendor download page. Check the version installed on the machine.

## 5. Illumination, motion blur and eye safety

### Takeaway
Keep effective exposure at or below about 5 us (1 px blur at 70 m/s) by pulsing IR LEDs inside a slightly longer camera exposure. At 1300 fps the duty cycle is only about 0.65%, so LEDs can be overdriven hard while average irradiance stays low.

### Cited Findings
- Design rule: blur of 1 px or less, achieved by shortening the shutter, the strobe, or both — [TI SSZT704](https://ti.com/document-viewer/lit/html/SSZT704) (search extract)
- Patent preferences — [US 10,668,350](https://patents.google.com/patent/US10668350B2/en):
  - Camera exposure below 80 us, preferably below 20, most preferably below 10 us.
  - Frame rate above 500 fps, preferably above 1500, most preferably above 5000 fps.
  - Flash duration about 100 us or less, preferably 50, in one embodiment 30 us.
- Older two-image strobe systems space flashes about 800 us apart — [US 6,241,622](https://patents.google.com/patent/US6241622B1/en). Another design uses 900-1100 us, with the first flash 25-50 us after impact as most preferred — [US 8,872,914](https://patents.google.com/patent/US8872914B2/en)
- LED strobe patent: flash adjustable from 1 us to continuous, flash spacing from 1 us, 24 lensed LEDs at about +/-12 deg, with **crossed polarisers** on LEDs and cameras to suppress glare — [US 12,382,156](https://patents.google.com/patent/US12382156B2/en)
- PiTrac (DIY) uses the slow-camera, multi-strobe approach: IMX296 global shutter, native 232 fps, with several strobed ball images in flight — [PiTrac camera docs](https://pitraclm.github.io/PiTrac/camera/cameras.html)
  - Its pulse train is sent over SPI at a default 115200 baud with 1 "on" bit — [configurations.json](https://github.com/PiTracLM/PiTrac/blob/main/Software/web-server/configurations.json). A code comment says each bit is about 5 us — [pulse_strobe.cpp](https://github.com/PiTracLM/PiTrac/blob/main/Software/LMSourceCode/ImageProcessing/pulse_strobe.cpp). [CALC] 1/115200 s is 8.7 us, so the comment and the default do not match.
  - V2 connector board enforces a 10% duty cycle for thermal protection — [PiTrac errata](https://pitraclm.github.io/PiTrac/errata.html) (search extract)
- **Eye safety:** LEDs are assessed under IEC 62471, not the laser standard. For IR emitters the cornea/lens limit dominates: 100 W/m^2, equal to 4 W/sr at the 0.2 m measurement distance. Retinal thermal and blue-light limits are not limiting above 850 nm. Arrays need care, and the final product must be assessed, not just the LED — [Vishay 81935, rev. Nov 2021](https://www.vishay.com/docs/81935/eyesafe.pdf)

### Calculations [CALC]
Blur at 2.71 px/mm:

| Pulse | 40 m/s | 70 m/s | 85 m/s |
|---|---|---|---|
| 1 us | 0.11 px | 0.19 px | 0.23 px |
| 2 us | 0.22 | 0.38 | 0.46 |
| 5 us | 0.54 | 0.95 | 1.15 |
| 10 us | 1.1 | 1.9 | 2.3 |
| 20 us | 2.2 | 3.8 | 4.6 |
| 50 us | 5.4 | 9.5 | 11.5 |

- Pulse for 1 px blur: 5.3 us at 70 m/s, 4.3 us at 85 m/s.
- Duty cycle: 5 us x 1300 Hz = 0.65%. For the 100 W/m^2 average cornea limit alone, peak radiant intensity could reach about 4 / 0.0065 = 615 W/sr. This is a single-criterion bound, not a safety clearance: pulsed retinal limits must also be checked.

### Inferences
- [INFERENCE] Blur is symmetric along the path, so it barely biases the centre (the reported position is mid-pulse). It does lengthen the ball along the path, so it corrupts radius depth and smears dimples for spin.
- [INFERENCE] **High-fps vs multi-strobe:** the existing 1300 fps camera already gives one clean ball per frame, so multi-exposure is unnecessary. Multi-strobe suits slow high-resolution sensors but causes overlapping balls at low speed, accumulated background, and harder matching.
- [INFERENCE] **Wavelength:** 850 nm gives more signal on silicon sensors than 940 nm; 940 nm is invisible and faces less sunlight. Use a matching band-pass filter (about 25-50 nm wide) on both cameras. Filter bandwidth must allow for angle shift and LED temperature shift.
- [INFERENCE] **Ring/coaxial vs side light:** near-axis light gives an even, full limb (best for centre and radius) but flat dimples. Low-angle side light gives dimple shadows (good for spin) but a dark limb that biases the circle fit. A compromise is two or more lights 20-40 deg off axis on opposite sides, with crossed polarisers, plus a dark matt background. Or alternate ring and side light on successive frames.
- [INFERENCE] In a two-camera rig, each camera's light is a side light for the other. Fire all lights together and check that neither camera sees an LED directly, especially in 60-90 deg layouts.
- [INFERENCE] Gate the strobes: run low power while waiting for the ball and full power only when armed. This helps heat and eye exposure.

### Gaps
- No quantitative source found comparing coaxial and side lighting for golf-ball dimples. Test both.
- Allowed duty cycle and pulse-current ratings depend on the LED; take them from its data sheet.
- I did not obtain the IEC 62471 text itself, so pulsed retinal limits are not calculated here.

## 6. Triggering

### Takeaway
With a 1300 fps camera and a ring buffer, image-based motion detection in the ROI is sufficient. Sound, light-gate or radar triggers are needed mainly by slow or strobe-limited systems.

### Cited Findings
- Microphone for impact sound, or a light beam and sensor broken by ball or club — [US 12,382,156](https://patents.google.com/patent/US12382156B2/en)
- Radar + microphone together: the strobe and camera start only if Doppler shows motion above a threshold (e.g. 20 mph) *and* an impact sound is heard, which reduces false triggers — [US 7,292,711](https://patents.google.com/patent/US7292711B2/en)
- Low-rate ready mode (about 30 fps) switching to high-rate play mode when the ball is set — [US 10,045,008](https://patents.google.com/patent/US10045008B2/en)

### Calculations [CALC]
| Trigger | Delay | Ball travel at 70 m/s |
|---|---|---|
| Microphone 0.5 m from ball (343 m/s) | 1.46 ms | 102 mm |
| Microphone 0.15 m from ball | 0.44 ms | 31 mm |
| One camera frame | 0.77 ms | 54 mm |
| IR gate, electronics about 10 us (assumed) | 0.01 ms | 0.7 mm |

The usable track is about 194 mm (640 px minus one ball diameter). A microphone at 0.5 m without a pre-trigger buffer loses half of it.

### Inferences
- [INFERENCE] Recommended: both cameras run continuously from the common trigger into a ring buffer of 50-100 frames. A small patch at the ball's rest position is checked each frame; when the ball leaves, freeze the buffer. Frames before impact (club) come for free.
- [INFERENCE] Add a microphone as a confirmation signal to reject waggles and practice swings, not as the timing source.

### Gaps
- No published false-trigger rates found for any method.

## 7. Recommended build order

### Takeaway
Fix timing first, then add the second camera with wide convergence, then calibrate with a moving ball.

### Cited Findings
- All supporting sources are cited in sections 1-6.

### Inferences
1. Replace `uiTimeStamp` with `CameraGetFrameTimeStamp` (us) or the hardware trigger period. No new hardware.
2. Replace circle radius with a sub-pixel edge fit plus the sphere/ellipse model.
3. Add camera 2. Default: horizontal, +/-30 deg azimuth, 450 mm from the ball, baseline about 450 mm. Alternative if wedges matter most and a mount exists: side + high overhead. Compact fallback: B = 200-300 mm.
4. Drive both cameras and LEDs from one MCU timer; LED pulse 3-5 us.
5. Increase ROI height for high-launch clubs, accepting a lower frame rate, or offset the aim so the ball starts at the bottom of the frame.
6. Calibrate: ChArUco full-frame intrinsics -> fixed-intrinsic stereo -> ball-wand bundle adjustment -> plumb line and 1 m target line -> drop test.

Expected result with 0.3 px and 0.05 deg extrinsics [CALC, Table 2]: about 0.06 m/s speed, 0.08 deg VLA, 0.08 deg HLA for the 60 deg pair, before adding target-line error (0.04-0.14 deg) and gravity error. These are model values under ideal noise assumptions. Validate on the rig before quoting them as a specification.

### Gaps
- Occlusion by the club head just after impact was not modelled. It affects an oblique camera looking from behind the ball (X = -225 mm) the most.
- Depth of field at 450 mm with the actual lens aperture was not checked; convergent layouts see a larger range of ball distances.
