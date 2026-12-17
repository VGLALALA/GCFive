# Camera measurement of golf club delivery (face angle, dynamic loft, lie, path, attack angle, speed, impact location)

Evidence tags used below:
- **[PR]** peer-reviewed or conference paper, full text read.
- **[PR-excerpt]** peer-reviewed, but only search excerpts were readable because the host refused the fetch. Verify before quoting.
- **[MFR]** manufacturer statement.
- **[PATENT]** claim in a patent, not independently tested.
- **[CALC]** my own calculation, listed only under Inferences.

State as of 16 December 2026.

## 1. How do marker-based methods work, and what accuracy is published?

### Takeaway
Three or more non-collinear dots on (or rigidly calibrated to) the face define the face plane. Stereo triangulation plus a short extrapolation to first contact is the proven method. The best published repeatability is about 0.2 deg for face angle and 0.5 deg for loft, from lab systems on a robot. I could not obtain a peer-reviewed absolute face-angle error for any commercial unit.

### Cited Findings

**What each marker count provides**
- GCQuad with 4 markers outputs speed, smash, attack angle, path, face angle, loft and lie. With 1 marker it outputs only speed, smash, attack angle and path. [MFR] — [GCQuad User Manual](https://golf.foresightsports.com/sites/default/files/files/GCQuad_User_Manual.pdf)
- GCQuad 4-dot layout: two level dots near the outer ends of the score lines (their midpoint defines the horizontal face centre), plus two dots on the toe at the top and bottom of the strike zone. The single dot goes high and near the horizontal centre. [MFR] — [GCQuad User Manual](https://golf.foresightsports.com/sites/default/files/files/GCQuad_User_Manual.pdf)
- The GCQuad stands about 22 in (56 cm) from the hitting area. [MFR] — [GCQuad User Manual](https://golf.foresightsports.com/sites/default/files/files/GCQuad_User_Manual.pdf)
- Uneekor EYE XO (overhead) uses one bar sticker and one dot sticker on the face, in line with the grooves, 2-2.4 in apart on the driver. The guide warns that club data cannot be read if the ball covers either sticker. [MFR] — [EYE XO Sticker Guide](https://cdn.shopify.com/s/files/1/1422/0784/files/EYEXO_Sticker_Guide.pdf)

**Stereo algorithm, as described in patent US8951138B2 (WAWGD)** [PATENT] — [US8951138B2](https://patents.google.com/patent/US8951138B2/en)
- Two or more calibrated cameras sit ahead of the ball, with lights around the lenses. At least 3 face markers are needed; 4 are preferred (TOE TOP, TOE, TOE BOTTOM, HEEL).
- Markers are retro-reflective with a matte black ring to separate them from specular glare.
- Dots are identified by geometric rules: the HEEL-TOE line is the longest and nearly horizontal, one dot lies above it and one below, and all are roughly coplanar.
- The face plane is fitted through the triangulated dots. HEEL-TOE gives lie and the vertical centre. Wider vertical dot spacing improves the result.
- Impact location: locate the ball in 3D from its outline, smooth marker tracks with polynomials, then find the moment when the face-plane-to-ball-centre distance equals the ball radius.
- A tilt gauge references the result to gravity. The patent gives no accuracy figure.

**Single camera (PnP type), patent US7744480B2 (Acushnet)** [PATENT] — [US7744480B2](https://patents.google.com/patent/US7744480B2/en)
- Four or more retroreflective markers on head and shaft (rear, top toe, top heel, shaft), each 0.15-0.25 in across and about 1 in or more apart. A removable 3-marker jig on the face calibrates marker-to-face geometry.
- Two exposures about 800 microseconds apart, with 10-100 microsecond flashes, triggered within about 6 in of the ball.
- Stated goals: angles within 1-3 deg and impact location within 0.10-0.25 in. Its table lists values such as +/-2 deg and +/-0.5 deg without clearly explaining the difference.

**Peer-reviewed lab systems**
- Ellis et al. 2010 [PR]: two cameras at 5,000 fps, 1/30,000 s shutter, 0.36 m away, tilted 30 deg, viewing about 30 mm either side of impact. Three dots on the face define the plane. A pre-built 3D point cloud of all head markers lets hidden points be reconstructed. Generic system point accuracy is quoted as 0.01-0.05 mm; no face-angle error is reported. — [Ellis et al.](https://people.stfx.ca:443/smackenz/Courses/DirectedStudy/Articles/Ellis%202010%20Development%20of%20a%20method%20for%20monitoring%20clubhead%20path%20and%20orientation%20through%20impact.pdf)
- The same paper found the face closing by up to 2.9 deg over the pre-impact window, and toe-heel speed differences up to 5.7 m/s. It warns that a flat plane is inaccurate toward toe and heel because driver faces are curved. [PR] — [Ellis et al.](https://people.stfx.ca:443/smackenz/Courses/DirectedStudy/Articles/Ellis%202010%20Development%20of%20a%20method%20for%20monitoring%20clubhead%20path%20and%20orientation%20through%20impact.pdf)
- Corke et al. 2021 [PR]: three 1,000 Hz cameras, three markers on the head and one on the ball, calibration residual 0.22 mm. The face plane is calibrated relative to the head markers, then extrapolated from the last frame to a sub-frame impact time. At 90 mph the head moves about 4 cm per frame at 1,000 Hz, so late ground contact is missed. — [Corke et al. 2021](https://pure.ulster.ac.uk/ws/files/89304055/JSET_19_0012R2_SEP_rev_ESW_KJ_PURE.pdf)
- Robot validation of that system (5- and 9-iron), as standard deviations: speed <=0.5 mph, face angle <=0.2 deg, path <=0.2 deg, effective loft <=0.5 deg, attack angle <=0.1 deg, effective lie <=0.3 deg. Impact position had SD <=0.6 mm, but vertical impact was offset by up to 4 mm against impact tape. This is repeatability, not absolute accuracy. [PR-excerpt] — [Corke et al., "A novel system for tracking iron golf clubheads"](https://core.ac.uk/download/287023305.pdf)
- PING [PR]: 8 Vicon cameras at 720 fps, 4 head markers (driver) or 3 (iron, wedge), a removable face cluster for calibration, and a five-point extrapolation to contact. — [Wood et al. 2018](https://mdpi-res.com/proceedings/proceedings-02-00249/article_deploy/proceedings-02-00249.pdf)

**Commercial units against a reference**
- Leach et al. 2017 compared TrackMan Pro IIIe and Foresight GC2+HMT with an optical benchmark. Agreement was clearly stronger for ball parameters than for clubhead parameters; caution was advised for clubhead orientation. [PR-excerpt] — [Leach et al.](https://repository.lboro.ac.uk/articles/How_valid_and_accurate_are_measurements_of_golf_impact_parameters_obtained_using_commercially_available_radar_and_stereoscopic_optical_launch_monitors_/9562799/files/17195102.pdf)
- Rapsodo MLM2PRO against GCQuad over 1,021 shots: mean absolute error 1.05 deg for attack angle and 1.19 deg for path. [MFR; GCQuad is itself not ground truth] — [Rapsodo](https://rapsodo.com/blogs/golf/mlm2pro-vs-foresight-gcquad-clubdata)

### Inferences
- **[CALC] Noise-only pose error.** Linearised covariance for a GCQuad-like 4-dot layout (30 mm span), 12 deg loft, camera 56 cm away, 0.25 mm/pixel, 0.3 px centroid noise. "Azimuth" is the camera angle away from the target line, as seen in front of the face. Values are SD in degrees, face / loft.

| Camera azimuth | One camera (PnP) | Stereo, 150 mm baseline |
|---|---|---|
| ~0 (straight on) | 5.9 / 7.0 | 0.62 / 1.00 |
| 30 | 0.49 / 0.44 | 0.18 / 0.31 |
| 50 | 0.26 / 0.29 | 0.11 / 0.20 |
| 70 | 0.16 / 0.23 | 0.09 / 0.16 |

- At 0.1 px noise these values fall to one third. They are lower bounds: they exclude calibration, dot placement, blur, glare, dot foreshortening, extrapolation and the planar-PnP two-solution ambiguity.
- The useful lesson is that a straight-on single camera is the worst case for plane tilt, because tilt changes the image only to second order. An oblique view at 30-70 deg is far better.
- Systematic errors will dominate. Dots stuck on by hand do not need precise positions for the plane normal, provided they are triangulated in stereo. A single camera does need the exact dot geometry, so each club must be calibrated or a printed rigid template used.
- **[CALC] Extrapolation.** If the 2.9 deg closure in Ellis took place over about 30 mm at 45 m/s, the closure rate is roughly 4,000 deg/s, so a 0.1 ms timing error gives about 0.4 deg. (The paper's text says "30 ms" for the plot window, but its method section says 30 mm; I assume mm.)
- **[CALC] Frame rate.** At 45 m/s the head moves 45 mm per frame at 1,000 fps, 20 mm at 2,300 fps and 9 mm at 5,000 fps. Blur is 0.45 mm at 10 microseconds exposure. Two to four strobed exposures within the last 100 mm are an alternative to a high frame rate.

### Gaps
- Leach et al. numeric limits of agreement for face angle, loft and lie: both repositories refused automated access (HTTP 403).
- No GCQuad face-angle tolerance was found, neither from the manufacturer nor independently.

## 2. How do markerless methods work?

### Takeaway
Markerless club data exists commercially, but published evidence is thin. The only numeric claim I found is under 1 deg RMS from fitting a pre-scanned 3D club model, in a Rapsodo patent. I found no peer-reviewed or open-source markerless face-angle method with validated error.

### Cited Findings
- **3D model registration** [PATENT]: the head is scanned beforehand with structured light. A stereo pair behind the golfer then fits the model to the shaft/hosel segment and the silhouette in both views. Claimed RMS error is under 1 deg, also for lie. — [US11583746B2, Rapsodo](https://patents.google.com/patent/US11583746B2/en)
- In that design the impact instant is estimated from the ball's constant post-impact speed, at a claimed 0.1 ms level, and bulge/roll is corrected from the 3D model. [PATENT] — [US11583746B2](https://patents.google.com/patent/US11583746B2/en)
- **Deep learning** [PATENT application, listed as abandoned]: a network takes a radar time-frequency image plus motion data from camera images and outputs club speed, face angle and impact location. The portion I read describes neither the training set nor any network accuracy. — [US20230364468A1, Rapsodo](https://patents.google.com/patent/US20230364468A1/en)
- **Trackman iO** (overhead) uses radar plus a camera at up to 4,600 fps. The specification page gives no tolerance for face angle, loft or impact location. [MFR] — [Trackman tech specs](https://www.trackman.com/golf/launch-monitors/tech-specs)
- **Keypoint research** is about the swing, not the face: GolfPose estimates golfer-plus-club 3D pose. [PR-excerpt] — [GolfPose, ICPR 2024](https://minghanlee.github.io/papers/ICPR_2024_GolfPose.pdf)
- A 2026 preprint uses a YOLO11 clubhead detector fine-tuned on 700 labelled frames with a Kalman/RTS tracker, on ordinary single-camera video. [Preprint, excerpt; not peer-reviewed] — [arXiv 2611.11515](https://arxiv.org/pdf/2611.11515)
- **Open source**: PiTrac documents ball speed, angles and spin, with no face-angle feature found. — [PiTrac](https://pitraclm.github.io/PiTrac). OpenFlight is radar-based with experimental club path. [excerpt] — [OpenFlight](https://github.com/jewbetcha/openflight)

### Inferences
- **[CALC] Leading-edge or topline from overhead.** The angle error is roughly end-to-end edge error divided by edge length. On a 70 mm edge, 0.5 mm gives 0.4 deg and 1 mm gives 0.8 deg; on 40 mm they give 0.7 and 1.4 deg. Random pixel noise averages out; edge curvature, shadows and choosing the wrong edge do not.
- A top view of one edge gives its heading, not the face normal. On a lofted club, lie error (toe up/down) changes face angle independently of that heading, so loft and lie are still needed.
- The edge-to-face offset differs per club. A practical fix is to store, for each club, an address image with the face squared to a reference, then measure rotation relative to it.
- Grooves are a natural line target for irons from the front. They give in-plane direction (lie) well, but face yaw only through perspective or stereo. Driver faces often lack central grooves.
- For DIY, CAD or scan fitting is feasible only for a small fixed set of clubs. Stickers are the cheap way to generate training labels for a later markerless network.

### Gaps
- I found no patent or paper describing a ceiling camera deriving face angle from leading edge or topline, and no independent sticker-versus-stickerless test.
- Uneekor EYE XR and similar products are sold as sticker-free; I found no validated accuracy for them.

## 3. Can face angle and dynamic loft be inferred from path, launch direction and spin axis?

### Takeaway
Yes for centred strikes, with the right launch ratio, and face angle is much better determined than path. The popular 85/75 split is higher than PING's measured horizontal values (76% driver, 69% 7-iron, 61% wedge). Off-centre hits break the spin-axis route, especially with a driver. Without club data, club speed, path, attack angle and impact location cannot all be separated.

### Cited Findings

**Launch ratio: how far the ball starts from path toward face**

| Source | Driver | Mid-iron | Wedge |
|---|---|---|---|
| PING players, horizontal (95% CI) [PR] | 76 +/-8% | 69 +/-3% (7-iron) | 61 +/-7% (58 deg) |
| PING players, vertical toward dynamic loft [PR] | 83 +/-8% | 81 +/-5% | 72 +/-6% |
| PING robot, horizontal [PR] | - | 63 +/-4% | - |
| Titleist, citing TrackMan [MFR] | 85% | 75% | - |

- Sources: [Wood et al. 2018](https://mdpi-res.com/proceedings/proceedings-02-00249/article_deploy/proceedings-02-00249.pdf); [Titleist](https://www.titleist.com/learning-lab/performance/golf-club-path)
- The PING player values use only strikes within 0.25 in of face centre and face-to-path of at least 1.5 deg, because small denominators make the ratio unstable. The horizontal ratio scatters more than the vertical one. [PR] — [Wood et al. 2018](https://mdpi-res.com/proceedings/proceedings-02-00249/article_deploy/proceedings-02-00249.pdf)
- Earlier results it reviews: 65% (Cochran and Stobbs), 62% (Sweeney et al., driver), 68% vertical (McCloy et al., irons). [PR] — [Wood et al. 2018](https://mdpi-res.com/proceedings/proceedings-02-00249/article_deploy/proceedings-02-00249.pdf)
- A Hertzian contact model with friction shows the ratio falling steadily with loft when friction exceeds 0.3. Sled-test friction was 0.40 for a urethane ball and 0.35 for Surlyn. Off-centre hits were not modelled. [PR] — [Henrikson et al. 2020](https://mdpi.com/2504-3900/49/1/27)

**5-iron regression, 1,127 shots, 96 golfers** [PR] — [Corke et al. 2021, Table 2](https://pure.ulster.ac.uk/ws/files/89304055/JSET_19_0012R2_SEP_rev_ESW_KJ_PURE.pdf)
- Horizontal launch = -0.58 + 0.59 x face + 0.28 x path - 0.050 x horizontal impact (mm); R2 = 0.86.
- Vertical launch (thin shots removed) = 6.05 + 0.49 x effective loft + 0.46 x attack angle + 0.182 x vertical impact (mm); R2 = 0.71.
- Spin axis changes 1.54 deg per degree of face-to-path, but R2 is only 0.59.
- Impact location mattered less for irons than for drivers. The authors still say it should be included, and that thin strikes must be detected.

**Off-centre driver hits**
- Because of bulge and roll, a strike 10 mm toward the toe has a face angle 2 deg more open than at face centre; 10 mm low has 2 deg less dynamic loft. TrackMan reports face angle at the impact point, not at face centre. [MFR] — [Trackman club data definitions](https://www.trackman.com/blog/golf/club-data-definitions)
- Driver path measured at the face centre is about 3 deg more outside-in than at the centre of gravity, which sits 25-50 mm behind the face. [MFR] — [Trackman club data definitions](https://www.trackman.com/blog/golf/club-data-definitions)
- Toe hits start right but curve left, and heel hits the reverse (right-handed). [Secondary, qualitative] — [Plugged In Golf](https://pluggedingolf.com/ball-flight-laws-5-gear-effect/)
- Ellis et al. state that radar systems obtained clubhead orientation from an impact model rather than by direct measurement. This is a 2010 statement and predates camera-assisted radar. [PR] — [Ellis et al.](https://people.stfx.ca:443/smackenz/Courses/DirectedStudy/Articles/Ellis%202010%20Development%20of%20a%20method%20for%20monitoring%20clubhead%20path%20and%20orientation%20through%20impact.pdf)

### Inferences
**Inversion formulas** (r = launch ratio toward face, HLA = horizontal launch angle, SL = spin loft, phi = spin-axis tilt)
- Path measured: face = (HLA - (1 - r) x path) / r.
- No club measurement: face-to-path is about SL x tan(phi), so face = HLA + (1 - r) x SL x tan(phi), and path = HLA - r x SL x tan(phi).

**[CALC] Error propagation**

| Quantity | Driver (r 0.76, SL 12) | 7-iron (r 0.69, SL 28) | 58 deg wedge (r 0.61, SL 45) |
|---|---|---|---|
| Face error per 1 deg HLA error (path known) | 1.32 | 1.45 | 1.64 |
| Face error per 1 deg path error | -0.32 | -0.45 | -0.64 |
| 5 deg spin-axis error, ball-only: face / path | 0.25 / -0.80 | 0.76 / -1.69 | 1.54 / -2.40 |
| 10 deg spin-axis error, ball-only: face / path | 0.51 / -1.61 | 1.53 / -3.41 | 3.09 / -4.84 |

- SL values are nominal assumptions, not measurements.
- **Face angle is the robust output of a ball-only system, and path is the fragile one.** For a driver, launch direction alone is already close to face angle.
- An error of 0.08 in r at 4 deg face-to-path shifts the driver face estimate by about 0.4-0.5 deg.
- The simple D-plane predicts about 2.0 deg of axis tilt per degree face-to-path at SL 28, against 1.54 measured on the 5-iron. So fit the coefficient empirically instead of relying on the geometry alone.
- With a 5-iron, a 10 mm horizontal miss moves launch by 0.5 deg, which becomes about 0.85 deg of face error if ignored.
- With a driver, gear effect can flip the sign of the inferred face-to-path. A toe strike that draws looks like a closed face-to-path even when the face was open to path. Ball data cannot reveal this.

**Counting unknowns without club data.** The ball gives about five useful numbers: speed, two launch angles, backspin and sidespin. The delivery has at least eight unknowns: club speed, path, attack angle, face angle, loft, two impact coordinates and friction, plus club mass properties. A solution requires assuming a centred hit, fixed friction and a club-specific smash factor. It should be labelled "estimated".

**Dynamic loft** from ball data can be estimated as attack angle + (vertical launch - attack angle) / 0.83 for a driver, 0.81 for a 7-iron and 0.72 for a wedge. Attack angle then has to be measured or assumed.

### Gaps
- No measured spin-axis shift per millimetre off-centre for drivers was obtained.
- In the extracted Corke table, the spin-axis coefficients for impact location are inconsistent (-.011 horizontal against a standardised value of -.166), so I do not quote them as reliable. Check the published version.
- No paper was found that reports the error of inferred face angle against measured face angle for ball-only systems.

## 4. Which camera positions can see the face just before impact?

### Takeaway
Only cameras ahead of the ball plane (front-oblique, or overhead and forward, looking back) see the face itself. The ball hides the strike zone in the last moments, so dots belong toward the toe and perimeter. A camera behind the ball sees the back of the head, so face angle there requires a calibrated head model.

### Cited Findings
- Stereo cameras for face-dot tracking are placed ahead of the ball. Extra markers on head, hosel or shaft can fill in when face markers are hidden. [PATENT] — [US8951138B2](https://patents.google.com/patent/US8951138B2/en)
- From overhead, the ball can cover a face sticker, and club data is then lost. [MFR] — [EYE XO Sticker Guide](https://cdn.shopify.com/s/files/1/1422/0784/files/EYEXO_Sticker_Guide.pdf)
- From behind the golfer, the system sees the back of the club head and needs 3D registration. [PATENT] — [US11583746B2](https://patents.google.com/patent/US11583746B2/en). The head also hides the ball, so impact time cannot be seen directly. [PATENT] — [US20230364468A1](https://patents.google.com/patent/US20230364468A1/en)
- A bird's-eye view works for horizontal face angle: PING used a mirror and a 9,000 fps camera tracking two markers parallel to the face. One pixel equalled 0.30 deg of face angle and 0.15 deg of launch angle. [PR] — [Wood et al. 2018](https://mdpi-res.com/proceedings/proceedings-02-00249/article_deploy/proceedings-02-00249.pdf)
- Image systems are limited to parts of the clubhead in camera view, unless a full marker model is used. [PR] — [Ellis et al.](https://people.stfx.ca:443/smackenz/Courses/DirectedStudy/Articles/Ellis%202010%20Development%20of%20a%20method%20for%20monitoring%20clubhead%20path%20and%20orientation%20through%20impact.pdf)

### Inferences

| View | Sees | Good for | Main occlusion or weakness |
|---|---|---|---|
| Side-on, exactly 90 deg to target line | Toe end; face is edge-on | Speed, attack angle, rough loft from toe profile | Face invisible; path and face angle are along the optical axis |
| Side, moved forward and looking back 30-70 deg from the target line | Face, obliquely | Full pose with dots; same view also sees ball launch | Ball hides heel/centre dots in the last centimetres; glare; foreshortened dots at high azimuth |
| In front, near target line | Whole face | Impact location, lie | In the ball's flight path, needs protection or a mirror; weakest for tilt with one camera |
| Overhead, above or slightly ahead of the ball | Topline, crown, some face on lofted clubs | Path, face heading, horizontal launch | Driver crown hides the face from directly above; poor for attack angle and loft; ball hides the low centre |
| Behind the ball, down the line | Back of head, shaft | Path, shaft and lie | Face not visible; head hides ball and contact |

- Two complementary views, one front-oblique and one overhead-forward, constrain both face yaw and loft. In my noise model, adding an elevated forward camera improved the straight-on case from 5.9 to about 0.2 deg of face SD at 0.3 px.

### Gaps
- No published study compares these positions quantitatively for face angle.

## 5. What accuracy is needed, and what does a 1 degree error do?

### Takeaway
One degree of face error moves start direction by about 0.6-0.8 deg and also changes curvature. For a driver that totals roughly 16 yards at 300 yards. A sensible target is <=0.5 deg for useful feedback, and 1 deg as the limit for a "trend only" display.

### Cited Findings
- One degree of face-to-path at 300 yards produces 12 yards of curve. [MFR-published coach quote] — [Trackman, Face to Path](https://www.trackman.com/blog/face-to-path)
- A 10 deg spin axis gives about 15 yards of curve on an optimised 200-yard shot. [MFR, excerpt] — [Trackman, Spin Axis](https://www.trackman.com/blog/spin-axis)
- A 2 deg change in face angle can put a shot in the rough at 200 yards. [PR, citing Cochran and Stobbs] — [Ellis et al.](https://people.stfx.ca:443/smackenz/Courses/DirectedStudy/Articles/Ellis%202010%20Development%20of%20a%20method%20for%20monitoring%20clubhead%20path%20and%20orientation%20through%20impact.pdf)
- A side-viewing camera measured ball side angle with a mean error of 1.1 deg, against 0.5 deg for launch angle, on an older two-image launch monitor (n = 60). [PR] — [Sweeney et al. 2009](https://ojs.ub.uni-konstanz.de/cpa/article/view/3137/2916)

### Inferences
- **[CALC] Driver, 300 yards, 1 deg face change with fixed path:** start direction 0.76 deg = about 4 yards, plus about 12 yards of curve in the same direction = about 16 yards.
- **[CALC] 7-iron, 170 yards:** start 0.69 deg = about 2 yards, plus about 2-2.5 yards of curve = about 4-5 yards.
- Horizontal launch accuracy limits any inferred face angle. A 1.1 deg side-angle error alone gives about 1.5 deg of face error, which is not useful. Horizontal launch needs to be within about 0.3 deg.
- Absolute alignment to the target line is a direct 1:1 bias on face angle and path. It must be calibrated to about 0.2 deg. Face-to-path is immune to this bias.

### Gaps
- No standard defines a "useful" tolerance. The <=0.5 deg target is my judgement.
- Golfers' shot-to-shot face-angle variability (Betzler et al. 2012) would be a good yardstick, but the degree values were not accessible.

## 6. Recommendation for a DIY system with one or two high-speed mono cameras

### Takeaway
Use two synchronised global-shutter cameras placed forward of the ball, with a 4-dot face layout. Measure path, attack angle and face pose directly, and use the ball-flight inversion as a cross-check or a labelled fallback. Do not start with markerless.

### Cited Findings
The supporting facts are cited in sections 1-5. This section contains recommendations only.

### Inferences

**Two cameras (recommended)**
1. Place both on the side opposite the golfer, forward of the ball and looking back at roughly 40-70 deg from the target line, about 50-60 cm away, with a 15 cm or larger baseline. Moving the second camera higher and further forward gives better geometry if the mount allows.
2. Use retro-reflective dots with matte black borders, near-lens infrared strobes and exposures of 10 microseconds or less. Use the published 4-dot pattern: two level dots and two toe dots, with the widest practical spacing.
3. Capture at least 3 poses in the last 100 mm. With slow cameras, use several strobe pulses in one exposure.
4. Processing: detect centroids, label dots by geometric rules, triangulate, fit a rigid template over all frames jointly, then extrapolate to the moment when plane-to-ball-centre distance equals the ball radius.
5. Reference to gravity and the target line with a calibration board.
6. For drivers, apply a bulge/roll correction at the impact point. Report "face at centre" and "face at impact" separately.
7. Realistic goal: 0.5 deg face and 0.7 deg loft. This is an engineering estimate to be tested, not a published figure.

**One camera**
- Use PnP with an exact dot template at 40-70 deg azimuth. Avoid the straight-on view. Reject the mirrored planar solution using frame-to-frame continuity. Expect about 1 deg or worse in practice.
- Alternatively, use one dot for speed, path and attack angle, then infer face with r = 0.76 / 0.69 / 0.61 for driver / 7-iron / wedge.

**No stickers**
- Show "estimated face angle" from launch direction plus spin axis. Show path with low confidence. Suppress both when driver smash factor or spin suggests an off-centre hit.

**Validation**
- Put the club in a fixture on a rotation stage and step the face by known 1 deg increments. Then compare dynamic shots with foot spray or impact tape for strike location. Fit r and the spin-axis coefficient from your own stickered shots, per club.

### Gaps
- No published accuracy exists for a DIY two-camera club tracker, so the accuracy goals need bench validation.
