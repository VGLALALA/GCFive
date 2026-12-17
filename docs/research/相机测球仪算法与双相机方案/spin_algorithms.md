# Ball spin estimation from camera images (golf and other sports)

Scope: algorithms for 3D spin (rate and axis) from images. Target setup: mono global-shutter camera(s), ~1300 fps, ball radius ~58 px, 3-5 usable frames, 1500-12000 rpm, unmarked dimpled balls preferred, 5-50 us exposure. State as of December 2026.

Reading conventions used below:
- "Snippet only" means I saw the claim in a search result summary and did not read the source text. Treat as a lead, not a verified fact.
- "Own calculation" and "own simulation" are mine, not from a source. They are placed under Inferences.
- Patents report methods, almost never accuracy. No patent cited here gives a validated error figure.

Setup arithmetic used throughout (own calculation): at 1300 fps, rotation per frame = rpm x 6 / 1300 degrees, so 1500 rpm = 6.9 deg/frame and 12000 rpm = 55.4 deg/frame. Conversely 1 degree per frame = 217 rpm. At R = 58 px, 1 degree of rotation moves a point at the disc centre by about 1 px.

## 1. Which published methods exist, and what errors do they report?

### Takeaway
Every method family the brief lists has been published, but quantitative, ground-truthed accuracy exists almost only for marked balls (table tennis dots, baseball markers) and for event cameras. For unmarked golf balls the only peer-reviewed number found is Imai et al. (Tohoku University): 100% of 20 static relative rotations recovered within 5 degrees at ball radius ~88 px, taking 0.9-1.6 s per pair.

### Cited Findings

Comparison table. Columns: input needs, reported accuracy, compute, failure modes.

| Family | Representative work | Input needs | Reported accuracy | Compute | Failure modes named by the source |
|---|---|---|---|---|---|
| Dimple-centre registration then dimple-edge matching (unmarked golf) | Imai, Kagami, Hashimoto 2015/2016 | Two IR frames 1 ms apart, radius ~88 px, rotation up to 60 deg | 100% success (within 5 deg) at 2.5% edge sampling; lower at 1% and 0.7% | 1.6 s / 1.1 s / 0.9 s per pair | Earlier version needed several images under varied lighting to get a clean edge image |
| Render-and-compare on a hemisphere (unmarked golf) | PiTrac; US12401909 | Two strobed exposures, Gabor-filtered dimple edges | One shot checked by eye: 37 deg vs 36.49 deg backspin; side spin 428 rpm vs ~214 rpm | 2000 ms originally, ~300 ms, then under 100 ms with ML | Integer-degree resolution; small side-spin rotations hard to measure; wrong strobe interval gives wrong spin |
| Dimple-pair geometric matching | Creatz US12008770 | ~10 detected dimples per image, IR LED lighting | None reported | 2025 pair comparisons per image pair, coarse then fine | Close pairs give angular error; far pairs may not reappear |
| Dense intensity registration on a sphere (Gauss-Newton) | Tamaki et al. 2004, 2012 | Two frames, known sphere, known focal length | No quantitative evaluation in 2004 paper | Not reported | Needs focal length; breaks down at large inter-frame rotation and blur (per Nakabayashi baseline) |
| Marker / dot pattern + Kabsch + rotation regression | SpinDOE (table tennis) | 350 fps, 60x60 px crops, 10 frames, printed dots | Orientation error 2.3 +/- 2.3 deg; 7% identification failures; 90% of spin estimates under 20% relative error | 0.061 s per spin value on a GTX 1080 Ti | Under 10 rps high relative error; over 140 rps unwrapping failures |
| Logo tracking | Several table tennis works; AccuSport US7209576 | Visible logo | 26.6 +/- 33.4 deg axis, 8.8 +/- 15.6 rps (frame-based baseline in Gossard 2024) | Real time | Logo not visible or on the rotation axis |
| Corner features + optical flow | Szep 2011 | 1000 fps, added painted texture | -4.7% and -0.9% (synthetic); -20.5% (real) | Under 3 s per 20 frames | Only measures the spin component about the optical axis; lighting-dependent circle fit |
| Seam templates / seam networks (baseball, cricket) | Rapsodo US11170513; Ijiri 2017 | Seam visible, several frames | None found | Not reported | Four symmetric candidates per pair for a baseball |
| Deep learning, end to end | Rapsodo US12582870; PiTrac spin predictor | 2-8 crops, 80x80 or 128x128 | None reported | PiTrac: under 100 ms per shot on a Pi 5 | PiTrac falls back to grid search when the predicted Z rotation exceeds 60 deg |
| Event camera | Gossard 2024; Nakabayashi 2024 | Event sensor, strong light | 32.9 +/- 38.2 deg axis, 10.7 +/- 17.3 rps (real); 1.5-2 deg axis and ~4% rate (synthetic) | Near real time | Logo on axis; thin logo lines; low spin |
| Motion blur in one image | Boracchi et al. 2008 | One blurred high-resolution still | 0.75-11.4% rate error (synthetic) | Not reported | 5-50% of local blur estimates are outliers |
| Spherical harmonics / SO(3) correlation | Makadia & Daniilidis; Fehr | Full or partial spherical image | No ball-spin application found | n/a | n/a |

Golf, unmarked:
- Imai et al. state that cost limits launch-monitor cameras to about 1000 fps, that the ball turns tens of degrees between frames, and that this makes optical flow impractical — [Imai, Kagami, Hashimoto, JSME Robomec 2015](https://www.jstage.jst.go.jp/article/jsmermd/2015/0/2015__2A1-S08_1/_article/-char/en)
- Their pipeline: build a dimple edge image, project it onto a sphere, rotate, re-project, and score each candidate by the fraction of its edge pixels that have an edge pixel nearby (3x3) in the second image — [Imai et al. 2015](https://www.jstage.jst.go.jp/article/jsmermd/2015/0/2015__2A1-S08_1/_article/-char/en)
- Candidate pruning: every dimple centre in image 1 must land on some dimple centre in image 2, so they enumerate centre pairs (A, B), then search only the remaining rotation about the axis through B by steepest descent (1 degree steps, starts every 7 degrees over 0-60) — [Imai et al. 2015](https://www.jstage.jst.go.jp/article/jsmermd/2015/0/2015__2A1-S08_1/_article/-char/en)
- Test conditions: Bridgestone TOURSTAGE ball, camera head from a commercial golf simulator, ball radius about 88 px, rotations applied by hand (static ball), 20 relative rotations x 5 runs, success defined as within 5 degrees of truth — [Imai et al. 2015](https://www.jstage.jst.go.jp/article/jsmermd/2015/0/2015__2A1-S08_1/_article/-char/en)
- Result: 100% success with 2.5% random edge sampling plus full re-scoring of the top 100 poses; mean times 1.6 s, 1.1 s and 0.9 s for 2.5%, 1% and ~0.7% sampling — [Imai et al. 2015](https://www.jstage.jst.go.jp/article/jsmermd/2015/0/2015__2A1-S08_1/_article/-char/en)
- Edge extraction uses Gabor filters at 8 orientations (45 degree steps), each masked to the image region where it works, then summed; Canny and Sobel each lose edges on part of the ball — [Imai et al. 2015](https://www.jstage.jst.go.jp/article/jsmermd/2015/0/2015__2A1-S08_1/_article/-char/en)
- The 2016 follow-up covers rotations up to 60 degrees between IR frames 1 ms apart, using dimple-centre registration then dimple-edge matching (abstract seen via search snippet only; full text paywalled) — [Imai et al., IEEE/SICE SII 2016](https://doi.org/10.1109/SII.2016.7844057)
- PiTrac's classical path searches X from -36 to 36 in 4 degree steps, Y from -15 to 15 in 5 degree steps and Z from -10 to 110 in 4 degree steps, then refines — [PiTrac ball_image_proc.cpp](https://github.com/PiTracLM/PiTrac/blob/HEAD/Software/LMSourceCode/ImageProcessing/ball_image_proc.cpp)
- PiTrac's Gabor stage uses 32 orientations (11.25 degree steps), is noted in code comments as about 80 ms, and adapts the binary threshold until 39-45% of pixels are white — [PiTrac ball_image_proc.cpp](https://github.com/PiTracLM/PiTrac/blob/HEAD/Software/LMSourceCode/ImageProcessing/ball_image_proc.cpp)
- PiTrac's default spin method is now a neural network that takes the two Gabor-filtered dimple images at 128x128 and regresses a 6D rotation; the grid search remains as fallback when the predicted Z rotation exceeds 60 degrees — [PiTrac spin_predictor.hpp](https://github.com/PiTracLM/PiTrac/blob/HEAD/Software/LMSourceCode/ImageProcessing/spin_predictor.hpp)
- The pull request that added it reports per-shot time going from about 400 ms to under 100 ms; an earlier one reports 2000 ms to about 300 ms "with no loss in accuracy" (no accuracy data given) — [PiTrac PR 194](https://github.com/PiTracLM/PiTrac/pull/194); [PiTrac PR 191](https://github.com/PiTracLM/PiTrac/pull/191)
- PiTrac's only published spin accuracy check is one 7-iron shot compared with an on-screen protractor: 37 vs 36.49 degrees backspin (1762 vs 1738 rpm), and side spin 428 rpm against an estimated ~214 rpm. The author states no true ground truth was available — [PiTrac project log](https://hackaday.io/project/195042/log/228984-a-preliminary-accuracy-analysis-spin-measurements)

Table tennis:
- SpinDOE: CNN dot detection, geometric hashing to identify dots, Kabsch for orientation, then QuateRA regression with RANSAC over 10 frames. Mean orientation error 2.3 +/- 2.3 degrees excluding failures; 7% of frames fail identification (error over 20 degrees) — [Gossard et al. 2023](https://ar5iv.labs.arxiv.org/html/2303.03879)
- SpinDOE's abstract claims spin relative error under 1%, while its Section IV says 90% of estimates are under 0.20 relative error. The two statements do not agree as extracted; check the PDF before quoting either — [Gossard et al. 2023](https://ar5iv.labs.arxiv.org/html/2303.03879)
- SpinDOE runtime: 0.043 s dot processing for 10 images plus 0.017 s regression — [Gossard et al. 2023](https://ar5iv.labs.arxiv.org/html/2303.03879)
- Event camera with logo optical flow: axis error 32.9 +/- 38.2 degrees and magnitude error 10.7 +/- 17.3 rps on a ball thrower; the frame-based logo baseline got 26.6 +/- 33.4 degrees and 8.8 +/- 15.6 rps — [Gossard et al., CVPRW 2024](https://arxiv.org/html/2404.09870v1)
- A single-frame coded multi-exposure method for dotted balls reports over 500 fps computation and real tests to 90 rps on a motor; accuracy was evaluated on simulated images (abstract via search snippet only) — [Sueishi et al. 2025](https://doi.org/10.1080/18824889.2025.2466881)
- Tamaki et al. minimise intensity residuals between two frames with Gauss-Newton over rotation and translation, using a known sphere; they list a required known focal length as a drawback and report no quantitative evaluation — [Tamaki et al. 2004](https://ir.lib.hiroshima-u.ac.jp/00020427)

Baseball, cricket, tennis, soccer, volleyball:
- Ijiri et al. split the problem: spin rate from the period at which similar ball images recur, then spin axis by rigid 3D registration. I could not read their error figures (paywalled) — [Ijiri et al., SIViP 2017](https://doi.org/10.1007/s11760-017-1075-x)
- Theobalt et al. used colour markers, an 80 Hz strobe and multi-exposure stills; at 1600 rpm the ball turns 120 degrees between flashes. They validated against a flight model only (13-19 mm position error), not against spin ground truth — [Theobalt et al., SIGGRAPH 2004](https://people.mpi-inf.mpg.de/~theobalt/SIG2004a_final.pdf)
- Rapsodo's template patent matches seam templates per frame, and for golf says templates of the known dimple pattern plus a marker can be used; no accuracy is given — [US11170513](https://patents.google.com/patent/US11170513B2/en)
- A cricket/baseball patent infers seam normals with a network and fits them over time (snippet only) — [USPTO 12685898](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12685898)
- Szep tracks Shi-Tomasi corners with pyramidal Lucas-Kanade at 1000 fps and reports -4.7% and -0.9% mean error on synthetic sequences and -20.5% on a real one, blaming circle fitting under non-uniform light. The method only detects rotation about an axis perpendicular to the image plane — [Szep, VISAPP 2011](https://www.scitepress.org/Papers/2011/33727/33727.pdf)
- A two-GoPro (120 fps) pipeline with SIFT features and plane fitting reports a maximum deviation of 17 rpm, but its ground truth range is only 100-240 rpm on a motor shaft — [Sensors Letters paper](https://aka-discover.github.io/files/SensorsLetters.pdf)
- Event-based contrast maximisation is reported stable up to 500 rps on synthetic data, with about 2.0 degrees axis error and about 4% rate error for volleyball and soccer balls at 100 rps (table values as extracted from the PDF) — [Nakabayashi et al., CVPRW 2024](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/papers/Nakabayashi_Event-based_Ball_Spin_Estimation_in_Sports_CVPRW_2024_paper.pdf)
- The same paper's frame-based baseline (Tamaki-style pixel warping, Adam, 1500 iterations) degrades quickly as angular velocity rises, attributed to large inter-frame motion and blur — [Nakabayashi et al. 2024](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/papers/Nakabayashi_Event-based_Ball_Spin_Estimation_in_Sports_CVPRW_2024_paper.pdf)

Deep learning:
- Rapsodo describes a CNN taking 8 images of 80x80 px and outputting three spin components plus a confidence score, trained largely on synthetic data with spin randomised over 800-12000 rpm and Gaussian blur sigma 0.1-9.0. No accuracy is stated — [US12582870](https://patents.google.com/patent/US12582870B2/en)

Spherical harmonics / SO(3) correlation:
- Correlation of two spherical images as a function of rotation can be computed from their spherical-harmonic coefficients, giving rotation without point correspondences — [Makadia & Daniilidis](https://repository.upenn.edu/cis_papers/240)
- I found no paper applying this to ball spin and no accuracy figure for that use — search summary of [Fehr et al.](https://link.springer.com/content/pdf/10.1007/978-3-540-88688-4_18.pdf)

Launch monitor validation:
- One peer-reviewed study compared a TrackMan Pro IIIe and a Foresight GC2+HMT against a benchmark over 240 shots (driver, 7-iron, wedge) and found ball parameters agreed better than club parameters (abstract via snippet; spin limits of agreement not obtained) — [Leach et al. 2017](https://dspace.lboro.ac.uk/2134/26658)

### Inferences
- The unmarked-golf evidence base is thin: one static bench test at 88 px radius (Imai), one hobby single-shot check (PiTrac), and patents. Nothing published validates an unmarked dimple method on real driver shots against a reference.
- The setup's 58 px radius is about two thirds of Imai's 88 px. Dimple edges will be about 10-12 px across, which is workable for centre detection but leaves little margin under blur.
- Compute is not the binding constraint. Imai's 1 s per pair was 2015 CPU code with a brute local search; PiTrac reaches under 100 ms on a Raspberry Pi 5.
- Optical flow and generic corner tracking do not fit: rotations of 7-55 degrees per frame exceed their small-motion assumption, as Imai states directly.

### Gaps
- No error figures obtained for Ijiri 2017, Imai 2016 (full text), Tamaki 2012 or Sueishi 2025; all paywalled or abstract only.
- Spin limits of agreement from Leach et al. were not retrieved (repository returned 403).
- No independent accuracy data exists for the PiTrac neural spin predictor.
- I did not find how commercial camera units (Foresight, Uneekor, SkyTrak, Bushnell) compute unmarked-ball spin beyond marketing statements.

## 2. How do golf patents and papers use dimples or logos?

### Takeaway
Three patterns recur: detect dimple centres and match their geometry; turn dimples into a binary edge texture and search rotations by render-and-compare; or avoid dimples and rely on logos, scuffs or added marks. Several vendors explicitly prefer added marks because they consider dimple and logo methods demanding and inconsistent.

### Cited Findings
- Creatz detects dimples as bright blobs under directed light (blur, contrast, adaptive threshold, morphology), then corrects each centre for light direction with a sine-based offset, including the sun's altitude outdoors — [US12008770](https://patents.google.com/patent/US12008770B2/en)
- Creatz matches pairs of dimples between images using midpoints, connecting lines and derived axes; 10 dimples give 45 pairs and 2025 comparisons. A coarse pass keeps about the top 10%, then a fine pass picks the best — [US12008770](https://patents.google.com/patent/US12008770B2/en)
- Creatz treats a detected logo edge as a chain of pseudo-dimples, splitting it into segments of about one dimple spacing — [US12008770](https://patents.google.com/patent/US12008770B2/en)
- Creatz limits candidate rotations to the range implied by maximum spin and frame rate, and picks the best match across adjacent and non-adjacent image pairs — [US12008770](https://patents.google.com/patent/US12008770B2/en)
- US12401909 applies a Gabor filter and binary threshold to highlight dimples, projects image 1 onto a hemisphere, rotates it through "hundreds or more" X/Y/Z combinations, de-projects and compares each to image 2 — [US12401909](https://patents.google.com/patent/US12401909B2/en)
- US7324663 says spin can be found without special markings from blemishes, cuts and dimples: remove glints, equalise brightness in radial bands, rotate image 1 to the viewpoint of image 2, then search rotations by pixel difference — [US7324663](https://patents.google.com/patent/US7324663B2/en)
- US7324663 narrows the search by assuming negligible rifle spin, an axis roughly orthogonal to the flight direction, backspin for normal shots, and empirical spin ranges for the measured speed and launch angle — [US7324663](https://patents.google.com/patent/US7324663B2/en)
- US7324663 optionally detects dimple shadow patterns and correlates dimple centres, weighting dimples near the ball centre more because edge detection is less accurate near the limb; it falls back to greyscale correlation if no logo is found — [US7324663](https://patents.google.com/patent/US7324663B2/en)
- AccuSport's logo method picks a reference point in the logo, flattens both images, then rotates and shifts to maximise brightness correlation; rotation gives backspin and lateral shift gives sidespin — [US7209576](https://patents.google.com/patent/US7209576)
- Golftec finds marks (stamps, scuffs, user spots) by edge detection, lifts them to 3D on a sphere and searches rotations in about 1 degree steps then finer, choosing the rotation that puts the most marks near a counterpart — [US12714910](https://patents.google.com/patent/US12714910B2/en)
- Golfzon states that methods tracking natural logos or dimples need high-resolution, high-frame-rate cameras and give inconsistent results, and uses added markers matched by slope angle instead — [US12599828](https://patents.google.com/patent/US12599828B2/en)
- An older triangle-mark patent says dimples are the main obstacle to image processing of small marks, and that dimples reflect light and appear white inside a dark mark — [US6458035](https://patents.google.com/patent/US6458035B1/en)
- Rapsodo's marked-ball patent wraps a cuboid scheme of rotationally asymmetric patterns around the ball so orientation is identifiable from any view — [US12530796](https://patents.google.com/patent/US12530796B2/en)
- One patent states that for a typical logo-only ball nothing is known beyond "a lower bound on the size of the rotation", and infers unmarked-ball spin from trajectory curvature instead — [US8328653](https://patents.google.com/patent/US8328653B2/en)
- Imai et al. motivate dimple-only measurement by the inconvenience of placing the logo toward the camera or sticking on markers — [Imai et al. 2015](https://www.jstage.jst.go.jp/article/jsmermd/2015/0/2015__2A1-S08_1/_article/-char/en)

### Inferences
- The render-and-compare flow in US12401909 matches PiTrac's code step for step (Gabor, threshold, hemisphere projection, X/Y/Z candidate grid). I did not confirm the assignee, so the link is probable, not established.
- The two dimple approaches are complementary and Imai already combines them: centre matching generates a small set of rotation hypotheses; dense edge or intensity comparison verifies and refines them.
- A logo, when visible, is the cheapest way to break ambiguity. Creatz's trick of feeding logo edges into the same matcher as extra "dimples" is a simple way to use it without a separate code path.

### Gaps
- Assignees of US7324663, US6458035 and US12401909 were not confirmed.
- The second halves of several long patent pages were not read (the fetch tool truncates at 100,000 characters), so later details such as claims may differ.

## 3. Is false matching by about one dimple pitch a documented problem?

### Takeaway
Not in that specific form. I found no paper or patent that reports a one-dimple-pitch slip as a named failure. What is documented is the general ambiguity of repetitive ball features and symmetry-induced multiple candidates, and every serious method adds a disambiguation step. My own simulation suggests the dominant false solution on a perfectly symmetric pattern is a symmetry-group rotation, not a one-pitch slide.

### Cited Findings
- Boracchi et al. state that frame-to-frame feature matching is very hard "because of repetitive features on the ball surface", in a paper whose synthetic test object is a golf ball — [Boracchi, Caglioti, Giusti 2008](https://boracchi.faculty.polimi.it/docs/2008_01_22_SphereMotionAndSpin_BoracchiCagliotiGiusti.pdf)
- Imai et al. take the opposite starting point: they say they focus on the fact that the dimple pattern is irregular, and use that irregularity to align two images — [Imai et al. 2015](https://www.jstage.jst.go.jp/article/jsmermd/2015/0/2015__2A1-S08_1/_article/-char/en)
- Imai's success criterion is "within 5 degrees", and sparse sampling lowered the success rate below 100%, so gross wrong poses did occur at low sampling (rates read from the paper's Fig. 5, roughly 99% and 97%) — [Imai et al. 2015](https://www.jstage.jst.go.jp/article/jsmermd/2015/0/2015__2A1-S08_1/_article/-char/en)
- For baseballs, symmetry yields about four candidate orientations per image pair; the correct spin is taken as the value occurring most often across all pairs — [US11170513](https://patents.google.com/patent/US11170513B2/en)
- The same patent takes a coarse estimate from the closest image pair, where ambiguity is lowest, then refines with a wider-separated pair — [US11170513](https://patents.google.com/patent/US11170513B2/en)
- US7324663 says capturing many images early in flight reduces the chance of false correlation, and uses axis and spin-range priors to shrink the search — [US7324663](https://patents.google.com/patent/US7324663B2/en)
- Rapsodo fuses 2(N-1) forward and backward pairwise estimates from N frames after discarding outliers beyond a threshold — [US12530796](https://patents.google.com/patent/US12530796B2/en)
- Golf ball design patents define x-fold rotational symmetry about the pole, and some describe sub-regions with symmetry angles of 60, 120 and 180 degrees, while other designs deliberately have no hemisphere rotational symmetry (snippet only) — e.g. [USPTO 12654069](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12654069); [USPTO 10933283](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10933283)
- PiTrac penalises candidates that compare few overlapping pixels, because a far rotation with little overlap can score a high match fraction by chance — [PiTrac ball_image_proc.cpp](https://github.com/PiTracLM/PiTrac/blob/HEAD/Software/LMSourceCode/ImageProcessing/ball_image_proc.cpp)

### Inferences
- Size of the hypothesised error (own calculation): 300-400 dimples give a centre spacing of about 10-12 degrees. A one-pitch slip is then about 2200-2600 rpm at 1300 fps. That is a gross outlier, easy to flag, not a subtle bias.
- Own simulation, to test the hypothesis (dimple centres only, 362 centres, 62 degree visible cap, R = 58 px, 20 trials per case, rotations limited to 60 degrees):

| Pattern | Centre noise / missed | Wrong answer rate, 2 frames | Wrong answer rate, 4 frames jointly |
|---|---|---|---|
| Exact icosahedral | 0.5 px / 10% | 40-75% | 0% |
| Icosahedral with ~1 degree irregularity | 0.5 px / 10% | 0% | 0% |
| Aperiodic spiral | 0.5 px / 10% | 10-30% | 0-5% |
| Any pattern | 1.5 px / 30% | 85-100% | 5-25% at 12-30 deg/frame; 95-100% at 50 deg/frame |

- On the exact-symmetry pattern the wrong answers differed from truth by a median of 72 degrees, the icosahedral five-fold angle. That is a symmetry alias, not a one-pitch slide. Two frames cannot tell the two apart; the true and rival scores were equal (0.68 vs 0.66-0.70).
- Four frames with one shared angular velocity removed the alias (rival score fell to about half the true score). The reason is algebraic: a symmetry rotation S makes R·S fit one pair, but (R·S) applied twice does not fit the next pair unless S shares R's axis.
- Small irregularity of about 1 degree in dimple positions was enough to remove the alias even with two frames. Real balls mix dimple sizes and have seam and pole irregularities, which is consistent with Imai's "irregular pattern" premise.
- The high-noise rows mostly reflect my crude matcher (a tight 1.4 px tolerance), so read them only as "centre-only matching collapses when centres are poor", not as a prediction.
- Net judgement: the one-pitch hypothesis is not supported as stated. The real risks are (a) symmetry aliases on highly regular balls with two frames, and (b) chance matches when few dimples are detected. Both are handled by multi-frame consistency, a bounded rotation prior and a score-margin check.

### Gaps
- No published measurement of how often dimple methods lock onto a wrong pose on real shots.
- No source quantifies how irregular commercial dimple layouts are in a form usable for matching. The simulation used idealised patterns, not a real ball model.
- I did not simulate dense edge or intensity matching, which uses dimple size and shape and should be more discriminating than centres alone.

## 4. Lighting, shading, highlights, motion blur and perspective

### Takeaway
Dimple appearance is created by the light, so shading stays fixed to the light direction while the ball turns; sources handle this by working on edges or centres, by light-direction correction, and by glint masking. Perspective is the largest systematic term: a ball crossing the view appears to rotate even with zero spin, and it must be subtracted explicitly.

### Cited Findings
- Golfzon: because the camera is fixed, a moving non-spinning ball still appears rotated depending on its image position; this "gaze rotation" is calibrated or computed per shot and subtracted — [US12599828](https://patents.google.com/patent/US12599828B2/en)
- US7324663 computes azimuth and elevation of the line of sight to each ball position and rotates image 1 into the view the camera would have had from ball 2's position before correlating — [US7324663](https://patents.google.com/patent/US7324663B2/en)
- PiTrac de-rotates both ball images by the camera-perspective angle offsets before searching for the spin rotation — [PiTrac ball_image_proc.cpp](https://github.com/PiTracLM/PiTrac/blob/HEAD/Software/LMSourceCode/ImageProcessing/ball_image_proc.cpp)
- Creatz shifts each detected dimple centre by an amount depending on the angle between light and dimple, because the bright blob is not at the geometric centre — [US12008770](https://patents.google.com/patent/US12008770B2/en)
- US7324663 replaces glint pixels with averages of neighbours and equalises mean brightness per radial band so illumination gradients are not mistaken for surface features — [US7324663](https://patents.google.com/patent/US7324663B2/en)
- US12401909 notes glint areas hide surface detail and are identified during preprocessing — [US12401909](https://patents.google.com/patent/US12401909B2/en)
- A later patent criticises glint removal for discarding useful information near the ball centre (snippet only) — [USPTO 8328653](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8328653)
- Imai's earlier method needed several images under different lighting to build a clean dimple edge image; the Gabor bank was introduced to get it from one image. No single filter direction recovers edges over the whole ball — [Imai et al. 2015](https://www.jstage.jst.go.jp/article/jsmermd/2015/0/2015__2A1-S08_1/_article/-char/en)
- Creatz prefers IR LED lighting to avoid flicker — [US12008770](https://patents.google.com/patent/US12008770B2/en)
- Szep attributes a -20.5% spin error mainly to inexact circle fitting, hence ball centre, under non-uniform lighting — [Szep 2011](https://www.scitepress.org/Papers/2011/33727/33727.pdf)
- US7324663 recommends placing the camera as parallel to the spin axis as possible so that rotation stays near the image centre and distortion is small — [US7324663](https://patents.google.com/patent/US7324663B2/en)
- An older patent specifies shutter times of 1/10,000 to 1/200,000 s with strobes to keep the ball sharp — [US6458035](https://patents.google.com/patent/US6458035B1/en)
- SpinDOE assumes the ball centre is the crop centre and lists off-centre balls as a failure cause; it trains with motion-blur augmentation — [Gossard et al. 2023](https://ar5iv.labs.arxiv.org/html/2303.03879)

### Inferences
- Perspective magnitude (own calculation): apparent rotation rate equals ball speed divided by camera distance. A 70 m/s drive at 0.5 m gives 140 rad/s, about 1340 rpm, or 6.2 degrees per frame. At 1 m it is about 670 rpm. The apparent axis is perpendicular to both the line of sight and the travel direction, so for a side-on camera it lands in the sidespin / axis-tilt component. Uncorrected, it would dominate the spin-axis error.
- Motion blur (own calculation): at 2.72 px/mm, a 70 m/s ball smears 9.5 px in 50 us and 0.95 px in 5 us. Rotation at 12000 rpm adds 3.6 px at the disc centre in 50 us and 0.36 px in 5 us. Dimples are about 10-12 px across, so 50 us exposure erases most dimple contrast along the travel direction on fast shots; 5-10 us keeps blur near 1-2 px.
- Shading bias: with fixed lighting, the bright and dark crescents of each dimple sit on the light-facing and light-opposing rims at every ball orientation. Raw intensity correlation therefore has a peak at zero rotation that competes with the true one. Symmetric edge maps (Gabor magnitude, both rims), or centres with a light-direction correction, remove most of it. A ring light or two opposed lights would make the crescents symmetric at the source.
- Ball-centre error couples directly into rotation: 1 px of centre error at R = 58 px is about 1 degree of apparent rotation about an in-plane axis, or about 217 rpm for a single adjacent pair. Sub-pixel circle fitting matters as much as the matcher.

### Gaps
- No source gives measured spin bias from dimple shading as a function of light angle.
- No source quantifies spin error versus exposure time for dimple methods.
- The perspective and blur figures are arithmetic for this setup, not measurements.

## 5. Joint fit across all frames versus two-frame matching; value of a second camera

### Takeaway
Fitting one angular velocity across all frames gains precision roughly in proportion to the time baseline, and removes symmetry and chance aliases that a single pair cannot detect. A second camera mainly adds visible surface and conditioning of the weak axis, plus a better 3D position for perspective correction; I found no source that quantifies its effect on spin accuracy.

### Cited Findings
- SpinDOE fits spin over 10 frames with QuateRA: SVD gives the rotation plane, RANSAC rejects bad orientations, and spin is the slope of a linear regression of rotation angle against time — [Gossard et al. 2023](https://ar5iv.labs.arxiv.org/html/2303.03879)
- SpinDOE reports regression failures from angle unwrapping above 140 rps at 350 fps (over 144 degrees per frame) — [Gossard et al. 2023](https://ar5iv.labs.arxiv.org/html/2303.03879)
- US7324663: correlating more distant ball images increases resolution, and a least-squares fit combines the results — [US7324663](https://patents.google.com/patent/US7324663B2/en)
- US11170513: coarse spin from the closest pair, finer spin from a wider pair, and optionally a flight-model fit to refine spin and axis — [US11170513](https://patents.google.com/patent/US11170513B2/en)
- Theobalt et al. use constancy of axis and spin frequency as a weighted regularisation term, not a hard constraint, to absorb measurement error and precession — [Theobalt et al. 2004](https://people.mpi-inf.mpg.de/~theobalt/SIG2004a_final.pdf)
- Rapsodo's learned estimator takes 8 frames at once — [US12582870](https://patents.google.com/patent/US12582870B2/en)
- Creatz notes two or more cameras with different frame rates can emulate a higher-speed camera — [US12008770](https://patents.google.com/patent/US12008770B2/en)
- Golftec treats two cameras in quick succession as one way to get an image pair, but prefers one camera with two strobe flashes in one exposure — [US12714910](https://patents.google.com/patent/US12714910B2/en)
- In the two-GoPro pipeline, spin magnitude is computed per camera separately and the two cameras' values are compared for consistency; the second view serves triangulation and axis fitting — [Sensors Letters paper](https://aka-discover.github.io/files/SensorsLetters.pdf)
- Szep's single-camera corner method recovers only rotation about the optical axis — [Szep 2011](https://www.scitepress.org/Papers/2011/33727/33727.pdf)

### Inferences
- Precision gain (own calculation): for n equally spaced frames with independent orientation noise, the variance of a fitted constant rate scales as 1 / sum((t - mean t)^2). Relative to 2 frames, the standard deviation shrinks by 2x for 3 frames, 3.2x for 4 and 4.5x for 5. This assumes the same features stay visible, which fails at 50 degrees per frame, so the real gain at high spin is smaller.
- Simulation agreement: in the low-noise cases above, median rotation error fell from 0.19-0.40 degrees (2 frames) to 0.07-0.22 degrees (4 frames), about a 2-2.5x gain, and wrong-pose rates fell to near zero.
- Expected noise floor (own calculation): with about 60 matched centres at 0.5 px noise, a single pair gives roughly 0.12 degrees per axis, about 26 rpm at 1300 fps. Systematic terms (centre error, perspective, shading) will dominate well before this floor.
- Axis sensitivity (own calculation): spin-axis tilt error is roughly the perpendicular rotation error divided by the rotation per frame. At 2500 rpm (11.5 degrees per frame) a 0.5 degree error is 2.5 degrees of axis tilt; at 10000 rpm it is 0.6 degrees. Low-spin driver shots are therefore the hard case for axis, which is where the multi-frame baseline helps most.
- Parameterise the joint fit directly as one angular velocity vector plus an initial orientation, scoring all frame pairs (including non-adjacent ones). Averaging independent pairwise results gives up the alias rejection.
- A wide-baseline pair acts as a vernier: adjacent frames fix the integer ambiguity, frames 2-4 apart fix the fine value. At high spin, non-adjacent frames may share too little surface, so the fit should weight pairs by overlap.
- Second camera (own calculation): for points on a 60 degree visible cap with image-plane noise only, information on rotation about the optical axis and about in-plane axes is comparable (mean r^2 of 0.42 versus mean z^2 of 0.58), so one camera is not blind to any axis in principle. The gains from a second, well-separated view are more surface seen (more chance of a logo, more overlap at 50 degrees per frame), roughly 1.4x more data, independent shading geometry, and triangulated position for the perspective term.

### Gaps
- No published experiment compares two-frame and multi-frame spin accuracy on the same golf data.
- No published figure isolates the spin-accuracy benefit of a second camera.
- The precision figures assume independent, unbiased noise; correlated errors such as a shared centre bias do not average down.

## 6. Open code and datasets, with licences

### Takeaway
Only one open implementation of unmarked golf spin exists (PiTrac, GPL-2.0, with its trained weights under a separate proprietary licence). There is one small synthetic golf spin dataset with no licence. The best-documented reusable code is SpinDOE (Apache-2.0), which needs dotted table tennis balls.

### Cited Findings
- PiTrac source is GPL-2.0-only; last push October 2026 — [PiTracLM/PiTrac](https://github.com/PiTracLM/PiTrac)
- PiTrac's trained weights, including the spin prediction model and all ncnn files, are covered by a separate "PiTrac Proprietary Model License Agreement" v1.1 (August 2026), not the GPL — [LICENSE.MODEL.md](https://github.com/PiTracLM/PiTrac/blob/HEAD/LICENSE.MODEL.md)
- PiTrac ships two sample dimple-filtered ball images and coarse/fine spin search CSVs in the repository — [PiTracLM/PiTrac](https://github.com/PiTracLM/PiTrac)
- SpinDOE code, trained checkpoint, test images, stencil CAD and a table tennis trajectory dataset are Apache-2.0 — [cogsys-tuebingen/spindoe](https://github.com/cogsys-tuebingen/spindoe)
- A synthetic golf ball spin dataset rendered in Blender has 109 shots x 8 frames for each of four surface patterns (two logos, a four-dot cluster, uniform dots), at 1280x1024 with 416x300 crops and per-frame quaternions. It states no licence and asks users to contact the authors — [pndgm109206/synthetic-golf-ball-spin-dataset](https://github.com/pndgm109206/synthetic-golf-ball-spin-dataset)
- That dataset is tied to an unpublished paper titled "Spherical Image Registration for Unmarked Golf Ball Spin Estimation and Construction of a Synthetic Ground-Truth Dataset" — [dataset README](https://github.com/pndgm109206/synthetic-golf-ball-spin-dataset)
- A repository describing dimple tracking with FAST-16, 9x9 SSD patches and RANSAC contains only a README; the code is private and no accuracy is given — [jelis86 repository](https://github.com/jelis86/Algorithm-for-Estimating-Golf-Ball-Spin-Using-Dimple-Pattern-Tracking_public)
- A "1000 Rallies" event-camera table tennis dataset (over 1000 rallies, 5 h 10 min) was released in 2026; its dataset licence was not verified — [Kreiser et al. 2026](https://arxiv.org/pdf/2606.25620)
- The event-camera spin paper from Tuebingen did not release code or data at publication — [Gossard et al. 2024](https://arxiv.org/html/2404.09870v1)

### Inferences
- GPL-2.0 means PiTrac code can be studied freely but copying it into a product imposes copyleft. The algorithm itself (Gabor edges, hemisphere projection, grid search) is simple to re-implement, though US12401909 covers a closely matching method and should be reviewed by counsel before commercial use.
- There is no public real-image golf dataset with reference spin. A ground-truth set has to be built in-house, for example with a marked ball measured by a marker method alongside the unmarked pipeline, or against a reference launch monitor.
- Rendering synthetic dimpled balls (as Rapsodo and the Blender dataset do) is the practical route to training or testing data; lighting, blur and dimple layout must be randomised.

### Gaps
- The synthetic dataset's archives were not downloaded or inspected; contents are as described in its README.
- I did not read the full PiTrac model licence terms beyond its definitions section.
- GitHub search was shallow (two queries); smaller repositories may exist.

## 7. Which method families best fit this setup?

### Takeaway
The best fit is a hybrid: dimple-centre matching to generate rotation hypotheses, dense edge-based verification on the sphere, and one joint constant-angular-velocity fit over all 3-5 frames, with explicit perspective subtraction. Optical flow, logo-only, event-camera and blur-based methods fit poorly.

### Cited Findings
- The only validated unmarked-golf method uses exactly the hypothesis-then-verify structure, at up to 60 degrees per 1 ms, which brackets this setup's 7-55 degrees per frame — [Imai et al. 2015](https://www.jstage.jst.go.jp/article/jsmermd/2015/0/2015__2A1-S08_1/_article/-char/en)
- Bounding the search by physical priors (maximum rotation per frame, near-zero rifle spin, backspin, speed-dependent spin range) is standard practice — [US7324663](https://patents.google.com/patent/US7324663B2/en); [US12008770](https://patents.google.com/patent/US12008770B2/en)
- Multi-pair consistency is the standard defence against symmetric or false candidates — [US11170513](https://patents.google.com/patent/US11170513B2/en); [US12530796](https://patents.google.com/patent/US12530796B2/en)
- A learned regressor on dimple-edge pairs is fast enough for embedded use and can be backed by a classical search — [PiTrac PR 194](https://github.com/PiTracLM/PiTrac/pull/194)
- Logo methods fail when the logo is hidden or on the rotation axis — [Gossard et al. 2024](https://arxiv.org/html/2404.09870v1)
- Event-camera spin on real balls currently reports axis errors of tens of degrees — [Gossard et al. 2024](https://arxiv.org/html/2404.09870v1)

### Inferences
Ranking for this setup:

| Rank | Family | Fit | Reason |
|---|---|---|---|
| 1 | Dimple centres for hypotheses + dense edge verification + joint multi-frame angular velocity fit | Best | Works unmarked; handles 55 degrees per frame; multi-frame fit removes aliases and gains 2-4x precision; cheap |
| 2 | Analysis-by-synthesis refinement on the sphere (edge or normalised intensity), seeded by rank 1 | Strong as a refinement stage | Sub-degree refinement and use of dimple shape; needs a good seed and shading-robust features |
| 3 | Learned pairwise or multi-frame regressor trained on synthetic renders | Good as a seed or cross-check | Fast; no published accuracy; needs a rendering pipeline and real validation data |
| 4 | Logo or mark as an optional cue inside rank 1 | Helpful when present | Breaks symmetry at no cost; cannot be relied on |
| 5 | SO(3) / spherical-harmonic correlation | Unproven here | Elegant global search but only a partial cap is visible and no ball-spin results exist |
| 6 | Optical flow, generic corner tracking | Poor | Rotation per frame far exceeds small-motion limits |
| 7 | Event camera, motion-blur methods | Out of scope | Different hardware or deliberately long exposure; weak reported accuracy |

Design points that follow from the evidence:
- Subtract the perspective term first, using the measured 3D ball position per frame. It is worth up to about 1300 rpm at close range.
- Use shading-robust features: Gabor edge magnitude or light-corrected dimple centres, not raw intensity.
- Fit one angular velocity vector and one initial orientation to all frames, score every frame pair weighted by overlap, and bound rotation to about 60 degrees per frame with a weak backspin and low-rifle-spin prior.
- Report a confidence from the score margin between the best and the second-best distinct solution, and reject when the margin is small.
- Keep exposure near 5-10 us; at 50 us, blur is close to one dimple width on fast shots.
- Invest in sub-pixel ball centre and radius; 1 px of centre error is about 1 degree, or about 217 rpm on a single pair.
- If a second camera is added, use it for triangulated position and extra surface coverage, and fuse both views in the same angular velocity fit.

### Gaps
- None of this ranking is backed by a head-to-head published comparison on golf data; it is a synthesis of separate sources plus my own arithmetic and a simple simulation.
- Achievable accuracy for the recommended hybrid at 58 px radius is unknown until tested on real shots against a reference.
- Dimple-centre detection quality at 58 px under real lighting is the main unverified assumption; the simulation shows centre-only matching collapses if centre noise approaches 1.5 px with 30% missed dimples.
