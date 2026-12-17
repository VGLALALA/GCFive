# Commercial camera-based launch monitors: architecture, patents, placement trade-offs, accuracy evidence

State as of 2026-12-16. Evidence tags used below:
- **[manual]** manufacturer manual/spec page read directly; **[mfr claim]** manufacturer marketing; **[retailer]** reseller page; **[snippet]** seen only in a search-result extract, the page itself was not opened; **[patent]** patent text read on Google Patents.
- Patent status/expiry dates are the ones Google Patents displays. Google states they are assumptions, not legal conclusions. Patent text describes what was disclosed or claimed, not what a product necessarily ships with.

## Q1. How is each commercial unit laid out, and what does it measure versus calculate?

### Takeaway
Two layouts dominate. (a) Floor side-on: 2-4 cameras about 22-24 in from the ball, looking across the target line. (b) Overhead: 2-4 cameras at 9-10 ft, usually about 3.5-4 ft ahead of the tee (QED: behind it). No vendor found publishes camera baseline, convergence angle, sensor resolution or exposure, and TrackMan iO is the only unit with a manufacturer-published measurement-camera frame rate. Full face/loft/lie data mostly still needs reflective dots, usually 4; one dot yields only speed/path/attack angle. TrackMan iO and ProTee VX claim marker-free club data.

### Cited Findings

**Summary table (details and sources in the bullets below)**

| Unit | Cameras | Placement | Distance | Hitting zone | Frame rate | Club marker |
|---|---|---|---|---|---|---|
| Foresight GC2 (original) | 2 (stereo) | floor, side-on | not confirmed | not confirmed | undisclosed | separate HMT unit for club |
| Foresight GC2 (new, Oct 2026) | 2 | portable unit | not confirmed | not confirmed | undisclosed | only ball metrics in the list seen |
| GC3 / Launch Pro | 3 | floor, side-on | ~2 ft (GC3) | 91.5 sq in (GC3, retailer) | undisclosed | 1 dot |
| GCQuad | 4 | floor, side-on | ~22 in to zone centre | 18x14 in ball; 14x14 in club | undisclosed | 1 or 4 dots |
| QuadMAX | 4 | floor, side-on | not confirmed | 252 sq in (retailer) | undisclosed | stickers |
| Falcon | 4 | overhead, ahead | 9.5-10.5 ft up, 4 ft ahead (retailer) | 139.7 x 65.6 cm | undisclosed | 4 dots |
| Uneekor QED | 2 (manual); 3 (one retailer) | overhead, BEHIND tee | 9-10 ft, 3 ft 6 in behind | 28x21 in (retailer) | undisclosed | stickers |
| EYE XO | 2 | overhead, ahead | 9-10 ft, 3 ft 6 in ahead | not confirmed | undisclosed | stickers |
| EYE XO2 | 3 | overhead, ahead | 9-10 ft, 3 ft 6 in ahead | 28x21 in | undisclosed | stickers |
| EYE MINI | 2 | floor | not found in manual text | 12x8 in | undisclosed | stickers |
| SkyTrak | 2 | floor | not confirmed | not confirmed | undisclosed | none (ball data) |
| TrackMan iO | 1 measurement + 1 alignment, plus 24 GHz radar | overhead, ahead | 285-305 cm ceiling (mid level) | not confirmed | up to 4,600 fps | none |
| ProTee VX | 2 | overhead, ahead | 9-10 ft, 3 ft 4 in-3 ft 7 in ahead | 25x21 in | undisclosed | none claimed |
| Garmin R50 | 3 | floor | ~1.5 ft (retailer) | not confirmed | undisclosed | 1 dot |

**Foresight Sports**
- GCQuad: "4 tracking cameras", high-speed, "precisely calibrated"; the unit sits ~22 in from the hitting area [manual] — [GCQuad User Manual](https://golf.foresightsports.com/sites/default/files/files/GCQuad_User_Manual.pdf)
- GCQuad hitting zone: centre ~22 in from the front of the unit; 18 x 14 in ball-only, shrinking to 14 x 14 in with club tracking on [manual] — [GCQuad User Manual](https://golf.foresightsports.com/sites/default/files/files/GCQuad_User_Manual.pdf)
- GCQuad has separate left- and right-handed tracking modes selected on the device [manual] — [GCQuad User Manual](https://golf.foresightsports.com/sites/default/files/files/GCQuad_User_Manual.pdf)
- **Marker count sets the observable club state.** 4 markers: club speed, smash, attack angle, path, face angle, loft, lie. 1 marker: only speed, smash, attack angle, path [manual] — [GCQuad User Manual](https://golf.foresightsports.com/sites/default/files/files/GCQuad_User_Manual.pdf)
- GC3: three digital cameras, placed ~2 ft from the hitting area; club output is speed, path, attack angle and efficiency via a club marker [manual] — [GC3 User Manual](https://cdn.shopify.com/s/files/1/0710/2172/3924/files/Foresight-GC3-User-Manual.pdf)
- Camera counts and zones: GC3 3 cameras / 91.5 sq in; GCQuad and QuadMAX 4 / 252 sq in; Falcon 4 / 1,652 sq in. Falcon sits 9.5-10.5 ft above and 4 ft in front of the hitting area [retailer] — [Carl's Place](https://www.carlofet.com/blog/foresight-launch-monitor-comparison)
- Falcon: four cameras, zone 139.7 x 65.6 cm, one zone serving left- and right-handers without moving; club data "enabled with 4 dot club markers" [mfr claim] — [Foresight EU](https://foresightsports.eu/launch-monitors/falcon)
- Foresight says everything except carry is directly measured; carry comes from ball-flight algorithms [mfr claim, snippet] — [GCQuad product page](https://foresightsports.com/gcquad)
- **Naming trap:** a new "GC2" was introduced in October 2026: two high-speed cameras, $1,699, shipping 9-15 October. It is distinct from the older GC2 used in the 2017 validation study [press coverage] — [eeNews Europe](https://www.eenewseurope.com/en/foresight-gc2-launch-monitor-targets-more-golfers/)
- Bushnell Launch Pro: described as a Foresight-based unit on par with the GC3 [snippet] — [MyGolfSpy](https://mygolfspy.com/buyers-guide/best-golf-launch-monitors/); [PlayBetter](https://playbetter.com/blogs/golf/bushnell-launch-pro-vs-gc3-vs-gc-quad-comparison)

**Uneekor**
- EYE XO: dual high-speed cameras with infrared, ceiling-mounted 3 ft 6 in in FRONT of the tee at 9-10 ft; the manual says missing these dimensions harms performance [manual] — [EYE XO manual](https://download.uneekor.com/docs/EYEXO_Manual.pdf)
- EYE XO housing is 568.9 mm wide x 99.1 x 78.5 mm. This caps the in-housing camera baseline at under ~0.57 m [manual] — [EYE XO manual](https://download.uneekor.com/docs/EYEXO_Manual.pdf)
- EYE XO: "Ball data: Dimple read"; "Club data: Read with reflective stickers" [reseller copy of product sheet] — [EYE XO sheet](https://cdn.shopify.com/s/files/1/2031/8247/files/Uneekor_EYEXO_Launch_Monitor_from_Shop_Indoor_Golf.pdf)
- EYE XO2: three high-speed cameras, IR, same 3 ft 6 in / 9-10 ft mounting, any ball, 28 x 21 in zone, same 568.9 mm housing. Its spec table says "Rear Mounted", contradicting its own installation text [manual] — [EYE XO2 manual](https://download.uneekor.com/docs/EYEXO2_Manual.pdf)
- QED: "2 High Speed Cameras w/ 2 Infrared LED Boards"; must be 3 ft 6 in BEHIND tee centre at 9-10 ft; total spin range to 12,000 rpm; ball speed 5-100 m/s for driver/iron [manual] — [QED manual](https://download.uneekor.com/docs/QED_Manual.pdf). Conflict: one retailer lists three cameras and no marked-ball requirement — [PlayBetter](https://www.playbetter.com/products/uneekor-qed-golf-launch-monitor). Possibly a newer hardware revision; unresolved.
- EYE MINI: two high-speed cameras plus infrared sensors, floor placement, 12 x 8 in hitting zone, no marked balls, stickers for club data [manual] — [EYE MINI manual](https://cdn.shopify.com/s/files/1/2031/8247/files/EYE_MINI_Manual.pdf); [Uneekor support](https://support.uneekor.com/knowledge/what-are-the-technical-specifications-for-uneekor-eye-mini)
- EYE XR: rear-mounted, dual cameras, sticker-free "Club AI" [mfr claim] — [Uneekor](https://uneekor.com/)
- **Frame-rate trap:** the 120 / 160 fps figures quoted for Uneekor units belong to the optional *Swing Optix* body-swing cameras (HC-CA016-10UC, 1440x1080, up to 160 fps, global shutter), not the ball cameras — [EYE XO sheet](https://cdn.shopify.com/s/files/1/2031/8247/files/Uneekor_EYEXO_Launch_Monitor_from_Shop_Indoor_Golf.pdf)

**SkyTrak**
- SkyTrak: two cameras, two xenon flash bulbs, an IR LED bank for ball-placement detection, two Class 3R lasers, an accelerometer for levelling — [GOLFTEC support, marked as a preview](https://support.golftec.com/kb/article/181-skytrak-technical-specifications/)
- Stated tolerances: ball speed ±1 mph, launch angle ±1°, backspin ±250 rpm, sidespin ±250 rpm, side angle ±2° [mfr claim] — [GOLFTEC support](https://support.golftec.com/kb/article/181-skytrak-technical-specifications/)
- SkyTrak+: adds Doppler radar to a dual-camera system [snippet] — [Golf Digest](https://www.golfdigest.com/story/new-skytrak--consumer-launch-monitor-upgrades-camera-system--pro)

**TrackMan iO (hybrid, not pure photometric)**
- 24 GHz radar for speed and distance; one high-speed camera up to 4,600 fps for club and ball; a second camera for target alignment; built-in 810-850 nm IR. "Directly measured 3D spin" [mfr claim] — [TrackMan tech specs](https://www.trackman.com/golf/launch-monitors/tech-specs)
- An image caption in TrackMan's own September 2026 article says 1,800 fps for the tracking camera, conflicting with 4,600 fps (the two may be different operating modes) — [TrackMan blog](https://www.trackman.com/blog/radar-and-cameras-for-superior-indoor-golf-accuracy)
- Division of labour: angles from the camera, depth from the radar. TrackMan argues camera-only depth depends on camera spacing, stability and lighting and worsens with range [mfr claim, competitor-interested] — [TrackMan blog](https://www.trackman.com/blog/radar-and-cameras-for-superior-indoor-golf-accuracy)
- Mounting: 285 cm min, 295 recommended, 305 max (mid level); low level 270-290 cm for iO only [snippet] — [manual](https://www.manualslib.com/manual/3535283/Trackman-Io.html?page=5); [TrackMan support](https://support.trackmangolf.com/hc/en-us/articles/28295197338267-TMiO-Height-Dimensions-Mounting-Specifications)
- No club stickers or special balls needed [retailer] — [Carl's Place](https://www.carlofet.com/blog/trackman-io-review)

**ProTee VX**
- Two high-speed cameras; 9-10 ft up; 3 ft 4 in to 3 ft 7 in ahead of the hitting position; 25 x 21 in zone; no stickers or special balls, with AI recognising clubhead geometry [retailer] — [PlayBetter](https://www.playbetter.com/blogs/golf-simulator-reviews/protee-vx-review)
- Unit is ~33 x 8 x 7 in [reviewer] — [Swing Yard](https://swingyard.com/?p=20229)
- Operates in infrared. ProTee warns direct sun or strong IR overexposes the ball into a white blob; asked for fps and resolution, it did not give them — [Golf Simulator Forum, ProTee account](https://golfsimulatorforum.com/forum/protee-golf-simulator/protee-launch-monitors/395689-protee-vx-camera-specs)
- One review says the ball still needs some ordinary visible print (logo, line or number) [snippet] — [Carl's Place](https://carlofet.com/blog/protee-vx-review)

**Garmin Approach R50**
- Three cameras, 15+ metrics, measured spin rate and spin axis [mfr claim, snippet] — [Garmin release via Nasdaq](https://www.nasdaq.com/press-release/meet-garmin-approach-r50-only-portable-golf-launch-monitor-built-simulator-2024-11-12)
- One marker at the top centre of the face [snippet] — [GOLF.com](https://golf.com/gear/garmin-approach-r50-launch-monitor/?noamp=mobile)
- ~1.5 ft to the side of the tee [retailer, snippet] — [Carl's Place](https://shop.carlofet.com/garmin-approach-r50)

### Inferences
- "Directly measured" is a marketing term. Across vendors, the geometric primitives are ball position over time, ball orientation over time and marker/club-edge positions. Smash factor, face-to-path, spin loft, carry, apex, descent and offline are derived from these.
- Horizontal launch angle and face angle are only as good as knowledge of the target line. Every vendor therefore ships an alignment aid (stick, alignment camera or calibration board).
- Overhead units cluster at ~3.5 ft ahead and 9-10 ft up. That works out to a slant range of ~2.9-3.2 m to the ball and a line of sight ~20° off vertical (own calculation: atan(3.5/9.5)), which gives partial face visibility from in front.
- Floor units work at ~0.56-0.6 m, roughly 5x closer than overhead units. At equal focal length and pixel pitch they get ~5x more pixels per mm, or the same scale with cheaper optics.
- Face angle specifically: on GCQuad it is only reported with 4 markers, not 1. That implies the commercial reference method reconstructs the face plane from several 3D points, not from the clubhead outline.

### Gaps
- Undisclosed for essentially every unit: stereo baseline, convergence angle, sensor resolution, exposure, lens, LED pulse power. The only baseline bound found is housing width.
- GCQuad frame rate: I found no primary source for commonly repeated fps figures and do not report one.
- MyGolfSpy, TrackMan's iO FAQ and Foresight's GC3/GCQuad comparison page refused automated access (HTTP 403).
- QuadMAX details rest on retailers only. SkyTrak+ club-metric derivation was not verified. EYE MINI stand-off distance was not extractable from the manual's diagram.

## Q2. What do the patents disclose?

### Takeaway
The most relevant active patent for a two-camera face-measuring design is Foresight's US 8,951,138 (>=3 planar face markers, >=2 cameras ahead of the ball, shown expiring 2033-05-14). The early ball patent US 7,292,711 (originally Wintriss, now listed under Foresight's WAWGD Newco) is shown as expired (2025-04-16) and discloses a factory-calibrated, single-camera, unmarked-ball method with rotate-scale-correlate spin. Dimple-matching spin (Creatz) is patented to 2042, and irregular strobe-interval timing to 2044.

### Cited Findings

| Patent | Assignee | What it covers | Google-listed status |
|---|---|---|---|
| [US 7,292,711 B2](https://patents.google.com/patent/US7292711B2/en) | WAWGD Newco (orig. Wintriss) | ball flight, tilt correction, spin by image correlation | Expired, 2025-04-16 |
| [US 8,951,138 B2](https://patents.google.com/patent/US8951138B2/en) | WAWGD (Foresight) | club face pose from >=3 markers | Active, 2033-05-14 |
| [US 9,737,757 B1](https://patents.google.com/patent/US9737757B1/en) | WAWGD (Foresight) | target alignment from a stick | Active, 2037-04-29 (anticipated) |
| [US 7,837,572 B2](https://patents.google.com/patent/US7837572B2/en) | Acushnet | portable launch monitor, trigger, strobe | Active, 2027-10-05 |
| [US 7,744,480 B2](https://patents.google.com/patent/US7744480B2/en) | Acushnet | one-camera club monitor with contrast areas | Active, 2028-06-28 |
| [US 8,872,914 B2](https://patents.google.com/patent/US8872914B2/en) | Acushnet | one-camera stereo through mirrors | Active, 2028-09-09 |
| [US 10,668,350 B2](https://patents.google.com/patent/US10668350B2/en) | Acushnet | light-field camera launch monitor | Active, 2038-01-07 |
| [US 10,217,228 B2](https://patents.google.com/patent/US10217228B2/en) | Creatz | mark-sequence spin with line-of-sight compensation | Active, 2037-07-13 |
| [US 11,191,998 B2](https://patents.google.com/patent/US11191998B2/en) | Creatz | measured spin fused with speed/angle-based estimate | Active, 2039-10-29 (anticipated) |
| [US 12,008,770 B2](https://patents.google.com/patent/US12008770B2/en) | Creatz | dimple detection and matching spin | Active, 2042-07-31 |
| [EP 4091680 A1](https://patents.google.com/patent/EP4091680A1/en) | Creatz | club quantities from a down-looking camera | published application |
| [US 9,830,712 B2](https://patents.google.com/patent/US9830712B2/en) | Golfzon | trial-spin forward/inverse search | Active, 2034-04-24 |
| [US 10,045,008 B2](https://patents.google.com/patent/US10045008B2/en) | Golfzon | time-interleaved stereo | Active, 2033-02-21 |
| [US 12,599,828 B2](https://patents.google.com/patent/US12599828B2/en) | Golfzon | single-camera spin from multiple printed markers | Active, 2043-03-14 |
| [US 12,401,909 B2](https://patents.google.com/patent/US12401909B2/en) | Individual (M. J. Leary) | irregular-pulse exposure timing | Active, 2044-05-19 |
| [US 12,714,910 B2](https://patents.google.com/patent/US12714910B2/en) | GOLFTEC Enterprises | single long-shutter, multi-flash spin | Active, 2044-09-29 |
| [US 11,583,746 B2](https://patents.google.com/patent/US11583746B2/en) | Rapsodo | camera behind ball + radar, club and swing parameters | Active, 2038-08-30 |

**Camera layout and stereo reconstruction**
- US 8,951,138 claim 1: at least three face markers, two defining a heel-toe line parallel to the score line and one off it; at least two cameras "ahead of the golf ball"; threshold, locate in 3D, find the marker group matching known geometry, label it, compute head position — [US8951138B2](https://patents.google.com/patent/US8951138B2/en)
- Its pipeline: local threshold, size filter, centroid, stereo-match every 2D candidate against all candidates in the other view, then reject by 3D geometry. No per-club calibration is needed because the markers themselves define the face plane — [US8951138B2](https://patents.google.com/patent/US8951138B2/en)
- It puts lights radially around each lens because retro-reflective dots return light to its source. The preferred marker is a reflective centre with a matte black ring. Club and ball systems may share one camera pair, and a tilt gauge corrects for level — [US8951138B2](https://patents.google.com/patent/US8951138B2/en)
- It also covers adding extra markers on head/hosel/shaft whose rigid relation to the face is learned at address/takeaway, so face pose survives temporary occlusion of face markers; an inertial unit on the club can carry orientation when markers leave the field of view — [US8951138B2](https://patents.google.com/patent/US8951138B2/en)
- Its listed outputs: horizontal path, vertical path, face open/close, face loft, face lie, impact position on the face — [US8951138B2](https://patents.google.com/patent/US8951138B2/en)
- US 10,045,008 runs two cameras half a frame out of phase: two 450 fps cameras yield 900 fps-equivalent sampling, with intermediate frames estimated so stereo can still be computed. It idles at ~30 fps synchronised, then switches mode for the shot — [US10045008B2](https://patents.google.com/patent/US10045008B2/en)
- US 8,872,914 obtains two perspectives on one sensor using a semi-transmissive and a reflective surface — [US8872914B2](https://patents.google.com/patent/US8872914B2/en)
- US 7,292,711 uses a single camera: ball distance from sub-pixel apparent diameter (1.68 in known size) plus a factory per-pixel ray calibration — [US7292711B2](https://patents.google.com/patent/US7292711B2/en)
- US 7,744,480 claim 1: one camera, three or more contrasting areas on the club and one or more on the ball, with a calibration fixture relating those areas to the striking face — [US7744480B2](https://patents.google.com/patent/US7744480B2/en)

**Triggering**
- US 7,292,711: require BOTH a microphone impact sound AND radar Doppler motion above a threshold (e.g. 20 mph) to suppress false triggers. The alternative is an image-only trigger: scan a small sub-window at very high rate and verify object speed, shape and direction — [US7292711B2](https://patents.google.com/patent/US7292711B2/en)
- US 7,837,572: two laser beams, e.g. 0.875 in apart, time the club. A lookup table then schedules club images ~4 and 7.5 in and ball images ~7.5 and 11 in past the first laser — [US7837572B2](https://patents.google.com/patent/US7837572B2/en)
- US 12,401,909: crop the sensor to the teed ball (<100x100 px) to reach 250+ fps from a slow camera as a motion trigger, then fire a second camera — [US12401909B2](https://patents.google.com/patent/US12401909B2/en)

**Illumination, exposure, timing (disclosed design ranges, not product specs)**
- US 7,837,572: flash duration <=100 µs, most preferably <=30 µs; exposure <75 µs, most preferably <10 µs; inter-flash lag <1000 µs, most preferably <200 µs; resolution >=0.3 MP, more preferably >=1 MP — [US7837572B2](https://patents.google.com/patent/US7837572B2/en)
- US 10,668,350: frame rate >500 fps, most preferably >5000 fps; exposure <80 µs, most preferably <10 µs; >=32 px/in, preferably ~200 px/in. It notes that in 2.5 ms a 12,000 rpm ball turns half a revolution and a 175 mph ball moves 7.7 in — [US10668350B2](https://patents.google.com/patent/US10668350B2/en)
- US 12,401,909 claim 1: illuminate several exposures with unequal pulse intervals, then match the ratio of ball spacings to the ratio of intervals to recover which pulse made which exposure. The description uses ~850 nm IR, 6 mm lenses, "Pi Global Shutter" cameras and unmarked-ball spin — [US12401909B2](https://patents.google.com/patent/US12401909B2/en)
- US 12,714,910 claim 1: one camera with a long shutter and at least two strobe flashes, superimposing balls in one frame, with spin from aligning ball markings — [US12714910B2](https://patents.google.com/patent/US12714910B2/en)

**Spin**
- US 7,292,711: remove hot spots, normalise lighting, repeatedly rotate and scale a reference ball image and correlate against later images to get axis and rate; works on dimples, scuffs or non-precision marks — [US7292711B2](https://patents.google.com/patent/US7292711B2/en)
- US 9,830,712: apply trial spin axis/amount to features in one image and compare with the next, choosing forward or inverse direction — [US9830712B2](https://patents.google.com/patent/US9830712B2/en)
- US 12,008,770 claim 1: find bright-spot centres as dimples, CORRECT dimple positions for light direction, then match dimple properties across images — [US12008770B2](https://patents.google.com/patent/US12008770B2/en)
- US 10,217,228 claim 1: compensate marks for the changing camera-to-ball line of sight before computing rotation — [US10217228B2](https://patents.google.com/patent/US10217228B2/en). US 12,599,828 likewise subtracts a per-position "gaze rotation" — [US12599828B2](https://patents.google.com/patent/US12599828B2/en)
- US 11,191,998 claim 1: if marks do not allow direct spin computation, ESTIMATE spin from ball or club speed/angle; if they do, combine measurement with that estimate — [US11191998B2](https://patents.google.com/patent/US11191998B2/en)

**Alignment**
- US 9,737,757: each of >=2 calibrated sensors detects the edges of an alignment stick, projects them to rays, and fits a plane per sensor — [US9737757B1](https://patents.google.com/patent/US9737757B1/en)
- US 7,292,711 claim 1: a level/accelerometer signal corrects launch parameters for unit tilt — [US7292711B2](https://patents.google.com/patent/US7292711B2/en)

### Inferences
- A "two cameras ahead of the ball + three or more dots on the face" product would need a freedom-to-operate review against US 8,951,138 before any commercial sale in the US. This is an engineering flag, not legal advice.
- The lapsed US 7,292,711 disclosure is a useful technical blueprint: factory calibration, diameter-based range prior, audio + motion trigger, correlation spin. Later patents may still cover specific refinements.
- Line-of-sight compensation is the correction most likely to be missed in a home-built system. A ball translating across the field appears to rotate even with zero spin, and two independent assignees patented fixes.
- US 11,191,998 shows that a "spin reading" on a commercial unit can legitimately be a model estimate when ball marks are not readable. I could not confirm which products do this.

### Gaps
- No patent read states a numeric baseline, camera separation or convergence angle for a commercial unit.
- I did not find a patent disclosing ProTee's method, nor one assigned to SkyTrak/SkyHawke covering stereo ball measurement. The SkyHawke patent found (US 12,515,116) concerns a club tag plus launch monitor — [US12515116B2](https://patents.google.com/patent/US12515116B2/en)
- Creatz's link to Uneekor products is widely assumed, but I did not find a source confirming it.
- TrackMan's optical/iO patents were not located; one assignee search returned only a spin-axis application (US 2024/0316402 A1), which I did not read.
- Searches were by keyword/assignee, so this is not an exhaustive landscape. Justia assignee listings were blocked.

## Q3. Floor side-on versus overhead: trade-offs

### Takeaway
Each layout measures best in its image plane and worst along its viewing axis. Side-on sees vertical launch, speed and backspin directly, with HLA along the depth axis. Overhead sees HLA, path and speed directly, with vertical launch partly along depth. Direct experimental evidence for this is thin: one informal retailer test.

### Cited Findings
- Informal retailer test into a screen chart, reference launch ~10°: floor EYE MINI read 9.9° and overhead EYE XO2 8.9°. For direction, the replay showed slightly left; the overhead read 3° left and the floor unit 0.9° right. The article concludes floor is better for VLA and overhead for HLA. Very small sample, coarse reference — [Carl's Place](https://www.carlofet.com/blog/understanding-launch-angles-in-launch-monitors)
- The same article says floor units are sensitive to horizontal misalignment and must sit perpendicular to the target — [Carl's Place](https://www.carlofet.com/blog/understanding-launch-angles-in-launch-monitors)
- The 2017 Loughborough study notes the Foresight unit has no formal procedure for alignment to the target line, which raises questions about path and orientation values [snippet] — [Leach et al. 2017](https://repository.lboro.ac.uk/articles/How_valid_and_accurate_are_measurements_of_golf_impact_parameters_obtained_using_commercially_available_radar_and_stereoscopic_optical_launch_monitors_/9562799/files/17195102.pdf)
- Handedness: Falcon uses a single zone for both hands without repositioning [mfr claim] — [Foresight EU](https://foresightsports.eu/launch-monitors/falcon). GCQuad instead switches a left/right mode on the unit [manual] — [GCQuad User Manual](https://golf.foresightsports.com/sites/default/files/files/GCQuad_User_Manual.pdf). Floor units often have to be moved between right- and left-handers [vendor blog, snippet] — [GolfJoy](https://www.golfjoy.com/blogs/page/overhead-vs-floor-launch-monitor-which-is-better-for-golf-simulators)
- Zone size: overhead 28x21 in (EYE XO2) and 55x26 in (Falcon) versus floor 12x8 in (EYE MINI) and 18x14 in (GCQuad) — [EYE XO2 manual](https://download.uneekor.com/docs/EYEXO2_Manual.pdf); [Foresight EU](https://foresightsports.eu/launch-monitors/falcon); [EYE MINI manual](https://cdn.shopify.com/s/files/1/2031/8247/files/EYE_MINI_Manual.pdf); [GCQuad manual](https://golf.foresightsports.com/sites/default/files/files/GCQuad_User_Manual.pdf)
- Space: overhead units specify roughly 9-10 ft mounting height — [EYE XO manual](https://download.uneekor.com/docs/EYEXO_Manual.pdf). EYE MINI lists a 10 x 13 x 10 ft space — [EYE MINI manual](https://cdn.shopify.com/s/files/1/2031/8247/files/EYE_MINI_Manual.pdf)
- Face visibility: Foresight's club patent requires cameras ahead of the ball so the face markers are seen before and at impact — [US8951138B2](https://patents.google.com/patent/US8951138B2/en)
- Older Acushnet design: two camera fields of view overlapping by 0.5-1.5 in, and triggers placed so that no mechanical readjustment is needed between left- and right-handers — [US7837572B2](https://patents.google.com/patent/US7837572B2/en)

### Inferences
- **HLA for side-on units** comes from change in depth, where stereo is weakest: σ_Z ≈ Z²·σ_d/(f·B). At short range a wide baseline or a deliberate yaw toward the target largely recovers this. Doubling the baseline halves depth noise.
- **VLA for overhead units** has the mirror-image problem at ~5x the range, which needs a wider baseline, longer lens or a radar range channel (TrackMan iO's approach).
- **A hybrid pair** (one side-on, one overhead or forward-oblique) puts every velocity component in at least one image plane. No commercial unit found uses this split; they all keep cameras in one rigid housing, which protects extrinsic calibration. A split rig would have to solve calibration drift itself. This is a design hypothesis, not a documented result.
- **Occlusion:** from overhead the crown/topline can hide the lower face, and from side-on the toe hides the face unless the unit sits slightly ahead of the ball. I found no independent test quantifying either.

### Gaps
- No controlled study compares floor and overhead placement with the same sensors. Vendor claims of "unobstructed" views are untested.
- MyGolfSpy's ground-versus-ceiling article was blocked (403).

## Q4. Independent accuracy evidence

### Takeaway
Peer-reviewed evidence for camera units is sparse. The key study (Leach et al. 2017: original GC2+HMT and TrackMan Pro IIIe against an optical benchmark, 240 shots) finds most ball parameters at research grade, but weaker agreement for sidespin, spin axis, club path and face orientation. I found no peer-reviewed validation of GCQuad, GC3, QuadMAX, Falcon, any Uneekor unit, TrackMan iO or ProTee VX.

### Cited Findings

**Peer-reviewed**
- Leach, Forrester, Mears & Roberts, *Measurement* 112 (2017) 125-136, DOI 10.1016/j.measurement.2017.08.009. TrackMan Pro IIIe and Foresight GC2+HMT versus a benchmark; 240 shots; driver, 7-iron, wedge; Limits of Agreement. Most ball parameters of both were within "research grade"; clubhead parameters varied more, so caution in research use; largely sufficient for coaching and fitting [abstract via snippet] — [Loughborough repository](https://dspace.lboro.ac.uk/2134/26658)
- Leach's thesis: high agreement for ball velocity, ball path, total spin and backspin; poorer for sidespin, spin axis, club velocity, club path and club orientation [snippet] — [Loughborough thesis](https://dspace.lboro.ac.uk/2134/26338)
- Brennan et al. 2024, *J. Strength Cond. Res.*: Mevo+ vs TrackMan 4. Near-perfect agreement for smash factor, worst for spin rate; significant device differences for spin rate, launch angle and attack angle (driver launch angle d = 0.54) [snippet; radar-based units] — [McMaster record](https://experts.mcmaster.ca/scholarly-works/3384589)
- Bishop et al., *J. Sports Sci.* 41(23): TrackMan 4 reliability. Ball speed and carry highly reliable, spin rate least reliable [snippet] — [Middlesex repository](https://repository.mdx.ac.uk/download/be181d52982e362d1ce01b36a328da43d62514bcb7bc3a394159898a997e7ee9/856196/Bishop_etal-Journal%20of%20Sports%20Sciences_41%2823%292138-2143_Trackman%204.pdf)

**Independent but informal**
- National Club Golfer, GCQuad vs TrackMan 4 recording the same 15 shots: spin within 100-150 rpm at most; carry within a couple of yards (wedge, 6-iron) and up to 5 yards (driver); attack angle and face-to-path sometimes a couple of degrees apart. No ground-truth reference — [National Club Golfer](https://www.nationalclubgolfer.com/gb/reviews/latest-reviews/test-foresight-gc-quad-v-trackman-4/)
- MyGolfSpy uses a GCQuad as the reference for its consumer tests, so its rankings measure agreement with GCQuad, not absolute error [snippet] — [MyGolfSpy](https://mygolfspy.com/buyers-guides/golf-technology/the-best-personal-launch-monitor-2019/)

**Vendor-run (treat as marketing)**
- Foresight: centre strikes, spin standard deviation 82 rpm (GCQuad) vs 175 rpm (TrackMan), range 226 vs 620 rpm [snippet] — [Foresight EU](https://foresightsports.eu/foresight-life/gcquad-and-gc3-stand-above-the-rest)
- Foresight robot toe-strike test, 10 repeats: club-speed SD 10.4 mph (EYE MINI) vs 0.4 mph (GC3); "spin axis" SD 448 vs 114, reported in rpm, so probably sidespin. No reference truth given — [Foresight EU](https://foresightsports.eu/foresight-life/foresight-sports-vs-uneekor-understand-the-real-value)
- TrackMan claims ball 3D orientation "within less than one degree" for iO — [TrackMan blog](https://www.trackman.com/blog/radar-and-cameras-for-superior-indoor-golf-accuracy)
- SkyTrak's own tolerances: ±1 mph, ±1° launch, ±2° side angle, ±250 rpm — [GOLFTEC support](https://support.golftec.com/kb/article/181-skytrak-technical-specifications/)

### Inferences
- A realistic target, judging by the gaps between professional units: spin within ~100-150 rpm of a GCQuad/TrackMan and path/face within ~1-2°. SkyTrak's published tolerances are a sensible consumer-grade floor.
- Face angle is the weakest-evidenced metric in the whole field: the only peer-reviewed study puts club orientation in the "poorer agreement" group, and two professional units disagree by up to ~2° on face-to-path in the one informal head-to-head.
- Repeatability (SD) and accuracy (bias) are routinely conflated in vendor tests. A low SD does not show a correct value.
- A validation plan should use simultaneous capture of the same shot, include off-centre strikes, and report bias and 95% limits of agreement per club.

### Gaps
- Numeric medians and limits of agreement from Leach et al. (including HLA, spin axis, path and face) could NOT be retrieved: the repository returned 403. Obtaining this PDF manually is the single most useful follow-up.
- Bishop and Brennan full texts were not opened, so no ICC/CV values are reported.
- No independent numeric test found for Falcon, TrackMan iO, ProTee VX or EYE XO2 beyond the informal retailer launch-angle test in Q3.
