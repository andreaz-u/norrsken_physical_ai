# HEADSTART: a danger zone that moves with the machine

![Headstart live zone (SIMULATED)](docs/media/readme_zone.gif)

**A safety zone that moves with the forklift, knows what it can't see, and makes the warehouse both safer and faster, proven in simulation.**
Norrsken Fixathon Gothenburg 2026, Physical AI track, Danger Zone Alternative B "The Moving Zone", Team 4.

- Demo video: `submission/demo_video.mp4`
- Code: https://github.com/andreaz-u/norrsken_physical_ai
- Of 1200 simulated near misses, a fixed fence prevents 390 and Headstart prevents 747; unnecessary stops per 100 manoeuvres: Headstart 22.7, a fixed fence 9.7. This is a trade-off, not a clean win (S_C > 1.5 x S_0).
- On safe runs, the forklift spends 20 % of its time in slow mode with Headstart, vs 36 % behind a fixed fence.

All footage and results are **SIMULATED** (a Blender warehouse built from the same floor plan as the simulator) unless marked **REAL**.
Concept visuals (cab display, floor projection) are marked **CONCEPT**.

## Method

Fixed cameras in the building do all the seeing; one edge computer builds the zone and decides **STOP / SLOW / FULL**; a small receiver in the forklift cab turns that into an amber light and short beep (slow) or a red light and continuous beep (stop), with an optional speed limiter. Manned forklifts only.

1. **Perception.** YOLO11 fine-tuned on our renders (forklift, pallet, person), ByteTrack, feet / forklift ground points projected to metres with the known camera matrices; multi-camera fusion in the floor plane.
2. **Machine state.** Speed, heading, yaw rate and travel direction from the forklift track; **load from video** (a pallet box overlapping the forks for several frames).
3. **Moving zone P.** The forklift footprint swept along its current path for `v·t_react + v²/(2·a_brake(load)) + margin`, bent with the current turn. The reference point is the front (drive) axle, so the counterweight's **tail swing** on a rear-steer forklift is inside the zone by geometry. Grows when loaded, collapses to footprint + margin when stopped. Path-aware: only the travel direction counts.
4. **Visibility-aware zone V ("knows what it can't see").** A 2.5-D line-of-sight map of the floor for the camera set (racks, stacks, trailer, the forklift and its load occlude). Unseen floor counts only if a person could have walked into it unseen (connected to the open warehouse or a personnel door, or where a track was lost): the **verified-empty** rule. If such space lies in the zone or one step beside it, the forklift is capped to the speed at which it could stop before it.
5. **Entry predictor E.** LightGBM, P(person enters the true stopping envelope within 3 s), trained on ≥ 5,000 simulated tracks with calibrated perception noise, bright light only (night shift and backlight held out).
6. **Control.** STOP for a person inside the zone; SLOW for a person entering (with a time-to-collision gate) or unseen space in/next to the zone; debounce and hysteresis; young / low-confidence tracks ignored except at occluder edges. Every alert carries a why-chip from SHAP.
7. **Evaluation.** Strategies A (fixed fence), B (fixed-size moving zone), P, P+V, P+E, C = P+V+E and C+ (retrained on the hunter's failures) on identical scenarios. Each strategy's parameter is chosen on validation with the same rule (best median lead at ≤ 2 false alarms per hour of operation). Closed loop: the system's commands act on the forklift through a driver model (reaction time, compliance, alarm fatigue, optional speed limiter). A MAP-Elites **blind-spot hunter** searches the sampler's own parameter space for late warnings; a **danger map** ranks camera / mirror / layout fixes.

Scenario families: S1 blind corner, S2 speed, S3 tail swing, S4 load, S5 reversing out of the trailer with a load, S6 trailer interior, S7 hidden worker; N1 stopped forklift, N2 walkway, N3 crossing ahead, N4 crossing behind, N5 no people, N6 worker far from the path inside the fenced area.

## Results

### Warnings and false alarms (test scenarios, perception-noise tracks; ground-truth tracks in brackets)

| Strategy | Operating point | Median lead, s [95 % CI] | Miss rate | Actionable | False alarms / h of operation [95 % CI] | Stops / 100 safe manoeuvres |
|---|---|---|---|---|---|---|
| A fixed fence | 1.0 (budget not met: lowest-FA setting) | 1.40 [1.20–1.60] (1.60) | 0.30 | 0.35 | 9.3 [9.0–9.6] (8.7) | 9.7 |
| B fixed-size moving zone | 1.5 | 0.00 [0.00–0.10] (0.20) | 0.46 | 0.05 | 1.8 [1.6–1.9] (1.0) | 11.7 |
| P physics zone | 0.25 (budget not met: lowest-FA setting) | 0.60 [0.50–0.60] (0.90) | 0.33 | 0.15 | 2.8 [2.6–3.1] (0.4) | 18.8 |
| P+V (+ visibility) | 0.25 (budget not met: lowest-FA setting) | 2.60 [2.50–2.60] (2.50) | 0.06 | 0.49 | 8.2 [7.7–8.6] (2.3) | 22.4 |
| P+E (+ entry predictor) | 0.9 (budget not met: lowest-FA setting) | 1.30 [1.20–1.40] (1.70) | 0.27 | 0.26 | 2.9 [2.7–3.1] (0.5) | 19.1 |
| C Headstart (P+V+E) | 0.9 (budget not met: lowest-FA setting) | 2.80 [2.80–2.90] (3.20) | 0.03 | 0.57 | 8.3 [7.8–8.7] (2.3) | 22.7 |
| C+ retrained on hunter failures | 0.9 (budget not met: lowest-FA setting) | 2.90 [2.80–2.90] (3.20) | 0.03 | 0.58 | 8.3 [7.8–8.7] (2.3) | 22.6 |

### Outcomes in closed loop (test near misses)

| Strategy | Ideal driver: prevented / mitigated / not | Realistic driver (fatigue) prevented | + speed limiter prevented | Slow-mode share on safe runs | Route time lost / shift |
|---|---|---|---|---|---|
| A fixed fence | 390 / 35 / 775 of 1200 [30–35 %] | 214 (p_comply 0.35) | 466 | 36.3 % | 0.7 min |
| B fixed-size moving zone | 107 / 4 / 1089 of 1200 [7–11 %] | 97 (p_comply 0.70) | 97 | 0.6 % | 0.1 min |
| P physics zone | 293 / 27 / 880 of 1200 [22–27 %] | – | – | 4.7 % | 0.3 min |
| P+V (+ visibility) | 672 / 91 / 437 of 1200 [53–59 %] | – | – | 19.8 % | 1.2 min |
| P+E (+ entry predictor) | 382 / 50 / 768 of 1200 [29–35 %] | – | – | 4.8 % | 0.3 min |
| C Headstart (P+V+E) | 747 / 114 / 339 of 1200 [59–65 %] | 496 (p_comply 0.38) | 877 | 19.5 % | 0.7 min |
| C+ retrained on hunter failures | 766 / 118 / 316 of 1200 [61–67 %] | 506 (p_comply 0.38) | 901 | 19.6 % | 0.7 min |

Driver-reaction sensitivity (ideal driver, prevented): A: 0.75 s → 421, 1.0 s → 390, 1.5 s → 260; C: 0.75 s → 845, 1.0 s → 747, 1.5 s → 549

### Zone quality vs the true stopping envelope (ground-truth tracks)

| Zone | Median abs. length error (m) | Mean error (m) | Correlation with true distance | Median abs. error after removing the bias (m) | Coverage of true envelope (median) | Excess area (m², median) | Inside precision / recall |
|---|---|---|---|---|---|---|---|
| B | 1.24 | -0.16 | 0.00 | 1.15 | 0.90 | 6.0 | 0.83 / 0.86 |
| P | 1.45 | +1.69 | 0.96 | 0.48 | 1.00 | 8.8 | 0.74 / 0.97 |

P is sized for the worst case of the stated ranges (reaction 1.8 s, 1.5 m/s² × 0.6 loaded), so it is deliberately longer than the true stopping distance; what matters is that it follows it. With perception-noise tracks see `outputs/zone_quality_noisy.json` (forklift speed estimation is the weak point).

Shrink when stopped (P): 1.0 of stopped frames show footprint + margin.

### Knows what it can't see: step-outs from unseen space (S1, S5, S7)

| Family | P warned in time | P+V warned in time | P median lead | P+V median lead |
|---|---|---|---|---|
| S1 (n=371) | 0.16 | 0.72 | 0.80 s | 5.70 s |
| S5 (n=353) | 0.01 | 0.50 | 0.40 s | 2.60 s |
| S7 (n=368) | 0.00 | 0.50 | 0.00 s | 2.60 s |
| all (n=1092) | 0.06 | 0.57 | 0.30 s | 3.00 s |

### False-alarm controls: each switched off on C (1500 test scenarios)

| Control off | False alarms / h | Miss rate | Median lead (s) | Slow-mode share |
|---|---|---|---|---|
| none | 8.3 | 0.03 | 2.80 | 17.4 % |
| two_tier | 8.3 | 0.03 | 2.80 | 17.4 % |
| ttc_gate | 8.3 | 0.02 | 3.10 | 17.5 % |
| path_aware | 16.7 | 0.02 | 4.90 | 62.6 % |
| shrink_at_stop | 8.5 | 0.03 | 2.80 | 17.6 % |
| debounce | 23.4 | 0.18 | 0.60 | 8.5 % |
| track_filter | 8.4 | 0.03 | 2.80 | 17.7 % |
| fusion | 8.4 | 0.03 | 2.90 | 17.5 % |
| verified_empty | 14.3 | 0.02 | 4.00 | 44.1 % |

False-alarm episodes by cause (safe test runs): **A** worker far from path 440, stopped forklift 263, behind 248, crossing ahead 228, detector glitch 153, walkway 87, no person 11; **B** stopped forklift 222, behind 33, crossing ahead 8, detector glitch 6, walkway 1; **C** unseen space 658, behind 178, crossing ahead 172, stopped forklift 125, walkway 96, worker far from path 35, detector glitch 11

Second camera (Cam-2 above the rack-end corner, AISLE test scenarios, n=1316): C median lead 5.90 s → 5.80 s, false alarms 16.6 → 16.2 /h.

**Detector** (`outputs/detector_finetune.json`): map50=0.78, map50_95=0.56, dim_light_map50=0.78, n_train=856, n_val=220, n_val_dim=68, base=yolo11m.pt, imgsz=640, epochs=40, batch=12, train_s=1206.60, val_definition=held-out scenarios (TRAIN split, disjoint from rendered test clips) shot only from held-out cameras cam_X + cam_DF; all lights

**Perception on renders** (`outputs/perception_report.json`): n_clips=95, detector=headstart_fl@640, person_recall_when_visible=0.93, person_pos_err_median_m=0.21, person_pos_sigma_m=0.46, id_switch_per_s=0.03, ghost_tracks_per_min=1.52, forklift_detect_rate=0.99, forklift_err_median_m=0.34, forklift_sigma_m=2.29, load_accuracy=0.84

**Hunter vs C** (`outputs/hunt_C_hunt.json`): tag=C_hunt, mode=mapelites, strategy=C, model=entry_E, seed=202, budget=6000, n_valid=5209, n_failures=4207, failures_per_1000=807.64, failures_per_1000_budget=701.17, archive_cells=36, archive_failure_cells=29

**Random search vs C** (`outputs/hunt_C_random.json`): tag=C_random, mode=random, strategy=C, model=entry_E, seed=101, budget=6000, n_valid=3159, n_failures=1375, failures_per_1000=435.26, failures_per_1000_budget=229.17, archive_cells=44, archive_failure_cells=27

**Fresh hunter vs C+** (`outputs/hunt_Cp_hunt.json`): tag=Cp_hunt, mode=mapelites, strategy=Cp, model=entry_Cp, seed=303, budget=6000, n_valid=5245, n_failures=4266, failures_per_1000=813.35, failures_per_1000_budget=711.00, archive_cells=39, archive_failure_cells=25

**Interventions** (`outputs/interventions.json`): strategy=Cp, n=800, best_option=mirror

Charts: `outputs/outcome_chart.png`, `outputs/productivity_chart.png`, `outputs/tradeoff.png`, `outputs/v_result.png`, `outputs/zone_length.png`, `outputs/hunter_chart.png`, `outputs/fa_by_cause.png`, `outputs/danger_map.png`, `outputs/reasons_summary.png` (copies in `submission/charts/`).

## Assumptions and sensitivity

Every assumption lives in `configs/default.yaml` tagged `# ASSUMPTION`:

| Parameter | Value | Note |
|---|---|---|
| .# Headstart | forklift Moving Zone. Every physical parameter that is an assumption is tagged " | " |
| sim.conflict_m | 0.5 | person-centre to forklift-footprint distance that counts as a conflict |
| world.rack_height_m | [5.5, 7.5] | loaded pallet racking, treated as opaque |
| world.rack_depth_m | 1.1 | single-deep rack row (EUR pallet 1.2 x 0.8 + flue) |
| world.stack_size_m | [1.0, 2.6] | footprint side of a staging stack (1-2 pallets) |
| world.dock_door | {width_m: 3.0, height_m: 3.2} |  |
| world.wet_brake_factor | [0.70, 0.85] | braking decel multiplier on the wet patch near the dock door |
| forklift.body_front_m | 0.55 | front of carriage ahead of the front axle |
| forklift.body_rear_m | 1.85 | counterweight end behind the front axle (body ~2.4 m) |
| forklift.width_m | 1.2 | spec "about 2.4 x 1.2 m plus forks" |
| forklift.fork_len_m | 1.15 | standard 1150 mm forks |
| forklift.wheelbase_m | 1.5 |  |
| forklift.path_radius_m | [1.8, 3.0] | front-axle path radius in turns (outer turning radius ~1.8-2.5 m + body) |
| forklift.v_fwd_mps | [1.5, 3.5] | spec "forward up to 3-4 m/s"; warehouses often limit to ~10 km/h |
| forklift.v_rev_mps | [1.0, 2.5] | spec "reverse up to 2-3 m/s" |
| forklift.v_turn_mps | [0.8, 1.6] | speed through a 90 deg turn |
| forklift.a_accel_mps2 | [0.6, 1.2] |  |
| forklift.a_brake_empty_mps2 | [1.5, 3.0] | spec; cf. ISO 6292 brake performance for powered industrial trucks |
| forklift.load_brake_factor | [0.6, 0.8] | loaded: deceleration reduced by 20-40 % |
| forklift.latency_s | [0.2, 0.5] | camera -> cab-alert system latency |
| forklift.driver_reaction_s | [0.75, 1.5] | perception-reaction time (Green 2000, "How long does it take to stop?") |
| forklift.t_react_s | 1.8 | worst case of the chain: latency 0.5 + alarm debounce 0.3 + driver 1.0 |
| forklift.a_brake_mps2 | 1.5 | worst case of the empty range (1.5-3.0 m/s^2) |
| forklift.load_factor | 0.6 | worst case of the loaded multiplier (0.6-0.8) |
| forklift.lateral_margin_m | 0.4 | side clearance added to the swept footprint |
| forklift.stop_margin_m | 0.5 | footprint margin when stopped (shrink) |
| forklift.slow_mps | 0.8 | slow-mode speed (spec 0.5-1 m/s) |
| forklift.v_walk_max_mps | 1.6 | brisk walking speed used for reachability |
| forklift.unseen_reach_max_m | 1.0 | V: unseen space within one step of the zone counts (farther: the person is seen first; E's job) |
| forklift.lost_track_memory_s | 300.0 | a pocket where a track vanished stays possibly occupied for 5 min |
| person.speed_mps | [0.9, 1.7] | walking speed |
| predict.p_comply_base | 0.9 | probability the driver obeys an amber SLOW with no false alarms |
| predict.fatigue_fa_half | 6.0 | false alarms/hour at which compliance halves (alarm fatigue) |
| predict.fatigue_floor | 0.2 | compliance never falls below this |
| predict.a_slow_mps2 | 1.0 | comfortable deceleration to the slow / capped speed |
| productivity.manoeuvres_per_shift | 120 | forklift manoeuvres per 8 h shift |

Sensitivity runs: driver reaction 0.75 / 1.0 / 1.5 s (outcomes), each false-alarm control switched off (ablation), ground-truth vs perception-noise tracks, second camera. "False alarms per hour" = false-alarm episodes per safe manoeuvre × 15 manoeuvres per hour (120 per 8-hour shift, ASSUMPTION); the raw per-scenario-hour rate is in `outputs/results.json` (`fa_per_h_raw`).

## What this shows and what it doesn't

- **Shows (in simulation):** a zone sized by physics follows the true stopping distance more closely than a fixed-size zone; knowing where the cameras cannot see buys time before a hidden person appears; where an extra camera, a mirror or a layout change helps most.
- **Doesn't show:** performance on real CCTV in a real warehouse; real forklift braking or real drivers (the driver model is an assumption, and the reaction test measures reaction to a screen, not a cab); anything the renders do not contain (glare, crowds, forklift types other than a counterbalance truck).
- Our own real footage (R1) only checks speed estimation and draws the zone on real video around a walking / cycling stand-in. **No real machines were filmed near people.**

## Limitations of the hunter

The blind-spot hunter only finds failures our simulator can express: within the sampler's parameter ranges, with our camera geometry and our noise model. A clean hunter result is not evidence of safety in a real warehouse.

## Inspiration and how we differ

Inspired by NVIDIA Halos "outside-in safety" use cases (fixed cameras around an autonomous forklift loading a trailer; zoning for mobile robots at blind corners). Headstart is our own system for **manned** forklifts: the zone moves with the forklift and is sized by its speed, direction, tail swing and load; it triggers on people inside, about to enter, or possibly hidden in unseen space; it slows only when the forklift's own path is at risk, and we measure the time spent in slow mode; it is evaluated by measurement (near misses prevented vs unnecessary stops, an adversarial hunter, a camera-placement fix), not by inspection.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt      # + Blender 4.2+ on PATH, ffmpeg
python tools/fetch_assets.py                                           # CC0 / OFL assets
python run_all.py --quick                                              # 10 scenarios, every stage
python run_all.py                                                      # full run (GPU for render / fine-tune / perception / video)
```

Stages: `env → sample → world → render → finetune → perceive → state → zones → train → evaluate → outcomes → hunt → site → explain → viz → video → numbers → package` (resumable, `.done` markers keyed by config hash). Human steps: recording the voiceover, real test footage, and the glance and reaction tests.

## Credits

See `ASSETS.md`. Ultralytics YOLO (AGPL-3.0, hence this repository's AGPL-3.0 licence), MPFB 2 (GPL; generated characters CC0), Poly Haven (CC0), Inter / JetBrains Mono / Oswald (OFL), Piper TTS with the LJSpeech voice (public-domain dataset) when the voiceover is synthetic. Statistics: HSE, Workplace transport: reversing.
