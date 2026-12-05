# Headstart

**A forklift danger zone that moves with the machine, drawn from the cameras a warehouse already has.**

![Headstart live zone over a simulated CCTV view](docs/media/readme_zone.gif)

Norrsken Fixathon Gothenburg 2026, Physical AI track, Danger Zone Alternative B "The Moving Zone". Team 4.

Demo video: [submission/demo_video.mp4](submission/demo_video.mp4) (57 s, with voiceover)

> Everything here is a **simulation study**. All footage and results are **SIMULATED** (a Blender warehouse built from the same floor plan as the simulator) unless marked **REAL**. Concept visuals, such as the cab display, are marked **CONCEPT**.

## The problem

Forklifts and people share aisles, docks and trailers. The space a forklift needs to stop changes every second with its speed, load and turning, yet warehouse safety zones are painted lines and fixed fences. People also step out from behind racks and pallet stacks, where neither a camera nor the driver can see them in time. In Great Britain, nearly a quarter of deaths involving vehicles at work happen while reversing ([HSE](https://www.hse.gov.uk/workplacetransport/information/reversing.htm)).

## What Headstart does

- **Sees** the forklift and every person through the building's fixed cameras, and places them on the floor plan in metres.
- **Sizes** a live zone around the forklift from its real stopping distance: it grows with speed and load, covers the tail swing in turns, and shrinks to the footprint when the forklift stops.
- **Knows what it can't see.** Floor that no camera covers, and that someone could have walked into unseen, counts as possibly occupied. Near a blind corner the forklift slows before anyone appears.
- **Predicts** who is about to step into the zone in the next 3 seconds, and explains every alert ("emerging from blind spot", "tail swing").
- **Warns** the driver through a small receiver in the cab: amber light and short beep to slow down, red light and continuous beep to stop. An optional speed limiter can act on the same signal. Manned forklifts only.

## Results at a glance

Headstart compared with a fixed safety fence on the same simulated test scenarios:

| | Headstart | Fixed fence |
|---|---|---|
| Near misses prevented, ideal driver | 747 of 1,200 | 390 of 1,200 |
| Near misses prevented, realistic driver (alarm fatigue) | 496 | 214 |
| Near misses prevented, with a speed limiter | 877 | 466 |
| Median warning lead time | 2.8 s | 1.4 s |
| Time slowed down on safe runs | 20 % | 36 % |
| False alarms per hour of operation | 8.3 | 9.3 |
| **Stops per 100 safe runs (the cost)** | **22.7** | **9.7** |

**The honest read.** Headstart prevents nearly twice as many near misses and keeps the forklift slowed less of the time, but it brings the forklift to a stop more than twice as often on runs where nobody was at risk. That is a trade-off, not a clean win, and cutting those stops is the main thing to improve next.

![Outcome of every simulated near miss, realistic driver](submission/charts/outcome_chart.png)

## How it works

1. **Perception.** YOLO11, fine-tuned on our renders, detects forklifts, pallets and people. ByteTrack follows them, and feet and forklift ground points are projected to floor metres with the known camera matrices. Several cameras are fused on the floor plane.
2. **Machine state.** Speed, heading, turn rate and travel direction come from the forklift track. Whether it is loaded is read from video: a pallet overlapping the forks for several frames.
3. **Moving zone (P).** The forklift footprint is swept along its current path for `v t_react + v² / (2 a_brake(load)) + margin`, bent with the current turn. The reference point is the front (drive) axle, so the counterweight's tail swing on a rear-steer forklift is inside the zone by geometry. Only the direction of travel counts.
4. **Visibility layer (V).** A 2.5-D line-of-sight map of the floor for the camera set; racks, stacks, the trailer, the forklift and its load all block the view. Unseen floor counts only if a person could have walked into it unseen (the verified-empty rule). If such floor lies in or right beside the zone, the forklift is capped to a speed at which it could stop before it.
5. **Entry predictor (E).** A LightGBM model gives the probability that a person enters the true stopping envelope within 3 s. It is trained on simulated tracks with calibrated perception noise.
6. **Control.** STOP for a person inside the zone. SLOW for a person about to enter, or for unseen floor in or beside the zone. Debounce and hysteresis keep it steady, and every alert carries a reason from SHAP.
7. **Evaluation.** Seven strategies run on identical scenarios: A fixed fence, B fixed-size moving zone, P, P+V, P+E, C = P+V+E (Headstart) and C+ (retrained on the hunter's finds). Each one's setting is chosen on validation with the same rule. In closed loop, the system's commands act on the forklift through a driver model with reaction time, compliance and alarm fatigue.

The simulator covers 13 scenario families: blind corner, speed, tail swing, load, reversing out of a trailer with a load, trailer interior and hidden worker (near misses), and stopped forklift, walkway, crossing ahead, crossing behind, no people and worker far from the path (safe runs).

## Stress-testing it

**Blind-spot hunter.** A MAP-Elites search explores the simulator's own parameter space for cases where Headstart warns too late. It finds about three times as many failures as random search. We retrained the predictor on what it found (C+), but a fresh hunter still finds as many failures, so retraining alone does not close these blind spots:

| Search | Late warnings found per 1,000 evaluations | Budget |
|---|---|---|
| Blind-spot hunter (MAP-Elites) vs Headstart | 701 | 6,000 |
| Random search vs Headstart | 229 | 6,000 |
| Fresh hunter vs Headstart retrained on the hunter's finds (C+) | 711 | 6,000 |

**Danger map and site fixes.** For each spot on the floor, the danger map shows whether a hidden person could still be warned in time. We then tested a camera, a mirror and a layout change against it:

Closed loop, ideal driver, 800 test near misses, Headstart C+:

| Fix | Near misses prevented | Change | Floor where no warning can come in time |
|---|---|---|---|
| Current cameras | 514 |  | 46 m² |
| Convex mirror at the intersection (driver only) | 514 | +0 | 46 m² |
| Cam-2 above the rack-end corner | 508 | -6 | 46 m² |
| Camera on the dock-door frame | 495 | -19 | 44 m² |
| Staging stacks moved 1.5 m back | 491 | -23 | 37 m² |
| Camera inside the trailer | 468 | -46 | 44 m² |

No tested fix prevented more near misses. Moving the staging stacks shrinks the floor where no warning can come in time, but with less unseen floor the visibility layer slows the forklift less, so fewer near misses are prevented.

## Perception on the renders

| Measure | Value |
|---|---|
| Detector mAP50 / mAP50-95 (held-out cameras and scenarios) | 0.78 / 0.56 |
| Detector mAP50, dim light | 0.78 |
| Training / validation images | 856 / 288 |
| Person recall when visible | 0.93 |
| Person position error, median | 0.21 m |
| Ghost tracks | 1.52 per minute |
| Forklift detected / position error, median | 99 % / 0.34 m |
| Load (pallet on forks) read correctly | 84 % |
| Rendered test clips | 95 |

## Detailed results

<details>
<summary>All strategies: warnings, false alarms, closed-loop outcomes, zone quality, ablations</summary>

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

Shrink when stopped (P): 100 % of stopped frames show footprint + margin.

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

Charts: `submission/charts/` (outcomes, trade-off, time slowed, zone length, visibility, hunter, false alarms by cause, danger map, failure atlas).

</details>

<details>
<summary>Assumptions (every one is tagged <code># ASSUMPTION</code> in <code>configs/default.yaml</code>)</summary>

| Parameter | Value | Note |
|---|---|---|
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

Sensitivity runs: driver reaction 0.75, 1.0 and 1.5 s; each false-alarm control switched off; ground-truth vs perception-noise tracks; a second camera. "False alarms per hour" means false-alarm episodes per safe manoeuvre times 15 manoeuvres per hour (120 per 8-hour shift, an assumption); the raw per-scenario-hour rate is in `outputs/results.json` (`fa_per_h_raw`).

</details>

## What this shows, and what it doesn't

**Shows, in simulation:** a zone sized by physics follows the true stopping distance, which a fixed-size zone cannot (see zone quality under detailed results); knowing where the cameras cannot see buys warning time before a hidden person appears; and the danger map shows where no warning can come in time.

**Doesn't show:** performance on real CCTV in a real warehouse; real forklift braking or real drivers (the driver model is an assumption); anything the renders do not contain, such as glare, crowds or forklift types other than a counterbalance truck. The hunter only finds failures our simulator can express, so a clean hunter result is not evidence of safety in a real warehouse. No real machines were filmed near people.

## Inspiration

Inspired by NVIDIA Halos "outside-in safety" use cases: fixed cameras around an autonomous forklift loading a trailer, and zoning for mobile robots at blind corners. Headstart is our own system for **manned** forklifts. Its zone moves with the forklift and is sized by its speed, direction, tail swing and load. It reacts to people inside, about to enter, or possibly hidden in unseen floor, and it is judged by measurement: near misses prevented against unnecessary stops, an adversarial hunter, and site fixes.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # plus Blender 5 and ffmpeg on PATH
python tools/fetch_assets.py                                        # CC0 / OFL assets
python run_all.py --quick                                           # 10 scenarios through every stage
python run_all.py                                                   # full run (GPU for render, fine-tune, perception, video)
```

Stages: `env → sample → world → render → finetune → perceive → state → zones → train → evaluate → outcomes → hunt → site → explain → viz → video → numbers → package`. They are resumable, with `.done` markers keyed by the config hash. Steps that need a person: recording the voiceover, real test footage, and the glance and reaction tests.

| Folder | What is in it |
|---|---|
| `sim/` | scenario sampler, forklift kinematics, camera visibility, Blender warehouse |
| `perception/` | detector fine-tuning, tracking, ground-plane projection, noise calibration |
| `zone/` | fixed fence, fixed-size zone, physics zone, visibility zone, control logic |
| `predict/` | entry predictor (LightGBM) and SHAP explanations |
| `eval/` | evaluation runner, metrics, closed-loop outcomes, headline numbers, this README |
| `hunt/` | MAP-Elites blind-spot hunter, retraining, failure atlas |
| `site/` | danger map and site interventions |
| `viz/`, `video/` | overlays, charts, hero shots, demo video and voiceover |
| `configs/` | `default.yaml` with every assumption tagged |
| `submission/` | demo video, hero clips, charts, result files |

## Credits and licence

Licensed under AGPL-3.0, because the detector builds on Ultralytics YOLO (AGPL-3.0). Third-party assets and their licences are listed in `ASSETS.md`: MPFB 2 (GPL; generated characters CC0), Poly Haven (CC0), Inter, JetBrains Mono and Oswald (OFL), and Piper TTS with the LJSpeech voice (public-domain dataset) for the synthetic voiceover. Statistic: HSE, Workplace transport: reversing.
