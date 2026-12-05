# HEADSTART: a danger zone that moves with the machine

![Headstart live zone (SIMULATED)](docs/media/readme_zone.gif)

**A safety zone that moves with the forklift, knows what it can't see, and makes the warehouse both safer and faster, proven in simulation.**
Norrsken Fixathon Gothenburg 2026, Physical AI track, Danger Zone Alternative B "The Moving Zone", Team 4.

- Demo video: {{VIDEO}}
- Code: {{REPO}}
- {{HEADLINE}}
- {{PRODUCTIVITY}}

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

{{RESULTS}}

Charts: `outputs/outcome_chart.png`, `outputs/productivity_chart.png`, `outputs/tradeoff.png`, `outputs/v_result.png`, `outputs/zone_length.png`, `outputs/hunter_chart.png`, `outputs/fa_by_cause.png`, `outputs/danger_map.png`, `outputs/reasons_summary.png` (copies in `submission/charts/`).

## Assumptions and sensitivity

Every assumption lives in `configs/default.yaml` tagged `# ASSUMPTION`:

{{ASSUMPTIONS}}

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
