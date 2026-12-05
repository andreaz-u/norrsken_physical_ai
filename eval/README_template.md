# Headstart

**A forklift danger zone that moves with the machine, drawn from the cameras a warehouse already has.**

![Headstart live zone over a simulated CCTV view](docs/media/readme_zone.gif)

Norrsken Fixathon Gothenburg 2026, Physical AI track, Danger Zone Alternative B "The Moving Zone". Team 4.

Demo video: {{VIDEO}} (57 s, with voiceover)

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

{{GLANCE}}

{{HONEST}}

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

{{HUNT}}

**Danger map and site fixes.** For each spot on the floor, the danger map shows whether a hidden person could still be warned in time. We then tested a camera, a mirror and a layout change against it:

{{SITE}}

## Perception on the renders

{{PERCEPTION}}

## Detailed results

<details>
<summary>All strategies: warnings, false alarms, closed-loop outcomes, zone quality, ablations</summary>

{{RESULTS}}

Charts: `submission/charts/` (outcomes, trade-off, time slowed, zone length, visibility, hunter, false alarms by cause, danger map, failure atlas).

</details>

<details>
<summary>Assumptions (every one is tagged <code># ASSUMPTION</code> in <code>configs/default.yaml</code>)</summary>

{{ASSUMPTIONS}}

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
