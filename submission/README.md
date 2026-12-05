<h1 align="center">Headstart</h1>

<p align="center">
  <b>A forklift danger zone that moves with the machine.</b><br>
  Drawn live from the cameras a warehouse already has.
</p>

<p align="center">
  <img src="docs/media/readme_zone.gif" alt="The Headstart zone stretching ahead of a forklift in a simulated CCTV view" width="100%">
</p>

<p align="center">
  <a href="submission/demo_video.mp4"><b>Watch the demo video</b></a> (57 s, with voiceover)
  <br>
  <sub>Norrsken Fixathon Gothenburg 2026, Physical AI track, Danger Zone Alternative B "The Moving Zone". Team 4.</sub>
</p>

> [!NOTE]
> This is a **simulation study**. All footage and results come from a simulated warehouse unless marked **REAL**; concept visuals, such as the cab display, are marked **CONCEPT**.

## The problem

Forklifts and people share the same aisles, docks and trailers. How much room a forklift needs to stop changes every second with its speed, its load and its turn, yet the safety zones around it are painted lines and fixed fences. People also step out from behind racks and pallet stacks, where neither a camera nor the driver sees them in time.

In Great Britain, nearly a quarter of all deaths involving vehicles at work happen while reversing ([HSE](https://www.hse.gov.uk/workplacetransport/information/reversing.htm)).

## What Headstart does

| | |
|---|---|
| **Sees** | Tracks the forklift and every person through the building's fixed cameras, in floor metres. |
| **Sizes** | Draws the zone as long as the forklift's real stopping distance. It grows with speed and load, covers the tail swing in turns, and shrinks to the footprint when the forklift stops. |
| **Knows what it can't see** | Floor no camera covers, where someone could be standing, counts as possibly occupied. At a blind corner the forklift slows before anyone appears. |
| **Predicts** | Flags people about to step into the zone in the next 3 seconds, and says why ("emerging from blind spot", "tail swing"). |
| **Warns** | A small receiver in the cab shows an amber light and short beep to slow down, a red light and continuous beep to stop. An optional speed limiter can act on the same signal. |

## Results

Headstart against a fixed safety fence, on the same 1,200 simulated near misses and the same safe runs:

| | Headstart | Fixed fence |
|---|:---:|:---:|
| Near misses prevented, ideal driver | **747** | 390 |
| Near misses prevented, realistic driver who tires of alarms | **496** | 214 |
| Near misses prevented, with a speed limiter | **877** | 466 |
| Median warning lead time | **2.8 s** | 1.4 s |
| Time spent slowed down on safe runs | **20 %** | 36 % |
| Stops per 100 safe runs | 22.7 | **9.7** |

> [!IMPORTANT]
> **The honest read.** Headstart prevents nearly twice as many near misses and keeps the forklift slowed less of the time, but it stops the forklift more than twice as often when nobody was at risk. That is a trade-off, not a clean win, and cutting those stops is the main thing to improve next.

<p align="center">
  <img src="submission/charts/outcome_chart.png" alt="Outcome of every simulated near miss with a realistic driver" width="100%">
</p>

### Why the moving zone and the visibility layer matter

<table>
  <tr>
    <td width="50%"><img src="submission/charts/zone_length.png" alt="Zone length against the true stopping distance"></td>
    <td width="50%"><img src="submission/charts/v_result.png" alt="Warnings for people stepping out of unseen space"></td>
  </tr>
  <tr>
    <td valign="top"><b>It follows the stopping distance.</b> The physics zone tracks the true stopping distance (correlation 0.96); a fixed-size zone does not (0.00). It is deliberately longer, because it is sized for the worst case.</td>
    <td valign="top"><b>It warns about hidden people.</b> When someone steps out of floor no camera sees, the physics zone alone warns in time 6 % of the time. With the visibility layer, 57 %.</td>
  </tr>
</table>

## How it works

```
fixed cameras ──> detect and track ──> forklift speed, turn, load ──> moving zone + blind spots ──> who is entering ──> STOP / SLOW / FULL
```

1. **Perception.** YOLO11, fine-tuned on our renders, finds forklifts, pallets and people. Tracks are projected onto the floor plan in metres and fused across cameras.
2. **Machine state.** Speed, heading and turn come from the forklift's track. Whether it carries a load is read from the video.
3. **Moving zone.** The forklift's footprint, swept along its current path for its stopping distance, `v t_react + v² / (2 a_brake)`, plus a margin. Turns bend it and a load lengthens it.
4. **Visibility layer.** A line-of-sight map of the floor. Unseen floor that a person could have walked into counts as possibly occupied, and caps the forklift's speed near it.
5. **Entry predictor.** A LightGBM model estimates who will step into the zone within 3 seconds. SHAP explains each alert.
6. **Control.** STOP for a person inside the zone; SLOW for someone about to enter, or for unseen floor beside it.

All of it was tested in a simulator we built: 20,000 scripted scenarios in 13 families (blind corners, tail swing, loaded reversing out of a trailer, hidden workers, plus safe runs), rendered in a Blender warehouse made from the same floor plan.

## Stress tests

<table>
  <tr>
    <td width="50%"><img src="submission/charts/hunter_chart.png" alt="Failures found by the blind-spot hunter and by random search"></td>
    <td width="50%" valign="top">
      <b>Blind-spot hunter.</b> A MAP-Elites search hunts through the simulator for cases where Headstart warns too late. It finds 701 such cases per 1,000 tries, against 229 for random search.<br><br>
      Retraining on what it found did not help: a fresh hunter still finds 711 per 1,000. These blind spots need more than extra training data.
    </td>
  </tr>
</table>

**Site fixes.** We tested an extra camera in three places, a convex mirror, and moving the pallet stacks 1.5 m back (800 near misses, ideal driver):

| Change | Near misses prevented |
|---|:---:|
| Current cameras | 514 |
| Convex mirror at the intersection | 514 |
| Extra camera above the rack-end corner | 508 |
| Camera on the dock-door frame | 495 |
| Stacks moved 1.5 m back | 491 |
| Camera inside the trailer | 468 |

None of them helped. Moving the stacks shrinks the floor where no warning can come in time (46 m² to 37 m²), but with less hidden floor the forklift slows down less, so fewer near misses are prevented.

## What this shows, and what it doesn't

| Shows, in simulation | Doesn't show |
|---|---|
| A zone sized by physics follows the real stopping distance | Performance on real CCTV in a real warehouse |
| Knowing where cameras can't see buys warning time | Real forklift braking or real drivers; the driver model is an assumption |
| Where in a warehouse no warning can come in time | Failures our simulator can't express, such as glare or crowds |

No real machines were filmed near people.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # plus Blender 5 and ffmpeg
python tools/fetch_assets.py                                        # free CC0 / OFL assets
python run_all.py --quick                                           # 10 scenarios through every stage
python run_all.py                                                   # full run (needs a GPU)
```

| Folder | Contents |
|---|---|
| `sim/` | scenario sampler, forklift kinematics, camera visibility, Blender warehouse |
| `perception/` | detector fine-tuning, tracking, floor projection |
| `zone/` | fixed fence, fixed-size zone, physics zone, visibility zone, control |
| `predict/` | entry predictor and explanations |
| `eval/` | evaluation, closed-loop outcomes, headline numbers |
| `hunt/` | blind-spot hunter and failure atlas |
| `site/` | danger map and site fixes |
| `viz/`, `video/` | overlays, charts, demo video |
| `configs/` | every physical assumption, tagged `# ASSUMPTION` in `default.yaml` |
| `submission/` | demo video, hero clips, charts, result files |

<details>
<summary><b>Full results for all seven strategies</b></summary>

<br>

A = fixed fence, B = fixed-size moving zone, P = physics zone, V = visibility layer, E = entry predictor, C = P+V+E (Headstart), C+ = C retrained on the hunter's finds. Test scenarios with realistic perception noise; prevented counts are out of 1,200 near misses.

| Strategy | Median lead (s) | Miss rate | False alarms / h | Stops / 100 safe runs | Prevented, ideal driver | Prevented, realistic driver | Time slowed |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| A fixed fence | 1.4 | 0.30 | 9.3 | 9.7 | 390 | 214 | 36.3 % |
| B fixed-size zone | 0.0 | 0.46 | 1.8 | 11.7 | 107 | 97 | 0.6 % |
| P physics zone | 0.6 | 0.33 | 2.8 | 18.8 | 293 | not run | 4.7 % |
| P+V | 2.6 | 0.06 | 8.2 | 22.4 | 672 | not run | 19.8 % |
| P+E | 1.3 | 0.27 | 2.9 | 19.1 | 382 | not run | 4.8 % |
| **C Headstart** | **2.8** | **0.03** | 8.3 | 22.7 | **747** | **496** | 19.5 % |
| C+ retrained | 2.9 | 0.03 | 8.3 | 22.6 | 766 | 506 | 19.6 % |

Detection on the renders: mAP50 0.78 on held-out cameras and scenarios, person recall 0.93 when visible, median person position error 0.21 m. False alarms per hour assume 15 forklift manoeuvres per hour.

</details>

## Credits and licence

Licensed under **AGPL-3.0**, because the detector builds on Ultralytics YOLO (AGPL-3.0). Other assets: MPFB 2 (GPL; generated characters CC0), Poly Haven (CC0), Inter, JetBrains Mono and Oswald (OFL), and Piper TTS with the LJSpeech voice for the synthetic voiceover. Full list in [`ASSETS.md`](ASSETS.md).

Inspired by NVIDIA Halos "outside-in safety": Headstart applies the idea to **manned** forklifts, with a zone sized by each forklift's own speed, direction, tail swing and load.
