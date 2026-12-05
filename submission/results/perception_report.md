# Perception on rendered test clips (SIMULATED)

Detector: headstart_fl@640, clips: 95

- n_clips: 95
- detector: headstart_fl@640
- person_recall_when_visible: 0.9333133523153004
- person_pos_err_median_m: 0.2131093475820705
- person_pos_sigma_m: 0.4632025575973354
- id_switch_per_s: 0.026516024902005997
- ghost_tracks_per_min: 1.5217892552455614
- forklift_detect_rate: 0.9885446498307733
- forklift_err_median_m: 0.3404955059218569
- forklift_bias_m: [-0.07163770207993458, 0.0223477837011945]
- forklift_sigma_m: 2.2874154219557865
- load_accuracy: 0.843109570536347

| light | clothing | clips | person recall when visible | position sigma (m) | ID switches /s | phantom tracks /min |
|---|---|---|---|---|---|---|
| backlight | dark | 16 | 0.99 | 0.941 | 0.013 | 1.91 |
| backlight | hivis | 16 | 0.90 | 0.182 | 0.019 | 1.53 |
| bright | dark | 15 | 0.99 | 0.164 | 0.058 | 1.49 |
| bright | hivis | 15 | 0.91 | 0.359 | 0.059 | 1.77 |
| dim | dark | 17 | 0.95 | 0.258 | 0.013 | 1.61 |
| dim | hivis | 16 | 0.87 | 0.246 | 0.007 | 0.81 |
