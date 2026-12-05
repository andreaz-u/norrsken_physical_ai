# Recording the voiceover

- One file per line: `video/vo/vo_01.wav` … `vo_07.wav` (any sample rate; mono or stereo).
- Quiet room, soft furnishings, phone about 20 cm from the mouth, slightly off-axis.
- Record 3 takes per line; keep the best one under the file name above.
- Calm, confident pace, ~150 words per minute. Pause half a second before and after.
- Then run: `python -m video.vo --process && python -m video.build`. The picture under each line is
  stretched or trimmed to the real line length; the video must stay 45–60 s (line 4 is cut first if not).

## Lines

1. Warehouse safety zones are fixed fences. But the danger moves with the forklift.
2. Headstart draws a live danger zone from ordinary cameras, as long as the forklift's real stopping distance. It grows with speed and load, and follows the tail when it turns.
3. It flags people about to step in, and it knows what it can't see: at a blind corner, it slows before anyone appears.
4. That's 2.8 seconds earlier than a fixed zone.
5. In 1200 simulated near misses it prevents 747, against 390 for a fixed fence, and is slowed 20 % of the time instead of 36 %. The price: 22.7 stops per hundred safe runs, against 9.7.
6. A hunter searches for its blind spots, and a danger map shows where no warning can come in time.
7. Headstart. A danger zone that moves with the machine.
