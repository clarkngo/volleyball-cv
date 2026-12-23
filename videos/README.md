# Sample video

| File | What it is |
|---|---|
| `rec-gym-corner-cam-2026-10-21-8s.mp4` | 8.4 s, 1080p, 30 fps. Two rallies of recreational indoor volleyball, filmed on a phone from near one corner of the court. Cut from Clark's highlights video of 21 October 2026, which is also public on YouTube. |

Use it to try the pipeline without finding footage first:

```bash
vbcv-run --video videos/rec-gym-corner-cam-2026-10-21-8s.mp4 --draw outputs/annotated.mp4 --tracks-out outputs/tracks.csv
```

Open `outputs/annotated.mp4` to see the boxes and track ids.

**About this clip:**
- **Edited:** it's cut from a highlights video. There's a cut at 4.7 s, and a caption covers part of the near court floor.
- **Court file:** [`examples/rec_gym_corner_court.json`](../examples/rec_gym_corner_court.json), for the first shot only (0–4.7 s).
- **Licence:** the footage is not covered by the code's MIT licence. It's here for testing this project only.

Other videos in this folder stay on your computer: git ignores `.mp4` files except this one.

## Model test clips (local only)

The YOLO model comparison (`bench/`, results on the [progress page](https://clarkngo.github.io/volleyball-cv/#models)) also uses three short cuts from Clark's highlights videos, kept on the computer, not in git. To make them from the originals:

```bash
ffmpeg -ss 2.0 -i "Clark Volleyball Highlights Middle Blocker October 24 2024.mp4" -t 10 -an -c:v libx264 -crf 20 videos/rec-gym-elevated-endline-2024-10-24-10s.mp4
ffmpeg -ss 4.0 -i "Clark Volleyball Highlights Shoot Kills and Defense April 29 2026.mp4" -t 10 -an -c:v libx264 -crf 20 videos/rec-gym-low-endline-2026-04-29-10s.mp4
ffmpeg -ss 53.2 -i "Clark Volleyball Highlights Sand Volleyball August 19 2023 - HD 1080p.mov" -t 5 -an -c:v libx264 -crf 20 videos/sand-endline-2023-08-19-5s.mp4
```

| Clip | Camera | Good for |
|---|---|---|
| `rec-gym-elevated-endline-…-10s` | High, behind an end line: the whole court and all lines | In/out on every line, attack lines, player positions |
| `rec-gym-low-endline-…-10s` | Low, behind an end line | Service foot faults, blocks at the net |
| `sand-endline-…-5s` | Outdoors on sand, spare balls lying around | Ball against the sky; false balls |
