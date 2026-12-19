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
- **No court file yet:** the gym floor has several sports' lines, so the court mapping, the off-court filter and the rules don't run on it yet.
- **Licence:** the footage is not covered by the code's MIT licence. It's here for testing this project only.

Other videos in this folder stay on your computer: git ignores `.mp4` files except this one.
