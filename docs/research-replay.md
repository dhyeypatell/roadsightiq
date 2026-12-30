# Research replay (M7)

An offline experiment: can one camera tell how far away objects are, and notice objects that the car is closing
in on? **It is a simulation on recorded drives. It is not a warning system and must not be used while driving.**

## How a distance is estimated

1. **Flat road.** The camera's height and direction are known. If an object stands on a flat road, the lower
   edge of its box fixes its distance: the closer to the horizon, the farther away.
2. **Depth model.** Depth Anything V2 Small returns *relative inverse depth*: which things are nearer, without
   meters. Its scale is found again in every picture by comparing it with the flat road ahead.
3. **Agreement.** The flat-road distance is reported only if both agree within a factor of 1.3 and it is at most
   60 m. Otherwise the answer is "unavailable" with a reason, never zero.

Distances are camera-axis depth in meters: how far ahead of the camera an object is, not the length of the line
to it and not the gap to the bumper. The second method takes its scale from the first, so the two are not fully
independent: a slope can fool both.

## What counts as an event

An object in the straight path (within 2 m of the camera's axis), at most 40 m away, with the distance shrinking
by at least 1 m/s, that would be reached within 5 seconds at the present speed, for at least 3 analyzed frames
(0.6 s). Speed is the slope of a line through the last second. This is a teaching definition, not a safety
threshold. Camera candidates use a narrower path of 1.5 m, which was chosen on the development drives.

## How the reference is kept apart

| | Camera estimate | Reference |
|---|---|---|
| Input | Pictures, their times, camera calibration | 3D labels made with LiDAR |
| Code | `ml/spatial.py`, `ml/depth.py`, `ml/research.py: predict_drive` | `reference_events` |
| Used for | Candidates | Judging finished candidates |

`predict_drive` has no parameter for labels, and a test fails if one is added. The API serves only the 24 test
drives listed in `ml/configs/research_drives.json`, read-only and precomputed. It has no upload, live input,
sound or notification, and a test checks that uploaded clips can never return a distance or an event.

## Rebuild it

```
uv run python -m scripts.fetch_model --depth       # 99 MB, checked by SHA-256
uv run python -m ml.prepare_research               # about 1.1 GB of Argoverse 2 data
uv run python -m ml.evaluate_research --run <run>  # development drives
```

The test drives were scored once with `--final`, which also writes the recordings for the page. The script
refuses to replace that result.

## What a real driver-assistance system would need

This prototype is not a step towards one. Among other things, a real system needs:

- sensors that measure distance directly, such as radar or stereo cameras, with calibration checked in use;
- requirements, hazard analysis and development under safety standards such as ISO 26262 and ISO 21448;
- testing over very many kilometers, places, weather and light conditions, including rare events. This test had 14
  events in 24 short drives;
- guaranteed response times on vehicle hardware, and defined behavior when a sensor or program fails;
- studies of how drivers react to alerts, including false and missed ones;
- independent review, legal approval, and monitoring after release.
