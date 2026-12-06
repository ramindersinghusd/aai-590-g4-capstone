# SEA Stand Readiness: synthetic sample dataset (v0.1)

Sample synthetic data for the 590 capstone *Predictive Stand Readiness* (SEA). It lets you start EDA, build the pipeline and test models **before** the real BTS data and the calibrated Phase 2 simulator exist.

**Everything here is synthetic.** Schedules, delays, passengers, process times, sensor readings and frames are generated, not observed. It is **not yet calibrated** to real SEA turnarounds: Phase 2 replaces it with data calibrated against BTS. Do not report results from it as real-world accuracy.

- Generated: 2026-11-17, generator v0.1, fixed seeds (590 tabular, 5901 frames)
- Period simulated: 30 days, 2025-10-01 to 2025-10-30 (Pacific time), about 200 narrow-body turns a day
- Stands: 36 narrow-body stands in 6 concourse groups (a simplification, not SEA's real layout)
- Split: chronological by scheduled off-block: days 1 to 21 train, to 25.5 validation, rest test

## Files

| Folder / file | Format | Records | What it is |
| --- | --- | --- | --- |
| `tabular/turns.parquet` | Parquet | 6,028 turns | One row per turn: schedule, aircraft, passengers, bags, weather at in-block, stand, labels |
| `tabular/turns_sample_500.csv` | CSV | 500 | First 500 turns, for a quick look in Excel |
| `tabular/milestones.parquet` | Parquet | 36,168 rows (6 per turn; 34,785 valid) | Features known at each milestone t0 to t5; process times empty until known; targets `remaining_gh_min` and `gh_time_min` |
| `tabular/process_times_truth.parquet` | Parquet | 6,028 | Simulator ground truth: every process start/end in minutes from in-block, disruptions. **Never use as features** |
| `tabular/stand_plan.parquet` | Parquet | 6,028 | Schedule-based stand assignment |
| `tabular/conflict_labels.parquet` | Parquet | 5,992 stand pairs | Turn, next turn on the same stand, slack in minutes, conflict flag (6.7% conflicts) |
| `tabular/sensor_stream.parquet` | Parquet (zstd) | 921,463 rows | Level A: LiDAR- and thermal-derived readings every 30 s per stand, with noise |
| `tabular/weather_hourly.parquet` | Parquet | 720 hours | Synthetic METAR-like hourly weather |
| `tabular/summary_stats.json` | JSON | | Counts and medians of this release |
| `lidar_frames_part1of4.zip` to `part4of4.zip` (50 frames each) | KITTI-style | 200 frames (about 19,000 points each) | `velodyne/*.bin` float32 x, y, z, intensity; `labels/*.label` uint32 class id per point; `boxes/*.json` 3D boxes; `frames.csv`; `classes.json` |
| `thermal_frames.zip` | 16-bit PNG + COCO JSON | 300 frames, 320 x 256 | Pixel = temperature in centi-kelvin (deg C = value / 100 - 273.15); `annotations_coco.json`; `frames.csv` with APU on/off, ambient, rain |
| `data_dictionary.csv` | CSV | 131 fields | Every field with type, `known_at` (t0, per milestone, label, truth) and description |
| `previews/*.png` | PNG | 2 | Example LiDAR bird's-eye views and thermal frames with boxes |

## Key assumptions (starting values, to be calibrated in Phase 2)

- Deplaning about 18 pax/min, boarding about 12 pax/min, unloading about 10 bags/min, loading about 9 bags/min, all scaled by a per-turn crew-efficiency factor.
- Bag rate 0.64 per passenger for legacy carriers (SEA 2024 published figure) and 0.45 for low-cost.
- Refuelling starts after deplaning; in 85% of turns boarding waits for refuelling to end (a setting).
- Disruptions: late equipment 7%, late fuel truck 8%, late bags 6%, crew late 5%, assisted passenger 8%, missing passenger or bag offload 7%, technical issue 4%, object left on stand 3%.
- Push-back wait: tug availability plus network delay (5% of turns, 18% in bad weather) plus holding for schedule when early.
- Stand release = push-back + 2 to 5 min (+3 to 10 min if an object is left). Conflict = release later than next arrival's in-block minus 5 min.
- LiDAR frames: procedural shapes, 32-channel virtual sensor on an 8 m mast, no occlusion modelling. Thermal frames: procedural temperature fields, blur, sensor and column noise.

## Sanity check run on this release

A default gradient-boosting model per milestone (train days, scored on test days) gave mean absolute error on ground-handling time of 7.6 min at t0, 6.7 at t1, 6.2 at t2, 5.7 at t3, 5.1 at t4 and 4.8 at t5: a 36% improvement from t0 to t5. MAPE fell from 12.2% to 7.4%. Volt et al. (2026) report MAE 6.55 min at t1 and 50.6% improvement for CatBoost, so this sample is in a realistic range. The average t4 lies about 21 min before the end of handling (paper: about 17 min).

## Known limitations

- Not calibrated to BTS; airline mix, fleet and waves are plausible, not SEA's actual.
- Network delay is simulated; the US equivalent of CTOT is not modelled in detail.
- Sensor readings are generated from the true process timeline plus noise; real sensors will be noisier and biased.
- Frames use simple geometry; use them to build and test the pipeline and data loaders, then replace with CARLA renders.
