# AI-Powered Airport Ramp Coordination — Technical Design

**Course:** AAI-590 Capstone · **Group 4:** Chandresh Kaushik, Raminder Singh
**Domain:** Airport ground handling (arrivals, departures, bay changes) · **Airport:** Seattle-Tacoma (SEA / KSEA)
**Source notebook:** `AI_Powered _Airport_Ramp_Coordination_Capstone_Project-v2.ipynb` (194 cells, Steps 1–70)

---

## 1. Problem statement

Stands (bays) are planned from **scheduled** times, but the real end of ground handling drifts while the turnaround is under way. When an aircraft overstays, the next arrival planned for that stand waits on the taxiway or is moved to another bay at short notice. A late bay change then cascades: marshallers, fuel bowser, cargo trolleys and boarding all start late.

**Goal.** Give the stand planner and ramp control an early, explainable, probabilistic view of *when a stand will really be free*, plus live sensor-based safety checks (APU use, FOD, GSE proximity), so conflicts are caught **≥ 15 minutes** before the next in-block.

| Business problem | Technical problem |
|---|---|
| Overstaying aircraft block the next arrival | Predict remaining handling time at each turnaround milestone t0–t5 |
| Short-notice bay changes cascade into > 1 h delays | Give calibrated uncertainty (80% interval), not just a point estimate |
| Manual milestone reporting is late and incomplete | Detect milestones and stand state automatically from thermal / LiDAR / RGB |
| Safety and compliance (APU, FOD, GSE proximity) | Fuse perception + forecasting into one ramp status (GREEN / AMBER / RED) |

---

## 2. Solution overview — two parts

| | **Part 1 — Analytical & modeling pipeline** (Steps 1–26) | **Part 2 — Operational product scaffold** (Steps 27–70) |
|---|---|---|
| Purpose | Prove the method is correct, leak-free and better than baselines | Turn the method into a runnable, modular, deployable system |
| Data | Synthetic SEA sample v0.1: 6,028 turns, 30 days, 36 stands, 921k sensor rows, 300 thermal + 200 LiDAR frames | Synthetic generators in `src/data.py` + adapters for real datasets |
| Core models | CatBoost per milestone, quantile LightGBM + conformal, push-back LightGBM, Monte-Carlo conflict model, GRU comparator, thermal/LiDAR CPU baselines | ResNet18 RGB detector, PointNet-style LiDAR segmenter, ResNet18 thermal APU classifier, GRU turnaround predictor, rule-based fusion engine |
| Output | Model bundle `stand_readiness_bundle_v1.joblib` + manifest, test metrics, scenarios | `src/*` package, `config.yaml`, checkpoints, Streamlit + ipywidgets dashboards, MLOps/drift plan, ROI |
| Role | Scientific / validation backbone | Implementation / deployment bridge |

```mermaid
flowchart LR
  subgraph P1[Part 1 - Research and validation]
    D[Synthetic SEA data] --> Q[Quality + EDA]
    Q --> F[Features + leakage tests]
    F --> M[T1-T5 models]
    M --> E[Locked test + scenarios]
    E --> B[(Model bundle)]
  end
  subgraph P2[Part 2 - Product scaffold]
    C[config.yaml] --> S[src: data / models / train]
    S --> K[(checkpoints)]
    K --> FU[Fusion engine]
    FU --> UI[Dashboards + alerts]
    UI --> OPS[MLOps: drift, retrain, SLA]
  end
  B -. method + metrics .-> S
```

---

## 3. Part 1 — Analytical & modeling flow

### 3.1 Prediction tasks

At each turnaround milestone **t0 … t5** (Volt et al. 2026 trigger points) the system predicts:

| Task | Output | Main model | Objective |
|---|---|---|---|
| **T1** Remaining ground-handling time | minutes (point) | CatBoost, one model per milestone | Beat schedule rule by ≥ 50% at t4 |
| **T2** Prediction interval | q10 / q50 / q90 | Quantile LightGBM + conformalized quantile regression (CQR) | 75–85% coverage on test |
| **T3** Predicted Stand Release Time (PSRT) | clock time | milestone time + q50 + push-back wait model + stand-clear time | Beat SOBT-based rule |
| **T4** Bay-conflict warning | probability + alert | Monte-Carlo (1,000 samples) on PSRT distribution | Recall ≥ 0.80 with ≥ 15 min lead |
| **T5** Sensing | APU state, stand clear (FOD), LiDAR point classes, milestone events | Thermal / LiDAR CPU baselines (YOLOv8n optional) | Automate milestone capture |

**Milestones** (per row, only valid in-order milestones are used):
t0 in-block (AIBT) · t1 deplaning/unloading done · t2 refuelling started · t3 refuelling done, loading started · t4 boarding started · t5 loading done.

### 3.2 Data sources (synthetic sample v0.1)

| Table | Rows | Content | Use |
|---|---|---|---|
| `turns` | 6,028 | schedule (SOBT), actuals (AIBT, AOBT, stand release), aircraft, airline, pax, bags | targets + static features |
| `milestones` | 36,168 (34,785 valid) | per-turn milestone timestamps t0–t5 | one training row per turn × milestone |
| `process_times_truth` | 6,028 | simulator truth per process | **EDA only, never a feature** |
| `stand_plan` | 6,028 | stand, concourse group | occupancy, conflict pairs |
| `conflict_labels` | 5,992 pairs | next arrival on same stand, slack, conflict flag (6.7%) | T4 labels |
| `weather_hourly` | 720 | METAR-like hourly weather | features |
| `sensor_stream` | 921,463 | 30-s LiDAR/thermal readings (GSE counts, bridge docked, occupancy, APU temp) | event rules, GRU input |
| Thermal frames | 300 | 16-bit centi-kelvin PNG + COCO boxes (aircraft, APU plume, brake/engine hot, person, GSE, FOD) | APU / FOD classifiers |
| LiDAR frames | 200 | KITTI-style `.bin` (x, y, z, intensity) + per-point class | point segmentation |
| `data_dictionary.csv` | – | `known_at` per field (t0, per milestone, label, truth) | drives leakage rules |

**Split:** chronological by day — train 4,213 turns (Oct 1–22), validation 883 (Oct 22–26), test 932 (Oct 26–31). Test days scored **once**.

### 3.3 Flow, step by step

```mermaid
flowchart TD
  A[S1-2 Setup, paths, RUN flags] --> B[S3 Load 8 tables + dictionary]
  B --> C[S4 Quality rules + chronological split check]
  C --> D[S5-12 EDA: targets, schedule vs actual, milestones, weather, drivers, stands, sensors, frames]
  D --> E[S13 Milestone frame, availability matrix, leakage + drift tests]
  E --> F[S14 Baselines B0 B1 B2]
  F --> G[S15 T1 CatBoost + comparators]
  G --> H[S16 T2 quantiles + conformal]
  G --> I[S17 GRU sequence comparator]
  G --> J[S18 SHAP + feature reduction]
  H --> K[S19 T3 push-back + PSRT]
  K --> L[S20 T4 Monte-Carlo conflict warning]
  D --> M[S21 T5 thermal + LiDAR perception]
  L --> N[S22 Locked test evaluation]
  M --> N
  N --> O[S23 Save bundle + parity test]
  O --> P[S24 Reload + demo scenarios]
  P --> Q[S25-26 Summary, limitations, run guide]
```

| Stage | Steps | Key tasks | Objective |
|---|---|---|---|
| **Setup** | 1–2 | pip install, imports, folder discovery, `RUN_GRU / RUN_TUNING / RUN_YOLO` flags | Reproducible run on a laptop CPU (10–20 min) |
| **Load & quality** | 3–4 | Load 8 tables; check unique keys, AIBT < AOBT ≤ release, plausible ranges, missing values, split chronology | Trust the data before modeling |
| **EDA – targets** | 5 | GH_time distribution and skew, wait after handling, Kruskal-Wallis by aircraft family / airline type / hour (ε²) | Understand target and segment effects |
| **EDA – schedule vs reality** | 6 | Scheduled vs actual turn, arrival vs departure delay (Volt Fig. 1) | Show schedule-based planning is unreliable |
| **EDA – milestones** | 7 | Milestone timing, shrinking spread of remaining time, critical path (last process), Gantt of 8 turns, out-of-order rate | Justify milestone-triggered prediction |
| **EDA – weather & network** | 8 | Mann-Whitney U + bootstrap CI | Decide which effects belong in which model |
| **EDA – drivers** | 9 | Spearman, mutual information, VIF (pax / seats / bags) | Remove redundancy |
| **EDA – stands** | 10 | Occupancy heat map by hour × concourse, conflict rate, slack distribution, class balance | Frame T4 |
| **EDA – sensors** | 11–12 | Sensor timeline vs truth; rule-based refuel-start and handling-end events; thermal boxes, per-class temperatures, APU balance; LiDAR bird's-eye views, class imbalance | Measure the "cost of automation" |
| **Features & leakage** | 13 | One row per turn × valid milestone; availability matrix auto-generates feature list per milestone (19 → 24 features); never-feature, `known_at`, future-timestamp and split-disjoint tests; adversarial validation for drift | No label leakage, no hand-typed feature lists |
| **Baselines** | 14 | B0 schedule rule, B1 median by family × airline type, B2 linear regression | Denominators every model must beat |
| **T1 models** | 15 | CatBoost per milestone (early stopping on validation); LightGBM, random forest, MLP, shared LightGBM; shuffle test | Best point estimator |
| **T2 intervals** | 16 | Quantile LightGBM q10/q50/q90 → CQR widening to 80% | Calibrated uncertainty |
| **GRU comparator** | 17 | 2-layer GRU over last 24 min (48 × 30-s bins, 19 sensor channels) + static features initialising hidden state; pinball loss | Neural-network requirement, sequence view |
| **Explainability** | 18 | Exact TreeSHAP share per milestone; drop features below threshold while MAE rise < 5% | Explain and simplify |
| **T3 PSRT** | 19 | Push-back wait LightGBM (L1) on hour, weather, airline, family, departures in next 15 min, schedule slack; stand-clear sample + FOD penalty | Stand release clock time |
| **T4 conflict** | 20 | 1,000 split-normal samples per stand pair; P(release > next EIBT − 5 min); threshold for recall ≥ 0.80; scored at last milestone with ≥ 15 min lead | Early, tunable alert |
| **T5 perception** | 21 | Random forest APU on/off and FOD from thermal statistics; histogram GBM LiDAR point classifier (class weights ∝ 1/√freq, per-class IoU); optional YOLOv8n | Automate sensing on CPU |
| **Final test** | 22 | Bootstrap CIs, comparison with Volt et al., paired bootstrap + Holm, coverage by family, slices (> 20% worse flagged), PSRT, PR / reliability / confusion, lead time, daily planner view, KPIs | One honest, locked evaluation |
| **Packaging** | 23–24 | Save bundle + manifest (features, conformal widths, alert threshold, data hash, metrics); reload and parity test; JSON-request scenarios | Same contract as future API |
| **Wrap-up** | 25–26 | Headline table, limitations, run instructions | Report-ready |

### 3.4 Results recorded in the notebook (validation days)

> The saved notebook contains executed outputs up to **Step 17**. Test-day numbers (Steps 18–25) are produced when the notebook is re-run end-to-end; the figures below are from the validation days.

**Data quality & methodology**
- Split is chronological: **PASS** (69.9% / 14.6% / 15.5%).
- Leakage tests: never-features, dictionary `known_at`, split disjoint, future process times — **all PASS**.
- Adversarial validation AUC train vs validation = **0.949** → strong day-to-day drift in the synthetic sample (flagged).

**EDA highlights**
- Median GH_time 59.2 min, median actual turn 66.6 min vs 60 min scheduled; conflict rate 6.7% of stand pairs.
- Weather: bad vs good +0.8 min (p = 0.05, CI crosses 0) — minimal effect, matching Volt et al.
- Network delay: +11.2 min on actual turn (p ≈ 1e-45) → belongs to the push-back / stand-release step, not the handling model.
- Sensor event rules: refuelling start detected 100%, median error **0.74 min**, 99.3% within 2 min; handling end median error **0.35 min**, 89.3% within 2 min.

**T1 — MAE of remaining handling time (minutes, validation)**

| Model | t0 | t1 | t2 | t3 | t4 | t5 |
|---|---|---|---|---|---|---|
| **CatBoost** | **7.03** | **6.16** | **5.69** | **5.53** | **5.04** | **5.53** |
| MLP | 7.15 | 6.42 | 5.90 | 5.60 | 5.05 | 5.70 |
| Random forest | 7.22 | 6.38 | 5.96 | 5.71 | 5.30 | 5.80 |
| LightGBM | 7.31 | 6.40 | 6.05 | 5.86 | 5.45 | 5.94 |
| B2 linear | 8.13 | 7.54 | 7.33 | 5.64 | 5.04 | 6.05 |
| B1 median | 9.50 | 9.50 | 9.59 | 9.14 | 8.97 | 7.64 |
| B0 schedule | 12.63 | 11.86 | 11.63 | 10.20 | 10.08 | 9.67 |

CatBoost improves 21% from t0 to t5 and is **50% lower than the schedule rule at t4**.

**T2 — intervals:** raw quantile coverage ≈ 67% → after conformal widening **80.3%** at every milestone; mean width shrinks from 21.6 min (t0) to 13.1 min (t4).

### 3.5 Demo scenarios (Step 24)
- **Scenario 1 – estimate settles** (AS B737-800, stand N02): interval narrows t0 → t5 and contains the actual handling end.
- **Scenario 2 – bay conflict caught early** (AA A321, stand D01, late fuel truck): next A321 due on same stand; alert must fire ≥ 15 min ahead.

### 3.6 Limitations (stated in notebook)
- All data synthetic and uncalibrated; near-additive process times make linear regression competitive late in the turn.
- Synthetic conflicts are mostly large overlaps → optimistic precision/recall.
- Sensor readings derive from truth + noise; perception models are CPU baselines, not YOLOv8n / PointNet++ on real data.
- One airport, 30 days, 36 stands; US network delay used as CTOT proxy.
- Conformal widths and alert threshold fitted on only 4–5 validation days.

---

## 4. Part 2 — Operational product flow

### 4.1 Architecture

```mermaid
flowchart LR
  subgraph Sensors
    R[RGB camera]
    L[3D LiDAR]
    T[Thermal camera]
    O[Ops milestones + static flight data]
  end
  R --> M1a[1a RGBCNN ResNet18: presence + bbox]
  L --> M1b[1b PointNetSeg: per-point class]
  T --> M2[2 APUClassifier ResNet18: APU ON/OFF]
  O --> M3[3 TurnaroundGRU: TOBT offset + delay flag]
  M1a --> FE[4 Fusion engine]
  M1b --> FE
  M2 --> FE
  M3 --> FE
  FE --> ST[Ramp status GREEN / AMBER / RED]
  ST --> DB[Streamlit / ipywidgets dashboard]
  ST --> GSE[Automated GSE dispatch alerts]
```

### 4.2 Project structure

```
config.yaml                 seed, device, dataset sizes, per-module hyper-parameters, fusion thresholds
requirements.txt            torch, torchvision, numpy, pandas, scikit-learn, pyyaml, streamlit, plotly ...
src/models.py               RGBCNN, PointNetSeg, APUClassifier, TurnaroundGRU
src/data.py                 deterministic synthetic generators + real-dataset adapter hooks
src/train.py                train_rgb / train_lidar / train_apu / train_turnaround (+ AMP on GPU)
src/fusion.py               load_models, apu_violation, collision_risk, delay_risk, ramp_status, run_inference
src/dashboard.py            Streamlit live dashboard (simulated sensor feed)
src/demo.py                 end-to-end: train all 4 -> fusion on a snapshot -> report
scripts/download_real_datasets.py   AirportVehicleDataset (Kaggle), SiRLab Aviation (HF), EPFL APU thermography, turnaround paper data
checkpoints/                rgb_cnn.pt, lidar_seg.pt, apu_clf.pt, turnaround_gru.pt
```

### 4.3 Modules

| Module | Model | Input | Output | Key config |
|---|---|---|---|---|
| 1a RGB perception | ResNet18 backbone, multi-label presence + per-class bbox head (YOLOv8n swap-in) | RGB 224×224 | aircraft / GSE / person / FOD presence | 8 epochs, bs 16 |
| 1b LiDAR segmentation | PointNet-style (shared MLP + global max-pool + seg head) | N×4 points (xyz + intensity), N = 1,024 | per-point class (aircraft, GSE, person, background) | 8 epochs |
| 2 APU compliance | ResNet18 binary classifier | thermal 128×128 | P(APU ON) | 6 epochs |
| 3 Turnaround predictor | GRU (hidden 64) + MLP over milestone sequence + 5 static features | 10-step × 8-milestone sequence | TOBT offset (min) + delay flag; loss MSE + 0.5·BCE | 12 epochs |
| 4 Fusion engine | Rules + scores | outputs of 1a–3 | ramp status, violations, alerts | APU ≥ 0.75, collision < 15 m, delay ≥ 10 min |

**Fusion logic** (`src/fusion.py`):
- APU violation if P(ON) ≥ 0.75 (HIGH if > 0.9).
- Collision risk if GSE/person cluster centroid is within 15 m of aircraft centroid (HIGH if < 6 m).
- Delay risk LOW < 10 min · MEDIUM 10–20 min · HIGH ≥ 20 min.
- Issue score: APU +2, each collision +2, delay HIGH +1 / MEDIUM +0.5 → **GREEN** (0), **AMBER** (< 3), **RED** (≥ 3).

### 4.4 Flow, step by step

| Stage | Steps | Key tasks | Objective |
|---|---|---|---|
| **Scaffold** | 27–30 | Create `src/`, `requirements.txt`, optional YOLO/Kaggle deps, `config.yaml` | Single source of configuration |
| **Model & data code** | 31–32 | Four architectures; synthetic generators for RGB, LiDAR, thermal, turnaround | Runs out of the box, no external data |
| **Training** | 33 | Train loops with metrics (accuracy, IoU, mIoU, F1, MAE/RMSE/R²); save checkpoints | Reproducible model artefacts |
| **Fusion & UI** | 34–36 | Fusion/inference engine, Streamlit dashboard, `python -m src.demo` | Decisions, not just metrics |
| **Real data hooks & docs** | 37–38 | Download helpers, project README | Path to production data |
| **Runtime** | 39–42 | Install, CUDA + AMP + pinned memory, 3 training iterations, tunnel/browser access to dashboard | GPU-ready execution |
| **Inference & dashboard** | 43–44 | `AirportRampPredictor.predict()`; in-notebook ipywidgets dashboard with 3D Plotly LiDAR | Self-contained interactive demo |
| **Delay analytics** | 45–51 | Correlation of static factors (class, weight, speed, weather, cargo) with delay; linear regression; custom scenario predictor; LOW/MEDIUM/HIGH tests; sensitivity and 2-D interaction heat maps; HIGH-risk combinations over 100k samples | Explain delay drivers to operations |
| **Operational use cases** | 52–56, 59–64 | UA412 inbound timeline at KSEA; Gate B12 walk-through across all modules; 36-milestone ramp checklist with 2-min deviation trigger; TOBT sensitivity to 1-min delay; GREEN/RED scenarios; > 1 h cascading delay after bay change with department delay quotients; automated GSE dispatch (15-min head start) | Show value in real ramp situations |
| **Business case** | 57 | Cost-benefit for 10 gates | Justify investment |
| **MLOps** | 65–69 | Drift detection (rolling 7-day MAE > 10 min, KS test, PSI > 0.20), warm-start retraining, registry, canary + rollback; PSI threshold study | Keep models reliable in production |
| **SLA report** | 68, 70 | Metrics vs SLA targets for all four modules | Readiness gate |

### 4.5 Results reported in Part 2 (synthetic data)

| Module | Metric | Result | SLA target |
|---|---|---|---|
| RGB perception (FOD & GSE) | presence accuracy | 99.25% | ≥ 95% |
| LiDAR segmentation | mean IoU | 96.41% | ≥ 90% |
| Thermal APU compliance | F1 | 100% | ≥ 95% |
| GRU turnaround predictor | MAE | 7.90 min | ≤ 10 min |

- **GSE dispatch:** bay change B12 → C24 adds 5.5 min GSE transit; exceeds the 3-min trigger → high-priority dispatch; Ground Support carried the largest delay quotient (0.45) in the cascading scenario.
- **PSI threshold 0.20:** cuts retraining triggers from > 90% to ≈ 46% of windows while still catching seasonal shifts.
- **ROI (10 gates):** capex $225,000 ($17,500/gate + $50,000 integration), opex $12,000/yr; assumed savings $33,750/month (75% of $45,000 baseline losses) → **≈ 6.7-month payback**, ≈ $405k/yr.

**Caveats for the presentation**
- Part 2 metrics come from synthetic generators that are easy to separate; near-perfect scores show the pipeline works, not real-world accuracy.
- The static delay regression (Steps 45–51) fits R² = 1.0 because the synthetic delay is defined as 6 × (sum of five normalized factors); use it as an explainer, not evidence.
- ROI uses assumed cost and loss inputs; label as illustrative.

---

## 5. How Part 1 and Part 2 connect

| Concern | Part 1 | Part 2 |
|---|---|---|
| Turnaround forecast | CatBoost + CQR + PSRT + conflict probability (validated) | GRU TOBT offset feeding fusion delay risk |
| Perception | Thermal APU/FOD RF, LiDAR GBM (CPU baselines) | ResNet18 RGB/thermal, PointNet LiDAR (GPU-ready) |
| Decision | Bay-conflict alert ≥ 15 min ahead | Unified GREEN / AMBER / RED ramp status + GSE dispatch |
| Packaging | joblib bundle + manifest + JSON scenarios | `src/` package, checkpoints, dashboards |
| Operations | Locked test, drift AUC, limitations | PSI/KS drift, retraining, SLA, ROI |

## 6. Next steps
1. Re-run Part 1 end-to-end to record locked-test T1–T5 numbers and the scenario charts.
2. Calibrate the simulator to BTS/SEA data and make processes less additive.
3. Replace CPU perception baselines with YOLOv8n and PointNet++ trained on AirportVehicleDataset / SiRLab.
4. Feed Part 1's PSRT and conflict probability into the Part 2 fusion engine as the delay signal.
5. Refit conformal widths and the alert threshold on full validation months; pilot on a few SEA stands.

## 7. Tech stack
Python 3.10–3.12 · pandas, pyarrow · scikit-learn · CatBoost · LightGBM · PyTorch (GRU, ResNet18, PointNet) · SHAP · SciPy · matplotlib, seaborn, Plotly · Streamlit, ipywidgets · joblib · optional Ultralytics YOLOv8n.
