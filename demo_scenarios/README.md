# Demo test scenarios (sample v0.1, test days)

Three scenarios for demonstrating the API and the Streamlit dashboard. Each JSON file holds, per milestone:
the **request** the replay or dashboard sends to `POST /predict/turn` (Phase 4.11 schema), the **expected response** (remaining minutes q10/q50/q90, TOBT and its 80% interval, PSRT, top two reasons, plus conflict fields in scenario 2), and a **text_view** line — the sentence the dashboard's text mode should print. Times are local (Pacific). Numbers come from the models used in the test rehearsal (CatBoost, quantile LightGBM with conformal widening), scored on locked test days of the synthetic sample. Real-data versions will differ.

| File | Scenario | What to show | Visual mode | Pass check |
| --- | --- | --- | --- | --- |
| `scenario_1.json`, `scenario1_estimate_settles.png` | AS B737-800, stand N02, 28 Oct, in-block 11:39 | The estimate settles: t0 says 12:36 (80% 12:28-12:53), t5 says 12:28 (12:25-12:34); actual end 12:29 | Turn page: interval band narrowing across t0-t5 | Actual inside every interval; band narrows from 25 to 9 min |
| `scenario_2.json`, `scenario2_conflict_alert.png` | AA A321, stand D01, 27 Oct, in-block 07:31; next AA A321 due 08:48 | Late fuel truck pushes the stand-free time past the next arrival; first alert at t1 (07:55), probability 80%, 53 min before the next in-block | Stand Gantt with red bar and blue stand-free band crossing the orange arrival line; probability-by-milestone line crossing the 0.56 threshold | Alert raised 15+ min ahead; actual release 08:54 vs next in-block 08:48 (conflict) |
| `scenario_3.json`, `scenario3_sensor_driven.png` | AS B737-800, stand N08, 27 Oct, in-block 13:22 | LiDAR confirms the fuel truck 27 min late (13:59); estimate moves from 14:20 at t0 to 14:35 at t2. After push-back (14:32) thermal and LiDAR see an object on the stand: stand-free time moves from 14:36 to 14:43 | Sensor timeline (fuel trucks, APU plume, warm-object flag) above the prediction points | Sensor event matches true refuelling start; stand-clear alert appears within one minute of push-back |

## How to run each in the demo

1. Start the system (`docker compose up`), open the dashboard, choose the scenario's day in the replay controls.
2. **Text mode:** open the turn page and switch to text; each milestone prints its `text_view` line as the replay reaches it.
3. **Visual mode:** the same page draws the chart shown in the matching PNG.
4. Without the dashboard: send each `request` from the JSON to `http://localhost:8000/docs` (POST /predict/turn) and compare the answer with `expected_response` (allow 0.5 min for rounding).

## Honest notes for the presenter

- Scenario 1: the interval was wide at t0 (25 min); say so — that is why milestone updates matter.
- Scenario 2: the t0 probability (46%) was below the threshold; the alert came at t1 once deplaning finished late. The conflict was real (11 min overlap).
- Scenario 3: the model overestimated handling end (14:35 vs actual 14:30); the after-object stand-free estimate (14:43) was 5 min later than the actual release (14:38).
