"""
stand_readiness_model.py
========================

Predictive Stand Readiness (SEA) - model file for the 590 capstone.

This module holds everything the notebook trains and later re-loads to test
scenarios:

* the project constants (milestones, feature groups, never-feature list),
* feature preparation shared by training and serving (so the two never drift),
* ``StandReadinessBundle``: one object that carries
    - T1  remaining ground-handling time, CatBoost point model per milestone
    - T2  80% interval, quantile LightGBM (q10/q50/q90) + conformal widening
    - T3  push-back wait model and stand-clear time sample -> PSRT
    - T4  bay-conflict probability from the PSRT distribution + alert threshold
  plus ``predict_frame`` (batch), ``predict_request`` (one JSON request, same
  shape as demo_scenarios/scenario_*.json) and ``save`` / ``load``.
* evaluation helpers (metrics, bootstrap confidence intervals, Holm correction).

The notebook imports it with::

    import stand_readiness_model as srm
    bundle = srm.StandReadinessBundle.load("models/stand_readiness_bundle_v1.joblib")

Data used with it is the synthetic sample v0.1 (not calibrated to BTS):
results are a rehearsal, not SEA facts.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

__version__ = "1.0.0"

# ---------------------------------------------------------------------------
# 1. Project constants
# ---------------------------------------------------------------------------
LOCAL_TZ = "America/Los_Angeles"
MILESTONES = ["t0", "t1", "t2", "t3", "t4", "t5"]
MILESTONE_LABELS = {
    "t0": "in-block",
    "t1": "deplaning and unloading done",
    "t2": "refuelling started",
    "t3": "loading started, refuelling done",
    "t4": "boarding started",
    "t5": "loading done",
}

STATIC_NUM = [
    "seats", "sched_turn_min", "inbound_arr_delay_min", "pax_in_est",
    "pax_out_est", "bags_in_est", "bags_out_est", "hour_local", "weekday",
    "wx_temp_c",
]
STATIC_BOOL = ["first_wave", "wx_bad_weather"]
CAT_COLS = ["airline", "airline_type", "aircraft_family", "wx_surface"]
PROCESS_COLS = [
    "deplaning_e", "unloading_e", "refueling_s", "refueling_e",
    "loading_s", "loading_e", "boarding_s",
]
DERIVED = ["milestone_min", "avail_turn_min", "min_to_sobt"]
CANDIDATE_FEATURES = STATIC_NUM + STATIC_BOOL + CAT_COLS + PROCESS_COLS + DERIVED

# Fields that must never enter a model (labels or only known afterwards).
NEVER_FEATURES = {
    "aobt_utc", "actual_turn_min", "stand_release_utc", "network_delay_flag",
    "gh_time_min", "remaining_gh_min", "conflict", "slack_min",
}

TARGET = "remaining_gh_min"
QUANTILES = (0.1, 0.5, 0.9)
Z90 = 1.2815515655446004          # standard-normal 90th percentile
SAFETY_BUFFER_MIN = 5.0           # stand must be free 5 min before next in-block
MIN_LEAD_MIN = 15.0               # alerts later than this are too late to act on

PUSH_FEATURES = [
    "hour_local", "weekday", "first_wave", "wx_bad_weather", "wx_temp_c",
    "airline", "airline_type", "aircraft_family", "sched_slack_min",
    "dep_next_15",
]

FEATURE_LABELS = {
    "seats": "seats", "sched_turn_min": "scheduled turn",
    "inbound_arr_delay_min": "arrival delay",
    "pax_in_est": "arriving passengers", "pax_out_est": "departing passengers",
    "bags_in_est": "bags to unload", "bags_out_est": "bags to load",
    "hour_local": "hour of day", "weekday": "weekday",
    "wx_temp_c": "temperature", "first_wave": "first wave",
    "wx_bad_weather": "bad weather", "airline": "airline",
    "airline_type": "airline type", "aircraft_family": "aircraft family",
    "wx_surface": "runway surface", "deplaning_e": "deplaning end",
    "unloading_e": "unloading end", "refueling_s": "refuelling start",
    "refueling_e": "refuelling end", "loading_s": "loading start",
    "loading_e": "loading end", "boarding_s": "boarding start",
    "milestone_min": "minutes since in-block",
    "avail_turn_min": "available turn time",
    "min_to_sobt": "time to scheduled off-block",
}


# ---------------------------------------------------------------------------
# 2. Feature preparation (shared by training and serving)
# ---------------------------------------------------------------------------
def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add available-turn and time-to-SOBT features (needs aibt_utc, sobt_utc, milestone_min)."""
    out = df.copy()
    aibt = pd.to_datetime(out["aibt_utc"], utc=True)
    sobt = pd.to_datetime(out["sobt_utc"], utc=True)
    out["avail_turn_min"] = (sobt - aibt).dt.total_seconds() / 60.0
    out["min_to_sobt"] = out["avail_turn_min"] - out["milestone_min"].astype(float)
    return out


def build_milestone_frame(milestones: pd.DataFrame, turns: pd.DataFrame,
                          valid_only: bool = True) -> pd.DataFrame:
    """Join each milestone row with the turn's times and add derived features."""
    keep = ["turn_id", "aibt_utc", "sobt_utc", "sibt_utc", "stand_id",
            "aobt_utc", "stand_release_utc"]
    keep = [c for c in keep if c in turns.columns]
    df = milestones.merge(turns[keep], on="turn_id", how="left")
    if valid_only and "milestone_valid" in df.columns:
        df = df[df["milestone_valid"].astype(bool)].copy()
    df = add_derived(df)
    return df.reset_index(drop=True)


def feature_availability(df: pd.DataFrame) -> pd.DataFrame:
    """Share of non-missing values per milestone and candidate feature."""
    rows = {}
    for m in MILESTONES:
        sub = df[df["milestone"] == m]
        rows[m] = {c: (sub[c].notna().mean() if c in sub.columns and len(sub) else 0.0)
                   for c in CANDIDATE_FEATURES}
    return pd.DataFrame(rows).T[CANDIDATE_FEATURES]


def select_features(avail: pd.DataFrame, min_share: float = 0.5) -> dict:
    """Feature list per milestone = candidate features known in >= min_share of rows."""
    feats = {}
    for m in avail.index:
        cols = [c for c in avail.columns if avail.loc[m, c] >= min_share]
        bad = set(cols) & NEVER_FEATURES
        if bad:
            raise ValueError(f"Leakage: {bad} selected at {m}")
        feats[m] = cols
    return feats


def _to_float(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(float)
    if s.dtype == object:
        s = s.map(lambda v: 1.0 if v is True else (0.0 if v is False else v))
    return pd.to_numeric(s, errors="coerce").astype(float)


def prepare_X(df: pd.DataFrame, cols: list, kind: str, cat_levels: dict | None = None) -> pd.DataFrame:
    """Build a model matrix.

    kind="catboost": categoricals as strings ("missing" for NaN), others float.
    kind="lgbm":     categoricals as pandas Categorical with fixed levels.
    """
    X = pd.DataFrame(index=df.index)
    for c in cols:
        s = df[c] if c in df.columns else pd.Series(np.nan, index=df.index)
        if c in CAT_COLS:
            s = s.astype(object).where(s.notna(), "missing").astype(str).astype(object)
            if kind == "lgbm":
                levels = (cat_levels or {}).get(c)
                s = pd.Categorical(s, categories=levels) if levels is not None else s.astype("category")
            X[c] = s
        else:
            X[c] = _to_float(s)
    return X


def cat_indices(cols: list) -> list:
    return [i for i, c in enumerate(cols) if c in CAT_COLS]


# ---------------------------------------------------------------------------
# 3. The bundle
# ---------------------------------------------------------------------------
class StandReadinessBundle:
    """All trained parts of the stand-readiness system in one saveable object."""

    def __init__(self, feature_lists: dict, cat_levels: dict, seed: int = 590):
        self.version = __version__
        self.created_utc = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        self.seed = seed
        self.feature_lists = feature_lists          # milestone -> [features]
        self.cat_levels = cat_levels                # categorical -> [levels]
        self.point_models: dict = {}                # milestone -> CatBoostRegressor
        self.quantile_models: dict = {}             # milestone -> {q: LGBMRegressor}
        self.conformal_width: dict = {}             # milestone -> minutes
        self.push_model = None                      # LGBMRegressor (push-back wait)
        self.push_resid_sample = np.array([0.0])    # residual sample (validation)
        self.stand_clear_sample = np.array([3.0])   # minutes after push-back (train)
        self.object_left_extra_min = 6.5            # added when stand-clear check sees an object
        self.alert_threshold = 0.5
        self.seats_by_family: dict = {}
        self.airline_type_by_airline: dict = {}
        self.pax_in_by_family: dict = {}
        self.metadata: dict = {}

    # ------------------------------------------------------------------ fit
    def fit_point_models(self, train: pd.DataFrame, valid: pd.DataFrame | None = None,
                         params: dict | None = None, verbose: bool = False) -> None:
        """T1: one CatBoost regressor per milestone (validation used only for early stopping)."""
        from catboost import CatBoostRegressor, Pool
        p = dict(loss_function="RMSE", iterations=1000, learning_rate=0.05, depth=6,
                 l2_leaf_reg=3.0, random_seed=self.seed, verbose=0)
        if params:
            p.update(params)
        for m in MILESTONES:
            cols = self.feature_lists[m]
            tr = train[train["milestone"] == m]
            if tr.empty:
                continue
            Xtr = prepare_X(tr, cols, "catboost")
            pool_tr = Pool(Xtr, tr[TARGET].values, cat_features=cat_indices(cols))
            model = CatBoostRegressor(**p)
            if valid is not None and (valid["milestone"] == m).any():
                va = valid[valid["milestone"] == m]
                pool_va = Pool(prepare_X(va, cols, "catboost"), va[TARGET].values,
                               cat_features=cat_indices(cols))
                model.fit(pool_tr, eval_set=pool_va, early_stopping_rounds=50,
                          use_best_model=True)
            else:
                model.fit(pool_tr)
            self.point_models[m] = model
            if verbose:
                print(f"  CatBoost {m}: {model.tree_count_} trees")

    def fit_quantile_models(self, train: pd.DataFrame, params: dict | None = None) -> None:
        """T2: LightGBM quantile models q10/q50/q90 per milestone."""
        from lightgbm import LGBMRegressor
        p = dict(n_estimators=500, learning_rate=0.05, num_leaves=31,
                 min_child_samples=20, subsample=0.9, subsample_freq=1,
                 colsample_bytree=0.9, random_state=self.seed, verbose=-1)
        if params:
            p.update(params)
        for m in MILESTONES:
            cols = self.feature_lists[m]
            tr = train[train["milestone"] == m]
            if tr.empty:
                continue
            Xtr = prepare_X(tr, cols, "lgbm", self.cat_levels)
            self.quantile_models[m] = {}
            for q in QUANTILES:
                mdl = LGBMRegressor(objective="quantile", alpha=q, **p)
                mdl.fit(Xtr, tr[TARGET].values)
                self.quantile_models[m][q] = mdl

    def raw_quantiles(self, df: pd.DataFrame) -> pd.DataFrame:
        """Un-widened q10/q50/q90 (sorted so they never cross)."""
        out = pd.DataFrame(index=df.index, columns=["q10_raw", "q50_raw", "q90_raw"], dtype=float)
        for m in MILESTONES:
            idx = df.index[df["milestone"] == m]
            if len(idx) == 0 or m not in self.quantile_models:
                continue
            X = prepare_X(df.loc[idx], self.feature_lists[m], "lgbm", self.cat_levels)
            preds = np.column_stack([self.quantile_models[m][q].predict(X) for q in QUANTILES])
            preds = np.sort(preds, axis=1)
            out.loc[idx, ["q10_raw", "q50_raw", "q90_raw"]] = preds
        return out

    def fit_conformal(self, valid: pd.DataFrame, coverage: float = 0.80) -> dict:
        """Conformalized quantile regression: widen [q10, q90] per milestone on validation rows."""
        raw = self.raw_quantiles(valid)
        for m in MILESTONES:
            mask = (valid["milestone"] == m).values
            if mask.sum() == 0:
                continue
            y = valid.loc[mask, TARGET].values
            lo = raw.loc[mask, "q10_raw"].values
            hi = raw.loc[mask, "q90_raw"].values
            scores = np.maximum(lo - y, y - hi)
            n = len(scores)
            level = min(1.0, math.ceil((n + 1) * coverage) / n)
            self.conformal_width[m] = float(np.quantile(scores, level, method="higher"))
        return self.conformal_width

    def fit_pushback(self, t0_train: pd.DataFrame, t0_valid: pd.DataFrame,
                     stand_clear_min: np.ndarray) -> None:
        """T3: push-back wait (AOBT - GH end) with LightGBM (L1 loss); stand-clear sample."""
        from lightgbm import LGBMRegressor
        Xtr = prepare_X(t0_train, PUSH_FEATURES, "lgbm", self.cat_levels)
        self.push_model = LGBMRegressor(objective="regression_l1", n_estimators=300,
                                        learning_rate=0.05, num_leaves=15,
                                        random_state=self.seed, verbose=-1)
        self.push_model.fit(Xtr, t0_train["pushback_wait_min"].values)
        Xva = prepare_X(t0_valid, PUSH_FEATURES, "lgbm", self.cat_levels)
        resid = t0_valid["pushback_wait_min"].values - self.push_model.predict(Xva)
        self.push_resid_sample = np.asarray(resid, dtype=float)
        self.stand_clear_sample = np.asarray(stand_clear_min, dtype=float)

    # -------------------------------------------------------------- predict
    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict for rows that carry a 'milestone' column.

        Returns columns: point (CatBoost), q10_raw..q90_raw, q10/q50/q90 (80% conformal
        interval around the LightGBM median), all in minutes of remaining handling time.
        """
        out = self.raw_quantiles(df)
        out["point"] = np.nan
        for m in MILESTONES:
            idx = df.index[df["milestone"] == m]
            if len(idx) == 0:
                continue
            if m in self.point_models:
                X = prepare_X(df.loc[idx], self.feature_lists[m], "catboost")
                out.loc[idx, "point"] = self.point_models[m].predict(X)
            w = self.conformal_width.get(m, 0.0)
            out.loc[idx, "q10"] = (out.loc[idx, "q10_raw"] - w).clip(lower=0)
            out.loc[idx, "q90"] = out.loc[idx, "q90_raw"] + w
        out["q50"] = out["q50_raw"].clip(lower=0)
        out["q10"] = np.minimum(out["q10"], out["q50"])
        out["q90"] = np.maximum(out["q90"], out["q50"])
        return out

    def predict_pushback(self, df: pd.DataFrame, remaining_q50: np.ndarray) -> np.ndarray:
        """Predicted push-back wait; schedule slack is computed from the predicted handling end."""
        tmp = df.copy()
        tmp["sched_slack_min"] = tmp["min_to_sobt"].astype(float) - np.asarray(remaining_q50, dtype=float)
        if "dep_next_15" not in tmp.columns:
            tmp["dep_next_15"] = np.nan
        X = prepare_X(tmp, PUSH_FEATURES, "lgbm", self.cat_levels)
        return np.clip(self.push_model.predict(X), 0, None)

    def psrt_samples(self, q10, q50, q90, push_pred, n: int = 1000, rng=None) -> np.ndarray:
        """Monte-Carlo minutes from the decision time to stand release, shape (rows, n).

        Remaining handling time ~ split-normal fitted to (q10, q50, q90); push-back wait =
        predicted value + validation residual; stand clear = empirical training sample.
        """
        rng = np.random.default_rng(self.seed) if rng is None else rng
        q10, q50, q90 = (np.asarray(a, dtype=float).reshape(-1, 1) for a in (q10, q50, q90))
        push_pred = np.asarray(push_pred, dtype=float).reshape(-1, 1)
        k = q50.shape[0]
        z = rng.standard_normal((k, n))
        sd_lo = np.maximum((q50 - q10) / Z90, 0.1)
        sd_hi = np.maximum((q90 - q50) / Z90, 0.1)
        remaining = np.where(z < 0, q50 + z * sd_lo, q50 + z * sd_hi).clip(min=0)
        push = (push_pred + rng.choice(self.push_resid_sample, size=(k, n))).clip(min=0)
        clear = rng.choice(self.stand_clear_sample, size=(k, n))
        return remaining + push + clear

    def conflict_probability(self, q10, q50, q90, push_pred, deadline_min, n: int = 1000,
                             rng=None) -> np.ndarray:
        """P(stand release later than the deadline); deadline in minutes after the decision time."""
        samples = self.psrt_samples(q10, q50, q90, push_pred, n=n, rng=rng)
        deadline = np.asarray(deadline_min, dtype=float).reshape(-1, 1)
        return (samples > deadline).mean(axis=1)

    def top_reasons(self, row_df: pd.DataFrame, milestone: str, k: int = 2) -> list:
        """Top-k CatBoost SHAP contributions for one row, as readable strings."""
        from catboost import Pool
        if milestone not in self.point_models:
            return []
        cols = self.feature_lists[milestone]
        X = prepare_X(row_df, cols, "catboost")
        shap = self.point_models[milestone].get_feature_importance(
            Pool(X, cat_features=cat_indices(cols)), type="ShapValues")[0, :-1]
        order = np.argsort(-np.abs(shap))[:k]
        return [f"{FEATURE_LABELS.get(cols[i], cols[i])} ({shap[i]:+.1f} min)" for i in order]

    # ---------------------------------------------------------- one request
    def request_to_frame(self, req: dict) -> pd.DataFrame:
        """Turn one JSON request (Phase 4.11 contract / demo scenario) into a feature row."""
        sibt = pd.Timestamp(req["sibt_utc"])
        aibt = pd.Timestamp(req["aibt_utc"])
        sobt = pd.Timestamp(req["sobt_utc"])
        sobt_local = sobt.tz_convert(LOCAL_TZ)
        fam = req.get("aircraft_family")
        airline = req.get("airline")
        w = req.get("weather", {}) or {}
        row = {
            "turn_id": req.get("turn_id"), "stand_id": req.get("stand_id"),
            "airline": airline,
            "airline_type": req.get("airline_type", self.airline_type_by_airline.get(airline)),
            "aircraft_family": fam,
            "seats": req.get("seats", self.seats_by_family.get(fam, np.nan)),
            "sched_turn_min": (sobt - sibt).total_seconds() / 60.0,
            "inbound_arr_delay_min": (aibt - sibt).total_seconds() / 60.0,
            "pax_in_est": req.get("pax_in_est", self.pax_in_by_family.get(fam, np.nan)),
            "pax_out_est": req.get("pax_out_est", np.nan),
            "bags_in_est": req.get("bags_in_est", np.nan),
            "bags_out_est": req.get("bags_out_est", np.nan),
            "hour_local": sobt_local.hour, "weekday": sobt_local.weekday(),
            "first_wave": sobt_local.hour < 8,
            "wx_temp_c": w.get("temp_c", np.nan),
            "wx_bad_weather": w.get("bad_weather", np.nan),
            "wx_surface": w.get("surface", np.nan),
            "milestone": req.get("milestone", "t0"),
            "milestone_min": float(req.get("minutes_since_in_block", 0.0)),
            "aibt_utc": aibt, "sobt_utc": sobt, "sibt_utc": sibt,
            "dep_next_15": req.get("dep_next_15", np.nan),
        }
        pt = req.get("process_times_min", {}) or {}
        for c in PROCESS_COLS:
            row[c] = pt.get(c, np.nan)
        return add_derived(pd.DataFrame([row]))

    def predict_request(self, req: dict, next_eibt_utc=None, object_on_stand: bool = False,
                        n_samples: int = 1000) -> dict:
        """Answer one request: remaining minutes, TOBT, PSRT, reasons, optional conflict fields."""
        df = self.request_to_frame(req)
        m = df.loc[0, "milestone"]
        pred = self.predict_frame(df).iloc[0]
        push = float(self.predict_pushback(df, [pred["q50"]])[0])
        clear = float(np.median(self.stand_clear_sample)) + (self.object_left_extra_min if object_on_stand else 0.0)
        decision = df.loc[0, "aibt_utc"] + pd.Timedelta(minutes=float(df.loc[0, "milestone_min"]))

        def loc(ts):
            return ts.tz_convert(LOCAL_TZ).strftime("%H:%M")

        tobt = decision + pd.Timedelta(minutes=float(pred["q50"]))
        resp = {
            "milestone": m,
            "decision_local": loc(decision),
            "remaining_min": {k: round(float(pred[k]), 1) for k in ("q10", "q50", "q90")},
            "catboost_remaining_min": round(float(pred["point"]), 1),
            "catboost_gh_min": round(float(df.loc[0, "milestone_min"] + pred["point"]), 1),
            "tobt_local": loc(tobt),
            "tobt_interval_local": [loc(decision + pd.Timedelta(minutes=float(pred["q10"]))),
                                    loc(decision + pd.Timedelta(minutes=float(pred["q90"])))],
            "psrt_local": loc(tobt + pd.Timedelta(minutes=push + clear)),
            "pushback_wait_min": round(push, 1),
            "top_reasons": self.top_reasons(df, m),
            "model_version": f"stand-readiness-{self.version}",
        }
        if next_eibt_utc is not None:
            next_eibt = pd.Timestamp(next_eibt_utc)
            lead = (next_eibt - decision).total_seconds() / 60.0
            deadline = lead - SAFETY_BUFFER_MIN
            rng = np.random.default_rng(self.seed)
            prob = float(self.conflict_probability([pred["q10"]], [pred["q50"]], [pred["q90"]],
                                                   [push], [deadline], n=n_samples, rng=rng)[0])
            resp.update({
                "next_eibt_local": loc(next_eibt),
                "conflict_probability": round(prob, 2),
                "lead_min": round(lead, 1),
                "alert": bool(prob >= self.alert_threshold and lead >= MIN_LEAD_MIN),
            })
        return resp

    # ------------------------------------------------------------ save/load
    def manifest(self) -> dict:
        return {
            "version": self.version, "created_utc": self.created_utc, "seed": self.seed,
            "feature_lists": self.feature_lists,
            "conformal_width_min": self.conformal_width,
            "alert_threshold": self.alert_threshold,
            "metadata": self.metadata,
        }

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        with open(path.with_suffix(".manifest.json"), "w") as f:
            json.dump(self.manifest(), f, indent=2, default=str)
        return path

    @staticmethod
    def load(path) -> "StandReadinessBundle":
        obj = joblib.load(path)
        if not isinstance(obj, StandReadinessBundle):
            raise TypeError("File does not hold a StandReadinessBundle")
        return obj


# ---------------------------------------------------------------------------
# 4. Evaluation helpers
# ---------------------------------------------------------------------------
def regression_metrics(y, p) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    err = p - y
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE_%": float(np.mean(np.abs(err) / np.maximum(np.abs(y), 1.0)) * 100),
        "within_5min_%": float(np.mean(np.abs(err) <= 5) * 100),
    }


def gh_metrics(gh_true, gh_pred) -> dict:
    """Metrics on total GH_time (comparable with Volt et al.)."""
    return regression_metrics(gh_true, gh_pred)


def bootstrap_mae_ci(y, p, n_boot: int = 1000, seed: int = 590, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    ae = np.abs(np.asarray(p, float) - np.asarray(y, float))
    idx = rng.integers(0, len(ae), size=(n_boot, len(ae)))
    stats = ae[idx].mean(axis=1)
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def paired_bootstrap_diff(y, p_a, p_b, n_boot: int = 1000, seed: int = 590):
    """MAE(b) - MAE(a) with 95% CI and a two-sided bootstrap p-value (positive = a better)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    d = np.abs(np.asarray(p_b, float) - y) - np.abs(np.asarray(p_a, float) - y)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    stats = d[idx].mean(axis=1)
    p_val = 2 * min((stats <= 0).mean(), (stats >= 0).mean())
    return float(d.mean()), float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975)), float(min(p_val, 1.0))


def holm_correction(p_values) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def interval_coverage(y, lo, hi) -> dict:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return {"coverage_%": float(np.mean((y >= lo) & (y <= hi)) * 100),
            "mean_width_min": float(np.mean(hi - lo))}


def file_sha256(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()
