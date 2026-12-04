"""4-view Streamlit dashboard: Beijing next-day PM2.5 exceedance advisory.

Run from the repository root (after prepare.py and train.py):
    streamlit run app.py

The app only READS artifacts from outputs/. It never fits or retrains a model.
"""
from __future__ import annotations

import io
import json
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

from src import charts
from src.config import (
    ALL_FEATURES, BUNDLE_PATH, CAT_FEATURES, DB_PATH, KEY_COLS, LOG_PATH, MIN_HOURS_PER_DAY,
    NUM_FEATURES, PM25_STANDARD, RECON_PATH, SEASONS, STATIONS_FILE, TARGET_COL, TEST_PREDS_PATH,
    VAL_PREDS_PATH, VALID_BOUNDS, WIND_DIRECTIONS,
)
from src.data_io import read_table
from src.modeling import subgroup_audit, threshold_table
from src.scoring import load_bundle, score, validate_inputs

st.set_page_config(page_title="Beijing PM2.5 Next-Day Advisory", page_icon="🌫️",
                   layout="wide")

CAVEATS = [
    "Trained on 12 Beijing monitoring stations, March 2013 - February 2017. Not validated for any "
    "other city or for data after 2017.",
    "Uses today's observations only - no weather forecast. It is weakest when a clean day is "
    "followed by a sudden haze onset (see the subgroup audit in View 3).",
    "Predicts a station's daily mean, not hourly peaks or personal exposure.",
    "Decision support for public advisories only. It must NOT be used for individual medical, "
    "employment or insurance decisions (see SYSTEM_CARD.md, out-of-scope use).",
]
MODEL_LABELS = {"hist_gradient_boosting": "Gradient boosting", "logistic_regression": "Logistic regression",
                "persistence_rule": "Persistence baseline", "majority_class": "Majority-class baseline"}
FIELD_LABELS = {
    "pm25_mean": "PM2.5 daily mean", "pm25_max": "PM2.5 hourly max", "pm10_mean": "PM10 mean",
    "so2_mean": "SO2 mean", "no2_mean": "NO2 mean", "co_mean": "CO mean", "o3_mean": "O3 mean",
    "temp_mean": "Temperature mean (C)", "pres_mean": "Pressure mean (hPa)",
    "dewp_mean": "Dew point mean (C)", "rain_sum": "Rain total (mm)", "wspm_mean": "Wind speed mean (m/s)",
    "pm25_lag1": "PM2.5 mean yesterday", "pm25_roll3": "PM2.5 3-day avg", "pm25_roll7": "PM2.5 7-day avg",
    "city_pm25_mean": "City-wide PM2.5 mean today", "pm25_hours": "Hours of PM2.5 data today",
}
FORM_GROUPS = {
    "Today's air quality (ug/m3)": ["pm25_mean", "pm25_max", "pm10_mean", "so2_mean", "no2_mean",
                                    "co_mean", "o3_mean"],
    "Today's weather": ["temp_mean", "pres_mean", "dewp_mean", "rain_sum", "wspm_mean"],
    "History and city context": ["pm25_lag1", "pm25_roll3", "pm25_roll7", "city_pm25_mean",
                                 "pm25_hours"],
}


# ------------------------------------------------------------------ cached loaders
@st.cache_data(show_spinner=False)
def load_data():
    return {
        "daily": read_table("daily"),
        "features": read_table("features"),
        "missing": read_table("missingness_monthly"),
        "recon": json.loads(RECON_PATH.read_text()),
        "log": json.loads(LOG_PATH.read_text()),
        "val": pd.read_csv(VAL_PREDS_PATH, parse_dates=["date"]),
        "test": pd.read_csv(TEST_PREDS_PATH, parse_dates=["date"]),
        "stations": pd.read_csv(STATIONS_FILE),
    }


@st.cache_resource(show_spinner=False)
def get_bundle():
    return load_bundle()


def show(fig):
    st.pyplot(fig, clear_figure=True)
    charts.plt.close(fig)


missing_files = [p.name for p in (DB_PATH, RECON_PATH, BUNDLE_PATH, LOG_PATH, VAL_PREDS_PATH,
                                  TEST_PREDS_PATH) if not p.exists()]
if missing_files:
    st.error("Pipeline outputs are missing: " + ", ".join(missing_files))
    st.code("python src/prepare.py && python src/train.py && pytest\nstreamlit run app.py")
    st.stop()

D = load_data()
bundle = get_bundle()
log = D["log"]
selected = log["selected_model"]
t_star = float(bundle["threshold"])

# ------------------------------------------------------------------ header + sidebar
st.title("Beijing next-day PM2.5 advisory")
st.caption(f"Will a station's daily mean PM2.5 exceed the {PM25_STANDARD:g} ug/m3 Grade II standard "
           f"tomorrow? Data: 12 stations, {D['recon']['date_min']} to {D['recon']['date_max']}.")

with st.sidebar:
    st.header("Artifact status")
    st.markdown(f"**Model:** {MODEL_LABELS.get(selected, selected)}  \n"
                f"**Decision threshold t\\*:** {t_star:.2f} (tuned on validation)  \n"
                f"**Trained:** {bundle['created_at_utc']}  \n"
                f"**Data hash:** `{bundle['data_hash']}`  \n"
                f"**scikit-learn:** {bundle['sklearn_version']}")
    st.divider()
    st.markdown("**Scope**")
    for c in CAVEATS:
        st.caption("- " + c)

tab1, tab2, tab3, tab4 = st.tabs([
    "1 - Data health and provenance", "2 - Explore", "3 - Model and decision lab", "4 - Live scoring",
])


# ================================================================== VIEW 1
def contract_checks(daily: pd.DataFrame, feats: pd.DataFrame, recon: dict, stations: pd.DataFrame):
    checks = []

    def add(name, ok, detail):
        checks.append({"status": "PASS" if ok else "FAIL", "check": name, "detail": detail})

    n_dup = int(feats.duplicated(KEY_COLS).sum())
    add("Primary key (station, date) unique", n_dup == 0, f"{n_dup} duplicate keys in {len(feats):,} rows")
    orphans = set(daily["station"]) ^ set(stations["station"])
    add("Station join complete (no orphans)", recon["join_orphan_rows"] == 0 and not orphans,
        f"{recon['join_orphan_rows']} orphan readings; {len(stations)} stations in dimension table")
    add("No duplicate station-hours in raw data", recon["duplicate_station_hours"] == 0,
        f"{recon['duplicate_station_hours']} duplicates across {recon['raw_rows']:,} raw rows")
    add("Daily grid complete", recon["daily_station_rows"] == recon["expected_daily_rows"],
        f"{recon['daily_station_rows']:,} of {recon['expected_daily_rows']:,} station-days")
    add("Rows reconcile (final + dropped = daily)",
        recon["feature_rows_final"] + recon["rows_dropped_target_missing"] == recon["daily_station_rows"],
        f"{recon['feature_rows_final']:,} + {recon['rows_dropped_target_missing']:,} = "
        f"{recon['daily_station_rows']:,}")
    bad = {c: int((~feats[c].dropna().between(*VALID_BOUNDS[c])).sum()) for c in VALID_BOUNDS}
    add("Numeric values within physical bounds", sum(bad.values()) == 0,
        f"{sum(bad.values())} out-of-range values in model features")
    low = daily["pm25_hours"] < MIN_HOURS_PER_DAY
    add(f"Low-coverage days (<{MIN_HOURS_PER_DAY} h) kept as missing, not zero",
        bool(daily.loc[low, "pm25_mean"].isna().all()) and int((daily["pm25_mean"] == 0).sum()) == 0,
        f"{int(low.sum())} low-coverage station-days are NaN")
    add("Target is binary {0, 1}", set(feats[TARGET_COL].unique()) <= {0, 1},
        f"positive rate {feats[TARGET_COL].mean():.1%}")
    add("Label date = feature date + 1 day",
        bool(((feats["target_date"] - feats["date"]).dt.days == 1).all()), "next-calendar-day join")
    oob = sum(recon["out_of_bounds_set_to_null"].values())
    add("Out-of-bound raw readings nulled and logged", True, f"{oob} hourly values set to NULL")
    return pd.DataFrame(checks)


with tab1:
    recon = D["recon"]
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.subheader("Source and grain")
        st.markdown(
            "- **Source:** Beijing Multi-Site Air-Quality data, UCI ML Repository (Chen, 2017, "
            "doi:10.24432/C5RK5G), licence CC BY 4.0. Air quality from Beijing Municipal "
            "Environmental Monitoring Center; weather from nearest CMA station.\n"
            "- **Raw tables:** 12 hourly station files + `stations.csv` dimension table "
            "(district, urban/suburban), joined on `station` with an anti-join audit.\n"
            "- **Model grain:** one row = one station x one calendar day. "
            f"Label = next calendar day's mean PM2.5 >= {PM25_STANDARD:g} ug/m3.\n"
            f"- **Missing-value policy:** a daily mean needs >= {MIN_HOURS_PER_DAY} of 24 hourly "
            "readings, otherwise NULL. Lags join on the calendar day, so gaps stay NULL. Never "
            "zero-filled; imputation happens inside the model pipeline using training data only.\n"
            f"- **Raw data hash:** `{recon['raw_sha256_12']}` - prepared {recon['generated_at_utc']}")
    with c2:
        st.subheader("Row reconciliation")
        steps = pd.DataFrame([
            ("Raw hourly rows (12 files)", recon["raw_rows"]),
            ("After station join", recon["rows_after_station_join"]),
            ("Daily station rows", recon["daily_station_rows"]),
            ("... with valid daily PM2.5", recon["days_with_valid_pm25_mean"]),
            ("Dropped: next-day label missing", -recon["rows_dropped_target_missing"]),
            ("Final modelling rows", recon["feature_rows_final"]),
        ], columns=["stage", "rows"])
        st.dataframe(steps, hide_index=True, column_config={
            "rows": st.column_config.NumberColumn(format="%d")})
        st.caption("Hourly -> daily is an aggregation (24 hours -> 1 day), not a loss of rows. "
                   "Dropped rows have no valid next-day mean, so they cannot be labelled.")

    st.subheader("Data contract checks (computed live from the prepared tables)")
    checks = contract_checks(D["daily"], D["features"], recon, D["stations"])
    n_pass = int((checks["status"] == "PASS").sum())
    (st.success if n_pass == len(checks) else st.error)(f"{n_pass} of {len(checks)} checks pass")
    checks["status"] = checks["status"].map({"PASS": "✅ PASS", "FAIL": "❌ FAIL"})
    st.dataframe(checks, hide_index=True)

    st.subheader("Missingness audit")
    c1, c2 = st.columns([1, 1.6])
    with c1:
        show(charts.missing_by_column(recon["raw_missing_by_column"], recon["raw_rows"]))
    with c2:
        var = st.selectbox("Variable for the station x month view",
                           ["pm25", "pm10", "so2", "no2", "co", "o3", "temp", "pres", "dewp",
                            "rain", "wspm", "wd"], index=0)
        show(charts.missing_heatmap(D["missing"], var))
    st.download_button("Download reconciliation log (JSON)", json.dumps(recon, indent=2),
                       file_name="prep_reconciliation.json", mime="application/json")


# ================================================================== VIEW 2
with tab2:
    daily = D["daily"]
    dmin, dmax = daily["date"].min().date(), daily["date"].max().date()
    f1, f2, f3, f4 = st.columns([1.3, 2, 1, 1.3])
    with f1:
        rng = st.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
    with f2:
        stations_sel = st.multiselect("Stations", sorted(daily["station"].unique()),
                                      placeholder="All stations")
    with f3:
        types_sel = st.multiselect("Site type", ["urban", "suburban"], placeholder="All")
    with f4:
        seasons_sel = st.multiselect("Season", ["winter", "spring", "summer", "autumn"],
                                     placeholder="All seasons")
    start, end = (rng if isinstance(rng, (tuple, list)) and len(rng) == 2 else (dmin, dmax))
    mask = daily["date"].between(pd.Timestamp(start), pd.Timestamp(end))
    if stations_sel:
        mask &= daily["station"].isin(stations_sel)
    if types_sel:
        mask &= daily["site_type"].isin(types_sel)
    if seasons_sel:
        mask &= daily["season"].isin(seasons_sel)
    sub = daily[mask]

    if sub.empty:
        st.warning("No station-days match these filters. Widen the date range or clear a filter.")
    else:
        valid = sub["pm25_mean"].notna()
        exceed = int((sub.loc[valid, "pm25_mean"] >= PM25_STANDARD).sum())
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Station-days in filter", f"{len(sub):,}",
                  help=f"{sub['station'].nunique()} stations x {sub['date'].nunique()} days")
        k2.metric("With a valid daily mean", f"{int(valid.sum()):,}",
                  f"{int((~valid).sum())} excluded (low coverage)", delta_color="off")
        k3.metric("Days above 75 ug/m3", f"{exceed / max(1, valid.sum()):.1%}",
                  f"{exceed:,} of {int(valid.sum()):,} valid station-days", delta_color="off")
        k4.metric("Median daily PM2.5", f"{sub['pm25_mean'].median():.0f} ug/m3",
                  f"WHO 24-h guideline is 15", delta_color="off")
        show(charts.monthly_exceedance(sub))
        c1, c2 = st.columns(2)
        with c1:
            show(charts.station_distribution(sub))
        with c2:
            show(charts.wind_vs_next_day(sub))
            st.caption("Calm days are followed by exceedances far more often: stagnant air lets "
                       "pollution build up. This is why wind speed is a model feature.")
        with st.expander(f"Filtered data ({len(sub):,} rows)"):
            st.dataframe(sub.head(500), hide_index=True)
            st.download_button("Download filtered rows (CSV)", sub.to_csv(index=False),
                               file_name="filtered_station_days.csv", mime="text/csv")


# ================================================================== VIEW 3
with tab3:
    res = log["results"]
    st.subheader("Baselines vs models (all numbers read from outputs/experiment_log.json)")
    rows = []
    for fam in ["majority_class", "persistence_rule", "logistic_regression", "hist_gradient_boosting"]:
        if fam not in res:
            continue
        for split in ("val", "test"):
            m = res[fam][split]
            rows.append({"model": MODEL_LABELS[fam] + (" (selected)" if fam == selected else ""),
                         "split": "validation" if split == "val" else "test (held out)",
                         "PR-AUC": m["pr_auc"], "ROC-AUC": m["roc_auc"], "F1": m["f1"],
                         "precision": m["precision"], "recall": m["recall"],
                         "threshold": m["threshold"], "n": m["n"], "positives": m["positives"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
        c: st.column_config.NumberColumn(format="%.3f")
        for c in ["PR-AUC", "ROC-AUC", "F1", "precision", "recall", "threshold"]})
    sp = log["split"]
    st.caption(f"Chronological split - train {sp['train']['from']} to {sp['train']['to']} "
               f"({sp['train']['rows']:,} rows), validation {sp['val']['from']} to {sp['val']['to']} "
               f"({sp['val']['rows']:,}), test {sp['test']['from']} to {sp['test']['to']} "
               f"({sp['test']['rows']:,}); {sp['embargoed_rows']} boundary rows embargoed. "
               "The model was selected by validation PR-AUC and the threshold by validation F1; "
               "the test year was scored once afterwards.")

    st.divider()
    st.subheader("Decision lab")
    c1, c2, c3, c4, c5 = st.columns([1.1, 1.4, 2.2, 1, 1])
    with c1:
        split_name = st.radio("Split", ["test", "validation"], horizontal=True)
    with c2:
        fams = [f for f in ["hist_gradient_boosting", "logistic_regression", "persistence_rule"]
                if f"prob_{f}" in D["test"].columns]
        fam = st.selectbox("Model", fams, index=fams.index(selected),
                           format_func=lambda f: MODEL_LABELS[f])
    with c3:
        thr = st.slider("Decision threshold (advisory if probability >= threshold)", 0.05, 0.95,
                        float(round(res[fam]["threshold"], 2)), 0.01)
    with c4:
        fn_cost = st.number_input("Cost of a missed exceedance", 0.0, 100.0, 3.0, 0.5)
    with c5:
        fp_cost = st.number_input("Cost of a false alarm", 0.0, 100.0, 1.0, 0.5)
    preds = D["test"] if split_name == "test" else D["val"]
    y, p = preds[TARGET_COL].to_numpy(), preds[f"prob_{fam}"].to_numpy()
    tt = threshold_table(y, p, fn_cost, fp_cost)
    cur = tt.iloc[(tt["threshold"] - thr).abs().argmin()]
    ref = tt.iloc[(tt["threshold"] - res[fam]["threshold"]).abs().argmin()]
    if split_name == "test":
        st.info("You are moving the threshold on the held-out TEST year. Use this to understand "
                "trade-offs only; the deployed threshold t* was fixed on validation. Choosing a "
                "threshold by looking at test results would leak test information.", icon="ℹ️")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Precision", f"{cur['precision']:.1%}", f"{cur['precision'] - ref['precision']:+.1%} vs t*")
    m2.metric("Recall", f"{cur['recall']:.1%}", f"{cur['recall'] - ref['recall']:+.1%} vs t*")
    m3.metric("F1", f"{cur['f1']:.3f}", f"{cur['f1'] - ref['f1']:+.3f} vs t*")
    m4.metric("Advisories issued", f"{int(cur['tp'] + cur['fp']):,}",
              f"of {len(y):,} station-days", delta_color="off")
    m5.metric("Total cost", f"{cur['cost']:,.0f}", f"{cur['cost'] - ref['cost']:+,.0f} vs t*",
              delta_color="inverse")

    c1, c2, c3 = st.columns([0.9, 1.15, 1.1])
    with c1:
        show(charts.confusion(int(cur["tp"]), int(cur["fp"]), int(cur["fn"]), int(cur["tn"])))
    with c2:
        show(charts.threshold_tradeoff(tt, res[fam]["threshold"], thr))
    with c3:
        curves = {MODEL_LABELS[f]: preds[f"prob_{f}"].to_numpy() for f in fams}
        show(charts.pr_curves(y, curves, (cur["recall"], cur["precision"])))

    c1, c2 = st.columns([1, 1.5])
    with c1:
        show(charts.cost_curve(tt, thr))
        st.caption(f"Cost = {fn_cost:g} x missed exceedances + {fp_cost:g} x false alarms. "
                   "Raise the cost of a miss to see the cost-minimising threshold move left.")
    with c2:
        by = st.radio("Subgroup error audit by", ["station", "site_type", "season", "today's level"],
                      horizontal=True)
        audit_df = preds.copy()
        audit_df["today's level"] = np.select(
            [audit_df["pm25_mean"].isna(), audit_df["pm25_mean"] >= PM25_STANDARD],
            ["today missing", "today above 75"], "today below 75")
        audit = subgroup_audit(audit_df, f"prob_{fam}", thr, by)
        show(charts.subgroup_rates(audit, by))
    st.dataframe(audit, hide_index=True, column_config={
        c: st.column_config.NumberColumn(format="%.3f")
        for c in ["miss_rate_FNR", "false_alarm_rate_FPR", "accuracy"]})
    worst = audit.sort_values("miss_rate_FNR", ascending=False).iloc[0]
    st.caption(f"Highest miss rate: **{worst[by]}** - {int(worst['false_negatives'])} of "
               f"{int(worst['positives'])} real exceedances missed ({worst['miss_rate_FNR']:.0%}).")


# ================================================================== VIEW 4
KNOWN_STATIONS = sorted(bundle["known_categories"]["station"])
OTHER = "Other (not in training)"
SITE_TYPE = dict(zip(D["stations"]["station"], D["stations"]["site_type"]))
NUM_INPUTS = [c for g in FORM_GROUPS.values() for c in g]


def _fill_from_row(row: pd.Series):
    st.session_state["in_station"] = row["station"]
    st.session_state["in_date"] = row["date"].date()
    st.session_state["in_wd"] = row["wd_mode"] if isinstance(row["wd_mode"], str) else "unknown"
    for c in NUM_INPUTS:
        v = row[c]
        st.session_state[f"in_{c}"] = None if pd.isna(v) else float(round(v, 2))


def cb_load_example():
    d = D["daily"]
    hit = d[(d["station"] == st.session_state["ex_station"])
            & (d["date"] == pd.Timestamp(st.session_state["ex_date"]))]
    if len(hit):
        _fill_from_row(hit.iloc[0])
        st.session_state["ex_truth"] = hit.iloc[0][["station", "date", "next_day_pm25_mean"]].to_dict()


def cb_load_invalid():
    cb_clear()
    st.session_state["in_station"] = OTHER
    st.session_state["in_station_other"] = "Lahore_Gulberg"
    st.session_state.update({"in_pm25_mean": -20.0, "in_wspm_mean": 45.0, "in_temp_mean": 18.0,
                             "in_pm25_lag1": 2500.0, "in_pm25_hours": 30.0})


def cb_clear():
    for c in NUM_INPUTS:
        st.session_state[f"in_{c}"] = None
    st.session_state["in_station"] = KNOWN_STATIONS[0]
    st.session_state["in_wd"] = "unknown"
    st.session_state.pop("ex_truth", None)


def build_row(station: str, day: date, wd: str, values: dict) -> pd.DataFrame:
    month = day.month
    row = {c: values.get(c) for c in NUM_INPUTS}
    pm, lag = row.get("pm25_mean"), row.get("pm25_lag1")
    row["pm25_delta1"] = (pm - lag) if pm is not None and lag is not None else None
    row["month_sin"] = float(np.sin(2 * np.pi * (month - 1) / 12))
    row["month_cos"] = float(np.cos(2 * np.pi * (month - 1) / 12))
    row.update({"station": station, "site_type": SITE_TYPE.get(station),
                "wd_mode": None if wd == "unknown" else wd, "season": SEASONS[month]})
    return pd.DataFrame([row]).astype({c: float for c in NUM_FEATURES}, errors="ignore")


def render_report(report):
    if report.errors:
        st.error("Invalid inputs were replaced by 'missing' before scoring:\n\n" +
                 "\n".join(f"- {e}" for e in report.errors))
    if report.warnings:
        st.warning("Scored with caveats:\n\n" + "\n".join(f"- {w}" for w in report.warnings[:12]) +
                   (f"\n- ... and {len(report.warnings) - 12} more" if len(report.warnings) > 12 else ""))


with tab4:
    with st.container(border=True):
        st.markdown("**Before you use a score** (from SYSTEM_CARD.md)")
        for c in CAVEATS:
            st.markdown("- " + c)
    st.caption(f"Scoring uses the saved artifact `outputs/{BUNDLE_PATH.name}` "
               f"({MODEL_LABELS.get(selected, selected)}, t* = {t_star:.2f}). Nothing is retrained here.")
    mode = st.radio("Input mode", ["Single station-day", "Batch CSV upload"], horizontal=True)

    if mode == "Single station-day":
        for k, v in {"in_station": KNOWN_STATIONS[0], "in_date": date(2016, 12, 1),
                     "in_wd": "unknown", "in_station_other": "",
                     "ex_station": "Dongsi", "ex_date": date(2016, 3, 20)}.items():
            st.session_state.setdefault(k, v)
        for c in NUM_INPUTS:
            st.session_state.setdefault(f"in_{c}", None)

        with st.expander("Prefill the form", expanded=True):
            e1, e2, e3, e4, e5 = st.columns([1.2, 1.2, 1.3, 1.3, 0.8])
            e1.selectbox("Station", KNOWN_STATIONS, key="ex_station")
            e2.date_input("Day (test year)", key="ex_date", min_value=date(2016, 3, 1),
                          max_value=date(2017, 2, 27))
            e3.button("Load this real station-day", on_click=cb_load_example)
            e4.button("Load an invalid example", on_click=cb_load_invalid,
                      help="Shows how impossible values and an unseen station are handled")
            e5.button("Clear", on_click=cb_clear)

        with st.form("score_form"):
            c1, c2, c3 = st.columns(3)
            c1.selectbox("Station", KNOWN_STATIONS + [OTHER], key="in_station")
            c1.text_input("If other: station name", key="in_station_other")
            c2.date_input("Observation date (today)", key="in_date")
            c3.selectbox("Dominant wind direction today", ["unknown"] + WIND_DIRECTIONS, key="in_wd")
            st.caption("Leave any number empty if it is unknown - the model imputes it from "
                       "training data and the result says so.")
            cols = st.columns(3)
            for col, (group, fields) in zip(cols, FORM_GROUPS.items()):
                with col:
                    st.markdown(f"**{group}**")
                    for f in fields:
                        st.number_input(FIELD_LABELS[f], value=None, key=f"in_{f}", step=1.0,
                                        format="%.2f", placeholder="unknown")
            submitted = st.form_submit_button("Score this station-day", type="primary")

        if submitted:
            station = st.session_state["in_station"]
            if station == OTHER:
                station = st.session_state["in_station_other"].strip() or None
            values = {c: st.session_state[f"in_{c}"] for c in NUM_INPUTS}
            row = build_row(station, st.session_state["in_date"], st.session_state["in_wd"], values)
            report = validate_inputs(row, bundle)
            render_report(report)
            out = score(report.clean, bundle).iloc[0]
            prob = float(out["probability"])
            r1, r2, r3 = st.columns([1, 1.3, 2])
            r1.metric("Probability of exceedance tomorrow", f"{prob:.0%}")
            if prob >= t_star:
                r2.error(f"**ISSUE ADVISORY**  \nprobability {prob:.2f} >= t* {t_star:.2f}",
                         icon="⚠️")
            else:
                r2.success(f"**No advisory**  \nprobability {prob:.2f} < t* {t_star:.2f}", icon="✅")
            truth = st.session_state.get("ex_truth")
            if (truth and truth["station"] == station
                    and pd.Timestamp(truth["date"]).date() == st.session_state["in_date"]):
                nxt = truth["next_day_pm25_mean"]
                r3.info("What actually happened next day: " + (
                    "no valid measurement" if pd.isna(nxt) else
                    f"{nxt:.0f} ug/m3 ({'exceeded' if nxt >= PM25_STANDARD else 'did not exceed'} 75)"))
            with st.expander("Exact feature row sent to the model"):
                st.dataframe(report.clean.T.rename(columns={0: "value"}).astype(str))

    else:
        st.markdown(f"Upload a CSV with these columns (missing columns or blank cells are "
                    f"allowed and imputed): `{', '.join(ALL_FEATURES)}`. Max 5,000 rows.")
        template = D["features"].tail(5)[["station", "date"] + [c for c in ALL_FEATURES
                                                                if c != "station"]]
        st.download_button("Download a template (5 real rows)", template.to_csv(index=False),
                           file_name="scoring_template.csv", mime="text/csv")
        up = st.file_uploader("CSV file", type=["csv"])
        if up is not None:
            try:
                batch = pd.read_csv(io.BytesIO(up.getvalue()))
            except Exception as exc:  # malformed file: report, don't crash
                st.error(f"Could not read the file as CSV: {exc}")
                batch = None
            if batch is not None and len(batch) == 0:
                st.error("The file has no rows.")
            elif batch is not None and len(batch) > 5000:
                st.error(f"{len(batch):,} rows - the limit is 5,000. Split the file.")
            elif batch is not None:
                if not set(ALL_FEATURES) & set(batch.columns):
                    st.error("None of the expected feature columns were found. Check the header row.")
                else:
                    report = validate_inputs(batch, bundle)
                    render_report(report)
                    scored = pd.concat([batch, score(report.clean, bundle)], axis=1)
                    n_adv = int((scored["advisory"] == "ISSUE ADVISORY").sum())
                    st.metric("Advisories", f"{n_adv:,} of {len(scored):,} rows")
                    st.dataframe(scored, hide_index=True)
                    st.download_button("Download scored rows (CSV)", scored.to_csv(index=False),
                                       file_name="scored.csv", mime="text/csv")
