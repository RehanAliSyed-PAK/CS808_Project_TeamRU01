"""Every dashboard chart builds from the real artifacts without error (no Streamlit needed)."""
import matplotlib.pyplot as plt
import pandas as pd

from src import charts
from src.config import TARGET_COL
from src.data_io import read_table
from src.modeling import subgroup_audit, threshold_table


def test_all_dashboard_charts_render(daily, recon, test_preds, bundle):
    miss = read_table("missingness_monthly")
    y = test_preds[TARGET_COL].to_numpy()
    p = test_preds[f"prob_{bundle['model_name']}"].to_numpy()
    tt = threshold_table(y, p, fn_cost=3, fp_cost=1)
    assert tt["tp"].iloc[0] >= tt["tp"].iloc[-1]          # lower threshold -> more positives
    cur = tt.iloc[30]
    figs = [
        charts.missing_by_column(recon["raw_missing_by_column"], recon["raw_rows"]),
        charts.missing_heatmap(miss, "pm25"),
        charts.monthly_exceedance(daily),
        charts.station_distribution(daily),
        charts.wind_vs_next_day(daily),
        charts.pr_curves(y, {"Gradient boosting": p}, (cur["recall"], cur["precision"])),
        charts.threshold_tradeoff(tt, bundle["threshold"], 0.5),
        charts.confusion(int(cur["tp"]), int(cur["fp"]), int(cur["fn"]), int(cur["tn"])),
        charts.cost_curve(tt, 0.5),
        charts.subgroup_rates(subgroup_audit(test_preds, f"prob_{bundle['model_name']}", 0.5,
                                             "station"), "station"),
    ]
    for f in figs:
        assert f.axes, "empty figure"
        f.canvas.draw()
        plt.close(f)
    # an empty filter selection must not crash the EDA charts
    plt.close(charts.monthly_exceedance(daily.iloc[0:0].assign(date=pd.to_datetime([]))))
