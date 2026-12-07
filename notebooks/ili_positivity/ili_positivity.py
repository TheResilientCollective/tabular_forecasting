import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))

    import forecasting as fc
    import storage

    return fc, mo, pd, plt, storage


@app.cell
def _(mo):
    mo.md("""
    # ILI test positivity: zero-shot forecasts with Timestral, TimesFM 3.0 and TabPFN-TS

    Univariate, zero-shot forecasts of weekly test positivity for COVID, flu and RSV in San Diego.
    The series is the `rate` of the `tests` metric in the testing input files, which is the positive
    fraction of tests each week (2023-07-08 to 2026-10-24, 173 weeks per disease).

    The models forecast four weeks ahead, the same one-month horizon as the ILI case forecasts.
    There is no original forecast for positivity, so the results are compared only with the naive and
    seasonal-naive baselines. TabPFN-TS runs the local TabPFN-3.5 weights and needs `TABPFN_TOKEN`
    (environment or `.env`).
    """)
    return


@app.cell
def _(pd, storage):
    DISEASES = ["COVID", "FLU", "RSV"]

    history = {}
    for _disease in DISEASES:
        _testing = storage.read_csv(f"{storage.POSITIVITY_INPUT}/{_disease}_testing.csv", parse_dates=["date"])
        _tests = _testing[_testing["metric"] == "tests"].sort_values("date")
        history[_disease] = _tests.set_index("date")["rate"].astype(float)

    horizon = 4
    last_week = {_disease: history[_disease].index.max() for _disease in DISEASES}
    future_weeks = {
        _disease: [last_week[_disease] + pd.Timedelta(weeks=_step) for _step in range(1, horizon + 1)]
        for _disease in DISEASES
    }
    return DISEASES, future_weeks, history, horizon, last_week


@app.cell
def _(fc):
    timestral_model = fc.load_timestral()
    timesfm_evaluator, timesfm_levels = fc.load_timesfm()
    predictors = {
        "timestral": fc.timestral_predictor(timestral_model),
        "timesfm": fc.timesfm_predictor(timesfm_evaluator, timesfm_levels),
        "tabpfn_ts": fc.tabpfn_ts_predictor(fc.load_tabpfn_ts()),
        "naive": fc.naive_predictor,
        "seasonal_naive": fc.seasonal_naive_predictor,
    }
    return (predictors,)


@app.cell
def _(DISEASES, fc, history, horizon, predictors, storage):
    backtest_table = fc.backtest(
        {_disease: history[_disease].to_numpy() for _disease in DISEASES},
        horizon=horizon,
        predictors=predictors,
        n_windows=20,
        min_context=52,
        weeks={_disease: history[_disease].index for _disease in DISEASES},
    )
    backtest_summary = fc.summarise(backtest_table)
    storage.write_csv(backtest_table, f"{storage.POSITIVITY_OUTPUT}/positivity_backtest_windows.csv", index=False)
    backtest_summary
    return


@app.cell
def _(
    DISEASES,
    fc,
    future_weeks,
    history,
    horizon,
    last_week,
    pd,
    predictors,
    storage,
):
    arrays = [history[_disease].to_numpy() for _disease in DISEASES]
    ends = [last_week[_disease] for _disease in DISEASES]

    forecast_rows = []
    for _name, _predict in predictors.items():
        _outputs = fc.predict_dated(_predict, arrays, horizon, ends)
        for _disease, _out in zip(DISEASES, _outputs):
            for _step in range(horizon):
                _row = {
                    "disease": _disease,
                    "model": _name,
                    "week_end": future_weeks[_disease][_step].strftime("%Y-%m-%d"),
                    "horizon": _step + 1,
                    "median": float(_out.median[_step]),
                }
                if _out.quantiles is not None:
                    for _label, _lower, _upper in [("80", 0.1, 0.9), ("90", 0.05, 0.95)]:
                        _low, _high = fc.interval(_out, _lower, _upper)
                        _row[f"lower_{_label}"] = float(_low[_step])
                        _row[f"upper_{_label}"] = float(_high[_step])
                forecast_rows.append(_row)

    forecast_table = pd.DataFrame(forecast_rows)
    storage.write_csv(forecast_table, f"{storage.POSITIVITY_OUTPUT}/positivity_forecast.csv", index=False)
    forecast_table
    return (forecast_table,)


@app.cell
def _(DISEASES, forecast_table, history, last_week, pd, plt):
    fig, axes = plt.subplots(len(DISEASES), 2, figsize=(14, 12))
    for _row, _disease in zip(axes, DISEASES):
        for _ax, _window in zip(_row, ["entire", "last 60 days"]):
            _observed = history[_disease]
            if _window == "last 60 days":
                _observed = _observed[_observed.index >= last_week[_disease] - pd.Timedelta(days=60)]
            _ax.plot(_observed.index, _observed.values, color="black", marker="o", markersize=3, label="observed")
            for _model, _color in [("timestral", "tab:blue"), ("timesfm", "tab:orange"), ("tabpfn_ts", "tab:green")]:
                _f = forecast_table[(forecast_table["disease"] == _disease) & (forecast_table["model"] == _model)]
                _x = pd.to_datetime(_f["week_end"])
                _ax.plot(_x, _f["median"], color=_color, marker="o", label=_model)
                if _f["lower_90"].notna().all():
                    _ax.fill_between(_x, _f["lower_90"], _f["upper_90"], color=_color, alpha=0.15)
            _ax.set_title(f"{_disease} test positivity (San Diego): {_window}")
            _ax.set_ylabel("positive fraction")
            _ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig
    return


if __name__ == "__main__":
    app.run()
