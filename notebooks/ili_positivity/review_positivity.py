import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import pandas as pd

    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))

    import review as rv

    return mo, pd, plt, rv


@app.cell
def _(mo):
    mo.md("""
    # ILI test positivity: review of Timestral, TimesFM 3.0 and TabPFN-TS results

    Reads the saved outputs of `notebooks/ili_positivity/ili_positivity.py`. No model is loaded or run
    here, so this notebook works without downloading the checkpoints.

    Positivity is the weekly positive fraction of tests in San Diego (`rate` of the `tests` metric).
    Results cover a rolling-origin backtest over the history at 4-week horizon and the 4-week (one month)
    forecast. There is no original forecast for positivity, so the models are compared with the naive
    and seasonal-naive baselines only.
    """)
    return


@app.cell
def _(mo):
    disease = mo.ui.dropdown(["COVID", "FLU", "RSV"], value="COVID", label="Disease")
    disease
    return (disease,)


@app.cell
def _(disease, rv):
    backtest = rv.positivity_backtest(disease.value)
    return (backtest,)


@app.cell
def _(backtest, mo):
    mo.md(f"""
    ## Backtest

    {len(backtest)} rolling-origin windows (20 per model) at 4-week horizon. MAE is on the same scale
    as the positive fraction; MASE is relative to the in-sample naive error.
    """)
    return


@app.cell
def _(backtest, rv):
    backtest_table = rv.rt_summary(backtest).round(4)
    backtest_table
    return


@app.cell
def _(backtest, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 4))
    for _ax, _metric in zip(_axes, ["mae", "mase"]):
        for _model, _group in backtest.groupby("model"):
            _ax.plot(_group["origin"], _group[_metric], marker="o", label=_model)
        _ax.set_title(f"per-window {_metric.upper()}")
        _ax.set_xlabel("origin")
        _ax.tick_params(axis="x", rotation=45)
        _ax.legend(fontsize=8)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## Forecast

    The 4-week forecast from the last observed week. TimesFM 3.0 has no 90% level, so its band is the
    80% interval where the 90% one is missing.
    """)
    return


@app.cell
def _(disease, rv):
    forecast = rv.positivity_forecast(disease.value)
    forecast_table = forecast[
        ["model", "week_end", "horizon", "median", "lower_80", "upper_80", "lower_90", "upper_90"]
    ].round(4)
    forecast_table
    return (forecast,)


@app.cell
def _(disease, forecast, pd, plt, rv):
    history = rv.positivity_history(disease.value)
    _fig, _axes = plt.subplots(2, 1, figsize=(12, 8))
    for _ax, _days in zip(_axes, [None, 60]):
        _observed = history if _days is None else rv.history_window(history, days=_days)
        _ax.plot(_observed.index, _observed.values, color="black", marker="o", markersize=3, label="observed")
        for _model, _color in rv.FOUNDATION_COLORS + [("naive", "tab:red")]:
            _f = forecast[forecast["model"] == _model]
            _x = pd.to_datetime(_f["week_end"])
            _ax.plot(_x, _f["median"], color=_color, marker="o", label=_model)
            _label, _low, _high = rv.band(_f)
            _ax.fill_between(_x, _low, _high, color=_color, alpha=0.15)
        _title = "entire history" if _days is None else f"last {_days} days"
        _ax.set_title(f"{disease.value} test positivity (San Diego): {_title}")
        _ax.set_ylabel("positive fraction")
        _ax.legend(loc="upper left", fontsize=8)
    _fig.tight_layout()
    _fig
    return


if __name__ == "__main__":
    app.run()
