# Notebooks

All notebooks are [marimo](https://marimo.io) notebooks stored as plain Python files.

## Setup

From the project root, install the dependencies once:

```bash
uv sync
```

## Start the marimo server

Run these from the project root.

Open the notebook browser for the whole folder:

```bash
uv run marimo edit notebooks
```

Open a single notebook for editing:

```bash
uv run marimo edit notebooks/ili_case/review_covid.py
```

Serve a notebook as a read-only app (code hidden):

```bash
uv run marimo run notebooks/ili_case/review_covid.py
```

marimo prints the URL (by default `http://localhost:2718`) and opens it in the browser.
Useful options: `--port 2719` to pick another port, `--headless` to skip opening the browser.
Stop the server with `Ctrl+C`.

## Open the review notebooks in molab

The review notebooks can be opened in [molab](https://molab.marimo.io), marimo's hosted
notebook service, without a local install. The links load the version on the `master` branch
on GitHub.

| Notebook | molab |
| --- | --- |
| `ili_case/review_covid.py` | [Open in molab](https://molab.marimo.io/github/TheResilientCollective/tabular_forecasting/blob/master/notebooks/ili_case/review_covid.py) |
| `ili_case/review_flu.py` | [Open in molab](https://molab.marimo.io/github/TheResilientCollective/tabular_forecasting/blob/master/notebooks/ili_case/review_flu.py) |
| `ili_case/review_rsv.py` | [Open in molab](https://molab.marimo.io/github/TheResilientCollective/tabular_forecasting/blob/master/notebooks/ili_case/review_rsv.py) |
| `ili_positivity/review_positivity.py` | [Open in molab](https://molab.marimo.io/github/TheResilientCollective/tabular_forecasting/blob/master/notebooks/ili_positivity/review_positivity.py) |
| `mpox/review_mpox.py` | [Open in molab](https://molab.marimo.io/github/TheResilientCollective/tabular_forecasting/blob/master/notebooks/mpox/review_mpox.py) |
| `mpox/review_mpox_regional.py` | [Open in molab](https://molab.marimo.io/github/TheResilientCollective/tabular_forecasting/blob/master/notebooks/mpox/review_mpox_regional.py) |

The review notebooks import `review.py` and `storage.py` from the project root and rely on the
dependencies in `pyproject.toml`. molab opens the notebook file on its own, so the cells may
fail there until those modules and packages are available in the molab session.

## Notebooks

The ILI notebooks are in `notebooks/ili_case/` and the mpox notebooks are in `notebooks/mpox/`.

| Notebook | Purpose | Runs models |
| --- | --- | --- |
| `ili_case/review_covid.py` | Review saved COVID results, including Rt (needs `notebooks/ili_case/rt_ili.py` outputs) and hospital admissions (needs `notebooks/ili_case/ili_hosp.py` outputs) | no |
| `ili_case/review_flu.py` | Review saved flu results, including Rt (needs `notebooks/ili_case/rt_ili.py` outputs) and hospital admissions (needs `notebooks/ili_case/ili_hosp.py` outputs) | no |
| `ili_case/review_rsv.py` | Review saved RSV results, including Rt (needs `notebooks/ili_case/rt_ili.py` outputs) and hospital admissions (needs `notebooks/ili_case/ili_hosp.py` outputs) | no |
| `mpox/review_mpox.py` | Review saved mpox results | no |
| `mpox/review_mpox_regional.py` | Review saved regional mpox results (San Diego, Los Angeles, San Francisco, New York City, California) | no |
| `ili_case/ili_cases.py` | Backtest and forecast COVID, flu and RSV with Timestral, TimesFM 3.0 and TabPFN-TS | yes |
| `mpox/mpox.py` | Backtest and forecast mpox with Timestral, TimesFM 3.0 and TabPFN-TS (about an hour on CPU) | yes |
| `mpox/mpox_regional.py` | Backtest and forecast the five regional mpox series with Timestral, TimesFM 3.0 and TabPFN-TS | yes |
| `ili_case/rt_ili.py` | Rt for COVID, flu and RSV: renewal estimate, TabPFN-TS Rt forecast, renewal fit with TabPFN Bayesian optimisation refined by a local search from the best Bayesian and grid points | yes |
| `ili_case/ili_hosp.py` | Backtest and forecast ILI hospital admissions (COVID, flu, RSV) with Timestral, TimesFM 3.0, TabPFN-TS and naive | yes |
| `ili_positivity/review_positivity.py` | Review saved San Diego test positivity results (COVID, flu, RSV): backtest, 4-week forecast and history plots | no |
| `ili_positivity/ili_positivity.py` | Backtest and forecast San Diego test positivity (COVID, flu, RSV) with Timestral, TimesFM 3.0, TabPFN-TS, naive and seasonal naive | yes |

## Data location

All notebooks read from and write to the `resilentpublic` bucket at
`https://oss.resilientservice.mooo.com`; nothing is read from or written to the local `data/`
folder. The paths are defined in `storage.py`.

| Dataset | Input | Original forecast | Output of the run notebooks |
| --- | --- | --- | --- |
| ILI cases, hospital admissions, Rt | `latest/sandiego_epidemiology_ili/processed_by_disease/` | `latest/sandiego_epidemiology_ili/forecast/` | `latest/sandiego_epidemiology_ili/forecast_tabular/` |
| Test positivity | `latest/sandiego_epidemiology_testing_v2/validated_epi_schema/` | none | `latest/sandiego_epidemiology_testing_v2/forecast_tabular/` |
| Mpox | `pathogens/mpox/aggregated/mpox_aggregated_geo.geojson` | `latest/pathogens/mpox/forecast/` | `latest/pathogens/mpox/forecast_tabular/` |

Reading is anonymous. Writing needs `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, either
exported in the shell or as lines in the `.env` file in the project root (see `.env_example`).
A run notebook without these keys fails at its first write. `S3_ENDPOINT_URL` and `S3_BUCKET`
override the endpoint and the bucket.

The review notebooks only read the CSVs in the `forecast_tabular/` prefixes, so they start
quickly and need no model download.

The run notebooks download the Timestral and TimesFM checkpoints from Hugging Face on first
use and run inference on CPU. marimo executes a notebook's cells as soon as it is opened, so
opening `ili_case/ili_cases.py`, `ili_case/ili_hosp.py`, `ili_case/rt_ili.py`, `ili_positivity/ili_positivity.py`, `mpox/mpox.py` or `mpox/mpox_regional.py` starts the models and overwrites the saved CSVs.

TabPFN-TS and the Bayesian-optimisation step use the local TabPFN-3.5 weights, which are under a
non-commercial license. Accept the license once at https://ux.priorlabs.ai and provide your API
key as `TABPFN_TOKEN`, either exported in the shell or as a `TABPFN_TOKEN=...` line in a `.env`
file in the project root (keep that file out of version control).

The mpox notebooks forecast one month out: a weekly path through the original target week plus
three more weeks, saved as `mpox_forecast_path.csv` and `regional_forecast_path.csv`. The
original VAR_LASSO forecast only covers the target week.

## Run without the server

Any notebook can also be executed as a script:

```bash
uv run python notebooks/ili_case/ili_cases.py
```
