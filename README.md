# Transport Fares Across Nigerian States and the Petrol Price

SEN 381 Data Science Projects · Group 20 · Veritas University, Abuja · December 2026

An interactive Plotly Dash dashboard that answers five research questions about Nigerian transport fares (intercity bus, within-city bus, okada, air, water) and the petrol price, December 2024 to May 2026.

**Live dashboard:** https://group20-transport-fares-dashboard.onrender.com
(free Render plan: the first visit after a quiet spell can take about a minute to wake up)

## What the dashboard shows

| Card | Research question | Chart |
|---|---|---|
| 1 | Which states and zones pay the most and least, and how wide is the gap? | State ranking bar chart |
| 2 | How did fares change, and which modes rose fastest? | Index lines (first month = 100) |
| 3 | Did intercity fares follow petrol, and with what delay? | Indexed lines + lagged correlation bars |
| 4 | How strong is the link between petrol and the intercity fare? | Scatter with trend line and r |
| 5 | How well can the intercity fare be predicted? | RMSE by predictor set and model |

Filters: geopolitical zones, fare shown in the state ranking, and month range. Each card states the question and the finding next to the chart. Headline numbers are computed from the data when the app starts.

## Data

* **Source:** National Bureau of Statistics (NBS), *Transport Fare Watch* and *Premium Motor Spirit (Petrol) Price Watch*, monthly workbooks, Dec 2024 to May 2026. NBS Microdata Catalog: https://microdata.nigerianstat.gov.ng/index.php/catalog/161 and https://microdata.nigerianstat.gov.ng/index.php/catalog/157. Downloaded 2026-11-12. Published openly as official statistics; used here for non-commercial academic work.
* `fares_petrol_clean.csv`: cleaned data, 666 rows (36 states + FCT x 18 months), 15 columns, no missing values.
* `data_dictionary.csv`: meaning of each column. `cleaning_log.csv`: every cleaning step and its effect.
* No personal data: all values are state averages published by NBS.

## Files

| File | Purpose |
|---|---|
| `app.py` | The dashboard (load and summarise, helpers, layout, callbacks) |
| `requirements.txt` | Python packages Render installs |
| `render.yaml` | Render settings (optional Blueprint) |
| `assets/style.css` | Page styling |
| `fares_petrol_clean.csv` | Cleaned dataset |
| `model_results.csv` | Question 5 results (made by `model_comparison.py`) |
| `model_comparison.py` | Trains the Question 5 models (needs `scikit-learn`; not needed to run the app) |
| `Group20_Analysis_Report.ipynb` | Notebook that reproduces every number in the deck and dashboard |
| `results_summary.csv` | One-sentence finding per question |

## Run it on your computer

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python app.py                     # open http://127.0.0.1:8050
```

## Deploy on Render

New > Web Service > this repository. Build command `pip install -r requirements.txt`, start command `gunicorn app:server`, instance type Free, optional environment variable `PYTHON_VERSION = 3.12.7`. Or choose New > Blueprint and Render reads `render.yaml`.

## Limitations

State averages, not what an individual pays; only 18 months; correlation is not causation; the 2023 subsidy removal itself cannot be tested with data starting Dec 2024; 49 petrol prices were carried forward by NBS; the Dec 2025 air fare spike is kept as published and flagged.

## Group 20

Anadebe Charles Chiagoziem, Eluem David Chinonso, Emmanuella Ojonoka Peter, Kevin Arinze Okoye, Ogbobe Uchechukwu Marian, Michael Chikwendu, Tyagher Msurshima, Godshonour Sam-Asuquo Wilson.
