"""RQ5: predict average intercity bus fare. Time-based split: train Dec 2024-Jan 2026, test Feb-May 2026.
Run:  pip install scikit-learn  &&  python model_comparison.py   (writes model_results.csv; not needed by the app at run time)"""
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

df = pd.read_csv("fares_petrol_clean.csv", parse_dates=["month"])
df["t"] = (df.month.dt.year - 2024) * 12 + df.month.dt.month - 12
others = ["bus_within_city_fare", "okada_fare", "air_fare", "water_fare"]
sets = {
    "Petrol only": ["pms_price"],
    "+ other fares": ["pms_price"] + others,
    "+ state/zone": ["pms_price"] + others + ["zone", "state"],
    "+ month": ["pms_price"] + others + ["zone", "state", "t"],
}
cut = pd.Timestamp("2026-02-01")
tr, te = df[df.month < cut], df[df.month >= cut]
rows = []
for name, cols in sets.items():
    X = pd.get_dummies(df[cols], columns=[c for c in cols if c in ("zone", "state")], dtype=float)
    for mname, model in [("Linear regression", LinearRegression()),
                         ("Random forest", RandomForestRegressor(300, random_state=42, min_samples_leaf=2, n_jobs=-1))]:
        model.fit(X.loc[tr.index], tr.bus_intercity_fare)
        p = model.predict(X.loc[te.index])
        rows.append(dict(features=name, model=mname,
                         r2=r2_score(te.bus_intercity_fare, p),
                         rmse=mean_squared_error(te.bus_intercity_fare, p) ** 0.5,
                         mae=mean_absolute_error(te.bus_intercity_fare, p),
                         train_rows=len(tr), test_rows=len(te)))
pd.DataFrame(rows).round(3).to_csv("model_results.csv", index=False)
print(pd.DataFrame(rows).round(3))
