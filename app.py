"""SEN 381 | Group 20 | Transport fares across Nigerian states and the petrol price.
Plotly Dash dashboard. Data: NBS Transport Fare Watch + Petrol (PMS) Price Watch, Dec 2024 - May 2026.
Run locally:  python app.py   then open http://127.0.0.1:8050
Render start command:  gunicorn app:server
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

# ---------------------------------------------------------------- 1. Load and summarise
HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "fares_petrol_clean.csv"), parse_dates=["month"])
models = pd.read_csv(os.path.join(HERE, "model_results.csv"))

MODES = {
    "bus_intercity_fare": "Intercity bus",
    "bus_within_city_fare": "Within-city bus",
    "okada_fare": "Okada",
    "air_fare": "Air",
    "water_fare": "Water",
}
ZONES = ["North Central", "North East", "North West", "South East", "South South", "South West"]
MONTHS = sorted(df["month"].unique())
MONTH_LABELS = [pd.Timestamp(m).strftime("%b %y") for m in MONTHS]

# Fixed colours: the same mode / zone always has the same colour in every chart
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
MODE_COL = {"bus_intercity_fare": BLUE, "bus_within_city_fare": ORANGE, "okada_fare": AQUA,
            "air_fare": YELLOW, "water_fare": MAGENTA}
PETROL_COL = "#191919"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def naira(x, d=0):
    return f"₦{x:,.{d}f}"


# Whole-period findings (computed, not typed)
state_mean = df.groupby("state")[list(MODES)].mean()
gap = {}
for c in MODES:
    s = state_mean[c].sort_values()
    gap[c] = dict(lo=s.index[0], lo_v=s.iloc[0], hi=s.index[-1], hi_v=s.iloc[-1],
                  ratio=s.iloc[-1] / s.iloc[0], cv=s.std() / s.mean() * 100)

nat = df.groupby("month")[list(MODES) + ["pms_price"]].mean()
chg = (nat.iloc[-1] / nat.iloc[0] - 1) * 100
zone_m = df.groupby(["zone", "month"])["bus_intercity_fare"].mean().unstack()
zone_chg = ((zone_m.iloc[:, -1] / zone_m.iloc[:, 0] - 1) * 100).sort_values()

lag_r = {k: nat["bus_intercity_fare"].corr(nat["pms_price"].shift(k)) for k in range(4)}

pooled_r = df["bus_intercity_fare"].corr(df["pms_price"])
slope = np.polyfit(df["pms_price"], df["bus_intercity_fare"], 1)[0]
clean_df = df[~df["outlier_flags"].str.contains("bus_intercity_fare")]
clean_r = clean_df["bus_intercity_fare"].corr(clean_df["pms_price"])
by_month_r = df.groupby("month").apply(lambda g: g["bus_intercity_fare"].corr(g["pms_price"]), include_groups=False)
by_state_r = df.groupby("state").apply(lambda g: g["bus_intercity_fare"].corr(g["pms_price"]), include_groups=False)

best = models.loc[models["rmse"].idxmin()]
petrol_only = models[models["features"] == "Petrol only"]["rmse"].min()


# ---------------------------------------------------------------- 2. Helpers
def style(fig, title, height=380, xt=None, yt=None):
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=15, color=INK)),
        font=dict(family="system-ui, -apple-system, 'Segoe UI', sans-serif", color=INK2, size=12),
        plot_bgcolor="white", paper_bgcolor="white", height=height,
        margin=dict(l=60, r=20, t=60, b=50), hoverlabel=dict(bgcolor="white", font_color=INK),
        legend=dict(orientation="h", y=-0.22, x=0),
    )
    fig.update_xaxes(title=xt, gridcolor=GRID, linecolor="#c2c2c2", zeroline=False)
    fig.update_yaxes(title=yt, gridcolor=GRID, linecolor="#c2c2c2", zeroline=False)
    return fig


def kpi(value, label, note=""):
    return html.Div([html.Div(value, className="kpi-v"), html.Div(label, className="kpi-l"),
                     html.Div(note, className="kpi-n")], className="kpi")


def card(num, question, finding, graphs):
    return html.Section([
        html.Div(f"Research question {num}", className="tag"),
        html.H2(question),
        html.Div([html.Strong("Finding: "), finding], className="finding"),
        html.Div(graphs, className="graphs"),
    ], className="card")


# ---------------------------------------------------------------- 3. Layout
app = Dash(__name__, title="Group 20 | Transport Fares and Petrol Price Dashboard")
server = app.server  # gunicorn app:server

f1 = (f"The gap between the dearest and cheapest state is small for air ({gap['air_fare']['ratio']:.2f} times, "
      f"CV {gap['air_fare']['cv']:.0f}%) and for intercity bus ({gap['bus_intercity_fare']['ratio']:.2f} times: "
      f"{gap['bus_intercity_fare']['hi']} {naira(gap['bus_intercity_fare']['hi_v'])} vs "
      f"{gap['bus_intercity_fare']['lo']} {naira(gap['bus_intercity_fare']['lo_v'])}), but wide for water "
      f"({gap['water_fare']['ratio']:.1f} times: {gap['water_fare']['hi']} vs {gap['water_fare']['lo']}, "
      f"CV {gap['water_fare']['cv']:.0f}%). Within-city bus and okada are dearest in Lagos.")
f2 = (f"Between Dec 2024 and May 2026 okada fares rose most (+{chg['okada_fare']:.0f}%), then within-city bus "
      f"(+{chg['bus_within_city_fare']:.0f}%), water (+{chg['water_fare']:.0f}%), intercity bus "
      f"(+{chg['bus_intercity_fare']:.0f}%) and air (+{chg['air_fare']:.0f}%); petrol rose +{chg['pms_price']:.0f}%. "
      f"Intercity bus rose fastest in the {zone_chg.index[-1]} (+{zone_chg.iloc[-1]:.0f}%) and slowest in the "
      f"{zone_chg.index[0]} (+{zone_chg.iloc[0]:.0f}%).")
f3 = (f"Intercity bus fares and petrol move together in the same month (r = {lag_r[0]:.2f}) and the link is weaker "
      f"after one month (r = {lag_r[1]:.2f}); it disappears at two months (r = {lag_r[2]:.2f}). There is no "
      f"evidence of a delayed response. Only 18 months, so treat as indicative.")
f4 = (f"Across all 666 state-months the link is weak (r = {pooled_r:.2f}; every extra ₦100 per litre goes with "
      f"about {naira(slope * 100)} more on the intercity fare) and unchanged without flagged outliers "
      f"(r = {clean_r:.2f}). Within a single month, states with dearer petrol do not pay more "
      f"(average r = {by_month_r.mean():.2f}), but over time {int((by_state_r > 0).sum())} of 37 states show a "
      f"positive link (median r = {by_state_r.median():.2f}).")
f5 = (f"Predicting the latest four months (Feb to May 2026) from earlier months works poorly: R² is below zero for "
      f"every model. Adding other fares, state/zone and month cuts the error from {naira(petrol_only)} "
      f"(best petrol-only model) to {naira(best['rmse'])} (RMSE; best model: {best['model'].lower()}, {best['features'].lower()}), "
      f"because fares jumped in Mar to May 2026 beyond anything in the training months.")

app.layout = html.Div([
    html.Header([
        html.H1("Transport Fares Across Nigerian States and the Petrol Price"),
        html.P("SEN 381 · Group 20 · Veritas University, Abuja · Source: National Bureau of Statistics "
               "(Transport Fare Watch and Petrol Price Watch), Dec 2024 to May 2026, 36 states + FCT, 666 state-months"),
    ]),
    html.Div([
        kpi(naira(nat['bus_intercity_fare'].iloc[-1]), "Average intercity bus fare, May 2026",
            f"+{chg['bus_intercity_fare']:.0f}% since Dec 2024"),
        kpi(naira(nat['pms_price'].iloc[-1]), "Average petrol price per litre, May 2026",
            f"+{chg['pms_price']:.0f}% since Dec 2024"),
        kpi(f"+{chg['okada_fare']:.0f}%", "Okada: fastest-rising fare", "Dec 2024 to May 2026"),
        kpi(f"{gap['water_fare']['ratio']:.1f}×", "Water fare gap, dearest vs cheapest state",
            f"{gap['water_fare']['hi']} vs {gap['water_fare']['lo']}"),
    ], className="kpis"),

    html.Div([
        html.Div([html.Label("Geopolitical zones"),
                  dcc.Checklist(ZONES, ZONES, id="zones", inline=True, className="check")], className="f f-wide"),
        html.Div([html.Label("Fare shown in the state ranking (Question 1)"),
                  dcc.Dropdown({k: v for k, v in MODES.items()}, "bus_intercity_fare", id="mode", clearable=False)],
                 className="f"),
        html.Div([html.Label("Months"),
                  dcc.RangeSlider(0, len(MONTHS) - 1, 1, value=[0, len(MONTHS) - 1], id="months",
                                  marks={i: MONTH_LABELS[i] for i in range(0, len(MONTHS), 3)},
                                  allowCross=False, allow_direct_input=False)], className="f f-wide"),
    ], className="filters"),

    card(1, "Which states and zones pay the most and the least, and how wide is the gap?", f1,
         [dcc.Graph(id="g1", config={"displayModeBar": False})]),
    card(2, "How did fares change month by month, and which modes rose fastest?", f2,
         [dcc.Graph(id="g2", config={"displayModeBar": False})]),
    card(3, "Did intercity fares follow the petrol price, and with what delay?", f3,
         [dcc.Graph(id="g3a", config={"displayModeBar": False}), dcc.Graph(id="g3b", config={"displayModeBar": False})]),
    card(4, "How strong is the link between petrol price and intercity fare?", f4,
         [dcc.Graph(id="g4", config={"displayModeBar": False})]),
    card(5, "How well can the intercity fare be predicted, and which inputs help?", f5,
         [dcc.Graph(id="g5", figure=None, config={"displayModeBar": False})]),

    html.Footer([
        html.P("Correlation is not causation: petrol is one of several costs (inflation, route length and demand also "
               "matter). Fares are state averages published by NBS, not what an individual pays. Dec 2025 air fares "
               "spike in every state (NBS-published, flagged in the data)."),
        html.P("Data: fares_petrol_clean.csv (cleaning steps in cleaning_log.csv). Group 20, SEN 381, December 2026."),
    ]),
], className="page")


# ---------------------------------------------------------------- 4. Callbacks
def pick(zones, months):
    zones = zones or ZONES
    lo, hi = months
    return df[df["zone"].isin(zones) & df["month"].between(MONTHS[lo], MONTHS[hi])]


@app.callback(Output("g1", "figure"), Input("mode", "value"), Input("zones", "value"), Input("months", "value"))
def update_g1(mode, zones, months):
    sel = pick(zones, months)
    s = sel.groupby("state")[mode].mean().sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=BLUE,
                           hovertemplate="%{y}: ₦%{x:,.0f}<extra></extra>"))
    fig.update_yaxes(tickfont=dict(size=10), dtick=1)
    return style(fig, f"Average {MODES[mode].lower()} fare by state (Naira)", height=max(380, 17 * len(s) + 110),
                 xt="Naira (average of selected months)")


@app.callback(Output("g2", "figure"), Input("zones", "value"), Input("months", "value"))
def update_g2(zones, months):
    sel = pick(zones, months)
    m = sel.groupby("month")[list(MODES) + ["pms_price"]].mean()
    idx = m / m.iloc[0] * 100
    fig = go.Figure()
    for c, name in MODES.items():
        fig.add_scatter(x=idx.index, y=idx[c], name=name, mode="lines", line=dict(color=MODE_COL[c], width=2),
                        hovertemplate=name + ": %{y:.0f}<extra></extra>")
    fig.add_scatter(x=idx.index, y=idx["pms_price"], name="Petrol", mode="lines",
                    line=dict(color=PETROL_COL, width=2, dash="dot"), hovertemplate="Petrol: %{y:.0f}<extra></extra>")
    fig.update_layout(hovermode="x unified")
    return style(fig, "Average fare by mode, first selected month = 100", yt="Index (first month = 100)")


@app.callback(Output("g3a", "figure"), Output("g3b", "figure"), Input("zones", "value"), Input("months", "value"))
def update_g3(zones, months):
    sel = pick(zones, months)
    m = sel.groupby("month")[["bus_intercity_fare", "pms_price"]].mean()
    idx = m / m.iloc[0] * 100
    fig = go.Figure()
    fig.add_scatter(x=idx.index, y=idx["bus_intercity_fare"], name="Intercity bus fare", mode="lines",
                    line=dict(color=BLUE, width=2), hovertemplate="Intercity bus: %{y:.0f}<extra></extra>")
    fig.add_scatter(x=idx.index, y=idx["pms_price"], name="Petrol price", mode="lines",
                    line=dict(color=PETROL_COL, width=2, dash="dot"), hovertemplate="Petrol: %{y:.0f}<extra></extra>")
    fig.update_layout(hovermode="x unified")
    style(fig, "Intercity fare and petrol, first month = 100", height=340, yt="Index (first month = 100)")
    # lagged correlation on the selected data
    lags = {k: m["bus_intercity_fare"].corr(m["pms_price"].shift(k)) for k in range(4)}
    labels = ["Same month", "Petrol 1 month earlier", "2 months earlier", "3 months earlier"]
    fig2 = go.Figure(go.Bar(x=labels, y=list(lags.values()), marker_color=BLUE,
                            hovertemplate="%{x}: r = %{y:.2f}<extra></extra>"))
    fig2.add_hline(y=0, line_color="#c2c2c2")
    fig2.update_yaxes(range=[-1, 1])
    style(fig2, "Correlation of intercity fare with lagged petrol price", height=340, yt="Correlation (r)")
    return fig, fig2


@app.callback(Output("g4", "figure"), Input("zones", "value"), Input("months", "value"))
def update_g4(zones, months):
    sel = pick(zones, months)
    fig = go.Figure()
    fig.add_scatter(x=sel["pms_price"], y=sel["bus_intercity_fare"], mode="markers", name="State-month",
                    marker=dict(color=BLUE, size=7, opacity=0.55, line=dict(color="white", width=1)),
                    customdata=np.stack([sel["state"], sel["month"].dt.strftime("%b %Y")], axis=-1),
                    hovertemplate="%{customdata[0]}, %{customdata[1]}<br>Petrol ₦%{x:,.0f}<br>Fare ₦%{y:,.0f}<extra></extra>")
    title = "Petrol price vs intercity bus fare (each dot = one state in one month)"
    if len(sel) > 3:
        b, a = np.polyfit(sel["pms_price"], sel["bus_intercity_fare"], 1)
        xs = np.array([sel["pms_price"].min(), sel["pms_price"].max()])
        fig.add_scatter(x=xs, y=a + b * xs, mode="lines", name="Trend line", line=dict(color=ORANGE, width=2))
        title += f"  |  r = {sel['pms_price'].corr(sel['bus_intercity_fare']):.2f}"
    return style(fig, title, height=420, xt="Petrol price (Naira per litre)", yt="Intercity bus fare (Naira)")


@app.callback(Output("g5", "figure"), Input("zones", "value"))
def update_g5(_):
    order = list(dict.fromkeys(models["features"]))
    fig = go.Figure()
    for name, col in [("Linear regression", BLUE), ("Random forest", ORANGE)]:
        d = models[models["model"] == name].set_index("features").loc[order]
        fig.add_bar(x=order, y=d["rmse"], name=name, marker_color=col,
                    customdata=d[["r2", "mae"]].values,
                    hovertemplate="%{x}<br>RMSE ₦%{y:,.0f}<br>R² %{customdata[0]:.2f}<br>MAE ₦%{customdata[1]:,.0f}<extra>" + name + "</extra>")
    fig.update_layout(barmode="group")
    return style(fig, "Prediction error on held-out months (Feb to May 2026), lower is better",
                 xt="Predictors used", yt="RMSE (Naira)")


if __name__ == "__main__":
    app.run(debug=False, port=int(os.environ.get("PORT", 8050)))
