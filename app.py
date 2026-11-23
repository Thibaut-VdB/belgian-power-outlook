import json
import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
from core import Forecaster, fetch_prices, fetch_weather_forecast, load_demo, FRIENDLY, TZ, MODELS

st.set_page_config(page_title="Belgian Power Outlook", page_icon="⚡", layout="wide")

BLUE, RED, GRAY, INK, MUTED = "#2a78d6", "#e34948", "#9a9890", "#3d3d3a", "#898781"
DIVERGING = [[0, "#185FA5"], [0.25, "#85B7EB"], [0.5, "#f0efec"], [0.75, "#F09595"], [1, "#A32D2D"]]


# ------------------------------------------------------------------ data
@st.cache_resource
def get_model():
    return Forecaster()


@st.cache_data(ttl=3 * 3600, show_spinner="Fetching the latest prices and weather forecast…")
def get_data():
    try:
        prices, wx = fetch_prices(), fetch_weather_forecast()
        return prices, wx, "live", pd.Timestamp.now(tz=TZ)
    except Exception as e:
        prices, wx = load_demo()
        return prices, wx, f"demo ({type(e).__name__})", pd.Timestamp.now(tz=TZ)


@st.cache_data
def get_backtest():
    tp = pd.read_csv(MODELS / "test_predictions.csv", index_col=0)
    tp.index = pd.to_datetime(tp.index, utc=True).tz_convert(TZ)
    return tp


fc = get_model()
prices, wx, mode, fetched = get_data()
X = fc.predict(fc.build(prices, wx))
last_known = X.attrs["last_known"]
meta = fc.meta

# published prices from today (local) up to the last published day
p_loc = prices.copy(); p_loc.index = p_loc.index.tz_convert(TZ)
today = pd.Timestamp.now(tz=TZ).normalize()
if mode != "live":
    today = (last_known - pd.Timedelta(days=0)).tz_localize(TZ)
pub = p_loc[(p_loc.index >= today) & (p_loc.index < last_known.tz_localize(TZ) + pd.Timedelta(days=1))]
fcl = X.copy(); fcl.index = fcl.index.tz_convert(TZ)

week = pd.concat([
    pd.DataFrame({"price": pub.values, "kind": "published", "p10": np.nan, "p90": np.nan}, index=pub.index),
    pd.DataFrame({"price": fcl["pred"], "kind": "forecast", "p10": fcl["p10"], "p90": fcl["p90"]}, index=fcl.index),
]).sort_index()
week["date"] = week.index.normalize().tz_localize(None)
week["hour"] = week.index.hour
now = pd.Timestamp.now(tz=TZ)
upcoming = week[week.index >= (now.floor("h") if mode == "live" else week.index.min())]


def fmt_time(ts):
    return ts.strftime("%a %d %b %H:%M")


def best_window(df, k, cheapest=True):
    r = df["price"].rolling(k).mean()
    end = r.idxmin() if cheapest else r.idxmax()
    start = df.index[df.index.get_loc(end) - k + 1]
    return start, end + pd.Timedelta(hours=1), r.loc[end], set(df.loc[start:end, "kind"])


# ------------------------------------------------------------------ header
st.title("⚡ Belgian Power Outlook")
st.caption("When is electricity cheap in Belgium this week? Hour-by-hour day-ahead price forecast for the next 7 days.")
status = (f"**Data:** {'live' if mode == 'live' else '⚠️ ' + mode + ' – showing bundled sample data'} · "
          f"last published prices: **{last_known:%a %d %b}** · everything after that is a forecast · "
          f"updated {fetched:%d %b %H:%M}")
st.markdown(status)

tab1, tab2, tab3, tab4 = st.tabs(["📅 This week's outlook", "🎯 How good is the model?",
                                  "🔍 What drives the price?", "ℹ️ How it works"])

# ================================================================== TAB 1
with tab1:
    ev_s, ev_e, ev_p, ev_k = best_window(upcoming, 4, True)
    pk_s, pk_e, pk_p, pk_k = best_window(upcoming, 3, False)
    neg = upcoming[upcoming["price"] < 0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average price, coming days", f"€{upcoming['price'].mean():.0f}/MWh")
    c2.metric(f"🚗 Best 4 hours to charge (≈ €{ev_p:.0f}/MWh)", f"{ev_s:%a %H:%M}–{ev_e:%H:%M}")
    c3.metric(f"⚠️ Avoid: most expensive 3 hours (≈ €{pk_p:.0f}/MWh)", f"{pk_s:%a %H:%M}–{pk_e:%H:%M}")
    c4.metric("☀️ Negative-price hours expected", f"{len(neg)}" + (f" · next {neg.index[0]:%a %H:%M}" if len(neg) else ""))

    st.subheader("Price heatmap: when is power cheap?")
    hm = week.pivot_table(index="date", columns="hour", values="price")
    kinds = week.groupby("date")["kind"].first()
    labels = [f"{d:%a %d %b}  {'● published' if kinds[d] == 'published' else '○ forecast'}" for d in hm.index]
    zmid = float(np.nanmedian(hm.values))
    span = float(np.nanmax(np.abs(hm.values - zmid)))
    fig = go.Figure(go.Heatmap(
        z=hm.values, x=[f"{h:02d}:00" for h in hm.columns], y=labels, colorscale=DIVERGING,
        zmin=zmid - span, zmax=zmid + span, xgap=2, ygap=2,
        hovertemplate="%{y}<br>%{x}: <b>€%{z:.0f}/MWh</b><extra></extra>",
        colorbar=dict(title="€/MWh", thickness=12)))
    fig.update_layout(height=60 + 42 * len(hm), margin=dict(l=10, r=10, t=10, b=10),
                      yaxis=dict(autorange="reversed"), plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
    st.caption("Blue = cheaper than this week's typical price, red = more expensive. "
               "Rows marked ● are official day-ahead prices; ○ rows are forecasts.")

    st.subheader("Hour-by-hour forecast with likely range")
    f = go.Figure()
    fw = week[week["kind"] == "forecast"]
    f.add_trace(go.Scatter(x=fw.index, y=fw["p90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    f.add_trace(go.Scatter(x=fw.index, y=fw["p10"], fill="tonexty", fillcolor="rgba(42,120,214,0.15)",
                           line=dict(width=0), name="Likely range (10–90%)", hoverinfo="skip"))
    pw = week[week["kind"] == "published"]
    f.add_trace(go.Scatter(x=pw.index, y=pw["price"], name="Published price", line=dict(color=INK, width=2)))
    f.add_trace(go.Scatter(x=fw.index, y=fw["price"], name="Forecast", line=dict(color=BLUE, width=2, dash="dot")))
    f.add_hline(y=0, line=dict(color=MUTED, width=1))
    f.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="€/MWh",
                    legend=dict(orientation="h", y=1.08), hovermode="x unified")
    st.plotly_chart(f, width="stretch")
    st.info("These are **wholesale** day-ahead prices. On a dynamic contract you pay this price plus fixed "
            "network costs, taxes and your supplier's margin, so the *timing* of cheap and expensive hours carries "
            "over directly to your bill.", icon="💡")

# ================================================================== TAB 2
with tab2:
    res = meta["results"]
    two, base = res["Model (two-stage)"], res["4-week hour-of-week average"]
    persist = res["Same hour, last known day"]
    st.markdown(f"Tested on **{pd.Timestamp(meta['test_start']):%d %b %Y} – 22 Nov 2026**, a period the model never saw "
                "during training. Every forecast only uses information that was available at the time.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Average error", f"€{two['MAE']:.0f}/MWh",
              f"{(two['MAE'] / base['MAE'] - 1) * 100:.0f}% vs best simple rule", delta_color="inverse")
    k2.metric("Lower error than 'same as last published day'", f"{(1 - two['MAE'] / persist['MAE']) * 100:.0f}%")
    k3.metric("Extra cost vs truly cheapest 4 hours", f"€{two['cheapest4_regret']:.1f}/MWh",
              f"{(two['cheapest4_regret'] / base['cheapest4_regret'] - 1) * 100:.0f}% vs best simple rule",
              delta_color="inverse")
    k4.metric("Range coverage (target 80%)", f"{meta['band_coverage'] * 100:.0f}%")

    st.subheader("Error grows the further ahead we look")
    names = {"Model (two-stage)": ("Our model", BLUE, "solid"),
             "Same hour, last known day": ("Same as last published day", GRAY, "dot"),
             "Same hour, last week": ("Same as last week", "#eb6834", "dash"),
             "4-week hour-of-week average": ("4-week average for that hour", "#1baf7a", "dashdot")}
    g = go.Figure()
    for k, (lab, col, dash) in names.items():
        mh = res[k]["MAE_by_h"]
        g.add_trace(go.Scatter(x=[f"+{h} d" for h in mh], y=list(mh.values()), name=lab, mode="lines+markers",
                               line=dict(color=col, width=3 if k.startswith("Model") else 2, dash=dash)))
    g.update_layout(height=330, yaxis_title="Average error (€/MWh)", yaxis_rangemode="tozero",
                    margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(g, width="stretch")

    st.subheader("Forecast vs reality")
    bt = get_backtest()
    hsel = st.select_slider("Forecast made how many days ahead?", options=[1, 2, 3, 4, 5, 6], value=2)
    b = bt[bt["h"] == hsel]
    g2 = go.Figure()
    g2.add_trace(go.Scatter(x=b.index, y=b["p90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    g2.add_trace(go.Scatter(x=b.index, y=b["p10"], fill="tonexty", fillcolor="rgba(42,120,214,0.15)",
                            line=dict(width=0), name="Likely range"))
    g2.add_trace(go.Scatter(x=b.index, y=b["price"], name="Actual price", line=dict(color=INK, width=1.2)))
    g2.add_trace(go.Scatter(x=b.index, y=b["pred"], name="Forecast", line=dict(color=BLUE, width=1.2)))
    g2.update_layout(height=380, yaxis_title="€/MWh", margin=dict(l=10, r=10, t=10, b=10),
                     legend=dict(orientation="h", y=1.1), hovermode="x unified")
    st.plotly_chart(g2, width="stretch")

    table = pd.DataFrame({names[k][0]: {"Average error (€/MWh)": v["MAE"], "RMSE (€/MWh)": v["RMSE"],
                                        "Cheapest 4 hours found": f"{v['cheapest4_overlap']:.0%}",
                                        "Extra cost vs true cheapest 4 h (€/MWh)": v["cheapest4_regret"]}
                          for k, v in res.items() if k in names}).T
    st.dataframe(table.style.format(precision=1), width="stretch")

    st.warning("**Honest note.** The test period coincided with a sharp rise in Belgian prices (Q4 2026 average "
               "≈ €197/MWh, versus €80–130 in earlier years). In the 12 months before, the same model was off by "
               "≈ €21/MWh on average. In a fast-rising market it lags behind, so it tends to forecast too low and the "
               f"likely range covers {meta['band_coverage']:.0%} of actual prices instead of 80%. A gas-price input "
               "would be the main improvement.", icon="🧭")

# ================================================================== TAB 3
with tab3:
    st.subheader("What moves the price, overall")
    imp = pd.Series(meta["shap_importance"]).rename(index=FRIENDLY).sort_values().tail(12)
    gi = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=BLUE,
                          hovertemplate="%{y}: ±€%{x:.1f}/MWh<extra></extra>"))
    gi.update_layout(height=420, xaxis_title="Average impact on the forecast (€/MWh, SHAP)",
                     margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(gi, width="stretch")
    st.caption("SHAP values split each forecast into contributions per input. Bigger bar = that input moves "
               "the forecast more on average.")

    st.subheader("Why this forecast?")
    opts = list(fcl.index)
    default = int(np.argmin(fcl["pred"].values))
    pick = st.selectbox("Pick a forecast hour", opts, index=default, format_func=fmt_time)
    row = X.loc[[pick.tz_convert("UTC")]]
    ex = fc.explain(row).iloc[0]
    base_val = float(row["level"].iloc[0]) + ex["_base"]
    contrib = ex.drop("_base").rename(index=FRIENDLY)
    contrib = contrib[contrib.abs() > 0.5].sort_values(key=abs, ascending=False).head(8)
    other = ex.drop("_base").sum() - contrib.sum()
    wf = go.Figure(go.Waterfall(
        orientation="h", measure=["absolute"] + ["relative"] * (len(contrib) + 1) + ["total"],
        y=["Starting point: recent price level"] + list(contrib.index) + ["Everything else", "Forecast"],
        x=[base_val] + list(contrib.values) + [other, 0],
        increasing=dict(marker_color=RED), decreasing=dict(marker_color=BLUE), totals=dict(marker_color=INK),
        connector=dict(line=dict(color=MUTED, width=1)),
        hovertemplate="%{y}: %{x:+.1f} €/MWh<extra></extra>"))
    wf.update_layout(height=420, xaxis_title="€/MWh", yaxis=dict(autorange="reversed"),
                     margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(wf, width="stretch")
    st.caption(f"Forecast for {fmt_time(pick)}: **€{fcl.loc[pick, 'pred']:.0f}/MWh**. Red pushes the price up, "
               "blue pushes it down.")

    st.subheader("What if the weather changes?")
    days = sorted(fcl["local_date"].unique())
    dsel = st.selectbox("Day", days, format_func=lambda d: pd.Timestamp(d).strftime("%A %d %b"))
    s1, s2, s3, s4 = st.columns(4)
    wind_f = s1.slider("Wind (onshore + offshore)", -80, 100, 0, 10, format="%d%%")
    temp_d = s2.slider("Temperature", -10, 10, 0, 1, format="%+d °C")
    sun_f = s3.slider("Sunshine", -100, 100, 0, 10, format="%d%%")
    hol = s4.toggle("Treat as public holiday")
    Xd = X[X["local_date"] == dsel].copy()
    Xs = Xd.copy()
    Xs["wind_onshore"] *= 1 + wind_f / 100
    Xs["wind_offshore"] *= 1 + wind_f / 100
    Xs["wind_offshore_cubed"] = np.clip(Xs["wind_offshore"], 0, 45) ** 3 / 1e4
    Xs["temp"] += temp_d
    Xs["heating_degrees"] = np.clip(15 - Xs["temp"], 0, None)
    Xs["radiation"] *= 1 + sun_f / 100
    if hol:
        Xs["holiday"] = 1; Xs["weekend_or_hol"] = 1
    base_p, scen_p = fc.predict(Xd), fc.predict(Xs)
    hrs = base_p.index.tz_convert(TZ)
    gw = go.Figure()
    gw.add_trace(go.Scatter(x=hrs, y=base_p["pred"], name="Forecast", line=dict(color=GRAY, width=2)))
    gw.add_trace(go.Scatter(x=hrs, y=scen_p["pred"], name="Your scenario", line=dict(color=BLUE, width=3)))
    gw.update_layout(height=330, yaxis_title="€/MWh", margin=dict(l=10, r=10, t=10, b=10),
                     legend=dict(orientation="h", y=1.1), hovermode="x unified")
    st.plotly_chart(gw, width="stretch")
    dlt = scen_p["pred"].mean() - base_p["pred"].mean()
    st.markdown(f"Daily average: **€{base_p['pred'].mean():.0f}** → **€{scen_p['pred'].mean():.0f}/MWh** "
                f"({dlt:+.0f}). Residual load: {base_p['resload_pred'].mean():,.0f} → "
                f"{scen_p['resload_pred'].mean():,.0f} MW.")

# ================================================================== TAB 4
with tab4:
    st.markdown(f"""
### Who is this for?
Households and small businesses on **dynamic electricity contracts**, and anyone with flexible consumption:
EV charging, heat pumps, home batteries, washing machines. Official day-ahead prices are only published around
noon for the next day. This app looks further ahead.

### How it works
1. **Data.** Belgian day-ahead prices since 2023 (Energy-Charts), Belgian electricity demand, wind and solar
   production (Elia Open Data) and weather for four locations: Brussels, Antwerp, Liège and the offshore wind zone (Open-Meteo).
2. **Stage A: residual load.** A LightGBM model predicts *residual load* (demand minus wind and solar) from the weather
   forecast and the calendar. Low residual load means little expensive gas power is needed, so prices drop.
   Test error: {meta['stageA_mae']:,.0f} MW, versus {meta['stageA_mae_naive']:,.0f} MW for "same as last week".
3. **Stage B: price.** A second LightGBM model predicts the price for every hour up to 6 days beyond the last
   published day, using predicted residual load, weather, calendar and recent prices.
4. **Handling price-level shifts.** Tree models can't predict levels they've never seen. The model therefore predicts
   the *deviation from the last 7 days' average price*, so it adapts when the whole market moves up or down.
5. **Likely range.** The 10–90% band comes from a 12-month rolling backtest (conformal prediction), scaled by recent
   price volatility.
6. **Explainability.** SHAP values show how each input pushes a forecast up or down.

### Validation
Time-based split: trained on data until August 2026, tested on 24 Aug – 22 Nov 2026. Compared against three simple
rules. Besides average error, the model is judged on what matters to users: does it find the cheapest hours?

### Limitations
- Wholesale prices only (no network costs or taxes).
- No gas-price input. Fast market-wide price moves are only picked up through recent prices.
- Historical weather "forecasts" used for training are mostly short-range, so real 5–6-day-ahead accuracy is
  somewhat lower than in the backtest.

### Sources and credits
- Day-ahead prices: [Energy-Charts](https://energy-charts.info) (Fraunhofer ISE), CC BY 4.0
- Grid data: [Elia Open Data](https://opendata.elia.be)
- Weather: [Open-Meteo](https://open-meteo.com)

*Built by Thibaut for the Machine Learning course (Vlerick MAI 2026–27), developed with AI assistance.*
""")
