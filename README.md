# ⚡ Belgian Power Outlook

**When is electricity cheap in Belgium this week?**
A web app that forecasts Belgian day-ahead electricity prices hour by hour for the next 7 days and turns them into
simple advice: when to charge your EV, which hours to avoid, and when prices go negative.

Built for the Machine Learning course (Vlerick MAI 2026–27), developed with AI assistance.

## What's in the app
| Tab | Content |
|---|---|
| This week's outlook | Price heatmap (days × hours), forecast with likely range, advice cards |
| How good is the model? | Backtest vs three simple rules, error by forecast horizon, cheapest-hours metric |
| What drives the price? | SHAP drivers, per-hour explanation, weather what-if simulator |
| How it works | Data, method, validation, limitations, sources |

## Method in short
1. **Stage A:** LightGBM predicts Belgian *residual load* (demand − wind − solar) from weather forecasts and the calendar.
2. **Stage B:** LightGBM predicts the hourly price 1–6 days beyond the last published day, as a deviation from the
   recent 7-day price level (so it adapts to market-wide price shifts).
3. **Likely range:** conformal-style 10–90% band from a 12-month rolling backtest, scaled by recent volatility.

**Test results (24 Aug – 22 Nov 2026):** average error €44/MWh, 23% lower than "same as last published day" and
12% lower than the best simple rule. When picking the 4 cheapest hours of a day, the extra cost compared with the truly
cheapest hours is €6.4/MWh, against €10.2 for the best simple rule.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
The app fetches live data. If that fails it falls back to the bundled sample data in `demo/`.

## Repository
- `app.py`: Streamlit app
- `core.py`: feature engineering, forecasting, live data fetching
- `models/`: trained models, calibration and backtest results
- `training/BPO_01_data.ipynb`: data download (Google Colab)
- `training/train_models.py`: model training and evaluation

## Data sources
- Day-ahead prices: [Energy-Charts](https://energy-charts.info) (Fraunhofer ISE), CC BY 4.0
- Load, wind, solar: [Elia Open Data](https://opendata.elia.be)
- Weather: [Open-Meteo](https://open-meteo.com)

*Prices shown are wholesale day-ahead prices, excluding network costs, taxes and supplier margins.*
