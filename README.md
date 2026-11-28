# ⚡ Belgian Power Outlook

**When is electricity cheap in Belgium this week?** A phone-style web app that forecasts Belgian day-ahead electricity
prices hour by hour, up to 6 days beyond the last official day, and turns them into decisions for households.

Built for the Machine Learning course (Vlerick MAI 2026–27), developed with AI assistance.

## The app
| Screen | What you can do |
|---|---|
| 🏠 Home | Live "now" status ring, next cheap window, 7-day cards, hour-by-hour bars, **heatmap**, forecast curve with likely range. Prices in c€/kWh (all-in estimate, adjustable in ⚙️) |
| 🔌 Plan | Add the cheapest slot to your calendar (.ics or Google Calendar). Pick an appliance (car, washer, dishwasher, dryer, boiler, battery), **drag your time slot** over the price bars and see the cost live; yearly savings from a 15-month replay |
| 🎮 Beat the AI | A game on real past days: pick the 4 cheapest hours to charge a car, then see whether you or the model did better |
| 🧪 ML lab | Leaderboard of 5 models, **live track record** (daily saved forecasts vs real prices), feature selection (Ridge vs Lasso, SHAP-based), model arena (forecasts vs reality per week), animated forecast evolution, weather what-if lab, accuracy, SHAP drivers, method |

## Method in short
1. **Stage A:** LightGBM predicts Belgian *residual load* (demand − wind − solar) from weather forecasts and the calendar.
2. **Stage B:** a price model predicts every hour 1–6 days beyond the last published day, as a deviation from the recent
   7-day price level (so it adapts to market-wide price shifts).
3. **Model choice:** linear regression, LightGBM, LightGBM tuned with Optuna, an MLP neural network and an ensemble,
   compared with 4-fold walk-forward validation. Tuned LightGBM selected (walk-forward error €20.3/MWh).
4. **Feature selection:** Ridge vs Lasso vs Elastic Net, and SHAP-based backward selection for LightGBM, under the same
   walk-forward validation. Lasso keeps 23 of 24 features and removing features doesn't lower the error, so all 24 are kept.
5. **Likely range:** conformal-style 10–90% band from a 12-month rolling backtest, scaled by recent volatility.
6. **Explainability:** SHAP values.

**Test (24 Aug – 22 Nov 2026, a sharp price surge):** average error €44.5/MWh, 22% lower than "same as last published day"
and 11% lower than the best simple rule. **Savings replay (15 months):** an EV driver (2,700 kWh/yr, flexible within
2 days) would have paid ≈ €268/year less on the energy part than without planning, capturing 94% of the maximum possible saving.

## Repository
- `app.py`: Streamlit host: fetches live data, runs the forecast, serves the app
- `core.py`: features, two-stage forecaster, live data fetching (Energy-Charts, Open-Meteo)
- `track.py` + `.github/workflows/track.yml`: a GitHub Action saves the app's forecast every day at 14:17 to `track/forecasts.csv`; the app compares it with the real prices
- `payload.py`: prepares the data for the interface (week, what-if scenarios, savings replay, game rounds, ML lab)
- `frontend/app.html`: the phone-style interface (HTML/CSS/JavaScript, Chart.js)
- `models/`: trained models, calibration, backtests and model comparison
- `training/BPO_01_data.ipynb`: data download (Google Colab)
- `training/BPO_02_models.ipynb`: the full ML pipeline in Colab (same code as the three scripts below)
- `training/BPO_03_feature_selection.ipynb`: feature selection experiments in Colab
- `training/dataset.py`, `compare_models.py`, `train_models.py`, `select_features.py`: features + Stage A, model comparison + Optuna, final model, feature selection

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Training additionally needs `scikit-learn` and `optuna`.

## Data sources
- Day-ahead prices: [Energy-Charts](https://energy-charts.info) (Fraunhofer ISE), CC BY 4.0
- Load, wind, solar: [Elia Open Data](https://opendata.elia.be)
- Weather: [Open-Meteo](https://open-meteo.com)

*Wholesale prices plus an adjustable estimate of network costs, levies and supplier fee. Not financial advice.*
