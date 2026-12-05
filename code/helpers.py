"""Functions shared by the modelling and figure notebooks.

Code written with the assistance of Claude (Anthropic). AI use is declared in the appendix of the paper.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

MONTHS = list(range(1, 13))


def build_model_table(weekly, spike_multiple=2.0, spike_window=52):
    """Turn the weekly table into one row per forecast: information known at the end of
    week t (features) and what happens in week t+1 (targets)."""
    t = pd.DataFrame(index=weekly.index)
    lv = np.log(weekly["volatility"])

    # Past volatility, known at the end of week t (log scale: volatility is very skewed)
    t["lv_last"] = lv
    t["lv_avg4"] = lv.rolling(4).mean()
    t["lv_avg13"] = lv.rolling(13).mean()

    # Weather of week t
    anom_cols = [c for c in weekly.columns if c.startswith("anom_")]
    t[anom_cols] = weekly[anom_cols]
    t["coldest_day_anom"] = weekly["coldest_day_anom"]

    # Targets: week t+1
    t["target_week"] = weekly.index.to_series().shift(-1)
    t["y_logvol"] = lv.shift(-1)
    # Spike: next week's volatility above 2 x its median over the last 52 weeks (known at t)
    recent_median = weekly["volatility"].rolling(spike_window).median()
    t["y_spike"] = (weekly["volatility"].shift(-1) > spike_multiple * recent_median).astype(float)
    t.loc[recent_median.isna(), "y_spike"] = np.nan

    # Keep only forecasts for the very next week (drops the one 14-day gap at Easter 2011)
    gap_days = (t["target_week"] - t.index.to_series()).dt.days
    t = t[gap_days == 7].dropna()
    t["y_spike"] = t["y_spike"].astype(int)

    # Month of the target week (the calendar is known in advance): 11 dummies, January = reference
    month = pd.Categorical(t["target_week"].dt.month, categories=MONTHS)
    dummies = pd.get_dummies(month, prefix="m", drop_first=True).astype(float)
    dummies.index = t.index
    return t.join(dummies), anom_cols


def weather_factors(train, test, anom_cols, min_variance=0.8):
    """Standardise the 15 city anomalies and summarise them with PCA, fitted on the
    training weeks only. Keeps the fewest components that explain min_variance."""
    scaler = StandardScaler().fit(train[anom_cols])
    full = PCA().fit(scaler.transform(train[anom_cols]))
    k = int(np.searchsorted(np.cumsum(full.explained_variance_ratio_), min_variance) + 1)
    pca = PCA(n_components=k).fit(scaler.transform(train[anom_cols]))
    names = [f"pc{i + 1}" for i in range(k)]
    f_train = pd.DataFrame(pca.transform(scaler.transform(train[anom_cols])), index=train.index, columns=names)
    f_test = pd.DataFrame(pca.transform(scaler.transform(test[anom_cols])), index=test.index, columns=names)
    return f_train, f_test, pca


def walk_forward(table, anom_cols, start, end, first_test_year, base_cols,
                 seed=42, min_variance=0.8, use_coldest=True, rf_leaf=10):
    """Expanding-window evaluation: for each test year, fit every model on all earlier weeks
    of the period, then predict that year's weeks. Nothing from the test year is used to fit."""
    period = table[(table["target_week"] >= start) & (table["target_week"] <= end)]
    rows = []
    for year in sorted(period["target_week"].dt.year.unique()):
        if year < first_test_year:
            continue
        train = period[period["target_week"].dt.year < year]
        test = period[period["target_week"].dt.year == year]

        f_train, f_test, pca = weather_factors(train, test, anom_cols, min_variance)
        weather_cols = list(f_train.columns) + (["coldest_day_anom"] if use_coldest else [])
        Xb_train, Xb_test = train[base_cols], test[base_cols]
        Xw_train = pd.concat([Xb_train, f_train, train[["coldest_day_anom"]]], axis=1)[base_cols + weather_cols]
        Xw_test = pd.concat([Xb_test, f_test, test[["coldest_day_anom"]]], axis=1)[base_cols + weather_cols]

        # Regression: next week's log volatility
        ols_base = LinearRegression().fit(Xb_train, train["y_logvol"])
        ols_weather = LinearRegression().fit(Xw_train, train["y_logvol"])
        rf_base = RandomForestRegressor(n_estimators=500, min_samples_leaf=rf_leaf,
                                        random_state=seed, n_jobs=-1).fit(Xb_train, train["y_logvol"])
        rf_weather = RandomForestRegressor(n_estimators=500, min_samples_leaf=rf_leaf,
                                           random_state=seed, n_jobs=-1).fit(Xw_train, train["y_logvol"])

        # Classification: is next week a spike? Features are standardised on the training weeks;
        # class_weight="balanced" because spikes are rare.
        sb, sw = StandardScaler().fit(Xb_train), StandardScaler().fit(Xw_train)
        logit_base = LogisticRegression(class_weight="balanced", max_iter=2000).fit(sb.transform(Xb_train), train["y_spike"])
        logit_weather = LogisticRegression(class_weight="balanced", max_iter=2000).fit(sw.transform(Xw_train), train["y_spike"])

        rows.append(pd.DataFrame({
            "year": year,
            "y_logvol": test["y_logvol"],
            "ols_base": ols_base.predict(Xb_test),
            "ols_weather": ols_weather.predict(Xw_test),
            "rf_base": rf_base.predict(Xb_test),
            "rf_weather": rf_weather.predict(Xw_test),
            "y_spike": test["y_spike"],
            "p_base": logit_base.predict_proba(sb.transform(Xb_test))[:, 1],
            "p_weather": logit_weather.predict_proba(sw.transform(Xw_test))[:, 1],
            "n_factors": pca.n_components_,
        }, index=test.index))
    return pd.concat(rows), rf_weather, Xw_train.columns


def compare_forecasts(y, pred_base, pred_model, hac_lags=4):
    """Out-of-sample comparison of two forecasts of the same target.
    oos_r2 > 0: the model has a lower mean squared error than the base.
    Diebold-Mariano test: regress the loss difference on a constant, with Newey-West
    standard errors (the weekly losses are autocorrelated). t > 0: the model is better."""
    loss_base, loss_model = (y - pred_base) ** 2, (y - pred_model) ** 2
    diff = (loss_base - loss_model).to_numpy()
    test = sm.OLS(diff, np.ones(len(diff))).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    return {
        "mse_base": loss_base.mean(),
        "mse_model": loss_model.mean(),
        "oos_r2": 1 - loss_model.mean() / loss_base.mean(),
        "dm_t": float(test.tvalues[0]),
        "dm_p": float(test.pvalues[0]),
    }