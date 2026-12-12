"""Functions used by the modelling notebook (03_model.ipynb): building the forecast table,
the weather factors, the tuning of the models, the expanding-window evaluation and the
comparison of forecasts. Several of them are called from more than one place.

Code written with the assistance of Claude (Anthropic). AI use is declared in the appendix of the paper.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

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
    t = t[gap_days == 7]
    # Drop the weeks where a variable is missing (the first 13 weeks, before the 13-week average
    # exists). y_spike is not used here: it needs 52 weeks of history, so it is missing for the
    # whole of 2008, and dropping those weeks would remove 2008 from the regressions too.
    # The weeks without y_spike are left out of the spike classification only (see walk_forward).
    t = t.dropna(subset=[c for c in t.columns if c != "y_spike"])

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


# Grid searched for the random forest, at each step of the expanding window.
# min_samples_leaf: minimum number of weeks in a leaf (larger = smoother, less over-fitting).
# max_features: share of the variables considered at each split (1.0 = plain bagging).
RF_GRID = {"min_samples_leaf": [5, 10, 20, 40], "max_features": [1/3, 2/3, 1.0]}


def make_features(train, test, anom_cols, base_cols, min_variance=0.8, use_coldest=True):
    """Build the two sets of variables for a train/test split: base (past volatility + month)
    and base + weather. The PCA of the weather is fitted on the training weeks only."""
    f_train, f_test, pca = weather_factors(train, test, anom_cols, min_variance)
    weather_cols = list(f_train.columns) + (["coldest_day_anom"] if use_coldest else [])
    Xb_train, Xb_test = train[base_cols], test[base_cols]
    Xw_train = pd.concat([Xb_train, f_train, train[["coldest_day_anom"]]], axis=1)[base_cols + weather_cols]
    Xw_test = pd.concat([Xb_test, f_test, test[["coldest_day_anom"]]], axis=1)[base_cols + weather_cols]
    return Xb_train, Xb_test, Xw_train, Xw_test, pca


def tune_forest(train, anom_cols, base_cols, grid, min_variance=0.8, use_coldest=True,
                seed=42, n_val_years=2, n_trees=200):
    """Choose the forest's settings using the training weeks only, in time order.
    Each of the last n_val_years training years is predicted by forests fitted on the years
    before it (the PCA is refitted too); the settings with the lowest average MSE win.
    The base forest and the weather forest are tuned separately, so that each gets its best
    settings. n_trees is smaller than in the final forest, only to save time."""
    years = sorted(train["target_week"].dt.year.unique())
    settings = [(leaf, mf) for leaf in grid["min_samples_leaf"] for mf in grid["max_features"]]
    mse = {"base": {s: [] for s in settings}, "weather": {s: [] for s in settings}}
    for val_year in years[-n_val_years:]:
        inner_train = train[train["target_week"].dt.year < val_year]
        inner_val = train[train["target_week"].dt.year == val_year]
        Xb_tr, Xb_val, Xw_tr, Xw_val, _ = make_features(inner_train, inner_val, anom_cols, base_cols,
                                                        min_variance, use_coldest)
        for leaf, mf in settings:
            for kind, X_tr, X_val in [("base", Xb_tr, Xb_val), ("weather", Xw_tr, Xw_val)]:
                forest = RandomForestRegressor(n_estimators=n_trees, min_samples_leaf=leaf, max_features=mf,
                                               random_state=seed, n_jobs=-1).fit(X_tr, inner_train["y_logvol"])
                error = ((inner_val["y_logvol"] - forest.predict(X_val)) ** 2).mean()
                mse[kind][(leaf, mf)].append(error)
    # For each kind of forest, keep the settings with the lowest average validation MSE
    return {kind: min(settings, key=lambda s: np.mean(mse[kind][s])) for kind in mse}


# Grid searched for the logistic regression, at each step of the expanding window.
# C is the inverse of the penalty on the coefficients (L2): small C = strong penalty, coefficients
# pulled towards zero; large C = weak penalty, close to an unpenalised logistic regression.
LOGIT_C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]


def fit_logit(X, y, C):
    """Standardise the variables on the given weeks, then fit a logistic regression with an L2
    penalty of strength 1/C. class_weight="balanced" because spikes are rare."""
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(scaler.transform(X), y)
    return scaler, model


def tune_logit(train, anom_cols, base_cols, grid, min_variance=0.8, use_coldest=True, n_val_years=2):
    """Choose the penalty C of the two logistic regressions using the training weeks only, in time
    order (same scheme as tune_forest). Only weeks where the spike is defined are used.
    Score: log loss weighted like the training (each class counts equally), so that a model is not
    rewarded for simply predicting "no spike". Lower is better."""
    train = train[train["y_spike"].notna()]
    years = sorted(train["target_week"].dt.year.unique())
    loss = {"base": {c: [] for c in grid}, "weather": {c: [] for c in grid}}
    for val_year in years[-n_val_years:]:
        inner_train = train[train["target_week"].dt.year < val_year]
        inner_val = train[train["target_week"].dt.year == val_year]
        Xb_tr, Xb_val, Xw_tr, Xw_val, _ = make_features(inner_train, inner_val, anom_cols, base_cols,
                                                        min_variance, use_coldest)
        y_tr, y_val = inner_train["y_spike"].astype(int), inner_val["y_spike"].astype(int)
        if y_tr.nunique() < 2:   # no spike at all in these training weeks: nothing to learn from
            continue
        weights = compute_sample_weight("balanced", y_val)
        for C in grid:
            for kind, X_tr, X_val in [("base", Xb_tr, Xb_val), ("weather", Xw_tr, Xw_val)]:
                scaler, model = fit_logit(X_tr, y_tr, C)
                p = model.predict_proba(scaler.transform(X_val))[:, 1]
                loss[kind][C].append(log_loss(y_val, p, sample_weight=weights, labels=[0, 1]))
    if not loss["base"][grid[0]]:   # no usable validation year: keep scikit-learn's default
        return {"base": 1.0, "weather": 1.0}
    return {kind: min(grid, key=lambda c: np.mean(loss[kind][c])) for kind in loss}


def walk_forward(table, anom_cols, start, end, first_test_year, base_cols,
                 seed=42, min_variance=0.8, use_coldest=True,
                 rf_grid=RF_GRID, rf_leaf=10, rf_max_features=1/3, logit_grid=LOGIT_C_GRID):
    """Expanding-window evaluation: for each test year, fit every model on all earlier weeks
    of the period, then predict that year's weeks. Nothing from the test year is used to fit,
    nor to choose the forest's settings.
    rf_grid: settings searched for the random forest (see tune_forest). If None, the forest
    uses the fixed values rf_leaf and rf_max_features instead (used in the robustness checks).
    logit_grid: values of C searched for the logistic regression (see tune_logit). If None, C = 1,
    scikit-learn's default."""
    period = table[(table["target_week"] >= start) & (table["target_week"] <= end)]
    rows = []
    for year in sorted(period["target_week"].dt.year.unique()):
        if year < first_test_year:
            continue
        train = period[period["target_week"].dt.year < year]
        test = period[period["target_week"].dt.year == year]

        Xb_train, Xb_test, Xw_train, Xw_test, pca = make_features(train, test, anom_cols, base_cols,
                                                                  min_variance, use_coldest)

        # Regression: next week's log volatility
        ols_base = LinearRegression().fit(Xb_train, train["y_logvol"])
        ols_weather = LinearRegression().fit(Xw_train, train["y_logvol"])

        # Random forest: settings chosen on the training weeks only (or fixed, if rf_grid is None)
        if rf_grid is None:
            best = {"base": (rf_leaf, rf_max_features), "weather": (rf_leaf, rf_max_features)}
        else:
            best = tune_forest(train, anom_cols, base_cols, rf_grid, min_variance, use_coldest, seed)
        rf_base = RandomForestRegressor(n_estimators=500, min_samples_leaf=best["base"][0],
                                        max_features=best["base"][1],
                                        random_state=seed, n_jobs=-1).fit(Xb_train, train["y_logvol"])
        rf_weather = RandomForestRegressor(n_estimators=500, min_samples_leaf=best["weather"][0],
                                           max_features=best["weather"][1],
                                           random_state=seed, n_jobs=-1).fit(Xw_train, train["y_logvol"])

        # Classification: is next week a spike? Penalty C chosen on the training weeks only
        # (or C = 1 if logit_grid is None). Only the training weeks where the spike is defined
        # (52 weeks of history) are used.
        if logit_grid is None:
            best_C = {"base": 1.0, "weather": 1.0}
        else:
            best_C = tune_logit(train, anom_cols, base_cols, logit_grid, min_variance, use_coldest)
        has_spike = train["y_spike"].notna()
        y_spike_train = train.loc[has_spike, "y_spike"].astype(int)
        sb, logit_base = fit_logit(Xb_train[has_spike], y_spike_train, best_C["base"])
        sw, logit_weather = fit_logit(Xw_train[has_spike], y_spike_train, best_C["weather"])

        rows.append(pd.DataFrame({
            "year": year,
            "y_logvol": test["y_logvol"],
            "ols_base": ols_base.predict(Xb_test),
            "ols_weather": ols_weather.predict(Xw_test),
            "rf_base": rf_base.predict(Xb_test),
            "rf_weather": rf_weather.predict(Xw_test),
            "y_spike": test["y_spike"].astype(int),   # always defined in the test years (2012 onwards)
            "p_base": logit_base.predict_proba(sb.transform(Xb_test))[:, 1],
            "p_weather": logit_weather.predict_proba(sw.transform(Xw_test))[:, 1],
            "n_factors": pca.n_components_,
            # settings used by the two forests this year (kept for the paper)
            "rf_base_leaf": best["base"][0], "rf_base_max_features": round(best["base"][1], 2),
            "rf_weather_leaf": best["weather"][0], "rf_weather_max_features": round(best["weather"][1], 2),
            # penalty used by the two logistic regressions this year (kept for the paper)
            "logit_base_C": best_C["base"], "logit_weather_C": best_C["weather"],
        }, index=test.index))
    return pd.concat(rows), rf_weather, Xw_train.columns


def compare_forecasts(y, pred_base, pred_model, hac_lags=4, nested=False):
    """Out-of-sample comparison of two forecasts of the same target.
    oos_r2 > 0: the model has a lower mean squared error than the base.
    Diebold-Mariano test: regress the loss difference on a constant, with Newey-West
    standard errors (the weekly losses are autocorrelated). t > 0: the model is better. Two-sided p.
    Clark-West test (only if nested=True, i.e. the model contains the base, as with a linear model
    plus extra variables): when the extra variables are useless, the bigger model still pays for
    estimating their coefficients, so its MSE is expected to be larger and the Diebold-Mariano test
    rejects too rarely. Clark and West (2007) add back the squared gap between the two forecasts
    to correct for this. One-sided p: the alternative is that the bigger model forecasts better."""
    loss_base, loss_model = (y - pred_base) ** 2, (y - pred_model) ** 2
    diff = (loss_base - loss_model).to_numpy()
    test = sm.OLS(diff, np.ones(len(diff))).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    result = {
        "mse_base": loss_base.mean(),
        "mse_model": loss_model.mean(),
        "oos_r2": 1 - loss_model.mean() / loss_base.mean(),
        "dm_t": float(test.tvalues[0]),
        "dm_p": float(test.pvalues[0]),
        "cw_t": np.nan,
        "cw_p": np.nan,
    }
    if nested:
        adjusted = (loss_base - (loss_model - (pred_base - pred_model) ** 2)).to_numpy()
        cw = sm.OLS(adjusted, np.ones(len(adjusted))).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
        result["cw_t"] = float(cw.tvalues[0])
        result["cw_p"] = float(norm.sf(cw.tvalues[0]))   # one-sided
    return result