# Quantile gradient boosting, stacked on HAR, with conformal calibration.
#
# Three design decisions that each measurably improved out-of-sample results:
#  1. All targets are modeled in LOG space. Range is fat-tailed and its level
#     shifts across volatility eras; log-space training transfers across
#     regimes. Quantiles are equivariant under monotone transforms, so
#     exp(log-space quantile) is the raw-space quantile, exactly.
#  2. A HAR regression (Corsi 2009: tomorrow's log-range on day/week/month
#     average log-range) is the backbone; LightGBM is trained on its
#     RESIDUALS. Trees cannot extrapolate - tested on a volatility regime
#     above anything in training, their predictions cap at training leaf
#     values, while the linear backbone extrapolates the level smoothly.
#     So the linear model carries the level and the trees only contribute a
#     bounded nonlinear correction around it. Since the backbone is a
#     per-row constant shift, residual quantiles + base remain valid
#     quantiles of the target.
#  3. Adaptive shrinkage: the tree correction is scaled by a weight
#     lambda in [0, 1], estimated by least squares on pooled out-of-fold
#     predictions from an inner time-series cross-fit. On assets where the
#     trees find no signal beyond HAR, lambda goes to ~0 and the forecaster
#     gracefully degrades to pure HAR instead of adding overfit noise.
#  4. Conformalized quantile regression (CQR, Romano et al. 2019): quantile
#     models are slightly overconfident out-of-sample, so band-miss sizes are
#     measured on the calibration slice and the band is adjusted by their
#     empirical 80th percentile. Additive in log space, so the raw band
#     scales multiplicatively with the forecast level.

import numpy as np
import lightgbm as lgb
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

SEED = 42

PARAMS = dict(
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=SEED,
    verbose=-1,
)

RANGE_QUANTILES = (0.10, 0.50, 0.90)
STRETCH_QUANTILES = (0.50, 0.80)
COVERAGE = 0.80
HAR_COLS = ["range_pct", "range_ma_5", "range_ma_22"]
EPS = 1e-6  # stretch targets can touch zero; range cannot, but clip anyway

TARGETS = ("range_next", "up_next", "down_next")
QUANTILES = {"range_next": RANGE_QUANTILES,
             "up_next": STRETCH_QUANTILES,
             "down_next": STRETCH_QUANTILES}


def _log(a):
    return np.log(np.maximum(a, EPS))


def _quantile_model(alpha):
    return lgb.LGBMRegressor(objective="quantile", alpha=alpha, **PARAMS)


def _mean_model():
    return lgb.LGBMRegressor(objective="regression", **PARAMS)


class RangeForecaster:
    """Forecasts tomorrow's range and open-relative stretches as calibrated quantiles."""

    def fit(self, X, T, cal_frac=0.15):
        n_cal = max(int(len(X) * cal_frac), 100)
        X_tr, T_tr = X.iloc[:-n_cal], T.iloc[:-n_cal]
        X_cal, T_cal = X.iloc[-n_cal:], T.iloc[-n_cal:]

        # Linear backbones, one per target, fit on the whole window:
        # 3 parameters on thousands of rows, so reusing the calibration
        # slice here causes no meaningful optimism in the later steps.
        self.har = {target: LinearRegression().fit(_log(X[HAR_COLS]),
                                                   _log(T[target]))
                    for target in TARGETS}

        self.models = {}
        for target in TARGETS:
            resid = _log(T_tr[target]).to_numpy() - self._base(X_tr, target)
            for q in QUANTILES[target]:
                self.models[(target, q)] = _quantile_model(q).fit(X_tr, resid)

        # Mean of log range, for R^2 evaluation in log space
        self.log_mean_model = _mean_model().fit(
            X, _log(T["range_next"]).to_numpy() - self._base(X, "range_next"))

        self.lam, self.lam_mean = self._crossfit_lambda(X, T)

        # Conformal deltas (log space) from the held-out calibration slice
        raw = self._raw_predict(X_cal)
        self.delta = {}
        y = _log(T_cal["range_next"]).to_numpy()
        miss = np.maximum(raw[("range_next", 0.10)] - y,
                          y - raw[("range_next", 0.90)])
        self.delta["range_next"] = np.quantile(miss, COVERAGE)
        for target in ("up_next", "down_next"):
            miss = _log(T_cal[target]).to_numpy() - raw[(target, 0.80)]
            self.delta[target] = np.quantile(miss, 0.80)
        return self

    def _base(self, X, target):
        return self.har[target].predict(_log(X[HAR_COLS]))

    def _crossfit_lambda(self, X, T, n_splits=3):
        """Shrinkage weights for the tree corrections: how much of the
        predicted residual is real, judged on data the trees never saw.
        Least-squares fit of out-of-fold actual residuals on predicted
        residuals, pooled over an inner time-series cross-fit, clipped to
        [0, 1]. The backbone is refit inside each inner fold so the
        residuals are honestly out-of-sample for both stages."""
        pred = {t: [] for t in TARGETS}
        true = {t: [] for t in TARGETS}
        pred_mean, true_mean = [], []

        for tr, te in TimeSeriesSplit(n_splits=n_splits).split(X):
            X_in, X_out = X.iloc[tr], X.iloc[te]
            for target in TARGETS:
                har = LinearRegression().fit(_log(X_in[HAR_COLS]),
                                             _log(T[target].iloc[tr]))
                resid_in = (_log(T[target].iloc[tr]).to_numpy()
                            - har.predict(_log(X_in[HAR_COLS])))
                resid_out = (_log(T[target].iloc[te]).to_numpy()
                             - har.predict(_log(X_out[HAR_COLS])))
                model = _quantile_model(0.50).fit(X_in, resid_in)
                pred[target].append(model.predict(X_out))
                true[target].append(resid_out)
                if target == "range_next":
                    mean = _mean_model().fit(X_in, resid_in)
                    pred_mean.append(mean.predict(X_out))
                    true_mean.append(resid_out)

        def ls_weight(p, y):
            p, y = np.concatenate(p), np.concatenate(y)
            return float(np.clip(p @ y / max(p @ p, 1e-12), 0, 1))

        lam = {target: ls_weight(pred[target], true[target]) for target in TARGETS}
        return lam, ls_weight(pred_mean, true_mean)

    def _raw_predict(self, X):
        """Absolute log-space predictions: linear base + shrunk tree residual."""
        return {(target, q): self._base(X, target)
                + self.lam[target] * model.predict(X)
                for (target, q), model in self.models.items()}

    def predict(self, X):
        out = self._raw_predict(X)
        out[("range_next", 0.10)] -= self.delta["range_next"]
        out[("range_next", 0.90)] += self.delta["range_next"]
        for target in ("up_next", "down_next"):
            out[(target, 0.80)] += self.delta[target]

        # Back to raw space; then restore monotonicity (q10 <= q50 <= q90)
        # per row, since independently trained models can cross and a
        # negative conformal delta can too.
        out = {key: np.exp(v) for key, v in out.items()}
        for target in TARGETS:
            quantiles = QUANTILES[target]
            stack = np.sort(np.vstack([out[(target, q)] for q in quantiles]), axis=0)
            for i, q in enumerate(quantiles):
                out[(target, q)] = stack[i]

        out[("range_next", "log_mean")] = (self._base(X, "range_next")
                                           + self.lam_mean * self.log_mean_model.predict(X))
        return out
