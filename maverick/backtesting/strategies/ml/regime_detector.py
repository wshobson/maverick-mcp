"""Market regime detection (KMeans / GaussianMixture / threshold).

Split out of `regime_aware.py` (see the Task 6 report): the ported legacy
module put `MarketRegimeDetector` and `RegimeAwareStrategy` (now
`regime_aware.py`, imports `MarketRegimeDetector` from here) in one 899-line
file, over this repo's 500-line-per-module cap. `extract_regime_features`
moved to the standalone `regime_features.py` (it never referenced `self`);
this class now delegates to it.

One new seam, disclosed per the Task 6 determinism rule:
`MarketRegimeDetector` gained a trailing `random_state: int | None = None`
constructor parameter. The `GaussianMixture`/`KMeans` estimators already
hardcode `random_state=42` with no way to override it, so their default
behavior is unaffected either way. The one genuinely unseeded spot is the
zero-variance-feature noise injection in `fit_regimes`, which called the
*global* `np.random.normal` with no seam at all. When `random_state` is
`None` (the default), behavior is unchanged: `_initialize_model` still
hardcodes 42 for the estimator, and noise injection still draws from
`np.random.normal`. When a seed is supplied, both the estimator's
`random_state` and the noise-injection generator use it, so tests can pin a
different seed without mutating global numpy state.
"""

import logging

import numpy as np
from pandas import DataFrame
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .regime_features import (
    THRESHOLD_NAMES,
    TREND_THRESHOLD,
    extract_regime_features,
    mean_return_column,
    name_from_statistics,
)

logger = logging.getLogger(__name__)


class MarketRegimeDetector:
    """Detect market regimes using various statistical methods.

    Despite its name, `method="hmm"` does not implement a Hidden Markov Model
    -- there is no transition matrix or temporal state-sequence modeling
    anywhere in this class. It fits an `sklearn.mixture.GaussianMixture`
    (static clustering over a rolling window of regime features) and reuses
    the "hmm" label for backward compatibility with existing callers/tool
    schemas. `method="kmeans"` is genuine k-means clustering;
    `method="threshold"` is a zero-model rule-based classifier on trend slope
    and volatility (see `detect_regime_threshold`).

    The estimators list their clusters in an arbitrary order. `fit_regimes`
    numbers them by mean return, so 0 is always the weakest regime and the last
    number the strongest, and names them from the same statistics."""

    def __init__(
        self,
        method: str = "hmm",
        n_regimes: int = 3,
        lookback_period: int = 50,
        random_state: int | None = None,
    ):
        """Initialize regime detector.

        Args:
            method: Detection method. `'hmm'` -- misnomer kept for backward
                compatibility; actually fits `sklearn.mixture.GaussianMixture`,
                not a real Hidden Markov Model (see class docstring).
                `'kmeans'` -- genuine k-means clustering. `'threshold'` --
                rule-based trend/volatility classifier, no fitted model.
            n_regimes: Number of market regimes to detect
            lookback_period: Period for regime detection
            random_state: Optional seed. `None` (default) preserves legacy
                behavior: the estimator is seeded to 42 and zero-variance
                noise injection draws from the global `np.random` state.
        """
        # `requested_method` is what the caller asked for; `method` is the
        # effective method, which `fit_regimes` may drop to "threshold".
        self.requested_method = method
        self.method = method
        self.n_regimes = n_regimes
        self.lookback_period = lookback_period
        self.scaler = StandardScaler()
        self.random_state = random_state
        self._rng = (
            np.random.default_rng(random_state) if random_state is not None else None
        )

        # Raw cluster index for each regime number, weakest mean return first.
        self._cluster_order: list[int] = list(range(n_regimes))
        self.fallback_reason: str | None = None

        # Initialize detection model
        self.model = None
        self.is_fitted = False
        self.regime_names = self._threshold_names()
        self._initialize_model()

    @property
    def regime_count(self) -> int:
        """Number of regimes in use: the threshold rules know at most three."""
        return min(self.n_regimes, 3) if self.method == "threshold" else self.n_regimes

    def _threshold_names(self) -> dict[int, str]:
        if self.n_regimes == 2:
            return {0: THRESHOLD_NAMES[0], 1: "Sideways or Bull"}
        return dict(enumerate(THRESHOLD_NAMES))

    def _number_clusters(self) -> None:
        """Order and name the fitted clusters by mean return, then volatility."""
        centers = getattr(
            self.model, "means_" if self.method == "hmm" else "cluster_centers_"
        )
        column = mean_return_column(self.lookback_period)
        # Undo the scaling to read each cluster's average return and volatility.
        stats = self.scaler.inverse_transform(centers)[:, column : column + 2]
        self._cluster_order = sorted(
            range(self.n_regimes), key=lambda c: (stats[c][0], -stats[c][1])
        )
        self.regime_names = name_from_statistics(
            [(stats[c][0], stats[c][1]) for c in self._cluster_order]
        )

    def _initialize_model(self):
        """Initialize regime detection model with better configurations."""
        seed = self.random_state if self.random_state is not None else 42
        if self.method == "hmm":
            # Use GaussianMixture with more stable configuration
            self.model = GaussianMixture(
                n_components=self.n_regimes,
                covariance_type="diag",  # Use diagonal covariance for stability
                random_state=seed,
                max_iter=200,
                tol=1e-6,
                reg_covar=1e-6,  # Regularization for numerical stability
                init_params="kmeans",  # Better initialization
                warm_start=False,
            )
        elif self.method == "kmeans":
            self.model = KMeans(
                n_clusters=self.n_regimes,
                random_state=seed,
                n_init=10,
                max_iter=500,
                tol=1e-6,
                algorithm="lloyd",  # More stable algorithm
            )
        elif self.method == "threshold":
            # Threshold-based regime detection
            self.model = None
        else:
            raise ValueError(f"Unsupported regime detection method: {self.method}")

    def extract_regime_features(self, data: DataFrame) -> np.ndarray:
        """Extract robust features for regime detection.

        Delegates to the standalone `regime_features.extract_regime_features`
        (moved there because it never referenced `self`).

        Args:
            data: Price data

        Returns:
            Feature array with consistent dimensionality and stability
        """
        return extract_regime_features(data)

    def detect_regime_threshold(self, data: DataFrame) -> int:
        """Detect regime using threshold-based method.

        Args:
            data: Price data

        Returns:
            Regime label (0: bear/declining, 1: sideways, 2: bull/trending).
            With two regimes, 1 is everything that is not declining.
        """
        if len(data) < 20:
            return 1  # Default to sideways

        # Calculate trend and volatility measures
        returns = data["close"].pct_change()

        # Trend measure (20-day slope)
        x = np.arange(20)
        y = data["close"].iloc[-20:].values
        trend_slope = np.polyfit(x, y, 1)[0] / y[-1]  # Normalized slope

        # Volatility measure
        vol_20 = returns.rolling(20).std().iloc[-1] * np.sqrt(252)

        vol_threshold = 0.25  # 25% annual volatility threshold

        # Classify regime
        if trend_slope > TREND_THRESHOLD and vol_20 < vol_threshold:
            return min(2, self.n_regimes - 1)  # Bull/trending market
        elif trend_slope < -TREND_THRESHOLD and vol_20 > vol_threshold:
            return 0  # Bear/declining market
        else:
            return 1  # Sideways/uncertain market

    def _fall_back_to_threshold_method(self, reason: str) -> None:
        """Switch to the rule-based threshold method when no statistical model
        can be fitted. Every such branch in `fit_regimes` ends here, so
        `method`, `regime_names` and `fallback_reason` always describe what is
        really used, and nothing reaches an unfitted scaler or model. Only the
        effective `self.method` changes; `self.requested_method` is kept, so
        the next `fit_regimes` call retries it."""
        logger.warning(f"Falling back to threshold regime method: {reason}")
        self.method = "threshold"
        self.fallback_reason = reason
        self.regime_names = self._threshold_names()
        self.is_fitted = True

    def fit_regimes(self, data: DataFrame) -> None:
        """Fit regime detection model to historical data with enhanced robustness.

        Each call starts from `self.requested_method`, so a detector that fell
        back to "threshold" on an earlier, smaller fit retries its statistical
        method here.

        Args:
            data: Historical price data
        """
        self.method = self.requested_method
        self.fallback_reason = None
        if self.method == "threshold":
            self.is_fitted = True
            return

        try:
            # Need sufficient data for stable regime detection
            min_required_samples = max(50, self.n_regimes * 20)
            if len(data) < min_required_samples + self.lookback_period:
                self._fall_back_to_threshold_method(
                    f"the range has {len(data)} daily prices, and "
                    f"{self.n_regimes} regimes need at least "
                    f"{min_required_samples + self.lookback_period}"
                )
                return

            # Extract features for regime detection with temporal consistency
            feature_list = []
            feature_consistency_count = None

            # Use overlapping windows for more stable regime detection, closer
            # together when the history is short, so that there are enough of them
            step_size = min(
                max(1, self.lookback_period // 10),
                (len(data) - self.lookback_period) // min_required_samples,
            )

            for i in range(self.lookback_period, len(data), step_size):
                window_data = data.iloc[max(0, i - self.lookback_period) : i + 1]
                features = self.extract_regime_features(window_data)

                if len(features) > 0 and np.all(np.isfinite(features)):
                    # Check feature consistency
                    if feature_consistency_count is None:
                        feature_consistency_count = len(features)
                    elif len(features) != feature_consistency_count:
                        logger.warning(
                            f"Feature dimension mismatch: expected {feature_consistency_count}, got {len(features)}"
                        )
                        continue

                    feature_list.append(features)

            if len(feature_list) < min_required_samples:
                self._fall_back_to_threshold_method(
                    f"insufficient valid samples for regime fitting: "
                    f"{len(feature_list)} < {min_required_samples}"
                )
                return

            # Ensure we have valid feature_list before creating array
            if len(feature_list) == 0:
                self._fall_back_to_threshold_method(
                    "empty feature list after filtering, cannot create feature matrix"
                )
                return

            X = np.array(feature_list)

            # Additional data quality checks
            if X.size == 0:
                self._fall_back_to_threshold_method(
                    "empty feature matrix, cannot fit regime detector"
                )
                return
            elif np.any(np.isnan(X)) or np.any(np.isinf(X)):
                logger.warning("Found NaN or inf values in feature matrix, cleaning...")
                X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=-1.0)

            # Check for zero variance features
            feature_std = np.std(X, axis=0)
            zero_variance_features = np.where(feature_std < 1e-8)[0]
            if len(zero_variance_features) > 0:
                logger.debug(
                    f"Found {len(zero_variance_features)} zero-variance features"
                )
                # Add small noise to zero-variance features
                normal = self._rng.normal if self._rng is not None else np.random.normal
                for idx in zero_variance_features:
                    X[:, idx] += normal(0, 1e-6, X.shape[0])

            # Scale features with robust scaler
            X_scaled = self.scaler.fit_transform(X)

            # Fit model with better error handling
            try:
                assert self.model is not None  # set by _initialize_model
                if self.method == "hmm":
                    # For GaussianMixture, ensure numerical stability
                    self.model.fit(X_scaled)

                    # Validate fitted model
                    # (`weights_`/`converged_` are fit-time-only GaussianMixture
                    # attributes absent from the stub -- `getattr` sidesteps
                    # attribute resolution here without changing behavior)
                    weights = getattr(self.model, "weights_", None)  # noqa: B009
                    if weights is None or len(weights) != self.n_regimes:
                        raise ValueError("Model fitting failed - invalid weights")

                    # Check convergence
                    if not getattr(self.model, "converged_"):  # noqa: B009
                        logger.warning(
                            "GaussianMixture did not converge, but will proceed"
                        )

                elif self.method == "kmeans":
                    self.model.fit(X_scaled)

                    # Validate fitted model (`cluster_centers_` is likewise
                    # fit-time-only and absent from the KMeans stub)
                    centers = getattr(self.model, "cluster_centers_", None)  # noqa: B009
                    if centers is None or len(centers) != self.n_regimes:
                        raise ValueError(
                            "KMeans fitting failed - invalid cluster centers"
                        )

                self._number_clusters()
                self.is_fitted = True

                # Log fitting success with model diagnostics
                if self.method == "hmm":
                    avg_log_likelihood = self.model.score(X_scaled) / len(X_scaled)
                    logger.info(
                        f"Fitted {self.method} regime detector with {len(X)} samples, avg log-likelihood: {avg_log_likelihood:.4f}"
                    )
                else:
                    inertia = getattr(self.model, "inertia_", "N/A")  # noqa: B009
                    logger.info(
                        f"Fitted {self.method} regime detector with {len(X)} samples, inertia: {inertia}"
                    )

            except Exception as model_error:
                self._fall_back_to_threshold_method(
                    f"model fitting failed: {model_error}"
                )

        except Exception as e:
            self._fall_back_to_threshold_method(f"error fitting regime detector: {e}")

    def detect_current_regime(self, data: DataFrame) -> int:
        """Detect current market regime with enhanced error handling.

        Args:
            data: Recent price data

        Returns:
            Regime number, from 0 (weakest) up; `regime_names` names it.
        """
        if not self.is_fitted:
            logger.debug("Regime detector not fitted, using threshold method")
            return self.detect_regime_threshold(data)

        try:
            if self.method == "threshold":
                return self.detect_regime_threshold(data)

            # Extract features for current regime
            features = self.extract_regime_features(data)

            if len(features) == 0:
                logger.debug("No features extracted, falling back to threshold method")
                return self.detect_regime_threshold(data)

            # Check for non-finite features only if features array is not empty
            if features.size > 0 and np.any(~np.isfinite(features)):
                logger.debug("Non-finite features detected, cleaning and proceeding")
                features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0)

            # Validate feature consistency with training
            expected_features = (
                self.scaler.n_features_in_
                if hasattr(self.scaler, "n_features_in_")
                else None
            )
            if expected_features is not None and len(features) != expected_features:
                logger.warning(
                    f"Feature count mismatch in prediction: expected {expected_features}, got {len(features)}"
                )
                return self.detect_regime_threshold(data)

            # Scale features and predict regime
            try:
                assert self.model is not None  # method != "threshold" implies set
                X = self.scaler.transform([features])
                regime = self.model.predict(X)[0]

                # Validate regime prediction
                if regime < 0 or regime >= self.n_regimes:
                    logger.warning(
                        f"Invalid regime prediction: {regime}, using threshold method"
                    )
                    return self.detect_regime_threshold(data)

                return self._cluster_order.index(int(regime))

            except Exception as pred_error:
                logger.debug(
                    f"Prediction error: {pred_error}, falling back to threshold method"
                )
                return self.detect_regime_threshold(data)

        except Exception as e:
            logger.error(f"Error detecting current regime: {e}")
            return self.detect_regime_threshold(data)  # Always fallback to threshold

    def _one_hot_via_threshold_fallback(self, data: DataFrame) -> np.ndarray:
        """Deterministic, honestly-labeled fallback: a one-hot vector at
        whatever regime `detect_current_regime` actually resolves to (itself
        falling back to the rule-based threshold classifier when no fitted
        probabilistic model is usable). This reflects a real hard-classifier
        decision -- unlike a flat uniform array, which asserts nothing about
        how the regime was actually chosen and previously masked exactly
        this condition (see `fit_regimes`'s docstring note).

        `detect_regime_threshold` clamps its label into `[0, n_regimes)`, so
        the index is always valid."""
        probs = np.zeros(self.regime_count)
        probs[self.detect_current_regime(data)] = 1.0
        return probs

    def get_regime_probabilities(self, data: DataFrame) -> np.ndarray:
        """Get probabilities for each regime.

        Returns the fitted probabilistic model's actual `predict_proba`
        output when one is genuinely available; otherwise an honest one-hot
        vector reflecting the regime that was actually assigned (see
        `_one_hot_via_threshold_fallback`). Never returns a fabricated
        flat/uniform distribution disconnected from the real classification
        decision -- that previously happened whenever the statistical model
        wasn't genuinely fitted (see `fit_regimes`) and
        `self.scaler.transform(...)` raised `NotFittedError`, which this
        method's own `except` swallowed into `np.ones(n) / n`.

        Args:
            data: Recent price data

        Returns:
            Array of regime probabilities, summing to ~1.
        """
        if not self.is_fitted or self.method == "threshold":
            return self._one_hot_via_threshold_fallback(data)

        try:
            features = self.extract_regime_features(data)

            if len(features) == 0 or (features.size > 0 and np.any(np.isnan(features))):
                return self._one_hot_via_threshold_fallback(data)

            assert self.model is not None  # method != "threshold" implies set
            X = self.scaler.transform([features])

            if hasattr(self.model, "predict_proba"):
                # `predict_proba` only exists on GaussianMixture, not KMeans;
                # `getattr` sidesteps the union-member attribute check that
                # `hasattr` alone doesn't narrow, without changing behavior.
                predict_proba = getattr(self.model, "predict_proba")  # noqa: B009
                return predict_proba(X)[0][self._cluster_order]
            else:
                # For methods without probabilities, return one-hot encoding
                cluster = int(self.model.predict(X)[0])
                probs = np.zeros(self.n_regimes)
                probs[self._cluster_order.index(cluster)] = 1.0
                return probs

        except Exception as e:
            logger.error(f"Error getting regime probabilities: {e}")
            return self._one_hot_via_threshold_fallback(data)
