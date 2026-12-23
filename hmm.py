"""Two-state Gaussian HMM estimation with recursive filtered probabilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler

from common import normalize_panel, read_table, require_columns


def _filtered_probabilities(model: GaussianHMM, values: np.ndarray) -> np.ndarray:
    """Run the forward filter; no future observation enters a probability."""

    emission = model._compute_log_likelihood(values)  # hmmlearn emission density
    prior = model.startprob_
    output = np.empty_like(emission)
    for row, density in enumerate(emission):
        log_p = density + np.log(np.maximum(prior, 1e-300))
        output[row] = np.exp(log_p - logsumexp(log_p))
        prior = output[row] @ model.transmat_
    return output


def _fit_best_model(
    train_values: np.ndarray,
    *,
    states: int,
    covariance_type: str,
    initializations: int,
    seed_start: int,
    max_iterations: int,
) -> tuple[GaussianHMM, int, pd.DataFrame]:
    """Choose the fixed-seed initialization with highest training likelihood."""

    models: list[tuple[float, int, GaussianHMM]] = []
    audit: list[dict] = []
    for offset in range(int(initializations)):
        seed = int(seed_start) + offset
        model = GaussianHMM(
            n_components=int(states),
            covariance_type=str(covariance_type),
            n_iter=int(max_iterations),
            random_state=seed,
            min_covar=1e-4,
        )
        try:
            model.fit(train_values)
            likelihood = float(model.score(train_values))
            converged = bool(model.monitor_.converged)
            finite = bool(np.isfinite(likelihood))
        except (ValueError, np.linalg.LinAlgError):
            likelihood, converged, finite = -np.inf, False, False
        audit.append(
            {
                "seed": seed,
                "converged": converged,
                "train_log_likelihood": likelihood if finite else np.nan,
            }
        )
        if converged and finite:
            models.append((likelihood, seed, model))
    if not models:
        raise RuntimeError("No converged finite HMM initialization was found")
    _, selected_seed, selected_model = max(models, key=lambda item: item[0])
    seed_audit = pd.DataFrame(audit)
    seed_audit["selected"] = seed_audit["seed"].eq(selected_seed)
    return selected_model, selected_seed, seed_audit


def estimate_regimes(
    observations_path: str | Path,
    windows: pd.DataFrame,
    method: dict,
    output_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate one training-only HMM for every rolling window."""

    observations = normalize_panel(read_table(observations_path)).sort_values("date")
    features = list(method["features"])
    label_column = method["state_label_column"]
    require_columns(observations, ("date", label_column, *features), "market_observations")
    if int(method["states"]) != 2:
        raise ValueError("The public implementation supports the paper's two-state HMM")

    probability_frames: list[pd.DataFrame] = []
    profile_rows: list[dict] = []
    seed_frames: list[pd.DataFrame] = []
    output = Path(output_dir)

    for window in windows.itertuples(index=False):
        sample = observations.loc[
            observations["date"].between(window.train_start, window.test_end)
        ].copy()
        if sample.date.duplicated().any() or not np.isfinite(sample[features]).all().all():
            raise ValueError("Provide one complete observation per trading day")
        train_mask = sample["date"].between(window.train_start, window.train_end)
        if train_mask.sum() < 20:
            raise RuntimeError(f"{window.window_id}: too few HMM training observations")

        scaler = StandardScaler().fit(sample.loc[train_mask, features])
        all_values = scaler.transform(sample[features])
        train_values = all_values[train_mask.to_numpy()]
        model, selected_seed, seed_audit = _fit_best_model(
            train_values,
            states=int(method["states"]),
            covariance_type=str(method.get("covariance_type", "full")),
            initializations=int(method["initializations"]),
            seed_start=int(method["seed_start"]),
            max_iterations=int(method.get("max_iterations", 500)),
        )
        probabilities = _filtered_probabilities(model, all_values)

        # Viterbi labels are used only to name states in the training sample.
        path = model.predict(train_values)
        risk = sample.loc[train_mask, label_column].to_numpy()
        if len(np.unique(path)) != 2:
            raise ValueError("Both states must occur in the training path")
        state_means = [risk[path == state].mean() for state in (0, 1)]
        high = int(np.argmax(state_means))
        label_by_state = {1 - high: "low_risk", high: "high_risk"}
        frame = sample[["date"]].copy()
        for state_id, label in label_by_state.items():
            frame[f"probability__{label}"] = probabilities[:, state_id]
            profile_rows.append(
                {
                    "window_id": str(window.window_id),
                    "state_id": state_id,
                    "state_label": label,
                    "training_mean_downside_volatility": state_means[state_id],
                    "selected_seed": selected_seed,
                }
            )
        frame["state_label"] = np.where(
            frame["probability__high_risk"] > 0.5, "high_risk", "low_risk"
        )
        frame["segment"] = np.select(
            [
                frame["date"].between(window.train_start, window.train_end),
                frame["date"].between(window.valid_start, window.valid_end),
                frame["date"].between(window.test_start, window.test_end),
            ],
            ["train", "valid", "test"],
            default="unused",
        )
        frame.insert(0, "window_id", str(window.window_id))
        probability_frames.append(frame.loc[frame["segment"].ne("unused")])
        seed_audit.insert(0, "window_id", str(window.window_id))
        seed_frames.append(seed_audit)

    probabilities = pd.concat(probability_frames, ignore_index=True)
    profiles = pd.DataFrame(profile_rows)
    probabilities.to_parquet(output / "hmm_probabilities.parquet", index=False)
    profiles.to_csv(output / "hmm_states.csv", index=False)
    pd.concat(seed_frames, ignore_index=True).to_csv(
        output / "hmm_initializations.csv", index=False
    )
    return probabilities, profiles
