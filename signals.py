"""Select signals using weekly cross-sectional Rank IC."""

import numpy as np
import pandas as pd

from common import ALPHA_COLUMNS, normalize_panel


def weekly_ic(panel):
    def correlations(group):
        ranks = group[list(ALPHA_COLUMNS)].rank()
        return ranks.corrwith(group.forward_return.rank())

    return panel.groupby("signal_date").apply(correlations, include_groups=False)


def weighted_mean(ic, weights):
    w = weights.loc[ic.index]
    return ic.mul(w, axis=0).sum() / ic.notna().mul(w, axis=0).sum()


def select_signals(weekly, probabilities, windows, method, output):
    panel = normalize_panel(weekly)
    dates = panel[["signal_date", "next_execution_date"]].drop_duplicates()
    ends = dates.set_index("signal_date", verify_integrity=True).next_execution_date
    ic = weekly_ic(panel)
    count = method["factors_per_state"]
    cap = method["maximum_abs_training_ic_correlation"]
    selections, results = [], []
    for window in windows.itertuples():
        wid = window.window_id
        prob = probabilities[probabilities.window_id == wid].set_index("date")
        # Keep each return label inside its own estimation segment.
        def block(start, end):
            x = ic.loc[start:end]
            return x.loc[ends.loc[x.index] <= end]

        train = block(window.train_start, window.train_end)
        valid = block(window.valid_start, window.valid_end)
        test = ic.loc[window.test_start:window.test_end]
        corr = train.corr(method="spearman").abs()
        for label in ("low_risk", "high_risk", "pooled"):
            pooled = label == "pooled"
            strategy = "Global" if pooled else "State"
            weights = pd.Series(1., index=prob.index) if pooled else prob["probability__" + label]
            left = weighted_mean(train, weights)
            right = weighted_mean(valid, weights)
            score = (left.abs() + right.abs()) / 2
            candidates = score[left * right > 0].sort_values(ascending=False, kind="stable")
            picks = []
            for feature in candidates.index:
                if corr.loc[feature, picks].gt(cap).any():
                    continue
                picks.append(feature)
                selections.append(dict(
                    window_id=wid, factor_set=strategy, state_label=label,
                    rank=len(picks), feature=feature, orientation=np.sign(left[feature]),
                    training_ic=left[feature], validation_ic=right[feature],
                    selection_score=score[feature],
                ))
                if len(picks) == count:
                    break
            if len(picks) != count:
                raise ValueError(f"{wid}: too few eligible signals for {label}")

            # Test IC is evaluated only after the signal set is fixed.
            states = prob.loc[test.index, "state_label"]
            active = test if pooled else test.loc[states == label]
            values = active[picks].mul(np.sign(left[picks])).mean(axis=1)
            results.append(pd.DataFrame(dict(
                window_id=wid, signal_date=values.index, strategy=strategy,
                state_label=states.loc[values.index], rank_ic=values,
            )))

    selected = pd.DataFrame(selections)
    selected.to_csv(output / "selected_signals.csv", index=False)
    weekly_results = pd.concat(results, ignore_index=True).sort_values(["strategy", "signal_date"])
    weekly_results.to_csv(output / "weekly_rank_ic.csv", index=False)
    return selected
