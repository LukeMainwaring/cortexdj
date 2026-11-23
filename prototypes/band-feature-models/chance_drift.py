"""Throwaway: how far the linear quadrant classifier's headline moves under other fold and init seeds.

Answers `.scratch/band-feature-models/issues/01-how-much-the-headline-moves-by-chance.md`. Not the build.

Run from the repo root:
    uv run --directory backend python ../prototypes/band-feature-models/chance_drift.py data/deap out.json

`train_participant` drives the folds and the init from one `recipe.seed`, so this repeats its few
lines to give each its own seed: the folds come from `stratified_folds(..., fold_seed)` and the
init from the recipe passed to `cross_validate`, whose only use of `recipe.seed` is in the fit.
Band features are computed once per participant and reused by every rerun.
"""

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from cortexdj.ml.band_features import differential_entropy, windows_of
from cortexdj.ml.dataset import load_deap_participant, load_participant_ratings
from cortexdj.ml.quadrant_classifier import QuadrantClassifier
from cortexdj.ml.recipe import RECIPE
from cortexdj.training.train import cross_validate

PARTICIPANTS = range(1, 33)
N_RERUNS = 10
FIGURES = ("arousal", "valence", "mean")

# (fold seed, init seed) pairs. (0, 0) is the reference run and is in every condition's table.
CONDITIONS = {
    "fold seed only": [(seed, 0) for seed in range(1, N_RERUNS + 1)],
    "init seed only": [(0, seed) for seed in range(1, N_RERUNS + 1)],
    "both": [(seed, seed) for seed in range(1, N_RERUNS + 1)],
}


def main(data_dir: Path, out_path: Path) -> None:
    torch.set_num_threads(1)
    started = time.perf_counter()
    participants = []
    for participant_id in PARTICIPANTS:
        eeg, eeg_labels = load_deap_participant(data_dir / f"s{participant_id:02d}.dat")
        ratings = load_participant_ratings(participant_id, data_dir, eeg_labels=eeg_labels)
        high = np.column_stack([ratings.arousal, ratings.valence]) >= RECIPE.label_threshold
        participants.append((differential_entropy(windows_of(eeg, RECIPE), RECIPE), high))
    print(f"features: {time.perf_counter() - started:.0f}s", flush=True)

    def run(fold_seed: int, init_seed: int) -> np.ndarray:
        """One full run: ``(32 participants, 3 figures)``."""
        scores = []
        for features, high in participants:
            fold_of_trial = _folds(high, fold_seed)
            _, metrics = cross_validate(
                features,
                high,
                fold_of_trial,
                make_model=QuadrantClassifier.fitted_to,
                to_input=lambda already_features: already_features,
                recipe=replace(RECIPE, seed=init_seed),
            )
            scores.append([metrics.arousal, metrics.valence, metrics.mean])
        return np.array(scores)

    seed_pairs = sorted({(0, 0), *(pair for pairs in CONDITIONS.values() for pair in pairs)})
    runs = {}
    for pair in seed_pairs:
        runs[pair] = run(*pair)
        print(f"fold {pair[0]:2d} init {pair[1]:2d}: " + _three(runs[pair].mean(axis=0)), flush=True)
    print(f"total: {time.perf_counter() - started:.0f}s\n")

    reference = runs[(0, 0)]
    print("reference (fold 0, init 0): " + _three(reference.mean(axis=0)))
    print("  spread across participants: " + _three(reference.std(axis=0)))

    summary = {}
    for name, pairs in CONDITIONS.items():
        stack = np.stack([runs[pair] for pair in pairs])  # (reruns, participants, figures)
        headline = stack.mean(axis=1)  # (reruns, figures)
        per_participant_sd = stack.std(axis=0)  # (participants, figures)
        per_participant_range = stack.max(axis=0) - stack.min(axis=0)
        # How far one participant's figure moves between two reruns: what a paired difference
        # between two models has to stand out against.
        shift = stack - reference
        summary[name] = {
            "headline_min": headline.min(axis=0).tolist(),
            "headline_max": headline.max(axis=0).tolist(),
            "headline_mean": headline.mean(axis=0).tolist(),
            "headline_sd": headline.std(axis=0, ddof=1).tolist(),
            "headline_max_abs_shift_from_reference": np.abs(headline - reference.mean(axis=0)).max(axis=0).tolist(),
            "participant_sd_median": np.median(per_participant_sd, axis=0).tolist(),
            "participant_sd_max": per_participant_sd.max(axis=0).tolist(),
            "participant_range_median": np.median(per_participant_range, axis=0).tolist(),
            "participant_range_max": per_participant_range.max(axis=0).tolist(),
            "sd_across_participants_of_shift_from_reference_median_over_reruns": np.median(
                shift.std(axis=1, ddof=1), axis=0
            ).tolist(),
        }
        print(f"\n{name} ({len(pairs)} reruns)   " + "   ".join(f"{figure:>7}" for figure in FIGURES))
        for label, key in (
            ("headline min", "headline_min"),
            ("headline max", "headline_max"),
            ("headline mean", "headline_mean"),
            ("headline sd", "headline_sd"),
            ("max |shift| from reference", "headline_max_abs_shift_from_reference"),
            ("participant sd, median", "participant_sd_median"),
            ("participant sd, max", "participant_sd_max"),
            ("participant range, median", "participant_range_median"),
            ("participant range, max", "participant_range_max"),
            ("sd over participants of shift", "sd_across_participants_of_shift_from_reference_median_over_reruns"),
        ):
            print(f"  {label:<30}" + _three(np.array(summary[name][key])))

    out_path.write_text(
        json.dumps(
            {
                "figures": FIGURES,
                "runs": [
                    {"fold_seed": fold, "init_seed": init, "per_participant": scores.tolist()}
                    for (fold, init), scores in runs.items()
                ],
                "summary": summary,
            },
            indent=1,
        )
    )
    print(f"\nwrote {out_path}")


def _folds(high: np.ndarray, fold_seed: int) -> np.ndarray:
    from cortexdj.training.folds import stratified_folds

    return stratified_folds(high[:, 0] * 2 + high[:, 1], RECIPE.n_folds, fold_seed)


def _three(values: np.ndarray) -> str:
    return "   ".join(f"{value:7.4f}" for value in values)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]).resolve())
