"""Throwaway: a plain MLP and a channel-graph model against the linear quadrant classifier.

Answers `.scratch/band-feature-models/issues/08-the-comparison-run.md` under the protocol,
candidates, settings and win rule of tickets 04 to 07. Not the build.

Run from the repo root:
    uv run --directory backend python ../prototypes/band-feature-models/compare.py check data/deap
    uv run --directory backend python ../prototypes/band-feature-models/compare.py run data/deap out.json

`check` prints training loss only, on one participant's 40 trials, to see that a candidate's
code learns. It scores nothing held out: any run that looks at held-out scores is a candidate.
`run` is the declared comparison.
"""

import json
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from torch import nn

from cortexdj.ml.band_features import differential_entropy, windows_of
from cortexdj.ml.dataset import load_deap_participant, load_participant_ratings
from cortexdj.ml.quadrant_classifier import AXES, QuadrantClassifier, Standardize
from cortexdj.ml.recipe import RECIPE
from cortexdj.training.folds import stratified_folds
from cortexdj.training.train import cross_validate

PARTICIPANTS = range(1, 33)
FOLD_SEEDS = range(10)
N_CHANNELS, N_BANDS = 32, 4
FIGURES = ("arousal", "valence", "mean")
MARGIN = 0.03
AXIS_TOLERANCE = 0.01
WORKERS = 8


class PlainMLP(nn.Module):
    """Ticket 05, candidate one: one hidden layer of 64, ReLU, dropout 0.5."""

    def __init__(self, n_features: int = N_CHANNELS * N_BANDS) -> None:
        super().__init__()
        self.standardize = Standardize(n_features)
        self.net = nn.Sequential(nn.Linear(n_features, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, len(AXES)))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(self.standardize(inputs))


class ChannelGraph(nn.Module):
    """Ticket 05, candidate two: LibEER's DGCNN as its code runs for 32 electrodes.

    Copied from `LibEER/models/DGCNN.py` (XJTU-EEG/LibEER, main): one Chebyshev graph layer
    of order 2 giving 128 values per channel, a learned adjacency with a learned bias, a
    biased ReLU, then 4096 -> 256 -> 2 with no nonlinearity between the two dense layers, and
    dropout of 0.5 after the graph layer, after flattening and after the first dense layer.
    The config file has 64 values per channel but the constructor overrides it to 128 when
    there are 32 electrodes, so 128 is what runs on DEAP. Our Standardize replaces its input
    normalization; features are channel-major, so a window reshapes to (32 channels, 4 bands).
    """

    def __init__(self, n_features: int = N_CHANNELS * N_BANDS, hidden: int = 128, dropout: float = 0.5) -> None:
        super().__init__()
        self.standardize = Standardize(n_features)
        self.graph_weight = nn.Parameter(torch.empty(2 * N_BANDS, hidden))
        self.graph_bias = nn.Parameter(torch.zeros(1, 1, hidden))
        self.adj = nn.Parameter(torch.empty(N_CHANNELS, N_CHANNELS))
        self.adj_bias = nn.Parameter(torch.empty(1))
        self.fc = nn.Linear(N_CHANNELS * hidden, 256)
        self.fc2 = nn.Linear(256, len(AXES))
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.graph_weight)
        nn.init.xavier_uniform_(self.adj)
        nn.init.trunc_normal_(self.adj_bias, mean=0, std=0.1)
        nn.init.xavier_normal_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
        nn.init.xavier_normal_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.standardize(inputs).reshape(-1, N_CHANNELS, N_BANDS)
        adj = torch.relu(self.adj + self.adj_bias)
        degree = 1 / torch.sqrt(adj.sum(dim=1) + 1e-5)
        laplacian = torch.eye(N_CHANNELS) - torch.diag(degree) @ adj @ torch.diag(degree)
        # Order 2: each channel's own values and its neighbours', interleaved per band as LibEER does.
        chebyshev = torch.stack((x, laplacian @ x), dim=-1).flatten(start_dim=2)
        x = torch.relu(self.graph_bias + self.dropout(chebyshev @ self.graph_weight))
        x = self.dropout(x.flatten(start_dim=1))
        return self.fc2(self.dropout(self.fc(x)))


def _fitted(model_class: type[nn.Module]):
    def make(inputs: torch.Tensor) -> nn.Module:
        model = model_class(inputs.shape[1])
        model.standardize.fit(inputs)
        return model

    return make


CANDIDATE_RECIPE = replace(RECIPE, weight_decay=1e-4)  # ticket 06; learning rate and epochs as the recipe has them
MODELS = {
    "linear": (QuadrantClassifier.fitted_to, RECIPE),
    "mlp": (_fitted(PlainMLP), CANDIDATE_RECIPE),
    "graph": (_fitted(ChannelGraph), CANDIDATE_RECIPE),
}


def load_features(data_dir: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    participants = []
    for participant_id in PARTICIPANTS:
        eeg, eeg_labels = load_deap_participant(data_dir / f"s{participant_id:02d}.dat")
        ratings = load_participant_ratings(participant_id, data_dir, eeg_labels=eeg_labels)
        high = np.column_stack([ratings.arousal, ratings.valence]) >= RECIPE.label_threshold
        participants.append((differential_entropy(windows_of(eeg, RECIPE), RECIPE), high))
    return participants


def check(data_dir: Path) -> None:
    """Training loss only, participant 1, all 40 trials, the fit's own optimizer and settings."""
    features, high = load_features(data_dir)[0]
    inputs = torch.as_tensor(features, dtype=torch.float32).flatten(0, 1)
    targets = torch.as_tensor(high).repeat_interleave(features.shape[1], dim=0).float()
    positives = targets.sum(dim=0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(len(targets) - positives) / positives)
    for name, (make_model, recipe) in MODELS.items():
        torch.manual_seed(recipe.seed)
        model = make_model(inputs)
        optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.learning_rate, weight_decay=recipe.weight_decay)
        model.train()
        started, losses = time.perf_counter(), []
        for _ in range(recipe.epochs):
            optimizer.zero_grad()
            loss = loss_fn(model(inputs), targets)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        n_weights = sum(p.numel() for p in model.parameters())
        print(
            f"{name:7} {n_weights:>9,} weights  {time.perf_counter() - started:5.1f}s  training loss at epoch "
            + "  ".join(f"{epoch}: {losses[epoch]:.3f}" for epoch in (0, 10, 50, 100, 200, 299))
        )


_FEATURES: list[tuple[np.ndarray, np.ndarray]] = []


def _load_cache(cache: str) -> None:
    torch.set_num_threads(1)
    with np.load(cache) as saved:
        _FEATURES.extend((saved[f"features{i}"], saved[f"high{i}"]) for i in range(len(PARTICIPANTS)))


def _one_run(job: tuple[str, int]) -> tuple[str, int, list[list[float]], list[float], float]:
    """One model on one fold seed: per-participant figures and each participant's share of extreme scores."""
    name, fold_seed = job
    make_model, recipe = MODELS[name]
    started = time.perf_counter()
    scores, extreme = [], []
    for features, high in _FEATURES:
        fold_of_trial = stratified_folds(high[:, 0] * 2 + high[:, 1], recipe.n_folds, fold_seed)
        models, metrics = cross_validate(
            features, high, fold_of_trial, make_model=make_model, to_input=lambda as_is: as_is, recipe=recipe
        )
        scores.append([metrics.arousal, metrics.valence, metrics.mean])
        inputs = torch.as_tensor(features, dtype=torch.float32)
        with torch.no_grad():
            held_out = torch.cat(
                [torch.sigmoid(model(inputs[fold_of_trial == fold].flatten(0, 1))) for fold, model in enumerate(models)]
            )
        extreme.append(float(((held_out < 0.1) | (held_out > 0.9)).float().mean()))
    return name, fold_seed, scores, extreme, time.perf_counter() - started


def run(data_dir: Path, out_path: Path) -> None:
    started = time.perf_counter()
    participants = load_features(data_dir)
    with tempfile.TemporaryDirectory() as tmp:
        cache = str(Path(tmp) / "features.npz")
        np.savez(
            cache,
            **{f"features{i}": features for i, (features, _) in enumerate(participants)},
            **{f"high{i}": high for i, (_, high) in enumerate(participants)},
        )
        jobs = [(name, seed) for name in MODELS for seed in FOLD_SEEDS]
        results: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {name: {} for name in MODELS}
        seconds: dict[str, list[float]] = {name: [] for name in MODELS}
        with ProcessPoolExecutor(WORKERS, initializer=_load_cache, initargs=(cache,)) as pool:
            for name, seed, scores, extreme, took in pool.map(_one_run, jobs):
                results[name][seed] = (np.array(scores), np.array(extreme))
                seconds[name].append(took)
                print(f"{name:7} fold seed {seed}: " + _three(np.mean(scores, axis=0)) + f"  ({took:.0f}s)", flush=True)
    print(f"total: {time.perf_counter() - started:.0f}s\n")

    # A participant's score for a model is the average of its 10 runs (ticket 04).
    score = {name: np.mean([results[name][seed][0] for seed in FOLD_SEEDS], axis=0) for name in MODELS}  # (32, 3)
    extreme = {name: float(np.mean([results[name][seed][1] for seed in FOLD_SEEDS])) for name in MODELS}
    report: dict[str, object] = {"figures": FIGURES, "fold_seeds": list(FOLD_SEEDS), "models": {}}

    print(f"{'model':8}" + "".join(f"{figure:>9}" for figure in FIGURES) + "   sd across participants      extreme scores")
    for name in MODELS:
        print(
            f"{name:8}" + _three(score[name].mean(axis=0)) + "   " + _three(score[name].std(axis=0)) + f"   {extreme[name]:.1%}"
        )
        report["models"][name] = {  # type: ignore[index]
            "figure": score[name].mean(axis=0).tolist(),
            "sd_across_participants": score[name].std(axis=0).tolist(),
            "share_of_held_out_scores_below_0.1_or_above_0.9": extreme[name],
            "per_participant": score[name].tolist(),
            "per_seed_figure": {seed: results[name][seed][0].mean(axis=0).tolist() for seed in FOLD_SEEDS},
            "seconds_per_run_median": float(np.median(seconds[name])),
        }

    # Nested over participants: each participant takes the score of the model that did best,
    # on the single number, over the other 31.
    names = list(MODELS)
    single = np.stack([score[name][:, 2] for name in names])  # (models, participants)
    others_mean = (single.sum(axis=1, keepdims=True) - single) / (single.shape[1] - 1)
    picked = others_mean.argmax(axis=0)  # (participants,)
    nested = np.array([score[names[m]][p] for p, m in enumerate(picked)])  # (32, 3)
    picks = {name: int((picked == i).sum()) for i, name in enumerate(names)}
    print(f"\nnested over participants: " + _three(nested.mean(axis=0)) + f"   picked: {picks}")
    report["nested"] = {"figure": nested.mean(axis=0).tolist(), "picked": picks}

    def against(candidate: np.ndarray, reference: np.ndarray, label: str, n_tests: int) -> dict[str, object]:
        difference = candidate - reference  # (32, 3)
        gain = difference.mean(axis=0)
        low, high_ = stats.t.interval(0.95, len(difference) - 1, loc=gain[2], scale=stats.sem(difference[:, 2]))
        p = float(stats.wilcoxon(difference[:, 2], alternative="greater").pvalue)
        print(
            f"\n{label}\n  gain: " + _three(gain) + f"\n  95% interval on the mean gain: {low:+.4f} to {high_:+.4f}"
            f"\n  sd of the per-participant differences: {difference[:, 2].std(ddof=1):.4f}"
            f"\n  participants better / worse on the mean: {(difference[:, 2] > 0).sum()} / {(difference[:, 2] < 0).sum()}"
            f"\n  Wilcoxon one-sided p: {p:.4f} (times {n_tests} for Holm's first step: {min(1.0, p * n_tests):.4f})"
        )
        return {
            "gain": gain.tolist(),
            "interval_95_on_mean_gain": [float(low), float(high_)],
            "sd_of_differences": float(difference[:, 2].std(ddof=1)),
            "n_better": int((difference[:, 2] > 0).sum()),
            "n_worse": int((difference[:, 2] < 0).sum()),
            "wilcoxon_one_sided_p": p,
            "per_participant_difference": difference.tolist(),
            "interval_wholly_above_margin": bool(low > MARGIN),
            "interval_wholly_below_margin": bool(high_ < MARGIN),
            "an_axis_falls_more_than_tolerance": bool((gain[:2] < -AXIS_TOLERANCE).any()),
        }

    report["against_linear"] = {
        "mlp": against(score["mlp"], score["linear"], "mlp against linear", 2),
        "graph": against(score["graph"], score["linear"], "graph against linear", 2),
        "nested": against(nested, score["linear"], "nested figure against linear", 1),
    }
    report["graph_against_mlp"] = against(score["graph"], score["mlp"], "graph against mlp", 1)

    out_path.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {out_path}")


def _three(values: np.ndarray) -> str:
    return "".join(f"{value:9.4f}" for value in values)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(Path(sys.argv[2]))
    else:
        run(Path(sys.argv[2]), Path(sys.argv[3]).resolve())
