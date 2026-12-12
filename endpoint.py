"""Synthetic voice-endpoint decision experiment. No audio, no production metrics."""
from dataclasses import dataclass
import argparse
import json
import math
import random

FEATURES = ("silence_ms", "transcript_stable", "slope_db", "unfinished_cue")
GROUPS = {"train": ("pause", "finished"), "validation": ("pause", "finished"),
          "test": ("hesitation", "short_answer", "noisy_hold", "noisy_end")}
SEEDS = {"train": 71, "validation": 72, "test": 73}

@dataclass(frozen=True)
class Row:
    group: str
    x: tuple[float, ...]
    end: int

def sample(split):
    """Independent seeded rows; test has four scenario families unseen in training."""
    rng = random.Random(SEEDS[split])
    # family -> label and centers: silence, transcript stability, energy slope
    params = {
        "pause": (0, 540, .47, -.4), "finished": (1, 590, .86, -5),
        "hesitation": (0, 690, .56, -.9), "short_answer": (1, 380, .87, -4.8),
        "noisy_hold": (0, 530, .69, -1.4), "noisy_end": (1, 560, .69, -3.7),
    }
    rows = []
    for family in GROUPS[split]:
        y, silence, stable, slope = params[family]
        for _ in range(240 if split == "train" else 100):
            x = (max(40, rng.gauss(silence, 170)),
                 min(1, max(0, rng.gauss(stable, .17))),
                 rng.gauss(slope, 2.5),
                 float(rng.random() < (.68 if y == 0 else .15)))
            rows.append(Row(family, x, y))
    rng.shuffle(rows)
    return rows

def sigmoid(x):
    return 1.0 / (1 + math.exp(-max(-60.0, min(60.0, x))))

@dataclass(frozen=True)
class Model:
    center: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float

    def probability(self, x):
        return sigmoid(self.bias + sum(w * (v - c) / s
                     for v, c, s, w in zip(x, self.center, self.scale, self.weights)))

def train(rows):
    if len({r.end for r in rows}) != 2:
        raise ValueError("training requires both classes")
    n = len(rows)
    columns = list(zip(*(r.x for r in rows)))
    center = tuple(sum(col) / n for col in columns)
    scale = tuple(math.sqrt(sum((v - c)**2 for v in col) / n) or 1
                  for col, c in zip(columns, center))
    examples = [(tuple((v - c) / s for v, c, s in zip(r.x, center, scale)), r.end)
                for r in rows]
    weights = [0.0] * len(center)
    bias = 0.0
    for _ in range(220):
        gradient = [0.0] * len(center)
        intercept = 0
        for x, label in examples:
            error = sigmoid(bias + sum(w * v for w, v in zip(weights, x))) - label
            intercept += error
            for j, value in enumerate(x):
                gradient[j] += error * value
        for j, g in enumerate(gradient):
            weights[j] -= .24 * (g / n + .02 * weights[j])
        bias -= .24 * intercept / n
    return Model(center, scale, tuple(weights), bias)

def metrics(rows, scores, threshold, *, interrupt_cost=4):
    if len(rows) != len(scores) or not rows:
        raise ValueError("one score per non-empty row")
    if not math.isfinite(interrupt_cost) or interrupt_cost <= 0:
        raise ValueError("interrupt cost must be positive and finite")
    tp = fp = tn = fn = 0
    for r, score in zip(rows, scores):
        pred = score >= threshold
        tp += int(pred and r.end)
        fp += int(pred and not r.end)
        tn += int(not pred and not r.end)
        fn += int(not pred and r.end)
    return {"n": len(rows), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "interrupt_rate": round(fp / (fp + tn), 4) if fp + tn else None,
            "false_hold_rate": round(fn / (fn + tp), 4) if fn + tp else None,
            "cost_per_decision": round((interrupt_cost * fp + fn) / len(rows), 4)}

def tune(rows, scores, grid, cost):
    """Validation only. Ties prefer the higher threshold (lower interruption risk)."""
    def rank(t):
        m = metrics(rows, scores, t, interrupt_cost=cost)
        return (cost * m["fp"] + m["fn"], -t)
    return min(grid, key=rank)

def run(cost=4):
    training, validation, test = (sample(x) for x in ("train", "validation", "test"))
    model = train(training)
    methods = {
        "fixed_600ms": (lambda r: r.x[0], (600,)),
        "silence_baseline": (lambda r: r.x[0], (*range(100, 1351, 25), math.inf)),
        "logistic_model": (lambda r: model.probability(r.x), (*(i / 100 for i in range(5, 100)), math.inf)),
    }
    results = {}
    for name, (score, grid) in methods.items():
        threshold = tune(validation, [score(r) for r in validation], grid, cost)
        def assess(rows):
            return metrics(rows, [score(r) for r in rows], threshold, interrupt_cost=cost)
        results[name] = {
            "threshold": threshold if math.isfinite(threshold) else "always_hold",
            "validation": assess(validation),
            "test": assess(test),
            "test_by_scenario": {g: assess([r for r in test if r.group == g])
                                 for g in GROUPS["test"]},
        }
    return {"synthetic_only": True, "seed_by_split": SEEDS, "features": FEATURES,
            "interruption_cost": cost, "false_hold_cost": 1, "results": results}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interruption-cost", type=float, default=4)
    args = parser.parse_args()
    if not math.isfinite(args.interruption_cost) or args.interruption_cost <= 0:
        parser.error("--interruption-cost must be positive and finite")
    print(json.dumps(run(args.interruption_cost), indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
