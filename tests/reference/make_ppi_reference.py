"""Make the reference values for the prevalence tests with ppi_py, the reference code of the PPI
and PPI++ papers (MIT license).

reliacode does not depend on ppi_py, so this script is run by hand, outside the project, and its
output is kept in ``tests/fixtures/ppi_reference.json``:

    uv run --no-project --python 3.12 --with ppi-python==0.2.3 \\
        python tests/reference/make_ppi_reference.py

It invents fixed data sets (seeded, so the same data every time): a model's codes for a category
(1 or 0) on a population of N units, and gold labels on the first n of them, as reliacode's
gold units are part of the population. One data set has labels of 0.5, as two gold coders who
differ give, and one has a model whose codes run against the gold labels. For each it records,
for the simple design:

- ppi_py's point estimate and 95% interval for a mean, with lambda 0, 0.5 and 1 given
  (``ppi_mean_pointestimate`` and ``ppi_mean_ci``);
- the same with lambda tuned (``lam=None``), and the tuned lambda itself, from ppi_py's
  ``_calc_lam_glm`` called with the arguments ``ppi_mean_ci`` gives it, clipped and not.

The tests check reliacode against these values to within 1e-9, and say where reliacode computes
differently (it divides variances by the number of values minus one).
"""

import json
import platform
import random
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ppi_py import ppi_mean_ci, ppi_mean_pointestimate
from ppi_py.ppi import _calc_lam_glm

SEED = 20261213
CONFIDENCE = 0.95
OUTPUT = Path(__file__).parent.parent / "fixtures" / "ppi_reference.json"

#: name, population N, gold n, prevalence, chance the model gives the category when the gold
#: label is 1, chance it gives it when the label is 0, share of gold units whose coders differ.
DESIGNS = [
    ("good model", 2000, 150, 0.30, 0.90, 0.05, 0.0),
    ("biased model", 1500, 120, 0.20, 0.70, 0.15, 0.0),
    ("rare category", 3000, 200, 0.06, 0.80, 0.03, 0.0),
    ("common category", 800, 100, 0.70, 0.95, 0.40, 0.0),
    ("coders who differ", 1200, 160, 0.35, 0.85, 0.10, 0.25),
    ("model against the labels", 600, 80, 0.40, 0.20, 0.60, 0.0),
]


def invented(rng: random.Random, design: tuple) -> tuple[list[float], list[int]]:
    _, population, gold, prevalence, given_one, given_zero, differ = design
    truth = [1 if rng.random() < prevalence else 0 for _ in range(population)]
    model = [1 if rng.random() < (given_one if label else given_zero) else 0 for label in truth]
    labels = [0.5 if rng.random() < differ else float(label) for label in truth[:gold]]
    return labels, model


def tuned_lambda(y: np.ndarray, yhat: np.ndarray, yhat_unlabeled: np.ndarray, clip: bool) -> float:
    """The lambda ppi_mean_ci tunes, from the arguments it gives _calc_lam_glm."""
    estimate = ppi_mean_pointestimate(y, yhat, yhat_unlabeled, lam=1)
    return float(
        _calc_lam_glm(
            y.reshape(-1, 1) - estimate,
            yhat.reshape(-1, 1) - estimate,
            yhat_unlabeled.reshape(-1, 1) - estimate,
            np.eye(1),
            coord=None,
            clip=clip,
            optim_mode="overall",
        )
    )


def figures(y: np.ndarray, yhat: np.ndarray, yhat_unlabeled: np.ndarray, lam: float | None):
    estimate = ppi_mean_pointestimate(y, yhat, yhat_unlabeled, lam=lam)
    low, high = ppi_mean_ci(y, yhat, yhat_unlabeled, alpha=1 - CONFIDENCE, lam=lam)
    return {
        "estimate": float(np.asarray(estimate).item()),
        "low": float(np.asarray(low).item()),
        "high": float(np.asarray(high).item()),
    }


def main() -> None:
    rng = random.Random(SEED)
    sets = []
    for design in DESIGNS:
        labels, model = invented(rng, design)
        gold = len(labels)
        y = np.array(labels, dtype=float)
        yhat_unlabeled = np.array(model, dtype=float)
        yhat = yhat_unlabeled[:gold]
        given = {str(lam): figures(y, yhat, yhat_unlabeled, lam) for lam in (0.0, 0.5, 1.0)}
        tuned = figures(y, yhat, yhat_unlabeled, None)
        tuned["lambda"] = tuned_lambda(y, yhat, yhat_unlabeled, clip=True)
        tuned["lambda_unclipped"] = tuned_lambda(y, yhat, yhat_unlabeled, clip=False)
        sets.append(
            {
                "name": design[0],
                "labels": labels,
                "model": "".join(str(code) for code in model),
                "given": given,
                "tuned": tuned,
            }
        )
    reference = {
        "made_with": {
            "python": platform.python_version(),
            "ppi-python": version("ppi-python"),
            "numpy": version("numpy"),
        },
        "seed": SEED,
        "confidence": CONFIDENCE,
        "sets": sets,
    }
    OUTPUT.write_text(json.dumps(reference, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {len(sets)} data sets to {OUTPUT.name}.")


if __name__ == "__main__":
    main()
