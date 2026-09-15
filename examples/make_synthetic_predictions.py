"""Generate fictional predictions for a smoke test; never manuscript results."""

import argparse
import csv
from pathlib import Path

import numpy as np

METHODS = (
    "whole_tumor_radiomics_svm", "population_habitat_radiomics_rf",
    "whole_tumor_densenet121", "population_habitat_densenet121_syncaug",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(314159)
    y = np.tile([0, 0, 1, 0, 1], 16)
    p = 1 / (1 + np.exp(-(rng.normal(size=(len(y), 4)) + y[:, None] * 0.8 - 0.6)))
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case_id", "label", *METHODS])
        for i in range(len(y)):
            writer.writerow([f"SYNTHETIC_{i + 1:04d}", int(y[i]), *p[i]])
    print("Fictitious example created; not clinical data or reported study performance.")


if __name__ == "__main__":
    main()
