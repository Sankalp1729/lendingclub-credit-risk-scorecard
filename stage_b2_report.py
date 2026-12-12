"""Render a calibration chart from checksummed Stage B2 aggregates."""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

from fetch_data import checksum

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402


def calibration_plot(source, output, brier):
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    occupied = [row for row in rows if int(row["loans"])]
    frequent = [row for row in occupied if int(row["loans"]) >= 10]
    sparse = [row for row in occupied if int(row["loans"]) < 10]
    counts = [int(row["loans"]) for row in rows]
    left = [float(row["pd_lower"]) for row in rows]
    width = [float(row["pd_upper"]) - float(row["pd_lower"]) for row in rows]
    figure, (curve, histogram) = plt.subplots(1, 2, figsize=(11, 5.3),
                                               gridspec_kw={"width_ratios": [1.05, .95]})
    figure.subplots_adjust(left=.095, right=.97, top=.76, bottom=.18, wspace=.31)
    figure.text(.095, .94, "LendingClub probability calibration", fontsize=20, weight="bold", color="#172c42")
    figure.text(.095, .875, "Retrospective funded-loan holdout  ·  September–December 2011", fontsize=10, color="#456078")
    figure.text(.095, .065, "Frozen fuzzy-parceling scorecard  ·  Equal-width probability bins  ·  Charge-off is the default proxy",
                fontsize=8.5, color="#456078")
    for axis in (curve, histogram):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dde6ee", linewidth=.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#b6c4cf")
        axis.tick_params(colors="#355067")
    curve.plot([0, 1], [0, 1], linestyle="--", linewidth=1.15, color="#6b7989", label="Perfect calibration")
    curve.plot([float(row["mean_predicted_pd"]) for row in frequent],
               [float(row["observed_default_rate"]) for row in frequent],
               marker="o", markersize=5, linewidth=1.5, color="#007b79", label="Bins with at least 10 loans")
    if sparse:
        curve.scatter([float(row["mean_predicted_pd"]) for row in sparse],
                      [float(row["observed_default_rate"]) for row in sparse],
                      facecolors="white", edgecolors="#007b79", s=29, zorder=3, label="Bins with fewer than 10 loans")
        for row in sparse:
            x, y = float(row["mean_predicted_pd"]), float(row["observed_default_rate"])
            curve.annotate(f"n={row['loans']}", (x, y), xytext=(6, -12 if y > .95 else 6),
                           textcoords="offset points", fontsize=8, color="#355067")
    curve.set(xlim=(0, 1), ylim=(-.015, 1.02), xlabel="Mean predicted default probability", ylabel="Observed charge-off rate")
    curve.set_title("Reliability", loc="left", fontweight="bold", color="#172c42")
    curve.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    curve.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    curve.legend(loc="upper left", frameon=False, fontsize=8)
    histogram.bar(left, counts, width=width, align="edge", color="#8ab9c0", edgecolor="white", linewidth=1.2)
    histogram.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    histogram.set(xlim=(0, 1), xlabel="Predicted default probability bins", ylabel="Loans")
    histogram.set_title("Loan count by predicted risk", loc="left", fontweight="bold", color="#172c42")
    histogram.text(.98, .96, f"Mean PD {brier['mean_predicted_pd']:.2%}\nObserved {brier['observed_default_rate']:.2%}",
                   transform=histogram.transAxes, ha="right", va="top", color="#355067", fontsize=9)
    with output.open("xb") as image:
        figure.savefig(image, format="png", dpi=180, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    receipt = json.loads((args.run / "run.json").read_bytes())
    for name, expected in receipt["evidence_sha256"].items():
        if checksum(args.run / name) != expected:
            raise ValueError(f"Evaluation evidence changed: {name}")
    metrics = json.loads((args.run / "metrics.json").read_bytes())
    args.output.mkdir(parents=True, exist_ok=False)
    outputs = {"metrics.json": "summary.json"}
    for name in ("calibration-reliability.csv", "coefficients.csv", "feature-psi.csv", "information-value.csv",
                 "loss-policy-sweep.csv", "monthly-stability.csv", "monotonic-woe.csv"):
        outputs[name] = name
    for source, target in outputs.items():
        with (args.output / target).open("xb") as artifact:
            artifact.write((args.run / source).read_bytes())
    chart = args.output / "calibration.png"
    calibration_plot(args.run / "calibration-reliability.csv", chart, metrics["calibration"])
    report = {"command": [Path(sys.executable).name, *sys.orig_argv[1:]], "python": sys.version,
              "packages": {"matplotlib": matplotlib.__version__}, "fit_git_commit": receipt["git_commit"],
              "evaluation_receipt_sha256": checksum(args.run / "run.json"),
              "generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "report_file_sha256": {p.name: checksum(p) for p in sorted(args.output.iterdir())}}
    with (args.output / "report-run.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
