from pathlib import Path
from collections import defaultdict
import csv

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from src import ib_naming_model
from src.tools import H


# Set the path to the WCS naming data, not the foci data.
source = Path(r"G:\Rovereto\semantics\term.txt")
output_dir = source.parent / "lang_3_individual_results"
output_dir.mkdir(exist_ok=True)

target_language = "3"
model = ib_naming_model.load_model()

# Store data as: data[language][speaker][chip] = term.
data = defaultdict(lambda: defaultdict(dict))

with source.open("r", encoding="utf-8-sig") as f:
    for line_no, line in enumerate(f, start=1):
        fields = line.split()
        if not fields:
            continue

        if len(fields) != 4:
            raise ValueError(
                f"Line {line_no} should have 4 fields, got {len(fields)}: {line!r}"
            )

        lang, speaker, chip, term = fields
        chip = int(chip) - 1  # Convert chip numbers from 1..330 to 0..329.

        if lang != target_language:
            continue

        if not 0 <= chip < 330:
            raise ValueError(f"Invalid chip number on line {line_no}: {chip + 1}")

        if chip in data[lang][speaker]:
            raise ValueError(
                f"Duplicate record for language {lang}, speaker {speaker}, "
                f"chip {chip + 1}"
            )

        data[lang][speaker][chip] = term


if target_language not in data:
    raise ValueError(f"Language {target_language} was not found in term.txt")


# Check that each speaker has a naming response for all 330 chips.
for speaker, chip_terms in data[target_language].items():
    missing_chips = sorted(set(range(330)) - set(chip_terms))
    if missing_chips:
        raise ValueError(
            f"Speaker {speaker} is missing {len(missing_chips)} chips. "
            "Check how missing responses should be handled before fitting."
        )


# Fit each speaker's observed naming system separately.
speaker_results = []

for speaker in sorted(data[target_language], key=int):
    chip_terms = data[target_language][speaker]
    vocab = sorted(set(chip_terms.values()))
    term_to_col = {term: col for col, term in enumerate(vocab)}

    # Each row is a chip; each column is a term.
    # Individual WCS naming responses are represented as one-hot rows.
    pW_M = np.zeros((330, len(vocab)), dtype=float)

    for chip, term in chip_terms.items():
        pW_M[chip, term_to_col[term]] = 1.0

    epsilon, gnid, beta, qW_M_fit = model.fit(pW_M)

    speaker_results.append({
        "speaker": speaker,
        "vocab": vocab,
        "pW_M": pW_M,
        "epsilon": float(epsilon),
        "gnid": float(gnid),
        "beta": float(beta),
        "complexity": float(model.complexity(pW_M)),
        "accuracy": float(model.accuracy(pW_M)),
    })


# Save each speaker's metrics.
metrics_path = output_dir / "lang_3_individual_metrics.csv"

with metrics_path.open("w", newline="", encoding="utf-8-sig") as f:
    fieldnames = [
        "language",
        "speaker",
        "n_terms",
        "epsilon",
        "gNID",
        "fitted_beta",
        "complexity",
        "accuracy",
    ]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    for result in speaker_results:
        writer.writerow({
            "language": target_language,
            "speaker": result["speaker"],
            "n_terms": len(result["vocab"]),
            "epsilon": result["epsilon"],
            "gNID": result["gnid"],
            "fitted_beta": result["beta"],
            "complexity": result["complexity"],
            "accuracy": result["accuracy"],
        })


# Plot all individual observed systems on the IB curve.
curve = model.IB_curve

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(curve[0], curve[1], label="IB curve", color="black")
plt.plot(2.1691184482094226, 1.853011103541185, "ro", markersize=5)

for result in speaker_results:
    x = result["complexity"]
    y = result["accuracy"]

    ax.scatter(x, y, s=35, alpha=0.8, color="lightblue")


ax.set_xlabel("Complexity, $I(M;W)$")
ax.set_ylabel("Accuracy, $I(W;U)$")
ax.set_xlim([0, H(model.pM)])
ax.set_ylim([0, model.I_MU + 0.1])
ax.set_title("Individual observed systems: WCS language 3")
ax.legend()
fig.tight_layout()
fig.savefig(output_dir / "lang_3_individual_points_on_curve.png", dpi=180)
plt.show()


# Save one observed mode map per speaker in a multi-page PDF.
pdf_path = output_dir / "lang_3_individual_observed_mode_maps.pdf"

with PdfPages(pdf_path) as pdf:
    for result in speaker_results:
        fig = plt.figure(figsize=(6.4, 2.5))
        model.mode_map(result["pW_M"])
        plt.title(
            f"Observed system: language {target_language}, "
            f"speaker {result['speaker']}"
        )
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


print(f"Speakers analyzed: {len(speaker_results)}")
print(f"Metrics saved to: {metrics_path}")
print(f"Curve plot saved to: {output_dir / 'lang_3_individual_points_on_curve.png'}")
print(f"Mode maps saved to: {pdf_path}")