from pathlib import Path
from collections import defaultdict
from itertools import combinations
import csv

import matplotlib.pyplot as plt
import numpy as np
from src import ib_naming_model


# Set the path to the WCS term.txt file.
source = Path(r"G:\Rovereto\semantics\term.txt")
output_dir = source.parent / "bootstrap_results"
output_dir.mkdir(exist_ok=True)

# These are the 15 WCS languages excluded from the ZKRT analysis.
# IDs follow the WCS language numbering in lang.txt.
excluded_langs = {
    "7",   # Amuzgo
    "19",  # Camsa
    "20",  # Candoshi
    "25",  # Chayahuita
    "27",  # Chiquitano
    "31",  # Eastern Cree
    "38",  # Carib / Garifuna (Black Carib)
    "48",  # Ifugao
    "70",  # Micmac
    "78",  # Nahuatl
    "80",  # Papago / O'odham
    "88",  # Slave
    "91",  # Tacana
    "92",  # Central Tarahumara
    "93",  # Western Tarahumara
}

min_answers_per_chip = 5
expected_language_count = 95

# Use 200 for a quick pilot run and 1000 or more for the final run.
n_bootstrap = 1000
rng = np.random.default_rng(42)

# Load the IB model once and reuse it for all languages.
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

        if not 0 <= chip < 330:
            raise ValueError(f"Invalid chip number on line {line_no}: {chip + 1}")

        if chip in data[lang][speaker]:
            raise ValueError(
                f"Duplicate language-speaker-chip record: "
                f"{lang}, {speaker}, {chip + 1}"
            )

        data[lang][speaker][chip] = term


# Keep the ZKRT analysis sample, excluding the 15 languages listed above.
eligible_langs = []

for lang in sorted(data, key=int):
    if lang in excluded_langs:
        continue

    speakers = data[lang]
    has_five_responses_per_chip = all(
        sum(chip in answers for answers in speakers.values())
        >= min_answers_per_chip
        for chip in range(330)
    )

    if has_five_responses_per_chip:
        eligible_langs.append(lang)

print(f"Eligible languages: {len(eligible_langs)}")
print("Language IDs:", eligible_langs)

if len(eligible_langs) != expected_language_count:
    raise ValueError(
        f"Expected {expected_language_count} eligible languages, "
        f"but found {len(eligible_langs)}. Check the source file, "
        "language IDs, and chip-response filter."
    )


# Prepare a fixed vocabulary and a speaker-by-chip term-code matrix per language.
language_data = {}

for lang in eligible_langs:
    speakers = sorted(data[lang], key=int)
    vocab = sorted({
        term
        for answers in data[lang].values()
        for term in answers.values()
    })
    term_to_code = {term: code for code, term in enumerate(vocab)}

    # Missing responses are coded as -1.
    speaker_codes = np.full((len(speakers), 330), -1, dtype=int)

    for speaker_index, speaker in enumerate(speakers):
        for chip, term in data[lang][speaker].items():
            speaker_codes[speaker_index, chip] = term_to_code[term]

    language_data[lang] = {
        "speakers": speakers,
        "vocab": vocab,
        "speaker_codes": speaker_codes,
    }


def make_pW_M(speaker_codes, sampled_indices):
    """Build P(W|M): rows are chips and columns are terms."""
    n_terms = int(speaker_codes.max()) + 1
    sampled_codes = speaker_codes[sampled_indices]
    pW_M = np.zeros((330, n_terms), dtype=float)

    for chip in range(330):
        responses = sampled_codes[:, chip]
        responses = responses[responses >= 0]

        if len(responses) == 0:
            raise ValueError(
                f"Chip {chip + 1} has no responses in this bootstrap sample."
            )

        pW_M[chip] = np.bincount(
            responses,
            minlength=n_terms,
        ) / len(responses)

    return pW_M


summary_rows = []
replicate_rows = []
observed_epsilon = {}
bootstrap_epsilon = {}

for lang in eligible_langs:
    lang_info = language_data[lang]
    speakers = lang_info["speakers"]
    speaker_codes = lang_info["speaker_codes"]
    n_speakers = len(speakers)

    # Calculate epsilon from the original sample.
    original_indices = np.arange(n_speakers)
    pW_M_observed = make_pW_M(speaker_codes, original_indices)
    epsilon_observed = float(model.fit(pW_M_observed)[0])
    observed_epsilon[lang] = epsilon_observed

    # Resample speakers with replacement within this language.
    epsilon_boot = []

    for replicate in range(1, n_bootstrap + 1):
        # Retry only if a chip has no responses in the resampled sample.
        for attempt in range(100):
            sampled_indices = rng.integers(
                low=0,
                high=n_speakers,
                size=n_speakers,
            )
            try:
                pW_M_boot = make_pW_M(speaker_codes, sampled_indices)
                break
            except ValueError:
                if attempt == 99:
                    raise

        epsilon = float(model.fit(pW_M_boot)[0])
        epsilon_boot.append(epsilon)

        replicate_rows.append({
            "language": lang,
            "replicate": replicate,
            "epsilon": epsilon,
        })

    epsilon_boot = np.asarray(epsilon_boot)
    bootstrap_epsilon[lang] = epsilon_boot

    # Summarize the bootstrap distribution.
    percentile_low, percentile_high = np.percentile(
        epsilon_boot, [2.5, 97.5]
    )

    summary_rows.append({
        "language": lang,
        "n_speakers": n_speakers,
        "n_terms": len(lang_info["vocab"]),
        "epsilon_observed": epsilon_observed,
        "bootstrap_mean": float(np.mean(epsilon_boot)),
        "bootstrap_median": float(np.median(epsilon_boot)),
        "bootstrap_sd": float(np.std(epsilon_boot, ddof=1)),
        "bootstrap_ci_2.5": float(percentile_low),
        "bootstrap_ci_97.5": float(percentile_high),
        "bootstrap_mean_minus_observed":
            float(np.mean(epsilon_boot) - epsilon_observed),
        "observed_inside_bootstrap_interval":
            bool(percentile_low <= epsilon_observed <= percentile_high),
    })

    print(
        f"Language {lang}: observed epsilon={epsilon_observed:.4f}; "
        f"bootstrap 95% interval=[{percentile_low:.4f}, "
        f"{percentile_high:.4f}]"
    )


# Save one summary row per language.
summary_path = output_dir / "epsilon_bootstrap_summary_95langs.csv"
with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
    writer.writeheader()
    writer.writerows(summary_rows)


# Save every bootstrap estimate for later plots and comparisons.
replicates_path = output_dir / "epsilon_bootstrap_replicates_95langs.csv"
with replicates_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["language", "replicate", "epsilon"],
    )
    writer.writeheader()
    writer.writerows(replicate_rows)


# Compare every pair of languages using bootstrap differences.
# These are nominal 95% intervals; they are not corrected for 4,465 comparisons.
pairwise_rows = []

for lang_a, lang_b in combinations(eligible_langs, 2):
    observed_difference = observed_epsilon[lang_a] - observed_epsilon[lang_b]

    bootstrap_difference = (
        bootstrap_epsilon[lang_a] - bootstrap_epsilon[lang_b]
    )

    # The basic bootstrap interval adjusts for the estimated bootstrap shift.
    bootstrap_error = bootstrap_difference - observed_difference
    error_low, error_high = np.percentile(
        bootstrap_error, [2.5, 97.5]
    )

    ci_low = observed_difference - error_high
    ci_high = observed_difference - error_low

    pairwise_rows.append({
        "language_a": lang_a,
        "language_b": lang_b,
        "observed_epsilon_difference_a_minus_b": observed_difference,
        "bootstrap_ci_2.5": float(ci_low),
        "bootstrap_ci_97.5": float(ci_high),
        "nominal_ci_excludes_zero": bool(ci_low > 0 or ci_high < 0),
    })

pairwise_path = output_dir / "epsilon_pairwise_differences_95langs.csv"
with pairwise_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=pairwise_rows[0].keys())
    writer.writeheader()
    writer.writerows(pairwise_rows)


# Plot observed epsilon against bootstrap median, with percentile intervals.
obs = np.array([observed_epsilon[lang] for lang in eligible_langs])
boot_median = np.array([
    np.median(bootstrap_epsilon[lang])
    for lang in eligible_langs
])
ci_low = np.array([
    np.percentile(bootstrap_epsilon[lang], 2.5)
    for lang in eligible_langs
])
ci_high = np.array([
    np.percentile(bootstrap_epsilon[lang], 97.5)
    for lang in eligible_langs
])
boot_shift = boot_median - obs

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(12, 5),
    constrained_layout=True,
)

# Show each language as a point with its bootstrap percentile interval.
inside = (obs >= ci_low) & (obs <= ci_high)
for flag, color, label in [
    (True, "tab:blue", "Observed value inside interval"),
    (False, "tab:orange", "Observed value outside interval"),
]:
    mask = inside == flag
    ax1.errorbar(
        obs[mask],
        boot_median[mask],
        yerr=[
            boot_median[mask] - ci_low[mask],
            ci_high[mask] - boot_median[mask],
        ],
        fmt="o",
        markersize=4,
        capsize=2,
        alpha=0.75,
        color=color,
        label=label,
    )

plot_min = min(float(obs.min()), float(ci_low.min()))
plot_max = max(float(obs.max()), float(ci_high.max()))
ax1.plot(
    [plot_min, plot_max],
    [plot_min, plot_max],
    linestyle="--",
    color="black",
    linewidth=1,
    label="Equal observed and bootstrap median",
)
ax1.set_xlabel("Observed epsilon")
ax1.set_ylabel("Bootstrap median epsilon (bars: 95% interval)")
ax1.set_title("Observed values and speaker-bootstrap intervals")
ax1.legend(fontsize=8)
ax1.grid(alpha=0.2)

# Show the bootstrap shift relative to the original estimate.
ax2.hist(boot_shift, bins=16, color="tab:blue", alpha=0.8)
ax2.axvline(0, color="black", linestyle="--", linewidth=1)
ax2.axvline(
    float(np.mean(boot_shift)),
    color="tab:orange",
    linewidth=1.5,
    label=f"Mean shift = {np.mean(boot_shift):.3f}",
)
ax2.set_xlabel("Bootstrap median epsilon minus observed epsilon")
ax2.set_ylabel("Number of languages")
ax2.set_title("Bootstrap shift across languages")
ax2.legend()
ax2.grid(axis="y", alpha=0.2)

fig_path = output_dir / "epsilon_bootstrap_diagnostic_95langs.png"
fig.savefig(fig_path, dpi=180, bbox_inches="tight")
plt.close(fig)

print(f"Summary saved to: {summary_path}")
print(f"Bootstrap replicates saved to: {replicates_path}")
print(f"Pairwise comparisons saved to: {pairwise_path}")
print(f"Diagnostic figure saved to: {fig_path}")