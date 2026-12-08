"""Speaker bootstrap for the 95-language fixed-model epsilon/beta results.

This conditions on the released IB model and its precomputed source/curve.
It does not rerun the paper's five-fold LI-source cross-validation.
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# (1) Connect to the released ZKRT model and locate the input files.
ROOT = Path(r"G:\Rovereto\semantics")
ZKRT = ROOT / "clone" / "ib-color-naming"
MODEL_FILE = ROOT / "clone" / "models" / "IB_color_naming_model" / "model.pkl"
TERM_FILE = ROOT / "term.txt"
RESULT_FILE = ROOT / "step1" / "zkrt_eps_beta.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "bootstrap_results"
sys.path.insert(0, str(ZKRT))
from src import ib_naming_model  # noqa: E402


# (2) Set the analysis options.
N_CHIPS = 330
N_LANGUAGES = 95
N_BOOTSTRAP = 200
RANDOM_SEED = 42


# (3) Read the 95-language sample and prepare speaker-by-chip responses.
def load_language_data():
    point = pd.read_csv(RESULT_FILE, dtype={"lang": str})
    selected = point.loc[point.in_colleague_95 & point.passes_rule].copy()
    selected["lang"] = selected.lang.astype(str)
    if len(selected) != N_LANGUAGES:
        raise ValueError(f"Expected {N_LANGUAGES} languages, found {len(selected)}")

    terms = pd.read_csv(
        TERM_FILE,
        sep="\t",
        header=None,
        names=["lang", "speaker", "chip", "term"],
        dtype={"lang": str, "speaker": str, "term": str},
        keep_default_na=False,
    )
    terms = terms.loc[(terms.lang.isin(selected.lang)) & (terms.term != "*")].copy()
    if terms.duplicated(["lang", "speaker", "chip"]).any():
        raise ValueError("Duplicate language-speaker-chip records found")

    languages = {}
    for lang in selected.lang:
        answers = terms.loc[terms.lang == lang]
        speakers = sorted(answers.speaker.unique(), key=int)
        vocab = sorted(answers.term.unique())
        term_code = {term: i for i, term in enumerate(vocab)}
        speaker_codes = np.full((len(speakers), N_CHIPS), -1, dtype=int)
        speaker_index = {speaker: i for i, speaker in enumerate(speakers)}

        for speaker, chip, term in answers[["speaker", "chip", "term"]].itertuples(index=False):
            speaker_codes[speaker_index[speaker], int(chip) - 1] = term_code[term]

        languages[lang] = {
            "speakers": speakers,
            "vocab": vocab,
            "codes": speaker_codes,
            "point": selected.loc[selected.lang == lang].iloc[0],
        }
    return selected, languages


def make_pW_M(speaker_codes, sampled_indices, n_terms):
    """Build the empirical P(word | chip) table from sampled speakers."""
    sampled = speaker_codes[sampled_indices]
    pW_M = np.zeros((N_CHIPS, n_terms), dtype=float)

    for chip in range(N_CHIPS):
        responses = sampled[:, chip]
        responses = responses[responses >= 0]
        if len(responses) == 0:
            raise ValueError(f"Chip {chip + 1} has no responses in this sample")
        pW_M[chip] = np.bincount(responses, minlength=n_terms) / len(responses)

    return pW_M


# (4) Recompute the observed estimates, then bootstrap respondents within language.
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected, languages = load_language_data()
    model = ib_naming_model.load_model(filename=str(MODEL_FILE))
    language_ids = selected.lang.tolist()
    observed_epsilon = np.zeros(N_LANGUAGES)
    observed_beta = np.zeros(N_LANGUAGES)

    for i, lang in enumerate(language_ids):
        data = languages[lang]
        original_indices = np.arange(len(data["speakers"]))
        pW_M = make_pW_M(data["codes"], original_indices, len(data["vocab"]))
        epsilon, _, beta, _ = model.fit(pW_M)
        observed_epsilon[i] = epsilon
        observed_beta[i] = beta

        # Check that this model reproduces the supplied point-estimate CSV.
        if not np.isclose(epsilon, data["point"].eps, atol=1e-8):
            raise ValueError(
                f"Model/data mismatch for language {lang}: "
                f"CSV epsilon={data['point'].eps:.10f}, recomputed={epsilon:.10f}"
            )
        if not np.isclose(beta, data["point"].beta, atol=1e-8):
            raise ValueError(
                f"Model/data mismatch for language {lang}: "
                f"CSV beta={data['point'].beta:.10f}, recomputed={beta:.10f}"
            )

    rng = np.random.default_rng(RANDOM_SEED)
    boot_epsilon = np.zeros((N_BOOTSTRAP, N_LANGUAGES))
    boot_beta = np.zeros((N_BOOTSTRAP, N_LANGUAGES))

    for replicate in range(N_BOOTSTRAP):
        for i, lang in enumerate(language_ids):
            data = languages[lang]
            n_speakers = len(data["speakers"])

            # Retry only if resampling leaves a chip without any valid response.
            for attempt in range(100):
                sampled_indices = rng.integers(0, n_speakers, size=n_speakers)
                try:
                    pW_M = make_pW_M(
                        data["codes"], sampled_indices, len(data["vocab"])
                    )
                    break
                except ValueError:
                    if attempt == 99:
                        raise

            epsilon, _, beta, _ = model.fit(pW_M)
            boot_epsilon[replicate, i] = epsilon
            boot_beta[replicate, i] = beta

        if (replicate + 1) % 25 == 0:
            print(f"Bootstrap {replicate + 1}/{N_BOOTSTRAP} complete")


# (5) Save language-level uncertainty and pairwise epsilon comparisons.
    summary_rows = []
    for i, lang in enumerate(language_ids):
        eps = boot_epsilon[:, i]
        beta = boot_beta[:, i]
        eps_low, eps_high = np.percentile(eps, [2.5, 97.5])
        beta_low, beta_high = np.percentile(beta, [2.5, 97.5])
        summary_rows.append({
            "lang": lang,
            "n_speakers": len(languages[lang]["speakers"]),
            "epsilon_observed": observed_epsilon[i],
            "epsilon_bootstrap_mean": eps.mean(),
            "epsilon_bootstrap_se": eps.std(ddof=1),
            "epsilon_ci_2.5": eps_low,
            "epsilon_ci_97.5": eps_high,
            "beta_observed": observed_beta[i],
            "beta_bootstrap_mean": beta.mean(),
            "beta_bootstrap_se": beta.std(ddof=1),
            "beta_ci_2.5": beta_low,
            "beta_ci_97.5": beta_high,
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT_DIR / "epsilon_beta_bootstrap_summary.csv", index=False)

    replicate_rows = []
    for replicate in range(N_BOOTSTRAP):
        for i, lang in enumerate(language_ids):
            replicate_rows.append({
                "lang": lang,
                "replicate": replicate + 1,
                "epsilon": boot_epsilon[replicate, i],
                "beta": boot_beta[replicate, i],
            })
    pd.DataFrame(replicate_rows).to_csv(
        OUTPUT_DIR / "epsilon_beta_bootstrap_replicates.csv", index=False
    )

    pairwise_rows = []
    for i, j in combinations(range(N_LANGUAGES), 2):
        difference = observed_epsilon[i] - observed_epsilon[j]
        boot_difference = boot_epsilon[:, i] - boot_epsilon[:, j]
        error = boot_difference - difference
        error_low, error_high = np.percentile(error, [2.5, 97.5])
        ci_low, ci_high = difference - error_high, difference - error_low
        pairwise_rows.append({
            "lang_a": language_ids[i],
            "lang_b": language_ids[j],
            "epsilon_difference_a_minus_b": difference,
            "ci_2.5": ci_low,
            "ci_97.5": ci_high,
            "nominal_ci_excludes_zero": bool(ci_low > 0 or ci_high < 0),
        })
    pairwise = pd.DataFrame(pairwise_rows)
    pairwise.to_csv(OUTPUT_DIR / "epsilon_pairwise_bootstrap.csv", index=False)

    language_se = summary.epsilon_bootstrap_se.to_numpy()
    language_beta_se = summary.beta_bootstrap_se.to_numpy()
    observed_sd = float(np.std(observed_epsilon, ddof=1))
    adjusted_sd = float(np.sqrt(max(0, observed_sd**2 - np.mean(language_se**2))))
    epsilon_mean_boot = boot_epsilon.mean(axis=1)
    beta_mean_boot = boot_beta.mean(axis=1)
    overall = pd.DataFrame([{
        "languages": N_LANGUAGES,
        "bootstrap_replicates": N_BOOTSTRAP,
        "seed": RANDOM_SEED,
        "epsilon_mean": float(np.mean(observed_epsilon)),
        "epsilon_sd_across_languages": observed_sd,
        "epsilon_mean_bootstrap_ci_2.5": float(np.percentile(epsilon_mean_boot, 2.5)),
        "epsilon_mean_bootstrap_ci_97.5": float(np.percentile(epsilon_mean_boot, 97.5)),
        "mean_within_language_epsilon_se": float(language_se.mean()),
        "noise_adjusted_between_language_sd": adjusted_sd,
        "adjusted_between_sd_over_mean_within_se":
            adjusted_sd / float(language_se.mean()),
        "beta_mean": float(np.mean(observed_beta)),
        "beta_sd_across_languages": float(np.std(observed_beta, ddof=1)),
        "beta_mean_bootstrap_ci_2.5": float(np.percentile(beta_mean_boot, 2.5)),
        "beta_mean_bootstrap_ci_97.5": float(np.percentile(beta_mean_boot, 97.5)),
        "mean_within_language_beta_se": float(language_beta_se.mean()),
        "pairwise_nominal_intervals_excluding_zero":
            int(pairwise.nominal_ci_excludes_zero.sum()),
        "pairwise_comparisons": len(pairwise),
        "scope": "95 WCS languages; * excluded; fixed released IB model/source",
        "pairwise_intervals": "nominal 95%; not corrected for multiple comparisons",
    }])
    overall.to_csv(OUTPUT_DIR / "bootstrap_overall_summary.csv", index=False)

    # (6) Plot each observed epsilon beside its bootstrap percentile range.
    plot_data = summary.sort_values("epsilon_observed").reset_index(drop=True)
    y = np.arange(len(plot_data))
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.hlines(
        y,
        plot_data["epsilon_ci_2.5"],
        plot_data["epsilon_ci_97.5"],
        color="steelblue",
        linewidth=1.5,
        label="Bootstrap 2.5th–97.5th percentiles",
    )
    ax.scatter(
        plot_data.epsilon_observed,
        y,
        color="darkorange",
        s=20,
        zorder=3,
        label="Observed epsilon",
    )
    ax.set_yticks(y, plot_data.lang, fontsize=7)
    ax.set_xlabel("Epsilon")
    ax.set_ylabel("WCS language ID (ordered by observed epsilon)")
    ax.set_title(
        "Language-level epsilon and speaker-bootstrap range\n"
        "Fixed released IB model; 200 resamples"
    )
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "epsilon_bootstrap_by_language.png", dpi=180)
    plt.close(fig)

    print(f"Saved bootstrap results and plot to: {OUTPUT_DIR}")
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
