"""95-WCS-language, five-fold ZKRT LI/IB Table 1 analysis.

This script follows the user's requested WCS-only scope. It estimates a
language-specific capacity-achieving prior from each training-language
encoder, averages those priors within each fold, recomputes the relevant IB
curve segment, and evaluates only that fold's held-out languages.

Example:
    python strict_table1_cv_2.py --bootstrap 200 --resume
    python strict_table1_cv_2.py --plot-only --star-mode exclude --output-tag exclude_stars_fine5_max1p2_1211

Inputs are the official WCS text archive and the supplied IB model pickle.
The pickle's pU_M and stored encoders are used only for the fixed perceptual
meaning model and as numerical initial values; fold-specific LI priors and
IB optima are recalculated from scratch for every fold/bootstrap replicate.
"""

from __future__ import annotations

import argparse
import gc
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "WCS-Data-20110316"
MODEL_PATH = ROOT / "data" / "IB_color_naming_model" / "IB_color_naming.pkl"
OUT = ROOT / "zkrt_strict_cv"
N_CHIPS = 330
EXCLUDED = {7, 19, 20, 25, 27, 31, 38, 48, 70, 78, 80, 88, 91, 92, 93}
MIN_RESPONSES_PER_CHIP = 5
FOLD_SEED = 20261205
BOOT_SEED = 20261206


def entropy(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    positive = x > 1e-16
    return float(-np.sum(x[positive] * np.log2(x[positive])))


def mutual_information(joint: np.ndarray) -> float:
    return entropy(joint.sum(axis=0)) + entropy(joint.sum(axis=1)) - entropy(joint)


def capacity_prior(channel: np.ndarray, initial: np.ndarray | None = None,
                   tol: float = 1e-7, max_iter: int = 20000) -> tuple[np.ndarray, int, float]:
    """Blahut-Arimoto capacity-achieving prior for q(word | chip)."""
    n_chips = channel.shape[0]
    p = np.full(n_chips, 1 / n_chips) if initial is None else np.asarray(initial, dtype=float).copy()
    p /= p.sum()
    log_q = np.zeros_like(channel)
    mask = channel > 0
    log_q[mask] = np.log(channel[mask])
    last_err = np.inf
    for iteration in range(1, max_iter + 1):
        q_word = p @ channel
        log_ratio = log_q - np.log(np.maximum(q_word, 1e-300))[None, :]
        divergence = np.sum(np.where(mask, channel * log_ratio, 0.0), axis=1)
        log_p_next = np.log(np.maximum(p, 1e-300)) + divergence
        log_p_next -= logsumexp(log_p_next)
        p_next = np.exp(log_p_next)
        last_err = float(np.max(np.abs(p_next - p)))
        p = p_next
        if last_err < tol:
            break
    return p, iteration, last_err


def make_language_counts(rows: pd.DataFrame, speakers: list[str] | None = None) -> dict:
    speakers = sorted(rows.speaker.unique(), key=int) if speakers is None else speakers
    terms = sorted(rows.term.unique())
    s_map = {value: i for i, value in enumerate(speakers)}
    w_map = {value: i for i, value in enumerate(terms)}
    array = np.zeros((len(speakers), N_CHIPS, len(terms)), dtype=np.uint8)
    si = rows.speaker.map(s_map).to_numpy()
    ci = rows.chip.to_numpy(dtype=int) - 1
    wi = rows.term.map(w_map).to_numpy()
    np.add.at(array, (si, ci, wi), 1)
    counts = array.sum(axis=0, dtype=np.int64)
    return {"array": array, "counts": counts, "speakers": speakers,
            "terms": terms}


def naming_channel(counts: np.ndarray, min_responses: int = MIN_RESPONSES_PER_CHIP) -> np.ndarray:
    denominators = counts.sum(axis=1, keepdims=True)
    if np.any(denominators < min_responses):
        bad = np.where(denominators[:, 0] < min_responses)[0] + 1
        raise ValueError(
            f"Chip response count below required minimum {min_responses}: {bad[:10].tolist()}"
        )
    return counts / denominators


def ib_fit(p_m: np.ndarray, beta: float, q_init: np.ndarray, p_u_m: np.ndarray,
           const_kl: np.ndarray, tol: float = 1e-5,
           max_iter: int = 5000) -> tuple[np.ndarray, int, float]:
    """Iterate the ZKRT IB self-consistency equations at one beta."""
    q_w_m = np.asarray(q_init, dtype=float).copy()
    final_err = np.inf
    for iteration in range(1, max_iter + 1):
        p_mw = q_w_m * p_m[:, None]
        p_w = p_mw.sum(axis=0)
        p_m_given_w = np.divide(
            p_mw.T, p_w[:, None], out=np.zeros_like(p_mw.T),
            where=p_w[:, None] > 1e-300,
        )
        m_hat = p_m_given_w @ p_u_m
        distortion = const_kl[:, None] - p_u_m @ np.log2(np.maximum(m_hat, 1e-300)).T
        logits = np.log(np.maximum(p_w, 1e-300))[None, :] - beta * distortion
        q_next = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        final_err = float(np.max(np.abs(q_next - q_w_m)))
        q_w_m = q_next
        if final_err < tol:
            break
    return q_w_m, iteration, final_err


def curve_at_prior(p_m: np.ndarray, betas: np.ndarray, seed_qs: list[np.ndarray],
                   p_u_m: np.ndarray, const_kl: np.ndarray,
                   tol: float, max_iter: int) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], int, float]:
    complexities = np.empty(len(betas))
    accuracies = np.empty(len(betas))
    solutions: list[np.ndarray] = []
    nonconverged = 0
    max_error = 0.0
    for j, beta in enumerate(betas):
        q, it, error = ib_fit(p_m, float(beta), seed_qs[j], p_u_m, const_kl,
                              tol=tol, max_iter=max_iter)
        if error >= tol:
            nonconverged += 1
        max_error = max(max_error, error)
        p_mw = q * p_m[:, None]
        complexities[j] = mutual_information(p_mw)
        accuracies[j] = mutual_information(p_mw.T @ p_u_m)
        solutions.append(q)
    return complexities, accuracies, solutions, nonconverged, max_error


def fit_language(counts: np.ndarray, p_m: np.ndarray, betas: np.ndarray,
                 curve_c: np.ndarray, curve_a: np.ndarray,
                 p_u_m: np.ndarray,
                 min_responses: int = MIN_RESPONSES_PER_CHIP) -> tuple[float, float, int]:
    q = naming_channel(counts, min_responses=min_responses)
    p_mw = q * p_m[:, None]
    complexity = mutual_information(p_mw)
    accuracy = mutual_information(p_mw.T @ p_u_m)
    delta_f = complexity - betas * accuracy - (curve_c - betas * curve_a)
    index = int(np.argmin(delta_f))
    return float(delta_f[index] / betas[index]), float(betas[index]), index


def build_inputs(star_mode: str) -> tuple[list[int], dict[int, dict], dict[int, str], int]:
    responses = pd.read_csv(
        DATA_DIR / "term.txt", sep="\t", header=None,
        names=["lang_id", "speaker", "chip", "term"], dtype=str,
        keep_default_na=False,
    )
    responses["lang_id"] = responses.lang_id.astype(int)
    responses["chip"] = responses.chip.astype(int)
    language_meta = pd.read_csv(DATA_DIR / "lang.txt", sep="\t", header=None,
                                dtype=str, keep_default_na=False)
    names = {i + 1: str(row.iloc[1]) for i, (_, row) in enumerate(language_meta.iterrows())}
    lang_ids = sorted(set(responses.lang_id.unique()) - EXCLUDED)
    responses = responses.loc[responses.lang_id.isin(lang_ids)].copy()
    if len(lang_ids) != 95:
        raise ValueError(f"Expected 95 WCS languages after exclusions; found {len(lang_ids)}")
    if responses.term.eq("").any():
        raise ValueError("Blank term fields were found; inspect WCS missing-response coding.")
    duplicate = responses.duplicated(["lang_id", "speaker", "chip"]).sum()
    if duplicate:
        raise ValueError(f"Found {duplicate} duplicate speaker-chip rows")
    star_rows = int(responses.term.eq("*").sum())
    speakers_by_language = {
        int(lang): sorted(rows.speaker.unique(), key=int)
        for lang, rows in responses.groupby("lang_id", sort=True)
    }
    if star_mode == "exclude":
        responses = responses.loc[responses.term.ne("*")].copy()
        if responses.empty:
            raise ValueError("Excluding '*' left no naming responses")
    chip_counts = responses.groupby(["lang_id", "chip"]).size()
    if len(chip_counts) != 95 * N_CHIPS or chip_counts.min() < MIN_RESPONSES_PER_CHIP:
        bad_count = int((chip_counts < MIN_RESPONSES_PER_CHIP).sum())
        min_count = int(chip_counts.min()) if len(chip_counts) else 0
        raise ValueError(
            f"After star_mode={star_mode}, {bad_count} language-chip cells have "
            f"fewer than five valid naming responses (minimum={min_count})"
        )
    languages = {int(lang): make_language_counts(rows, speakers_by_language[int(lang)])
                 for lang, rows in responses.groupby("lang_id", sort=True)}
    return lang_ids, languages, names, star_rows


def plot_bootstrap_results(language_results: pd.DataFrame, out_dir: Path) -> None:
    """Plot bias-corrected point estimates with 95% basic bootstrap intervals."""
    # Sort languages by ascending bias-corrected inefficiency.
    order = np.argsort(language_results["epsilon_bias_corrected"].to_numpy())
    y = np.arange(len(language_results))

    # Basic bootstrap intervals and the bias-corrected point estimates can fall
    # below zero, although epsilon >= 0 by construction (up to IB convergence
    # error). Clipping at 0 is for DISPLAY ONLY: the CSV keeps the unclipped
    # values. For languages near the efficient frontier the pivot assumption
    # behind the basic interval is weak (see the note in main()), so read their
    # intervals as approximate.
    lo = np.clip(language_results["epsilon_basic_ci95_low"].to_numpy()[order], 0.0, None)
    hi = np.clip(language_results["epsilon_basic_ci95_high"].to_numpy()[order], 0.0, None)
    bc_epsilon = np.clip(language_results["epsilon_bias_corrected"].to_numpy()[order], 0.0, None)
    raw_epsilon = language_results["epsilon"].to_numpy()[order]

    fig, ax = plt.subplots(figsize=(11, 12))
    ax.hlines(y, lo, hi, color="#8cabc9", linewidth=0.9, label="95% Basic Bootstrap CI (truncated at 0)")
    ax.scatter(lo, y, marker="|", color="#8cabc9", s=20)
    ax.scatter(hi, y, marker="|", color="#8cabc9", s=20)
    ax.scatter(bc_epsilon, y, color="#2864a5", s=12, zorder=4, label="Bias-corrected ε")
    ax.scatter(raw_epsilon, y, color="#999999", marker="^", s=9, alpha=0.75, zorder=3, label="Raw CV ε")

    ax.set_yticks(y, language_results["language"].to_numpy()[order], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(left=-0.01)
    ax.set_xlabel("Inefficiency ε (bias-corrected estimate & 95% basic bootstrap interval)")
    ax.set_title("Five-fold LI/IB reproduction: 95 WCS languages (Bias-Corrected)")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()

    out_path = out_dir / "table1_95_epsilon_bootstrap_bias_corrected.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved bias-corrected plot to: {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=200,
                        help="full-pipeline respondent bootstrap replicates (default: 200)")
    parser.add_argument("--seed", type=int, default=FOLD_SEED)
    parser.add_argument("--beta-max", type=float, default=1.12,
                        help="upper end of the IB curve segment searched for epsilon/beta")
    parser.add_argument("--beta-stride", type=int, default=20,
                        help="stride in the supplied reverse-annealing beta schedule (default: 20)")
    parser.add_argument("--resume", action="store_true", help="resume from bootstrap checkpoint")
    parser.add_argument("--star-mode", choices=("keep", "exclude"), default="keep",
                        help="treat '*' as a naming category (keep) or omit it as a special/missing code (exclude)")
    parser.add_argument("--output-tag", default="default",
                        help="subfolder name for keeping separate runs (default: default)")
    parser.add_argument("--plot-only", action="store_true",
                        help="skip computation and regenerate plot from existing table1_95_language_bootstrap.csv")
    args = parser.parse_args()

    out_dir = OUT / "star_comparison" / args.output_tag / args.star_mode

    # Regenerate plot directly from precomputed bootstrap CSV if --plot-only is set.
    if args.plot_only:
        csv_path = out_dir / "table1_95_language_bootstrap.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Cannot run --plot-only; file not found: {csv_path}")
        language_results = pd.read_csv(csv_path)
        plot_bootstrap_results(language_results, out_dir)
        return

    if args.bootstrap < 0 or args.beta_stride < 1:
        raise SystemExit("bootstrap must be nonnegative and beta-stride must be positive")
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in (DATA_DIR / "term.txt", DATA_DIR / "lang.txt", MODEL_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    lang_ids, languages, names, star_rows = build_inputs(args.star_mode)
    print(f"Loaded {len(lang_ids)} WCS languages; {star_rows} literal '*' term codes; "
          f"star_mode={args.star_mode}; no blank term fields or duplicate speaker-chip records.", flush=True)

    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)
    p_u_m = np.asarray(model["pU_M"], dtype=float)
    source_betas = np.asarray(model["betas"], dtype=float)
    source_qs = model["qW_M"]
    selected_idx_all = np.where((source_betas >= 1.0) & (source_betas <= args.beta_max))[0]
    selected_idx = selected_idx_all[::args.beta_stride]
    if selected_idx[-1] != selected_idx_all[-1]:
        selected_idx = np.append(selected_idx, selected_idx_all[-1])
    betas = source_betas[selected_idx]
    initial_qs = [np.asarray(source_qs[int(k)], dtype=float).copy() for k in selected_idx]
    del model, source_qs
    gc.collect()
    if betas[0] != 1.0:
        raise ValueError("IB beta schedule must include beta=1")
    const_kl = np.sum(np.where(
        p_u_m > 0, p_u_m * np.log2(np.maximum(p_u_m, 1e-300)), 0.0
    ), axis=1)

    # Estimate each training-language capacity prior once. In bootstrap runs,
    # these empirical priors serve only as numerical starts for re-estimation.
    language_priors: dict[int, np.ndarray] = {}
    ba_iterations: dict[int, int] = {}
    for lang in lang_ids:
        q = naming_channel(languages[lang]["counts"])
        prior, iterations, _ = capacity_prior(q)
        language_priors[lang] = prior
        ba_iterations[lang] = iterations
    print(f"Estimated {len(language_priors)} language-specific LI priors; "
          f"mean BA iterations={np.mean(list(ba_iterations.values())):.0f}.", flush=True)

    fold_rng = np.random.default_rng(args.seed)
    shuffled = fold_rng.permutation(np.array(lang_ids, dtype=int))
    test_folds = [list(map(int, x)) for x in np.array_split(shuffled, 5)]
    fold_for_lang = {lang: fold for fold, heldout in enumerate(test_folds, 1) for lang in heldout}
    fold_table = []
    point_eps = np.full(95, np.nan)
    point_beta = np.full(95, np.nan)
    lang_col = {lang: i for i, lang in enumerate(lang_ids)}
    fold_seed_curves: list[list[np.ndarray]] = []
    fold_li_priors: list[np.ndarray] = []
    fold_curve_diagnostics = []

    print(f"Recomputing five fold-specific IB curve segments over {len(betas)} beta values "
          f"(1.0 to {betas[-1]:.5f}).", flush=True)
    for fold, heldout in enumerate(test_folds, 1):
        training = [lang for lang in lang_ids if lang not in heldout]
        fold_prior = np.mean([language_priors[lang] for lang in training], axis=0)
        curve_c, curve_a, solutions, nonconv, maxerr = curve_at_prior(
            fold_prior, betas, initial_qs, p_u_m, const_kl, tol=1e-5, max_iter=5000
        )
        fold_seed_curves.append(solutions)
        fold_li_priors.append(fold_prior)
        fold_curve_diagnostics.append((nonconv, maxerr))
        for lang in heldout:
            epsilon, beta, _ = fit_language(
                languages[lang]["counts"], fold_prior, betas, curve_c, curve_a, p_u_m
            )
            point_eps[lang_col[lang]] = epsilon
            point_beta[lang_col[lang]] = beta
        fold_table.append({
            "fold": fold, "training_language_count": len(training),
            "heldout_language_count": len(heldout), "heldout_wcs_ids": ",".join(map(str, sorted(heldout))),
            "li_entropy_bits": entropy(fold_prior), "beta_grid_points": len(betas),
            "curve_nonconverged_points": nonconv, "curve_max_final_update": maxerr,
        })
        print(f"  Fold {fold}/5 complete: train={len(training)}, test={len(heldout)}, "
              f"H(LI)={entropy(fold_prior):.4f}, nonconverged={nonconv}.", flush=True)
    if np.isnan(point_eps).any():
        raise RuntimeError("Not every language received exactly one held-out estimate")
    if np.any((point_beta < betas[0]) | (point_beta > betas[-1])):
        raise RuntimeError("A fitted beta is outside the recomputed curve segment; raise --beta-max")

    point = pd.DataFrame({
        "wcs_id": lang_ids,
        "language": [names[x] for x in lang_ids],
        "fold": [fold_for_lang[x] for x in lang_ids],
        "n_speakers": [len(languages[x]["speakers"]) for x in lang_ids],
        "n_response_rows": [int(languages[x]["counts"].sum()) for x in lang_ids],
        "n_term_codes": [len(languages[x]["terms"]) for x in lang_ids],
        "star_handling": args.star_mode,
        "star_rows_in_95_languages": star_rows,
        "epsilon": point_eps,
        "beta": point_beta,
    })
    point.to_csv(out_dir / "table1_95_cv_point_estimates.csv", index=False, float_format="%.8f")
    pd.DataFrame(fold_table).to_csv(out_dir / "table1_95_fold_diagnostics.csv", index=False)
    pd.DataFrame([
        {"wcs_id": lang, "language": names[lang], "fold": fold_for_lang[lang],
         "role": "heldout" if lang in test_folds[fold_for_lang[lang] - 1] else "training"}
        for lang in lang_ids
    ]).to_csv(out_dir / "table1_95_fold_assignments.csv", index=False)
    np.savez_compressed(out_dir / "table1_95_fold_li_sources.npz", fold_li_priors=np.stack(fold_li_priors),
                        betas=betas)

    # Bootstrap the entire procedure: resample speakers within every language,
    # re-estimate all language-specific LI priors, then refit every fold source
    # and its IB curve before scoring that fold's held-out languages.
    boot_file = out_dir / "table1_95_full_pipeline_bootstrap.npz"
    if args.resume and boot_file.exists():
        saved = np.load(boot_file)
        if int(saved["requested_bootstrap"]) != args.bootstrap:
            raise ValueError("Checkpoint bootstrap count differs from --bootstrap")
        boot_eps = saved["epsilon"]
        boot_beta = saved["beta"]
        completed = int(saved["completed"])
    else:
        boot_eps = np.full((args.bootstrap, 95), np.nan)
        boot_beta = np.full((args.bootstrap, 95), np.nan)
        completed = 0

    def save_checkpoint(n_completed: int) -> None:
        np.savez_compressed(boot_file, epsilon=boot_eps, beta=boot_beta,
                            completed=n_completed, requested_bootstrap=args.bootstrap)

    for b in range(completed, args.bootstrap):
        rng = np.random.default_rng(BOOT_SEED + b)
        boot_counts: dict[int, np.ndarray] = {}
        boot_priors: dict[int, np.ndarray] = {}
        for lang in lang_ids:
            data = languages[lang]
            draw = rng.integers(0, len(data["speakers"]), size=len(data["speakers"]))
            counts = data["array"][draw].sum(axis=0, dtype=np.int64)
            boot_counts[lang] = counts
            # The five-response threshold selects eligible languages/chips in
            # the observed data. Speaker resampling can yield 1-4 valid answers
            # for a chip; retain those bootstrap draws as long as the channel
            # row remains estimable (at least one non-missing answer).
            # Caveat: with --star-mode exclude, bootstrap channel rows can be
            # thinner than the observed ones, which adds a little extra noise
            # to epsilon* and may slightly inflate the bootstrap bias estimate.
            # With --star-mode keep every chip keeps all resampled responses,
            # so the two settings coincide.
            q = naming_channel(counts, min_responses=1)
            prior, _, _ = capacity_prior(q, initial=language_priors[lang], tol=1e-6)
            boot_priors[lang] = prior
        for fold, heldout in enumerate(test_folds, 1):
            training = [lang for lang in lang_ids if lang not in heldout]
            fold_prior = np.mean([boot_priors[lang] for lang in training], axis=0)
            curve_c, curve_a, _, _, _ = curve_at_prior(
                fold_prior, betas, fold_seed_curves[fold - 1], p_u_m, const_kl,
                tol=2e-5, max_iter=3000,
            )
            for lang in heldout:
                epsilon, beta, _ = fit_language(
                    boot_counts[lang], fold_prior, betas, curve_c, curve_a, p_u_m,
                    min_responses=1,
                )
                boot_eps[b, lang_col[lang]] = epsilon
                boot_beta[b, lang_col[lang]] = beta
        if np.isnan(boot_eps[b]).any() or np.isnan(boot_beta[b]).any():
            raise RuntimeError(f"Bootstrap replicate {b + 1} did not score all languages")
        if (b + 1) % 5 == 0 or b + 1 == args.bootstrap:
            save_checkpoint(b + 1)
            print(f"  Full-pipeline bootstrap {b + 1}/{args.bootstrap} complete.", flush=True)

    if args.bootstrap:
        if args.bootstrap < 1000:
            print(f"WARNING: bootstrap={args.bootstrap} is enough for SE and bias, but the "
                  "2.5%/97.5% quantiles (and the max-t critical value) rest on only a "
                  "handful of replicates in each tail. Use >= 1000 for final CIs.",
                  flush=True)
        boot_rows = []
        for j, lang in enumerate(lang_ids):
            e = boot_eps[:, j]
            bt = boot_beta[:, j]
            eps_bias = float(e.mean() - point_eps[j])
            beta_bias = float(bt.mean() - point_beta[j])
            eps_se_j = float(e.std(ddof=1))
            # Rule of thumb (Efron & Tibshirani): bias correction adds variance
            # and only pays off when |bias| is not small relative to the SE.
            bias_over_se = abs(eps_bias) / eps_se_j if eps_se_j > 0 else np.nan
            eps_bc = float(2 * point_eps[j] - e.mean())
            beta_bc = float(2 * point_beta[j] - bt.mean())
            boot_rows.append({
                "wcs_id": lang, "language": names[lang],
                "epsilon_boot_mean": float(e.mean()), "epsilon_boot_se": float(e.std(ddof=1)),
                "epsilon_boot_bias": eps_bias, "epsilon_bias_corrected": eps_bc,
                "epsilon_boot_bias_over_se": bias_over_se,
                "epsilon_bias_correction_advised": bool(bias_over_se > 0.25),
                "epsilon_basic_ci95_low": float(2 * point_eps[j] - np.quantile(e, .975)),
                "epsilon_basic_ci95_high": float(2 * point_eps[j] - np.quantile(e, .025)),
                "epsilon_percentile_ci95_low": float(np.quantile(e, .025)),
                "epsilon_percentile_ci95_high": float(np.quantile(e, .975)),
                "beta_boot_mean": float(bt.mean()), "beta_boot_se": float(bt.std(ddof=1)),
                "beta_boot_bias": beta_bias, "beta_bias_corrected": beta_bc,
                "beta_basic_ci95_low": float(2 * point_beta[j] - np.quantile(bt, .975)),
                "beta_basic_ci95_high": float(2 * point_beta[j] - np.quantile(bt, .025)),
                "beta_percentile_ci95_low": float(np.quantile(bt, .025)),
                "beta_percentile_ci95_high": float(np.quantile(bt, .975)),
            })
        boot_summary = pd.DataFrame(boot_rows)
        language_results = point.merge(boot_summary, on=["wcs_id", "language"], validate="one_to_one")
        language_results.to_csv(out_dir / "table1_95_language_bootstrap.csv", index=False, float_format="%.8f")
        replicate_summary = pd.DataFrame({
            "bootstrap_id": np.arange(1, args.bootstrap + 1),
            "epsilon_mean": boot_eps.mean(axis=1),
            "epsilon_sd_across_languages": boot_eps.std(axis=1, ddof=1),
            "beta_mean": boot_beta.mean(axis=1),
            "beta_sd_across_languages": boot_beta.std(axis=1, ddof=1),
        })
        replicate_summary.to_csv(out_dir / "table1_95_bootstrap_replicates.csv", index=False, float_format="%.8f")

        # Method-of-moments split of the between-language variance:
        #   Var(observed epsilon) = Var(true epsilon) + mean(sampling variance).
        # The RAW version is the self-consistent one: epsilon_hat has sampling
        # variance ~ boot_se^2. The bias-corrected version is only approximate,
        # because 2*eps_hat - mean(eps*) has extra language-specific variability
        # whenever the bootstrap bias differs across languages. Both assume
        # independent errors, but languages in the same fold share one LI prior
        # and IB curve, so their errors are positively correlated.
        eps_bc = language_results.epsilon_bias_corrected.to_numpy()
        eps_se = boot_eps.std(axis=0, ddof=1)
        raw_sd = float(point.epsilon.std(ddof=1))
        bc_sd = float(eps_bc.std(ddof=1))
        noise_var = float(np.mean(eps_se**2))
        raw_noise_adjusted_sd = float(np.sqrt(max(0.0, raw_sd**2 - noise_var)))
        noise_adjusted_sd = float(np.sqrt(max(0.0, bc_sd**2 - noise_var)))

        # Pairwise differences use the same bootstrap replicate across languages,
        # retaining covariance from each fold's shared LI source and IB curve.
        pairs = []
        pair_boot = []
        pair_point_bc = []
        pair_point_raw = []
        pair_ids = []
        for i in range(95):
            for j in range(i + 1, 95):
                d = boot_eps[:, i] - boot_eps[:, j]
                raw_d = point_eps[i] - point_eps[j]
                d_bc = 2 * raw_d - float(d.mean())
                lo = float(2 * raw_d - np.quantile(d, .975))
                hi = float(2 * raw_d - np.quantile(d, .025))
                pairs.append({
                    "language_1": names[lang_ids[i]], "language_2": names[lang_ids[j]],
                    "epsilon_difference_raw_1_minus_2": raw_d,
                    "epsilon_difference_bias_corrected": d_bc,
                    "basic_ci95_low": lo, "basic_ci95_high": hi,
                    "basic_ci_excludes_zero": bool(lo > 0 or hi < 0),
                })
                pair_boot.append(d)
                pair_point_bc.append(d_bc)
                pair_point_raw.append(raw_d)
                pair_ids.append((i, j))
        pair_boot_matrix = np.column_stack(pair_boot)
        pair_center = pair_boot_matrix.mean(axis=0)
        pair_point_bc_arr = np.asarray(pair_point_bc)
        pair_se = pair_boot_matrix.std(axis=0, ddof=1)
        max_t = np.max(np.abs((pair_boot_matrix - pair_center[None, :]) /
                              np.where(pair_se[None, :] > 0, pair_se[None, :], np.inf)), axis=1)
        max_t_critical = float(np.quantile(max_t, .95))
        pair_df = pd.DataFrame(pairs)
        pair_df["simultaneous_ci95_low"] = pair_point_bc_arr - max_t_critical * pair_se
        pair_df["simultaneous_ci95_high"] = pair_point_bc_arr + max_t_critical * pair_se
        pair_df["simultaneous_ci_excludes_zero"] = (
            (pair_df.simultaneous_ci95_low > 0) | (pair_df.simultaneous_ci95_high < 0)
        )
        raw_difference_array = np.asarray(pair_point_raw)
        pair_df["sampling_noise_simultaneous_ci95_low"] = raw_difference_array - max_t_critical * pair_se
        pair_df["sampling_noise_simultaneous_ci95_high"] = raw_difference_array + max_t_critical * pair_se
        pair_df["raw_difference_exceeds_simultaneous_sampling_noise"] = (
            (pair_df.sampling_noise_simultaneous_ci95_low > 0)
            | (pair_df.sampling_noise_simultaneous_ci95_high < 0)
        )
        pair_df.to_csv(out_dir / "table1_95_pairwise_epsilon.csv", index=False, float_format="%.8f")

        mean_eps = float(point.epsilon.mean())
        sd_eps = float(point.epsilon.std(ddof=1))
        mean_beta = float(point.beta.mean())
        sd_beta = float(point.beta.std(ddof=1))
        eps_mean_boot = replicate_summary.epsilon_mean.to_numpy()
        beta_mean_boot = replicate_summary.beta_mean.to_numpy()
        eps_sd_boot = replicate_summary.epsilon_sd_across_languages.to_numpy()
        beta_sd_boot = replicate_summary.beta_sd_across_languages.to_numpy()
        eps_mean_percentile_ci = np.quantile(eps_mean_boot, [.025, .975])
        beta_mean_percentile_ci = np.quantile(beta_mean_boot, [.025, .975])
        eps_sd_percentile_ci = np.quantile(eps_sd_boot, [.025, .975])
        beta_sd_percentile_ci = np.quantile(beta_sd_boot, [.025, .975])
        # Basic (reverse-percentile) bootstrap: assume the pivot
        # epsilon* - epsilon_hat behaves like epsilon_hat - epsilon, which gives
        # [2*est - q97.5, 2*est - q2.5]. It CORRECTS for a shift of the bootstrap
        # distribution, whereas a raw percentile interval inherits the shift and
        # can miss the observed estimate altogether.
        #
        # Interpretation caveats (check epsilon_boot_bias in the per-language CSV):
        #  * The sign and cause of the shift are empirical. Minimizing over beta
        #    biases epsilon_hat DOWNWARD (the luckiest beta is picked), while
        #    plug-in mutual information from ~25 speakers and the extra noise of
        #    resampled data push epsilon* UPWARD. The net shift is not simply
        #    "selection bias from minimizing over beta".
        #  * epsilon is a min over beta and bounded below by 0, so it is not a
        #    smooth statistic. Near the boundary (efficient languages) the pivot
        #    assumption is weak; bootstrap bias estimates for plug-in information
        #    measures also tend to under-correct. Treat bias-corrected values and
        #    basic intervals as approximate and compare with the percentile
        #    columns, which are non-negative by construction.
        #  * Bias correction can inflate variance when |bias| << SE; see
        #    epsilon_bias_correction_advised (|bias| / SE > 0.25).
        #  * Bias-corrected values are not comparable to the plug-in epsilon
        #    reported in ZKRT Table 1; use the raw epsilon for that comparison.
        eps_mean_ci = [2 * mean_eps - np.quantile(eps_mean_boot, .975),
                       2 * mean_eps - np.quantile(eps_mean_boot, .025)]
        beta_mean_ci = [2 * mean_beta - np.quantile(beta_mean_boot, .975),
                        2 * mean_beta - np.quantile(beta_mean_boot, .025)]
        eps_sd_ci = [2 * sd_eps - np.quantile(eps_sd_boot, .975),
                     2 * sd_eps - np.quantile(eps_sd_boot, .025)]
        beta_sd_ci = [2 * sd_beta - np.quantile(beta_sd_boot, .975),
                      2 * sd_beta - np.quantile(beta_sd_boot, .025)]
        n_ci_truncated = int((language_results.epsilon_basic_ci95_low < 0).sum())
        n_bc_negative = int((language_results.epsilon_bias_corrected < 0).sum())
        n_bc_advised = int(language_results.epsilon_bias_correction_advised.sum())
        share_positive_bias = float((language_results.epsilon_boot_bias > 0).mean())
        report = pd.DataFrame([{
            "languages": 95, "folds": 5, "training_languages_per_fold": 76,
            "heldout_languages_per_fold": 19, "bootstrap_replicates": args.bootstrap,
            "fold_seed": args.seed, "bootstrap_seed": BOOT_SEED,
            "beta_min": float(betas[0]), "beta_max": float(betas[-1]),
            "beta_grid_points": len(betas), "beta_grid_stride": args.beta_stride,
            "epsilon_mean_raw": mean_eps, "epsilon_sd_across_languages": sd_eps,
            "epsilon_mean_bootstrap_bias": float(eps_mean_boot.mean() - mean_eps),
            "epsilon_mean_bias_corrected": float(2 * mean_eps - eps_mean_boot.mean()),
            "epsilon_mean_boot_ci95_low": float(eps_mean_ci[0]),
            "epsilon_mean_boot_ci95_high": float(eps_mean_ci[1]),
            "epsilon_mean_boot_percentile_ci95_low": float(eps_mean_percentile_ci[0]),
            "epsilon_mean_boot_percentile_ci95_high": float(eps_mean_percentile_ci[1]),
            "epsilon_sd_bootstrap_bias": float(eps_sd_boot.mean() - sd_eps),
            "epsilon_sd_bias_corrected": float(2 * sd_eps - eps_sd_boot.mean()),
            "epsilon_sd_boot_ci95_low": float(eps_sd_ci[0]),
            "epsilon_sd_boot_ci95_high": float(eps_sd_ci[1]),
            "epsilon_sd_boot_percentile_ci95_low": float(eps_sd_percentile_ci[0]),
            "epsilon_sd_boot_percentile_ci95_high": float(eps_sd_percentile_ci[1]),
            "beta_mean_raw": mean_beta, "beta_sd_across_languages": sd_beta,
            "beta_mean_bootstrap_bias": float(beta_mean_boot.mean() - mean_beta),
            "beta_mean_bias_corrected": float(2 * mean_beta - beta_mean_boot.mean()),
            "beta_mean_boot_ci95_low": float(beta_mean_ci[0]),
            "beta_mean_boot_ci95_high": float(beta_mean_ci[1]),
            "beta_mean_boot_percentile_ci95_low": float(beta_mean_percentile_ci[0]),
            "beta_mean_boot_percentile_ci95_high": float(beta_mean_percentile_ci[1]),
            "beta_sd_bootstrap_bias": float(beta_sd_boot.mean() - sd_beta),
            "beta_sd_bias_corrected": float(2 * sd_beta - beta_sd_boot.mean()),
            "beta_sd_boot_ci95_low": float(beta_sd_ci[0]),
            "beta_sd_boot_ci95_high": float(beta_sd_ci[1]),
            "beta_sd_boot_percentile_ci95_low": float(beta_sd_percentile_ci[0]),
            "beta_sd_boot_percentile_ci95_high": float(beta_sd_percentile_ci[1]),
            "mean_language_epsilon_boot_se": float(eps_se.mean()),
            "mean_language_epsilon_boot_bias": float(boot_eps.mean(axis=0).mean() - point.epsilon.mean()),
            "share_languages_boot_bias_positive": share_positive_bias,
            "languages_bias_correction_advised": n_bc_advised,
            "languages_basic_ci_lower_below_zero": n_ci_truncated,
            "languages_bias_corrected_epsilon_negative": n_bc_negative,
            "epsilon_sd_between_languages_bias_corrected": bc_sd,
            "epsilon_sd_between_languages_raw_noise_adjusted": raw_noise_adjusted_sd,
            "raw_noise_adjusted_between_sd_over_mean_within_se": raw_noise_adjusted_sd / float(eps_se.mean()),
            "epsilon_sd_between_languages_bias_corrected_noise_adjusted": noise_adjusted_sd,
            "bias_corrected_noise_adjusted_between_sd_over_mean_within_se": noise_adjusted_sd / float(eps_se.mean()),
            "pairwise_contrasts": len(pair_df),
            "pairwise_basic_ci_excludes_zero": int(pair_df.basic_ci_excludes_zero.sum()),
            "pairwise_simultaneous_ci_excludes_zero": int(pair_df.simultaneous_ci_excludes_zero.sum()),
            "pairwise_raw_difference_exceeds_simultaneous_sampling_noise": int(
                pair_df.raw_difference_exceeds_simultaneous_sampling_noise.sum()
            ),
            "max_t_critical_95": max_t_critical,
            "fixed_source_scope": "95 retained WCS languages only; English excluded by requested scope",
            "star_handling": args.star_mode,
            "p_u_m_scope": "precomputed perceptual meaning model held fixed",
        }])
        report.to_csv(out_dir / "table1_95_summary.csv", index=False, float_format="%.8f")

        plot_bootstrap_results(language_results, out_dir)

        print("\nFive-fold 95-language summary")
        print(report.to_string(index=False))
    else:
        print("Point-estimate files written. Use --bootstrap > 0 for full-pipeline uncertainty.")


if __name__ == "__main__":
    main()