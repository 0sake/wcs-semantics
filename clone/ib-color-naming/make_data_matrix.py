from pathlib import Path
from collections import defaultdict, Counter

import numpy as np


source = Path(r"G:\Rovereto\semantics\term.txt")
output_dir = source.parent / "pwm_matrices"
output_dir.mkdir(exist_ok=True)

# Read term.txt: language ID, speaker ID, chip ID, and term label.
rows = []

with source.open("r", encoding="utf-8-sig") as f:
    for line_no, line in enumerate(f, start=1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 4:
            raise ValueError(f"Line {line_no} does not have 4 columns: {line!r}")

        lang, speaker, chip, term = fields
        rows.append((lang, speaker, int(chip), term))


# Check that each speaker gave no conflicting labels for the same chip.
speaker_chip_terms = defaultdict(set)
for lang, speaker, chip, term in rows:
    speaker_chip_terms[(lang, speaker, chip)].add(term)

conflicts = {
    key: terms
    for key, terms in speaker_chip_terms.items()
    if len(terms) > 1
}
if conflicts:
    examples = list(conflicts.items())[:10]
    raise ValueError(
        f"Found {len(conflicts)} cases where one speaker used multiple terms "
        f"for the same chip. Please check the data. Examples: {examples}"
    )


# Count term responses for each language and chip.
counts = defaultdict(Counter)
n_responses = Counter()
speakers_by_lang = defaultdict(set)

for lang, speaker, chip, term in rows:
    counts[(lang, chip)][term] += 1
    n_responses[(lang, chip)] += 1
    speakers_by_lang[lang].add(speaker)


# Keep languages with at least 5 responses for every one of the 330 chips.
min_answers_per_chip = 5

eligible_langs = []
for lang in sorted(speakers_by_lang, key=int):
    if all(
        n_responses[(lang, chip)] >= min_answers_per_chip
        for chip in range(1, 331)
    ):
        eligible_langs.append(lang)

print("Number of languages with at least 5 responses per chip:",
      len(eligible_langs))
print("Language IDs:", eligible_langs)


# Optional: also require a minimum number of distinct terms per language.
# Set this to 0 to apply only the minimum-response criterion above.
min_distinct_terms = 0

pW_M_by_lang = {}
vocab_by_lang = {}

for lang in eligible_langs:
    vocab = sorted({
        term
        for (row_lang, chip), term_counts in counts.items()
        if row_lang == lang
        for term in term_counts
    })

    if len(vocab) < min_distinct_terms:
        continue

    term_to_col = {term: j for j, term in enumerate(vocab)}

    # Rows represent chips 1-330; columns represent terms used in this language.
    pW_M = np.zeros((330, len(vocab)), dtype=float)

    for chip in range(1, 331):
        n = n_responses[(lang, chip)]
        for term, count in counts[(lang, chip)].items():
            pW_M[chip - 1, term_to_col[term]] = count / n

    # Check that each chip's probabilities sum to 1.
    if not np.allclose(pW_M.sum(axis=1), 1.0):
        raise ValueError(f"Some rows in language {lang}'s matrix do not sum to 1.")

    pW_M_by_lang[lang] = pW_M
    vocab_by_lang[lang] = vocab

    # Save one matrix per language. The first CSV row contains the term labels.
    csv_path = output_dir / f"language_{lang}_pW_given_M.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        f.write("chip," + ",".join(vocab) + "\n")
        for chip_idx, matrix_row in enumerate(pW_M, start=1):
            values = ",".join(f"{x:.8f}" for x in matrix_row)
            f.write(f"{chip_idx},{values}\n")


print("Number of matrices generated:", len(pW_M_by_lang))
if pW_M_by_lang:
    first_lang = next(iter(pW_M_by_lang))
    print(f"Shape of language {first_lang}'s matrix:",
          pW_M_by_lang[first_lang].shape)
    print(f"Terms in language {first_lang}'s matrix:",
          vocab_by_lang[first_lang])


# Save all language matrices and their term-column mappings in one NPZ file.
save_dict = {}
for lang, matrix in pW_M_by_lang.items():
    save_dict[f"lang_{lang}"] = matrix

np.savez_compressed(output_dir / "all_pW_given_M.npz", **save_dict)
