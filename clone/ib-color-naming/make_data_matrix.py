from pathlib import Path
from collections import defaultdict, Counter

import numpy as np

source = Path(r"G:\Rovereto\semantics\term.txt")
output_dir = source.parent / "pwm_matrices"
output_dir.mkdir(exist_ok=True)

# 读取 term.txt：语言号、说话者号、色卡序号、词语缩写
rows = []

with source.open("r", encoding="utf-8-sig") as f:
    for line_no, line in enumerate(f, start=1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 4:
            raise ValueError(f"第 {line_no} 行不是 4 列：{line!r}")

        lang, speaker, chip, term = fields
        rows.append((lang, speaker, int(chip), term))

# 确认每个说话者对每张色卡最多只有一个记录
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
        f"发现 {len(conflicts)} 个“同一说话者 × 同一色卡”有多个词的情况。"
        f"请先核查；示例：{examples}"
    )

# 统计每种语言、每张色卡各词的使用人数，以及回答人数
counts = defaultdict(Counter)
n_responses = Counter()
speakers_by_lang = defaultdict(set)

for lang, speaker, chip, term in rows:
    counts[(lang, chip)][term] += 1
    n_responses[(lang, chip)] += 1
    speakers_by_lang[lang].add(speaker)

# 选出 330 张色卡都至少有 5 个回答的语言
min_answers_per_chip = 5

eligible_langs = []
for lang in sorted(speakers_by_lang, key=int):
    if all(
        n_responses[(lang, chip)] >= min_answers_per_chip
        for chip in range(1, 331)
    ):
        eligible_langs.append(lang)

print("每张色卡至少有 5 个回答的语言数：", len(eligible_langs))
print("语言编号：", eligible_langs)

# 可选：再要求语言至少使用 5 个不同词。
# 若只想复现“每张色卡至少 5 个回答”的 95 种语言，保持为 0。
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

    # 行 = 色卡 1..330；列 = 该语言的词语
    pW_M = np.zeros((330, len(vocab)), dtype=float)

    for chip in range(1, 331):
        n = n_responses[(lang, chip)]
        for term, count in counts[(lang, chip)].items():
            pW_M[chip - 1, term_to_col[term]] = count / n

    # 检查每行是否为概率分布
    if not np.allclose(pW_M.sum(axis=1), 1.0):
        raise ValueError(f"语言 {lang} 的矩阵有行没有加总为 1")

    pW_M_by_lang[lang] = pW_M
    vocab_by_lang[lang] = vocab

    # 每种语言保存一个矩阵；CSV 第一行是词语列名
    csv_path = output_dir / f"language_{lang}_pW_given_M.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        f.write("chip," + ",".join(vocab) + "\n")
        for chip_idx, matrix_row in enumerate(pW_M, start=1):
            values = ",".join(f"{x:.8f}" for x in matrix_row)
            f.write(f"{chip_idx},{values}\n")

print("最终生成的矩阵数：", len(pW_M_by_lang))
if pW_M_by_lang:
    first_lang = next(iter(pW_M_by_lang))
    print(
        f"语言 {first_lang} 的矩阵形状：",
        pW_M_by_lang[first_lang].shape,
    )
    print(f"语言 {first_lang} 的词语列：", vocab_by_lang[first_lang])

# 同时保存 NumPy 矩阵和每个矩阵对应的词语列名
save_dict = {}
for lang, matrix in pW_M_by_lang.items():
    save_dict[f"lang_{lang}"] = matrix

np.savez_compressed(output_dir / "all_pW_given_M.npz", **save_dict)