#!/usr/bin/env bash
# The samples of CT-RATE (6 November - 2 December 2026), drawn as they were labelled: owner_items_<set>.jsonl for
# the sets named in $SETS (comma-separated; the validation samples ctrate..ctrate7 always, the training ones
# ctrate8-10 when named). CT-RATE is gated on Hugging Face (CC BY-NC-SA 4.0): the terms are accepted with the account
# whose read token is $HF_TOKEN. The texts stay in the run and are never committed. Used by the workflows
# owner-probe (the samples it measures) and sample-reading (the sentences of the verified examples the interpreters
# are given, 12 December 2026).
set -euo pipefail
SETS="${SETS:-}"
if [ -z "${HF_TOKEN:-}" ]; then echo "::error::the secret HF_TOKEN is needed for CT-RATE"; exit 2; fi
curl -sSL --fail -H "Authorization: Bearer $HF_TOKEN" -o ctrate_validation_reports.csv \
  https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/resolve/main/dataset/radiology_text_reports/validation_reports.csv
uv run --no-sync python scripts/ctrate_corpus.py --csv ctrate_validation_reports.csv --out ctrate.jsonl
export MELAMPO_FINDER=2026-11-11   # the samples labelled before 12 November 2026, drawn as they were
uv run --no-sync python scripts/owner_probe.py sample --parrot ctrate.jsonl --seed 20261107 \
  --n-en 200 --n-it 0 --per-structure 16 --out owner_items_ctrate.jsonl
# the second sample (7 November 2026): 300 items from reports the first did not use; with 0 to 1 errors
# in 300, the 95% upper bound of an error share stays near or under 2%
uv run --no-sync python scripts/owner_probe.py sample --parrot ctrate.jsonl --seed 20261108 \
  --n-en 300 --n-it 0 --per-structure 24 --out owner_items_ctrate2.jsonl
# the third (9 November 2026): reports neither of the first two used
uv run --no-sync python scripts/owner_probe.py sample --parrot ctrate.jsonl --seed 20261109 \
  --n-en 300 --n-it 0 --per-structure 24 --out owner_items_ctrate3.jsonl
# the fourth (10 November 2026): the uncertainty of the report as one category; reports none of the first
# three used
uv run --no-sync python scripts/owner_probe.py sample --parrot ctrate.jsonl --seed 20261110 \
  --n-en 300 --n-it 0 --per-structure 24 --out owner_items_ctrate4.jsonl
# the fifth (11 November 2026): the level of every uncertainty; reports none of the first four used
uv run --no-sync python scripts/owner_probe.py sample --parrot ctrate.jsonl --seed 20261111 \
  --n-en 300 --n-it 0 --per-structure 24 --out owner_items_ctrate5.jsonl
# the sixth (11 November 2026): the uncertainty as the literature tells it apart; reports none of the
# first five used; drawn with the finder of 12 November (no name across a parenthesis; a class of a
# finding gives its site to its structure, read from UBERON and HPO: hp-full.obo)
export MELAMPO_FINDER=2026-11-12 MELAMPO_HPO_OBO=hp-full.obo
uv run --no-sync python scripts/owner_probe.py sample --parrot ctrate.jsonl --seed 20261112 \
  --n-en 300 --n-it 0 --per-structure 24 --out owner_items_ctrate6.jsonl
# the seventh (13 November 2026): the qualifying words with what they do, the uncertainty that bears on
# the structure, the measure of what is seen, the parts from UBERON; reports none of the first six used;
# drawn with the same finder as the sixth
uv run --no-sync python scripts/owner_probe.py sample --parrot ctrate.jsonl --seed 20261113 \
  --n-en 300 --n-it 0 --per-structure 24 --out owner_items_ctrate7.jsonl
# the eighth (13 November 2026), from the training reports (another 20,000 patients: the validation
# reports left by the first seven hold only 8 structures); ids ctrate-train-N, never a validation id
if [[ ",${SETS}," == *",ctrate8,"* || ",${SETS}," == *",ctrate9,"* || ",${SETS}," == *",ctrate10,"* ]]; then
  curl -sSL --fail -H "Authorization: Bearer $HF_TOKEN" -o ctrate_train_reports.csv \
    https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/resolve/main/dataset/radiology_text_reports/train_reports.csv
  uv run --no-sync python scripts/ctrate_corpus.py --csv ctrate_train_reports.csv --prefix ctrate-train \
    --out ctrate_train.jsonl
  uv run --no-sync python scripts/owner_probe.py sample --parrot ctrate_train.jsonl --seed 20261114 \
    --n-en 300 --n-it 0 --per-structure 24 --out owner_items_ctrate8.jsonl
  # the ninth (13 November 2026): training reports the eighth did not use
  uv run --no-sync python scripts/owner_probe.py sample --parrot ctrate_train.jsonl --seed 20261115 \
    --n-en 300 --n-it 0 --per-structure 24 --out owner_items_ctrate9.jsonl
  # the tenth (2 December 2026), to measure the one procedure of reading: training reports neither the
  # eighth nor the ninth used, the findings as today's finder makes them
  env -u MELAMPO_FINDER uv run --no-sync python scripts/owner_probe.py sample --parrot ctrate_train.jsonl \
    --seed 20261202 --n-en 300 --n-it 0 --per-structure 24 --out owner_items_ctrate10.jsonl
fi
