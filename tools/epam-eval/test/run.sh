set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)

# 1. The rule-9 pin contract, asserted before any number is produced.
epam-eval versions

# 2. parents/regions smoke on the 40-PCP FLAIRR slice. The counts and the
#    parents FASTA are known answers (the slice fixtures were cut from the
#    same command's output); check.py recomputes the regions table
#    independently from the slice csv's own codon columns.
epam-eval parents --pcp fixture/flairr_slice.csv \
    --out "$out/slice_parents.fasta" --counts-out "$out/slice_counts.json"
epam-eval regions --pcp fixture/flairr_slice.csv --out "$out/slice_regions.csv"

# 3. The ablang2 masked-marginal ingest on the slice: the toolshed
#    ablang2@1.0.12 matrix for these 31 parents, ingested and scored
#    through the engine's own branch-length optimization. check.py
#    compares the metrics against the campaign's P4 stage-2 known answer.
epam-eval ingest --path masked-marginal --npz fixture/ablang2_flairr_slice.npz \
    --parents fixture/flairr_slice_parents.fasta --pcp fixture/flairr_slice.csv \
    --out "$out/ablang2_slice.hdf5" --model-name AbLang2
epam-eval metrics --aaprob "$out/ablang2_slice.hdf5" \
    --numbering fixture/flairr_slice_H.csv \
    --per-pcp "$out/ablang2_slice_per_pcp.csv" \
    --out "$out/ablang2_slice.metrics.json"

# 4. Turn the slice's own ablang2 matrix into engine selection-factor files.
#    The independent audit recomputes their probabilities and ratios from the
#    npz; both ESM-dependent combinations then consume them through aaprob.
epam-eval selection --npz fixture/ablang2_flairr_slice.npz \
    --parents fixture/flairr_slice_parents.fasta --pcp fixture/flairr_slice.csv \
    --out "$out/slice_selection" --label "AbLang2 selection"
python3 -I check_selection.py fixture/ablang2_flairr_slice.npz \
    fixture/flairr_slice_parents.fasta fixture/flairr_slice.csv "$out/slice_selection"
epam-eval aaprob --model S5FESM_mask --pcp fixture/flairr_slice.csv \
    --esm-hdf5 "$out/slice_selection_ratios.hdf5" --label "S5F+AbLang2" \
    --out "$out/s5f_ablang2_slice.hdf5"
epam-eval aaprob --model ThriftyESM_mask --pcp fixture/flairr_slice.csv \
    --esm-hdf5 "$out/slice_selection_ratios.hdf5" --label "Thrifty+AbLang2" \
    --out "$out/thrifty_ablang2_slice.hdf5"

# 5. The full FLAIRR S5F leg, the evaluator's own check: the engine's S5F
#    scored over the whole corpus fixture, gated against the paper's
#    printed values (S1 Table C) at 1% relative. The RACE leg and the
#    full-corpus AbLang2 leg live in the campaign's P4 record; a
#    two-corpus build test would exceed the 30-minute preemption
#    threshold on every build (see SKILL.md).
epam-eval aaprob --model S5F --pcp fixture/flairr.csv --out "$out/s5f_flairr.hdf5"
epam-eval metrics --aaprob "$out/s5f_flairr.hdf5" \
    --numbering fixture/flairr_H.csv \
    --per-pcp "$out/s5f_flairr_per_pcp.csv" \
    --out "$out/s5f_flairr.metrics.json"

# 6. The marginal positional prior on the full FLAIRR corpus and its
#    numbering fixture. Two runs with the same seed must be byte-identical;
#    check_prior.py independently recomputes the out-of-fold fit.
epam-eval prior --pcp fixture/flairr.csv --numbering fixture/flairr_H.csv \
    --out "$out/prior_flairr_a.npz" --fold-out "$out/prior_flairr_folds.tsv"
epam-eval prior --pcp fixture/flairr.csv --numbering fixture/flairr_H.csv \
    --out "$out/prior_flairr_b.npz" --fold-out "$out/prior_flairr_folds_b.tsv"
cmp "$out/prior_flairr_a.npz" "$out/prior_flairr_b.npz"
echo "prior: repeated runs with the same inputs and seed are byte-identical"
python3 -I check_prior.py fixture/flairr.csv fixture/flairr_H.csv \
    "$out/prior_flairr_a.npz" "$out/prior_flairr_a.parents.fasta" \
    "$out/prior_flairr_folds.tsv"

python3 -I check.py "$out"
