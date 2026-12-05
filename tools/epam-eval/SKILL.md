---
name: epam-eval
description: "The EPAM stage-2 evaluator: score an engine registry model (S5F, Thrifty, GCReplay) or ingest a toolshed tool's per-position amino-acid matrix, then compute EPAM's four metrics (r-precision, substitution accuracy, CSP perplexity, cross-entropy) sliced FWR/CDR with per-PCP terms and the paper's IMGT-grouped overlap. Reach for it to turn parent-child pair corpora and (L,20) amino-acid probability matrices into EPAM metrics."
metadata:
  version: 1.2.0
---
# epam-eval

Image: `ghcr.io/brineylab/toolshed/epam-eval:1.2.0`

The stage-2 evaluator of the **EPAM** benchmark (Johnson et al., "Nucleotide context models outperform protein language models for predicting antibody affinity maturation", PLOS Comput Biol 2025, DOI 10.1371/journal.pcbi.1013758). It wraps the EPAM engine fork (`matsengrp/epam` @ `a7d061f85a80454cdf833d1b4b4ef9caa5ac747b`) and netam (@ `22c8873e91e462e83f0bd9d0182db3f996cc461c`, reported version `0.2.2.dev1+g22c8873e9`, the commit the engine's own README pins as the version used in the manuscript evaluations), both vendored into the image with sha256s in `vendor/MANIFEST.tsv` along with the engine's model data (the S5F `hh_s5f` tables, the gcreplay tables and DMS scores, and the Thrifty weights). Every scoring path and every metric below is the engine's own code called in place; nothing re-implements engine arithmetic. CPU only, no GPU, no network at run time.

The dependency pins are the measured recipe that reproduces the paper's S5F numbers (python 3.11, netam `0.2.2.dev1+g22c8873e9`, torch 2.5.1 cpu, numpy 2.0.2, pandas 3.0.2, h5py 3.12.1, fair-esm 2.0.0, ablang 0.3.1, ablang2 0.2.1; `tables`, `seaborn`, `snakemake` from the manuscript's requirements are not imported by any scoring run and are not installed). `epam-eval versions` asserts every pin and that `epam.models` imports.

## Commands

```bash
epam-eval versions
epam-eval parents --pcp pcp.csv --out parents.fasta --light-out empty_light.fasta --counts-out counts.json
epam-eval aaprob --model S5F --pcp pcp.csv --out s5f.hdf5
epam-eval ingest --path masked-marginal --npz matrix.npz --parents parents.fasta --pcp pcp.csv --out ablang2.hdf5 --model-name AbLang2
epam-eval regions --pcp pcp.csv --out regions.csv
epam-eval prior --pcp pcp.csv --numbering numbering.csv --out prior.npz --fold-out folds.tsv
epam-eval selection --npz matrix.npz --parents parents.fasta --pcp pcp.csv --out sel --label "Thrifty+AbLang2"
epam-eval aaprob --model ThriftyESM_mask --pcp pcp.csv --esm-hdf5 sel_ratios.hdf5 --label "Thrifty+AbLang2" --out thrifty_ablang2.hdf5
epam-eval metrics --aaprob s5f.hdf5 --numbering flairr_H.csv --per-pcp s5f_per_pcp.csv --out s5f.metrics.json
```

## Inputs and outputs

**PCP csv** (every command's `--pcp`): the engine's parent-child-pair format (the `epam-pcps` corpus files). The engine's own `load_and_filter_pcp_df` filters it; read the csv with `family` and `sample_id` as strings if you handle it yourself — pandas infers int64 for all-numeric family columns and the clonal-family key is `(sample_id, family)`, never `family` alone.

- **`versions`:** asserts python 3.11, the eight package pins above, and that `epam.models` imports (its module-level `esm`/`ablang`/`ablang2` imports are required by any engine scoring). Exits nonzero naming every mismatch.
- **`parents`:** the unique translated parents of the *filtered* PCP set, in first-appearance order, written as FASTA records `p0, p1, ...` (60 residues per line). `--light-out` writes the same ids with **empty sequences** — the paired-tool convention for scoring a heavy chain alone. `--counts-out` writes a JSON: `n_pcp_filtered`, `n_unique_parents`, `total_parent_residues`, `parent_len_{min,median,max}`, `nonstandard_residues`, and the sha256s of the csv and FASTAs.
- **`aaprob`:** scores one engine registry model over a PCP csv with the engine's own `write_aaprobs`. Valid names are the engine's 10 `FULLY_SPECIFIED_MODELS` (`AbLang1`, `AbLang2_mask`, `ESM1v_mask`, `S5F`, `S5FESM_mask`, `S5FBLOSUM`, `ThriftyHumV0.2-59`, `ThriftyProdHumV0.2-59`, `ThriftyESM_mask`, `ThriftyBLOSUM`) and 5 `GCREPLAY_MODELS` (`GCReplayDMS_igh` and `GCReplayDMSSigmoid_igh`, `GCReplaySHM_igh`, `GCReplaySHMDMSSigmoid_igh`, `GCReplaySHMBLOSUMSigmoid_igh`). ESM-dependent names also need `--esm-hdf5` (the engine's precomputed selection-factor file). Output is the engine's HDF5 contract: attrs `checksum`/`pcp_filename`/`model_name`, one group `matrix{pcp_index}` per filtered PCP holding its `(L_aa, 20)` matrix. Known at this pin: `AbLang1` and `AbLang2_mask` raise in this image — the engine constructs them through the `ablang`/`ablang2` packages' download-on-miss loaders (`ablang.pretrained()`, `ablang2.pretrained()`), and this offline-by-design image carries no AbLang weights (it vendors only the S5F/gcreplay tables and the Thrifty checkpoints); the engine's own AbLang1 download path is dead besides (opig.stats.ox.ac.uk returned 403 to this campaign, dead since 2026-10). Those two roster rows are scored through their toolshed tools' `matrix` command plus this tool's `ingest` (`ablang1-heavy@1.0.4`, `ablang2@1.0.12`) — the routing this campaign's coverage record (`records/coverage.tsv`) already carries. `GCReplaySHM_igh` raises `TypeError` (the fork's own entry is stale against its base class), and the ESM-dependent names raise without their precompute.
- **`ingest`:** makes a toolshed tool's npz matrix scorable. Only the **`masked-marginal`** path is implemented; the engine's causal (`causal_left`, `causal_bidir`, `span_infill`, `causal_mutant`), codon-CTMC, codon-marginal and native paths raise `NotImplementedError` (this campaign's probes proved only masked-marginal is needed). The npz must follow the toolshed matrix contract: `ids`; `amino_acids` equal to `ACDEFGHIKLMNPQRSTVWY`; one float `(L, 20)` log-probability array per id, rows exponentiating to 1 within 0.01. The wrapper builds an engine `MLMBase` whose `probability_array_of_seq` returns `exp(matrix)` for the parent, so the engine's own per-PCP branch-length optimization and rescaling (`MLMBase.aaprobs_of_parent_child_pair`) apply unchanged, and the output is the same HDF5 contract as `aaprob`. The npz must cover every unique parent of the PCP set (keyed by sequence; duplicate sequences must carry identical matrices). The engine accepts matrices whose rows sum to less than 1 only below the 0.01 gate — tools whose rows are deliberately unnormalized full-vocabulary columns (igbert) measure their off-mass at this gate.
- **`regions`:** the per-PCP FWR/CDR amino-acid bounds the engine itself uses (`epam.annotate_pcps.aa_regions_of_row` on the filtered frame), as a checksummed side table: columns `pcp_index`, `parent_aa_length`, then `{FWR1,CDR1,FWR2,CDR2,FWR3,CDR3,FWR4}_{start,end}`; Python-style half-open intervals; CDR bounds are `codon_start // 3` to `codon_end // 3 + 1`. Consumers join on this table instead of re-deriving bounds inside a scoring path. A `.meta.json` beside it records the source and convention.
- **`prior`:** the marginal positional prior, the benchmark's null row: what a model scores if it knows only *where* antibody amino acids tend to mutate and *which* substitutions are common, with no sequence context and no gene identity. Per IMGT column it estimates the rate at which the parent's residue differs from the child's; corpus-wide it estimates one 20x20 parent-to-child substitution matrix (counts plus `--pseudocount`, default 1, on every off-diagonal cell). A parent residue `a` at a site with rate `p` gets probability `1 - p` for `a` and `p * sub[a, b]` for every other residue `b`. Columns with fewer than `--min-support` (50) training observations take the training fold's mean rate. The fit is **out of fold**: PCPs are keyed by clonal family `(sample_id, family)`; families that share a parent amino-acid sequence are merged; whole merged groups go to `--folds` (default 5) folds, largest first onto the least-loaded fold with a seeded tie-break (`--seed`); and each unique parent is scored by a model fitted on the other folds only. The tool asserts that no parent sequence lies in two folds. It writes a toolshed-contract npz (`ids` p0, p1, ... as `parents` numbers them, `amino_acids`, one float32 `(L, 20)` natural-log array per parent, rows normalized), the parents FASTA, a report JSON (parameters, fold sizes, fallback rates, columns fitted, numbering coverage, sha256s), and with `--fold-out` the fold of every PCP. Feed the npz and FASTA to `ingest --path masked-marginal` and then `metrics`: the engine's own per-PCP branch-length rescaling applies, as for every other masked row. The row's scoring-path label is `native`. `--numbering` is required, one ANARCI csv per corpus made as described under "The numbering": heavy corpora with `-r heavy --use_species human`, the Replay corpora with `--use_species mouse` (and `-r light` for the Igκ corpus). A parent whose family has no usable numbering takes the fold's mean rate at every residue; the tool refuses to run when fewer than `--min-coverage` (50%) of scored residues have a fitted column, which usually means the numbering csv belongs to another corpus or its family keys differ in dtype from the PCP csv's.
- **`selection`:** makes any toolshed tool's masked-marginal npz usable as the selection stage of an engine combination. It reads the
  npz (the toolshed matrix contract, gated as `ingest` gates it) and the parents FASTA the tool was given, requires every unique
  parent of the PCP csv, writes the log-probabilities as the logits file the engine's ESM precompute expects (float32, as the engine
  writes it: netam's selection arithmetic refuses float64), and runs the engine's own `process_esm_output` on it. Output, from
  `--out STEM`: `STEM_ratios.hdf5` (each probability divided by the parent residue's probability at its site: the selection factors),
  `STEM_probs.hdf5` (the probabilities, which the standalone `CachedESM1v` reads), and `STEM_selection.json` (sha256s and the
  provenance of the npz). Pass `STEM_ratios.hdf5` to `aaprob --esm-hdf5`; the engine finds the probs file by name, so do not rename
  them. The engine's ESM-dependent models are `ESM1v_mask` (standalone), `S5FESM_mask` and `ThriftyESM_mask`; with a selection file
  from another model they are that model's combinations under the engine's class names, so give them an honest `--label`.
- **`aaprob --label`:** the model name recorded in the output HDF5's attrs (default: the engine's own).
- **`metrics`:** `epam.evaluation.evaluate_dataset` verbatim — `sub_accuracy`, `r_precision`, `csp_perplexity`, `cross_entropy`, each also sliced `fwr`/`cdr`, with `--per-pcp` writing the per-PCP terms CSV behind every metric — columns `model,pcp_index,region,k,n_sites,r_precision,n_sub_correct,sum_log_site_prob,sum_log_csp`, one row per region (`full`, `fwr`, `cdr`) per filtered PCP; `pcp_index` is the PCP csv's own row index (the same key as the HDF5 `matrix{pcp_index}` groups and the `regions` table — gaps where the engine's filter skipped rows, e.g. FLAIRR's 2,407 filtered PCPs run 2..2797 of 2,798 rows), and the dataset metrics rebuild from the terms as `r_precision` = mean over PCPs with `k > 0`, `sub_accuracy` = `sum(n_sub_correct)/sum(k)`, `cross_entropy` = `-sum(sum_log_site_prob)/sum(n_sites)`, `csp_perplexity` = `exp(-sum(sum_log_csp)/sum(k))`, each within its region — plus the paper's **overlap** with `notebooks/write_overlap_csv.py`'s arithmetic: group `[site, prob, mutation]` by site and sum, then `sum(min(prob, mutation)) / 0.5 / (prob + mutation)`. The raw-offset overlap (`site` = `0..L-1`) is always computed. `--numbering` (an ANARCI csv) adds the IMGT-grouped overlap — homologous positions pool across sequences — and the FWR/CDR region slices at the notebook's CDR bounds `(27,38), (56,65), (104,117)` on float-parsed IMGT site labels, computed through the engine's own `get_numbering_dict` and `get_site_mutabilities_df` (its exclusion rules are never reimplemented). Letter insertions in the ANARCI header (`112A`) are normalized to decimals (`112.1`, rule: A -> .1, B -> .2) on ingest, header only, nothing reordered; a normalized copy is written beside the output and reported, never made silently. The metrics JSON carries `evaluate_dataset`, `overlap_raw_offsets`, `overlap_imgt_grouped` (All + the 7 regions), and the numbering metadata (exclusions with reasons, renames).

**Ranking policy of the benchmark this serves:** r-precision first, then substitution accuracy and CSP perplexity; overlap is reported alongside; cross-entropy is a diagnostic and is never ranked on.

## Using another model as the selection stage

`ThriftyESM_mask` is the Thrifty model combined with a selection stage, with the engine's sigmoid rescaling of the selection ratios
and its own branch-length fit. Which model supplies the ratios is whatever file you pass: ESM-1v, ESM-2, AbLang2, or any other
toolshed model that writes a `matrix`. The engine's names say ESM; the label you give is what the table should carry.

## Reading the prior

The prior's `r_precision` is the WHERE-axis floor: a language model that does not beat it is no better than "this position mutates this often". Its substitution accuracy and CSP perplexity are the corpus-wide substitution matrix's, not anything learned about the sequence. The rates and the matrix are fitted on the corpus's own held-out folds, so the number is that corpus's own floor and is not comparable across corpora without saying so. It carries the branch-length rescaling every masked row carries.

## The numbering (produced outside this tool, by `anarci@1.0.1`)

This tool carries no ANARCI: the numbering image is offline by design and a job runs one image. Produce one CSV per corpus with the toolshed tool `anarci@1.0.1` (ANARCI 2026.2.13.2, HMMER 3.3.2) — heavy chain, `-s imgt -r heavy --use_species human --csv`, one FASTA record per clonal family, id `{sample_id}|{family}|{parent_name}` — and pass that CSV to `metrics --numbering`. Without a numbering this tool computes the raw-offset overlap, which on a human corpus lands about 3.6% high against the paper's IMGT-grouped values; that is the known signature of missing numbering, not a model difference.

Tang and Wyatt numbering was validated mechanically (exclusion rate under 1%, cross-parent consistency 0/200 disagreements, agreement with the bundled reference labels on every family), and their printed overlap was **not** reproduced end to end within this tool's campaign; FLAIRR and RACE were (see the acceptance test below).

## Compute

CPU only. Measured in the identical pinned environment: S5F aaprobs over the full filtered FLAIRR corpus (2,407 PCPs, 1,525 unique parents) took 176 s; over RACE (18,639 PCPs) about 23 CPU-minutes (0.073 s per PCP). `metrics` over a full corpus is tens of seconds. The `ingest` leg's cost is the engine's per-PCP branch-length optimization over the ingested matrix, the same loop `aaprob` runs; its measured full-FLAIRR wall time is in the campaign's P4 record and the build test's record.

## Running it

On a laptop, from the directory holding the inputs:

```bash
podman run --rm -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/epam-eval:1.2.0 \
  epam-eval metrics --aaprob s5f.hdf5 --numbering flairr_H.csv --out s5f.metrics.json
```

On a Slurm cluster with pyxis (CPU partition):

```bash
srun --container-image=ghcr.io#brineylab/toolshed/epam-eval:1.2.0 \
  --container-mounts="$PWD":/work --container-workdir=/work \
  epam-eval ingest --path masked-marginal --npz matrix.npz --parents parents.fasta \
  --pcp pcp.csv --out ablang2.hdf5 --model-name AbLang2
```

## Acceptance test (runs on every build)

`test/run.sh` exercises every command above on committed fixtures cut from a real FLAIRR run: the 40-PCP slice (31 parents, 3,779 residues) for `parents`/`regions`/`ingest`, and the **full filtered FLAIRR corpus (2,407 PCPs) for S5F** — the evaluator's own check, gated at 1% relative against the paper's printed values (S1 Table C: overlap 0.779, r-precision 0.106, substitution accuracy 0.261, CSP perplexity 8.33) with the tool's IMGT numbering fixture. The ingest leg must reproduce the campaign's P4 known answer for the ablang2 slice (tolerance 1e-4 relative; scipy is not a pinned package, so its optimizer may drift the last float digits between builds). The full-FLAIRR prior leg runs twice with the same seed, requires byte-identical npz outputs, and passes the independent out-of-fold audit in `test/check_prior.py`. The selection leg converts the slice's own ablang2 matrix, passes the independent audit in `test/check_selection.py`, and scores both `S5FESM_mask` and `ThriftyESM_mask` through `aaprob --esm-hdf5 ... --label ...`; the labels and complete 40-PCP outputs are asserted, and the small-fixture numbers are not results. The RACE leg and the full-corpus AbLang2 leg live in the campaign's P4 record rather than the build test (a two-corpus test would exceed the 30-minute preemption threshold on every build).

## Gotchas

- Every command prints progress lines and a LAST verdict line `EPAM_EVAL <COMMAND> OK: ...` or `EPAM_EVAL <COMMAND> FAILED: ...`; failures exit nonzero. Set `EPAM_EVAL_TRACEBACK=1` for a traceback on failure.
- `aaprob`'s registry is the engine's, not a general model loader, and being one of the 15 names is not a promise it scores here: `AbLang1`, `AbLang2_mask` and `GCReplaySHM_igh` cannot score in this image as documented above, the ESM-dependent names need their precomputed selection file (which `selection` now makes from any masked-marginal npz), and the two AbLang rows are scored through their own tools' `matrix` command plus this tool's `ingest` — the same route as any model outside the registry. A toolshed model that is not in the 15 names is scored through its own tool's `matrix` command and `ingest`, never by adding it here.
- The engine's `python -m epam.cli` is a silent no-op at this pin (no `__main__` guard); this console script is the interface.
- The overlap region slices keep the notebook's CDR3 lower bound of 104, which differs by one from `epam.oe_plot.is_imgt_cdr`'s 105; both are the paper's own code and are preserved, not reconciled.
- The numbering csv's exclusion rules run inside the engine's `get_numbering_dict`; its `families_excluded` count and per-family reasons are recorded in the metrics JSON so a numbering fault is visible without re-running ANARCI.
- The selection files are float32 on purpose. `selection`'s test is an independent recomputation (`test/check_selection.py`); its
  end-to-end run on small fixtures proves the engine accepts the files, and its numbers are not results.
- The prior's tests include an independent audit (`test/check_prior.py`): it recomputes the out-of-fold fit for a spread of parents with plain loops and compares them to the tool's matrices (max |dp| under 1e-5), and checks that an in-sample fit would differ visibly, so the comparison would fail for a leaking tool.
- The prior has been run on FLAIRR in the pinned environment; the Replay (mouse) numbering path has not been exercised by this tool's tests.
