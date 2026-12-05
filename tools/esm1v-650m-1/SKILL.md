---
name: esm1v-650m-1
description: "ESM-1v member 1, a 650M protein language model: pseudo-log-likelihoods, per-sequence embeddings, masked-position infilling, categorical-Jacobian contact maps, and per-position amino-acid matrices for protein sequences. Reach for this member of ESM-1v's five-model ensemble for a sequence score, an embedding, residue-residue contacts, or each position's full 20-amino-acid probability distribution when a structure is not needed, and for sequences up to 1022 residues."
metadata:
  version: 1.0.0
---
# esm1v-650m-1

Image: `ghcr.io/brineylab/toolshed/esm1v-650m-1:1.0.0`

ESM-1v member 1 of the separately trained ensemble of five (`facebook/esm1v_t33_650M_UR90S_1`, now served as `biohub/esm1v_t33_650M_UR90S_1`, 33 layers, 1280-dimensional), run through `transformers`. Its `EsmForMaskedLM` checkpoint is pinned at revision `8bfdb1892536cc77bd0760b9c25ddced2cd0b4c8`. The weights are in the image; it needs no network. Its commands and file layout are those of `esm1b-650m`.

## Commands

```bash
esm1v pll --in seqs.fasta --out pll.tsv
esm1v embed --in seqs.fasta --out emb.npz
esm1v fill --in masked.fasta --out filled.fasta
esm1v contacts --in seqs.fasta --out contacts.npz
esm1v matrix --in seqs.fasta --out matrix.npz
```

Each takes `--device cuda` or `--device cpu`; the default is the GPU when one is visible.

## Inputs and outputs

- **In:** FASTA, one or more protein sequences in the 20 standard residues. The first word of each header is the sequence's id. For `fill`, write `<mask>` at each position to infill (`MKTAY<mask>AKQR`).
- **`pll`:** a TSV with a header line and columns `id`, `pll`. The pseudo-log-likelihood: each position masked in turn and the natural log-probability of the true residue there, summed over the sequence. It is negative; closer to 0 is more likely under the model. It grows in magnitude with length, so divide by length to compare sequences of different lengths.
- **`embed`:** an `.npz` with `ids` (strings, in input order) and `embeddings` (float32, shape `(n, 1280)`): the last layer, mean-pooled over residues (`<cls>` and `<eos>` excluded). Read it with `numpy.load`.
- **`fill`:** FASTA with the same ids, each `<mask>` replaced by the most likely of the 20 standard residues, all masks predicted in one pass.
- **`contacts`:** an `.npz` holding one `(L, L)` float32 array per id, the contact score map `oplm` computes from the categorical Jacobian (oplm commit `704e01f`, `src/oplm/eval/metrics/categorical_jacobian.py`): every residue substituted with each of the 20 canonical amino acids in oplm's order (no masking, the wild type included), the logit deltas from the unmasked sequence form an `(L, 20, L, 20)` tensor, which is centered over all four axes, symmetrized, reduced to `(L, L)` by the square root of the sum of squares over the two amino-acid axes, zeroed on the diagonal, APC-corrected, and symmetrized. The forward pass runs in bf16; the Jacobian and the reduction are fp32. `contacts` takes only the 20 canonical residues, and the model takes at most 1022 of them.
- **`matrix`:** an `.npz` with `ids` (strings, in input order), `amino_acids` (the 20 standard residues in the fixed order `ACDEFGHIKLMNPQRSTVWY`), and one float32 `(L, 20)` array per id. Row `i` is sequence position `i + 1` in FASTA order, with that residue masked and every other position unmodified. Its columns hold natural log-probabilities, normalized over exactly those 20 columns by `log_softmax`; each row exponentiates to 1. The true-residue entry therefore sits slightly above `pll`'s full-vocabulary log-probability by the mass the model places off the 20 standard residues (special and rare tokens; measured on the 64-parent test batch below). `matrix` takes only the 20 standard residues and the model's 1022-position limit; ids must be unique. It runs in fp32 and prints its own timing lines (`model_load_seconds=`, `compute_seconds=`, `residues_per_second=`, `peak_gpu_memory_gib=`); no other command prints anything.

## Compute

One GPU, any of the cluster's, with NVIDIA driver 580 or newer (the image is CUDA 13); about 7 GB of GPU memory at the longest sequence. `pll` and `matrix` each cost one forward pass per residue, 32 masked copies at a time; `embed` and `fill` are one pass per sequence; `contacts` costs 20 forward passes per residue plus one, 20 substituted residues at a time, so its cost grows with the square of the length: about 2 s on a 76-residue sequence (1.4 GB of GPU memory) and about 4 min at 818 residues, extrapolated on that square law, where the fp32 Jacobian alone is 1.1 GB. The first command on a machine also assembles the image's twenty weight chunks into one verified checkpoint under `/tmp` (2.6 GB, cached there for the next run); loading the model adds about 5 s to each command after that. A few short sequences are fine on CPU.

The test records the `matrix` command's own rate on its 64-parent, 7,828-residue fixture. Its verification runs separately afterward, so model loading and every float64 verification pass are excluded from `residues_per_second`.

## Running it

On a laptop, from the directory holding `seqs.fasta` (drop `--device` without a GPU):

```bash
podman run --rm --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/esm1v-650m-1:1.0.0 esm1v pll --in seqs.fasta --out pll.tsv
```

On a Slurm cluster with pyxis:

```bash
srun --gres=gpu:1 --container-image=ghcr.io#brineylab/toolshed/esm1v-650m-1:1.0.0 \
  --container-mounts="$PWD":/work --container-workdir=/work esm1v contacts --in seqs.fasta --out contacts.npz
```

## Gotchas

- The mask token is `<mask>`, lowercase as written; other residue letters are case-insensitive.
- A sequence longer than 1022 residues is refused, naming it; the model has 1024 positions. `contacts` and `matrix` refuse a sequence holding anything but the 20 standard residues, naming them.
- With an NVIDIA driver older than 580 the GPU is not usable and the default device falls back to CPU, many times slower; `--device cuda` then fails rather than fall back.
- Sequences run one at a time: a large FASTA through `pll`, `contacts` or `matrix` is one or 20 passes per residue, so submit it as a job, not an interactive `srun`.
- `fill` predicts all masks at once, each without seeing the others' predictions.
- The weights ship as twenty sha256-verified 128 MiB chunks (the checkpoint is pinned twice: per chunk at build, whole at load); the first command assembles them into a 2.6 GB checkpoint cached under `/tmp`, so a node needs that much root-disk room once.
- `contacts`'s test compares its map to a reference computed once with oplm's own `compute_categorical_jacobian` and `categorical_jacobian_to_contact_map` at commit `704e01f` on the same weights in bf16 (`test/contacts-reference.npz`, recorded by run `a719d4bd-8802-48b3-9ac0-bbb3e754206b` with this image's torch and transformers versions, beside the fixture `test/contacts.fasta`, whose 76-residue ubiquitin crosses the mutation-batch threshold many times over: 1,520 substitutions at 20 per forward pass). The check is exact symmetry plus a numerical tolerance: Pearson r >= 0.98 over the map and >= 0.8 top-L long-range overlap (pairs with |i - j| >= 24, oplm's long-range separation).
- `matrix`'s test runs the command on the bundled real 64-parent batch (`test/flairr_parents.fasta`, 7,828 residues), then checks every entry against an independent unbatched float64 reference: 7,828 separate masked forward passes, positions and columns derived from the tokenizer directly, sharing no code with the wrapper's batching loop. It requires max per-entry probability delta < 1e-5 and prints that delta, per-residue off-vocabulary mass, and mean true-residue log-probability beside the uniform value of about -3.00. Three short sequences additionally exercise `matrix` beside `pll`, `embed`, and `fill`; the small fixture does not replace the 64-parent proof.
- Original-checkpoint comparison, for the record rather than this test suite: both implementations were compared on CPU with one masked forward pass per residue, using full-vocabulary log-softmax and the 20 standard columns in `ACDEFGHIKLMNPQRSTVWY` order on parents `p0020` and `p0021` (115 residues each). Maximum absolute log-probability differences were **1.2397766e-05** on `p0020` (mean absolute difference 1.9517970e-06) and **1.1920929e-05** on `p0021` (mean absolute difference 2.0459039e-06), overall **1.2397766e-05**, below 1e-04. Neither `fair-esm` nor its original checkpoint is shipped in this image.
- The checkpoint repository has no model-card text or separate license declaration. The official Meta ESM code repository (`facebookresearch/esm`, now redirected to the Biohub ESM archive) is MIT-licensed. The upstream `LICENSE` is shipped beside the weights at `/opt/model/LICENSE`, committed in `model/`.
