---
name: ablang2
description: "AbLang2 antibody language model: pseudo-log-likelihoods, per-sequence embeddings, masked infilling, and per-position amino-acid matrices for paired, heavy-only, or light-only antibodies. Reach for it to score, embed, or infill antibody chains, or to compute their per-position mutation profiles."
metadata:
  version: 1.0.13
---
# ablang2

Image: `ghcr.io/brineylab/toolshed/ablang2:1.0.13`

AbLang2 paired (`ablang2` 0.2.1; Zenodo record `10185169`, the `ablang2-weights.tar.gz` published there) with 480-dimensional representations. The caller supplies heavy and light sequence FASTAs and may provide either chain alone. The tool constructs the model's own input representation. Weights are in the image, and no network is needed.

## Commands

```bash
ablang2 pll --heavy h.fasta --light l.fasta --out pll.tsv
ablang2 embed --heavy h.fasta --light l.fasta --out emb.npz
ablang2 fill --heavy masked-h.fasta --light masked-l.fasta --out filled.fasta
ablang2 matrix --heavy h.fasta --light l.fasta --out matrix.npz
```

Each takes `--device cuda` or `--device cpu`; the default is the GPU when one is visible. The same four commands accept paired, heavy-only, and light-only input as described below.

## Inputs and outputs

- **In:** two FASTAs, heavy chains under `--heavy` and light chains under `--light`, matched by sequence id (the first word of each header). Ids must be unique, and records with mismatched ids are refused. Sequences contain the 20 standard amino acids; `fill` accepts `<mask>` (or upstream's `*`) at positions to infill. Paired input is always heavy first, light second, encoded as `<heavy>|<light>`. The separator is `|`, vocabulary token id 25, a special token excluded from scoring and pooling.
- **`pll`:** TSV with header `id`, `pll`. Each present amino acid is masked in turn; the natural log-probability of its true residue is summed over all residues present. Negative values closer to zero are more likely. Divide by residue count to compare different lengths; upstream's mean equals this sum divided by residue count.
- **`embed`:** `.npz` with `ids` in heavy-file order and `embeddings`, float32 `(n, 480)`: AbLang2's last-layer hidden states mean-pooled over all present 20-standard-residue positions (separators, chain boundary tokens, and masks excluded).
- **`fill`:** FASTA with one record per input record, in heavy-file order. Every mask is replaced independently by the highest-probability standard amino acid from the full formatted antibody input (AbLang2's `<mask>` is represented as `*` in its vocabulary). Non-mask residues and the empty-chain side are preserved.
- **`matrix`:** `.npz` with `ids`; `amino_acids`, the 20-element column order `ACDEFGHIKLMNPQRSTVWY`; and one float32 `(L, 20)` array per id. Each present amino acid is masked independently, with all other positions unmodified; the entries are natural log-probabilities of all 20 standard amino acids at that position. Logits are normalized over the reported 20 standard amino acids. There are no chain-boundary or separator rows.

The `fill` input fixtures exercise both lowercase `<mask>` and upstream's `*`. The output is the heavy sequence, `|`, then the light sequence; it does not include the chain boundary tokens. For single-chain input this separator is retained, so the layout is `HEAVY|` for heavy-only and `|LIGHT` for light-only.

### Single-chain input (heavy-only or light-only)

Supply both FASTA arguments as usual, but give the missing chain a record with the same id and an empty sequence: put its `>id` header in its FASTA with no residue lines after it. For heavy-only, put the heavy sequence in `--heavy` and that empty record in `--light`; for light-only, put the empty record in `--heavy` and the light sequence in `--light`. A record for which both chains are empty is refused, as are mismatched ids.

The empty sequence reproduces upstream's missing-chain convention. Its [pretrained-module notebook](https://github.com/oxpig/AbLang2/blob/main/notebooks/pretrained_module.ipynb) says: "Each record (antibody) needs to be a list with the VH as the first element and the VL as the second. If either the VH or VL is not known, leave an empty string." The [AbLang2 paper, section 2.4](https://www.biorxiv.org/content/10.1101/2024.02.02.578678v1.full-text), says: "The model was then pre-trained on unpaired sequences for 200,000 steps and subsequently fine-tuned for 10,000 steps on paired sequences." Its abstract also says: "AbLang-2 is trained on both unpaired and paired data, and is freely available." These are the training and interface reasons both single-chain directions are supported; an empty chain is not replaced by the other chain or by padding residues.

For a lone chain, the commands return:

- `pll`: the summed natural log pseudo-log-likelihood over that chain's residues only;
- `embed`: the `(1, 480)` mean-pooled residue representation of that chain;
- `fill`: the infilled chain in the layout above, with the absent chain left empty;
- `matrix`: a `(chain_length, 20)` matrix for only that chain, in input-residue order.

For paired `matrix`, rows are heavy residue 1 through heavy residue end, then light residue 1 through light residue end, each in input order. Heavy-only retains only the heavy ordering, and light-only starts with light residue 1; there is no separator row. Single-chain predictions use a different token context and **single-chain scores are not comparable to paired scores**; do not treat their different PLL sums as a paired-versus-unpaired ranking.

The tests call upstream `pretrained([[heavy, light]], mode='pseudo_log_likelihood')`, `pretrained([[heavy, '']], mode='pseudo_log_likelihood')`, and `pretrained([['', light]], mode='pseudo_log_likelihood')`. Upstream returns a mean; each mean multiplied by the number of present residues must agree with the tool's PLL sum within 0.02 nats. Single-chain matrix rows are compared with `pretrained(...)([heavy, ''], mode='likelihood', stepwise_masking=True)` and `pretrained(...)(['', light], mode='likelihood', stepwise_masking=True)`, selecting the present chain's residue logits and softmaxing the 20 amino-acid columns, within 2e-5 per probability entry. Single-chain embeddings are cross-checked against upstream's `rescoding` residue representations pooled over the same residues, and `fill` predictions against upstream's unstepwise `likelihood` logits at masked residue positions. The test also requires each single-chain matrix to differ from the corresponding chain rows in the paired matrix, catches an implementation that silently includes the other chain, and checks refusal of a neither-chain record and mismatched ids.

## Compute

One NVIDIA GPU with driver 580 or newer (CUDA 13 image). The tool loads a 166.15 MB weight archive (166,154,117 bytes) and keeps fp32 weights. `matrix` and `pll` each cost one forward pass per present residue; sequences are scored one record at a time in batches of 32 positions. `embed` and `fill` require one forward pass per record. Measured on one NVIDIA B200 for the 233-residue fixture, compute seconds / peak allocated memory were: `pll` 0.485 s / 0.546 GiB (480.127 residues/s); `embed` 0.266 s / 0.218 GiB (875.568 residues/s); `fill` 0.308 s / 0.218 GiB (755.880 residues/s); `matrix` 0.762 s / 0.546 GiB (305.907 residues/s). Model loads took 0.512–0.626 s. An empty chain contributes no residues, so single-chain `matrix`/`pll` cost one forward pass per present residue at the same per-residue rate. These measurements exclude the independent reference check; see the committed hardware test record.

## Running it

On a laptop, from the directory holding the FASTAs (drop `--device` without a GPU):

```bash
podman run --rm --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/ablang2:1.0.13 ablang2 matrix --heavy h.fasta --light l.fasta --out matrix.npz
```

On a Slurm cluster with pyxis:

```bash
srun --gres=gpu:1 --container-image=ghcr.io#brineylab/toolshed/ablang2:1.0.13 \
  --container-mounts="$PWD":/work --container-workdir=/work ablang2 pll --heavy h.fasta --light l.fasta --out pll.tsv
```

## Gotchas

- The 233-residue paired fixture is upstream's example heavy/light pair (121 heavy and 112 light residues). It crosses the wrapper's 32-mask batching threshold seven times; the heavy-only and light-only fixtures cross it four times. All four commands run on paired, heavy-only, and light-only forms of that record. Paired and single-chain PLL means come from independent `pseudo_log_likelihood` calls on upstream's own chain arrays; matrix-row normalization and true-residue sums must reproduce the tool's PLL values.
- Upstream `ablang2 0.2.1`'s `pretrained.py:add_extra_tokens` and `models/ablang2/tokenizers.py:ABtokenizer.encode` both build `f"<{heavy}>|<{light}>"` and strip `<>`, so an empty chain contributes no residues. Heavy-only is `<HEAVY>|`; light-only is `|<LIGHT>` in the token representation (a start boundary token still precedes the light residues). The tool uses the identical string, keeping heavy first and light second, so callers never supply a string with chains swapped. `tokenizers.py` sets `sep_token = aa_to_token['|']` and `models/ablang2/vocab.py` maps `|` to 25.
- The matrix token-sensitivity checks compare heavy-only rows against the paired matrix's leading heavy rows and light-only rows against the paired matrix's trailing light rows. They must differ by more than 0.001 in at least one probability entry, besides matching upstream within the stated tolerance.
- There is no learned maximum sequence length in this rotary-embedding model. The fixture measures short paired and single-chain behavior rather than claiming an unbounded-input guarantee; memory and attention cost grow with total input length.
- The comparisons use the same `0.2.1` package source and pinned weights but upstream's own input formatting, reductions, and models' residue outputs. CPU and GPU arithmetic can differ by small floating-point tolerances.
- Weights redistribution is permitted by Zenodo record `10185169`'s **BSD-3-Clause-Clear** license and the upstream AbLang2 repository's BSD 3-Clause license. The upstream code `LICENSE` and the weights' BSD-3-Clause-Clear text are shipped beside the weights at `/opt/ABLANG-paired/LICENSE` and `/opt/ABLANG-paired/LICENSE.weights`; no credential is needed or stored.
