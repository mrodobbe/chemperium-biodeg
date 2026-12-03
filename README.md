[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

# chemperium-biodeg

Predict OECD 301D (closed-bottle) ready biodegradability from a SMILES string, with the two production models of
Dobbelaere et al. (*Environ. Sci. Technol.*, in preparation). Prediction needs no LLM and no internet access: both
models are 10-member [chemperium](https://github.com/mrodobbe/chemperium) graph-neural-network ensembles that read
the 2D molecular graph only.

- **Classifier**: probability that a molecule passes the 60% ready-biodegradability threshold.
- **Degradation regressor**: predicted fraction degraded after 28 days (0–1).

## Install

chemperium-biodeg needs Python 3.10 or newer. Install chemperium first, then this package, both from GitHub:

```bash
pip install git+https://github.com/mrodobbe/chemperium.git
pip install git+https://github.com/mrodobbe/chemperium-biodeg.git
```

The order matters. chemperium-biodeg requires chemperium 1.0.6 or newer, which is not on PyPI, so pip cannot find
it by itself. For a much smaller CPU-only PyTorch, install that before both:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Model files

The model weights (about 200 MB) are not in this repository or in the Python package. They are on Zenodo
([10.5281/zenodo.24740692](https://doi.org/10.5281/zenodo.24740692)), together with the LLM descriptions from which
the models were distilled. The first prediction downloads the weights to your user cache, once. To download them
ahead of time, for example before going offline:

```bash
chemperium-biodeg fetch
```

Set `CHEMPERIUM_BIODEG_OFFLINE=1` to stop the package from downloading anything.

To use a copy of the model files elsewhere on disk, point `CHEMPERIUM_BIODEG_MODELS` (or the `model_dir` argument,
`--model-dir` on the command line) at the folder that contains `paper_model_2026-11-02/` and
`regressor_2026-11-03/`.

Every file is checked against its SHA-256 before it is loaded. To run the check by itself:

```bash
chemperium-biodeg verify
```

## Use

```python
from chemperium_biodeg import score

df = score(["CCO", "Clc1ccc(Cl)cc1", "CC(C)(C)c1ccc(O)cc1"])
df[["smiles", "p_cal", "rb", "scale_label", "deg", "reliable"]]
```

```bash
chemperium-biodeg score molecules.csv -o predictions.csv     # SMILES column: isosmiles, smiles or SMILES
chemperium-biodeg score --smiles CCO "Clc1ccc(Cl)cc1"
```

For repeated calls, create a `BiodegPredictor()` once and call `.score()`. The gate cut-offs and scale boundaries
are configurable (`Gate`, `Scale`).

## Output columns

One row per input SMILES, in input order. Rows that cannot be scored are kept, with empty predictions.

| Column | Meaning |
|---|---|
| `smiles` | the input SMILES |
| `canonical_smiles` | RDKit canonical isomeric SMILES |
| `status` | `ok`, `invalid_smiles`, `skipped_bond_limit` (≥ 120 bonds after adding hydrogens, which the graph models cannot handle) or `failed_featurization` |
| `p_raw`, `sigma` | classifier ensemble mean probability and member standard deviation |
| `rb` | ready biodegradable: `p_raw >= 0.6534`, the MCC-optimal out-of-fold threshold |
| `p_cal` | Platt-calibrated P(RB). Raw 0.6534 corresponds to 0.355 |
| `s_nn` | nearest-neighbour Tanimoto similarity to the training set (Morgan, radius 2, 2048 bits) |
| `margin` | `abs(p_raw - 0.5)` |
| `reliable` | reliability gate: `sigma <= 0.15`, `s_nn >= 0.50` and `margin >= 0.30` |
| `deg`, `deg_sigma` | regressor: predicted fraction degraded (ensemble mean, clipped to 0–1) and member standard deviation |
| `deg_show` | whether `deg` is meaningful for this molecule (scale C, D or E; see below) |
| `scale`, `scale_label` | five-step scale, A–E (below) |
| `in_training_set`, `in_distillation_set` | the molecule (canonical isomeric SMILES) is in the 595-molecule training set / the 115,000-molecule distillation set. `in_distillation_set` is empty when the optional file `distill_set_smiles.txt` is absent |

### Five-step scale

| Step | Label | Rule |
|---|---|---|
| A | Very likely RB | `p_cal >= 0.70` |
| B | Likely RB | `0.355 <= p_cal < 0.70` |
| C | Borderline | `p_cal < 0.355` and `deg >= 0.35` |
| D | Partly degradable | `p_cal < 0.355` and `0.10 <= deg < 0.35` |
| E | Very likely NRB (persistent) | `p_cal < 0.355` and `deg < 0.10` |

## Read before using the numbers

- **`p_cal` depends on the population.** The calibrator was fitted on the training data, of which 19.5% is
  readily biodegradable. On a set with a very different share of RB molecules it is biased (on a 50%-RB panel it
  under-predicts). The ranking, and so the AUC, is unaffected.
- **`deg` is only informative for molecules the classifier calls not readily biodegradable.** Its typical error
  in cross-validation is about 12 percentage points in the 5–50% range, and it cannot rank molecules above 60%.
  Use it where `deg_show` is true.
- **`deg_sigma` is too small as a standard deviation.** In cross-validation, |error| ≤ 2σ held for only 63% of
  predictions. Report it as a relative uncertainty, not as ± σ.
- **The gate cut-offs were not re-derived for these models.** Treat `reliable` as a screening flag and adjust `Gate`
  for your use.
- **Large molecules are not scored.** Molecules with 120 or more bonds after adding hydrogens (large siloxanes,
  phospholipids, some oligomers) get the status `skipped_bond_limit`.
- **Training-set molecules** (`in_training_set`) get predictions from models that have seen them, so these are not
  independent estimates.

## Reproducing the paper's predictions

The tests compare the package with the models' own training-time outputs on the 50-molecule external test set,
which they match to within 1e-6. They also check the threshold, the calibrator and the scale. Run them from a
checkout of this repository (the tests are not in the wheel), with `CHEMPERIUM_BIODEG_MODELS` set to the model
folder:

```bash
git clone https://github.com/mrodobbe/chemperium-biodeg.git
cd chemperium-biodeg
pip install ".[test]"
CHEMPERIUM_BIODEG_MODELS=/path/to/models pytest
```

Without the model files, the tests that need them are skipped and the others still run.

The paper's results were produced with chemperium 1.0.5. Of the changes in chemperium 1.0.6, only one touches
these models: saved binary models are now loaded with the sigmoid output they were trained with. The predictions
are identical, which the test above confirms.

## Repository layout

| Folder | Holds |
|---|---|
| `src/chemperium_biodeg/` | the package, with the training set (`data/training_set.csv`) and the SHA-256 of every model file (`data/models.json`) |
| `tests/` | the tests and their reference data |
| `docs/` | the documentation (Sphinx; `pip install ".[doc]"`, then `sphinx-build -b html docs/source docs/_build/html`) |
| `tools/` | maintainer scripts that are not installed: `build_registry.py` rebuilds the two data files from the model folders, and `describe.py` writes LLM text descriptions of molecules to a CSV column |

## Licence and citation

Code: MIT ([LICENSE](LICENSE)). Model weights: CC BY 4.0.

The paper describing the models is in preparation. Its citation will be added here on publication. The model files
and the LLM descriptions are archived on Zenodo: https://doi.org/10.5281/zenodo.24740692
chemperium-biodeg is built on chemperium:

Dobbelaere, M.R., Lengyel, I., Stevens, C.V. et al. Geometric deep learning for molecular property predictions with
chemical accuracy across chemical space. *J Cheminform* **16**, 99 (2024). https://doi.org/10.1186/s13321-024-00895-0
