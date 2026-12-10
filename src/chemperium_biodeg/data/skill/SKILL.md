---
name: chemperium-biodeg
description: Predict OECD 301D (closed-bottle) ready biodegradability of organic molecules from SMILES with the chemperium-biodeg Python package, and report the result with its caveats. Use when the user asks whether a molecule or a list of molecules is readily biodegradable, biodegradable or persistent, asks for a biodegradability screen of a CSV, Excel, SDF or SMILES file, mentions OECD 301D, the closed-bottle test or chemperium-biodeg, or wants to compare candidate molecules (solvents, surfactants, monomers, intermediates) on biodegradability.
---

# chemperium-biodeg

chemperium-biodeg predicts the outcome of the OECD 301D closed-bottle test from a SMILES string. Two 10-member
graph-neural-network ensembles read the 2D molecular graph:

- a **classifier**: the probability that the molecule passes the 60% ready-biodegradability threshold;
- a **regressor**: the predicted fraction degraded after 28 days (0–1).

Prediction runs locally and needs no LLM. The predictions are a screen. They do not replace a measured test and are
not a regulatory result; say so when the user's question is about registration or compliance.

## 1. Get SMILES

The package accepts SMILES only. It does not resolve names or CAS numbers; these come back as `invalid_smiles`.

- If the user gives names or CAS numbers, convert them to SMILES yourself, show the SMILES you used next to each
  name, and ask the user to confirm any structure you are not sure of (isomers, salts, trade names, mixtures).
- Keep stereochemistry if the user gave it.
- A SMILES containing `.` is a salt or a mixture. The models were trained on single-fragment molecules. Pass
  `--desalt` / `desalt=True` to score the largest fragment, and tell the user that the counterion was dropped.

## 2. Check the installation

```bash
chemperium-biodeg --help
```

If the command is missing, install the package into the environment the user works in (Python 3.10 or newer):

```bash
pip install chemperium-biodeg            # add [excel] to read and write .xlsx
```

This pulls in PyTorch through chemperium. Ask before installing into an environment you did not create.

The model weights (about 200 MB) are downloaded from Zenodo to the user cache on the first prediction, once. Tell
the user before the first run triggers the download. `chemperium-biodeg doctor` checks the installation, fetches
the weights and scores two molecules; run it when anything fails. If `CHEMPERIUM_BIODEG_OFFLINE=1` is set or there
is no network, the weights must already be on disk: point `CHEMPERIUM_BIODEG_MODELS` or `--model-dir` at the folder
that contains `paper_model_2026-11-02/` and `regressor_2026-11-03/`.

## 3. Run

A few molecules:

```bash
chemperium-biodeg score --smiles CCO "Clc1ccc(Cl)cc1" --full -o predictions.csv
```

A file (`.csv` with comma or semicolon, `.tsv`, `.xlsx`, `.sdf`, `.smi`, `.txt`):

```bash
chemperium-biodeg score molecules.csv -o predictions.csv
chemperium-biodeg score molecules.xlsx -o predictions.xlsx --smiles-column SMILES
```

- The SMILES column is detected when it is named `isosmiles`, `smiles`, `canonical_smiles`, `smi` or
  `structure_smiles`; otherwise pass `--smiles-column`.
- The other input columns are copied to the output; `--drop-columns` leaves them out.
- Without `-o` the table goes to stdout. Quote SMILES on the command line.
- The default output is the summary view. `--full` adds the diagnostic columns (`p_raw`, `p_cal`, `sigma`, `s_nn`,
  `deg_sigma`, ...). Use `--full` when you need to explain why a prediction is or is not reliable.
- Write to a new file. Do not overwrite the user's input file.

From Python:

```python
from chemperium_biodeg import BiodegPredictor, safe_view, score

df = score(["CCO", "Clc1ccc(Cl)cc1"])      # all columns, one row per input, input order
safe_view(df)                               # summary view, deg blanked where it is not meaningful

predictor = BiodegPredictor()               # for repeated calls: loads the models once
df = predictor.score(smiles_list, desalt=True)
```

## 4. Read the output

One row per input, in input order. Rows that cannot be scored are kept with empty predictions.

| Column | Meaning |
|---|---|
| `status` | `ok`, `invalid_smiles`, `skipped_bond_limit` (120 or more bonds after adding hydrogens) or `failed_featurization` |
| `rb` | predicted readily biodegradable (true/false) |
| `p_cal` | calibrated probability of ready biodegradability |
| `scale`, `scale_label` | five-step scale A–E, below |
| `deg` | predicted fraction degraded after 28 days; meaningful only for scale C, D and E (`deg_show`) |
| `reliable` | reliability gate: the ensemble agrees (`sigma <= 0.15`), a similar training molecule exists (`s_nn >= 0.50`) and the classification is clear (`abs(p_raw - 0.5) >= 0.30`) |
| `in_training_set` | the molecule is one of the 595 training molecules |
| `warnings` | plain-English flags for that row |

| Step | Label | Rule |
|---|---|---|
| A | Very likely RB | `p_cal >= 0.70` |
| B | Likely RB | `0.355 <= p_cal < 0.70` |
| C | Borderline | `p_cal < 0.355` and `deg >= 0.35` |
| D | Partly degradable | `p_cal < 0.355` and `0.10 <= deg < 0.35` |
| E | Very likely NRB (persistent) | `p_cal < 0.355` and `deg < 0.10` |

RB is readily biodegradable, NRB is not readily biodegradable.

## 5. Report

Give, for each molecule: the SMILES that was scored, the scale step with its label, whether the prediction passed
the reliability gate, and the text of `warnings`. For many molecules, give a table and a count per scale step.

Rules for the numbers:

- Call the result a prediction for the OECD 301D closed-bottle test. Do not extend it to other tests, to inherent
  or ultimate biodegradability, or to environmental half-lives.
- Report `deg` only for scale C, D and E. For A and B, say that the molecule is predicted to pass the 60% threshold
  and give no percentage: the regressor cannot rank molecules above 60%.
- `deg` has a typical error of about 12 percentage points in the 5–50% range. Round it accordingly.
- Do not present `deg_sigma` as ± σ; it is too small for that. Give it, if at all, as a relative uncertainty.
- `p_cal` was calibrated on a set in which 19.5% of the molecules are readily biodegradable. On a set with a very
  different share it is biased, while the ranking stays valid. Prefer the scale step over the bare probability.
- When `reliable` is false, say which condition failed (it is in `warnings`) and present the result as tentative.
  The gate is a screening flag, not a guarantee.
- When `in_training_set` is true, say that the models have seen this molecule, so the prediction is not an
  independent estimate.
- For `invalid_smiles`, `skipped_bond_limit` and `failed_featurization`, say that the molecule was not scored and
  why. Do not substitute your own estimate.
- Do not invent a mechanistic explanation for a prediction. The models give no attribution. If the user asks why,
  you may discuss general structure–biodegradability knowledge, marked as your own reasoning and not model output.

## Reference

- Documentation: https://chemperium-biodeg.readthedocs.io
- Source: https://github.com/mrodobbe/chemperium-biodeg
- Model files: https://doi.org/10.5281/zenodo.24740692
- Code: MIT. Model weights: CC BY 4.0.
