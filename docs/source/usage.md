# Usage

## Python

```python
from chemperium_biodeg import score

df = score(["CCO", "Clc1ccc(Cl)cc1", "CC(C)(C)c1ccc(O)cc1"])
```

{func}`~chemperium_biodeg.score` loads both ensembles on the first call and keeps them for later calls. To control
loading, or to use your own cut-offs, create a {class}`~chemperium_biodeg.BiodegPredictor` yourself:

```python
from chemperium_biodeg import BiodegPredictor, Gate, Scale

predictor = BiodegPredictor("/path/to/models", gate=Gate(max_sigma=0.10), scale=Scale())
df = predictor.score(smiles_list)
raw = predictor.predict_raw(smiles_list)    # ensemble mean and standard deviation only
```

On a laptop CPU, loading takes about 10 s and scoring about 0.15 s per molecule. The first call takes about a minute
longer, because it builds an index of the distillation set and saves it in the cache folder.

The output has one row per input SMILES, in input order, including duplicates and SMILES that cannot be scored.
Each unique molecule is predicted once. See {doc}`output` for the columns.

## Command line

```bash
chemperium-biodeg score molecules.csv -o predictions.csv
chemperium-biodeg score molecules.csv --smiles-column SMILES --keep-columns -o predictions.csv
chemperium-biodeg score --smiles CCO "Clc1ccc(Cl)cc1"
```

Without `--smiles-column`, the first of `isosmiles`, `smiles` or `SMILES` in the file is used. `--keep-columns`
appends the input file's other columns to the output. Without `-o`, the CSV is written to standard output. All
options are listed in {doc}`cli`.
