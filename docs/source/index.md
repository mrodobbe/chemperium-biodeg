# chemperium-biodeg

Predict OECD 301D (closed-bottle) ready biodegradability from a SMILES string, with the two production models of
Dobbelaere et al. (*Environ. Sci. Technol.*, in preparation).

- **Classifier:** the probability that a molecule passes the 60% ready-biodegradability threshold.
- **Degradation regressor:** the predicted fraction degraded after 28 days (0–1).

Both models are 10-member [chemperium](https://github.com/mrodobbe/chemperium) graph-neural-network ensembles that
read only the 2D molecular graph. Prediction needs no LLM and no internet access.

```python
from chemperium_biodeg import score

score(["CCO", "Clc1ccc(Cl)cc1"])[["smiles", "p_cal", "rb", "scale_label", "deg", "reliable"]]
```

```{toctree}
:maxdepth: 2
:caption: User guide

installation
usage
output
caveats
reproducibility
```

```{toctree}
:maxdepth: 2
:caption: Reference

cli
api
citation
```
