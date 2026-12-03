"""Maintainer tool: build the package's data files from the two production model folders.

Writes
  src/chemperium_biodeg/data/models.json      sha256 of every model file the package loads
  src/chemperium_biodeg/data/training_set.csv the 595 fine-tuning molecules (SMILES + labels only)

    python tools/build_registry.py [models_dir]
"""
import csv
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "src", "chemperium_biodeg", "data")

CLASSIFIER = "paper_model_2026-11-02"
REGRESSOR = "regressor_2026-11-03"
EXCLUDE = {"failed_molecules.txt"}          # by-product of chemperium runs before 1.0.6, not a model file
OPTIONAL = {"distill_set_smiles.txt"}       # only needed for the in_distillation_set flag
EXTRA = {CLASSIFIER: ["calibrator.json", "oof_threshold.json", "distill_set_smiles.txt"], REGRESSOR: []}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_entry(root, name):
    folder = os.path.join(root, name)
    files = {}
    for fn in sorted(os.listdir(os.path.join(folder, "ensemble"))):
        if fn not in EXCLUDE:
            files[f"ensemble/{fn}"] = sha256(os.path.join(folder, "ensemble", fn))
    for fn in EXTRA[name]:
        files[fn] = sha256(os.path.join(folder, fn))
    return {"folder": name, "files": files, "optional": sorted(f for f in files if f in OPTIONAL)}


def main(root):
    # keep the published archive (Zenodo URL, sha256, DOI) of the current registry
    old = os.path.join(DATA, "models.json")
    archive = {"url": None, "sha256": None, "doi": None}
    if os.path.exists(old):
        with open(old, encoding="utf-8") as f:
            archive = json.load(f).get("archive", archive)
    registry = {
        "release": "2026-11",
        "archive": archive,
        "classifier": model_entry(root, CLASSIFIER),
        "regressor": model_entry(root, REGRESSOR),
    }
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, "models.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(registry, f, indent=1)
        f.write("\n")

    src = os.path.join(root, CLASSIFIER, "leu_full_clean.csv")
    with open(src, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(DATA, "training_set.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["isosmiles", "biodegradation", "ready_biodegradable"])
        for r in rows:
            w.writerow([r["isosmiles"], r["biodegradation"], int(float(r["OECD 301D closed-bottle biodegradability"]))])
    n_files = sum(len(registry[k]["files"]) for k in ("classifier", "regressor"))
    print(f"models.json: {n_files} files; training_set.csv: {len(rows)} molecules")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "models"))
