"""Command line: ``chemperium-biodeg score | verify | fetch``."""

from __future__ import annotations

import argparse
import sys

import pandas as pd


def _score(args: argparse.Namespace) -> int:
    from .scoring import BiodegPredictor

    if args.smiles:
        smiles = args.smiles
        extra = None
    else:
        df = pd.read_csv(args.input)
        col = args.smiles_column or next((c for c in ("isosmiles", "smiles", "SMILES") if c in df.columns), None)
        if col is None or col not in df.columns:
            print(f"error: no SMILES column found in {args.input} (use --smiles-column)", file=sys.stderr)
            return 2
        smiles = df[col].astype(str).tolist()
        extra = df.drop(columns=[col]) if args.keep_columns else None

    out = BiodegPredictor(args.model_dir, chunk_size=args.chunk_size).score(smiles)
    if extra is not None:
        out = pd.concat([out, extra.reset_index(drop=True)], axis=1)
    if args.output:
        out.to_csv(args.output, index=False)
        counts = out["status"].value_counts().to_dict()
        print(f"{len(out)} rows -> {args.output} ({', '.join(f'{k}: {v}' for k, v in counts.items())})")
    else:
        out.to_csv(sys.stdout, index=False)
    return 0


def _verify(args: argparse.Namespace) -> int:
    from .models import resolve_model_dir, verify

    present = verify(args.model_dir)
    print(f"OK: {resolve_model_dir(args.model_dir)}")
    for name, ok in present.items():
        print(f"  optional {name}: {'present' if ok else 'absent'}")
    return 0


def _fetch(args: argparse.Namespace) -> int:
    from .models import fetch

    print(f"models in {fetch(args.dest, url=args.url, force=args.force)}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="chemperium-biodeg",
                                description="OECD 301D ready-biodegradability predictions from SMILES.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("score", help="score SMILES from a CSV file or the command line")
    src = s.add_mutually_exclusive_group(required=True)
    src.add_argument("input", nargs="?", help="CSV file with a SMILES column")
    src.add_argument("--smiles", nargs="+", help="SMILES strings")
    s.add_argument("-o", "--output", help="output CSV (default: stdout)")
    s.add_argument("--smiles-column", help="SMILES column name (default: isosmiles, smiles or SMILES)")
    s.add_argument("--keep-columns", action="store_true", help="append the input's other columns")
    s.add_argument("--model-dir", help="folder with the model files (default: $CHEMPERIUM_BIODEG_MODELS or cache)")
    s.add_argument("--chunk-size", type=int, default=5000)
    s.set_defaults(func=_score)

    v = sub.add_parser("verify", help="check the model files against their registered SHA-256")
    v.add_argument("--model-dir")
    v.set_defaults(func=_verify)

    f = sub.add_parser("fetch", help="download the published model files")
    f.add_argument("--dest", help="target folder (default: user cache)")
    f.add_argument("--url", help="override the archive URL")
    f.add_argument("--force", action="store_true")
    f.set_defaults(func=_fetch)

    args = p.parse_args(argv)
    try:
        return args.func(args)
    except Exception as e:  # noqa: BLE001 - report cleanly on the command line
        from .models import ModelFilesError
        if isinstance(e, ModelFilesError):
            print(f"error: {e}", file=sys.stderr)
            return 1
        raise


if __name__ == "__main__":
    sys.exit(main())
