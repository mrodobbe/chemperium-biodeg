"""Command line: ``chemperium-biodeg score | ui | doctor | verify | fetch | skill``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .io import (
    UserInputError,
    format_run_summary,
    format_terminal_table,
    merge_extra_columns,
    read_smiles_file,
    write_results,
)


def _score(args: argparse.Namespace) -> int:
    from .models import registry
    from .scoring import BiodegPredictor, safe_view

    if args.chunk_size < 1:
        raise UserInputError("--chunk-size must be at least 1")

    if args.smiles:
        smiles = [s.strip() for s in args.smiles]
        extra = None
    else:
        in_path = Path(args.input)
        if args.output and Path(args.output).resolve() == in_path.resolve():
            raise UserInputError(
                f"output path '{args.output}' is the same as the input file; choose a different -o filename "
                "so the input file is not overwritten."
            )
        smiles, extra = read_smiles_file(in_path, smiles_column=args.smiles_column)
        if args.drop_columns:
            extra = None

    predictor = BiodegPredictor(args.model_dir, chunk_size=args.chunk_size)
    full_df = predictor.score(smiles, desalt=args.desalt)
    out = full_df if args.full else safe_view(full_df)
    if extra is not None:
        out = merge_extra_columns(out, extra)

    if args.output:
        out_path = Path(args.output)
        try:
            write_results(
                out,
                out_path,
                full=args.full,
                version=__version__,
                release=registry().get("release", ""),
            )
        except PermissionError as e:
            raise UserInputError(
                f"cannot write '{out_path}' (permission denied). If the file is open in Excel, close it and try again."
            ) from e
        if not args.quiet:
            print(f"Saved {len(out)} rows to {out_path}", file=sys.stderr)
            print(format_run_summary(full_df), file=sys.stderr)
    else:
        if sys.stdout.isatty():
            print(format_terminal_table(out))
            if not args.quiet:
                print(file=sys.stderr)
                print(format_run_summary(full_df), file=sys.stderr)
        else:
            out.to_csv(sys.stdout, index=False)
            if not args.quiet:
                print(format_run_summary(full_df), file=sys.stderr)
    return 0


def _doctor(args: argparse.Namespace) -> int:
    from rdkit import rdBase

    from .models import build_distill_cache, registry, resolve_model_dir, verify
    from .scoring import BiodegPredictor

    print(f"chemperium-biodeg {__version__}")
    print(f"  Python: {sys.version.split()[0]}")
    print(f"  RDKit:  {rdBase.rdkitVersion}")
    try:
        import chemperium  # noqa: F401
        from importlib import metadata
        print(f"  chemperium: {metadata.version('chemperium')}")
    except Exception as e:  # noqa: BLE001
        raise UserInputError(f"chemperium is not properly installed: {e}") from e

    root = resolve_model_dir(args.model_dir)
    present = verify(root)
    print(f"  Models ({registry().get('release', '')}): OK in {root}")
    for name, ok in present.items():
        print(f"    optional {name}: {'present' if ok else 'absent'}")
    build_distill_cache(root)

    print("  Running sanity check (ethanol vs 1,4-dichlorobenzene)...")
    df = BiodegPredictor(root, verify_files=False).score(["CCO", "Clc1ccc(Cl)cc1"])
    ethanol_ok = df.at[0, "status"] == "ok" and bool(df.at[0, "rb"]) is True
    dcb_ok = df.at[1, "status"] == "ok" and bool(df.at[1, "rb"]) is False
    print(f"    CCO (ethanol):            scale={df.at[0, 'scale']} ({df.at[0, 'scale_label']})")
    print(f"    Clc1ccc(Cl)cc1 (1,4-DCB): scale={df.at[1, 'scale']} ({df.at[1, 'scale_label']})")
    if not (ethanol_ok and dcb_ok):
        raise UserInputError("sanity check predictions did not match expected RB/NRB labels")
    print("OK: chemperium-biodeg is ready to use.")
    return 0


def _ui(args: argparse.Namespace) -> int:
    from .ui import serve

    serve(
        host=args.host,
        port=args.port,
        model_dir=args.model_dir,
        open_browser=not args.no_browser,
    )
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


def _skill(args: argparse.Namespace) -> int:
    from .skill import install

    for path in install(args.agent, project=Path.cwd() if args.project else None):
        print(f"skill written to {path}")
    print("Start a new agent session to pick it up.")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="chemperium-biodeg",
        description="OECD 301D ready-biodegradability predictions from SMILES.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--debug", action="store_true", help="show full Python tracebacks on errors")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("score", help="score SMILES from a file (CSV, Excel, TSV, SDF, SMI) or the command line")
    src = s.add_mutually_exclusive_group(required=True)
    src.add_argument("input", nargs="?", help="input file (.csv, .xlsx, .tsv, .sdf, .smi, or .txt)")
    src.add_argument("--smiles", nargs="+", help="SMILES strings")
    s.add_argument("-o", "--output", help="output file (.csv or .xlsx; default: stdout)")
    s.add_argument("--smiles-column", help="SMILES column name (auto-detected if omitted)")
    s.add_argument("--full", action="store_true", help="include all raw diagnostic columns (unmasked deg, p_raw, p_cal, ...)")
    s.add_argument("--desalt", action="store_true", help="strip counterions/mixtures by keeping the largest fragment")
    s.add_argument("--drop-columns", action="store_true", help="do not copy the input file's other columns to the output")
    s.add_argument("--keep-columns", action="store_true", help=argparse.SUPPRESS)
    s.add_argument("--model-dir", help="folder with the model files (default: $CHEMPERIUM_BIODEG_MODELS or cache)")
    s.add_argument("--chunk-size", type=int, default=5000, help="unique molecules per batch (default: 5000)")
    s.add_argument("-q", "--quiet", action="store_true", help="suppress the summary printed to stderr")
    s.set_defaults(func=_score)

    u = sub.add_parser("ui", help="open a local browser interface (no coding required)")
    u.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    u.add_argument("--port", type=int, default=8765, help="port number (default: 8765)")
    u.add_argument("--no-browser", action="store_true", help="do not automatically open a browser tab")
    u.add_argument("--model-dir", help="folder with the model files")
    u.set_defaults(func=_ui)

    d = sub.add_parser("doctor", help="verify installation, download weights, and run a 2-molecule sanity check")
    d.add_argument("--model-dir", help="folder with the model files")
    d.set_defaults(func=_doctor)

    v = sub.add_parser("verify", help="check the model files against their registered SHA-256")
    v.add_argument("--model-dir", help="folder with the model files")
    v.set_defaults(func=_verify)

    f = sub.add_parser("fetch", help="download the published model files ahead of time")
    f.add_argument("--dest", help="target folder (default: user cache)")
    f.add_argument("--url", help="override the archive URL")
    f.add_argument("--force", action="store_true", help="re-download even if verified files already exist")
    f.set_defaults(func=_fetch)

    k = sub.add_parser("skill", help="install the agent skill for Claude Code, Codex and Antigravity")
    k.add_argument("--agent", nargs="+", choices=["claude", "codex", "antigravity"],
                   help="agents to install the skill for (default: all three)")
    k.add_argument("--project", action="store_true",
                   help="install into the current folder, for this project only (default: your home folder)")
    k.set_defaults(func=_skill)

    args = p.parse_args(argv)
    try:
        return args.func(args)
    except Exception as e:  # noqa: BLE001 - report cleanly on the command line
        from .models import ModelFilesError

        if args.debug:
            raise
        if isinstance(e, ModelFilesError):
            print(f"error: {e}", file=sys.stderr)
            return 1
        if isinstance(e, (UserInputError, FileNotFoundError)):
            print(f"error: {e}", file=sys.stderr)
            return 2
        if isinstance(e, PermissionError):
            print(f"error: permission denied ({e}). Close any open spreadsheet and try again.", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
