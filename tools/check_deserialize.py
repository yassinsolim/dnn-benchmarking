#!/usr/bin/env python3
"""Verify hipDNN graphs deserialize/validate without running any kernel.

Levels:
  --level json   : pure-Python GraphLoader.load_json + validate (no hipDNN build)
  --level opgraph: hipdnn_frontend from_json + validate + build_operation_graph,
                   i.e. assemble and finalize the backend operation-graph descriptor
                   (NO plan build, NO kernel execution). Needs a built hipDNN.

Usage:
  python tools/check_deserialize.py --level opgraph 'Workloads/**/*.json'
"""
import argparse, glob, json, os, sys
from pathlib import Path


def iter_files(pattern):
    """The files one path argument names: a file, a directory, or a glob."""
    path = os.path.expanduser(pattern)
    # A file or directory that exists is taken literally, even as "run[1]".
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        path = os.path.join(glob.escape(path), "**", "*.json")
    return [f for f in glob.glob(path, recursive=True) if os.path.isfile(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--level", choices=("json", "opgraph"), default="opgraph")
    ap.add_argument(
        "--src", help="dnn-benchmarking src/ dir for --level json", default=None
    )
    ap.add_argument("--show", type=int, default=20, help="max failures to print")
    args = ap.parse_args()
    # A redirected Windows stdout cannot encode every path or error message.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")

    matched = {p: iter_files(p) for p in args.paths}
    unmatched = [p for p, found in matched.items() if not found]
    if unmatched:
        for p in unmatched:
            print(f"no files matched: {p}", file=sys.stderr)
        return 2
    files = sorted({f for found in matched.values() for f in found})

    loader = handle = hipdnn = None
    if args.level == "json":
        if args.src:
            sys.path.insert(0, args.src)
        from dnn_benchmarking.graph import GraphLoader

        loader = GraphLoader()
    else:
        try:
            import hipdnn_frontend as hipdnn
        except ImportError:
            print(
                "hipdnn_frontend not importable; build hipDNN (setup.sh) first.",
                file=sys.stderr,
            )
            return 3
        # This check only exercises from_json/validate/build_operation_graph,
        # which assemble the backend graph descriptor from JSON and never
        # touch an engine. Engine plugins (HIPBLASLT_ENGINE, MIOPEN_ENGINE,
        # ASM_SDPA_ENGINE, ...) are otherwise loaded eagerly on Handle()
        # construction and some initialize a real GPU context on load,
        # which aborts hard on GPU-less machines/CI runners. Must be called
        # before any Handle exists.
        hipdnn.set_engine_plugin_paths([], mode=hipdnn.PluginLoadingMode.ABSOLUTE)
        handle = hipdnn.Handle()

    ok = fail = 0
    failures = []
    for f in files:
        try:
            if args.level == "json":
                g = loader.load_json(Path(f))
                loader.validate(g)
                loader.extract_tensor_info(g)
            else:
                s = Path(f).read_text(encoding="utf-8-sig")
                g = hipdnn.Graph()
                r = g.from_json(s)
                if r.is_bad():
                    raise RuntimeError(f"from_json: {r.get_message()}")
                r = g.validate()
                if r.is_bad():
                    raise RuntimeError(f"validate: {r.get_message()}")
                r = g.build_operation_graph(handle)
                if r.is_bad():
                    raise RuntimeError(f"build_operation_graph: {r.get_message()}")
            ok += 1
        except Exception as e:  # noqa: BLE001
            fail += 1
            if len(failures) < args.show:
                failures.append((f, str(e)))
    for f, e in failures:
        print(f"FAIL {f}\n     {e}")
    print(f"\nlevel={args.level}  files={len(files)}  ok={ok}  fail={fail}")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
