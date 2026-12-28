from __future__ import annotations
import argparse
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"


def load_cached_tool():
    candidates = [Path(__file__).with_name("redraw_fput_cached.py"),
                  REPO / "review_tools" / "redraw_fput_cached.py"]
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("redraw_fput_cached", path)
            module = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError("Place redraw_fput_cached.py beside this script.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "gsympnet_fput_recurrence_5seed.json")
    parser.add_argument("--output-dir", "--output_dir", type=Path, default=RESULTS / "figures" / "fput")
    parser.add_argument("--stem", default="fput_cached_diagnostics")
    args = parser.parse_args()
    result = load_cached_tool().audit_and_redraw(args.input, args.output_dir, stem=args.stem)
    for warning in result["warnings"]:
        print("WARNING:", warning)
    for path in result["outputs"]:
        print("Wrote", path)


if __name__ == "__main__":
    main()
