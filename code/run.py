"""Reproduce one numerical experiment group or run all groups in order."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
GROUPS = ("validation", "performance", "large", "ablation", "sensitivity", "case")


def commands(group, root):
    gate = ("--validation-manifest", root / "validation/validation_manifest.json")
    if group == "validation":
        yield "validate_method_chain", root / group, ("--direct-time-limit-sec", 120)
    elif group == "performance":
        yield "run_method_benchmarks", root / group / "R16", gate
        for case in ("H28", "H36", "H44"):
            yield "run_scalability_benchmarks", root / group / case, (*gate, "--case", case, "--include-a1")
        for case in ("M44", "L52", "XL60", "XXL68"):
            yield "run_chapter6_section62_scale_extension", root / group / case, (*gate, "--case", case)
    elif group == "large":
        yield "run_chapter6_large_scale_m0_a3", root / group, gate
    elif group in ("ablation", "sensitivity"):
        limit = 300 if group == "ablation" else 3600
        ref = root / group / "reference"
        yield "run_method_benchmarks", ref, (*gate, "--method", "A3", "--time-limit-sec", limit)
        part = "mechanism" if group == "ablation" else "sensitivity"
        yield "run_chapter5_section53", root / group, ("--section52", ref, "--part", part)
    elif group == "case":
        yield "run_chapter6_section64_geographic_case", root / group, ("--time-limit-sec", 900)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=(*GROUPS, "all"))
    parser.add_argument("--output", type=Path, default=HERE.parent / "results")
    args = parser.parse_args()
    root = args.output.resolve()
    groups = GROUPS if args.group == "all" else (args.group,)
    for group in groups:
        if (root / group).exists():
            parser.error(f"{root / group} already exists. Choose a fresh --output directory.")
    for group in groups:
        for name, folder, options in commands(group, root):
            subprocess.run([sys.executable, HERE / (name + ".py"), "--outdir", folder,
                            *map(str, options)], check=True)


if __name__ == "__main__":
    main()
