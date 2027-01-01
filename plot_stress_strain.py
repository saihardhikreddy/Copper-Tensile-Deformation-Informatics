"""
Multi-Scale Materials Informatics: Automated Stress-Strain Analysis & Plotting

Reads LAMMPS tensile deformation text dumps across temperature series (300K, 600K, 900K),
extracts engineering metrics (Ultimate Tensile Strength and the strain it occurs at, Young's
Modulus, toughness as the area under the curve, over the whole run and up to failure), and generates publication-quality comparative plots.

    python plot_stress_strain.py              # print the summary and save the plot
    python plot_stress_strain.py --markdown   # also print the metrics as a Markdown table

Every stress_strain_<T>K.txt next to the script is included, so a new run such as
`lmp -in in.cu_tensile.txt -var T 450` is picked up automatically.
"""

import glob
import os
import re
from typing import Dict, Any, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# How in.cu_tensile.txt stretches the box, used to rebuild the strain axis below. They must
# match the input script (tests/test_plot_stress_strain.py checks this): metal units default to
# a 1 fs timestep, "fix deform ... erate 0.01" is 0.01 per ps, and fix print writes every 100 steps.
ERATE_PER_PS = 0.01
TIMESTEP_PS = 1e-3
PRINT_EVERY = 100

# Strain window for the Young's modulus fit: past the first 1 % (thermal noise around zero
# stress) and before the curve bends over. --elastic-range changes it.
ELASTIC_RANGE = (0.01, 0.04)


def load_stress_strain(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load strain and stress (GPa) from LAMMPS print output."""
    strains = []
    stresses = []
    rows = []  # position of each kept point among the file's numeric rows (for the rebuild below)
    n_rows = 0
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    strain, stress = float(parts[0]), float(parts[1])
                except ValueError:
                    continue  # parse both before appending, or the columns drift apart
                n_rows += 1
                if not (np.isfinite(strain) and np.isfinite(stress)):
                    # LAMMPS prints "nan"/"-nan" once a run blows up; float() accepts them, and a
                    # single NaN made argmax report it as the UTS and turned E and toughness to NaN.
                    continue
                strains.append(strain)
                stresses.append(stress)
                rows.append(n_rows - 1)

    strains = np.array(strains)
    stresses = np.array(stresses)

    # If strain column was logged with dynamic L0 variable (near-zero artifacts),
    # reconstruct the true physical engineering strain from the constant deformation rate:
    # from the deformation rate and print interval above.
    if len(strains) > 1 and np.max(np.abs(strains)) < 1e-4:
        step = PRINT_EVERY * TIMESTEP_PS * ERATE_PER_PS
        # Each point keeps the strain of its own row: fix print wrote a row every PRINT_EVERY
        # steps, NaN rows included, so counting only the kept points (as before) moved every
        # point after a dropped NaN row to a smaller strain.
        strains = np.array(rows, dtype=float) * step
        # Say so: the rebuilt strain is only right if the run used these settings. A run with a
        # different erate or print interval would otherwise be plotted on a wrong strain axis
        # without a word.
        print(f"Note: {os.path.basename(filepath)}: strain column is ~0 (old L0 bug), so strain was "
              f"rebuilt from erate {ERATE_PER_PS}/ps, {TIMESTEP_PS * 1000:g} fs steps, a row every {PRINT_EVERY} steps.")

    return strains, stresses


COLORS = ["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf"]


def toughness(strain: np.ndarray, stress: np.ndarray, upto: float = None) -> float:
    """Energy absorbed per unit volume: the area under the stress-strain curve (trapezoid rule).

    Stress in GPa times dimensionless strain gives GPa, which is the same as GJ/m^3. By default it
    covers the whole recorded run (0.25 strain for the bundled ones), so compare runs stretched
    equally far. With `upto`, only the points with strain <= upto count (e.g. up to failure).
    """
    if upto is not None:
        keep = strain <= upto
        strain, stress = strain[keep], stress[keep]
    if len(strain) < 2:
        return 0.0
    return float(np.sum((stress[1:] + stress[:-1]) * np.diff(strain)) / 2.0)


def youngs_modulus(strain: np.ndarray, stress: np.ndarray, elastic_range=ELASTIC_RANGE):
    """Slope (GPa) of a straight-line fit to the points with lo <= strain <= hi, or None
    when the window holds fewer than 3 points or they all sit at one strain.

    Points at a single strain (a run whose box stopped stretching) have no slope; polyfit
    still returned one, a huge number driven by rounding noise, with only a RankWarning."""
    lo, hi = elastic_range
    mask = (strain >= lo) & (strain <= hi)
    if np.sum(mask) <= 2 or np.ptp(strain[mask]) == 0:
        return None
    return float(np.polyfit(strain[mask], stress[mask], 1)[0])


FAILURE_DROP = 0.5  # failure = stress first falls to half its peak after the peak


def failure_strain(strain: np.ndarray, stress: np.ndarray, drop: float = FAILURE_DROP):
    """Strain at which the stress, after its peak, first falls to `drop` x UTS, or None if it
    never does within the recorded run (the crystal is still carrying load at the end).

    Also None when the peak is not a tensile stress (<= 0): "half of the peak" means nothing
    there, and a run that never carried load (all zeros, e.g. a box that never stretched)
    used to be reported as failing at its very first point."""
    if len(stress) == 0:
        return None
    peak = int(np.argmax(stress))
    if stress[peak] <= 0:
        return None
    below = np.nonzero(stress[peak:] <= drop * stress[peak])[0]
    return float(strain[peak + below[0]]) if len(below) else None


def find_datasets(data_dir: str) -> list:
    """Every stress_strain_<T>K.txt in data_dir, coolest first.

    The LAMMPS script names its output after the temperature (-var T 450 writes
    stress_strain_450K.txt), so any extra run shows up here without editing the code.
    """
    found = []
    # The folder is escaped: a name with glob characters ("runs [new]", "sweep*") was read as a
    # pattern, so its runs were never found and the analysis said there were none.
    for path in glob.glob(os.path.join(glob.escape(data_dir), "stress_strain_*K.txt")):
        match = re.fullmatch(r"stress_strain_(\d+(?:\.\d+)?)K\.txt", os.path.basename(path))
        if match:
            found.append((float(match.group(1)), match.group(1) + "K", os.path.basename(path)))
    found.sort()
    return [{"temp": temp, "file": name, "color": COLORS[i % len(COLORS)]}
            for i, (_, temp, name) in enumerate(found)]


def analyze_and_plot(save_plot: bool = True, data_dir: str = None,
                     elastic_range=ELASTIC_RANGE, failure_drop: float = FAILURE_DROP) -> Dict[str, Any]:
    """Run tensile analysis across thermal sweep and optionally save comparison figure."""
    script_dir = data_dir or os.path.dirname(os.path.abspath(__file__))
    datasets = find_datasets(script_dir)
    if not datasets:
        print(f"No stress_strain_<T>K.txt files found in {script_dir}.")

    metrics: Dict[str, Any] = {}
    fig = plt.figure(figsize=(10, 6), dpi=300)

    print("--- Tensile Deformation Analytics Summary ---")
    for item in datasets:
        path = os.path.join(script_dir, item["file"])
        if not os.path.exists(path):
            print(f"File {path} not found. Skipping.")
            continue

        strain, stress = load_stress_strain(path)
        if len(strain) == 0:
            continue

        # Extract peak tensile strength (UTS)
        max_idx = int(np.argmax(stress))
        uts = float(stress[max_idx])
        uts_strain = float(strain[max_idx])

        # Young's Modulus (E) from the initial linear elastic regime (ELASTIC_RANGE by default)
        slope = youngs_modulus(strain, stress, elastic_range)
        if slope is not None:
            print(f"[{item['temp']}] UTS: {uts:.2f} GPa (at strain {uts_strain:.3f}) | Young's Modulus (E): {slope:.2f} GPa")
            label_text = f"{item['temp']} (UTS: {uts:.2f} GPa, E: {slope:.1f} GPa)"
        else:
            print(f"[{item['temp']}] UTS: {uts:.2f} GPa (at strain {uts_strain:.3f})")
            label_text = f"{item['temp']} (UTS: {uts:.2f} GPa)"

        fail = failure_strain(strain, stress, failure_drop)
        metrics[item["temp"]] = {
            "uts": uts,
            "uts_strain": uts_strain,
            "youngs_modulus": slope,
            "toughness": toughness(strain, stress),
            "failure_strain": fail,
            # The whole-run toughness keeps adding the broken crystal's tail after failure, so a
            # run that failed early and kept going can look as tough as one that never failed.
            # This one stops at failure; None when the run never failed.
            "toughness_to_failure": None if fail is None else toughness(strain, stress, upto=fail),
        }

        plt.plot(strain, stress, label=label_text, color=item["color"], linewidth=2)
        plt.scatter([uts_strain], [uts], color=item["color"], s=60, zorder=5)

    if not metrics:
        # Nothing loaded (no files, or only empty ones): an empty, unlabelled plot written over
        # the last good stress_strain_comparison.png helps nobody, so keep the old one.
        plt.close(fig)
        if save_plot:
            print("No usable runs, so the comparison plot was not written.")
        return metrics

    plt.title("FCC Copper Uniaxial Tensile Deformation: Thermal Gradient Effect", fontsize=14, fontweight="bold")
    plt.xlabel("Engineering Strain (z-axis)", fontsize=12)
    plt.ylabel("True Stress (GPa)", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(frameon=True, fontsize=10, loc="upper right")
    plt.tight_layout()

    out_file = os.path.join(script_dir, "stress_strain_comparison.png")
    if save_plot:
        plt.savefig(out_file)
        print(f"Saved comparative plot to {out_file}")
    plt.close(fig)

    return metrics


def metrics_table(metrics: Dict[str, Any]) -> str:
    """The metrics as a Markdown table, so a README can quote exactly what the data gives."""
    rows = ["| Temperature | Young's Modulus E (GPa) | UTS (GPa) | Strain at UTS | Failure strain | Toughness (GJ/m³) "
            "| Toughness to failure (GJ/m³) |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |"]
    for temp, m in metrics.items():
        e = "n/a" if m["youngs_modulus"] is None else f"{m['youngs_modulus']:.2f}"
        fail = m.get("failure_strain")
        fail = "not reached" if fail is None else f"{fail:.3f}"
        to_fail = m.get("toughness_to_failure")
        to_fail = "not reached" if to_fail is None else f"{to_fail:.3f}"
        rows.append(f"| {temp} | {e} | {m['uts']:.2f} | {m['uts_strain']:.3f} | {fail} | {m['toughness']:.3f} "
                    f"| {to_fail} |")
    return "\n".join(rows)


def main(argv=None) -> Dict[str, Any]:
    """Command line: python plot_stress_strain.py [--data-dir DIR] [--no-plot] [--markdown]
    [--json FILE] [--elastic-range LO HI] [--failure-drop F]."""
    import argparse

    parser = argparse.ArgumentParser(description="Analyze and plot LAMMPS stress-strain runs.")
    parser.add_argument("--data-dir", help="folder with the stress_strain_<T>K.txt files "
                                           "(default: this script's folder)")
    parser.add_argument("--no-plot", action="store_true", help="print the metrics only, don't write the PNG")
    parser.add_argument("--markdown", action="store_true", help="also print the metrics as a Markdown table")
    parser.add_argument("--json", metavar="FILE",
                        help="also write the metrics to FILE as JSON (unreached values are null)")
    parser.add_argument("--elastic-range", nargs=2, type=float, metavar=("LO", "HI"), default=ELASTIC_RANGE,
                        help="strain window for the Young's modulus fit (default: %(default)s)")
    parser.add_argument("--failure-drop", type=float, default=FAILURE_DROP, metavar="F",
                        help="failure = stress first falls to F x its peak after the peak "
                             "(default: %(default)s)")
    args = parser.parse_args(argv)  # a mistyped flag is an error now, not silently ignored
    if args.data_dir and not os.path.isdir(args.data_dir):
        parser.error(f"--data-dir {args.data_dir!r} is not a folder")
    lo, hi = args.elastic_range
    if not (np.isfinite(lo) and np.isfinite(hi) and 0 <= lo < hi):
        parser.error(f"--elastic-range needs 0 <= LO < HI, got {lo} {hi}")
    if not 0 < args.failure_drop < 1:   # also refuses nan
        parser.error(f"--failure-drop needs a fraction between 0 and 1, got {args.failure_drop}")
    if args.json:
        # Checked before the analysis: a --json path in a folder that doesn't exist (or naming a
        # folder) used to end, after the whole sweep was analysed and plotted, in a traceback.
        if os.path.isdir(args.json):
            parser.error(f"--json {args.json!r} is a folder; give a file name")
        json_dir = os.path.dirname(os.path.abspath(args.json))
        if not os.path.isdir(json_dir):
            parser.error(f"--json: folder {json_dir!r} does not exist")
        # --json stress_strain_300K.txt (a slip of tab completion) used to overwrite that run's
        # data with the metrics, after reading it.
        data_dir = args.data_dir or os.path.dirname(os.path.abspath(__file__))
        inputs = {os.path.realpath(os.path.join(data_dir, d["file"])) for d in find_datasets(data_dir)}
        if os.path.realpath(args.json) in inputs:
            parser.error(f"--json {args.json!r} is one of the runs being analysed; give another file name")

    results = analyze_and_plot(save_plot=not args.no_plot, data_dir=args.data_dir,
                               elastic_range=(lo, hi), failure_drop=args.failure_drop)
    if not results:
        # Nothing loaded: a header-only table and exit status 0 let a script or CI job carry on
        # as if the sweep had been analysed.
        parser.exit(1, "error: no usable stress_strain_<T>K.txt runs, so there are no metrics\n")
    if args.markdown:
        print()
        print(metrics_table(results))
    if args.json:
        # For scripts and notebooks that compare sweeps: the numbers at full precision, rather
        # than parsing the rounded Markdown table.
        import json
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
            f.write("\n")
        print(f"Saved metrics to {args.json}")
    return results


if __name__ == "__main__":
    main()
