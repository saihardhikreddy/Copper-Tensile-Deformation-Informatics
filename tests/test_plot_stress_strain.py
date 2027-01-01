"""Tests for the LAMMPS stress-strain loader and the thermal-sweep analysis."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from plot_stress_strain import analyze_and_plot, load_stress_strain  # noqa: E402


def write(tmp_path, text):
    path = tmp_path / "ss.txt"
    path.write_text(text)
    return str(path)


def test_skips_comments_blank_and_malformed_lines(tmp_path):
    path = write(tmp_path, "# header\n\n0.00 0.0\n0.01 nan-ish\n0.02 1.5\nonly_one\n0.03 2.0\n")
    strain, stress = load_stress_strain(path)
    np.testing.assert_allclose(strain, [0.0, 0.02, 0.03])
    np.testing.assert_allclose(stress, [0.0, 1.5, 2.0])


def test_rebuilds_strain_when_logged_column_is_zero(tmp_path):
    # LAMMPS printed ~1e-16 noise instead of strain; the loader rebuilds it from the
    # deformation rate (0.01/ps, 1 fs steps, one row every 100 steps -> 0.001 per row).
    path = write(tmp_path, "0 0.05\n-5e-16 0.10\n1e-15 0.20\n3e-16 0.30\n")
    strain, stress = load_stress_strain(path)
    np.testing.assert_allclose(strain, [0.0, 0.001, 0.002, 0.003])
    np.testing.assert_allclose(stress, [0.05, 0.10, 0.20, 0.30])


def test_rebuilt_strain_keeps_each_row_position_past_dropped_nan_rows(tmp_path):
    # The second and third rows are NaN and dropped; the last point is still the fourth row
    # printed, at 0.003 strain, not the second kept point at 0.001.
    path = write(tmp_path, "0 0.05\n1e-16 nan\n-nan -nan\n3e-16 0.30\n")
    strain, stress = load_stress_strain(path)
    np.testing.assert_allclose(strain, [0.0, 0.003])
    np.testing.assert_allclose(stress, [0.05, 0.30])


def test_rebuilt_strain_is_reported(tmp_path, capsys):
    path = write(tmp_path, "0 0.05\n-5e-16 0.10\n1e-15 0.20\n")
    load_stress_strain(path)
    out = capsys.readouterr().out
    assert os.path.basename(path) in out and "rebuilt" in out and "erate 0.01/ps" in out


def test_real_strain_column_is_kept(tmp_path, capsys):
    strain, _ = load_stress_strain(write(tmp_path, "0.0 0\n0.5 1\n"))
    np.testing.assert_allclose(strain, [0.0, 0.5])
    assert "rebuilt" not in capsys.readouterr().out


def test_analysis_of_bundled_runs():
    metrics = analyze_and_plot(save_plot=False)
    assert set(metrics) == {"300K", "600K", "900K"}
    # Copper gets weaker and softer as it heats up.
    assert metrics["300K"]["uts"] > metrics["600K"]["uts"] > metrics["900K"]["uts"]
    moduli = [metrics[t]["youngs_modulus"] for t in ("300K", "600K", "900K")]
    assert moduli == sorted(moduli, reverse=True)
    assert metrics["300K"]["uts"] == pytest.approx(9.46, abs=0.01)


def test_metrics_table_lists_each_temperature():
    from plot_stress_strain import metrics_table

    table = metrics_table({"300K": {"uts": 9.456, "uts_strain": 0.121, "youngs_modulus": 74.97, "toughness": 0.7994,
                                    "failure_strain": 0.136},
                           "900K": {"uts": 6.371, "uts_strain": 0.228, "youngs_modulus": None, "toughness": 0.8044,
                                    "failure_strain": None}})
    lines = table.splitlines()
    assert lines[2] == "| 300K | 74.97 | 9.46 | 0.121 | 0.136 | 0.799 | not reached |"
    assert lines[3] == "| 900K | n/a | 6.37 | 0.228 | not reached | 0.804 | not reached |"


def test_extra_temperature_runs_are_picked_up(tmp_path):
    from plot_stress_strain import find_datasets

    curve = "".join(f"{i * 0.005} {i * 0.5}\n" for i in range(12))
    for name in ("stress_strain_900K.txt", "stress_strain_450K.txt", "stress_strain_77K.txt",
                 "stress_strain_notes.txt"):
        (tmp_path / name).write_text(curve)
    assert [d["temp"] for d in find_datasets(str(tmp_path))] == ["77K", "450K", "900K"]
    metrics = analyze_and_plot(save_plot=False, data_dir=str(tmp_path))
    assert list(metrics) == ["77K", "450K", "900K"]
    assert metrics["450K"]["uts"] == pytest.approx(5.5)


@pytest.mark.parametrize("folder", ["runs [new]", "sweep*", "a?b"])
def test_runs_are_found_in_a_folder_with_glob_characters(tmp_path, folder):
    from plot_stress_strain import find_datasets

    d = tmp_path / folder
    d.mkdir()
    (d / "stress_strain_300K.txt").write_text("0 0\n0.01 1\n")
    assert [x["file"] for x in find_datasets(str(d))] == ["stress_strain_300K.txt"]


def test_toughness_is_the_area_under_the_curve():
    from plot_stress_strain import metrics_table, toughness

    # A triangle: up to 10 GPa at 0.1 strain and back to 0 at 0.2 -> area 1.0 GJ/m^3.
    strain = np.array([0.0, 0.1, 0.2])
    stress = np.array([0.0, 10.0, 0.0])
    assert toughness(strain, stress) == pytest.approx(1.0)
    assert toughness(strain[:1], stress[:1]) == 0.0
    metrics = analyze_and_plot(save_plot=False)
    # The bundled 300 K run: 0.80 GJ/m^3 over its 0.25 strain.
    assert metrics["300K"]["toughness"] == pytest.approx(0.799, abs=0.001)
    assert "Toughness" in metrics_table(metrics)


def test_toughness_to_failure_stops_at_failure():
    from plot_stress_strain import toughness

    strain = np.array([0.0, 0.1, 0.2])
    stress = np.array([0.0, 10.0, 0.0])
    assert toughness(strain, stress, upto=0.1) == pytest.approx(0.5)  # the rising half only
    metrics = analyze_and_plot(save_plot=False)
    m300, m600 = metrics["300K"], metrics["600K"]
    assert m300["toughness_to_failure"] < m300["toughness"]  # the tail after 0.136 is left out
    assert m600["failure_strain"] is None and m600["toughness_to_failure"] is None


def test_command_line(tmp_path, capsys):
    from plot_stress_strain import main

    curve = "".join(f"{i * 0.005} {i * 0.5}\n" for i in range(12))
    (tmp_path / "stress_strain_450K.txt").write_text(curve)
    metrics = main(["--data-dir", str(tmp_path), "--no-plot", "--markdown"])
    assert list(metrics) == ["450K"]
    assert not (tmp_path / "stress_strain_comparison.png").exists()
    assert "| 450K |" in capsys.readouterr().out
    for argv in (["--markdwon"], ["--data-dir", str(tmp_path / "missing")]):
        with pytest.raises(SystemExit):
            main(argv)


def test_nan_rows_from_a_blown_up_run_are_dropped(tmp_path):
    # LAMMPS prints nan/-nan/inf once a run goes unstable; float() parses them all.
    path = write(tmp_path, "0.00 0.0\n0.01 1.0\n0.02 nan\n0.03 -nan\n0.04 inf\nnan 2.0\n0.05 1.5\n")
    strain, stress = load_stress_strain(path)
    np.testing.assert_allclose(strain, [0.0, 0.01, 0.05])
    np.testing.assert_allclose(stress, [0.0, 1.0, 1.5])


def test_metrics_stay_finite_with_nan_rows(tmp_path):
    rows = [f"{e:.3f} {100 * e:.4f}" for e in np.arange(0, 0.06, 0.001)]
    rows.insert(20, "0.0195 nan")
    (tmp_path / "stress_strain_300K.txt").write_text("\n".join(rows) + "\n")
    m = analyze_and_plot(save_plot=False, data_dir=str(tmp_path))["300K"]
    assert m["uts"] == pytest.approx(5.9)
    assert m["youngs_modulus"] == pytest.approx(100.0)
    assert np.isfinite(m["toughness"])


def test_no_runs_leaves_the_existing_plot_alone(tmp_path, capsys):
    plot = tmp_path / "stress_strain_comparison.png"
    plot.write_bytes(b"previous plot")
    (tmp_path / "stress_strain_300K.txt").write_text("# header only\n")
    assert analyze_and_plot(save_plot=True, data_dir=str(tmp_path)) == {}
    assert plot.read_bytes() == b"previous plot"
    assert "not written" in capsys.readouterr().out


def test_strain_rebuild_matches_the_input_script():
    """The rebuilt strain axis assumes the deformation rate, timestep and print interval of
    in.cu_tensile.txt; if the script changes, the bundled curves would be stretched wrongly."""
    import re
    import plot_stress_strain as pss

    script = (Path(__file__).resolve().parent.parent / "in.cu_tensile.txt").read_text()
    lines = [ln.split("#")[0] for ln in script.splitlines()]
    text = "\n".join(lines)
    assert re.search(r"^units\s+metal\b", text, re.M)
    assert not re.search(r"^timestep\b", text, re.M)          # metal units' default: 0.001 ps
    assert pss.TIMESTEP_PS == 1e-3
    erate = re.search(r"fix\s+\S+\s+all\s+deform\s+\d+\s+z\s+erate\s+(\S+)", text)
    assert erate and float(erate.group(1)) == pss.ERATE_PER_PS
    every = re.search(r"fix\s+def_print\s+all\s+print\s+(\d+)", text)
    assert every and int(every.group(1)) == pss.PRINT_EVERY
    # 25000 steps at that rate end at 0.25 strain, as the bundled runs (251 rows) do.
    run = [int(n) for n in re.findall(r"^run\s+(\d+)", text, re.M)][-1]
    assert abs(run * pss.TIMESTEP_PS * pss.ERATE_PER_PS - 0.25) < 1e-12
    strain, _ = load_stress_strain(str(Path(pss.__file__).with_name("stress_strain_300K.txt")))
    assert abs(strain[-1] - 0.25) < 1e-9


def test_youngs_modulus_fits_only_the_chosen_window():
    from plot_stress_strain import ELASTIC_RANGE, youngs_modulus

    strain = np.linspace(0, 0.1, 101)
    stress = np.where(strain <= 0.05, 100 * strain, 5 + 20 * (strain - 0.05))  # bends at 5 %
    assert youngs_modulus(strain, stress) == pytest.approx(100)
    assert ELASTIC_RANGE == (0.01, 0.04)
    assert youngs_modulus(strain, stress, (0.06, 0.1)) == pytest.approx(20)
    assert youngs_modulus(strain, stress, (0.2, 0.3)) is None  # nothing in the window


def test_youngs_modulus_needs_more_than_one_strain_value():
    import warnings
    from plot_stress_strain import youngs_modulus

    strain = np.full(10, 0.02)  # the box stopped stretching: no slope to fit
    stress = 2.0 + 1e-9 * np.arange(10)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no RankWarning either
        assert youngs_modulus(strain, stress) is None


def test_elastic_range_option(tmp_path, capsys):
    from plot_stress_strain import main

    curve = "".join(f"{i * 0.005} {min(i, 8) * 0.5}\n" for i in range(20))  # flat after strain 0.04
    (tmp_path / "stress_strain_300K.txt").write_text(curve)
    default = main(["--data-dir", str(tmp_path), "--no-plot"])["300K"]["youngs_modulus"]
    late = main(["--data-dir", str(tmp_path), "--no-plot", "--elastic-range", "0.05", "0.09"])
    assert default == pytest.approx(100) and late["300K"]["youngs_modulus"] == pytest.approx(0, abs=1e-9)
    capsys.readouterr()
    for bad in (["0.04", "0.01"], ["-0.01", "0.02"], ["0.01", "nan"], ["0.01"]):
        with pytest.raises(SystemExit):
            main(["--data-dir", str(tmp_path), "--no-plot", "--elastic-range", *bad])
    assert "0 <= LO < HI" in capsys.readouterr().err


def test_failure_strain_is_where_stress_falls_to_half_its_peak():
    from plot_stress_strain import failure_strain

    strain = np.linspace(0, 0.2, 21)
    stress = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 6, 4.5, 4, 3, 2, 2, 2, 2, 2, 2, 2, 2], float)
    assert failure_strain(strain, stress) == pytest.approx(0.11)   # 4.0 <= 0.5 x 8 at index 11
    assert failure_strain(strain, stress, drop=0.25) == pytest.approx(0.13)
    assert failure_strain(strain, np.arange(21.0)) is None          # still rising: not reached
    assert failure_strain(np.array([]), np.array([])) is None


def test_failure_strain_needs_a_tensile_peak():
    from plot_stress_strain import failure_strain
    strain = np.linspace(0.0, 0.2, 21)
    assert failure_strain(strain, np.zeros(21)) is None          # never carried load
    assert failure_strain(strain, -np.linspace(1, 3, 21)) is None  # compressive throughout


def test_failure_strain_of_the_bundled_runs():
    metrics = analyze_and_plot(save_plot=False)
    assert metrics["300K"]["failure_strain"] == pytest.approx(0.136, abs=1e-6)
    assert metrics["600K"]["failure_strain"] is None   # still above half its peak at strain 0.25
    assert metrics["900K"]["failure_strain"] == pytest.approx(0.25, abs=1e-6)


def test_failure_drop_option(capsys):
    from plot_stress_strain import main

    default = main(["--no-plot"])
    stricter = main(["--no-plot", "--failure-drop", "0.8"])
    assert default["300K"]["failure_strain"] == pytest.approx(0.136, abs=1e-6)
    # Falling to 80 % of the peak happens sooner than falling to 50 %.
    assert stricter["300K"]["failure_strain"] < default["300K"]["failure_strain"]
    assert stricter["300K"]["failure_strain"] == pytest.approx(0.130, abs=1e-6)
    # 600 K never falls to half its peak in the recorded run, but it does fall to 80 %.
    assert default["600K"]["failure_strain"] is None
    assert stricter["600K"]["failure_strain"] == pytest.approx(0.248, abs=1e-6)
    capsys.readouterr()
    for bad in ("0", "1", "1.5", "-0.2", "nan"):
        with pytest.raises(SystemExit):
            main(["--no-plot", "--failure-drop", bad])
    assert "between 0 and 1" in capsys.readouterr().err


def test_command_line_fails_when_no_run_loads(tmp_path, capsys):
    from plot_stress_strain import main

    (tmp_path / "stress_strain_300K.txt").write_text("# header only\n")
    for folder in (tmp_path, tmp_path / "empty"):
        folder.mkdir(exist_ok=True)
        with pytest.raises(SystemExit) as exit_info:
            main(["--data-dir", str(folder), "--no-plot", "--markdown"])
        assert exit_info.value.code == 1
        captured = capsys.readouterr()
        assert "no usable" in captured.err
        assert "| Temperature |" not in captured.out


def test_readme_results_table_matches_the_bundled_runs():
    # The README's table was once written by hand and gave numbers the data doesn't (UTS 8.24
    # GPa at 300 K). Keep it tied to what the analysis reports for the committed runs.
    import re
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| \*\*(\d+) K\*\*[^|]*\| \*\*([\d.]+)\*\* \| \*\*([\d.]+)\*\* \| ([^|]+) \|",
                      readme, re.M)
    metrics = analyze_and_plot(save_plot=False)
    assert {f"{t}K" for t, *_ in rows} == set(metrics), "README table should list every bundled run"
    for temp, e, uts, fail in rows:
        m = metrics[f"{temp}K"]
        assert e == f"{m['youngs_modulus']:.2f}", f"{temp} K: E"
        assert uts == f"{m['uts']:.2f}", f"{temp} K: UTS"
        expected = "not reached" if m["failure_strain"] is None else f"{m['failure_strain']:.3f}"
        assert fail.strip().startswith(expected), f"{temp} K: failure strain"


def test_json_option_writes_the_metrics(tmp_path):
    import json
    from plot_stress_strain import main
    out = tmp_path / "metrics.json"
    metrics = main(["--no-plot", "--json", str(out)])
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert set(saved) == set(metrics) == {"300K", "600K", "900K"}
    for temp, m in metrics.items():
        assert saved[temp]["uts"] == pytest.approx(m["uts"])
        assert saved[temp]["failure_strain"] == m["failure_strain"]   # None -> null -> None
    assert saved["600K"]["failure_strain"] is None   # the 600 K run never fails


def test_json_option_refuses_a_missing_folder_or_a_folder(tmp_path, capsys):
    from plot_stress_strain import main
    for bad in (tmp_path / "nope" / "metrics.json", tmp_path):
        with pytest.raises(SystemExit) as exit_info:
            main(["--no-plot", "--json", str(bad)])
        assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "does not exist" in err and "is a folder" in err
    assert not (tmp_path / "nope").exists()


def test_json_option_refuses_to_overwrite_an_input_run(tmp_path, capsys):
    import shutil
    from plot_stress_strain import main
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stress_strain_300K.txt")
    run = tmp_path / "stress_strain_300K.txt"
    shutil.copy(src, run)
    before = run.read_bytes()
    with pytest.raises(SystemExit) as exit_info:
        main(["--data-dir", str(tmp_path), "--no-plot", "--json", str(run)])
    assert exit_info.value.code == 2
    assert "is one of the runs being analysed" in capsys.readouterr().err
    assert run.read_bytes() == before
