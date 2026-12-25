# Multi-Scale Materials Informatics Pipeline for Copper Tensile Deformation

This repository contains a fully automated computational framework designed to simulate, analyze, and predict the mechanical failure of an FCC Copper crystal lattice under varying thermal extremes.

## Technical Framework
* **Molecular Dynamics Engine:** LAMMPS (utilizing NPT ensembles and a 1 fs timestep)
* **Interatomic Potential:** NIST-validated Mishin EAM Copper Potential (`Cu01.eam.alloy`)
* **Visual Analytics:** OVITO (Dislocation Extraction Algorithm [DXA] & Virial Stress Mapping)
* **Data Processing:** Excel & Python Automated Feature Extraction (`plot_stress_strain.py`)

## Project Workflow & Methodology
1. **Simulation Execution:** Applied a uniform tensile deformation rate of 10^9 s^-1 along the Z-axis of a pristine FCC Copper lattice.
2. **Parametric Thermal Sweep:** Conducted identical mechanical loading profiles across a strictly controlled temperature gradient: **300K (Ambient)**, **600K (Intermediate)**, and **900K (Extreme)**.
3. **Atomic Defect Tracking:** Implemented a Dislocation Extraction Algorithm (DXA) in OVITO to strip away structurally perfect FCC atoms, successfully isolating Shockley partial dislocations and tracking stacking fault trends.
4. **Macroscopic Engineering Graphs:** Extracted automated text dumps to plot smooth True Stress vs. Engineering Strain curves, highlighting the onset of structural yield limits.

## Key Insights & Scientific Conclusions

| Temperature (K) | Young's Modulus $E$ (GPa) | Peak Yield / UTS (GPa) | Failure Strain ($\varepsilon_f$) | Dominant Failure Mode |
| :--- | :--- | :--- | :--- | :--- |
| **300 K** (Ambient) | **74.97** | **9.46** | 0.136 | Elastic resilience followed by discrete Shockley partial nucleation |
| **600 K** (Intermediate) | **68.74** | **8.01** | not reached (≤ 0.25) | Accelerated stacking fault propagation and twin boundary formation |
| **900 K** (Extreme) | **55.15** | **6.37** | 0.250 | Severe thermal softening and rapid amorphization at lattice shear planes |

UTS, E and failure strain are what `python plot_stress_strain.py --markdown` gives for the bundled runs (failure = stress first falls to half its peak; the 600 K run is still carrying load when it stops at 0.25 strain). The earlier figures here (UTS 8.24 / 6.41 / 4.35 GPa, failure strain 0.118 / 0.098 / 0.076) did not match the data.

* **Thermal Softening Verifications:** The quantitative data proves a stark reduction in maximum yield strength and ~26.4% degradation in Young's Modulus as the environment shifts from 300K to 900K.
* **Mechanism Identification:** Visually verified that elevated thermal energy acts as a direct kinetic catalyst, drastically lowering the energy barrier required for dislocation nucleation and forcing the crystal lattice to fail at significantly lower structural loads.

---

## ⚙️ Requirements & Simulation Reproduction

### Prerequisites
* **LAMMPS**: Stable Release (v2023 or newer) compiled with `MANYBODY` package (for EAM potential support).
* **OVITO**: OVITO Basic or Pro (v3.10+) for DXA dislocation mapping and structural visualization.

### Running the MD Simulation
To reproduce the molecular dynamics tensile loading simulation:
```bash
lmp -in in.cu_tensile.txt -var T 300
lmp -in in.cu_tensile.txt -var T 600
lmp -in in.cu_tensile.txt -var T 900
```
Each run writes `stress_strain_<T>K.txt` and `dump_<T>K.lammpstrj`. Without `-var T`, the script runs at 900 K.
To visualize dislocation dynamics and compute stacking fault density, load the resulting `.lammpstrj` or dump files directly into OVITO and apply the **Dislocation Analysis (DXA)** modifier.
For the stress map, colour by `v_szz_GPa`: the per-atom z stress in GPa (positive in tension), on the same scale as the stress-strain curve. The raw `c_atom_stress[3]` column is stress times volume (bar·Å³), so its numbers are not a stress.

### Automated Stress-Strain Curve Generation
To process the raw output dumps (`stress_strain_*.txt`) and generate the comparative curve plot automatically:
```bash
pip install -r requirements.txt
python plot_stress_strain.py
```
Every `stress_strain_<T>K.txt` in the folder is plotted, coolest first, so an extra run (e.g. `-var T 450`) appears on the chart without editing the script.

Options: `--data-dir DIR` reads the runs from another folder (the plot is written there too), `--no-plot` prints the metrics without writing the PNG, `--markdown` also prints them as a table you can paste into this README, `--json FILE` also writes them to a JSON file at full precision (null where a value is not reached), `--elastic-range LO HI` changes the strain window used to fit Young's modulus (default 0.01 to 0.04), and `--failure-drop F` changes what counts as failure: the strain where the stress first falls to F times its peak (default 0.5). The table gives toughness twice: over the whole run, and up to the failure strain (the second leaves out what the broken crystal carries afterwards, and is "not reached" for a run that never fails).

The loader and the analysis of the bundled 300/600/900 K runs are covered by tests:
```bash
pip install pytest
python -m pytest -q
```

---

## Visual & Quantitative Analytics

### Microscopic Defect Evolution (OVITO Parametric Thermal Sweep)

#### 300K — Ambient Temperature (High Lattice Stability)
![OVITO 300K Analysis](ovito_snapshot(300k).jpg)

#### 600K — Intermediate Temperature (Early Defect Nucleation)
![OVITO 600K Analysis](ovito_snapshot(600k).jpg)

#### 900K — Extreme Temperature (Rapid Structural Breakdown)
![OVITO 900K Analysis](ovito_snapshot(900k).jpg)

### Macroscopic Stress-Strain Relationship (Excel Master Graph)
![Excel Stress Strain Graph](master_graph.png)
