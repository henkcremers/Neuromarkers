# Neuromarkers

Python simulation code accompanying the paper **"The Unfulfilled Promise of Neuromarkers for Mental Health: Simulating the Fundamental Constraints of Brain-Based Prediction"**.

The simulation investigates how Multiple Realizability (MR), Noise, and Emergence affect the upper bound of brain-based markers (neuromarkers) of psychopathology.

## Folder structure

| Folder | Contents |
|---|---|
| `Code/` | Python scripts (see below) |
| `Results/` | Simulation result tables (`.csv`), created when `simulation.py` runs |
| `Images/` | Figures (interactive Bokeh `.html`, optional `.png`), created when `simulation.py` runs |

## Files (`Code/`)

| File | Description |
|---|---|
| `simulation.py` | Main script. Set parameters here and run to reproduce all results. |
| `functions.py` | Core simulation and classification functions (data generation, cross-validation, diagnostics). |

## Research Questions

- **RQ1**: Does MR in brain–symptom correlation structure undermine individual- and group-level neuromarker validity?
- **RQ2**: Do network-level brain predictors confer robustness against MR relative to region-level predictors?

## Usage

### Run the simulation

```bash
python Code/simulation.py
```

Output: `Images/ca_plot.html`, `Images/ca_net_plot.html` (and `.png` if chromedriver is installed), `Results/results_rq1.csv`, `Results/results_rq2.csv`.

To redraw the figures from saved results without re-running the simulation, set `RUN_SIMULATION = False` at the top of `Code/simulation.py`.

### Dependencies

```bash
pip install numpy pandas scipy scikit-learn torch joblib bokeh
# For PNG export:
pip install selenium chromedriver-binary-auto
```

## Parameters

Key parameters are set at the top of `Code/simulation.py`:

| Parameter | Default | Description |
|---|---|---|
| `N_IND` | 1000 | Number of simulated individuals |
| `N_REGIONS` | 8 | Brain regions (RQ1) |
| `COR_BB` | 0.0 | Brain–brain correlation |
| `CV_FOLDS` | 5 | Stratified k-fold splits |
| `NN_EPOCHS` | 60 | Training epochs per fold |
| `N_VAR` | 20 | Brain regions (RQ2) |

