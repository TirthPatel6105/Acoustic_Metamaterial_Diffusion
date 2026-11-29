# Acoustic Metamaterial Design with Conditional Diffusion

A research prototype that generates symmetric 2D acoustic unit-cell topologies for a requested band-gap response. It combines a conditional denoising diffusion model with a finite-difference Bloch eigenvalue solver, allowing generated candidates to be checked against the same approximate solver used to label the training data.

The project explores whether a generative model can produce multiple distinct geometries for a target acoustic response. It is designed as a reproducible research demo, not as a validated engineering tool.

---

## Demo

The Streamlit app generates eight candidate geometries for a selected target, evaluates their responses with the solver, and plots a band diagram for a chosen candidate.

![Generated acoustic metamaterial topologies](figures/generated_topologies.png)

---

## Features

- **Conditional geometry generation** — sample symmetric unit cells for a target relative band-gap width and normalized center frequency.
- **Solver-based candidate checks** — evaluate generated geometries with the finite-difference Bloch solver.
- **Reproducible synthetic dataset** — create and resume a dataset of smoothed binary patterns labeled by the solver.
- **Baseline comparisons** — evaluate diffusion against random training designs and nearest-neighbor retrieval.
- **Interactive exploration** — adjust targets, inspect candidates, and view a selected candidate’s band diagram in Streamlit.
- **Ready-to-run artifacts** — the labeled dataset, trained checkpoint, results, and figures are included in this repository.

---

## Architecture

![Band diagram for generated candidates](figures/band_diagram.png)

**Dataset pipeline** (`data.py`): smoothed binary patterns are created on one quadrant, mirrored into full periodic cells, and labeled by computing band structures along the Gamma-X-M-Gamma path.

**Training pipeline** (`train.py`): a compact conditional U-Net is trained as a denoising diffusion model to generate quadrant geometries from two response values: relative gap width and normalized gap center.

**Generation and verification** (`app.py`): the model samples candidate quadrants, mirrors each into a full cell, and evaluates its response with the solver before showing the results.

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| Numerical computing | NumPy, SciPy |
| Machine learning | PyTorch |
| Physics-based proxy | Finite-difference Bloch eigenvalue solver |
| Interface | Streamlit |
| Figures | Matplotlib |

---

## Project Structure

```
Acoustic_Metamaterial_Diffusion/
├── app.py               # Interactive generation and verification interface
├── config.py            # Shared simulation and training settings
├── data.py              # Synthetic geometry generation and solver labeling
├── evaluate.py          # Held-out evaluation, baselines, and report figures
├── model.py             # Conditional U-Net and DDPM
├── solver.py            # Band structure and band-gap calculations
├── train.py             # Model training
├── data.npz             # Solver-labeled dataset
├── model.pt              # Trained model checkpoint
├── results.json          # Evaluation metrics and per-target results
├── figures/              # Generated geometries, band diagrams, and reports
├── requirements.txt
└── .gitignore
```

---

## Getting Started

### Requirements

- Python 3.10 or newer
- CPU; the included configuration is intended for CPU use

### Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

### Run the app

The included `data.npz` and `model.pt` let you run the demo without regenerating the dataset or training the model.

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, typically `http://localhost:8501`.

---

## Usage

1. Choose a target relative gap width and normalized center frequency in the app.
2. Select **Generate** to sample eight candidate unit cells.
3. Review each candidate’s solver-estimated gap width and center frequency.
4. Select a candidate to view its band diagram.

A nonzero gap indicates that the solver found a complete gap under the project’s current discretization and assumptions.

---

## Evaluation

The checked-in evaluation covers 30 held-out targets and eight generated candidates per target. Each method therefore produces 240 candidates. The evaluation compares conditional diffusion with random training designs and nearest-neighbor retrieval.

![Evaluation metrics comparison](figures/results_table.png)

| Method | Validity rate | Condition MAE on valid designs | Diversity | Novelty |
|---|---:|---:|---:|---:|
| Conditional diffusion | 71.3% | 0.225 | 0.377 | 0.152 |
| Random training designs | 97.5% | 0.213 | 0.498 | 0.000 |
| Nearest-neighbor retrieval | 100.0% | 0.006 | 0.472 | 0.000 |

Validity is the fraction of candidates with a nonzero complete gap. Condition MAE is the average absolute error across gap width and center frequency, computed for valid candidates. Diversity is the average pairwise Hamming distance among candidates for a target. Novelty is the average distance to the closest training geometry; nearest-neighbor retrieval has zero novelty by construction.

In this evaluation, diffusion produces geometries distinct from the training set, but has lower validity and weaker target matching than the two baselines. The measurements are prototype results and should not be interpreted as evidence of practical acoustic performance.

Full per-target measurements and evaluation settings are available in [`results.json`](results.json). Additional figures, including training examples and the training loss curve, are in [`figures/`](figures/).

---

## Configuration

Shared parameters are defined in `config.py`, including the grid, material contrast, dataset size, number of training epochs, batch size, diffusion steps, and guidance strength.

To regenerate and retrain the model, run:

```bash
python data.py
python train.py
python evaluate.py
```

Dataset generation and training may take time on CPU. Dataset generation can resume from the existing `data.npz`. Running evaluation overwrites `results.json` and regenerates the report figures.

---

## Design Notes and Limitations

- The solver is an idealized 2D scalar finite-difference proxy, not a full finite-element model.
- The material phases are modeled as isotropic, lossless, and nondispersive.
- The grid and wave-vector sampling are coarse; estimated gaps may change with finer resolution or denser sampling.
- Training geometries are synthetic patterns rather than experimentally validated or optimized designs.
- Candidate verification uses the same approximate solver as dataset labeling.
- High-fidelity simulation and experimental validation are needed before applying generated designs in engineering contexts.

---

## Roadmap

- Validate candidate geometries with a full finite-element solver.
- Increase unit-cell resolution and explore 3D designs.
- Train on topology-optimization outputs and enforce manufacturability constraints.
- Condition generation on transmission loss or a full frequency response.
- Validate fabricated samples experimentally.

---

## Author

**Tirth Patel**

[LinkedIn](https://linkedin.com/in/tirth-patel-13b82333b) · [GitHub](https://github.com/TirthPatel6105) · [Email](mailto:tirthfd11@gmail.com)

