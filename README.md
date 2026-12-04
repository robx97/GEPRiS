# GEPRiS
GEPRiS (**G**amma-**E**lectron-**P**ositron **R**esponse **i**n **S**cintillator) is a Python-based package that models and fits the energy non-linearity in liquid scintillator for gammas, electrons and positrons.

By simulating the spectrum of secondary $\delta$-electrons produced by mono-energetic gammas and applying a physical quenching, instrumental non-linearity and resolution model, GEPRiS enables joint fitting of calibration data (e.g., $^{137}\text{Cs}$, $^{54}\text{Mn}$, $^{68}\text{Ge}$, $^{60}\text{Co}$, $^{40}\text{K}$, $n\text{H}$, $\text{AmC}$) alongside continuous beta spectra (such as $^{12}\text{B}$).

---

## Repository Structure

* `model.py`: Contains `ScintillatorModel`, which loads pre-simulated $\delta$-electron histograms and computes the predicted energy non-linearity (`scint_model`) and energy resolution (`juno_resolution`).
* `datasets.py`: Data structures and loaders (`GammaDataset`, `BetaDataset`, `RebinnedHist`, etc.) for calibration gamma points and continuous beta spectra.
* `parameters.py`: Defines `FitParams` to manage model parameters, initial values, bounds, and fixed/free states.
* `fitter.py`: Implements `Fitter` to perform $\chi^2$ minimization across one or multiple datasets simultaneously.
* `plotting.py`: Visualization utilities for inspecting $\delta$-electron distributions, non-linearity curves, resolution curves, fitted spectra, and residuals.
* `inputs/`: Directory containing pre-simulated detector response histograms (e.g., $\delta$-electron energy distributions for various gamma energies).
* `data/`: Directory containing experimental calibration datasets (e.g., `Gamma_Jun08_Tot.txt`) and continuous beta spectra (e.g., $^{12}\text{B}$ ROOT/text files).

---

## Quickstart & Running a Fit

Below is an end-to-end workflow showing how to initialize the model, inspect inputs, prepare datasets, run a combined fit, and generate final diagnostic plots.

### 1. Initialize the Scintillator Model & Inspect Inputs
```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from model import ScintillatorModel
from datasets import GammaDataset, BetaDataset
from fitter import Fitter
from parameters import FitParams
from plotting import *

# Define scintillator density (g/cm^3) and path to simulated delta-electron inputs
rho = 0.86
data_path = "./inputs/"

model = ScintillatorModel(rho, data_path)

# Optional: inspect underlying delta-electron spectra
for energy, (bin_centers, counts) in model.gamma_hists.items():
    if 1.26 <= energy <= 7.0:
        plt.plot(bin_centers, counts, label=f"{energy:.2f} MeV")
```

### 2. Configure Parameters and Run the Fitter
Initialize `FitParams` with starting values, bounds, and fixed/free flags for the non-linearity ($A$, $k_B$, $k_C$, $p_0$) and resolution ($a$, $b$, $c$) parameters, attach your datasets, and execute the minimization:

```python
# Initialize parameters (adjust initial values, bounds, or fixed flags as needed)
params = FitParams()

# Initialize datasets (check datasets.py for exact constructor signatures)
gamma_ds = GammaDataset(
    energy=energy_array,
    evis=evis_array,
    nl=gamma_data,
    nl_err=gamma_err,
    res=sigma_array,
    res_err=err_sigma,
    sources=source
)

# Optional: load continuous beta spectrum (e.g., 12B)
# beta_ds = BetaDataset(...)

# Initialize the Fitter and run optimization
fitter = Fitter(model=model, params=params, datasets=[gamma_ds])
result = fitter.fit()

# Print best-fit parameter values, uncertainties, and chi2/ndf
fitter.print_results()
```
---

