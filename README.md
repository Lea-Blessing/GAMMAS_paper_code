# GAMMAS Project: An Inverse Boundary Value Problem for the PME 

This folder contains the python code and the latex source code for the paper:

**"[An Inverse Boundary Value Problem for the Porous Medium Equation - Theory and Numerical Methods]"**  
submitted to the journal **GAMMAS**, [November 2025].

---

## Overview

This project includes:
- Python code to run the simulations described in the paper.
- Jupyter Notebooks to visualize the simulation resulzs.
- All figures and data used in the study.

---

## Requirements

This code is designed to run **inside a FEniCS Docker container**. We recommend the official image:

```bash 
docker run -ti \ -v $(pwd):/home/fenics/shared -w /home/fenics/shared quay.io/fenicsproject/stable:latest
```

After launching the container, install the required Python packages using:

pip3 install --upgrade pip
pip3 install --upgrade scipy
pip3 install pandas datetime scikit-learn scikit-optimize


## Code Structure

This folder has the structure
.
├── Experiments_Epsilon/
│   ├── Data/                                     # all required data files
│   ├── Tables/                                   # all generated Latex tables
|   ├── bayesian_inversion_epsilon.py             # forward and inverse solver for porosity coefficient
|   ├── data_visualization_epsilon.py             # auxiliary functions for interpreting the inversion results
|   ├── Parallel_Epsilon_Experiments.ipynb        # jupyter notebook for evaluating the inversion results
|   ├── parallel_experiments_epsilon.py           # main file for running the simulation regarding the porosity coefficient
│   └── parallel_preparations_epsilon.py          # additional script for testing different hyperparameters
├── Experiments_Gamma/
│   ├── Data/                                     # all required data files
│   ├── Tables/                                   # all generated Latex tables
|   ├── bayesian_inversion.py                     # inverse solver for diffusion coefficient (Bayesian inversion)
|   ├── Classical_Inversion_Experiments.ipynb     # jupyter notebook for evaluating classical inversion results for diffusion coefficient
|   ├── data_visualization.py                     # auxiliary functions for interpreting the inversion results
|   ├── forward_problem_bayes.py                  # forward solver for Bayesian inversion approach for diffusion coefficient
|   ├── forward_problem.py                        # forward solver for classical inversion approach for diffusion coefficient
|   ├── parallel_experiments_gamma.py             # main file for running the simulation regarding the porosity coefficient (Bayesian inversion)
|   ├── Parallel_Gamma_Experiments.ipynb          # jupyter notebook for evaluating the Bayesian inversion results
│   └── parallel_preparations_gamma.py            # additional script for testing different hyperparameters
├── Manuscript/
|   ├── LaTeX_Source_Files.zip                    # zip file containing the latex source code for the manuscript
|   └── supplementary_material.pdf                # pdf containing the supplementary material
├── Pictures                                      # generated plots
└── README.md                                     # This file

## Running the Simulation

From inside the Docker container and in the appropriate directory run:

Classical_Inversion_Experiments.ipynb                                                                                          # Classical Inversion of diffusion coefficient
parallel_experiments_gamma.py           -> vizualize/interpret results via executing Parallel_Gamma_Experiments.ipynb          # Bayesian inversion of diffusion coefficient
parallel_experiments_epsilon.py         -> vizualize/interpret results via executing Parallel_Epsilon_Experiments.ipynb        # Bayesian inversion of porosity coefficient

! Attention: the original simulation results are already provided, if you don't want to override them, just execute the jupyter notebooks or change the name of the stored files!

## Reproducability

The code was tested with:

FEniCS: quay.io/fenicsproject/stable:latest

Python: 3.x (inside the container)

Additional Python packages:

    scipy >= 1.5.4
    pandas >= 1.1.5
    datetime
    scikit-learn >= 0.24.2
    scikit-optimize >= 0.9.0