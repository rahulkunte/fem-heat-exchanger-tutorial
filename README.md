# Simulating a supercritical CO₂ heat exchanger with finite elements

A hands-on tutorial: build a small finite element solver in Python, prove that it works, then use it on a fluid that breaks the textbook formula.

Near 32 °C and 75 bar, the heat capacity of CO₂ jumps by a factor of more than 50. Ignoring this spike gives a CO₂ outlet temperature about 10 °C too high and about 13% too little heat transferred.

![Water and CO₂ temperatures along the exchanger, with real properties and with constant heat capacity](img/temperature_profiles.png)

## The tutorial

1. **[Build and verify the solver](tutorial.ipynb)**: from energy conservation to a working simulation of real CO₂.
2. **[Revisit our bachelor thesis problem](thesis_revisited.ipynb)**: redo the full study, comparing flow rates, flow directions, and constant and variable heat capacity.

GitHub shows both notebooks with all plots, so you don't need to install anything to read them.

## What you will learn

- How to turn energy conservation into finite element equations
- How to verify a solver against an exact solution
- Why solving for enthalpy instead of temperature tames the spike
- How Newton's method and sparse matrices solve the whole exchanger at once
- How parallel flow and counterflow compare
- Which checks to run before trusting a simulation

You need basic Python and calculus.

## Run it yourself

Tested with Python 3.13.

```bash
git clone https://github.com/rahulkunte/fem-heat-exchanger-tutorial.git
cd fem-heat-exchanger-tutorial
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Run the tests with `pytest`. They check the solver against exact formulas and an independent ODE solver.

## Files

| File | Contents |
|---|---|
| `tutorial.ipynb` | Part 1: build and verify the solver |
| `thesis_revisited.ipynb` | Part 2: the full study |
| `heat_exchanger.py` | The solver |
| `tests/` | Verification tests |

## Model limits

The model is one-dimensional and steady, with constant pressure and a constant overall heat transfer coefficient. In real equipment that coefficient also changes near the critical point, so treat this as a teaching model, not a design tool.

## Background

This tutorial revisits the problem studied in our bachelor thesis, *FEM studies considering supercritical CO2 as the working fluid* (Department of Mechanical Engineering, PES University, Bengaluru, 2020).

- **Thesis authors:** Bilal M.S. Siddiqui, Rahul Sanjay Kunte, Naimur Hussain and Gourab Bal
- **Guide:** Dr. Jyothiprakash K. H.

The code here is a new Python implementation written by Rahul Kunte with help from Claude. It revisits the problem with a different treatment of heat capacity (enthalpy-based, with fluid properties from CoolProp), so the numbers differ from the thesis.

## References

- S. G. Ravikumaur, K. N. Seetharamu, P. A. Aswatha Narayana, "Finite element analysis of shell and tube heat exchanger" (cited in the thesis).
- I. H. Bell et al., "Pure and Pseudo-pure Fluid Thermophysical Property Evaluation and the Open-Source Thermophysical Property Library CoolProp", *Industrial & Engineering Chemistry Research*, 2014. [doi:10.1021/ie4033999](https://doi.org/10.1021/ie4033999)
