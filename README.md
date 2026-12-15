# Coffee Flow

A 1D finite volume model of pour-over coffee extraction. Water flows down through a bed of
grounds, dissolves coffee out of the grains as it goes, and drains into the cup.

> **Status:** Archived (Dec 2026). Output: a 1D finite-volume model of pour-over extraction with configurable pour schedules, a test suite and figures. Not under development.

![Bed animation](figures/bed.gif)

The project asks one question: **how does the pour schedule affect how evenly
the bed is extracted?** You can pour at a constant rate, in pulses, on a ramp,
in an oscillation, or with any function you write. The model then shows how
extraction varies with depth and how much coffee reaches the cup.

The model is a simplified version of the extraction model in
[*Systematically Improving Espresso: Insights from Mathematical Modeling and
Experiment*](https://www.researchgate.net/publication/338760889_Systematically_Improving_Espresso_Insights_from_Mathematical_Modeling_and_Experiment)
(Cameron et al., *Matter*, 2020). It has one coffee species, one particle size,
a saturated bed and uniform flow.

**Results, validation and figures are in [FINDINGS.md](FINDINGS.md).**

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/h-livv/coffee-flow.git
cd coffee-flow
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

pytest -v          # run the test suite
python plots.py    # regenerate the figures in figures/
```

## Layout

```
model.py        parameters, rate law, and the ODE right-hand side
schedules.py    pour schedules Q(t) and equal-water rescaling
simulate.py     runs the solver from a fresh bed
plots.py        figures and animation (saved to figures/)
test_model.py   test suite
FINDINGS.md     results and figures
```
