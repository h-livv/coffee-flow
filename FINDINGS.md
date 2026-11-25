# Findings

1D finite-volume model of coffee extraction in a saturated bed, simplified from Cameron et al. (2020), Eq. 18.

## Model

$$\partial_t c + Q(t)\,\partial_z c = \mathrm{Da}\,R,\qquad \partial_t s = -\gamma\,\mathrm{Da}\,R,\qquad R = s(s - rc)(1-c)$$

- `c`: water strength (1 = saturated). `s`: coffee left in grains (1 = full).
- `z`: depth (0 = top, 1 = bottom). `t`: time in bed-flushes, where one flush replaces all the pore water once.
- `Da`: dissolving speed vs. flushing speed. `r`: water capacity vs. grain content. `γ = r(1−φ_s)/φ_s`.
- Assumptions: saturated bed, no axial diffusion, one particle size, well-mixed grains.
- Numerics: upwind finite volume, N = 100 boxes, `solve_ivp` (RK45, or LSODA when Da is large).
- Default parameters: Da = 15, r = 0.3, φ_s = 0.7 (so γ ≈ 0.129), N = 100, t_end = 15, constant pour Q = 1.

## Validation

| Check | Result |
|---|---|
| Unit tests (`pytest`) | 12/12 pass |
| Mass conservation over a run | drift ~2e-15 |
| No-pour equilibrium | water saturates (c = 1), grains settle at s = 1 − γ ≈ 0.871; matches hand calculation |
| Discrete steady state (linear rate) | matches exact formula to 1e-7 |
| Grid convergence | slope 0.99 (first order, as expected) |

![Grid convergence](figures/convergence.png)

*Error against the exact steady state `c(z) = 1 − exp(−Da z / Q)` (linear rate, frozen grains). The slope-1 line confirms first-order upwind.*

## Observations

### 1. Default run

- The top extracts more than the bottom, but by the end the gap is small: 0.97 vs 0.92 (mean 0.95).
- 94.5% of the coffee reaches the cup.
- The outlet reaches saturation at t ≈ 1, when the first water reaches the bottom. It stays above 0.95 until t ≈ 4, then falls below 0.5 at t ≈ 6.9, when the extraction front reaches the bottom.

![Single run](figures/run.png)

*Pour schedule, heatmaps of c and s over depth and time, final extraction profile, and what reaches the cup.*

### 2. Pour schedule affects uniformity, and the best schedule depends on the parameters

All five schedules use equal total water (15 pore volumes over t = 15). cv = std / mean of the final extraction profile.

| Schedule | cv | Mean extraction |
|---|---|---|
| Ramp down | 0.0113 | 0.950 |
| Constant | 0.0140 | 0.947 |
| Sinusoid | 0.0141 | 0.946 |
| Smooth pulses | 0.0149 | 0.943 |
| Ramp up | 0.0218 | 0.933 |

- All schedules extract almost everything by t = 15 (mean 0.93–0.95), so the differences in uniformity are small in absolute terms.
- Ramping down (pouring fast first, then slowing) is the most uniform: about 20% lower cv than a constant pour, and it also extracts slightly more.
- Ramping up is the worst on both measures: about 55% higher cv than constant.
- The sinusoid is indistinguishable from a constant pour. Pulsing is slightly *worse* than a constant pour here (about 6% higher cv). With the earlier settings (Da = 1, r = 1, φ_s = 0.8) it was the most uniform, so the ranking of schedules is not universal: it changes with Da, r and φ_s.
- Proposed explanation, not yet tested: at large Da the water saturates within a short distance whatever the pour, so pausing gains little. What helps is getting more fresh water through early, while the front is still near the top.

![Schedule comparison](figures/compare.png)

*Five schedules at equal total water: pour rates, final extraction profiles, coffee reaching the cup, and the cv ranking.*

### 3. Extraction travels down the bed as a wave

Default settings, constant pour.

- An extraction front moves from top to bottom at a near-constant speed. The time each depth becomes half-empty grows linearly with depth: about 0.6 at the top, 3.5 at mid-bed, 6.8 at the bottom. That's about **0.16 bed/flush**.
- Above the front the grains are spent and the water is weak; below it the water is saturated and the grains are still mostly full.
- **Da sets how sharp the front is.** Water needs roughly Q/Da of the bed height to approach saturation, and that sets the front width.
- **Front speed from conservation (derivation):** v = QΔc / (Δc + Δs/γ). With the state ahead of the front (c ≈ 0.99, s ≈ 0.86) and spent grains behind it, this gives v ≈ 0.128.
- The measured speed is about 25% faster than this at Da = 15. The gap closes as Da grows: 0.159 at Da = 15, 0.142 at Da = 50, 0.131 at Da = 200. At finite Da the grains behind the front aren't fully empty, so Δs is smaller than assumed and the front moves faster.
- **Early transient:** in the first ~0.5 flush, each slice saturates its own pore water. That costs the grains about γ ≈ 0.13, which is why grains below the front sit near s ≈ 0.86, not 1.

![Bed animation](figures/bed.gif)

*The bed over time: left, the column coloured by water strength c; right, the c and s profiles against depth.*

### 4. Strength vs. yield trade-off (default run)

| Stop at t | Fraction in cup | Cup strength |
|---|---|---|
| 2 | 0.25 | 0.95 |
| 4 | 0.50 | 0.97 |
| 8 | 0.84 | 0.81 |
| 15 | 0.95 | 0.49 |

- The fraction in the cup always increases with time. Cup strength peaks at t ≈ 4, then falls, because once the front reaches the bottom the outlet water is weak and dilutes the cup.
- Stopping at t ≈ 8 instead of 15 keeps 84% of the yield at a much stronger cup (0.81 vs 0.49).
- The model reproduces the standard brewing control-chart trade-off: longer brews give more extraction but a weaker cup.

## Limitations

- One lumped "coffee" species, so no flavour differentiation.
- No diffusion inside grains, so the fast-then-slow extraction from fines and boulders is missing.
- Saturated bed from t = 0, so no wetting or bloom phase and no draining.
- Uniform flow: no channelling and no fines migration.
- Parameters are exploratory and not fitted to real coffee data.

## Next steps

1. Sweep γ at large Da and compare measured vs. predicted front speed.
2. Map which schedule is most uniform across (Da, r, φ_s), to find where the ranking flips.
3. Optimise over pour schedules for minimum cv at fixed water and fixed mean extraction.
4. Add a second particle size (fines vs. boulders) and compare with Cameron et al.

## Reproducing the figures

```bash
python plots.py   # writes everything to figures/
```

## References

- M. I. Cameron et al., "Systematically Improving Espresso: Insights from
  Mathematical Modeling and Experiment," *Matter* 2(3), 631–648 (2020).
  [ResearchGate](https://www.researchgate.net/publication/338760889_Systematically_Improving_Espresso_Insights_from_Mathematical_Modeling_and_Experiment)