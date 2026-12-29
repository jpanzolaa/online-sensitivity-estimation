# online-sensitivity-estimation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25735281.svg)](https://doi.org/10.5281/zenodo.25735281)

Code and data for the study *When and How to Use Online Sensitivity Estimation in Newton-Raphson and PID Control: A Comparative Simulation Study* (John Petearson Anzola Anzola, Fundación Universitaria Los Libertadores).

Newton-Raphson and PID controllers can use a fixed plant sensitivity or estimate it online. The study compares both options with equal tuning budgets, to find when estimation pays off and how the estimate is best used.

![Error against the size of the gain change](figures/gain_sweep.png)

**Main results.** Change of the median IAE when the sensitivity is estimated online, with respect to the fixed version of the same control law (error-priority / balanced objective):

| Case | Control law | Change |
|---|---|---|
| Linear plant, no drift | NR-PD | +1.1 % / +1.2 % |
| CSTR, reasonable nominal model | NR-PD | +18.8 % / +19.9 % |
| Gain drift, anticipated in the tuning | Self-tuning PID | -2.3 % / -2.7 % |
| Gain drift, not anticipated | NR-PD | -71.1 % / -68.6 % |
| Gain drift, not anticipated | Self-tuning PID | -46.7 % / -61.3 % |
| Gain drift, not anticipated | NR flow | -58.1 % / -52.1 % |

Part of the last benefit needs no estimation: a fixed PID tuned with a maximum sensitivity of 1.4 had an error similar to that of the adaptive NR-PD. All the cases and the 95 % intervals are in `results/tables/estimation_effect.tex` and `results/effect.json`. The evidence is numerical: no physical plant was used.

## Names

| In the code | Meaning |
|---|---|
| `s1`, `s2` | Single-loop plants, linear and nonlinear |
| `drift`, `drift_blind` | Plant with gain drift, anticipated or not in the tuning scenarios |
| `thermal` | Quantized thermal model |
| `cstr` | Exothermic reactor, two inputs and two outputs |
| `error`, `balanced` | Tuning objectives: error only, or error plus control variation |

## Contents

| Path | Contents |
|---|---|
| `src/fair_benchmark.py` | Plants, controllers, random scenarios, tuning and evaluation |
| `src/fair_report.py` | Performance, parameter, repeatability and ablation tables; figures; estimator quality |
| `src/estimation_effect.py` | Effect of estimation, with medians over 10 tunings |
| `src/how_decomposition.py` | Contribution of the time constant, derivative action and prediction |
| `src/robustness.py` | Sweep of the gain change and PID with a robustness constraint |
| `src/cstr_mismatch.py`, `src/projection_ablation.py` | Errors in the reactor model, and removal of the orientation projection |
| `src/stability_verification.py` | Numerical verification of the stability theorem |
| `src/step_timing.py` | Computing time per control step |
| `results/` | Tuned parameters and results (JSON), and the LaTeX tables |
| `figures/` | Figures; the paper uses `comparativa_cstr_mimo`, `gain_sweep` and `comparativa_adaptativa_caja_negra` |
| `video/` | Supplementary video (3 min 55 s, no audio) and the script that builds it |

`results/tables/stability.tex` was assembled by hand from `results/stability_*.json`. The other tables in that folder are written by the scripts. The table on errors in the reactor model has no `.tex` file here: its data are in `results/cstr_mismatch.json`.

## Use

Python 3.12, NumPy and Matplotlib (`pip install -r requirements.txt`). Some scripts start 9 or more parallel processes. Some console messages are in Spanish.

From the stored results, in less than a minute:

```
python src/fair_benchmark.py validate    # checks the vectorized simulations against the initial code
python src/fair_report.py
python src/estimation_effect.py
python src/how_decomposition.py
python src/robustness.py
```

The full computation overwrites the files in `results/`. All random seeds are fixed. Run it in this order:

```
python src/fair_benchmark.py run s1      # also s2, cstr, drift, drift_blind, thermal
python src/how_decomposition.py run
python src/robustness.py run
python src/cstr_mismatch.py
python src/projection_ablation.py
python src/stability_verification.py siso    # also time, cstr, cover
python src/step_timing.py                # depends on the computer
```

The full computation was repeated from an empty set of results on the same computer (Windows 11, versions in `requirements.txt`), except for the timing. It gave the same tuned parameters, tables and figures; the stored numbers matched exactly or up to rounding (relative differences below 1e-12). Other platforms or library versions may give small differences.

## Video

`video/supplementary_video.mp4` shows six side-by-side comparisons. The curves are simulated again with the stored parameters, and the script checks that they give the stored errors. The tunings and scenarios shown are those nearest to the medians. It needs `ffmpeg`:

```
python video/make_video.py OUT cards    # also c1, c2, c3, c4, c5, c6
python video/make_video.py OUT join
```

## Use of generative AI

The author prepared the initial version of the simulation code without the use of AI tools. The code of this repository was then written and run with Claude Opus 5.6 (Anthropic) through Claude Code, under the direction of the author.

## Licence

MIT.
