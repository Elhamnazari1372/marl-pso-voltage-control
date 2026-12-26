# Hybrid MARL-PSO for Active Voltage Control

This is the code for our paper [A hybrid multi-agent deep actor-critic learning and particle swarm optimization algorithm for active voltage control in smart grids with renewable energies](https://doi.org/10.1016/j.prime.2025.101075) (e-Prime, 2025).

This repository is a modified copy of [MAPDN](https://github.com/Future-Power-Networks/MAPDN) by Jianhong Wang et al. (commit [`35f9386`](https://github.com/Future-Power-Networks/MAPDN/commit/35f9386)). The environment, the MARL algorithms and the training code are from MAPDN. We added the PSO step in testing, see [Changes to MAPDN](#changes-to-mapdn). If you use this code, please cite [both papers](#citation).

## Method

Each PV inverter is an agent that controls its reactive power to keep the bus voltages between 0.95 and 1.05 p.u. and reduce the power loss. The policies are trained as in MAPDN. During testing, the MARL action is used as the initial position of one PSO particle (the others are random), and PSO searches for the joint action with the lowest total line loss. PSO is not used in training.

![Power loss on the 33-bus network](img/case33_l1_power_loss.png)

Power loss on the 33-bus network with the L1 barrier (mean and range over the power lines).

## Installation

```bash
conda env create -f environment.yml
conda activate marl-pso
```

On Windows, if a script hangs at the start, numba probably cannot write its cache. Set another folder for it:

```powershell
$env:NUMBA_CACHE_DIR = "$env:TEMP\numba"
```

### Data

Download the [data](https://drive.google.com/file/d/1-GGPBSolVjX1HseJVblNY3KoTqfblmLh/view?usp=sharing) provided by MAPDN (about 9 GB unzipped) and put it here:

```
environments/var_voltage_control/data/case33_3min_final
environments/var_voltage_control/data/case322_3min_final
```

## Usage

### Training

```bash
python train.py --alg maddpg --alias 0 --mode distributed --scenario case33_3min_final --voltage-barrier-type l1 --save-path trial
```

The model is saved in `trial/model_save`. In the paper we used `maddpg`, `coma`, `iddpg` and `mappo`, with `case33_3min_final` and `l1` for the 33-bus network and `case322_3min_final` and `bowl` for the 322-bus network.

### Testing

```bash
# MARL
python test.py --alg maddpg --alias 0 --scenario case33_3min_final --voltage-barrier-type l1 --save-path trial

# MARL-PSO
python test.py --alg maddpg --alias 0 --scenario case33_3min_final --voltage-barrier-type l1 --save-path trial --pso
```

The bus voltages, line losses and powers of each step are saved in a `test_record_*.pickle` file in the current folder (with `-pso` in the name for MARL-PSO). With PSO, each step takes about 2 to 3 s on a laptop, so a full test (480 steps) takes around 15 to 25 minutes.

The arguments are the same as in MAPDN, plus `--pso`:

* `--save-path` is the same path used in training (the parent of `model_save`).
* `--test-mode` is `single` (one day, set with `--test-day`, default 730) or `batch` (10 random episodes).
* `--render` shows the environment.
* `--pso` runs PSO after the MARL action.

The PSO parameters (10 particles, 10 iterations, `c1 = 1.5`, `c2 = 2`, `w = 1`, damping `0.995`, bounds `[0, 0.2]`) are in `PSOConfig` in [utilities/pso.py](utilities/pso.py).



## Changes to MAPDN

| File | Change |
| --- | --- |
| `utilities/pso.py` | new, PSO |
| `utilities/tester.py` | PSO step after the MARL action |
| `environments/var_voltage_control/voltage_control_env.py` | added `evaluate_line_loss` (PSO cost) |
| `test.py` | latest version from MAPDN, added `--pso` |
| `utilities/util.py` | added `setup_voltage_control_scenario` from the latest MAPDN (needed by `test.py`) |
| `train.py` | creates the output folder, fixed a string comparison |
| `environment.yml` | only the needed packages, replaces `environment_win.yml` |
| `README.md`, `img/` | rewritten for this paper |

The rest is the same as MAPDN, see the [MAPDN README](https://github.com/Future-Power-Networks/MAPDN#readme) for the other algorithms, the 141-bus network and the MATLAB baselines.

## Citation

Our paper:

```bibtex
@article{nazari2025hybrid,
  title   = {A hybrid multi-agent deep actor-critic learning and particle swarm optimization algorithm for active voltage control in smart grids with renewable energies},
  author  = {Nazari, Elham and Nazari, Negar and Hosseini Semnani, Samaneh and Ahmadzadeh, Mohammad Reza},
  journal = {e-Prime - Advances in Electrical Engineering, Electronics and Energy},
  volume  = {13},
  pages   = {101075},
  year    = {2025},
  doi     = {10.1016/j.prime.2025.101075}
}
```

MAPDN:

```bibtex
@inproceedings{NEURIPS2021_1a672771,
  title     = {Multi-Agent Reinforcement Learning for Active Voltage Control on Power Distribution Networks},
  author    = {Wang, Jianhong and Xu, Wangkun and Gu, Yunjie and Song, Wenbin and Green, Tim C},
  booktitle = {Advances in Neural Information Processing Systems},
  editor    = {M. Ranzato and A. Beygelzimer and Y. Dauphin and P.S. Liang and J. Wortman Vaughan},
  volume    = {34},
  pages     = {3271--3284},
  publisher = {Curran Associates, Inc.},
  year      = {2021},
  url       = {https://proceedings.neurips.cc/paper/2021/file/1a6727711b84fd1efbb87fc565199d13-Paper.pdf}
}
```

## License

MIT License, Copyright (c) 2021 Jianhong Wang (from MAPDN), see [LICENSE](LICENSE).
