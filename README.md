# Optical tensor quantum simulation

## Install

```bash
python -m pip install -r requirements.txt
```

Run commands from the package root. CUDA is recommended for optical propagation.

## Code

- `deutsch/`: Deutsch-algorithm simulation and plotting.
- `grover_mps/`: bond-2 Grover simulation, size scaling, dense-contraction benchmark, and brickwork benchmark.

## Included data

- `grover_all_targets_q0351/`: processed 128-target, 12-iteration Grover results.
- `grover_size_scaling_n3_n6/`: all targets for 3–6 qubits.
- `dense_mps_bond_scaling/`: 20 samples for each bond dimension 1, 2, 4, and 8.
- `brickwork_mps_scaling/`: 10 random circuits, depths 1–6, and maximum bond dimensions 2, 4, and 8.

The processed Grover data do not include per-target HDF5 files, saved tensors, or raw optical fields.

## Plot included results

```bash
python grover_mps/plot_grover_processed_results.py --no-show
python grover_mps/plot_two_benchmark_figures.py --output-dir benchmark_two_figures
```

## Run simulations

```bash
python deutsch/Deutsch_algorithm_POTMM_8w.py
python grover_mps/Grover_POTMM_bond2_configurable.py
python grover_mps/Grover_POTMM_all_targets_capture.py --start-target 0 --end-target 127 --no-fields
python grover_mps/Grover_POTMM_size_scaling.py --min-qubits 3 --max-qubits 6
python grover_mps/test_dense_mps_bond_scaling.py --samples-per-bond 20
python grover_mps/test_brickwork_mps_scaling.py --num-qubits 8 --max-depth 6 --samples 10 --bonds 2 4 8
```

Code modification and organization were assisted by ChatGPT 5.6 Sol.
