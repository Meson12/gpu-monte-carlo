# GPU Monte Carlo Engine

A small Monte Carlo simulation benchmark with a NumPy CPU implementation and an optional CuPy GPU implementation.

## Features
- Estimate π with random sampling
- Estimate a European call option price under geometric Brownian motion
- Compare CPU NumPy and optional CUDA-backed CuPy execution
- Report runtime and simulation standard error
- Reproducible seeds and correctness tests

## Setup
CPU:
```bash
pip install -r requirements.txt
python example.py
python -m unittest discover -s tests -v
```

Optional GPU support:
```bash
pip install cupy-cuda12x
python example.py --backend cupy
```
Install the CuPy build matching your CUDA environment. A compatible NVIDIA GPU and CUDA runtime are required.

## Notes
GPU execution is not guaranteed to be faster for small workloads because kernel launch and data-transfer overhead can dominate. The option pricer reports a Monte Carlo standard error; it is a simulation estimate, not a guaranteed bound on model error. The model assumes geometric Brownian motion and omits dividends.
