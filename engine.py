"""Monte Carlo routines with NumPy CPU and optional CuPy GPU backends."""

import time
import numpy as np


def _backend(name):
    if name == "numpy":
        return np
    if name == "cupy":
        try:
            import cupy as cp
        except ImportError as exc:
            raise RuntimeError("CuPy is not installed; install a CUDA-compatible cupy package") from exc
        return cp
    raise ValueError("backend must be 'numpy' or 'cupy'")


def estimate_pi(n_samples=1_000_000, seed=0, backend="numpy"):
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    xp = _backend(backend)
    start = time.perf_counter()
    rng = xp.random.RandomState(seed)
    points = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
    inside = xp.sum(xp.sum(points * points, axis=1) <= 1.0)
    estimate = 4.0 * float(inside.get() if backend == "cupy" else inside) / n_samples
    if backend == "cupy":
        xp.cuda.Stream.null.synchronize()
    return {"estimate": estimate, "absolute_error": abs(estimate - np.pi),
            "runtime_seconds": time.perf_counter() - start, "samples": n_samples}


def price_european_call(spot, strike, rate, volatility, maturity, n_paths=500_000,
                        seed=0, backend="numpy"):
    """Risk-neutral GBM Monte Carlo call price with standard error."""
    if min(spot, strike, volatility, maturity, n_paths) <= 0:
        raise ValueError("spot, strike, volatility, maturity and n_paths must be positive")
    if not np.isfinite(rate):
        raise ValueError("rate must be finite")
    xp = _backend(backend)
    start = time.perf_counter()
    rng = xp.random.RandomState(seed)
    z = rng.standard_normal(n_paths)
    terminal = spot * xp.exp((rate - 0.5 * volatility**2) * maturity
                             + volatility * np.sqrt(maturity) * z)
    discounted_payoff = xp.exp(-rate * maturity) * xp.maximum(terminal - strike, 0.0)
    mean = xp.mean(discounted_payoff)
    std = xp.std(discounted_payoff, ddof=1)
    if backend == "cupy":
        xp.cuda.Stream.null.synchronize()
        price, sample_std = float(mean.get()), float(std.get())
    else:
        price, sample_std = float(mean), float(std)
    stderr = sample_std / np.sqrt(n_paths)
    return {"price": price, "standard_error": stderr,
            "ci95": (price - 1.96 * stderr, price + 1.96 * stderr),
            "runtime_seconds": time.perf_counter() - start,
            "paths": n_paths, "backend": backend}
