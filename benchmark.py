"""Run comparable CPU/GPU workloads with identical seeds."""

from engine import estimate_pi, price_european_call


def benchmark(n_samples=1_000_000, n_paths=500_000, backends=("numpy",)):
    rows = []
    for backend in backends:
        pi = estimate_pi(n_samples=n_samples, seed=123, backend=backend)
        option = price_european_call(100, 100, 0.03, 0.2, 1.0,
                                     n_paths=n_paths, seed=123, backend=backend)
        rows.append({"backend": backend, "pi": pi, "option": option})
    return rows
