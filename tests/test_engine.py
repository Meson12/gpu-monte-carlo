import unittest
import numpy as np
from engine import estimate_pi, price_european_call


class EngineTests(unittest.TestCase):
    def test_pi_reproducible_and_reasonable(self):
        a = estimate_pi(100_000, seed=12)
        b = estimate_pi(100_000, seed=12)
        self.assertEqual(a["estimate"], b["estimate"])
        self.assertLess(a["absolute_error"], 0.03)

    def test_call_price_positive(self):
        result = price_european_call(100, 100, .03, .2, 1, n_paths=100_000, seed=4)
        self.assertGreater(result["price"], 0)
        self.assertGreater(result["standard_error"], 0)
        self.assertEqual(len(result["ci95"]), 2)

    def test_invalid_paths(self):
        with self.assertRaises(ValueError):
            price_european_call(100, 100, .03, .2, 1, n_paths=0)

    def test_backend_validation(self):
        with self.assertRaises(ValueError):
            estimate_pi(100, backend="unknown")


if __name__ == "__main__":
    unittest.main()
