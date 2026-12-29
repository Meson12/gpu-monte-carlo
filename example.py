import argparse
from benchmark import benchmark


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["numpy", "cupy"], default="numpy")
    parser.add_argument("--samples", type=int, default=500_000)
    args = parser.parse_args()
    for row in benchmark(args.samples, args.samples, (args.backend,)):
        print("Backend:", row["backend"])
        print("Pi:", row["pi"])
        print("European call:", row["option"])


if __name__ == "__main__":
    main()
