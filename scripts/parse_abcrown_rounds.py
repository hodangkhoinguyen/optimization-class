"""Per-BaB-round cost of stock alpha-beta-CROWN from its log: batch size and alpha/beta optimisation time.

  python scripts/parse_abcrown_rounds.py baselines/abcrown_stock/results_gpu_bab_variant/*.log
abcrown prints, per round, "BaB round N", "batch: B" and "alpha/beta optimization time: T" (T covers its
``solver.beta-crown.iteration`` iterations). Prints per log: rounds, domains, total optimisation time,
and ms per iteration per 1,000 domains (vs our batched mini-verifier).
"""
import re
import sys
import statistics as st


def parse(path, iters=20):
    rounds = []
    batch = None
    in_bab = False
    for line in open(path, errors="replace"):
        if line.startswith("BaB round"):
            in_bab = True
        m = re.match(r"batch: (\d+)", line)
        if m and in_bab:
            batch = int(m.group(1))
        m = re.match(r"alpha/beta optimization time: ([\d.eE+-]+)", line)
        if m and in_bab and batch is not None:
            rounds.append((batch, float(m.group(1))))
            batch = None
    return rounds


def main():
    for p in sys.argv[1:]:
        r = parse(p)
        if not r:
            print(f"{p}: no BaB rounds")
            continue
        res = [l for l in open(p, errors="replace") if l.startswith("Result:")]
        per_it = [1e3 * t / 20 for b, t in r]
        big = [(b, t) for b, t in r if b >= 512]
        print(f"{p.split('/')[-1]}: {len(r)} rounds, {sum(b for b, _ in r)} parent domains, "
              f"opt time {sum(t for _, t in r):.1f}s, median ms/iteration {st.median(per_it):.2f}"
              + (f", rounds with batch>=512: median batch {st.median(b for b, _ in big):.0f}, "
                 f"median ms/iteration {st.median(1e3 * t / 20 for _, t in big):.2f}" if big else "")
              + f" | {res[-1].strip() if res else 'no result line'}")


if __name__ == "__main__":
    main()
