"""Step 6: Monte Carlo against Q-learning.

Both agents play the same number of hands, explore equally often, and use the
same learning rate rule. Each is trained several times, because a single run
could just be lucky. Scores come from the answer key in exact.py, so there is no
luck in the grading.

    python compare.py          explore only on the first move of each hand
    python compare.py always   explore 10% of the time on every move
"""
import os
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import charts
from agent import MonteCarloAgent
from exact import solve
from experiments import CHART
from q_agent import QLearningAgent

AGENTS = {"Monte Carlo": MonteCarloAgent, "Q-learning": QLearningAgent}
CHECKPOINTS = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000]
RUNS = 8

# For each way of exploring: agent settings, chart title, chart file
EXPLORING = {
    "first": ({"epsilon": 1.0, "first_move_only": True},
              "With first-move exploring, Monte Carlo almost catches up",
              "comparison_first_move.png"),
    "always": ({"epsilon": 0.1},
               "Q-learning needs fewer hands to play well",
               "comparison.png"),
}


def one_run(job):
    """Train one agent. Returns its score at each checkpoint, and its mistakes."""
    name, seed, settings = job
    random.seed(seed)
    agent = AGENTS[name](**settings)
    scores, done = [], 0
    for target in CHECKPOINTS:
        agent.train(target - done)
        done = target
        scores.append(solve(agent.best_action)[0])

    best_q = solve()[1]
    mistakes = [state for state in CHART
                if best_q[state][agent.best_action(state)] < max(best_q[state])]
    return scores, mistakes


if __name__ == "__main__":
    best = solve()[0]
    settings, title, path = EXPLORING[sys.argv[1] if len(sys.argv) > 1 else "first"]
    jobs = [(name, seed, settings) for name in AGENTS for seed in range(1, RUNS + 1)]
    with ProcessPoolExecutor(min(RUNS, (os.cpu_count() or 2) // 2 or 1)) as pool:
        results = list(pool.map(one_run, jobs))

    curves = {name: [scores for (n, *_), (scores, _) in zip(jobs, results) if n == name]
              for name in AGENTS}
    mistakes = {name: [m for (n, *_), (_, m) in zip(jobs, results) if n == name]
                for name in AGENTS}

    print(f"Average reward per hand, mean of {RUNS} runs (best possible {best:+.4f})")
    print(f"{'hands trained':>13}" + "".join(f"{name:>14}" for name in AGENTS))
    for i, hands in enumerate(CHECKPOINTS):
        means = [sum(run[i] for run in curves[name]) / RUNS for name in AGENTS]
        print(f"{hands:>13,}" + "".join(f"{mean:>+14.4f}" for mean in means))

    for name in AGENTS:
        counts = [len(m) for m in mistakes[name]]
        common = Counter(state for m in mistakes[name] for state in m).most_common(4)
        print(f"\n{name}: wrong in {sum(counts) / RUNS:.1f} of {len(CHART)} states "
              f"on average (runs: {counts})")
        for (total, card, usable_ace), times in common:
            print(f"   {total} vs {card}{' usable ace' if usable_ace else ''}: "
                  f"wrong in {times} of {RUNS} runs")

    charts.comparison(CHECKPOINTS, curves, best, title, path)
    print(f"\nSaved {path}")
