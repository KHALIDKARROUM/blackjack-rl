"""Step 6: Monte Carlo against Q-learning.

Both agents play the same number of hands, explore equally often, and use the
same learning rate rule. Each is trained several times, because a single run
could just be lucky. Scores come from the answer key in exact.py, so there is no
luck in the grading.

    python compare.py          the game with double down
    python compare.py first    only hit and stand
    python compare.py always   only hit and stand, exploring on every move
"""
import os
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import charts
from agent import MonteCarloAgent
from blackjack import ALL_MOVES, BASIC_MOVES
from exact import solve
from experiments import CHART
from q_agent import QLearningAgent

AGENTS = {"Monte Carlo": MonteCarloAgent, "Q-learning": QLearningAgent}
CHECKPOINTS = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000]
RUNS = 8

# For each comparison: agent settings, chart title, chart file
COMPARISONS = {
    "double": ({"epsilon": 1.0, "first_move_only": True, "can_double": True},
               "With double down, Q-learning keeps a small lead",
               "comparison_double.png"),
    "first": ({"epsilon": 1.0, "first_move_only": True},
              "With first-move exploring, Monte Carlo almost catches up",
              "comparison_first_move.png"),
    "always": ({"epsilon": 0.1},
               "Q-learning needs fewer hands to play well",
               "comparison.png"),
}


def graded_states(can_double):
    """Every state with doubling. Without it, only 12 and up: below that, always hit."""
    return list(solve()[1]) if can_double else CHART


def one_run(job):
    """Train one agent. Returns its score at each checkpoint, and its mistakes."""
    name, seed, settings = job
    random.seed(seed)
    agent = AGENTS[name](**settings)
    scores, done = [], 0
    for target in CHECKPOINTS:
        agent.train(target - done)
        done = target
        scores.append(solve(agent.best_action, agent.can_double)[0])

    best_q = solve(can_double=agent.can_double)[1]
    moves = ALL_MOVES if agent.can_double else BASIC_MOVES
    mistakes = [state for state in graded_states(agent.can_double)
                if best_q[state][agent.best_action(state, moves)] < max(best_q[state])]
    return scores, mistakes


if __name__ == "__main__":
    settings, title, path = COMPARISONS[sys.argv[1] if len(sys.argv) > 1 else "double"]
    can_double = settings.get("can_double", False)
    best = solve(can_double=can_double)[0]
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
        print(f"\n{name}: wrong in {sum(counts) / RUNS:.1f} of "
              f"{len(graded_states(can_double))} states "
              f"on average (runs: {counts})")
        for (total, card, usable_ace), times in common:
            print(f"   {total} vs {card}{' usable ace' if usable_ace else ''}: "
                  f"wrong in {times} of {RUNS} runs")

    charts.comparison(CHECKPOINTS, curves, best, title, path)
    print(f"\nSaved {path}")
