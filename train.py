"""Step 5: train the agent, and grade it with exploration turned off.

The agent is graded with the answer key in exact.py. Playing test hands works
too, but their luck is bigger than the last improvements we want to see.
"""
import random

import charts
from agent import MonteCarloAgent
from baseline import BASELINES
from blackjack import HIT, STAND, average_reward
from exact import solve

CHECKPOINTS = [100, 300, 1_000, 3_000, 10_000, 30_000,
               100_000, 300_000, 1_000_000, 2_000_000]
BASELINE_HANDS = 200_000


def closest_calls(agent, count=5):
    """States where hitting and standing look almost equally good."""
    states = [s for s in agent.Q if s[0] >= 12 and min(agent.N[s]) > 0]
    states.sort(key=lambda s: abs(agent.Q[s][HIT] - agent.Q[s][STAND]))
    return states[:count]


if __name__ == "__main__":
    random.seed(42)  # same numbers every run; change it to see how much luck matters
    # The first move of each hand is random, the rest are the best known moves.
    # fading.py shows why this beats exploring 10% of the time on every move.
    agent = MonteCarloAgent(epsilon=1.0, first_move_only=True)

    print("hands trained   average reward (exploration off)")
    points, done = [], 0
    for target in CHECKPOINTS:
        agent.train(target - done)
        done = target
        points.append((done, solve(agent.best_action)[0]))
        print(f"{done:>13,}   {points[-1][1]:+.4f}")

    print("\nClosest calls (dealer 1 = ace)")
    for state in closest_calls(agent):
        total, dealer_card, usable_ace = state
        q = agent.Q[state]
        print(f"  {total} vs {dealer_card}{' usable ace' if usable_ace else ''}: "
              f"stand {q[STAND]:+.3f}, hit {q[HIT]:+.3f}")

    baselines = {name: average_reward(player, BASELINE_HANDS)
                 for name, player in BASELINES.items()}
    charts.learning_curve(points, baselines, "learning.png")
    charts.strategy(agent.best_action, "strategy.png")
    print("\nSaved learning.png and strategy.png")
