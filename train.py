"""Step 5: train the agent, and grade it with exploration turned off.

The agent is graded with the answer key in exact.py. Playing test hands works
too, but their luck is bigger than the last improvements we want to see.
"""
import json
import random

import charts
from agent import MonteCarloAgent
from baseline import BASELINES
from blackjack import average_reward
from exact import solve

CHECKPOINTS = [100, 300, 1_000, 3_000, 10_000, 30_000,
               100_000, 300_000, 1_000_000, 2_000_000]
BASELINE_HANDS = 200_000
CAN_DOUBLE = True  # False gives the simpler game, with only hit and stand


def closest_calls(agent, count=5):
    """First moves where the two best actions look almost equally good."""
    def gap(state):
        best, second = sorted(agent.Q[state], reverse=True)[:2]
        return best - second

    return sorted((s for s in agent.Q if min(agent.N[s]) > 0), key=gap)[:count]


def save_for_web(agent, hands, path):
    """Save what the agent learned, next to the true values, for the page in web/."""
    score, _ = solve(agent.best_action, can_double=True)
    answers = solve(can_double=True)[1]
    rows = []
    for total, dealer_card, usable_ace in sorted(answers):
        state = (total, dealer_card, usable_ace)
        values = {"agent": [round(v, 5) for v in agent.Q[state]],
                  "exact": [round(v, 5) for v in answers[state]]}
        rows.append(f'"{total},{dealer_card},{int(usable_ace)}": {json.dumps(values)}')
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write("// Made by train.py. Each list is the value of: stand, hit, double.\n"
                   f'const AGENT = {{"hands": {hands}, "score": {score:.5f}, "states": {{\n'
                   + ",\n".join(rows) + "\n}};\n"
                   'if (typeof module !== "undefined") module.exports = AGENT;\n')


if __name__ == "__main__":
    random.seed(42)  # same numbers every run; change it to see how much luck matters
    # The first move of each hand is random, the rest are the best known moves.
    # fading.py shows why this beats exploring 10% of the time on every move.
    # Every situation is dealt equally often. With normal cards, hands with an ace are rare,
    # and the agent made more mistakes with them.
    agent = MonteCarloAgent(epsilon=1.0, first_move_only=True, can_double=CAN_DOUBLE,
                            equal_starts=True)

    print("hands trained   average reward (exploration off)")
    points, done = [], 0
    for target in CHECKPOINTS:
        agent.train(target - done)
        done = target
        points.append((done, solve(agent.best_action, CAN_DOUBLE)[0]))
        print(f"{done:>13,}   {points[-1][1]:+.4f}")

    print("\nClosest calls (dealer 1 = ace)")
    for state in closest_calls(agent):
        total, dealer_card, usable_ace = state
        values = zip(("stand", "hit", "double"), agent.Q[state])
        print(f"  {total} vs {dealer_card}{' usable ace' if usable_ace else ''}: "
              + ", ".join(f"{move} {value:+.3f}" for move, value in values))

    baselines = {name: average_reward(player, BASELINE_HANDS, CAN_DOUBLE)
                 for name, player in BASELINES.items()}
    charts.learning_curve(points, baselines, "learning.png")
    charts.strategy(agent.best_action, "strategy.png", CAN_DOUBLE)
    print("\nSaved learning.png and strategy.png")
    if CAN_DOUBLE:
        save_for_web(agent, done, "web/agent.js")
        print("Saved web/agent.js, used by the page web/index.html")
