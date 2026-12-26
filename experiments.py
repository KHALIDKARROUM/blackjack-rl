"""Three experiments that show why the RL ideas matter.

    python experiments.py      runs all three
    python experiments.py 2    runs only the second
"""
import random
import sys

from agent import MonteCarloAgent
from blackjack import average_reward

TEST_HANDS = 200_000
CHART = [(total, card, ace) for total in range(12, 22)
         for card in range(1, 11) for ace in (False, True)]


def trained(hands, seed, **settings):
    random.seed(seed)
    agent = MonteCarloAgent(**settings)
    agent.train(hands)
    return agent


def exploration():
    print("1. What if the agent never explores? (300,000 hands, 3 runs each)")
    for epsilon in (0.0, 0.1):
        for seed in (1, 2, 3):
            agent = trained(300_000, seed, epsilon=epsilon)
            barely = sum(min(agent.N[state]) < 10 for state in CHART)
            reward = average_reward(agent.best_action, TEST_HANDS)
            print(f"   epsilon {epsilon}, run {seed}: reward {reward:+.4f}, "
                  f"{barely} of {len(CHART)} states have an action tried under 10 times")


def amount_of_data():
    print("2. How much data is enough? (two agents trained separately)")
    for hands in (1_000, 100_000, 1_000_000):
        first, second = trained(hands, seed=1), trained(hands, seed=2)
        differ = sum(first.best_action(s) != second.best_action(s) for s in CHART)
        reward = average_reward(first.best_action, TEST_HANDS)
        print(f"   {hands:>9,} hands: reward {reward:+.4f}, "
              f"the two agents disagree on {differ} of {len(CHART)} states")


def hidden_dealer_card():
    print("3. What if the agent ignores the dealer's card? (300,000 hands, 3 runs each)")
    for sees_dealer in (True, False):
        rewards = [average_reward(trained(300_000, seed, sees_dealer=sees_dealer).best_action,
                                  TEST_HANDS) for seed in (1, 2, 3)]
        label = "sees it   " if sees_dealer else "ignores it"
        print(f"   {label}: " + "  ".join(f"{r:+.4f}" for r in rewards))


EXPERIMENTS = {"1": exploration, "2": amount_of_data, "3": hidden_dealer_card}

if __name__ == "__main__":
    for number in sys.argv[1:] or EXPERIMENTS:
        EXPERIMENTS[number]()
        print()
