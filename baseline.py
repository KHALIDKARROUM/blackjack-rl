"""Step 2: how good are simple players? (EXPECTED VALUE)

One hand is mostly luck, so we average the reward over many hands.
These numbers are what the learning agent has to beat.
"""
import random

from blackjack import HIT, STAND, average_reward


def random_player(state, allowed):
    return random.choice(allowed)


def always_stand(state, allowed):
    return STAND


def copy_the_dealer(state, allowed):
    total, dealer_card, usable_ace = state
    return HIT if total < 17 else STAND


BASELINES = {
    "Random": random_player,
    "Always stand": always_stand,
    "Copy the dealer": copy_the_dealer,
}

if __name__ == "__main__":
    random.seed(1)
    print("Same player, measured with more and more hands:")
    for hands in (10, 100, 1_000, 10_000, 100_000):
        results = [average_reward(copy_the_dealer, hands) for _ in range(3)]
        print(f"  {hands:>7,} hands: ", "  ".join(f"{r:+.3f}" for r in results))

    print("\nAverage reward per hand, over 300,000 hands:")
    for name, player in BASELINES.items():
        print(f"  {name:<16} {average_reward(player, 300_000):+.3f}")
