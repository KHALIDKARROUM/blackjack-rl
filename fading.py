"""Step 7: does exploring less over time fix 16 against a 10?

Hitting and standing are worth almost the same there, so a few runs prove
nothing. This file does many runs, using a copy of the Monte Carlo agent that
numba compiles into fast machine code. It learns the same way as agent.py.
"""
import os
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

import blackjack
import exact
from blackjack import HIT, STAND

draw = njit(nogil=True)(blackjack.draw)
add_card = njit(nogil=True)(exact.add_card)

# epsilon, fade (0 = never), explore only on the first move of each hand
SETTINGS = {
    "Always 10%": (0.1, 0, False),
    "Fading from 10%": (0.1, 10_000, False),
    "First move only": (1.0, 0, True),
}
TESTS = [(1_000_000, 100), (10_000_000, 20)]  # hands per run, number of runs


@njit(nogil=True)
def train(seed, hands, epsilon, fade, first_move_only):
    """The Monte Carlo agent. Q and N are indexed [total, dealer card, ace, action]."""
    random.seed(seed)
    Q, N = np.zeros((22, 11, 2, 2)), np.zeros((22, 11, 2, 2))
    decisions = []  # one list, reused for every hand to save time
    for _ in range(hands):
        decisions.clear()
        total, ace = add_card(0, False, draw())
        total, ace = add_card(total, ace, draw())
        dealer_card, hidden_card = draw(), draw()

        while True:
            q, tries = Q[total, dealer_card, int(ace)], N[total, dealer_card, int(ace)]
            rate = epsilon
            if fade > 0:
                rate = epsilon * fade / (fade + tries[STAND] + tries[HIT])
            if first_move_only and len(decisions) > 0:
                rate = 0.0

            if random.random() < rate:
                action = random.randint(0, 1)
            else:
                action = HIT if q[HIT] > q[STAND] else STAND
            decisions.append((total, int(ace), action))

            if action == HIT:
                total, ace = add_card(total, ace, draw())
                if total > 21:
                    reward = -1
                    break
            else:
                dealer, dealer_ace = add_card(0, False, dealer_card)
                dealer, dealer_ace = add_card(dealer, dealer_ace, hidden_card)
                while dealer < 17:
                    dealer, dealer_ace = add_card(dealer, dealer_ace, draw())
                if dealer > 21 or total > dealer:
                    reward = 1
                else:
                    reward = 0 if total == dealer else -1
                break

        for seen, seen_ace, action in decisions:
            N[seen, dealer_card, seen_ace, action] += 1
            error = reward - Q[seen, dealer_card, seen_ace, action]
            Q[seen, dealer_card, seen_ace, action] += error / N[seen, dealer_card, seen_ace, action]
    return Q


def one_run(job):
    """Returns the score, and what the agent thinks 16 against a 10 is worth."""
    Q = train(*job)

    def best_action(state, allowed):
        total, dealer_card, ace = state
        q = Q[total, dealer_card, int(ace)]
        return HIT if q[HIT] > q[STAND] else STAND

    score, _ = exact.solve(best_action)
    return score, Q[16, 10, 0, STAND], Q[16, 10, 0, HIT]


if __name__ == "__main__":
    best, answers = exact.solve()
    stand, hit = answers[16, 10, False]
    train(0, 1, 0.1, 0, False)  # compile once before starting
    print("Hard 16 against a 10. Hitting is right, but only just.")

    with ThreadPoolExecutor((os.cpu_count() or 2) // 2 or 1) as pool:
        for hands, runs in TESTS:
            print(f"\n{hands:,} hands per run, {runs} runs")
            print(f"{'':<17}{'gets it right':>14}{'stand':>9}{'hit':>9}{'score':>10}")
            for name, setting in SETTINGS.items():
                results = list(pool.map(one_run, [(seed, hands, *setting)
                                                  for seed in range(runs)]))
                scores, stands, hits = zip(*results)
                right = np.mean(np.greater(hits, stands))
                print(f"{name:<17}{right:>14.0%}{np.mean(stands):>+9.3f}{np.mean(hits):>+9.3f}"
                      f"{np.mean(scores):>+10.4f}")
            print(f"{'True answer':<17}{'':>14}{stand:>+9.3f}{hit:>+9.3f}{best:>+10.4f}")
