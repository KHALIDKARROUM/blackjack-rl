"""Step 8: a real deck, and an agent that counts cards.

In a real deck the past matters: once many small cards are gone, more 10s and
aces are left, and that is good for the player. The count sums this up in one
number. It goes up by 1 for each small card seen (2 to 6) and down by 1 for
each 10 or ace, and is divided by the number of decks left.

A blackjack (an ace and a 10) now pays 1.5. When the dealer has one, the hand
ends before you play. The code is compiled by numba, because this agent needs
tens of millions of hands. It learns the same way as agent.py.

    python counting.py      one deck, shuffled again when half of it is played
    python counting.py 6    six decks, shuffled again after three quarters
"""
import math
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

import charts
import exact
from blackjack import DOUBLE, HIT, STAND

PLAYED = {1: 0.5, 6: 0.75}  # number of decks: share of the cards played before a shuffle
LEVELS = 5                  # the count is rounded, and kept between -5 and +5
BIG_BET = 8                 # the normal bet is 1
COUNT_VALUE = np.array([0, -1, 1, 1, 1, 1, 1, 0, 0, 0, -1])  # for each card, ace to 10
LEFT, COUNT = 0, 1          # what the deck remembers: cards left, and the count so far

AGENTS = {"Counts cards": LEVELS, "Ignores the count": 0}
CHECKPOINTS = [300_000, 1_000_000, 3_000_000, 10_000_000, 30_000_000]
RUNS = 4
TEST_HANDS, TEST_PARTS = 5_000_000, 2  # to grade one agent once
BET_HANDS, BET_PARTS = 10_000_000, 8  # to learn when to bet more, then to test it

add_card = njit(nogil=True)(exact.add_card)


def new_deck(decks):
    """The cards, and what the deck remembers."""
    cards = np.array([min(i % 13 + 1, 10) for i in range(52 * decks)])
    return cards, np.array([len(cards), 0])


@njit(nogil=True)
def draw(cards, deck):
    """Take a random card among those left. Nobody has seen it yet."""
    last = deck[LEFT] - 1
    i = int(random.random() * deck[LEFT])
    cards[i], cards[last] = cards[last], cards[i]
    deck[LEFT] = last
    return cards[last]


@njit(nogil=True)
def draw_and_show(cards, deck):
    card = draw(cards, deck)
    deck[COUNT] += COUNT_VALUE[card]
    return card


@njit(nogil=True)
def count_level(deck, levels):
    """The count per deck left, from 0 (very low) to 2 * levels (very high)."""
    count = int(np.floor(deck[COUNT] * 52 / deck[LEFT] + 0.5))
    return max(-levels, min(levels, count)) + levels


@njit(nogil=True)
def best_move(q, moves):
    best = STAND
    for move in range(1, moves):
        if q[move] > q[best]:
            best = move
    return best


@njit(nogil=True)
def deal(cards, deck):
    """Two cards each: my total, my ace, and the dealer's visible and hidden cards.

    The last two values: did a blackjack already end the hand, and with which reward?
    """
    total, ace = add_card(0, False, draw_and_show(cards, deck))
    total, ace = add_card(total, ace, draw_and_show(cards, deck))
    dealer_card, hidden_card = draw_and_show(cards, deck), draw(cards, deck)
    dealer_has_21 = dealer_card + hidden_card == 11 and 1 in (dealer_card, hidden_card)
    over = total == 21 or dealer_has_21
    if over:
        deck[COUNT] += COUNT_VALUE[hidden_card]
    reward = 0.0 if (total == 21) == dealer_has_21 else 1.5 if total == 21 else -1.0
    return total, ace, dealer_card, hidden_card, over, reward


@njit(nogil=True)
def finish_hand(cards, deck, total, bet, dealer_card, hidden_card):
    """Show the hidden card, let the dealer play, and return the reward."""
    deck[COUNT] += COUNT_VALUE[hidden_card]
    if total > 21:
        return -bet
    dealer, dealer_ace = add_card(0, False, dealer_card)
    dealer, dealer_ace = add_card(dealer, dealer_ace, hidden_card)
    while dealer < 17:
        dealer, dealer_ace = add_card(dealer, dealer_ace, draw_and_show(cards, deck))
    if dealer > 21 or total > dealer:
        return bet
    return 0.0 if total == dealer else -bet


@njit(nogil=True)
def play_hand(cards, deck, levels, Q, explore, decisions):
    """Play one hand. Returns the reward and how many decisions were made.

    Q is indexed [count level, total, dealer card, ace, move]. With levels = 0
    there is only one count level, so the agent ignores the count.
    """
    total, ace, dealer_card, hidden_card, over, reward = deal(cards, deck)
    if over:
        return reward, 0

    bet, made, move = 1.0, 0, HIT
    while move == HIT and total <= 21:
        level = count_level(deck, levels)
        moves = 3 if made == 0 else 2  # doubling is only for the first move
        if explore and made == 0:
            move = int(random.random() * moves)
        else:
            move = best_move(Q[level, total, dealer_card, int(ace)], moves)
        decisions[made] = level, total, dealer_card, int(ace), move
        made += 1
        if move == DOUBLE:
            bet = 2.0
        if move != STAND:
            total, ace = add_card(total, ace, draw_and_show(cards, deck))
    return finish_hand(cards, deck, total, bet, dealer_card, hidden_card), made


@njit(nogil=True)
def shuffle_if_needed(cards, deck, played):
    if deck[LEFT] < len(cards) * (1 - played):
        deck[LEFT], deck[COUNT] = len(cards), 0


@njit(nogil=True)
def train(seed, hands, policy, Q, N, cards, deck, levels, played):
    """Monte Carlo: play a hand, then move each value towards the real result.

    The moves come from the `policy` table. It is Q itself for an agent that
    follows its own averages.
    """
    random.seed(seed)
    decisions = np.zeros((22, 5), np.int64)
    for _ in range(hands):
        shuffle_if_needed(cards, deck, played)
        reward, made = play_hand(cards, deck, levels, policy, True, decisions)
        for i in range(made):
            level, total, dealer_card, ace, move = decisions[i]
            q, n = Q[level, total, dealer_card, ace], N[level, total, dealer_card, ace]
            n[move] += 1
            q[move] += (reward - q[move]) / n[move]


@njit(nogil=True)
def results_by_count(seed, hands, Q, cards, deck, levels, played):
    """Play without exploring. For each count before the deal: hands, sum, sum of squares."""
    random.seed(seed)
    decisions = np.zeros((22, 5), np.int64)
    results = np.zeros((2 * LEVELS + 1, 3))
    for _ in range(hands):
        shuffle_if_needed(cards, deck, played)
        before = count_level(deck, LEVELS)
        reward, _ = play_hand(cards, deck, levels, Q, False, decisions)
        results[before, 0] += 1
        results[before, 1] += reward
        results[before, 2] += reward * reward
    return results


def new_table(levels):
    return np.zeros((2 * levels + 1, 22, 11, 2, 3))


def book_table():
    """The best strategy for an endless deck, where counting is useless."""
    Q = new_table(0)
    for (total, dealer_card, ace), values in exact.solve(can_double=True, bonus=True)[1].items():
        Q[0, total, dealer_card, int(ace)] = values
    return Q


def test(first_seed, hands, parts, Q, decks, pool=None):
    """Play `parts` times `hands` hands without exploring, and add up the results by count."""
    levels = len(Q) // 2
    jobs = [(first_seed + part, hands, Q, *new_deck(decks), levels, PLAYED[decks])
            for part in range(parts)]
    run = pool.map if pool else map
    return sum(run(lambda job: results_by_count(*job), jobs))


def average(results):
    return results[:, 1].sum() / results[:, 0].sum()


def one_run(job):
    """Train one agent. Returns its score at each checkpoint, and its final table."""
    levels, seed, decks = job
    Q, N, scores, done = new_table(levels), new_table(levels), [], 0
    for step, target in enumerate(CHECKPOINTS):
        train(100 * seed + step, target - done, Q, Q, N, *new_deck(decks), levels, PLAYED[decks])
        done = target
        # Everybody is graded with the same seeds, never used for training
        scores.append(average(test(10_000, TEST_HANDS, TEST_PARTS, Q, decks)))
    return scores, Q


def with_bets(results, bets):
    """Average result per hand, and its spread, when the bet depends on the count."""
    hands = results[:, 0].sum()
    mean = (results[:, 1] * bets).sum() / hands
    return mean, math.sqrt((results[:, 2] * bets ** 2).sum() / hands - mean ** 2)


def chance_to_be_ahead(mean, spread, hands):
    return (1 + math.erf(mean * math.sqrt(hands / 2) / spread)) / 2


if __name__ == "__main__":
    decks = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    if decks not in PLAYED:
        sys.exit(f"Choose a number of decks among {list(PLAYED)}")
    one_run_jobs = [(levels, seed, decks) for levels in AGENTS.values()
                    for seed in range(1, RUNS + 1)]

    with ThreadPoolExecutor((os.cpu_count() or 2) // 2 or 1) as pool:
        # 1. Learn how to play, with and without the count
        runs = list(pool.map(one_run, one_run_jobs))
        curves = {name: [scores for (n, *_), (scores, _) in zip(one_run_jobs, runs) if n == levels]
                  for name, levels in AGENTS.items()}
        book = average(test(10_000, BET_HANDS, BET_PARTS, book_table(), decks, pool))

        print(f"Decks: {decks}. Average result per hand, always betting 1, mean of {RUNS} runs")
        print(f"{'hands trained':>13}" + "".join(f"{name:>20}" for name in AGENTS))
        for i, hands in enumerate(CHECKPOINTS):
            print(f"{hands:>13,}" + "".join(f"{np.mean([run[i] for run in curves[name]]):>+20.4f}"
                                            for name in AGENTS))
        print(f"The book strategy, which ignores the count, gets {book:+.4f}")

        # 2. Learn what the next hand is worth for each count, and bet more when it is positive
        Q = runs[0][1]
        learned = test(20_000, BET_HANDS, BET_PARTS, Q, decks, pool)
        values = learned[:, 1] / learned[:, 0]
        bets = np.where(values > 0, BIG_BET, 1)

        # 3. Test these bets on new hands
        results = test(30_000, BET_HANDS, BET_PARTS, Q, decks, pool)

    # For a hard 16 against a 10, the mean of all the runs that count cards
    stand, hit, _ = np.mean([table for _, table in runs[:RUNS]], axis=0)[:, 16, 10, 0].T
    share = results[:, 0] / results[:, 0].sum()
    print("\nWhat the next hand is worth, for each count before the deal")
    print("(for 16 against a 10, the count when you choose your move)")
    print(f"{'count':>6}{'hands':>8}{'value':>9}{'bet':>5}     16 against a 10")
    for level, bet in enumerate(bets):
        print(f"{level - LEVELS:>+6}{share[level]:>8.0%}{values[level]:>+9.4f}{bet:>5}     "
              f"stand {stand[level]:+.3f}, hit {hit[level]:+.3f}")

    print("\nOn new hands, for a normal bet of 1")
    for name, rule in (("Always bet 1", np.ones(len(bets))), (f"Bet 1 or {BIG_BET}", bets)):
        mean, spread = with_bets(results, rule)
        chances = ", ".join(f"{chance_to_be_ahead(mean, spread, n):.0%} after {n:,}"
                            for n in (100, 1_000, 10_000, 100_000))
        print(f"{name:<13} {mean:+.4f} per hand, luck of one hand {spread:.1f}, ahead: {chances}")

    if decks == 1:
        charts.counting(CHECKPOINTS, curves, book, values, bets, "counting.png")
        print("\nSaved counting.png")
