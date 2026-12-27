"""Step 10: how much to bet, when the agent knows how many points it has left.

The agent of counting.py wins on average with bets of 1 or 8, but it can still
lose everything, because nobody told it that this is a problem. Here it chooses
its bet from the count and from its points. It plays the cards as before.

The bet does not change the cards, so one hand shows what every bet would have
given. The agent learns about all the bets from each hand, without exploring.

What changes everything is the goal, which means the reward. Three agents learn
from the same hands with three different rewards.
"""
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

import charts
from counting import (BIG_BET, LEVELS, PLAYED, count_level, new_deck, play_hand,
                      shuffle_if_needed)
from network import load_from_web

BETS = np.array([1, 2, 4, 8, 16, 32, 64])
RESULTS = np.array([-2, -1, 0, 1, 1.5, 2])  # everything a hand can give, for a bet of 1
MOST_POINTS = 20_000                        # with more points, bet as if it had this many
BROKE = 0.5                                 # 0 points count as this, because log(0) does not exist

# The reward of a hand, from the points before it and after it
GOALS = {
    "Win the most points": lambda before, after: after - before,
    "Make points grow": lambda before, after: np.log(after / before),
    "Be careful": lambda before, after: 1 - before / after,
}
FIXED = f"Always 1 or {BIG_BET}"

LEARNING_HANDS, LEARNING_PARTS = 10_000_000, 8
PLAYERS, PLAYER_PARTS = 250, 16  # players in each part, and number of parts
HANDS = 20_000                   # each player stops after this many hands, or when broke
STARTS = [100, 300, 1_000]


@njit(nogil=True)
def count_results(seed, hands, Q, cards, deck, played):
    """Play many hands. For each count before the deal, how often each result came."""
    random.seed(seed)
    decisions = np.zeros((22, 5), np.int64)
    seen = np.zeros((2 * LEVELS + 1, len(RESULTS)))
    for _ in range(hands):
        shuffle_if_needed(cards, deck, played)
        level = count_level(deck, LEVELS)
        reward, _ = play_hand(cards, deck, LEVELS, Q, False, decisions)
        seen[level, np.searchsorted(RESULTS, reward)] += 1
    return seen


def learn_bets(seen, goal):
    """The best bet for each count and each number of points.

    The value of a bet is the average reward it would have given, over all the hands seen.
    """
    chances = seen / seen.sum(axis=1, keepdims=True)
    points = np.arange(MOST_POINTS + 1.0)
    points[0] = 1  # nobody bets with 0 points
    values = np.full((len(BETS), len(seen), len(points)), -np.inf)
    for i, bet in enumerate(BETS):
        after = np.maximum(points + bet * RESULTS[:, None], BROKE)
        # Betting 1 is always possible. For more, keep something even after a lost double.
        possible = (points > 2 * bet) | (bet == 1)
        values[i][:, possible] = (chances @ goal(points, after))[:, possible]
    return BETS[values.argmax(axis=0)]


@njit(nogil=True)
def final_points(seed, players, hands, start, bets, Q, cards, deck, played):
    """Let new players start with some points. Returns what each one has at the end."""
    random.seed(seed)
    decisions = np.zeros((22, 5), np.int64)
    ends = np.zeros(players)
    for player in range(players):
        points = float(start)
        for _ in range(hands):
            shuffle_if_needed(cards, deck, played)
            has = min(int(points), MOST_POINTS)
            bet = min(bets[count_level(deck, LEVELS), has], has)
            reward, _ = play_hand(cards, deck, LEVELS, Q, False, decisions)
            points += bet * reward
            if points < 1:  # not enough for the smallest bet
                points = 0.0
                break
        ends[player] = points
    return ends


def fixed_bets(seen):
    """The rule of counting.py: the same big bet for every number of points."""
    good = seen @ RESULTS > 0
    return np.repeat(np.where(good, BIG_BET, 1)[:, None], MOST_POINTS + 1, axis=1)


def save_for_web(seen, rules, ends, path):
    """Save the experience for the page in web/, which works out the bets from it."""
    start = STARTS[-1]
    data = {"hands": int(seen.sum()), "bets": BETS.tolist(), "results": RESULTS.tolist(),
            "seen": seen.astype(int).tolist(), "start": start, "played": HANDS,
            "broke": {name: round(float((ends[start, name] == 0).mean()), 4) for name in GOALS},
            "example": {name: rules[name][:, start].tolist() for name in GOALS}}
    lines = ",\n".join(f'"{key}": {json.dumps(value)}' for key, value in data.items())
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write("// Made by betting.py. seen: for each count from -5 to +5, how often each result\n"
                   "// came. broke: the share of players who lost everything. example: the bets for\n"
                   f"// {start} points, to check the page.\nconst BETTING = {{\n{lines}\n}};\n"
                   'if (typeof module !== "undefined") module.exports = BETTING;\n')


if __name__ == "__main__":
    Q = load_from_web("web/counting_agent.js")[0]
    with ThreadPoolExecutor((os.cpu_count() or 2) // 2 or 1) as pool:
        # 1. The same experience for everybody
        seen = sum(pool.map(lambda part: count_results(90_000 + part, LEARNING_HANDS, Q,
                                                       *new_deck(1), PLAYED[1]),
                            range(LEARNING_PARTS)))
        rules = {FIXED: fixed_bets(seen)}
        rules.update({name: learn_bets(seen, goal) for name, goal in GOALS.items()})

        # 2. New players, who follow each rule until they are broke or have played enough
        ends = {(start, name): np.concatenate(list(pool.map(
                    lambda part: final_points(100_000 + part, PLAYERS, HANDS, start, bets, Q,
                                              *new_deck(1), PLAYED[1]), range(PLAYER_PARTS))))
                for start in STARTS for name, bets in rules.items()}

    rows = [50, 100, 200, 300, 500, 1_000, 2_000, 5_000]
    grow = rules["Make points grow"]
    print("The bets that make points grow, for each count before the deal")
    print(f"{'points':>8}" + "".join(f"{level - LEVELS:>+5}" for level in range(len(grow))))
    for points in rows:
        print(f"{points:>8,}" + "".join(f"{bet:>5}" for bet in grow[:, points]))

    print(f"\n{PLAYERS * PLAYER_PARTS:,} new players for each line, {HANDS:,} hands each")
    print(f"{'start':>6}  {'goal':<21}{'broke':>6}{'middle player':>16}{'average':>10}")
    for start in STARTS:
        for name in rules:
            end = ends[start, name]
            print(f"{start:>6,}  {name:<21}{np.mean(end == 0):>6.0%}{np.median(end):>16,.0f}"
                  f"{end.mean():>10,.0f}")

    charts.betting(rows, grow[:, rows], {name: ends[STARTS[-1], name] for name in rules},
                   STARTS[-1], HANDS, "betting.png")
    save_for_web(seen, rules, ends, "web/bets.js")
    print("\nSaved betting.png, and web/bets.js, used by the page web/index.html")
