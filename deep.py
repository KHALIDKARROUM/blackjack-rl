"""Step 11: a network that sees every card left, not only the count.

The count gives the same +1 to all the small cards. With a count of 0, the deck may
have all its 5s or none, and this can change the right move. Here the agent sees how
many cards of each value are left. That makes more than 17 million different decks, far
too many for a table. A network can learn them, because similar decks share what they teach.

network.py learned from averages, because the same situations came back often. Here
almost every situation is new. So the agent plays some hands, learns once from each
decision, forgets them, and plays again with what it has learned.

Four networks learn alone, from different hands. Each one makes its own mistakes, so
the agent uses the mean of the four. It only chooses the moves: the bets still follow
the count. exact_deck.py tells how far each agent is from perfect play.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # each run uses one core; set before numpy loads
import json
import random
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from numba import njit

import charts
import exact
from blackjack import DOUBLE, HIT, STAND
from counting import (BET_HANDS, BET_PARTS, BIG_BET, COUNT_VALUE, LEVELS, add_card, average,
                      best_move, book_table, count_level, deal, draw_and_show, finish_hand,
                      new_deck, shuffle_if_needed, with_bets)
from exact_deck import HALF, against_perfect, cards_left, move_values, table_move
from network import Network, load_from_web

HIDDEN = (48, 48)      # neurons in the two hidden layers
ROUND_HANDS = 200_000  # play this many hands, learn from them, forget them...
ROUNDS = 150           # ... and start again
BATCH = 2_048          # decisions in each learning step
RATE = 0.004           # size of the first learning steps. It goes down to 0 at the end
# How much a result counts, for stand, hit and double. There is more luck in a double: the
# results are twice as big, so it counts 4 times less
TRUST = np.diag([1, 1, 0.25]).astype(np.float32)

CHECKPOINTS = [1_000_000, 3_000_000, 10_000_000, 30_000_000]
RUNS = 4
PARTS = 8              # the big test is cut in 8 parts, which run at the same time
GRADE_HANDS = 48_000   # to compare every agent with perfect play

# Two decks with the same count (0) and the same number of cards left. Only the 5s change
SEEN = {"All the 5s are left": [10, 6, 10, 10, 10, 10, 2, 3, 4, 4],
        "No 5 is left": [10, 6, 10, 10, 10, 10, 5, 5, 5, 5]}

DIGITS = 4  # the web file keeps this many digits of each number
FULL = np.array([0] + 9 * [4] + [16])  # cards of each value in a full deck, ace to 10
INPUTS = 17 + 10 + 1 + 10  # my total (4 to 20), the dealer's card, my ace, the cards left


@njit(nogil=True)
def compare_with_full(left, places):
    """Is each card value more or less common than in a full deck?

    The differences are small, so they are made 10 times bigger to be easier to learn.
    """
    number = left.sum()
    for card in range(1, 11):
        places[card] = 10 * (left[card] / number - FULL[card] / 52)


@njit(nogil=True)
def describe(inputs, total, dealer_card, ace, left):
    """Write what the network sees."""
    inputs[:] = 0
    inputs[total - 4] = 1
    inputs[16 + dealer_card] = 1
    inputs[27] = ace
    compare_with_full(left, inputs[27:])  # the 10 last inputs


@njit(nogil=True, fastmath=True)
def layer(inputs, table, constants, hidden):
    """What comes out of one layer. In a hidden layer, negative numbers become 0."""
    outputs = constants.copy()
    for i in range(len(inputs)):
        if inputs[i] != 0:
            for j in range(len(outputs)):
                outputs[j] += inputs[i] * table[i, j]
    if hidden:
        for j in range(len(outputs)):
            outputs[j] = max(outputs[j], 0)
    return outputs


@njit(nogil=True)
def think(networks, inputs):
    """The value of each move: the mean of what the networks say."""
    values = np.zeros(3)
    for table1, constants1, table2, constants2, table3, constants3 in networks:
        first = layer(inputs, table1, constants1, True)
        second = layer(first, table2, constants2, True)
        values += layer(second, table3, constants3, False)
    return values / len(networks)


@njit(nogil=True)
def play_hand(cards, deck, networks, explore, seen, moves):
    """Like play_hand in counting.py, but the networks choose the moves."""
    total, ace, dealer_card, hidden_card, over, reward = deal(cards, deck)
    if over:
        return reward, 0

    bet, made, move = 1.0, 0, HIT
    while move == HIT and total < 21:  # with 21, always stand
        left = cards_left(cards, deck)
        left[hidden_card] += 1  # for the player, this card could still be anywhere
        describe(seen[made], total, dealer_card, ace, left)
        allowed = 3 if made == 0 else 2  # doubling is only for the first move
        if explore and made == 0:
            move = int(random.random() * allowed)
        else:
            move = best_move(think(networks, seen[made]), allowed)
        moves[made] = move
        made += 1
        if move == DOUBLE:
            bet = 2.0
        if move != STAND:
            total, ace = add_card(total, ace, draw_and_show(cards, deck))
    return finish_hand(cards, deck, total, bet, dealer_card, hidden_card), made


@njit(nogil=True)
def practice(seed, hands, networks, cards, deck):
    """Play with a random first move. Returns each situation seen, the move and the reward."""
    random.seed(seed)
    size, done = 2 * hands, 0  # there are about 1.1 decisions per hand
    seen = np.empty((size, INPUTS), np.float32)
    moves, rewards = np.empty(size, np.int64), np.empty(size, np.float32)
    for _ in range(hands):
        shuffle_if_needed(cards, deck, HALF)
        reward, made = play_hand(cards, deck, networks, True, seen[done:], moves[done:])
        rewards[done:done + made] = reward
        done += made
    return seen[:done], moves[:done], rewards[:done]


@njit(nogil=True)
def results_by_count(seed, hands, networks, cards, deck):
    """Play without exploring. For each count before the deal: hands, sum, sum of squares.

    Also returns two sums that link the reward to the cards left before the deal.
    """
    random.seed(seed)
    seen, moves = np.zeros((22, INPUTS), np.float32), np.zeros(22, np.int64)
    results = np.zeros((2 * LEVELS + 1, 3))
    cards_cards, cards_reward = np.zeros((11, 11)), np.zeros(11)
    deck_now = np.ones(11)  # the first 1 is not a card: it stands for the value of a full deck
    for _ in range(hands):
        shuffle_if_needed(cards, deck, HALF)
        before = count_level(deck, LEVELS)
        compare_with_full(cards_left(cards, deck), deck_now)
        reward, _ = play_hand(cards, deck, networks, False, seen, moves)
        results[before, 0] += 1
        results[before, 1] += reward
        results[before, 2] += reward * reward
        for i in range(11):
            cards_reward[i] += deck_now[i] * reward
            for j in range(11):
                cards_cards[i, j] += deck_now[i] * deck_now[j]
    return results, cards_cards, cards_reward


def one_run(seed):
    """Train one network. Returns its weights at each checkpoint, rounded like on the page."""
    network, rng, saved = Network(seed, INPUTS, *HIDDEN), np.random.default_rng(seed), []
    cards, deck = new_deck(1)
    for number in range(ROUNDS):
        alone = (tuple(network.weights),)
        seen, moves, rewards = practice(1_000_000 * seed + number, ROUND_HANDS, alone, cards, deck)
        batches = np.array_split(rng.permutation(len(moves)), len(moves) // BATCH)
        for i, batch in enumerate(batches):
            still_to_play = 1 - (number + i / len(batches)) / ROUNDS
            network.learn(seen[batch], rewards[batch, None], TRUST[moves[batch]],
                          RATE * still_to_play ** 2)
        if (number + 1) * ROUND_HANDS in CHECKPOINTS:
            saved.append(tuple(weight.astype(float).round(DIGITS).astype(np.float32)
                               for weight in network.weights))
    return saved


@njit(nogil=True)
def network_move(networks, deck, total, dealer_card, ace, left, allowed):
    """The move of the networks. The count, in deck, is not used."""
    inputs = np.zeros(INPUTS, np.float32)
    describe(inputs, total, dealer_card, ace, left)
    return best_move(think(networks, inputs), allowed)


def card_effects(cards_cards, cards_reward):
    """How the value of the next hand changes when one card leaves a full deck, ace to 10.

    The value of a deck is seen as a sum: a number for each card value, times how common
    this value is. Here are the numbers that fit all the hands best (least squares).
    """
    values = np.linalg.lstsq(cards_cards, cards_reward, rcond=None)[0]
    effects, change = [], np.zeros(11)
    for card in range(1, 11):
        compare_with_full(FULL - (np.arange(11) == card), change)
        effects.append(change @ values)
    return effects


def look(networks, total, dealer_card, ace, left):
    """The value of each move, for any hand and any deck."""
    inputs = np.zeros(INPUTS, np.float32)
    describe(inputs, total, dealer_card, ace, left)
    return think(networks, inputs)


def save_for_web(networks, score, bet_score, path):
    """Save the networks for the page in web/, with examples to check that both think alike."""
    rng, examples = np.random.default_rng(0), []
    situations = [s for s in sorted(exact.solve()[1]) if s[0] < 21]
    for i in rng.choice(len(situations), 30, replace=False):
        total, card, ace = situations[i]
        left = rng.multivariate_hypergeometric(FULL, rng.integers(20, 50))
        values = look(networks, total, card, ace, left)
        examples.append([total, card, int(ace), left[1:].tolist(), values.round(5).tolist()])
    data = {"hands": CHECKPOINTS[-1], "score": round(score, 5), "betScore": round(bet_score, 5),
            "examples": examples,
            "networks": [[weight.astype(float).round(DIGITS).tolist() for weight in weights]
                         for weights in networks]}
    text = ",\n".join(f'"{name}": {json.dumps(value, separators=(",", ":"))}'
                      for name, value in data.items())
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write("// Made by deep.py: the networks that see every card left. For each network:\n"
                   "// a table and the constants of each layer. examples: my total, the dealer's\n"
                   "// card, my ace, the cards left from ace to 10, and the value of each move.\n"
                   f"const EVERY_CARD = {{\n{text}\n}};\n"
                   'if (typeof module !== "undefined") module.exports = EVERY_CARD;\n')


if __name__ == "__main__":
    print(f"Training {RUNS} networks at the same time. This takes a few minutes.", flush=True)
    workers = (os.cpu_count() or 2) // 2 or 1
    with ProcessPoolExecutor(min(RUNS, workers)) as pool:
        runs = list(pool.map(one_run, range(1, RUNS + 1)))
    teams = list(zip(*runs))  # for each checkpoint, the networks together
    counter, saved = load_from_web("web/counting_agent.js")  # the agent of network.py

    with ThreadPoolExecutor(workers) as pool:
        # 1. Compare every agent with perfect play, on the same hands. For each checkpoint:
        # each network alone, then all of them together
        agents = [(table_move, book_table()), (table_move, counter)]
        agents += [(network_move, networks) for team in teams
                   for networks in [*((weights,) for weights in team), team]]
        book, count, *others = against_perfect(agents, GRADE_HANDS, pool)
        others = np.reshape(others, (len(CHECKPOINTS), RUNS + 1))
        alone, together = others[:, :RUNS], others[:, RUNS]

        # 2. Play many new hands with the final networks together
        jobs = [(30_000 + part, BET_HANDS * BET_PARTS // PARTS, teams[-1], *new_deck(1))
                for part in range(PARTS)]
        results, *sums = [sum(part) for part in
                          zip(*pool.map(lambda job: results_by_count(*job), jobs))]
    bets = np.where(np.arange(2 * LEVELS + 1) > LEVELS, BIG_BET, 1)  # the same as in counting.py
    score, bet_score = average(results), with_bets(results, bets)[0]

    print(f"Numbers to learn in each network: {sum(weight.size for weight in teams[0][0]):,}")
    print("\nAverage result per hand, minus the result of perfect play, which sees every card")
    print(f"{'hands trained':>13}{'one network':>14}{f'the {RUNS} together':>18}")
    for hands, one, team in zip(CHECKPOINTS, alone.mean(axis=1), together):
        print(f"{hands:>13,}{one:>+14.4f}{team:>+18.4f}")

    print(f"\n{'':<34}{'always 1':>10}{f'1 or {BIG_BET}':>10}{'minus perfect play':>21}")
    print(f"{'Book strategy, without counting':<54}{book:>+21.4f}")
    print(f"{'Sees the count (network.py)':<34}{saved['score']:>+10.4f}{saved['betScore']:>+10.4f}"
          f"{count:>+21.4f}")
    print(f"{'Sees every card':<34}{score:>+10.4f}{bet_score:>+10.4f}{together[-1]:>+21.4f}")
    print(f"So perfect play would get {score - together[-1]:+.4f} when always betting 1")

    print("\n16 against a 10, with a count of 0 and 42 cards left")
    for name, cards in SEEN.items():
        left = FULL - np.bincount(cards, minlength=11)
        for who, values in (("networks", look(teams[-1], 16, 10, False, left)),
                            ("exact", move_values(16, 10, False, left))):
            print(f"{name:<21}{who:>10}: stand {values[STAND]:+.3f}, hit {values[HIT]:+.3f}")

    effects = card_effects(*sums)
    print("\nWhen one card leaves a full deck, the value of the next hand changes by")
    for card, (effect, usual) in enumerate(zip(effects, COUNT_VALUE[1:]), 1):
        name = "ace" if card == 1 else card
        print(f"{name:>5} {effect:+.4f}   (the count changes by {usual:+d})")

    curves = {f"The {RUNS} networks together": [together], f"One network, {RUNS} runs": alone.T}
    lines = {"Book strategy, without counting": book, "Network that sees the count": count}
    charts.deep(CHECKPOINTS, curves, lines, effects, COUNT_VALUE[1:], "deep.png")
    save_for_web(teams[-1], score, bet_score, "web/deep.js")
    print("\nSaved deep.png, and web/deep.js, used by the page web/index.html")
