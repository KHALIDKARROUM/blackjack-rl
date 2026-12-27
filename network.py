"""Step 9: a small neural network instead of a table.

The table in counting.py learns each situation alone. What it learns about 16
against a 10 with a count of +2 says nothing about the same hand with +3. A
network computes the values from a description of the situation, so similar
situations share what they learn.

Both agents play the same way and count cards. The only difference is where
the values come from. The network is written with numpy only, to see how it works.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # each run uses one core; set before numpy loads
import json
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import pairwise

import numpy as np

import charts
import exact
from counting import (BET_HANDS, BET_PARTS, BIG_BET, LEVELS, PLAYED, average, new_deck,
                      new_table, test, train, with_bets)

HIDDEN = 32     # neurons in the hidden layer
RATE = 0.0005   # size of each learning step
STEPS = 100     # learning steps after each round of hands
ROUND = 1.2     # each round makes the total number of hands 20% bigger

AGENTS = ["Neural network", "Table"]
CHECKPOINTS = [30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000, 30_000_000]
SHOWN = 1_000_000  # for the example of 16 against a 10
RUNS = 4

# Every situation, as [count level, total, dealer card, ace], like the tables
SITUATIONS = np.array([(level, total, card, int(ace)) for level in range(2 * LEVELS + 1)
                       for total, card, ace in sorted(exact.solve()[1])])
CELLS = tuple(SITUATIONS.T)


def describe():
    """What the network sees: the count, the ace, then 1 for the right total and card."""
    level, total, card, ace = CELLS
    inputs = [(level - LEVELS) / LEVELS, ace]
    inputs += [card == c for c in range(1, 11)] + [total == t for t in range(4, 22)]
    return np.array(inputs, np.float32).T


class Network:
    """inputs -> hidden neurons, in one or more layers -> the value of stand, hit and double."""

    def __init__(self, seed, inputs, *hidden):
        rng = np.random.default_rng(seed)
        self.weights = []  # the numbers it learns: a table for each layer, then its constants
        for before, after in pairwise([inputs, *hidden, 3]):
            size = (2 / before) ** 0.5
            if len(self.weights) == 2 * len(hidden):
                size = 0.1 * size  # the last layer starts small, so all values start near 0
            self.weights += [rng.normal(0, size, (before, after)).astype(np.float32),
                             np.zeros(after, np.float32)]
        self.steps = 0
        self.mean = [np.zeros_like(w) for w in self.weights]
        self.square = [np.zeros_like(w) for w in self.weights]

    def forward(self, inputs):
        """What comes out of each layer, starting with the inputs. The values are the last."""
        layers = [inputs]
        for table, constants in zip(self.weights[::2], self.weights[1::2]):
            if len(layers) > 1:
                layers[-1] = np.maximum(layers[-1], 0)  # hidden neurons: negative becomes 0
            layers.append(layers[-1] @ table + constants)
        return layers

    def gradients(self, inputs, results, tries):
        """How the error changes with each weight, working back from the output."""
        layers = self.forward(inputs)
        error = 2 * tries * (layers[-1] - results) / tries.sum()  # common situations count more
        gradients = []
        for i in reversed(range(len(layers) - 1)):
            gradients = [layers[i].T @ error, error.sum(0)] + gradients
            if i > 0:
                error = (error @ self.weights[2 * i].T) * (layers[i] > 0)
        return gradients

    def learn(self, inputs, results, tries, rate):
        """One small step for every weight, towards a smaller error (the Adam method)."""
        self.steps += 1
        for weight, gradient, mean, square in zip(
                self.weights, self.gradients(inputs, results, tries), self.mean, self.square):
            mean += 0.1 * (gradient - mean)
            square += 0.001 * (gradient ** 2 - square)
            weight -= (rate * mean / (1 - 0.9 ** self.steps)
                       / (np.sqrt(square / (1 - 0.999 ** self.steps)) + 1e-8))


def one_run(job):
    """Train one agent. Returns its scores with their times, 16 against a 10, and its table."""
    name, seed = job
    # The average result and the number of tries. The table plays with these averages.
    # The network learns from them: it is the same as learning again from every past hand.
    averages, tries = new_table(LEVELS), new_table(LEVELS)
    inputs = describe()
    network = Network(seed, inputs.shape[1], HIDDEN) if name == "Neural network" else None
    policy = new_table(LEVELS) if network else averages
    train(0, 1, policy, new_table(LEVELS), new_table(LEVELS),
          *new_deck(1), LEVELS, PLAYED[1])  # compile now, so that it is not in the training time
    cards, deck = new_deck(1)
    done, rounds, seconds, scores, gaps = 0, 0, 0.0, [], {}

    for target in CHECKPOINTS:
        start = time.perf_counter()
        while done < target:
            hands = min(target, max(2_000, int(done * ROUND))) - done
            train(1_000 * seed + rounds, hands, policy, averages, tries,
                  cards, deck, LEVELS, PLAYED[1])
            done += hands
            rounds += 1
            if network:
                results, weight = (t[CELLS].astype(np.float32) for t in (averages, tries))
                for step in range(STEPS):
                    network.learn(inputs, results, weight, RATE * (1 - 0.9 * step / STEPS))
                policy[CELLS] = network.forward(inputs)[-1]
        seconds += time.perf_counter() - start
        stand, hit, _ = policy[:, 16, 10, 0].T
        gaps[target] = stand - hit
        scores.append((average(test(10_000, 5_000_000, 2, policy, 1)), seconds))
    return scores, gaps, policy


def save_for_web(Q, path):
    """Save the agent that counts cards for the page in web/, with the value of each count."""
    with ThreadPoolExecutor((os.cpu_count() or 2) // 2 or 1) as pool:
        learned = test(20_000, BET_HANDS, BET_PARTS, Q, 1, pool)  # what each count is worth
        results = test(30_000, BET_HANDS, BET_PARTS, Q, 1, pool)  # new hands, to test the bets
    values = learned[:, 1] / learned[:, 0]
    score, bet_score = average(results), with_bets(results, np.where(values > 0, BIG_BET, 1))[0]
    rows = [f'"{total},{card},{int(ace)}": '
            + json.dumps(Q[:, total, card, int(ace)].round(4).tolist(), separators=(",", ":"))
            for total, card, ace in sorted(exact.solve()[1])]
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write("// Made by network.py. For each situation, one list per count from -5 to +5:\n"
                   "// the value of stand, hit, double. byCount: the value of the next hand.\n"
                   f'const COUNTING_AGENT = {{"hands": {CHECKPOINTS[-1]}, "score": {score:.5f}, '
                   f'"betScore": {bet_score:.5f}, "bigBet": {BIG_BET},\n'
                   f'"byCount": {json.dumps(values.round(5).tolist())}, "states": {{\n'
                   + ",\n".join(rows) + "\n}};\n"
                   'if (typeof module !== "undefined") module.exports = COUNTING_AGENT;\n')
    return score, bet_score


def load_from_web(path):
    """Read an agent saved by save_for_web. Returns its table, and everything in the file."""
    with open(path, encoding="utf-8") as file:
        text = file.read()
    data = json.loads(text[text.index("= {") + 2:text.index("};") + 1])
    Q = new_table(LEVELS)
    for situation, values in data["states"].items():
        total, card, ace = map(int, situation.split(","))
        Q[:, total, card, ace] = values
    return Q, data


if __name__ == "__main__":
    jobs = [(name, seed) for name in AGENTS for seed in range(1, RUNS + 1)]
    with ProcessPoolExecutor(min(len(jobs), (os.cpu_count() or 2) // 2 or 1)) as pool:
        runs = dict(zip(jobs, pool.map(one_run, jobs)))
    curves = {name: [[score for score, _ in runs[name, seed][0]] for seed in range(1, RUNS + 1)]
              for name in AGENTS}
    seconds = {name: np.mean([[s for _, s in runs[name, seed][0]]
                              for seed in range(1, RUNS + 1)], axis=0) for name in AGENTS}

    size = sum(w.size for w in Network(0, describe().shape[1], HIDDEN).weights)
    print(f"Numbers to learn: {size:,} in the network, {3 * len(SITUATIONS):,} in the table")
    print(f"\nOne deck, always betting 1. Average result per hand, mean of {RUNS} runs")
    print(f"{'hands trained':>13}" + "".join(f"{name:>16}{'time':>7}" for name in AGENTS))
    for i, hands in enumerate(CHECKPOINTS):
        print(f"{hands:>13,}" + "".join(
            f"{np.mean([run[i] for run in curves[name]]):>+16.4f}{seconds[name][i]:>6.1f}s"
            for name in AGENTS))

    # The best estimate we have: the mean of the tables after the longest training
    truth = np.mean([runs["Table", seed][1][CHECKPOINTS[-1]]
                     for seed in range(1, RUNS + 1)], axis=0)
    gaps = {name: [runs[name, seed][1][SHOWN] for seed in range(1, RUNS + 1)] for name in AGENTS}
    print(f"\n16 against a 10 after {SHOWN:,} hands: mean error on (stand - hit)")
    for name in AGENTS:
        print(f"{name:<15} {np.mean(np.abs(np.array(gaps[name]) - truth)):.3f}")

    charts.network(CHECKPOINTS, curves, gaps, truth, "network.png")
    print("\nSaved network.png")

    # The page uses the mean of the networks, which is steadier than one of them
    mean = np.mean([runs["Neural network", seed][2] for seed in range(1, RUNS + 1)], axis=0)
    score, bet_score = save_for_web(mean, "web/counting_agent.js")
    print(f"Saved web/counting_agent.js, used by the page web/index.html. "
          f"Its score: {score:+.4f} always betting 1, {bet_score:+.4f} betting 1 or {BIG_BET}")
