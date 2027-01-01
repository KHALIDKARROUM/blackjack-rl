"""Step 1: the game (in RL words, the ENVIRONMENT).

The agent never looks inside this file. It only sees a state, picks an action,
and gets a reward at the end of the hand.

Rules: cards come from an endless deck, and the dealer stops at 17 or more. A win
pays 1, so there is no blackjack bonus. You can hit or stand. With can_double,
your first move can also be to double: the bet is 2, you get exactly one card,
and your turn ends.
"""
import random
from itertools import combinations_with_replacement

STAND, HIT, DOUBLE = 0, 1, 2
BASIC_MOVES = (STAND, HIT)
ALL_MOVES = (STAND, HIT, DOUBLE)


def draw():
    """One card. Ace is 1; jack, queen and king all count as 10."""
    return min(random.randint(1, 13), 10)


def score(hand):
    """Return (total, usable_ace). An ace counts as 11 when that doesn't bust."""
    total = sum(hand)
    if 1 in hand and total + 10 <= 21:
        return total + 10, True
    return total, False


# Every pair of first cards, grouped by what the player sees: the total, and the usable ace
groups = {}
for cards in combinations_with_replacement(range(1, 11), 2):
    groups.setdefault(score(cards), []).append(cards)
FIRST_CARDS = list(groups.values())


def random_start():
    """My two cards and the dealer's visible card, with every situation equally likely.

    With normal cards, a 16 against a 10 comes about 20 times more often than an ace and a
    5 against a 5.
    """
    return random.choice(random.choice(FIRST_CARDS)), random.randint(1, 10)


class Hand:
    """One hand, played one action at a time."""

    def __init__(self, can_double=False, start=None):
        self.can_double = can_double
        if start is None:
            self.player = [draw(), draw()]
            self.dealer = [draw(), draw()]
        else:  # the first cards are chosen, and only the dealer's hidden card is random
            self.player, self.dealer = list(start[0]), [start[1], draw()]

    def allowed(self):
        """The moves you can make now. Doubling is only for the first move."""
        if self.can_double and len(self.player) == 2:
            return ALL_MOVES
        return BASIC_MOVES

    def state(self):
        total, usable_ace = score(self.player)
        return total, self.dealer[0], usable_ace  # only one dealer card is visible

    def step(self, action):
        """Do one action. Returns (next state, reward, is the hand over?)."""
        if action not in self.allowed():
            raise ValueError("This move is not allowed now")
        bet = 2 if action == DOUBLE else 1

        if action != STAND:
            self.player.append(draw())
            if score(self.player)[0] > 21:
                return None, -bet, True  # bust: lost before the dealer even plays
        if action == HIT:
            return self.state(), 0, False

        # Stand or double: now the dealer plays. No choices, just a fixed rule
        while score(self.dealer)[0] < 17:
            self.dealer.append(draw())

        player_total, dealer_total = score(self.player)[0], score(self.dealer)[0]
        if dealer_total > 21 or player_total > dealer_total:
            return None, bet, True
        if player_total == dealer_total:
            return None, 0, True
        return None, -bet, True


def play(policy, can_double=False, start=None):
    """Play one whole hand (one EPISODE).

    policy: a function that takes a state and the allowed moves, and returns a move.
    start: the first cards, from random_start(). Without it, they are dealt as usual.
    Returns the list of (state, action) decisions, and the final reward.
    """
    hand = Hand(can_double, start)
    state, done = hand.state(), False
    decisions = []
    while not done:
        action = policy(state, hand.allowed())
        decisions.append((state, action))
        state, reward, done = hand.step(action)
    return decisions, reward


def average_reward(policy, hands, can_double=False):
    """Play many hands and return the average reward per hand."""
    return sum(play(policy, can_double)[1] for _ in range(hands)) / hands


if __name__ == "__main__":
    # Watch a few hands, using a simple rule: hit below 17
    names = {STAND: "stand", HIT: "hit"}
    for number in range(1, 6):
        decisions, reward = play(lambda state, allowed: HIT if state[0] < 17 else STAND)
        print(f"Hand {number}")
        for (total, dealer_card, usable_ace), action in decisions:
            ace = " (usable ace)" if usable_ace else ""
            print(f"  I have {total}{ace}, dealer shows {dealer_card} -> {names[action]}")
        print(f"  reward {reward:+d}")
