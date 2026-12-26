"""Step 1: the game (in RL words, the ENVIRONMENT).

The agent never looks inside this file. It only sees a state, picks an action,
and gets a reward at the end of the hand.

Rules: cards come from an endless deck, the dealer stops at 17 or more, and the
only actions are hit and stand. A win pays 1, so there is no blackjack bonus.
"""
import random

STAND, HIT = 0, 1


def draw():
    """One card. Ace is 1; jack, queen and king all count as 10."""
    return min(random.randint(1, 13), 10)


def score(hand):
    """Return (total, usable_ace). An ace counts as 11 when that doesn't bust."""
    total = sum(hand)
    if 1 in hand and total + 10 <= 21:
        return total + 10, True
    return total, False


class Hand:
    """One hand, played one action at a time."""

    def __init__(self):
        self.player = [draw(), draw()]
        self.dealer = [draw(), draw()]

    def state(self):
        total, usable_ace = score(self.player)
        return total, self.dealer[0], usable_ace  # only one dealer card is visible

    def step(self, action):
        """Do one action. Returns (next state, reward, is the hand over?)."""
        if action == HIT:
            self.player.append(draw())
            if score(self.player)[0] > 21:
                return None, -1, True  # bust: lost before the dealer even plays
            return self.state(), 0, False

        # Stand: now the dealer plays. No choices, just a fixed rule
        while score(self.dealer)[0] < 17:
            self.dealer.append(draw())

        player_total, dealer_total = score(self.player)[0], score(self.dealer)[0]
        if dealer_total > 21 or player_total > dealer_total:
            return None, 1, True
        if player_total == dealer_total:
            return None, 0, True
        return None, -1, True


def play(policy):
    """Play one whole hand (one EPISODE).

    policy: a function that takes a state and returns STAND or HIT.
    Returns the list of (state, action) decisions, and the final reward.
    """
    hand = Hand()
    state, done = hand.state(), False
    decisions = []
    while not done:
        action = policy(state)
        decisions.append((state, action))
        state, reward, done = hand.step(action)
    return decisions, reward


def average_reward(policy, hands):
    """Play many hands and return the average reward per hand."""
    return sum(play(policy)[1] for _ in range(hands)) / hands


if __name__ == "__main__":
    # Watch a few hands, using a simple rule: hit below 17
    names = {STAND: "stand", HIT: "hit"}
    for number in range(1, 6):
        decisions, reward = play(lambda state: HIT if state[0] < 17 else STAND)
        print(f"Hand {number}")
        for (total, dealer_card, usable_ace), action in decisions:
            ace = " (usable ace)" if usable_ace else ""
            print(f"  I have {total}{ace}, dealer shows {dealer_card} -> {names[action]}")
        print(f"  reward {reward:+d}")
