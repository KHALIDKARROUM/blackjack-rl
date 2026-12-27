"""The answer key for a real deck: the exact value of each move, whatever cards are left.

In exact.py the deck is endless, so the odds never change. Here each card that
leaves changes them. So this goes through every card that can still come, for the
player and then for the dealer. It works for one hand at a time: there are too many
decks to keep all the answers in a table.

The agents never see these numbers. They are only used to grade them.
"""
import random

import numpy as np
from numba import njit, types
from numba.typed import Dict

from blackjack import DOUBLE, HIT, STAND
from counting import (LEFT, PLAYED, add_card, best_move, count_level, deal, draw_and_show,
                      finish_hand, new_deck, shuffle_if_needed)

HALF = PLAYED[1]  # the deck is shuffled again when half of it is played
# For each card the dealer shows, the hidden card that would make a blackjack (0 if none can).
# The dealer has already checked, so when you play, the hidden card is not this one.
NOT_HIDDEN = np.array([0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 1])
CODES = np.array([0] + [22 ** i for i in range(10)])  # to write the cards drawn as one number
BUST = 22


@njit(nogil=True)
def cards_left(cards, deck):
    """How many cards of each value are still in the deck. Place 0 stays empty."""
    left = np.zeros(11, np.int64)
    for i in range(deck[LEFT]):
        left[cards[i]] += 1
    return left


@njit(nogil=True)
def dealer_plays(total, ace, left, number, chance, ends):
    """Add the chance of each way the dealer's hand can end."""
    if total >= 17:
        ends[min(total, BUST)] += chance
        return
    for card in range(1, 11):
        if left[card] > 0:
            new_total, new_ace = add_card(total, ace, card)
            new_chance = chance * left[card] / number
            left[card] -= 1
            dealer_plays(new_total, new_ace, left, number - 1, new_chance, ends)
            left[card] += 1


@njit(nogil=True)
def stand_value(total, dealer_card, left):
    ends, number, never = np.zeros(BUST + 1), left.sum(), NOT_HIDDEN[dealer_card]
    start, start_ace = add_card(0, False, dealer_card)
    for hidden in range(1, 11):
        if hidden != never and left[hidden] > 0:
            dealer, ace = add_card(start, start_ace, hidden)
            chance = left[hidden] / (number - left[never])
            left[hidden] -= 1
            dealer_plays(dealer, ace, left, number - 1, chance, ends)
            left[hidden] += 1
    return ends[BUST] + ends[:total].sum() - ends[total + 1:BUST].sum()


@njit(nogil=True)
def chance_of(card, dealer_card, left):
    """The chance to draw this card next, knowing what the hidden card is not."""
    number, never = left.sum(), NOT_HIDDEN[dealer_card]
    if card == never:
        return left[card] / (number - 1)
    possible = number - left[never]
    return left[card] / possible * (possible - 1) / (number - 1)


@njit(nogil=True)
def best_value(total, ace, dealer_card, left, drawn, known):
    """What the hand is worth from here with perfect play: hit or stand, but no double."""
    if total > 21:
        return -1.0
    if drawn in known:  # the same cards in another order
        return known[drawn]
    best = stand_value(total, dealer_card, left)
    if total < 21:
        hit = 0.0
        for card in range(1, 11):
            if left[card] > 0:
                chance = chance_of(card, dealer_card, left)
                new_total, new_ace = add_card(total, ace, card)
                left[card] -= 1
                hit += chance * best_value(new_total, new_ace, dealer_card, left,
                                           drawn + CODES[card], known)
                left[card] += 1
        best = max(best, hit)
    known[drawn] = best
    return best


@njit(nogil=True)
def move_values(total, dealer_card, ace, left):
    """The exact value of stand, hit and double. left: the cards you have not seen."""
    left, known = left.copy(), Dict.empty(types.int64, types.float64)
    values = np.zeros(3)
    values[STAND] = stand_value(total, dealer_card, left)
    for card in range(1, 11):
        if left[card] > 0:
            chance = chance_of(card, dealer_card, left)
            new_total, new_ace = add_card(total, ace, card)
            left[card] -= 1
            values[HIT] += chance * best_value(new_total, new_ace, dealer_card, left,
                                               CODES[card], known)
            after_double = -1.0 if new_total > 21 else stand_value(new_total, dealer_card, left)
            values[DOUBLE] += 2 * chance * after_double
            left[card] += 1
    return values


@njit(nogil=True)
def all_values(situations):
    """The exact values for many situations: my total, the dealer's card, my ace, cards left."""
    values = np.empty((len(situations), 3))
    for i, row in enumerate(situations):
        values[i] = move_values(row[0], row[1], row[2] == 1, row[3:])
    return values


@njit(nogil=True)
def table_move(Q, deck, total, dealer_card, ace, left, allowed):
    """The move of an agent with a table. It only knows the count, not the cards left."""
    return best_move(Q[count_level(deck, len(Q) // 2), total, dealer_card, int(ace)], allowed)


@njit(nogil=True)
def decisions(first_seed, hands, choose, agent, cards, deck):
    """Play some hands. Returns each situation, how many moves were allowed, and the move.

    Every agent gets the same hands: from one hand to the next, the deck moves on as if the
    player had stood. So two agents only differ when they choose different moves.
    """
    most = 9 * hands  # with one deck, a hand has at most 9 decisions
    situations, moves, made = np.empty((most, 14), np.int64), np.empty((most, 2), np.int64), 0
    for hand in range(hands):
        random.seed(first_seed + hand)
        shuffle_if_needed(cards, deck, HALF)
        total, ace, dealer_card, hidden_card, over, _ = deal(cards, deck)
        if over:
            continue
        my_cards, my_deck = cards.copy(), deck.copy()
        finish_hand(cards, deck, total, 1.0, dealer_card, hidden_card)

        move, allowed = HIT, 3
        while move == HIT and total < 21:
            left = cards_left(my_cards, my_deck)
            left[hidden_card] += 1  # for the player, this card could still be anywhere
            move = choose(agent, my_deck, total, dealer_card, ace, left, allowed)
            situations[made, :3] = total, dealer_card, int(ace)
            situations[made, 3:] = left
            moves[made] = allowed, move
            made += 1
            allowed = 2  # doubling is only for the first move
            if move != STAND:
                total, ace = add_card(total, ace, draw_and_show(my_cards, my_deck))
    return situations[:made], moves[:made]


def against_perfect(agents, hands, pool):
    """The average result per hand of each agent, minus the result of perfect play.

    agents: for each one, the function that chooses its moves and what this function needs.
    Each decision is marked with the exact values, which have no luck in them. So a few
    thousand hands are enough to tell two good agents apart.
    """
    logs = list(pool.map(lambda agent: decisions(40_000_000, hands, *agent, *new_deck(1)), agents))
    situations = np.concatenate([log[0] for log in logs])
    different, places = np.unique(situations, axis=0, return_inverse=True)
    values = np.concatenate(list(pool.map(all_values, np.array_split(different, 200))))[places]

    results, start = [], 0
    for _, moves in logs:
        mine, start = values[start:start + len(moves)], start + len(moves)
        mine[moves[:, 0] == 2, DOUBLE] = -np.inf  # not allowed after the first move
        chosen = mine[np.arange(len(moves)), moves[:, 1]]
        results.append((chosen - mine.max(axis=1)).sum() / hands)
    return results
