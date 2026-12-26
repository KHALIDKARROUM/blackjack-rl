"""The answer key: exact results worked out from the card odds.

The agents never use this file. It is only for grading them without any luck.
It is possible because blackjack is small and we know the odds of every card.
In most real problems we don't, and that is why we need learning.
"""
from functools import lru_cache

from blackjack import ALL_MOVES, BASIC_MOVES

ODDS = {card: (4 if card == 10 else 1) / 13 for card in range(1, 11)}


def add_card(total, usable_ace, card):
    if card == 1 and total + 11 <= 21:
        return total + 11, True
    total += card
    if total > 21 and usable_ace:
        return total - 10, False
    return total, usable_ace


@lru_cache(maxsize=None)
def dealer_results(total, usable_ace):
    """The chance of each final dealer total. A bust is stored as 0."""
    if total > 21:
        return {0: 1.0}
    if total >= 17:
        return {total: 1.0}
    results = {}
    for card, chance in ODDS.items():
        for final, p in dealer_results(*add_card(total, usable_ace, card)).items():
            results[final] = results.get(final, 0) + chance * p
    return results


@lru_cache(maxsize=None)
def stand_value(total, dealer_card):
    results = dealer_results(*add_card(0, False, dealer_card))
    return sum(p * ((total > final) - (total < final)) for final, p in results.items())


def solve(policy=None, can_double=False):
    """Exact average reward per hand, and the exact Q table.

    Pass a policy to grade it. Without one, this finds the best possible play.
    """
    Q = {}

    def value(total, usable_ace, dealer_card, allowed=BASIC_MOVES):
        if total > 21:
            return -1
        state = (total, dealer_card, usable_ace)
        if state not in Q:
            after = [(chance, *add_card(total, usable_ace, card))
                     for card, chance in ODDS.items()]
            hit = sum(chance * value(new_total, new_ace, dealer_card)
                      for chance, new_total, new_ace in after)
            Q[state] = [stand_value(total, dealer_card), hit]  # same order as STAND, HIT
            if can_double:  # one card, then stand, for twice the bet
                Q[state].append(2 * sum(
                    chance * (stand_value(new_total, dealer_card) if new_total <= 21 else -1)
                    for chance, new_total, _ in after))
        if policy is None:
            return max(Q[state][move] for move in allowed)
        return Q[state][policy(state, allowed)]

    first_moves = ALL_MOVES if can_double else BASIC_MOVES
    average = sum(ODDS[a] * ODDS[b] * ODDS[d]
                  * value(*add_card(*add_card(0, False, a), b), d, first_moves)
                  for a in ODDS for b in ODDS for d in ODDS)
    return average, Q


if __name__ == "__main__":
    print(f"Best possible with hit and stand: {solve()[0]:+.5f}")
    print(f"Best possible with double down:   {solve(can_double=True)[0]:+.5f}")
