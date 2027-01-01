"""Steps 3 and 4: the learning player (MONTE CARLO CONTROL)."""
import random
from collections import defaultdict

from blackjack import ALL_MOVES, BASIC_MOVES, HIT, STAND, play, random_start


class MonteCarloAgent:
    def __init__(self, epsilon=0.1, fade=None, first_move_only=False, sees_dealer=True,
                 can_double=False, equal_starts=False):
        self.epsilon = epsilon          # how often to try a random action
        self.fade = fade                # visits until a state's epsilon has halved
        self.first_move_only = first_move_only  # explore once per hand, then play well
        self.first_move = True          # is this the first move of the hand?
        self.sees_dealer = sees_dealer  # only turned off in experiment 3
        self.can_double = can_double    # play the game with double down
        self.equal_starts = equal_starts  # train on every situation equally often

        # Q[state][action]: average final reward seen after that action
        # N[state][action]: how many times that action was tried
        moves = len(ALL_MOVES if can_double else BASIC_MOVES)
        self.Q = defaultdict(lambda: [0.0] * moves)
        self.N = defaultdict(lambda: [0] * moves)

    def view(self, state):
        """What the agent notices about a state."""
        total, dealer_card, usable_ace = state
        return state if self.sees_dealer else (total, usable_ace)

    # Step 3: choosing an action

    def best_action(self, state, allowed=BASIC_MOVES):
        """EXPLOITATION: pick the allowed action with the highest average so far."""
        q = self.Q[self.view(state)]
        return max(allowed, key=q.__getitem__)

    def exploration_rate(self, state):
        """How often to act randomly here. With fade, well-known states get less."""
        if self.fade is None:
            return self.epsilon
        visits = sum(self.N[self.view(state)])
        return self.epsilon * self.fade / (self.fade + visits)

    def explore(self, state, allowed=BASIC_MOVES):
        """EPSILON-GREEDY: usually the best action, sometimes a random one."""
        rate = self.exploration_rate(state)
        if self.first_move_only and not self.first_move:
            rate = 0  # from here on, only the best moves
        self.first_move = False
        if random.random() < rate:
            return random.choice(allowed)
        return self.best_action(state, allowed)

    # Step 4: learning from finished hands

    def learn(self, decisions, reward):
        """Give the final reward to every decision made during the hand."""
        for state, action in decisions:
            seen = self.view(state)
            self.N[seen][action] += 1
            # Running average: new = old + (result - old) / count
            error = reward - self.Q[seen][action]
            self.Q[seen][action] += error / self.N[seen][action]

    def first_cards(self):
        """EXPLORING STARTS: rare hands, like those with an ace, get as much practice."""
        return random_start() if self.equal_starts else None

    def train(self, hands):
        for _ in range(hands):
            self.first_move = True
            decisions, reward = play(self.explore, self.can_double, self.first_cards())
            self.learn(decisions, reward)


if __name__ == "__main__":
    # Watch one estimate settle: hitting on a hard 13 when the dealer shows a 6
    random.seed(3)
    agent = MonteCarloAgent()
    state = (13, 6, False)
    print("Hard 13 against a dealer 6")
    print("  hands trained   stand (tries)     hit (tries)      choice")
    done = 0
    for target in (100, 1_000, 10_000, 100_000, 1_000_000):
        agent.train(target - done)
        done = target
        q, n = agent.Q[state], agent.N[state]
        choice = "hit" if agent.best_action(state) == HIT else "stand"
        print(f"  {done:>13,}   {q[STAND]:+.3f} ({n[STAND]:,})".ljust(36)
              + f"{q[HIT]:+.3f} ({n[HIT]:,})".ljust(17) + choice)
