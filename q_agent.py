"""The second learning player: Q-LEARNING.

It picks actions exactly like the Monte Carlo agent. Only the learning differs:

    Monte Carlo:  wait for the end of the hand, learn from the real result.
    Q-learning:   learn after every move, from its own guess about the next state.
"""
from agent import MonteCarloAgent
from blackjack import HIT, STAND, Hand


class QLearningAgent(MonteCarloAgent):
    def __init__(self, learning_rate=None, **settings):
        super().__init__(**settings)
        self.learning_rate = learning_rate  # None means 1 / number of tries

    def learn_move(self, state, action, reward, next_state):
        """Learn from one single move."""
        if next_state is None:
            target = reward  # the hand is over, so this is the real result
        else:
            # BOOTSTRAPPING: use the current guess for the best next action.
            # Doubling is left out, because it is never allowed after the first move
            q = self.Q[self.view(next_state)]
            target = reward + max(q[STAND], q[HIT])

        seen = self.view(state)
        self.N[seen][action] += 1
        rate = self.learning_rate or 1 / self.N[seen][action]
        self.Q[seen][action] += rate * (target - self.Q[seen][action])

    def train(self, hands):
        for _ in range(hands):
            self.first_move = True
            hand = Hand(self.can_double, self.first_cards())
            state, done = hand.state(), False
            while not done:
                action = self.explore(state, hand.allowed())
                next_state, reward, done = hand.step(action)
                self.learn_move(state, action, reward, next_state)
                state = next_state
