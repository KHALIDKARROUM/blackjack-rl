# Blackjack RL

**When should you hit, stand, or double your bet?** Two agents learn the answer by playing, without ever being told the card odds.

This is a small project to understand reinforcement learning: Monte Carlo methods, Q-learning, and decisions under uncertainty. The code is plain Python, with no RL library.

![First move learned by the Monte Carlo agent, for each total and dealer card](strategy.png)

## Main results

Average reward per hand (win = 1, draw = 0, loss = -1, and twice as much after a double). The two agents were trained on 1 million hands, and their scores are the average of 8 runs.

| Player | Hit and stand only | With double down |
|---|---:|---:|
| Random | -0.396 | -0.510 |
| Always stand | -0.186 | -0.186 |
| Copy the dealer (hit below 17) | -0.079 | -0.079 |
| Monte Carlo | -0.0469 | -0.0352 |
| Q-learning | -0.0468 | -0.0350 |
| **Best possible** | **-0.0466** | **-0.0340** |

Even perfect play loses a little, because the player can bust before the dealer plays.

1. **When you explore matters as much as how much.** A common method is to play a random move 10% of the time (epsilon-greedy). With it, Monte Carlo gets a hard 16 against a 10 wrong, and more training makes it worse. Exploring only on the first move of each hand fixes it.
2. **Fading is not enough.** Exploring less and less over time only partly solves the problem.
3. **Q-learning needs fewer hands.** With double down, it scores -0.094 after 10,000 hands, against -0.105 for Monte Carlo. After 1 million hands the two are almost equal.
4. **A third move pays off, but only with enough practice.** After 10,000 hands, Monte Carlo plays worse with double down than without it (-0.105 against -0.079). After 100,000 hands it plays better (-0.0475 against -0.0509). There is one more move to try, and results twice as big carry twice as much luck.

The first two results come from the simpler game, with only hit and stand. This is how often Monte Carlo gets a hard 16 against a 10 right (the correct move is to hit, but only just):

| How it explores | After 1 million hands (100 runs) | After 10 million hands (20 runs) |
|---|---:|---:|
| 10% on every move | 22% | 0% |
| Fading from 10% | 53% | 60% |
| **First move only** | **75%** | **100%** |

![Average reward of Monte Carlo and Q-learning as they train on more hands](comparison_double.png)

## Play it yourself

Open [web/index.html](web/index.html) in a browser. You play against the dealer, and after each move the page shows what the trained agent would have done, and how much each move is worth.

It also separates luck from skill: you see your points, and next to them the points you lost to mistakes. A good decision can still lose.

## How the agents learn

For each situation (my total, the dealer's visible card, and whether I have an ace counted as 11), an agent keeps the average result of each move. It then plays the best one.

- **Monte Carlo**: waits for the end of the hand, then learns from the real result.
- **Q-learning**: learns after every move, from its own estimate of the next situation.

The game is simple enough to work out the perfect strategy from the card odds. The agents never see it: it is only used to grade them.

## Run it

Tested with Python 3.14 on Windows.

```powershell
git clone https://github.com/KHALIDKARROUM/blackjack-rl.git
cd blackjack-rl
pip install numpy matplotlib numba
python train.py
```

| Command | What it does | Time |
|---|---|---|
| `python train.py` | Trains the Monte Carlo agent, draws its charts and updates the web page | 30 seconds |
| `python compare.py` | Compares Monte Carlo and Q-learning with double down | 1 minute |
| `python compare.py first` | Same comparison, with only hit and stand | 1 minute |
| `python fading.py` | Tests three ways to explore | 1 minute |
| `python experiments.py` | Shows what happens without exploration, with less data, or without the dealer's card | 2 minutes |
| `python baseline.py` | Scores the simple players | 10 seconds |
| `python test_blackjack.py` | Checks the game and both agents | A few seconds |

Times are approximate, on a recent laptop.

## Files

- [blackjack.py](blackjack.py): the game.
- [agent.py](agent.py): the Monte Carlo agent.
- [q_agent.py](q_agent.py): the Q-learning agent.
- [exact.py](exact.py): the perfect strategy, used for grading.
- [charts.py](charts.py): the drawing code.
- [web/](web): the page where you can play. `node web/test_game.js` checks that it follows the same rules as the Python game.

## Rules used

- Cards come from an endless deck, so counting cards does not help.
- The dealer stops at 17 or more.
- The moves are hit, stand, and double on the first move only (no split).
- After a double, you get exactly one card and your turn ends.
- A win pays 1, with no bonus for a blackjack.
