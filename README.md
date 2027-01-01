# Blackjack RL

[![CI](https://github.com/KHALIDKARROUM/blackjack-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/KHALIDKARROUM/blackjack-rl/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

**When should you hit, stand, or double your bet?** The agents in this project learn the answer by playing, without ever being told the card odds.

It is a small project to understand reinforcement learning (RL): Monte Carlo methods, Q-learning, card counting, and neural networks. The code is plain Python, with no RL library.

- **The agents almost reach perfect play.** After 1 million hands, they lose 0.035 per hand on average, against 0.034 for the best possible strategy.
- **Counting cards can beat the dealer.** With one deck, an agent that counts and bets 1 or 8 wins 0.03 per hand on average.
- **A neural network learns from about 10 times fewer hands** than a table, but it does not save computing time here.
- **An agent that sees every card left plays almost perfectly.** There are more than 17 million different decks, too many for a table, so neural networks learn them. With the same bets of 1 or 8, it wins 0.04 per hand.
- **An agent only learns what you reward.** The agent that wins the most on average is also the one that goes broke most often. Changing its goal fixes this.
- **You can [play too](https://khalidkarroum.github.io/blackjack-rl/web/)**, compare each of your moves with a trained agent, and learn to count cards without going broke.

## Play it yourself

![The counting game, with 16 against a king. The agent that counts would stand. The agent that sees every card would hit, because many 5s are left](page.jpg)

**[Play it online](https://khalidkarroum.github.io/blackjack-rl/web/)**, or download the project and open `web/index.html` in a browser. There is nothing to install. The page has two games:

- **Simple game:** an endless deck. After each move, the page shows what the trained agent would have done, and how much each move is worth.
- **[Count cards](https://khalidkarroum.github.io/blackjack-rl/web/#count):** one real deck and 1,000 points. You keep the count, and choose a bet from 1 to 64 before each hand. The page tells you if your count was right and if your bet was risky, and shows the bets of three agents with different goals. If you lose all your points, the game is over. If you turn on the help, a second agent also tells you when the count is not enough, and why: for example, because no 5 is left.

Both games separate luck from skill: you see your points, and next to them the points you lost to wrong moves. A good decision can still lose. Your points and the hand you are playing are saved in your browser, on your device only, so a reload does not cancel a bad hand.

## Main results

This is what the Monte Carlo agent learned to do on its first move:

![First move learned by the Monte Carlo agent, for each total and dealer card](strategy.png)

It practiced every situation equally often. With normal cards, hands with an ace are rare, and it made more mistakes with them.

Average reward per hand (win = 1, draw = 0, loss = -1, and twice as much after a double). Two agents, Monte Carlo and Q-learning, were trained on 1 million hands, and their scores are the average of 8 runs.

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

## Can counting cards beat the dealer?

**Yes with one deck, if you bet more at the right time. With six decks, the same bets are not enough.**

Until here, the deck was endless, so the past did not matter. [counting.py](counting.py) uses a real deck, where each card played changes the odds. A blackjack (an ace and a 10) also pays 1.5.

The agent sees one more number, the count. It goes up by 1 for each small card played (2 to 6), and down by 1 for each 10 or ace. A high count means that more 10s and aces are left, and this is good for the player.

| Average result per hand, one deck | Always bets 1 | Bets 1 or 8 |
|---|---:|---:|
| Book strategy, without counting | -0.0056 | |
| Monte Carlo, ignores the count | -0.0047 | |
| Monte Carlo, counts cards | -0.0032 | **+0.0295** |

The agents were trained on 30 million hands, 4 times each. The bets were learned by one of these agents, then tested on 80 million new hands.

1. **The count tells you when to bet more.** The next hand is worth -0.034 when the count is very low, and +0.031 when it is very high. It is positive for about a third of the hands.
2. **More information needs more practice.** With the count, there are 11 times more situations to learn. After 1 million hands, the agent that counts is much worse (-0.0168 against -0.0066). It needs about 10 million hands to catch up.
3. **The count decides the hard 16 against a 10.** When the count is close to zero, hitting and standing are worth almost the same. On average, the 4 agents learned to hit when it is lower and to stand when it is higher.
4. **Luck stays bigger than the advantage for a long time.** The agent that wins on average is ahead only 57% of the time after 1,000 hands, and 96% after 100,000.
5. **The number of decks matters.** With six decks, the count moves less. With the same training and the same bets, the agent still loses a little (-0.003).

![Learning with and without the count, and the value of the next hand for each count](counting.png)

## Can a neural network learn from fewer hands?

**Yes, about 10 times fewer. But it does not save computing time here.**

The table learns each situation alone. What it learns about 16 against a 10 with a count of +2 says nothing about the same hand with +3. [network.py](network.py) replaces it with a small neural network, written with numpy only. It computes the values from a description of the situation, so similar situations share what they learn.

Both agents count cards, play with one deck and always bet 1. The scores are the average of 4 runs:

| Hands trained | Neural network | Table |
|---:|---:|---:|
| 100,000 | **-0.0100** | -0.0696 |
| 1,000,000 | **-0.0047** | -0.0168 |
| 10,000,000 | **-0.0037** | -0.0046 |
| 30,000,000 | -0.0033 | -0.0033 |

1. **Sharing saves hands.** After 1 million hands, the network plays as well as the table after 10 million. It has 1,091 numbers to learn, against 9,240 for the table.
2. **With enough hands, the table catches up.** After 30 million hands, the two scores are the same.
3. **Hands are cheap here, so the table is still a good choice.** To reach -0.0047, the network needs about 6.5 seconds and the table about 3. A network is worth it when each try is slow or expensive, or when there are too many situations for a table.

![Learning with a network and with a table, and their answers for 16 against a 10](network.png)

## What if the agent sees every card left?

**It plays almost perfectly, and wins about a quarter more than by counting.**

The count gives the same +1 to all the small cards. With a count of 0, the deck may have all its 5s or none, and this can change the right move. In [deep.py](deep.py), the agent sees how many cards of each value are left. That makes more than 17 million different decks, so it needs neural networks. Four of them learn alone, from 30 million hands each, and the agent uses the mean of their answers. It only chooses the moves: its bets still follow the count.

To grade it, [exact_deck.py](exact_deck.py) works out the exact value of each move, by going through all the cards that can still come:

| Average result per hand, one deck | Always bets 1 | Bets 1 or 8 | Compared with perfect play |
|---|---:|---:|---:|
| Book strategy, without counting | -0.0056 | | -0.0058 |
| Network that sees the count | -0.0030 | +0.0320 | -0.0034 |
| **Networks that see every card** | **-0.0002** | **+0.0406** | **-0.0004** |

1. **Better information is worth more than more practice.** After 3 million hands each, the networks that see every card already play better than the one that sees the count after 30 million.
2. **Four networks together are better than one.** Each one makes its own mistakes, and the mean hides some of them: alone, they lose 0.0008 against perfect play. But this is not free: one network with 30 million hands is as good as four with 10 million each.
3. **The 5 is the most important card.** When a 5 leaves a full deck, the next hand is worth 0.0065 more. The count treats it like a 2 (0.0027), and ignores the 7, which is worth as much as the 2.
4. **The same count can hide two different answers.** Take 16 against a 10, with a count of 0 and 42 cards left. If all the 5s are left, it is better to hit. If they are all gone, it is better to stand. The agent finds both.

![Learning compared with perfect play, and how much the next hand changes when each card leaves the deck](deep.png)

## Can the agent keep its points?

**Yes, but only when its goal says so, and when it starts with enough points.**

The agent that counts cards wins on average, but it bets 8 even when it has almost nothing left. In [betting.py](betting.py), it sees how many points it has, and learns to choose its bet, from 1 to 64. It plays the cards as before.

Three agents learn from the same 80 million hands. Only their goal (the reward) is different. Then 4,000 new players follow each one, for 20,000 hands or until they are broke:

| Start with 1,000 points | Went broke | The middle player ends with | Average |
|---|---:|---:|---:|
| Always 1 or 8 | 4% | 1,640 | 1,624 |
| Goal: win the most points | **68%** | 0 | 3,440 |
| Goal: make points grow | 2% | **2,029** | 3,558 |
| Goal: be careful | **0%** | 1,666 | 2,017 |

1. **The average hides the losers.** "Win the most points" sounds like the right goal, and its average is high. But a few lucky players win a lot, and two out of three lose everything.
2. **To grow, bet a share of what you have.** The second goal rewards the growth of the points, in percent (their logarithm). The agent then bets more when the count is high and when it has more points. This is close to a known rule, the Kelly criterion, but nobody told the agent.
3. **A good strategy cannot replace a small start.** With 100 points, 64% of the players still go broke, against 77% with bets of 1 or 8. The smallest bet is already too big for them.

![The bets that make points grow, and the players who go broke with each goal](betting.png)

## How the agents learn

For each situation (my total, the dealer's visible card, and whether I have an ace counted as 11), an agent keeps the average result of each move. It then plays the best one.

- **Monte Carlo**: waits for the end of the hand, then learns from the real result.
- **Q-learning**: learns after every move, from its own estimate of the next situation.

The game is simple enough to work out the perfect strategy from the card odds. The agents never see it: it is only used to grade them.

## Run it

You need Python 3.11 or later. Get the project:

```powershell
git clone https://github.com/KHALIDKARROUM/blackjack-rl.git
cd blackjack-rl
```

Then one command does everything:

```powershell
python run.py
```

It trains the agent while you watch its score improve, then opens the game in your browser so you can play against it. This takes about 30 seconds. If the libraries are missing, it first installs them in a `.venv` folder inside the project, so nothing else on your computer changes. Their versions are fixed, and each file is checked before it is installed. On macOS or Linux, the command may be `python3 run.py`.

To run the checks and all the experiments too, and draw every chart of this page again, use `python run.py all` (about 16 minutes).

You can also run each part alone, after `pip install -r requirements.txt`:

| Command | What it does | Time |
|---|---|---|
| `python train.py` | Trains the Monte Carlo agent, draws its charts and updates the simple game of the web page | 30 seconds |
| `python compare.py` | Compares Monte Carlo and Q-learning with double down | 1 minute |
| `python compare.py first` | Same comparison, with only hit and stand | 1 minute |
| `python fading.py` | Tests three ways to explore | 1 minute |
| `python counting.py` | Trains the agent that counts cards, with one deck | 1 minute |
| `python counting.py 6` | Same, with six decks | 1 minute |
| `python experiments.py` | Shows what happens without exploration, with less data, or without the dealer's card | 2 minutes |
| `python network.py` | Compares a neural network with the table, with one deck, and updates the counting game of the web page | 1 minute |
| `python deep.py` | Trains the agent that sees every card left, compares it with perfect play, and updates the web page | 5 minutes |
| `python betting.py` | Learns how much to bet with three different goals, and updates the bets of the web page | 1 minute |
| `python baseline.py` | Scores the simple players | 10 seconds |
| `python test_blackjack.py` | Checks the games and the agents | 1 minute |
| `node web/test_game.js` | Checks that the page follows the same rules (needs Node.js) | 15 seconds |
| `node web/test_page.js` | Plays on the real page and checks the points (needs Node.js, and Chrome or Edge) | 30 seconds |

Times are approximate, on a recent laptop.

## Files

- [run.py](run.py): the one command that runs the project.
- [blackjack.py](blackjack.py): the game.
- [agent.py](agent.py): the Monte Carlo agent.
- [q_agent.py](q_agent.py): the Q-learning agent.
- [counting.py](counting.py): the real deck, and the agent that counts cards.
- [network.py](network.py): the neural network, and its comparison with the table.
- [deep.py](deep.py): the agent that sees every card left.
- [betting.py](betting.py): the agent that chooses its bet from the count and its points.
- [exact.py](exact.py): the perfect strategy for an endless deck, used for grading.
- [exact_deck.py](exact_deck.py): the exact value of each move for a real deck, also used for grading.
- [charts.py](charts.py): the drawing code.
- [web/](web): the page where you can play.

## Rules used

- Cards come from an endless deck, so counting cards does not help.
- In `counting.py`, one deck is shuffled again when half of it is played, and six decks after three quarters.
- The dealer stops at 17 or more.
- The moves are hit, stand, and double on the first move only (no split).
- After a double, you get exactly one card and your turn ends.
- A win pays 1, with no bonus for a blackjack.
- In `counting.py`, a blackjack pays 1.5. If the dealer has one, the hand ends before you play.

This project is for learning. It is not advice to gamble: even the agent that counts cards needs many thousands of hands before luck stops hiding its small advantage.

## License

[MIT](LICENSE)
