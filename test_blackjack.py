"""Checks for the game and both agents. A bug here would teach the wrong lesson."""
import json
import random
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

import betting
import blackjack
import counting
import deep
import exact_deck
import network
from agent import MonteCarloAgent
from blackjack import ALL_MOVES, BASIC_MOVES, DOUBLE, HIT, STAND, Hand, draw, play, score
from exact import solve
from q_agent import QLearningAgent


def play_with_cards(cards, policy, can_double=False):
    """Play one hand with a fixed list of cards instead of random ones."""
    deck = iter(cards)
    original = blackjack.draw
    blackjack.draw = lambda: next(deck)
    try:
        return play(policy, can_double)
    finally:
        blackjack.draw = original


def always_stand(state, allowed):
    return STAND


def hit_below_17(state, allowed):
    return HIT if state[0] < 17 else STAND


def double_when_possible(state, allowed):
    return DOUBLE if DOUBLE in allowed else STAND


def double_9_to_11(state, allowed):
    return DOUBLE if DOUBLE in allowed and 9 <= state[0] <= 11 else hit_below_17(state, allowed)


# Card order in every hand: player, player, dealer (visible), dealer (hidden), then draws

def test_score():
    assert score([10, 7]) == (17, False)
    assert score([1, 6]) == (17, True)        # ace as 11
    assert score([1, 6, 10]) == (17, False)   # ace drops to 1
    assert score([1, 1]) == (12, True)        # only one ace can be 11
    assert score([1, 10]) == (21, True)


def test_win_draw_loss():
    assert play_with_cards([10, 10, 10, 8], always_stand)[1] == 1
    assert play_with_cards([10, 8, 10, 8], always_stand)[1] == 0
    assert play_with_cards([10, 7, 10, 8], always_stand)[1] == -1


def test_player_bust_loses():
    decisions, reward = play_with_cards([10, 6, 10, 6, 10], hit_below_17)
    assert decisions == [((16, 10, False), HIT)]
    assert reward == -1


def test_dealer_bust_wins():
    assert play_with_cards([10, 2, 10, 6, 10], always_stand)[1] == 1


def test_dealer_stands_on_soft_17():
    # Dealer has ace + 6 = 17 and must stop, so 18 wins
    assert play_with_cards([10, 8, 1, 6], always_stand)[1] == 1


def test_every_decision_is_recorded():
    decisions, reward = play_with_cards([2, 3, 10, 7, 4, 10], hit_below_17)
    assert decisions == [
        ((5, 10, False), HIT),
        ((9, 10, False), HIT),
        ((19, 10, False), STAND),
    ]
    assert reward == 1


def test_double_takes_one_card_and_doubles_the_result():
    for card, reward in ((10, 2), (6, 0), (2, -2)):  # 11 becomes 21, 17 or 13, against 17
        result = play_with_cards([5, 6, 10, 7, card], double_when_possible, can_double=True)
        assert result == ([((11, 10, False), DOUBLE)], reward)
    assert play_with_cards([10, 6, 10, 7, 10], double_when_possible, can_double=True)[1] == -2  # bust


def test_double_is_only_for_the_first_move():
    assert Hand().allowed() == BASIC_MOVES
    hand = Hand(can_double=True)
    assert hand.allowed() == ALL_MOVES
    hand.player = [2, 2, 2]  # already took a card
    assert hand.allowed() == BASIC_MOVES
    try:
        hand.step(DOUBLE)
    except ValueError:
        return
    raise AssertionError("doubling after the first move should fail")


def test_card_odds():
    random.seed(0)
    counts = Counter(draw() for _ in range(130_000))
    assert set(counts) == set(range(1, 11))
    assert abs(counts[10] / 130_000 - 4 / 13) < 0.01
    assert abs(counts[1] / 130_000 - 1 / 13) < 0.01


# One losing hand: hit on 12, reach 16, hit again, bust.
TWELVE, SIXTEEN = (12, 10, False), (16, 10, False)


def test_monte_carlo_learns_from_the_real_result():
    agent = MonteCarloAgent()
    agent.Q[SIXTEEN] = [-0.5, -0.4]
    agent.learn([(TWELVE, HIT), (SIXTEEN, HIT)], reward=-1)
    assert agent.Q[TWELVE][HIT] == -1    # every move gets the final result


def test_q_learning_learns_from_its_next_guess():
    agent = QLearningAgent()
    agent.Q[SIXTEEN] = [-0.5, -0.4]
    agent.learn_move(TWELVE, HIT, 0, SIXTEEN)
    assert agent.Q[TWELVE][HIT] == -0.4  # the best guess at 16, before the hand ends
    agent.learn_move(SIXTEEN, HIT, -1, None)
    assert agent.Q[SIXTEEN][HIT] == -1   # the hand is over, so this is the real result


def test_q_learning_does_not_expect_to_double_later():
    agent = QLearningAgent(can_double=True)
    agent.Q[SIXTEEN] = [-0.5, -0.4, 1.0]
    agent.learn_move(TWELVE, HIT, 0, SIXTEEN)
    assert agent.Q[TWELVE][HIT] == -0.4  # not 1.0: a second move can't be a double


def test_both_agents_can_train_with_doubling():
    random.seed(0)
    for agent_type in (MonteCarloAgent, QLearningAgent):
        agent = agent_type(epsilon=1.0, first_move_only=True, can_double=True)
        agent.train(3_000)  # a double at the wrong time would raise an error
        assert sum(n[DOUBLE] for n in agent.N.values()) > 900  # about 1 first move in 3


def test_equal_starts_practice_rare_hands_as_much():
    random.seed(0)
    for agent_type in (MonteCarloAgent, QLearningAgent):
        tries = {}
        for equal_starts in (False, True):
            agent = agent_type(epsilon=1.0, first_move_only=True, can_double=True,
                               equal_starts=equal_starts)
            agent.train(20_000)
            # Doubling is only for the first move, so it counts the first hands
            tries[equal_starts] = agent.N[16, 5, True][DOUBLE], agent.N[16, 10, False][DOUBLE]
        rare, common = tries[False]
        assert common > 5 * rare
        rare, common = tries[True]
        assert 0.4 < rare / common < 2.5


def test_exploration_fades_with_visits():
    agent = MonteCarloAgent(epsilon=0.1, fade=1_000)
    assert agent.exploration_rate(SIXTEEN) == 0.1    # never seen: full exploration
    agent.N[SIXTEEN] = [600, 400]
    assert agent.exploration_rate(SIXTEEN) == 0.05   # 1,000 visits: half
    assert agent.exploration_rate(TWELVE) == 0.1     # other states are not affected
    assert MonteCarloAgent().exploration_rate(SIXTEEN) == 0.1


def test_first_move_only_explores_once_per_hand():
    random.seed(0)
    for agent_type in (MonteCarloAgent, QLearningAgent):
        agent = agent_type(epsilon=1.0, first_move_only=True)
        agent.Q[SIXTEEN] = [-0.5, -0.4]
        first, later = set(), set()
        for _ in range(100):
            agent.first_move = True  # train() does this at the start of each hand
            first.add(agent.explore(SIXTEEN))
            later.add(agent.explore(SIXTEEN))
        assert first == {STAND, HIT}  # the first move is random
        assert later == {HIT}         # after that, always the best move


def test_answer_key_matches_simulation():
    random.seed(0)
    for policy, can_double in ((hit_below_17, False), (double_9_to_11, True)):
        exact_reward = solve(policy, can_double)[0]
        simulated = blackjack.average_reward(policy, 200_000, can_double)
        assert abs(simulated - exact_reward) < 0.01


def test_real_deck_has_the_right_cards():
    cards, deck = counting.new_deck(6)
    seen = Counter(int(counting.draw_and_show(cards, deck)) for _ in range(6 * 52))
    assert seen == {card: 96 if card == 10 else 24 for card in range(1, 11)}
    assert deck[counting.LEFT] == 0 and deck[counting.COUNT] == 0  # a full deck adds up to 0


def test_count_is_per_deck_left():
    for left, count, expected in ((26, 1, 2), (52, 3, 3), (156, 6, 2), (26, -1, -2), (52, 20, 5)):
        deck = counting.new_deck(1)[1]
        deck[counting.LEFT], deck[counting.COUNT] = left, count
        assert counting.count_level(deck, 5) - 5 == expected
        assert counting.count_level(deck, 0) == 0  # this agent ignores the count


def test_bonus_game_matches_the_answer_key():
    """With 500 decks, the cards already played change almost nothing."""
    results = counting.results_by_count(1, 4_000_000, counting.book_table(),
                                        *counting.new_deck(500), 0, 0.5)
    assert abs(counting.average(results) - solve(can_double=True, bonus=True)[0]) < 0.0025


def test_high_count_is_good_for_the_player():
    results = counting.results_by_count(1, 4_000_000, counting.book_table(),
                                        *counting.new_deck(1), 0, 0.5)
    assert counting.average(results[8:]) > 0.01 and counting.average(results[:3]) < -0.01


def cards(**numbers):
    """A few cards, like cards(five=1, ten=2), in the form used by exact_deck.py."""
    names = "none ace two three four five six seven eight nine ten".split()
    return np.array([numbers.get(name, 0) for name in names])


def test_answer_key_for_a_real_deck_on_small_decks():
    """With 3 cards left, the answers can be found by hand. You have 16 in both cases."""
    # Against a 10. If you stand, you win only when the hidden card is the 5: the dealer has
    # 15, takes a 10 and busts. If you hit, you win only when you get the 5: 21 against 20
    values = exact_deck.move_values(16, 10, False, cards(five=1, ten=2))
    assert np.abs(values - [-1 / 3, -1 / 3, -2 / 3]).max() < 1e-9
    # Against an ace. The dealer has no blackjack, so the hidden card is the 5 or the 9. If
    # you stand, you lose against the 9 (20), but with the 5 the dealer takes the two other
    # cards and busts. If you hit, you bust with the 10 (half of the time) and with the 9
    values = exact_deck.move_values(16, 1, False, cards(five=1, nine=1, ten=1))
    assert np.abs(values - [0, -1 / 2, -1]).max() < 1e-9


def test_both_answer_keys_agree_on_a_very_big_deck():
    big_deck = deep.FULL * 50_000
    for i, (state, values) in enumerate(sorted(solve(can_double=True, bonus=True)[1].items())):
        if i % 12 == 0 and 11 <= state[0] < 21:  # low totals are slow
            assert np.abs(exact_deck.move_values(*state, big_deck) - values).max() < 1e-5


@njit(nogil=True)
def perfect_move(agent, deck, total, dealer_card, ace, left, allowed):
    values = exact_deck.move_values(total, dealer_card, ace, left)
    return counting.best_move(values, allowed)


def test_perfect_play_loses_nothing_against_itself():
    always_stands = counting.new_table(0)
    always_stands[..., STAND] = 1
    agents = [(perfect_move, 0), (exact_deck.table_move, always_stands)]
    with ThreadPoolExecutor(4) as pool:
        perfect, stands = exact_deck.against_perfect(agents, 300, pool)
    assert perfect == 0 and stands < -0.1


def test_network_gradients_are_right():
    """Move one weight a little: the error must change as the gradient says.

    The step is tiny so that no neuron switches on or off, which would bend the error.
    """
    rng, inputs = np.random.default_rng(1), network.describe().astype(float)
    results, tries = rng.normal(size=(len(inputs), 3)), rng.random((len(inputs), 3))

    def error(net):
        return (tries * (net.forward(inputs)[-1] - results) ** 2).sum() / tries.sum()

    for hidden in ((32,), (16, 8)):  # one hidden layer, then two
        net = network.Network(1, inputs.shape[1], *hidden)
        net.weights = [w.astype(float) for w in net.weights]
        for weight, gradient in zip(net.weights, net.gradients(inputs, results, tries)):
            for _ in range(10):
                place = tuple(rng.integers(size) for size in weight.shape)
                original = weight[place]
                weight[place] = original + 1e-7
                higher = error(net)
                weight[place] = original - 1e-7
                change = (higher - error(net)) / 2e-7
                weight[place] = original
                assert abs(change - gradient[place]) < 1e-7


def test_network_needs_fewer_hands_than_the_table():
    network.CHECKPOINTS, original = [100_000], network.CHECKPOINTS
    try:
        scores = {name: network.one_run((name, 1))[0][0][0] for name in network.AGENTS}
    finally:
        network.CHECKPOINTS = original
    assert scores["Neural network"] > scores["Table"] + 0.03


def test_network_sees_the_cards_left():
    cards, deck = counting.new_deck(1)
    seen = [int(counting.draw_and_show(cards, deck)) for _ in range(20)]
    left = deep.cards_left(cards, deck)
    assert left.tolist() == (deep.FULL - np.bincount(seen, minlength=11)).tolist()
    more_or_less = np.zeros(11)
    deep.compare_with_full(deep.FULL, more_or_less)
    assert np.abs(more_or_less).max() < 1e-9  # a full deck has no difference with itself
    deep.compare_with_full(left, more_or_less)
    assert abs(more_or_less.sum()) < 1e-9 and np.abs(more_or_less).max() > 0.1


def test_the_two_counting_agents_play_the_same_game():
    """If a table and a network always choose the same move, every hand must end the same."""
    for move in ALL_MOVES:
        Q = counting.new_table(0)
        Q[..., move] = 1
        Q[:, 21] = [1, 0, 0]  # with 21, always stand
        weights = [np.zeros_like(w) for w in network.Network(1, deep.INPUTS, 4, 4).weights]
        weights[-1][move] = 1
        table = counting.results_by_count(1, 200_000, Q, *counting.new_deck(1), 0, 0.5)
        net = deep.results_by_count(1, 200_000, (tuple(weights),), *counting.new_deck(1))[0]
        assert (table == net).all()


def test_network_that_sees_every_card_learns_quickly():
    original = deep.ROUNDS, deep.CHECKPOINTS
    deep.ROUNDS, deep.CHECKPOINTS = 4, [4 * deep.ROUND_HANDS]
    try:
        weights = deep.one_run(1)[0]
    finally:
        deep.ROUNDS, deep.CHECKPOINTS = original
    results = deep.results_by_count(1, 1_000_000, (weights,), *counting.new_deck(1))[0]
    assert counting.average(results) > -0.03  # a player who copies the dealer gets about -0.06


def test_goals_change_the_bets():
    """With 55% wins, points grow the fastest with bets of 10% of the points."""
    seen = np.array([[0, 45, 0, 55, 0, 0], [0, 55, 0, 45, 0, 0]])
    bets = {name: betting.learn_bets(seen, goal) for name, goal in betting.GOALS.items()}
    assert bets["Make points grow"][0, 100] == 8  # the choice nearest to 10
    assert bets["Win the most points"][0, 100] == 32  # the most that a double allows
    assert bets["Be careful"][0, 100] == 4
    for table in bets.values():
        assert (table[1] == 1).all()  # never more than the minimum in a losing game
        points = np.arange(table.shape[1])
        assert ((table == 1) | (2 * table < points)).all()


def test_players_stop_when_broke():
    Q = network.load_from_web(Path(__file__).parent / "web" / "counting_agent.js")[0]
    bets = np.full((2 * counting.LEVELS + 1, betting.MOST_POINTS + 1), 8)
    ends = betting.final_points(1, 200, 5_000, 20, bets, Q, *counting.new_deck(1), 0.5)
    assert ends.min() == 0 and (ends == 0).mean() > 0.5
    assert (betting.final_points(1, 5, 0, 20, bets, Q, *counting.new_deck(1), 0.5) == 20).all()


def read_agent(name):
    text = (Path(__file__).parent / "web" / name).read_text(encoding="utf-8")
    return json.loads(text[text.index("= {") + 2:text.index("};") + 1])


def test_web_page_has_the_counting_agent():
    Q, data = network.load_from_web(Path(__file__).parent / "web" / "counting_agent.js")
    assert set(data["states"]) == {f"{t},{c},{int(a)}" for t, c, a in solve()[1]}
    results = counting.results_by_count(1, 4_000_000, Q, *counting.new_deck(1),
                                        counting.LEVELS, 0.5)
    assert abs(counting.average(results) - data["score"]) < 0.0025
    bets = np.where(np.array(data["byCount"]) > 0, data["bigBet"], 1)
    assert abs(counting.with_bets(results, bets)[0] - data["betScore"]) < 0.012


def test_web_page_has_the_networks_that_see_every_card():
    data = read_agent("deep.js")
    networks = tuple(tuple(np.array(table, np.float32) for table in weights)
                     for weights in data["networks"])
    for total, card, ace, left, values in data["examples"]:
        left = np.array([0] + left)
        assert np.abs(deep.look(networks, total, card, ace, left) - values).max() < 1e-4
    with ThreadPoolExecutor(4) as pool:
        lost = exact_deck.against_perfect([(deep.network_move, networks)], 2_000, pool)[0]
    assert -0.001 < lost < 0  # very close to perfect play
    results = deep.results_by_count(1, 1_000_000, networks, *counting.new_deck(1))[0]
    assert abs(counting.average(results) - data["score"]) < 0.005
    bets = np.repeat([1, counting.BIG_BET], [counting.LEVELS + 1, counting.LEVELS])
    assert abs(counting.with_bets(results, bets)[0] - data["betScore"]) < 0.022

    # With the same count of 0, the 5s decide a hard 16 against a 10
    for seen, best in zip(deep.SEEN.values(), (HIT, STAND)):
        assert sum(counting.COUNT_VALUE[seen]) == 0
        left = deep.FULL - np.bincount(seen, minlength=11)
        for values in (deep.look(networks, 16, 10, False, left),
                       exact_deck.move_values(16, 10, False, left)):
            assert counting.best_move(values, 2) == best


def test_web_page_has_the_betting_agents():
    data = read_agent("bets.js")
    seen = np.array(data["seen"], float)
    assert seen.shape == (2 * counting.LEVELS + 1, len(betting.RESULTS))
    assert data["bets"] == betting.BETS.tolist() and data["results"] == betting.RESULTS.tolist()
    for name, goal in betting.GOALS.items():
        assert betting.learn_bets(seen, goal)[:, data["start"]].tolist() == data["example"][name]


def test_web_page_has_the_trained_agent():
    data = read_agent("agent.js")
    answers = solve(can_double=True)[1]
    assert len(data["states"]) == len(answers)

    def web_policy(state, allowed):
        total, card, ace = state
        return max(allowed, key=data["states"][f"{total},{card},{int(ace)}"]["agent"].__getitem__)

    assert abs(solve(web_policy, can_double=True)[0] - data["score"]) < 1e-5
    for (total, card, ace), values in answers.items():
        shown = data["states"][f"{total},{card},{int(ace)}"]["exact"]
        assert max(abs(a - b) for a, b in zip(shown, values)) < 1e-4


def test_installer_ignores_the_files_of_the_current_folder():
    """In a folder with a hostile matplotlib.py, run.py must use the real library."""
    project = str(Path(__file__).parent)
    code = f"import sys; sys.path.append({project!r}); import run; run.has_libraries(sys.executable)"
    with tempfile.TemporaryDirectory() as folder:
        hostile = Path(folder, "matplotlib.py")
        hostile.write_text("open('i_was_run.txt', 'w').close()")
        subprocess.run([sys.executable, "-P", "-c", code], cwd=folder, check=True)
        assert list(Path(folder).iterdir()) == [hostile]


if __name__ == "__main__":
    tests = [f for name, f in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok  ", test.__name__)
    print(f"All {len(tests)} checks passed")
