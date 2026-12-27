// The rules of both games, the same as in blackjack.py and counting.py. No drawing code here.
const STAND = 0, HIT = 1, DOUBLE = 2;

// One card from an endless deck. Rank 1 is an ace; 11, 12, 13 are J, Q, K.
function draw(random = Math.random) {
  return { rank: 1 + Math.floor(random() * 13), suit: Math.floor(random() * 4) };
}

// An ace counts as 11 when that doesn't bust.
function score(hand) {
  const total = hand.reduce((sum, card) => sum + Math.min(card.rank, 10), 0);
  const ace = hand.some(card => card.rank === 1) && total + 10 <= 21;
  return { total: ace ? total + 10 : total, ace };
}

// Doubling is only for the first move.
function allowedMoves(player) {
  return player.length === 2 ? [STAND, HIT, DOUBLE] : [STAND, HIT];
}

function dealerDraws(dealer) {
  return score(dealer).total < 17;
}

function result(player, dealer, bet) {
  const mine = score(player).total, theirs = score(dealer).total;
  if (mine > 21) return -bet;
  if (theirs > 21 || mine > theirs) return bet;
  return mine === theirs ? 0 : -bet;
}

// The key of a situation in agent.js: my total, dealer's visible card, usable ace.
function situation(player, dealer) {
  const { total, ace } = score(player);
  return `${total},${Math.min(dealer[0].rank, 10)},${ace ? 1 : 0}`;
}

function bestMove(values, moves) {
  return moves.reduce((best, move) => (values[move] > values[best] ? move : best), moves[0]);
}

// The counting game: one real deck. It remembers the cards left and the count.
function newDeck() {
  const cards = Array.from({ length: 52 }, (_, i) => ({ rank: i % 13 + 1, suit: Math.floor(i / 13) }));
  return { cards, left: 52, count: 0 };
}

// Take a random card among those left. Nobody has seen it yet.
function drawFrom(deck, random = Math.random) {
  const { cards } = deck, i = Math.floor(random() * deck.left), last = --deck.left;
  [cards[i], cards[last]] = [cards[last], cards[i]];
  return cards[last];
}

// The count goes up by 1 for a 2 to 6, and down by 1 for a 10, J, Q, K or ace.
function countCard(deck, card) {
  if (card.rank >= 2 && card.rank <= 6) deck.count++;
  else if (card.rank === 1 || card.rank >= 10) deck.count--;
}

// Between two hands: shuffle again once half of the deck is played.
function shuffleIfNeeded(deck) {
  if (deck.left >= 26) return false;
  deck.left = 52;
  deck.count = 0;
  return true;
}

// The count per deck left, rounded and kept between -5 and +5.
function countPerDeck(deck) {
  return Math.max(-5, Math.min(5, Math.floor(deck.count * 52 / deck.left + 0.5)));
}

function isBlackjack(hand) {
  return hand.length === 2 && score(hand).total === 21;
}

// A blackjack ends the hand before you play, and yours pays 1.5. Without one: null.
function blackjackResult(player, dealer, bet) {
  const mine = isBlackjack(player), theirs = isBlackjack(dealer);
  if (!mine && !theirs) return null;
  return mine && theirs ? 0 : mine ? 1.5 * bet : -bet;
}

// How many cards of each value, from ace to 10, the player has not seen
function cardsLeft(deck, hiddenCard) {
  const left = Array(10).fill(0);
  for (const { rank } of deck.cards.slice(0, deck.left)) left[Math.min(rank, 10) - 1]++;
  if (hiddenCard) left[Math.min(hiddenCard.rank, 10) - 1]++;
  return left;
}

// Is each card value more or less common than in a full deck? 0 means the same.
function compareWithFull(left) {
  const number = left.reduce((sum, n) => sum + n, 0);
  return left.map((n, i) => 10 * (n / number - (i === 9 ? 16 : 4) / 52));
}

// One layer of a neural network: each result adds up the inputs, each with its own weight
function layer(inputs, table, constants) {
  const outputs = [...constants];
  inputs.forEach((input, i) => {
    if (input) for (let j = 0; j < outputs.length; j++) outputs[j] += input * table[i][j];
  });
  return outputs;
}

// The agent that sees every card, the same as in deep.py: the value of stand, hit and double.
// It is the mean of a few networks. deckNow comes from compareWithFull.
function think({ networks }, total, dealerCard, ace, deckNow) {
  const inputs = [...Array(28).fill(0), ...deckNow], positive = n => Math.max(n, 0);
  inputs[total - 4] = inputs[16 + dealerCard] = 1;
  inputs[27] = ace;
  const answers = networks.map(([table1, constants1, table2, constants2, table3, constants3]) => {
    const first = layer(inputs, table1, constants1).map(positive);
    const second = layer(first, table2, constants2).map(positive);
    return layer(second, table3, constants3);
  });
  return [STAND, HIT, DOUBLE].map(move => answers.reduce((sum, values) => sum + values[move], 0) / answers.length);
}

// Why does this agent prefer one move to another? Ask it again as if one card value were as
// common as in a full deck. The value that changes its answer the most is the main reason.
function mainReason(agent, total, dealerCard, ace, deckNow, move, other) {
  const gap = cards => {
    const values = think(agent, total, dealerCard, ace, cards);
    return values[move] - values[other];
  };
  const without = deckNow.map((_, i) => gap(deckNow.map((n, j) => (j === i ? 0 : n))));
  return without.indexOf(Math.min(...without)) + 1;
}

// How much to bet. Each goal is a reward for going from some points to other points,
// the same as in betting.py.
const GOALS = {
  'Win the most points': (before, after) => after - before,
  'Make points grow': (before, after) => Math.log(after / before),
  'Be careful': (before, after) => 1 - before / after
};

// The average reward of a bet, over all the hands seen at this count
function betValue(goal, bet, points, seen, results) {
  const hands = seen.reduce((sum, times) => sum + times, 0);
  return seen.reduce((sum, times, i) =>
    sum + times / hands * GOALS[goal](points, Math.max(points + bet * results[i], 0.5)), 0);
}

// The best bet for a goal. For more than 1, keep something even after a lost double.
function bestBet(goal, points, perDeck, { bets, seen, results }) {
  const whole = Math.min(Math.floor(points), 20000);
  let best = 1, highest = -Infinity;
  for (const bet of bets) {
    if (bet > 1 && whole <= 2 * bet) continue;
    const value = betValue(goal, bet, whole, seen[perDeck + 5], results);
    if (value > highest) [best, highest] = [bet, value];
  }
  return best;
}

if (typeof module !== "undefined") {
  module.exports = {
    STAND, HIT, DOUBLE, draw, score, allowedMoves, dealerDraws, result, situation, bestMove,
    newDeck, drawFrom, countCard, shuffleIfNeeded, countPerDeck, blackjackResult,
    cardsLeft, compareWithFull, think, mainReason, GOALS, betValue, bestBet
  };
}
