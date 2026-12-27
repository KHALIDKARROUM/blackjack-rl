// Checks that the page plays by the same rules as the Python games. Run: node web/test_game.js
const assert = require('assert');
const {
  STAND, HIT, DOUBLE, draw, score, allowedMoves, dealerDraws, result, situation, bestMove,
  newDeck, drawFrom, countCard, shuffleIfNeeded, countPerDeck, blackjackResult,
  cardsLeft, compareWithFull, think, mainReason, GOALS, bestBet
} = require('./game.js');
const AGENT = require('./agent.js');
const COUNTING_AGENT = require('./counting_agent.js');
const BETTING = require('./bets.js');
const EVERY_CARD = require('./deep.js');
const hand = (...ranks) => ranks.map(rank => ({ rank, suit: 0 }));

// Scores
assert.deepStrictEqual(score(hand(10, 7)), { total: 17, ace: false });
assert.deepStrictEqual(score(hand(1, 6)), { total: 17, ace: true });
assert.deepStrictEqual(score(hand(1, 6, 13)), { total: 17, ace: false });
assert.deepStrictEqual(score(hand(1, 1)), { total: 12, ace: true });
assert.deepStrictEqual(score(hand(1, 12)), { total: 21, ace: true });

// Moves, dealer and results
assert.deepStrictEqual(allowedMoves(hand(5, 6)), [STAND, HIT, DOUBLE]);
assert.deepStrictEqual(allowedMoves(hand(2, 2, 2)), [STAND, HIT]);
assert.strictEqual(dealerDraws(hand(10, 6)), true);
assert.strictEqual(dealerDraws(hand(1, 6)), false);  // stops on 17 with an ace
assert.strictEqual(result(hand(10, 6, 10), hand(10, 6), 1), -1);  // bust
assert.strictEqual(result(hand(10, 8), hand(10, 7), 1), 1);
assert.strictEqual(result(hand(10, 8), hand(10, 8), 2), 0);
assert.strictEqual(result(hand(5, 6, 2), hand(10, 7), 2), -2);
assert.strictEqual(situation(hand(1, 6), hand(13, 5)), '17,10,1');

// The real deck: 52 different cards, and a count that ends at 0
const full = newDeck(), seen = new Set();
while (full.left) {
  const card = drawFrom(full);
  countCard(full, card);
  seen.add(card);
}
assert.strictEqual(seen.size, 52);
assert.strictEqual(full.count, 0);
assert.strictEqual(shuffleIfNeeded({ left: 26 }), false);
assert.strictEqual(shuffleIfNeeded(full), true);
assert.strictEqual(full.left, 52);
assert.strictEqual(countPerDeck({ left: 26, count: 1 }), 2);
assert.strictEqual(countPerDeck({ left: 26, count: -1 }), -2);
assert.strictEqual(countPerDeck({ left: 40, count: 8 }), 5);

// Blackjacks
assert.strictEqual(blackjackResult(hand(1, 13), hand(10, 9), 8), 12);
assert.strictEqual(blackjackResult(hand(1, 13), hand(1, 10), 8), 0);
assert.strictEqual(blackjackResult(hand(10, 9), hand(1, 10), 8), -8);
assert.strictEqual(blackjackResult(hand(10, 9), hand(10, 9), 8), null);

// The cards you have not seen: those of the deck, and the dealer's hidden card
const fewCards = { cards: hand(1, 5, 13, 10, 2, 2), left: 4 };
assert.deepStrictEqual(cardsLeft(fewCards, hand(11)[0]), [1, 0, 0, 0, 1, 0, 0, 0, 0, 3]);
assert(compareWithFull(cardsLeft(newDeck())).every(difference => Math.abs(difference) < 1e-9));

// The agent that sees every card gives the same values as in Python
for (const [total, card, ace, left, values] of EVERY_CARD.examples) {
  const mine = think(EVERY_CARD, total, card, ace, compareWithFull(left));
  assert(mine.every((value, move) => Math.abs(value - values[move]) < 1e-4));
}
// 16 against a 10, when all the 5s are gone: the page must find that they are the reason to stand
const noFives = compareWithFull([4, 4, 4, 4, 0, 3, 4, 4, 4, 11]);
assert.strictEqual(bestMove(think(EVERY_CARD, 16, 10, 0, noFives), [STAND, HIT]), STAND);
assert.strictEqual(mainReason(EVERY_CARD, 16, 10, 0, noFives, STAND, HIT), 5);

// The page finds the same bets as betting.py, and always keeps enough points for a double
for (const goal of Object.keys(GOALS)) {
  for (let perDeck = -5; perDeck <= 5; perDeck++) {
    assert.strictEqual(bestBet(goal, BETTING.start, perDeck, BETTING), BETTING.example[goal][perDeck + 5]);
    for (const points of [1, 2, 5, 17, 129]) {
      const bet = bestBet(goal, points, perDeck, BETTING);
      assert(bet === 1 || 2 * bet < points);
    }
  }
}

// Every situation has numbers for the agents and the answer key
assert.strictEqual(Object.keys(AGENT.states).length, 280);
assert.strictEqual(Object.keys(COUNTING_AGENT.states).length, 280);
assert(Object.values(COUNTING_AGENT.states).every(counts => counts.length === 11));

// Play a strategy many times: the average must match its score from Python
function check(name, hands, playHand, expected) {
  let sum = 0, squares = 0;
  for (let i = 0; i < hands; i++) {
    const reward = playHand();
    sum += reward;
    squares += reward * reward;
  }
  const average = sum / hands, error = Math.sqrt(squares / hands - average ** 2) / Math.sqrt(hands);
  console.log(`${name}: ${average.toFixed(4)} over ${hands.toLocaleString('en-US')} hands, in Python ${expected}`);
  assert(Math.abs(average - expected) < 4 * error, 'the page and Python do not play the same game');
}

function simpleHand() {
  const player = [draw(), draw()], dealer = [draw(), draw()];
  let bet = 1, move = HIT;
  while (move === HIT && score(player).total < 21) {
    move = bestMove(AGENT.states[situation(player, dealer)].agent, allowedMoves(player));
    if (move === DOUBLE) bet = 2;
    if (move !== STAND) player.push(draw());
  }
  if (score(player).total <= 21) while (dealerDraws(dealer)) dealer.push(draw());
  return result(player, dealer, bet);
}

const deck = newDeck();
const withTheCount = (player, dealer) =>
  COUNTING_AGENT.states[situation(player, dealer)][countPerDeck(deck) + 5];
const withEveryCard = (player, dealer) =>
  think(EVERY_CARD, ...situation(player, dealer).split(',').map(Number), compareWithFull(cardsLeft(deck, dealer[1])));

function countingHand(bigBet, valuesOf) {
  const show = card => (countCard(deck, card), card);
  shuffleIfNeeded(deck);
  let bet = COUNTING_AGENT.byCount[countPerDeck(deck) + 5] > 0 ? bigBet : 1, move = HIT;
  const player = [show(drawFrom(deck)), show(drawFrom(deck))], dealer = [show(drawFrom(deck)), drawFrom(deck)];
  const early = blackjackResult(player, dealer, bet);
  while (early === null && move === HIT && score(player).total < 21) {
    move = bestMove(valuesOf(player, dealer), allowedMoves(player));
    if (move === DOUBLE) bet *= 2;
    if (move !== STAND) player.push(show(drawFrom(deck)));
  }
  show(dealer[1]);
  if (early !== null) return early;
  if (score(player).total <= 21) while (dealerDraws(dealer)) dealer.push(show(drawFrom(deck)));
  return result(player, dealer, bet);
}

check('Simple game', 3_000_000, simpleHand, AGENT.score);
check('Counting game, always betting 1', 3_000_000, () => countingHand(1, withTheCount), COUNTING_AGENT.score);
check('Counting game, betting 1 or 8', 3_000_000, () => countingHand(8, withTheCount), COUNTING_AGENT.betScore);
check('Seeing every card, always betting 1', 200_000, () => countingHand(1, withEveryCard), EVERY_CARD.score);

// The page only runs its own files: no code inside the HTML, and nothing from other sites
const page = require('fs').readFileSync(require('path').join(__dirname, 'index.html'), 'utf8');
assert(/Content-Security-Policy" content="default-src 'none'; script-src 'self';/.test(page));
assert(!/<script(?![^>]*\bsrc="[\w.]+")/.test(page), 'there is code inside index.html');
assert(!/\son\w+=/.test(page), 'there is an event handler inside index.html');
assert(!/(src|href)="(https?:)?\/\//.test(page), 'the page loads something from another site');

console.log('All page checks passed');
