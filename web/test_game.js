// Checks that the page plays by the same rules as blackjack.py. Run: node web/test_game.js
const assert = require('assert');
const { STAND, HIT, DOUBLE, draw, score, allowedMoves, dealerDraws, result, situation, bestMove } = require('./game.js');
const AGENT = require('./agent.js');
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

// Every situation has numbers for the agent and the answer key
assert.strictEqual(Object.keys(AGENT.states).length, 280);

// Play the agent's strategy: the average must match its exact score from Python
const hands = 3_000_000;
let sum = 0, squares = 0;
for (let i = 0; i < hands; i++) {
  const player = [draw(), draw()], dealer = [draw(), draw()];
  let bet = 1, move = HIT;
  while (move === HIT && score(player).total < 21) {
    move = bestMove(AGENT.states[situation(player, dealer)].agent, allowedMoves(player));
    if (move === DOUBLE) bet = 2;
    if (move !== STAND) player.push(draw());
  }
  if (score(player).total <= 21) while (dealerDraws(dealer)) dealer.push(draw());
  const reward = result(player, dealer, bet);
  sum += reward;
  squares += reward * reward;
}
const average = sum / hands, error = Math.sqrt(squares / hands - average ** 2) / Math.sqrt(hands);
console.log(`Agent's strategy: ${average.toFixed(4)} over ${hands.toLocaleString('en-US')} hands, exact ${AGENT.score}`);
assert(Math.abs(average - AGENT.score) < 4 * error, 'the page and blackjack.py do not play the same game');
console.log('All page checks passed');
