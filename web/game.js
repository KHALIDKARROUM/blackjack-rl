// The rules of the game, the same as in blackjack.py. No drawing code here.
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

if (typeof module !== "undefined") {
  module.exports = { STAND, HIT, DOUBLE, draw, score, allowedMoves, dealerDraws, result, situation, bestMove };
}
