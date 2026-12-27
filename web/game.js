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

if (typeof module !== "undefined") {
  module.exports = {
    STAND, HIT, DOUBLE, draw, score, allowedMoves, dealerDraws, result, situation, bestMove,
    newDeck, drawFrom, countCard, shuffleIfNeeded, countPerDeck, blackjackResult
  };
}
