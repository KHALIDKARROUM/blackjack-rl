// What you see and click on the page. The rules of the games are in game.js.
{
const $ = id => document.getElementById(id);
const NAMES = ['stand', 'hit', 'double'], LETTERS = ['S', 'H', 'D'];
const COLORS = ['var(--stand)', 'var(--hit)', 'var(--double)'], INKS = ['#fff', '#fff', 'var(--on-gold)'];
const CLOSE = 0.005;  // below this, two moves are worth almost the same
const SURE = 0.02;  // from this gap on, the page says that the two agents disagree
const SUITS = ['\u2660', '\u2665', '\u2663', '\u2666'], RANKS = ['', 'A', 2, 3, 4, 5, 6, 7, 8, 9, 10, 'J', 'Q', 'K'];
const SPOTS = {  // where the symbols sit on each card
  1: [[50, 70]], 2: [[50, 34], [50, 106]], 3: [[50, 34], [50, 70], [50, 106]],
  4: [[32, 34], [68, 34], [32, 106], [68, 106]]
};
SPOTS[5] = [...SPOTS[4], [50, 70]];
SPOTS[6] = [...SPOTS[4], [32, 70], [68, 70]];
SPOTS[7] = [...SPOTS[6], [50, 52]];
SPOTS[8] = [...SPOTS[7], [50, 88]];
SPOTS[9] = [...SPOTS[4], [32, 58], [68, 58], [32, 82], [68, 82], [50, 70]];
SPOTS[10] = [...SPOTS[9].slice(0, 8), [50, 46], [50, 94]];

const TEXTS = {
  simple: {
    intro: 'Play against the dealer. After each move, see what the trained agent would have done.',
    rules: 'Dealer must stand on 17',
    'rules-small': 'A win pays 1, or 2 after a double',
    'sign-bets': 'Bet 1',
    'sign-deck': 'Endless deck',
    'show-name': "Show the agent's view before I move",
    'first-name': 'Agent',
    'second-name': 'True',
    'lost-name': 'points lost to mistakes',
    'same-name': 'moves like the agent',
    reset: 'Start over from zero',
    'end-note': '"Points lost to mistakes" counts only your decisions, so it stays at zero if you always choose the best move, even when you lose.'
  },
  count: {
    intro: 'One real deck and 1,000 points. Keep the count, choose your bets, and try not to go broke.',
    rules: 'Blackjack pays 3 to 2',
    'rules-small': 'Dealer must stand on 17',
    'sign-bets': 'Bets 1 to 64',
    'sign-deck': 'One deck, shuffled at the half',
    'show-name': "Show the count and the agents' view",
    'first-name': 'Count',
    'second-name': 'All cards',
    'lost-name': 'points lost to wrong moves',
    'same-name': 'correct counts',
    reset: 'Start over with 1,000 points',
    'end-note': '"Points lost to wrong moves" is for the bet you made. A move is wrong only when both agents say so: the one that knows the count, like you, and the one that sees every card. Your bets are not in it, because the right bet depends on your goal. These agents learned by playing, so they are not perfect.'
  }
};

let mode = 'simple', turn = 0;  // turn changes with the game, to stop the dealer of the other one
let player = [], dealer = [], stake = 1, bet = 1, phase, choices = [], last = null, shown = { player: 0, dealer: 0 };
let deck, hiddenCard = null, guess = 0, helped = false;  // only for the counting game
const GROW = 'Make points grow';  // the goal used to judge a bet
const newStats = points => ({ hands: 0, points, lost: 0, moves: 0, same: 0, counts: 0, right: 0 });
const allStats = {}, tables = {}, found = new Set();
let stats;

// Remember the scores and the table in this browser. Each change is saved at once: leaving in
// the middle of a hand must not cancel it, or give a new deck. If the browser refuses, the game
// still works and just forgets them.
const SAVED = 'blackjack-trainer';
function save() {
  const table = tables[mode] = mode === 'count' ? { deck, guess, helped } : {};
  if (phase === 'play' || phase === 'dealer') Object.assign(table, { phase, player, dealer, hiddenCard, stake, bet, choices });
  try {
    localStorage.setItem(SAVED, JSON.stringify({ ...allStats, tables, found: [...found] }));
  } catch { /* nothing to do */ }
}
function load() {
  try {
    const saved = JSON.parse(localStorage.getItem(SAVED)) || {};
    for (const name of ['simple', 'count']) {
      const old = saved[name];
      if (!old) continue;
      const scores = Object.keys(newStats(0)).map(key => [key, old[key]]);
      if (scores.every(([, value]) => Number.isFinite(value) && Math.abs(value) < 1e9)) allStats[name] = Object.fromEntries(scores);
    }
    for (const key of saved.found || []) if (Object.hasOwn(AGENT.states, key)) found.add(key);
    for (const name of ['simple', 'count']) if (isTable(saved.tables?.[name], name)) tables[name] = saved.tables[name];
  } catch { /* start with new scores */ }
}

// A saved table that is damaged, or from another version of the page, must not break the game
const whole = (n, from, to) => Number.isInteger(n) && n >= from && n <= to;
const isCard = card => whole(card.rank, 1, 13) && whole(card.suit, 0, 3);
const areValues = list => list.length === 3 && list.every(Number.isFinite);
function isTable(table, name) {
  if (!table) return false;
  const { deck, guess, helped, phase, player, dealer, hiddenCard, stake, bet, choices } = table;
  if (name === 'count') {
    const different = new Set(deck.cards.filter(isCard).map(card => `${card.rank},${card.suit}`));
    if (deck.cards.length !== 52 || different.size !== 52 || !whole(deck.left, 1, 52)) return false;
    if (!whole(deck.count, -20, 20) || !Number.isInteger(guess) || typeof helped !== 'boolean') return false;
  }
  if (phase === undefined) return true;  // between two hands
  const [first, ...rest] = choices, moves = name === 'count' ? rest : choices;
  return ['play', 'dealer'].includes(phase) && player.length > 1 && dealer.length > 1
    && [...player, ...dealer].every(isCard) && Object.hasOwn(AGENT.states, situation(player, dealer))
    && (name === 'count' && phase === 'play' ? isCard(hiddenCard) : hiddenCard === null)
    && (name === 'count' ? BETTING.bets : [1]).includes(stake) && [stake, 2 * stake].includes(bet)
    && (name === 'simple' || isBetChoice(first)) && moves.every(isMoveChoice);
}
function isBetChoice({ count, perDeck, points, bets, worth, amount, check, risky, cost }) {
  return [count, points, worth].every(Number.isFinite) && whole(perDeck, -5, 5) && BETTING.bets.includes(amount)
    && Object.keys(GOALS).every(goal => BETTING.bets.includes(bets[goal]))
    && typeof check === 'string' && typeof risky === 'boolean' && cost === 0;
}
function isMoveChoice({ key, moves, agent, second, why, agentMove, secondMove, move, stake, cost }) {
  return Object.hasOwn(AGENT.states, key) && areValues(agent) && areValues(second) && typeof why === 'string'
    && [...moves, agentMove, secondMove, move].every(m => whole(m, STAND, DOUBLE))
    && BETTING.bets.includes(stake) && Number.isFinite(cost);
}
const pause = ms => new Promise(done => setTimeout(done, matchMedia('(prefers-reduced-motion: reduce)').matches ? ms / 3 : ms));
const signed = (n, digits = 2) => (n < 0 ? '\u2212' : n > 0 ? '+' : '') + Math.abs(n).toFixed(digits);
// The count per deck stops at -5 and +5, so these two mean "or less" and "or more"
const perDeckText = n => (n === 5 ? 'at least ' : n === -5 ? 'at most ' : '') + signed(n, 0);
const cardName = value => (value === 1 ? 'an ace' : value === 8 ? 'an 8' : 'a ' + value);
const number = n => n.toLocaleString('en-US', { maximumFractionDigits: 1 });
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

// A jack, queen or king: half a figure, repeated upside down
function court(rank, suit, ink) {
  const [coat, sleeve] = ink === '#c4122f' ? ['#c4122f', '#1f3f7a'] : ['#1f3f7a', '#c4122f'];
  const line = `stroke="#1c1417" stroke-width=".9" stroke-linejoin="round"`, gold = `fill="#e8b93f" ${line}`;
  const hat = {
    11: `<path d="M36 33Q37 23 50 23T64 33Z" fill="${sleeve}" ${line}/><path d="M36 33H64" stroke="#e8b93f" stroke-width="3"/><path d="M61 27Q70 20 71 29Q66 29 61 31Z" ${gold}/>`,
    12: `<path d="M38 33L36 25L42 28L46 22L50 27L54 22L58 28L64 25L62 33Z" ${gold}/><g fill="#fff" ${line}><circle cx="36" cy="24" r="1.8"/><circle cx="46" cy="21.5" r="1.8"/><circle cx="54" cy="21.5" r="1.8"/><circle cx="64" cy="24" r="1.8"/></g>`,
    13: `<path d="M37 33L34 22L43 28L50 20L57 28L66 22L63 33Z" ${gold}/><path d="M38 31H62" stroke="${coat}" stroke-width="2"/>`
  }[rank];
  const hair = rank === 13 ? `<path d="M40 38Q39 58 50 60Q61 58 60 38Q58 50 50 50T40 38Z" fill="#d9d2c3" ${line}/>` : '';
  const held = rank === 12 ? `<path d="M71 70Q69 58 71 48" stroke="#16774a" stroke-width="1.8" fill="none"/><circle cx="71" cy="45" r="4.2" fill="${coat}" ${line}/><circle cx="71" cy="45" r="1.4" fill="#e8b93f"/>`
    : `<path d="M71 70V34" stroke="#1c1417" stroke-width="3"/><path d="M71 70V34" stroke="#e8e4da" stroke-width="1.4"/><path d="M66 60H76" stroke="#e8b93f" stroke-width="3"/>`;
  const half = `<path d="M23 70V60Q34 50 44 50H56Q66 50 77 60V70Z" fill="${coat}" ${line}/><path d="M50 50H56Q66 50 77 60V70H50Z" fill="${sleeve}"/><path d="M41 50L50 64L59 50Z" ${gold}/><path d="M29 57V70M35 53V70M65 53V70" stroke="#e8b93f" stroke-width="1.6"/>`
    + `<path d="M37 34Q34 50 40 53H60Q66 50 63 34Z" fill="${rank === 13 ? '#b9b1a0' : rank === 12 ? '#e8b93f' : '#8a5a2b'}" ${line}/><path d="M41 32H59V42Q58 51 50 52Q42 51 41 42Z" fill="#fff" ${line}/>`
    + `<path d="M44 39H47M53 39H56M50 40V44M47.5 47.5H52.5" stroke="#1c1417" stroke-width="1.1" fill="none"/>${hair}${hat}${held}<text x="30" y="35" font-size="15">${suit}</text>`;
  return `<g><rect x="23" y="20" width="54" height="100" fill="#fffdf6"/><g>${half}</g><g transform="rotate(180 50 70)">${half}</g><path d="M23 70H77" stroke="#1c1417" stroke-width=".9"/><rect x="23" y="20" width="54" height="100" fill="none" stroke="${ink}" stroke-width="1.4"/></g>`;
}

// The back of a card, for the dealer's hidden card and the deck. Each one needs its own id.
function backSvg(id, css = '') {
  return `<svg viewBox="0 0 100 140"${css} role="img" aria-label="Hidden card"><defs><pattern id="${id}" width="11" height="11" patternUnits="userSpaceOnUse" patternTransform="rotate(45 50 70)"><path d="M0 0H11M0 0V11" stroke="#e8c878" stroke-width="1.3" opacity=".6"/><circle cx="5.5" cy="5.5" r="1.3" fill="#e8c878" opacity=".75"/></pattern></defs>`
    + `<rect x=".5" y=".5" width="99" height="139" rx="9" fill="#fffdf6" stroke="#c9b98f"/><rect x="6" y="6" width="88" height="128" rx="5" fill="#8d1b33"/><rect x="6" y="6" width="88" height="128" rx="5" fill="url(#${id})"/><rect x="9.5" y="9.5" width="81" height="121" rx="3" fill="none" stroke="#e8c878" stroke-width="1.2"/>`
    + `<path d="M50 38 74 70 50 102 26 70Z" fill="#8d1b33" stroke="#e8c878" stroke-width="1.5"/><text x="50" y="70" dy=".35em" font-size="30" fill="#e8c878" text-anchor="middle" font-family="Georgia, serif">${SUITS[0]}</text></svg>`;
}

// A chip takes its colors from its class in style.css
function chipSvg(value) {
  return `<svg viewBox="0 0 64 64" aria-hidden="true"><circle cx="32" cy="32" r="32" fill="var(--c)"/><circle cx="32" cy="32" r="27" fill="none" stroke="var(--s)" stroke-width="10" stroke-dasharray="11 17.27"/><circle cx="32" cy="32" r="31.5" fill="none" stroke="#000" stroke-opacity=".25"/>`
    + `<circle cx="32" cy="32" r="21.5" fill="var(--c)" stroke="#d9b055" stroke-width="1.6"/><text x="32" y="32" dy=".35em" font-size="${value < 10 ? 27 : 23}">${value}</text></svg>`;
}

function cardSvg(card, css) {
  if (!card) return backSvg('back', css);
  const suit = SUITS[card.suit], rank = RANKS[card.rank], ink = card.suit % 2 ? '#c4122f' : '#1c1417';
  const corner = `<text x="11.5" y="20" font-size="${rank === 10 ? 16 : 19}" font-weight="700">${rank}</text><text x="11.5" y="35" font-size="15">${suit}</text>`;
  const middle = card.rank > 10 ? court(card.rank, suit, ink)
    : SPOTS[card.rank].map(([x, y]) => `<text x="${x}" y="${y}" dy=".35em" font-size="${card.rank === 1 ? 62 : 24}"${y > 70 ? ` transform="rotate(180 ${x} ${y})"` : ''}>${suit}</text>`).join('');
  return `<svg viewBox="0 0 100 140"${css} role="img" aria-label="${rank}${suit}"><rect x=".5" y=".5" width="99" height="139" rx="9" fill="#fffdf6" stroke="#b7ad98"/><g fill="${ink}" text-anchor="middle" font-family="Georgia, serif">${corner}<g transform="rotate(180 50 70)">${corner}</g>${middle}</g></svg>`;
}

function showCards(who, cards) {
  const box = $(who + '-cards'), before = shown[who];
  box.style.setProperty('--lap', cards.length < 3 ? '-8px' : cards.length < 6 ? '46px' : '64px');
  if (cards.length < 3) box.style.paddingLeft = '0'; else box.style.paddingLeft = '';
  box.innerHTML = cards.map((card, i) => {
    if (i < before) return cardSvg(card, '');
    if (who === 'dealer' && i === 1 && card) return cardSvg(card, ' class="flip"');
    // The first four cards come one after the other, like at a real table
    const wait = i < 2 && before === 0 ? (2 * i + (who === 'dealer')) * 110 : 0;
    return cardSvg(card, ` class="new" style="animation-delay:${wait}ms"`);
  }).join('');
  shown[who] = cards.length;
}

// The box for the played cards, seen from the side
function playedBox(played) {
  const edges = Array.from({ length: Math.round(played / 2) }, (_, i) => `<path d="M${18 + i * 2.5} 25V57"/>`).join('');
  return `<svg viewBox="0 0 106 74"><rect x="4" y="12" width="98" height="56" rx="8" fill="#5b0f1b"/><rect x="4" y="12" width="98" height="8" rx="4" fill="#8d1f30"/><rect x="12" y="24" width="82" height="35" rx="3" fill="#0b0706"/><g stroke="#f5ecd8" stroke-width="1.8">${edges}</g><path d="M14 27H92" stroke="#fff" stroke-opacity=".35" stroke-width="2"/></svg>`;
}

// The deck, the played cards, and the chips in the betting circle
let outcome = null, spotNow = '';
function renderTable() {
  const left = mode === 'count' ? deck.left : 52;
  $('pile').style.setProperty('--cards', left);
  $('discard').innerHTML = playedBox(52 - left);
  const chip = (value, i, css = '', x = 0) => `<i class="chip c${value} ${css}" style="--i:${i};--x:${x}">${chipSvg(value)}</i>`;
  const bets = player.length ? Array(bet / stake).fill(stake) : [];
  let html = bets.map((value, i) => chip(value, i, outcome < 0 ? 'lost' : '')).join('');
  for (let rest = Math.floor(outcome || 0), i = 0; rest >= 1; i++) {
    const value = [64, 32, 16, 8, 4, 2, 1].find(v => v <= rest);
    html += chip(value, i, 'won', 1);
    rest -= value;
  }
  if (html !== spotNow) $('spot').innerHTML = spotNow = html;
  $('spot').classList.toggle('win', outcome > 0);
}

function totalText(hand) {
  const { total, ace } = score(hand);
  return total > 21 ? `${total}, bust` : ace ? `${total} (ace counts as 11)` : `${total}`;
}

// In the counting game, every card you can see changes the count
function take(faceUp = true) {
  if (mode === 'simple') return draw();
  const card = drawFrom(deck);
  if (faceUp) countCard(deck, card);
  else hiddenCard = card;
  return card;
}

function countHiddenCard() {
  if (hiddenCard) countCard(deck, hiddenCard);
  hiddenCard = null;
}

// What the agent says about a situation, and the second opinion: the answer key in the simple
// game, the agent that sees every card in the other one. In points for this bet.
function look(key, moves) {
  let agent, second, why = '';
  if (mode === 'simple') ({ agent, exact: second } = AGENT.states[key]);
  else {
    const [total, card, ace] = key.split(',').map(Number);
    const left = cardsLeft(deck, hiddenCard), deckNow = compareWithFull(left);
    agent = COUNTING_AGENT.states[key][countPerDeck(deck) + 5].map(value => value * stake);
    second = think(EVERY_CARD, total, card, ace, deckNow).map(value => value * stake);
    const mine = bestMove(second, moves), other = bestMove(agent, moves);
    if (second[mine] - second[other] >= SURE * stake) {
      why = because(mainReason(EVERY_CARD, total, card, ace, deckNow, mine, other), left);
    }
  }
  return { key, moves, agent, second, why, agentMove: bestMove(agent, moves), secondMove: bestMove(second, moves) };
}

// Where the two agents disagree: the card that explains it, in words
function because(value, left) {
  const seen = left[value - 1], number = left.reduce((sum, n) => sum + n, 0), name = value === 1 ? 'ace' : value;
  if (!seen) return `because no ${name} is left`;
  const common = compareWithFull(left)[value - 1] > 0;
  return `because ${common ? 'many' : 'few'} ${name}s are left (${seen} of the ${number} cards you have not seen)`;
}

// What a move costs on average. In the counting game, it is wrong only if both agents say so.
function costOf(move, { agent, second, agentMove, secondMove }) {
  const cost = second[secondMove] - second[move];
  return mode === 'simple' ? cost : Math.min(cost, agent[agentMove] - agent[move]);
}

// The moves you can choose. A double needs enough points for twice the bet.
function movesNow() {
  const moves = allowedMoves(player);
  return mode === 'count' && 2 * stake > stats.points ? moves.filter(move => move !== DOUBLE) : moves;
}

// Before a hand of the counting game: what the count is worth, and the bet of each agent
function lookAtBet() {
  const perDeck = countPerDeck(deck), { points } = stats, bets = {};
  for (const goal of Object.keys(GOALS)) bets[goal] = bestBet(goal, points, perDeck, BETTING);
  return { count: deck.count, perDeck, points, bets, worth: COUNTING_AGENT.byCount[perDeck + 5] };
}

// How fast points grow with a bet, on average for one hand
function growth(bet, { points, perDeck }) {
  return betValue(GROW, bet, Math.floor(points), BETTING.seen[perDeck + 5], BETTING.results);
}

function render() {
  const hidden = phase === 'play', empty = !player.length, betting = phase === 'bet';
  showCards('dealer', hidden ? [dealer[0], null] : dealer);
  showCards('player', player);
  $('dealer-total').textContent = empty ? 'Dealer' : 'Dealer: ' + (hidden ? `${score([dealer[0]]).total} and a hidden card` : totalText(dealer));
  $('player-total').textContent = empty ? 'You' : 'You: ' + totalText(player)
    + (mode === 'count' ? `, bet ${bet}` : bet === 2 ? ', bet doubled' : '');
  const moves = phase === 'play' ? movesNow() : [], over = phase === 'done' || phase === 'broke';
  NAMES.forEach((name, move) => { $(name).hidden = over; $(name).disabled = !moves.includes(move); });
  $('next').hidden = !over;
  $('next').innerHTML = (phase === 'broke' ? 'Start again' : 'Next hand') + '<kbd>N</kbd>';
  $('moves').hidden = betting;
  $('chips').hidden = !betting;
  $('points').textContent = mode === 'simple' ? signed(stats.points, 0) : number(stats.points);
  $('hands').textContent = plural(stats.hands, 'hand');
  $('lost').textContent = stats.lost.toFixed(2);
  $('same').textContent = mode === 'simple' ? `${stats.same}/${stats.moves}` : `${stats.right}/${stats.counts}`;
  renderTable();
  renderCount();
  renderAgent();
  keepPlace();
  save();
}

// The buttons change during a hand. Someone who uses the Tab key must not lose their place.
let atControls = false;
function keepPlace() {
  const now = document.activeElement;
  if (!atControls || ($('controls').contains(now) && now.matches(':enabled') && now.offsetParent)) return;
  const chips = [...$('chips').children].filter(chip => !chip.disabled);
  const next = phase === 'bet' ? chips.find(chip => Number(chip.dataset.bet) === stake) || chips[0]
    : phase === 'play' ? $('stand') : $('next').hidden ? null : $('next');
  if (next) next.focus({ preventScroll: true });
}

function renderCount() {
  const help = $('show').checked;
  $('seen').hidden = !help || mode === 'simple';
  if (mode === 'simple') return;
  if (help) guess = deck.count;
  $('count-name').textContent = help ? 'Count' : 'My count';
  $('less').hidden = $('more').hidden = help;
  $('guess').textContent = signed(guess, 0);
  $('left').textContent = `${deck.left} cards left`;
  renderBets(help);

  // Without help, only show the count of the bet you have already placed
  const here = help ? countPerDeck(deck) : phase !== 'bet' && choices.length ? choices[0].perDeck : null;
  const highest = Math.max(...COUNTING_AGENT.byCount.map(Math.abs));
  $('bars').innerHTML = COUNTING_AGENT.byCount.map((worth, i) => column(worth, highest, signed(i - 5, 0), '', i - 5 === here)).join('');

  const left = cardsLeft(deck, hiddenCard), changes = compareWithFull(left);
  const biggest = Math.max(0.5, ...changes.map(Math.abs));  // so that small differences look small
  $('seen-bars').innerHTML = changes.map((change, i) => column(change, biggest, i ? i + 1 : 'A', left[i])).join('');
}

// One column of a small chart: a bar above or below the line, with one or two texts under it
function column(value, highest, name, text = '', here = false) {
  const bar = value ? `<i style="height:${Math.min(1, Math.abs(value) / highest) * 100}%"></i>` : '';
  return `<span${here ? ' class="here"' : ''}><div class="up">${value > 0 ? bar : ''}</div><div>${value > 0 ? '' : bar}</div>`
    + `<b>${name}</b><small>${text}</small></span>`;
}

// The bets of the three agents, and what each bet does to your points
function renderBets(help) {
  const view = help && phase === 'bet' ? lookAtBet() : phase !== 'bet' && choices.length ? choices[0] : null;
  for (const chip of $('chips').children) {
    const bet = Number(chip.dataset.bet);
    chip.disabled = bet > stats.points;
    chip.className = `chip c${bet}` + (help && phase === 'bet' && bet === view.bets[GROW] ? ' advice' : '');
  }
  $('bets-text').textContent = 'Three agents learned from the same hands, with three different goals. '
    + (view ? `With ${number(view.points)} points, they bet:` : 'Place your bet to see theirs.');
  $('agents').tBodies[0].innerHTML = Object.keys(GOALS).map(goal =>
    `<tr><td>${goal}</td><td>${view ? view.bets[goal] : '?'}</td><td>${Math.round(BETTING.broke[goal] * 100)}%</td></tr>`).join('');
  $('growth-text').textContent = `"Goes broke" is for players who start with ${number(BETTING.start)} points and play up to ${number(BETTING.played)} hands. `
    + (view ? 'Below, the typical change of your points after 100 hands like this one, for each bet:' : '');
  const changes = view ? BETTING.bets.map(bet => (bet > view.points ? null : Math.exp(100 * growth(bet, view)) - 1)) : [];
  // Very big losses are cut, so that the other bars stay visible
  const highest = Math.min(Math.max(...changes.map(Math.abs)), Math.max(...changes) > 0 ? Math.max(3 * Math.max(...changes), 0.01) : Infinity);
  $('growth').innerHTML = changes.map((change, i) => {
    const text = change === null ? '' : signed(change * 100, Math.abs(change) < 0.001 ? 2 : Math.abs(change) < 0.0995 ? 1 : 0) + '%';
    return column(change, highest, BETTING.bets[i], text, BETTING.bets[i] === view.amount);
  }).join('');
}

function renderAgent() {
  const help = $('show').checked, counting = mode === 'count';
  const now = phase === 'play' ? look(situation(player, dealer), movesNow()) : null;
  const view = help && phase === 'bet' ? lookAtBet() : help && now ? now : last;
  $('verdict').hidden = counting && !view;
  $('values').hidden = $('values-note').hidden = !view || !view.key;
  if (!view) {
    $('verdict-title').textContent = 'Make your first move';
    $('verdict-text').textContent = "Then you'll see how much the agent expects to win or lose with each choice.";
  } else if (!view.key) showBetView(view);
  else showMoveView(view, view === now);

  $('first-moves').hidden = counting && !help;
  if (!counting) renderMap((now || last || look(situation(player, dealer), [STAND, HIT])).key);
  else if (help) renderMap(now ? now.key : '0,0,0');
}

function showBetView(view) {
  const { amount, perDeck, points, bets } = view, was = amount ? 'was' : 'is';
  $('verdict-title').textContent = !amount ? `To make your points grow, bet ${bets[GROW]}`
    : view.risky ? 'A risky bet' : amount === bets[GROW] ? 'The bet that makes points grow'
    : amount < bets[GROW] ? 'A careful bet' : 'A bold bet';
  $('verdict-text').textContent = `The count ${was} ${signed(view.count, 0)}, or ${perDeckText(perDeck)} per deck. `
    + `The next hand ${was} worth ${signed(view.worth, 3)} points for each point you bet.`
    + (!view.risky ? '' : view.worth < 0 ? ' When this is negative, a bigger bet only loses more.'
      : ` With ${number(points)} points, bets of ${amount} would make them shrink in the long run, even if they win on average.`);
}

function showMoveView(view, before) {
  const [total, card, ace] = view.key.split(',').map(Number), counting = mode === 'count';
  const hand = `${total}${ace ? ' with an ace' : ''} against ${cardName(card)}`;
  const agent = counting ? 'The counting agent' : 'The agent', close = CLOSE * (view.stake || 1);
  const best = counting ? view.agentMove : view.secondMove;
  // Does the agent that sees every card agree with your move, against the count?
  const seen = view.why && view.move === view.secondMove;
  let title = `${agent} would ${NAMES[view.agentMove]}`, text;
  if (before) {
    text = `You have ${hand}.` + (counting ? ` The count per deck is ${perDeckText(countPerDeck(deck))}.` : '');
  } else {
    if (view.move === view.agentMove) title = `Same move as ${agent.toLowerCase()}`;
    else if (seen) title = 'Same move as the agent that sees every card';
    const advice = view.move === best ? "that's the best move."
      : seen ? `the usual move is to ${NAMES[best]}.`
      : view.cost < close ? `it's almost as good as the best move, which is to ${NAMES[best]}.`
      : `the best move is to ${NAMES[best]}. Yours costs ${view.cost.toFixed(2)} points on average.`;
    text = `You chose to ${NAMES[view.move]} on ${hand}. `
      + (counting ? 'With this count, ' + advice : advice[0].toUpperCase() + advice.slice(1));
  }
  if (counting) {
    if (view.why) text += ` The agent that sees every card would ${NAMES[view.secondMove]}${seen ? ' too' : ''}, ${view.why}.`;
  } else if (view.second[best] - view.second[view.agentMove] >= CLOSE) text += ` The agent is wrong here: it's better to ${NAMES[best]}.`;
  $('verdict-title').textContent = title;
  $('verdict-text').textContent = text;
  const scale = Math.max(view.stake || stake, ...view.moves.map(m => Math.abs(view.agent[m])));
  $('values').tBodies[0].innerHTML = view.moves.map(m => {
    const v = view.agent[m], width = Math.abs(v) / scale * 50;
    return `<tr${m === view.agentMove ? ' class="pick"' : ''}><td>${NAMES[m][0].toUpperCase() + NAMES[m].slice(1)}</td>`
      + `<td style="width:99%"><div class="bar"><i style="width:${width}%;background:${COLORS[m]};${v < 0 ? 'right' : 'left'}:50%"></i></div></td>`
      + `<td>${signed(v)}</td><td${m === view.secondMove ? ' class="best"' : ''}>${signed(view.second[m])}</td></tr>`;
  }).join('');
  $('values-note').textContent = counting
    ? `Average points for your bet of ${view.stake || stake}. "Count" is a small neural network that knows the count, like you. "All cards" is the mean of ${EVERY_CARD.networks.length} bigger networks that remember every card played.`
    : `Average points per hand. The agent learned its numbers by playing ${AGENT.hands.toLocaleString('en-US')} hands. The true ones come from the card odds.`;
}

function renderMap(here) {
  const counting = mode === 'count', all = $('show').checked;
  const ace = here.split(',')[2], cards = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1];
  $('map-title').textContent = "The agent's first moves" + (counting ? ` when the count per deck is ${perDeckText(countPerDeck(deck))}` : '');
  $('map-text').textContent = `Hands ${ace === '1' ? 'with' : 'without'} an ace that counts as 11. `
    + 'Your total is on the left, the dealer\u2019s card on top.'
    + (all ? '' : ` Squares fill in as you play: ${found.size} of 260 found.`);
  let html = '<span></span>' + cards.map(c => `<span>${c === 1 ? 'A' : c}</span>`).join('');
  for (let total = 20; total >= (ace === '1' ? 12 : 4); total--) {
    html += `<span>${total}</span>` + cards.map(card => {
      const key = `${total},${card},${ace}`, open = all || found.has(key);
      const move = bestMove(counting ? COUNTING_AGENT.states[key][countPerDeck(deck) + 5] : AGENT.states[key].agent, [STAND, HIT, DOUBLE]);
      return `<i class="${key === here ? 'here' : ''}"${open ? ` style="background:${COLORS[move]};color:${INKS[move]}"` : ''}>${open ? LETTERS[move] : ''}</i>`;
    }).join('');
  }
  $('map').innerHTML = html;
}

function say(title, text = '') {
  $('message').innerHTML = '<b></b><span></span>';
  $('message').firstChild.textContent = title;
  $('message').lastChild.textContent = text;
}

// While you play: a short version of the agent's view, next to the cards
function askMove() {
  const before = choices[choices.length - 1];
  let text = '';
  const agent = mode === 'count' ? 'the counting agent' : 'the agent';
  if ($('show').checked) {
    const view = look(situation(player, dealer), movesNow());
    text = `T${agent.slice(1)} would ${NAMES[view.agentMove]}.`
      + (view.why ? ` The agent that sees every card would ${NAMES[view.secondMove]}.` : '');
  } else if (before && !before.key) {
    text = before.check + (before.risky ? ' Your bet is risky.' : '');
  } else if (before) {
    text = before.move === before.agentMove ? `Same move as ${agent}.`
      : before.why && before.move === before.secondMove ? 'Same move as the agent that sees every card.'
      : `On ${before.key.split(',')[0]}, ${agent} would ${NAMES[before.agentMove]}.`;
  }
  say('Your move', text);
}

// Before a hand of the counting game: check your count, then your bet
function placeBet(amount) {
  if (phase !== 'bet' || amount > stats.points) return;
  const view = lookAtBet();
  let check = '';
  if (!helped && deck.left < 52) {  // after a shuffle, there is nothing to count yet
    stats.counts++;
    stats.right += guess === deck.count;
    check = guess === deck.count ? `Count ${signed(guess, 0)}: correct.` : `The count was ${signed(deck.count, 0)}, not ${signed(guess, 0)}.`;
  }
  guess = deck.count;
  helped = $('show').checked;
  // Risky: your points would grow more slowly than with the smallest bet
  last = { ...view, amount, check, cost: 0, risky: growth(amount, view) < growth(1, view) };
  stake = amount;
  deal();
}

async function deal() {
  player = [take(), take()];
  dealer = [take(), take(false)];
  outcome = null; bet = stake; choices = mode === 'count' ? [last] : []; phase = 'play'; shown = { player: 0, dealer: 0 };
  askMove();
  const early = mode === 'count' ? blackjackResult(player, dealer, bet) : null;
  if (early !== null) return dealerTurn(early > 0 ? 'Blackjack' : early < 0 ? 'The dealer has a blackjack' : 'Two blackjacks');
  render();
  if (score(player).total === 21) await dealerTurn('21, so you stand');
}

async function play(move) {
  if (phase !== 'play' || !movesNow().includes(move)) return;
  const view = look(situation(player, dealer), movesNow());
  last = { ...view, move, stake, cost: costOf(move, view) };
  choices.push(last);
  found.add(view.key);
  stats.moves++;
  stats.same += move === view.agentMove;
  stats.lost += last.cost;

  if (move === DOUBLE) bet = 2 * stake;
  if (move !== STAND) player.push(take());
  const { total } = score(player);
  if (total > 21) return finish();
  if (move === HIT && total < 21) {
    askMove();
    return render();
  }
  await dealerTurn(move === HIT ? '21, so you stand' : 'Dealer plays');
}

async function dealerTurn(text) {
  const mine = turn, early = mode === 'count' && blackjackResult(player, dealer, bet) !== null;
  phase = 'dealer';
  countHiddenCard();
  say(text);
  shown.dealer = 1;
  render();
  await pause(700);
  while (mine === turn && !early && dealerDraws(dealer)) {
    dealer.push(take());
    render();
    await pause(700);
  }
  if (mine === turn) finish();
}

function finish() {
  countHiddenCard();
  const early = mode === 'count' ? blackjackResult(player, dealer, bet) : null;
  const reward = early ?? result(player, dealer, bet);
  const cost = choices.reduce((sum, c) => sum + c.cost / (c.stake || 1), 0);
  const worst = choices.reduce((a, b) => (b.cost > a.cost ? b : a), choices[0]);
  const risky = mode === 'count' && choices[0].risky, lucky = reward > 0 ? 'You got lucky: ' : '';
  if (cost >= CLOSE) last = worst;
  else if (risky) last = choices[0];
  outcome = reward;
  stats.hands++;
  stats.points += reward;
  const title = reward > 0 ? `You win ${plural(reward, 'point')}` : reward < 0 ? `You lose ${plural(-reward, 'point')}` : 'Draw';
  let text;
  if (cost >= CLOSE) text = `${lucky}on ${worst.key.split(',')[0]}, it was better to ${NAMES[mode === 'count' ? worst.agentMove : worst.secondMove]}.`;
  else if (risky) {
    text = lucky + (last.worth < 0 ? `with a count of ${signed(last.count, 0)}, the smallest bet is better.`
      : `a bet of ${last.amount} is too big for ${number(last.points)} points.`);
  } else if (early !== null) {
    text = early > 0 ? 'A blackjack pays 1.5 times your bet.' : early < 0 ? 'The dealer had a blackjack, so the hand ended at once.' : 'You both had a blackjack.';
  } else if (!choices.some(c => c.key)) text = 'You were dealt 21, so there was nothing to decide.';
  else text = reward < 0 ? 'Good decisions, bad luck.' : 'Good decisions.';
  text = text[0].toUpperCase() + text.slice(1);

  if (mode === 'count' && stats.points < 1) {  // not enough for the smallest bet
    stats.points = 0;
    phase = 'broke';
    say('You are broke', `You lost your ${number(BETTING.start)} points in ${plural(stats.hands, 'hand')}. ${text}`);
    return render();
  }
  phase = mode === 'count' ? 'bet' : 'done';
  if (mode === 'count' && shuffleIfNeeded(deck)) {
    guess = 0;
    text += ' The deck was shuffled: the count is 0 again.';
  }
  say(title, text);
  render();
}

function setMode(next) {
  mode = next;
  turn++;
  last = null;
  choices = [];
  stake = bet = 1;
  outcome = null;
  sure = false;
  const counting = mode === 'count', table = tables[mode] || {};
  stats = allStats[mode] ??= newStats(counting ? BETTING.start : 0);
  document.body.dataset.mode = mode;
  $('mode-simple').setAttribute('aria-pressed', !counting);
  $('mode-count').setAttribute('aria-pressed', counting);
  for (const [id, text] of Object.entries(TEXTS[mode])) $(id).textContent = text;
  for (const id of ['counter', 'how', 'worth', 'bets']) $(id).hidden = !counting;
  shown = { player: 0, dealer: 0 };
  hiddenCard = null;
  if (counting) {
    deck = table.deck || newDeck();
    guess = table.guess || 0;
    helped = table.helped || $('show').checked;
    if (stats.points < 1) return startAgain();
  }
  if (table.phase) return continueHand(table);
  if (!counting) return deal();
  player = [];
  dealer = [];
  phase = 'bet';
  say('Place your bet', `You have ${number(stats.points)} points${stats.hands ? ` after ${plural(stats.hands, 'hand')}` : ''}. `
    + (deck.left === 52 ? 'The deck is full, so the count is 0.' : 'The deck is where you left it.'));
  render();
}

// Back to a hand that was not finished, after a reload or a visit to the other game
function continueHand(table) {
  ({ phase, player, dealer, hiddenCard, stake, bet, choices } = table);
  last = choices[choices.length - 1] || null;
  if (phase === 'dealer') return dealerTurn('Dealer plays');
  askMove();
  render();
}

function startAgain() {
  delete allStats[mode];
  delete tables[mode];
  if (mode === 'simple') found.clear();
  setMode(mode);
}

// Losing a saved score by accident would be sad, so ask twice
let sure = false;
function askReset() {
  if (sure) return startAgain();
  sure = true;
  $('reset').textContent = 'Click again to confirm';
}

function changeGuess(change) {
  if (mode !== 'count' || $('show').checked) return;
  guess += change;
  $('guess').textContent = signed(guess, 0);
  save();
}

NAMES.forEach((name, move) => $(name).addEventListener('click', () => play(move)));
$('next').addEventListener('click', () => (phase === 'broke' ? startAgain() : deal()));
$('reset').addEventListener('click', askReset);
for (const name of ['simple', 'count']) {
  $('mode-' + name).addEventListener('click', () => {
    if (mode === name) return;
    history.replaceState(null, '', '#' + name);  // a reload opens the same game
    setMode(name);
  });
}
$('less').addEventListener('click', () => changeGuess(-1));
$('more').addEventListener('click', () => changeGuess(1));
$('show').addEventListener('change', () => {
  if ($('show').checked) helped = true;  // this count will not be marked
  if (phase === 'play') askMove();
  renderCount();
  renderAgent();
  save();
});
addEventListener('focusin', event => { atControls = $('controls').contains(event.target); });
addEventListener('keydown', event => {
  if (event.key === 'Enter' && event.repeat) event.preventDefault();  // holding Enter must not play for you
  if (event.ctrlKey || event.metaKey || event.altKey || event.repeat) return;
  const move = { s: STAND, h: HIT, d: DOUBLE }[event.key.toLowerCase()];
  if (move !== undefined) play(move);
  if (event.key.toLowerCase() === 'n' && !$('next').hidden) $('next').click();
  if (mode === 'count' && event.key >= '1' && event.key <= '7') placeBet(BETTING.bets[event.key - 1]);
  if (event.key === '-') changeGuess(-1);
  if (event.key === '+' || event.key === '=') changeGuess(1);
});
// If a file is missing, the page keeps the message that is written in index.html
if (![typeof STAND, typeof AGENT, typeof COUNTING_AGENT, typeof BETTING, typeof EVERY_CARD].includes('undefined')) {
  $('chips').innerHTML = BETTING.bets.map(bet => `<button data-bet="${bet}" aria-label="Bet ${bet}">${chipSvg(bet)}</button>`).join('');
  for (const chip of $('chips').children) chip.addEventListener('click', () => placeBet(Number(chip.dataset.bet)));
  $('pile').innerHTML = backSvg('pile-back');
  $('rack').innerHTML = [64, 32, 16, 8, 4, 2, 1].map(value => `<i class="c${value}"></i>`).join('');
  load();
  setMode(location.hash === '#count' ? 'count' : 'simple');
}
}
