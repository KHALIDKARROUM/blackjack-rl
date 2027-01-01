// Plays on the real page, in a real browser, and keeps its own score to compare. It also reloads
// at the worst moments. Run: node web/test_page.js (needs Chrome, Chromium or Edge)
const assert = require('assert');
const { spawn } = require('child_process');
const fs = require('fs'), os = require('os'), path = require('path');

const SEED = Number(process.env.SEED) || 1;  // the same cards and choices every time
const PROGRAMS = [process.env.CHROME, '/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'];
const PAGE = require('url').pathToFileURL(path.join(__dirname, 'index.html')).href;
const KEYS = { stand: 's', hit: 'h', double: 'd' }, BETS = [1, 2, 4, 8, 16, 32, 64];

// Random numbers that are the same each time (mulberry32). The page gets its own.
function randomFrom(seed) {
  return () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
const random = randomFrom(SEED), chance = p => random() < p, pick = list => list[Math.floor(random() * list.length)];

// What runs in the page before its own code: no waiting for the dealer, and other cards after
// each reload, so that a hand can't come back by luck. "frozen" stops the dealer.
const START = `${randomFrom}
  window.name = Number(window.name || ${SEED * 1000}) + 1;
  Math.random = randomFrom(Number(window.name) * 7919);
  const realTimeout = setTimeout;
  window.setTimeout = run => window.frozen || realTimeout(run, 0);`;

// What a player can see on the page
function readPage() {
  const $ = id => document.getElementById(id), text = id => $(id).textContent, visible = e => e.offsetParent !== null;
  const number = id => Number(text(id).replace('\u2212', '-').replace(/[,+]/g, ''));
  const cards = who => [...$(who + '-cards').querySelectorAll('svg')].map(card => card.getAttribute('aria-label'));
  const usable = [...$('controls').querySelectorAll('button')].filter(b => visible(b) && !b.disabled);
  return {
    mode: document.body.dataset.mode, title: $('message').firstChild.textContent, betText: text('player-total'),
    player: cards('player'), dealer: cards('dealer'), points: number('points'), hands: parseInt(text('hands')),
    left: parseInt(text('left')), guess: number('guess'), lost: text('lost'), same: text('same'),
    moves: ['stand', 'hit', 'double'].filter(name => usable.includes($(name))),
    bets: usable.filter(b => b.dataset.bet).map(b => Number(b.dataset.bet)), next: usable.includes($('next')),
    tooWide: document.documentElement.scrollWidth > innerWidth
  };
}

// Click like a person: the button must be on the screen, with nothing in front of it
function clickOn(selector) {
  const button = document.querySelector(selector);
  button.scrollIntoView({ block: 'center' });
  const box = button.getBoundingClientRect();
  const top = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
  if (!button.contains(top)) throw new Error(selector + ' is hidden behind something');
  button.click();
}

// Talk to the browser through a pipe, one message after the other
const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'blackjack-'));
const program = PROGRAMS.find(name => name && fs.existsSync(name));
assert(program, 'Chrome, Chromium or Edge is needed. Give its place with CHROME=...');
const browser = spawn(program, ['--headless=new', '--disable-gpu', '--remote-debugging-pipe', `--user-data-dir=${folder}`,
  '--no-first-run', '--disable-extensions', 'about:blank'], { stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'] });
const waiting = new Map(), errors = [];
let session, messages = 0, rest = '', pageLoaded = () => {};

browser.stdio[4].setEncoding('utf8').on('data', data => {
  const parts = (rest + data).split('\0');
  rest = parts.pop();
  for (const { id, method, params, result, error } of parts.map(part => JSON.parse(part))) {
    if (id) waiting.get(id)(error ? Promise.reject(new Error(error.message)) : result);
    else if (method === 'Page.loadEventFired') pageLoaded();
    else if (method === 'Runtime.exceptionThrown') errors.push(params.exceptionDetails.exception?.description);
    else if (method === 'Log.entryAdded' && params.entry.level === 'error') errors.push(params.entry.text);
  }
});
function send(method, params = {}) {
  return new Promise(done => {
    waiting.set(++messages, done);
    browser.stdio[3].write(JSON.stringify({ id: messages, method, params, sessionId: session }) + '\0');
  });
}
async function run(code, ...values) {
  const expression = typeof code === 'string' ? code : `(${code})(${values.map(value => JSON.stringify(value)).join()})`;
  const { result, exceptionDetails } = await send('Runtime.evaluate', { expression, returnByValue: true });
  if (exceptionDetails) throw new Error(exceptionDetails.exception.description);
  return result.value;
}
const press = key => send('Input.dispatchKeyEvent', { type: 'keyDown', key, text: key });
const click = selector => run(clickOn, selector);
async function load(method, params) {
  const loaded = new Promise(done => { pageLoaded = done; });
  await send(method, params);
  await loaded;
}
const reload = () => load('Page.reload');
async function look() {
  const now = await run(readPage);
  assert.deepStrictEqual(errors, [], 'the page has an error');
  assert(!now.tooWide, 'the page is wider than the screen');
  return now;
}
async function dealerIsDone() {
  for (let tries = 0; tries < 2000; tries++) {
    const now = await look();
    if (now.moves.length || now.bets.length || now.next) return now;
  }
  throw new Error('the dealer never stops');
}

// The rules again, written only from the cards you can see
const values = cards => cards.map(card => ({ A: 1, J: 10, Q: 10, K: 10 })[card.slice(0, -1)] || Number(card.slice(0, -1)));
function total(cards) {
  const sum = values(cards).reduce((a, b) => a + b, 0);
  return values(cards).includes(1) && sum <= 11 ? sum + 10 : sum;
}
function reward({ mode, player, dealer }, bet) {
  const mine = total(player), theirs = total(dealer);
  if (mode === 'count') {
    const blackjack = cards => cards.length === 2 && total(cards) === 21;
    if (blackjack(player) || blackjack(dealer)) return blackjack(dealer) ? (blackjack(player) ? 0 : -bet) : 1.5 * bet;
  }
  if (mine > 21) return -bet;
  return theirs > 21 || mine > theirs ? bet : mine === theirs ? 0 : -bet;
}
const countOf = cards => values(cards).reduce((sum, v) => sum + (v >= 2 && v <= 6) - (v === 1 || v === 10), 0);

// Leave in the middle of something, and come back: nothing may change
const KEPT = ['mode', 'player', 'dealer', 'betText', 'points', 'hands', 'left', 'guess', 'lost', 'same', 'moves', 'bets'];
let leaves = 0;
async function leaveAndComeBack(before) {
  leaves++;
  if (chance(0.5)) await reload();
  else for (const mode of before.mode === 'count' ? ['simple', 'count'] : ['count', 'simple']) await click('#mode-' + mode);
  const after = await look();
  // Between two hands, the table is cleared. The simple game hides the count and the deck.
  const notKept = [...before.moves.length ? [] : ['player', 'dealer', 'betText'], ...before.mode === 'count' ? [] : ['left', 'guess']];
  for (const name of KEPT) if (!notKept.includes(name)) assert.deepStrictEqual(after[name], before[name], `${name} changed after leaving`);
  return after;
}

let seen = [];  // the cards played since the last shuffle
async function playHand() {
  let now = await dealerIsDone(), bet = 1, helped = false;  // a new hand with 21 plays by itself
  const counting = now.mode === 'count';
  if (counting) {
    if (chance(0.1)) {  // look at the count: this one must not be marked
      await click('#show');
      assert.strictEqual((await look()).guess, countOf(seen), 'the page shows a wrong count');
      await click('#show');
      helped = true;
    }
    if (chance(0.5)) for (let { guess } = await look(); guess !== countOf(seen);) {
      const up = guess < countOf(seen);
      await (chance(0.5) ? press(up ? '+' : '-') : click(up ? '#more' : '#less'));
      guess += up ? 1 : -1;
    }
    now = await look();
    if (chance(0.2)) now = await leaveAndComeBack(now);
    assert.deepStrictEqual(now.bets, BETS.filter(b => b <= now.points));
    bet = pick(now.bets);
    const [right, counts] = now.same.split('/').map(Number), marked = !helped && seen.length > 0;
    await (chance(0.5) ? press(String(BETS.indexOf(bet) + 1)) : click(`[data-bet="${bet}"]`));
    assert.strictEqual((await look()).same, `${right + (marked && now.guess === countOf(seen))}/${counts + marked}`, 'correct counts');
  } else if (now.next) await (chance(0.5) ? press('n') : click('#next'));

  const before = now, stake = bet;
  now = await look();
  while (now.moves.length) {
    assert.strictEqual(now.dealer.length, 2);
    assert.strictEqual(now.dealer[1], 'Hidden card', 'you can see the hidden card');
    const canDouble = now.player.length === 2 && (!counting || 2 * stake <= now.points);
    assert.deepStrictEqual(now.moves, canDouble ? ['stand', 'hit', 'double'] : ['stand', 'hit']);
    if (chance(0.2)) now = await leaveAndComeBack(now);
    const move = total(now.player) < 12 && chance(0.8) ? now.moves[now.moves.length - 1] : pick(now.moves), frozen = chance(0.2);
    if (frozen) await run('frozen = true; 0');
    await (chance(0.5) ? press(KEYS[move]) : click('#' + move));
    if (move === 'double') bet *= 2;
    const after = await look();
    assert.strictEqual(after.player.length, now.player.length + (move !== 'stand'));
    now = after;
    if (!frozen) continue;
    if (after.moves.length || after.bets.length || after.next) await run('frozen = false; 0');
    else {  // the dealer has started: leaving now must not save you
      await reload();
      leaves++;
      now = await dealerIsDone();
      assert.deepStrictEqual(now.player, after.player, 'my cards changed during the dealer\u2019s turn');
      assert.deepStrictEqual(now.dealer.slice(0, after.dealer.length), after.dealer, 'the dealer\u2019s cards changed');
    }
  }

  now = await dealerIsDone();
  assert.strictEqual(now.hands, before.hands + 1);
  const points = before.points + reward(now, bet), broke = counting && points < 1;
  assert.strictEqual(now.points, broke ? 0 : points, `points after ${now.player} against ${now.dealer}, bet ${bet}`);
  if (total(now.player) <= 21 && now.dealer.length > 2) assert(total(now.dealer) >= 17 && total(now.dealer.slice(0, -1)) < 17);
  if (broke) {
    assert.strictEqual(now.title, 'You are broke');
    await click('#next');
    now = await look();
    assert.deepStrictEqual([now.points, now.hands, now.left], [1000, 0, 52]);
    seen = [];
  } else if (counting) {
    seen.push(...now.player, ...now.dealer);
    assert.strictEqual(new Set(seen).size, seen.length, 'the same card came twice from one deck');
    if (seen.length > 26) seen = [];
    assert.strictEqual(now.left, 52 - seen.length, 'cards left');
  }
  return broke;
}

async function playMany(hands) {
  let broke = 0;
  for (let i = 0; i < hands; i++) broke += await playHand();
  return broke;
}
// "mobile" stays off: a phone zooms out when a page is too wide, and this would hide the problem
const phone = on => (on ? send('Emulation.setDeviceMetricsOverride', { width: 375, height: 812, deviceScaleFactor: 2, mobile: false })
  : send('Emulation.clearDeviceMetricsOverride'));
// The page saves when it changes, so this has to be written just before it starts again
async function reloadWith(saved) {
  const { identifier } = await send('Page.addScriptToEvaluateOnNewDocument', { source: `localStorage.setItem('blackjack-trainer', ${JSON.stringify(saved)})` });
  await reload();
  await send('Page.removeScriptToEvaluateOnNewDocument', { identifier });
}

async function test() {
  const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
  session = (await send('Target.attachToTarget', { targetId, flatten: true })).sessionId;
  for (const part of ['Page', 'Runtime', 'Log']) await send(part + '.enable');
  await send('Page.addScriptToEvaluateOnNewDocument', { source: START });
  await load('Page.navigate', { url: PAGE });

  for (const small of [false, true]) {
    await phone(small);
    await click('#mode-simple');
    await playMany(70);
    await click('#mode-count');
    await playMany(110);
  }
  await phone(false);
  console.log(`360 hands: the points are right, also after leaving and coming back ${leaves} times`);

  // Go broke, and start again
  const poor = { hands: 9, points: 3, lost: 0, moves: 0, same: 0, counts: 0, right: 0 };
  await reloadWith(JSON.stringify({ count: poor }));
  seen = [];
  assert.strictEqual((await look()).points, 3);
  let broke = 0;
  for (let i = 0; i < 400 && !broke; i++) broke = await playHand();
  assert(broke, 'nobody goes broke');

  // Start over: only after a second click
  await playMany(3);
  const { points, hands } = await look();
  await click('#reset');
  assert.deepStrictEqual([(await look()).points, (await look()).hands], [points, hands]);
  await click('#reset');
  let now = await look();
  assert.deepStrictEqual([now.points, now.hands, now.left], [1000, 0, 52]);
  console.log('Going broke and starting over work');

  // Damage what the browser saved, in one place at a time: the page must still work
  do {
    await click('[data-bet="8"]');
    now = await dealerIsDone();
  } while (!now.moves.length);
  await press('h');
  const good = await run("localStorage.getItem('blackjack-trainer')"), places = [];
  const findPlaces = (value, place) => {
    if (place.length) places.push(place);
    if (value && typeof value === 'object') for (const key of Object.keys(value)) findPlaces(value[key], [...place, key]);
  };
  findPlaces(JSON.parse(good), []);
  const damaged = ['', 'not JSON', 'null', '[]', '{"tables":{"count":{"deck":{}}}}'];
  for (let i = 0; i < (Number(process.env.DAMAGED) || 40); i++) {
    const copy = JSON.parse(good), place = [...pick(places)], last = place.pop();
    place.reduce((value, key) => value[key], copy)[last] = pick([null, 'x', -1, 2.5, 1e12, [], {}, true]);
    damaged.push(JSON.stringify(copy));
  }
  for (const saved of damaged) {
    try {
      await reloadWith(saved);
      now = await dealerIsDone();
      if (now.bets.length) await click('[data-bet="1"]');
      for (now = await dealerIsDone(); now.moves.length; now = await dealerIsDone()) await click('#' + pick(['stand', 'hit']));
    } catch (error) {
      error.message += '\nSaved: ' + saved;
      throw error;
    }
  }
  console.log(`${damaged.length} damaged saves: the page still works`);
  console.log('All play checks passed');
}

const tooLong = setTimeout(() => { console.error('The browser does not answer'); browser.kill(); process.exit(1); }, 180_000);
test().catch(error => {
  console.error(error);
  process.exitCode = 1;
}).finally(() => {
  clearTimeout(tooLong);
  browser.on('exit', () => fs.rmSync(folder, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }));
  browser.kill();
});
