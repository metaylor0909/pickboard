/* Pick Board: reads the data files the pipeline publishes, then renders slates, matchups and calculators. */
(function () {
  'use strict';
  var PB = window.PB;
  var SPORTS = { nfl: 'NFL', nba: 'NBA', mlb: 'MLB', tennis: 'Tennis' };
  var KIND = { ml: 'Moneyline', spread: 'Spread', total: 'Total', prop: 'Prop' };
  var POS = { QB: 'quarterbacks', RB: 'running backs', WR: 'wide receivers', TE: 'tight ends', G: 'guards', F: 'forwards', C: 'centers' };
  var MIN_DEF_GAMES = { nfl: 6, nba: 10 };
  var LEAN_MIN = { pass_yds: 150, rush_yds: 30, rec_yds: 25, receptions: 3, points: 10, rebounds: 4, assists: 3, threes: 1.5, pra: 16 };
  var MIN_EDGE = 0.03;          // smallest probability edge worth listing as a bet
  var ALIAS = { jags: 'jaguars', niners: '49ers', pats: 'patriots', bucs: 'buccaneers', sixers: '76ers', cavs: 'cavaliers',
    mavs: 'mavericks', wolves: 'timberwolves', dbacks: 'diamondbacks', philly: 'philadelphia', pack: 'packers', blazers: 'trail blazers' };

  var store = {
    get: function (k, d) { try { var v = localStorage.getItem('pickboard.' + k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } },
    set: function (k, v) { try { localStorage.setItem('pickboard.' + k, JSON.stringify(v)); } catch (e) { /* storage is optional */ } }
  };
  var settings = Object.assign({ bankroll: 1000, kelly: 0.25 }, store.get('settings2', {}));
  var b365 = store.get('b365', {});
  var calc = store.get('calc', {});
  (function prune() {
    var cut = Date.now() - 14 * 86400000;
    [b365, calc].forEach(function (o) { Object.keys(o).forEach(function (k) { if (!o[k] || o[k].t < cut) delete o[k]; }); });
  })();

  function pad(n) { return n < 10 ? '0' + n : '' + n; }
  function dateStr(d) { return d.getFullYear() + '-' + pad(d.getMonth() + 1) + '-' + pad(d.getDate()); }

  var st = { tab: 'games', sport: 'nfl', date: dateStr(new Date()), docs: {}, odds: {}, meta: null, prepared: {}, loading: true, error: null,
    gameId: null, search: null, teamTab: 0, statSel: {}, showAllPlayers: false, open: {}, autoDate: true };

  /* ---------- tiny DOM helpers ---------- */
  function h(tag, attrs) {
    var el = document.createElement(tag), k;
    for (k in (attrs || {})) {
      var v = attrs[k];
      if (v == null || v === false) continue;
      if (k === 'class') el.className = v;
      else if (k.slice(0, 2) === 'on') el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? '' : v);
    }
    for (var i = 2; i < arguments.length; i++) append(el, arguments[i]);
    return el;
  }
  function append(el, c) {
    if (c == null || c === false) return;
    if (Array.isArray(c)) { c.forEach(function (x) { append(el, x); }); return; }
    el.appendChild(c.nodeType ? c : document.createTextNode(String(c)));
  }
  function $(id) { return document.getElementById(id); }
  function fmtAm(a) { return a == null ? '—' : (a > 0 ? '+' + a : '−' + Math.abs(a)); }
  function fmtPct(p, d) { return (p * 100).toFixed(d == null ? 0 : d) + '%'; }
  function fmtEV(e) { return (e >= 0 ? '+' : '−') + Math.abs(e * 100).toFixed(1) + '%'; }
  function fmtPP(e) { return (e >= 0 ? '+' : '−') + Math.abs(e * 100).toFixed(0); }
  function fmtNum(x) { return x >= 20 ? String(Math.round(x)) : (Math.round(x * 10) / 10).toFixed(1); }
  function fmtTime(iso) {
    var d = new Date(iso);
    return d.toLocaleDateString(undefined, { weekday: 'short', month: 'short', day: 'numeric' }) + ', ' + d.toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' });
  }
  function fmtClock(iso) { return new Date(iso).toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' }); }
  function fmtDay(ds) { var p = ds.split('-').map(Number); return new Date(p[0], p[1] - 1, p[2]).toLocaleDateString(undefined, { weekday: 'short', month: 'short', day: 'numeric' }); }
  function ago(iso) {
    if (!iso) return 'unknown';
    var m = Math.round((Date.now() - new Date(iso).getTime()) / 60000);
    return m < 2 ? 'just now' : m < 90 ? m + ' min ago' : m < 2880 ? Math.round(m / 60) + ' hr ago' : Math.round(m / 1440) + ' days ago';
  }
  function safeId(s) { return String(s).replace(/[^A-Za-z0-9]+/g, '_'); }
  function norm(s) { return String(s).toLowerCase().replace(/[^a-z0-9 ]+/g, ' ').replace(/\b(jr|sr|ii|iii|iv)\b/g, '').replace(/\s+/g, ' ').trim(); }
  function short(name) { return PB.shortName(name, st.sport); }
  function ordinal(n) { var s = ['th', 'st', 'nd', 'rd'], v = n % 100; return n + (s[(v - 20) % 10] || s[v] || s[0]); }
  function isOut(pl) { return /\bout\b|doubtful|missed/i.test((pl && pl.status) || ''); }

  /* ---------- stats math (mirrors the pipeline) ---------- */
  function bucket(cv, proj) { var b = 0; while (b < cv.edges.length && cv.edges[b] < proj) b++; return b; }
  function pOver(cv, proj, line) {
    if (!(proj > 0)) return null;
    var i, n = 0;
    if (cv.nb_k) {
      var k = cv.nb_k, p = Math.pow(k / (k + proj), k), cdf = p, top = Math.floor(line);
      for (i = 0; i < top; i++) { p = p * (i + k) / (i + 1) * proj / (k + proj); cdf += p; }
      return Math.min(Math.max(1 - cdf, 0), 1);
    }
    var c = cv.curves[bucket(cv, proj)];
    for (i = 0; i < c.length; i++) if (Math.round(c[i] * proj) > line) n++;
    return n / c.length;
  }
  function midLine(cv, proj) {
    var best = 0.5, gap = 9, top = Math.ceil(proj * 2.5) + 3;
    for (var L = 0.5; L < top; L += 1) {
      var g = Math.abs(pOver(cv, proj, L) - 0.5);
      if (g < gap) { gap = g; best = L; }
    }
    return best;
  }

  /* ---------- data ---------- */
  async function getJSON(path) {
    var r = await fetch(path, { cache: 'no-cache' });
    if (!r.ok) throw new Error(path + ' ' + r.status);
    return r.json();
  }
  async function loadSport(sport) {
    if (st.prepared[sport]) return;
    var res = await Promise.allSettled([getJSON('data/' + sport + '.json'), getJSON('data/odds_' + sport + '.json')]);
    st.docs[sport] = res[0].status === 'fulfilled' ? res[0].value : null;
    st.odds[sport] = res[1].status === 'fulfilled' ? res[1].value : null;
    st.prepared[sport] = prepare(sport);
  }
  function prepare(sport) {
    var doc = st.docs[sport], od = st.odds[sport] || { events: [], props: {} };
    var games = [], byKey = {};
    (doc ? doc.games : []).forEach(function (g) {
      var G = { id: g.id, time: g.time, away: g.away, home: g.home, s: g, ev: null, picks: [], propPicks: [], rows: [] };
      games.push(G);
      var k = norm(g.away) + '@' + norm(g.home);
      (byKey[k] = byKey[k] || []).push(G);
    });
    (od.events || []).forEach(function (ev) {
      var c = (byKey[norm(ev.away_team) + '@' + norm(ev.home_team)] || []).filter(function (x) { return Math.abs(new Date(x.time) - new Date(ev.commence_time)) < 36 * 3600000; })[0];
      if (!c) { c = { id: ev.id, time: ev.commence_time, away: ev.away_team, home: ev.home_team, s: null, ev: null, picks: [], propPicks: [], rows: [] }; games.push(c); }
      c.ev = ev;
      c.league = ev.sport_title;
      c.picks = PB.picksForEvent(ev, sport);
      var pe = od.props && od.props[ev.id];
      if (pe) c.propPicks = PB.picksForEvent(pe, sport).filter(function (p) { return p.type === 'prop'; });
    });
    games.sort(function (a, b) { return a.time < b.time ? -1 : a.time > b.time ? 1 : 0; });
    games.forEach(function (G) {
      G.day = dateStr(new Date(G.time));
      if (!G.s || !doc) return;
      G.s.players.forEach(function (pl) {
        Object.keys(pl.stats).forEach(function (k) {
          var x = pl.stats[k], w = doc.weights[k], cv = doc.curves[k], neutral = x.base * w.a;
          var mk = null;
          G.propPicks.forEach(function (p) { if (p.side === 0 && p.mkey === doc.stats[k].market && norm(p.player) === norm(pl.name)) mk = p; });
          var typical = midLine(cv, neutral);
          var ref = mk ? mk.point : typical;
          var side = (G.s.sidelined || {})[pl.team] || null;
          G.rows.push({ id: G.id + '|' + pl.id + '|' + k, G: G, pl: pl, k: k, x: x, usual: neutral, sidelined: side,
            label: doc.stats[k].label, shift: x.proj / neutral - 1, typical: typical, ref: ref, refKind: mk ? 'market' : 'typical',
            pOver: pOver(cv, x.proj, ref), pBefore: mk ? mk.p : pOver(cv, neutral, ref), market: mk, cv: cv });
        });
      });
      G.bets = bestBets(G);
    });
    var days = {}, order = [];
    games.forEach(function (G) { if (!days[G.day]) { days[G.day] = 0; order.push(G.day); } days[G.day]++; });
    var nBooks = 0;
    (od.events || []).forEach(function (ev) { nBooks = Math.max(nBooks, (ev.bookmakers || []).length); });
    return { games: games, days: order.map(function (d) { return { date: d, n: days[d] }; }), nBooks: nBooks,
      oddsSource: od.source || null, oddsAt: od.fetched_at || null, nTeams: sport === 'nfl' ? 32 : 30 };
  }
  function cur() { return st.prepared[st.sport] || { games: [], days: [], nBooks: 0 }; }
  function slateGames() { return cur().games.filter(function (g) { return g.day === st.date; }); }
  function currentGame() { return st.gameId ? cur().games.filter(function (g) { return g.id === st.gameId; })[0] : null; }
  async function show(sport) {
    st.sport = sport; st.gameId = null; st.search = null; st.loading = true; st.error = null; st.showAllPlayers = false;
    render();
    try { await loadSport(sport); } catch (e) { st.error = 'Could not load the ' + SPORTS[sport] + ' data.'; }
    var p = cur();
    if (st.autoDate && p.days.length && !p.days.some(function (d) { return d.date === st.date; })) {
      var today = dateStr(new Date()), next = p.days.filter(function (d) { return d.date >= today; })[0] || p.days[p.days.length - 1];
      st.date = next.date;
    }
    st.loading = false; render();
  }

  /* ---------- the bets for one game ---------- */
  function whyMatchup(r) {
    var f = r.x.opp_factor, pct = Math.round(Math.abs(f - 1) * 100), n = cur().nTeams, rank = r.x.opp_rank;
    if (!rank || !r.x.opp_games) return 'No matchup read yet for ' + r.pl.opp + '.';
    var place = rank > n / 2 ? ordinal(n - rank + 1) + ' most generous' : ordinal(rank) + ' stingiest';
    if (pct < 1) return r.pl.opp + ' allows about the usual ' + r.label + ' to ' + POS[r.pl.pos] + '.';
    return r.pl.opp + ' allows ' + pct + '% ' + (f > 1 ? 'more' : 'fewer') + ' ' + r.label + ' to ' + POS[r.pl.pos] + ' than those opponents usually get (' + place + ' of ' + n + ').';
  }
  function whyAbsence(r) {
    var lift = r.x.absent_lift || 0;
    if (lift < 0.02 || !r.sidelined || !r.sidelined.players || !r.sidelined.players.length) return null;
    var who = r.sidelined.players, more = who.length - 2;
    var names = more > 0 ? who.slice(0, 2).join(', ') + ' and ' + more + ' more' : who.join(' and ');
    var what = st.sport === 'nba' ? 'minutes and usage' : 'share of the work';
    return 'With ' + names + ' out, his ' + what + ' should rise, worth about ' + Math.round(lift * 100) + '% here.';
  }
  function whyScript(r) {
    /* game script: how the expected shape of the game moves the work available. The weight is
       fitted per stat, so this only has something to say where the spread moved past results. */
    var lift = r.x.script_lift || 0;
    var fav = st.sport === 'nba' ? r.x.exp_margin : r.x.fav_by;
    if (!fav || Math.abs(lift) < 0.02) return null;
    var by = Math.abs(Math.round(fav * 10) / 10);
    var worth = 'worth about ' + (lift > 0 ? '+' : '\u2212') + Math.round(Math.abs(lift) * 100) + '% here.';
    if (st.sport === 'nba')
      return r.pl.team + (fav > 0 ? ' are favoured by about ' : ' are expected to lose by about ') + by +
        (lift < 0 && Math.abs(fav) >= 12
          ? ', and a game decided that early tends to cost the rotation minutes late, '
          : ', ') + worth;
    var standing = r.pl.team + (fav > 0 ? ' are favoured by ' + by : ' are ' + by + '-point underdogs');
    if (r.k === 'rush_yds')
      return standing + ', and a team ' + (fav > 0 ? 'protecting a lead leans on the run' : 'playing from behind runs less') + ', ' + worth;
    return standing + ', which shifts how often the ball goes his way, ' + worth;
  }
  function whyContext(r) {
    /* the smaller adjustments: how fast the opponent plays, and how much rest the team has had */
    var out = [];
    if (st.sport === 'nba') {
      var pace = r.x.pace;
      if (pace && Math.abs(pace - 1) >= 0.02)
        out.push(r.pl.opp + ' plays ' + Math.round(Math.abs(pace - 1) * 100) + '% ' + (pace > 1 ? 'faster' : 'slower') +
          ' than the league, so there are ' + (pace > 1 ? 'more' : 'fewer') + ' chances to go round.');
      if (r.x.b2b) out.push('Second night in a row, which the record says costs almost nothing.');
    } else {
      /* rest days are shown as plain information: they are deliberately not in the projection,
         because the fitted effect flipped sign between stats and never improved the test seasons */
      var d = r.x.rest_days;
      if (d && d < 7) out.push('Short week on ' + Math.round(d) + ' days\u2019 rest, which the record says does not move the number either way.');
      else if (d && d > 9) out.push('Coming off ' + Math.round(d) + ' days\u2019 rest, which the record says does not move the number either way.');
    }
    return out.length ? out.join(' ') : null;
  }
  function why(r) {
    return [whyMatchup(r), whyAbsence(r), whyScript(r), whyContext(r)].filter(Boolean).join(' ');
  }
  function statBets(G) {
    /* the bets the pipeline wrote down and is tracking, always at a line the books actually post */
    if (!G.s || !G.s.bets) return [];
    return G.s.bets.map(function (b) {
      var r = G.rows.filter(function (x) { return String(x.pl.id) === String(b.player_id) && x.k === b.stat; })[0];
      if (!r) return null;
      return { kind: 'stats', score: b.edge, chance: b.chance, edge: b.edge, row: r, line: b.line, side: b.side,
        id: G.id + '|' + b.player_id + '|' + b.stat,
        title: b.player + ' ' + b.side + ' ' + b.line + ' ' + b.label,
        sub: b.team + ' vs ' + b.opp + ' \u00b7 ' + (b.books || 0) + ' books',
        refLabel: 'The market prices this side at ' + fmtPct(b.ref) + '; the stats make it ' + fmtPct(b.chance) };
    }).filter(Boolean);
  }
  function priceBets(G) {
    if (cur().nBooks < 3) return [];
    var out = [];
    G.picks.forEach(function (p) {
      if (p.tag !== 'value' || p.evBest == null) return;
      out.push({ kind: 'price', score: p.evBest, chance: p.p, ev: p.evBest, pick: p, id: p.id,
        title: p.title, sub: KIND[p.type] + ' · ' + p.best.title + ' ' + fmtAm(p.best.am),
        refLabel: 'fair price ' + fmtAm(p.fairAm) + ' across ' + p.n + ' books' });
    });
    return out;
  }
  function capPerPlayer(list, max) {
    var seen = {}, out = [];
    list.forEach(function (b) {
      var who = b.kind === 'stats' ? b.row.pl.id : 'price';
      seen[who] = (seen[who] || 0) + 1;
      if (who === 'price' || seen[who] <= max) out.push(b);
    });
    return out;
  }
  function noLines(G) { return !!(G.s && G.s.players && G.s.players.length && !(G.s.bets || []).length && !G.propPicks.length); }
  function bestBets(G) {
    var all = statBets(G).concat(priceBets(G)).sort(function (a, b) { return b.score - a.score; });
    return capPerPlayer(all, 2);
  }

  /* ---------- bet365 entry ---------- */
  function evalB365(p) {
    var ent = b365[p.id];
    return ent ? PB.evalPrice(p.p, ent.am, Number(settings.bankroll) || 0, Number(settings.kelly) || 0.25, 0.02) : null;
  }
  function evChip(ev, thr, small) {
    var cls = ev >= thr ? 'good' : ev >= -0.01 ? 'flat' : 'bad';
    return h('span', { class: 'chip ' + cls + (small ? ' sm' : '') }, fmtEV(ev));
  }
  function priceWords(ev, thr, stake, fairAm) {
    if (ev > 0.12) return 'That is far from fair (' + fmtAm(fairAm) + '). Check that bet365 shows this exact line.';
    if (ev >= thr) return 'Value at bet365. Suggested stake $' + stake + '.';
    if (ev > 0) return 'Slightly better than fair, under the ' + (thr * 100).toFixed(0) + '% bar. Stake no more than $' + stake + '.';
    if (ev >= -0.01) return 'About a fair price. No edge.';
    return 'Worse than fair. Pass, or shop another book.';
  }
  function b365Line(p) {
    var ent = b365[p.id], r = evalB365(p);
    if (!ent || !r) return [h('span', { class: 'hint' }, 'Type the price bet365 shows for this exact line.')];
    return [h('span', { class: 'b365-price' }, fmtAm(ent.am)), r.ev > 0.12 ? h('span', { class: 'chip flat' }, 'Check line') : evChip(r.ev, p.thr),
      h('span', { class: 'b365-words' }, priceWords(r.ev, p.thr, r.stake, p.fairAm))];
  }
  function priceEntry(idBase, start, onChange) {
    var sign = start.sign;
    var signBtn = h('button', { class: 'sign', type: 'button', 'aria-label': 'Switch between minus and plus odds' }, sign === '+' ? '+' : '−');
    var input = h('input', { id: idBase, type: 'text', inputmode: 'numeric', maxlength: '5', autocomplete: 'off', placeholder: '110', value: start.digits || null });
    function push() { input.value = input.value.replace(/[^0-9]/g, ''); onChange(sign, input.value); }
    signBtn.addEventListener('click', function () { sign = sign === '+' ? '-' : '+'; signBtn.textContent = sign === '+' ? '+' : '−'; push(); });
    input.addEventListener('input', push);
    return h('div', { class: 'entry' }, signBtn, input);
  }
  function b365Block(p) {
    var sid = safeId(p.id), ent = b365[p.id], out;
    var entry = priceEntry('b365-' + sid, { sign: ent ? (ent.am > 0 ? '+' : '-') : (p.fairAm > 0 ? '+' : '-'), digits: ent ? String(Math.abs(ent.am)) : '' }, function (sign, digits) {
      var n = parseInt(digits, 10);
      if (digits && n >= 100) b365[p.id] = { am: sign === '+' ? n : -n, t: Date.now() }; else delete b365[p.id];
      store.set('b365', b365);
      out.textContent = '';
      append(out, digits && !(n >= 100) ? h('span', { class: 'hint' }, 'American odds are 100 or higher, such as 110 or 250.') : b365Line(p));
    });
    out = h('div', { class: 'b365-out', 'aria-live': 'polite' }, b365Line(p));
    var block = h('div', { class: 'b365' }, h('label', { class: 'b365label', for: 'b365-' + sid }, 'Your bet365 price'), entry, out);
    // a price already typed stays open; the rest fold away so a game page is not a wall of inputs
    return ent ? block : toggle('b365t-' + sid, function () { return [block]; }, 'Check your bet365 price');
  }

  /* ---------- expanding bet row ---------- */
  function toggle(key, body, label) {
    var shut = label || 'Why', open = label ? 'Hide' : 'Hide detail';
    var openNow = !!st.open[key];
    var wrap = h('div', { class: 'detail' + (openNow ? '' : ' hid') });
    if (openNow) append(wrap, body());
    var btn = h('button', { class: 'whybtn', type: 'button', 'aria-expanded': openNow ? 'true' : 'false' }, openNow ? open : shut);
    btn.addEventListener('click', function () {
      var now = !st.open[key];
      st.open[key] = now;
      btn.textContent = now ? open : shut;
      btn.setAttribute('aria-expanded', now ? 'true' : 'false');
      wrap.className = 'detail' + (now ? '' : ' hid');
      wrap.textContent = '';
      if (now) append(wrap, body());
    });
    return [btn, wrap];
  }
  function betRow(b, rank) {
    var num = b.kind === 'stats' ? fmtPct(b.chance) : fmtEV(b.ev);
    var numSub = b.kind === 'stats' ? 'to hit' : 'value';
    return h('article', { class: 'bet' },
      h('div', { class: 'bet-top' },
        rank ? h('span', { class: 'rank' }, rank) : null,
        h('div', { class: 'bet-main' },
          h('span', { class: 'bet-title' }, b.title),
          h('span', { class: 'row-sub' }, b.sub)),
        h('div', { class: 'bet-num' },
          h('span', { class: 'pct' }, num),
          h('span', { class: 'row-sub' }, numSub))),
      toggle('bet' + b.id, function () {
        if (b.kind === 'stats') {
          var r = b.row;
          return [h('p', { class: 'lean-why' }, why(r)),
            h('p', { class: 'fine' }, b.refLabel + '. Projects ' + fmtNum(r.x.proj) + ', against ' + fmtNum(r.usual) + ' before the matchup.'),
            h('p', { class: 'fine' }, 'Last games: ' + r.x.last5.join(', ') + '.'),
            h('p', null, h('button', { class: 'ghost', type: 'button', onclick: function () { openPlayer(r); } }, 'Open ' + r.pl.name))];
        }
        return [h('p', { class: 'fine' }, b.refLabel + '. Best price ' + fmtAm(b.pick.best.am) + ' at ' + b.pick.best.title + ', worth ' + fmtEV(b.ev) + ' against that fair price.'),
          b365Block(b.pick)];
      }));
  }

  /* ---------- slate ---------- */
  function lineText(G) {
    var sps = G.picks.filter(function (p) { return p.type === 'spread'; });
    var sp = sps.filter(function (p) { return p.side === (p.point < 0 ? 1 : 0); })[0] || sps[0];
    var to = G.picks.filter(function (p) { return p.type === 'total'; })[0];
    var bits = [];
    if (sp) bits.push(sp.title);
    if (to) bits.push('o/u ' + to.point);
    return bits.join(' \u00b7 ');
  }
  function allBets() {
    /* every bet on the slate, strongest first, one per player */
    var all = [];
    slateGames().forEach(function (G) { (G.bets || []).forEach(function (b) { all.push(b); }); });
    all.sort(function (x, y) { return y.score - x.score; });
    return capPerPlayer(all, 1);
  }
  function spreadFor(G, side) {
    /* The market carries one number, the home handicap, with both sides hung off it.
       The away side is its mirror, which is how a book prints the pair. */
    var sp = G.picks.filter(function (p) { return p.type === 'spread' && p.point != null; })[0];
    if (!sp) return null;
    var v = side === 1 ? sp.point : -sp.point;
    if (!v) return 'PK';
    return (v > 0 ? '+' : '\u2212') + Math.abs(v);
  }
  function totalFor(G) {
    var to = G.picks.filter(function (p) { return p.type === 'total' && p.point != null; })[0];
    return to ? 'o/u ' + to.point : null;
  }
  function gameRow(G) {
    /* One line per game, laid out the way a book prints it: each side with its own number,
       the total underneath. The right cell carries the only thing worth scanning for -- whether
       this game has an edge -- and stays empty when it does not, so the ones that do stand out. */
    var bets = G.bets || [], top = bets[0], tot = totalFor(G);
    var right = [h('span', { class: 'gr-time' }, fmtClock(G.time))];
    if (tot) right.push(h('span', { class: 'gr-tot' }, tot));
    if (top) right.push(h('span', { class: 'gr-edge' },
      (top.kind === 'stats' ? fmtPct(top.chance) : fmtEV(top.ev)) + (bets.length > 1 ? ' \u00b7 ' + bets.length : '')));
    return h('button', { class: 'gamerow', type: 'button', onclick: function () { openGame(G.id); } },
      h('span', { class: 'gr-teams' },
        h('span', { class: 'gr-team' }, h('span', { class: 'nm' }, short(G.away)),
          h('span', { class: 'sp' }, spreadFor(G, 0) || '')),
        h('span', { class: 'gr-team' }, h('span', { class: 'nm' }, short(G.home)),
          h('span', { class: 'sp' }, spreadFor(G, 1) || ''))),
      h('span', { class: 'gr-right' }, right));
  }
  function statusLine() {
    var p = cur(), doc = st.docs[st.sport], n = slateGames().length;
    var bits = [n + (n === 1 ? ' game' : ' games')];
    if (doc) bits.push('stats to ' + (doc.through_week ? 'wk ' + doc.through_week : fmtDay(doc.through_date)));
    if (p.oddsSource) bits.push((p.oddsSource === 'the-odds-api' ? p.nBooks + ' books' : 'one line source') + ', ' + ago(p.oddsAt));
    return h('div', { class: 'status' }, bits.join(' \u00b7 '));
  }
  function emptyState() {
    var p = cur(), box = h('div', { class: 'empty' }, h('h3', null, 'No ' + SPORTS[st.sport] + ' games on ' + fmtDay(st.date)));
    if (p.days.length) append(box, h('p', null, 'Pick another date above.'));
    else if (st.sport === 'mlb') append(box, h('p', null, 'MLB is out of season. Lines return in spring, and the MLB stats model is not built yet.'));
    else if (st.sport === 'tennis') append(box, h('p', null, 'No tennis lines are loaded. Tennis has market prices only, no stats model.'));
    else append(box, h('p', null, 'No upcoming games are in the data yet.'));
    return box;
  }
  function renderSlate() {
    var games = slateGames(), out = [];
    if (st.error) out.push(h('div', { class: 'notice bad' }, st.error));
    if (!games.length) { out.push(emptyState()); return out; }
    var bets = allBets();
    if (bets.length) {
      out.push(h('h2', { class: 'sec' }, 'Top bet', h('span', { class: 'n' }, bets.length + ' today')));
      out.push(h('div', { class: 'bets' }, [betRow(bets[0], 1)]));
      if (bets.length > 1) out.push(h('p', { class: 'status' },
        h('button', { class: 'ghost', type: 'button', onclick: function () { setTab('bets'); } }, 'See all ' + bets.length + ' bets')));
    }
    out.push(h('h2', { class: 'sec' }, 'Games', h('span', { class: 'n' }, games.length)));
    out.push(h('div', { class: 'games' }, games.map(gameRow)));
    out.push(statusLine());
    return out;
  }
  function renderBets() {
    var games = slateGames(), out = [];
    if (!games.length) return [emptyState()];
    var bets = allBets();
    out.push(h('h2', { class: 'sec' }, 'Best bets \u00b7 ' + fmtDay(st.date)));
    if (!bets.length) {
      out.push(h('div', { class: 'empty' },
        h('h3', null, games.some(noLines) ? 'No posted lines loaded' : 'Nothing clears the bar'),
        h('p', null, games.some(noLines)
          ? 'A bet needs a line the books actually post, and none have loaded for tonight. Open a game and type the bet365 line on a player to get its chance straight away.'
          : 'The stats and the market agree tonight, which is the usual case.')));
      return out;
    }
    out.push(h('p', { class: 'status' }, 'Strongest first, at lines the books actually post.'));
    out.push(h('div', { class: 'bets' }, bets.slice(0, 12).map(function (b, i) { return betRow(b, i + 1); })));
    return out;
  }

  /* ---------- game page ---------- */
  function marketScore(G) {
    /* what the betting line itself implies, for comparison with the model */
    var sps = G.picks.filter(function (p) { return p.type === 'spread'; });
    var sp = sps.filter(function (p) { return p.side === 1; })[0];
    var to = G.picks.filter(function (p) { return p.type === 'total'; })[0];
    if (!sp || sp.point == null || !to || to.point == null) return null;
    var margin = -sp.point, total = to.point;
    return { home: (total + margin) / 2, away: (total - margin) / 2, margin: margin, total: total };
  }
  function modelLean(G, m, mk) {
    /* which way the model differs from the line. Shown because it is asked for, labelled
       because it has tested worse than the line. */
    var doc = st.docs[st.sport], bt = doc && doc.backtest && doc.backtest.games;
    var dm = m.margin - mk.margin, dt = m.total - mk.total, bits = [];
    if (Math.abs(dm) >= 0.5) bits.push(short(dm > 0 ? G.home : G.away) + ' by ' + Math.abs(dm).toFixed(1) + ' more than the line');
    if (Math.abs(dt) >= 0.5) bits.push((dt > 0 ? 'over' : 'under') + ' by ' + Math.abs(dt).toFixed(1));
    if (!bits.length) bits.push('the same as the line');
    var tested = bt && bt.ats_all && bt.ats_all.hit != null
      ? 'Tested on ' + bt.ats_all.n + ' past games this side was right ' + fmtPct(bt.ats_all.hit) + ' of the time, against the ' + fmtPct(0.524) + ' needed to break even. Not a pick.'
      : 'Never tested against a closing spread. Not a pick.';
    return h('div', { class: 'leanrow' },
      h('span', { class: 'k' }, 'Model differs'),
      h('span', null, bits.join(' \u00b7 ')),
      h('span', { class: 'fine' }, tested));
  }
  function scoreBox(G) {
    var m = G.s && G.s.model, doc = st.docs[st.sport];
    if (!m) return null;
    var mk = marketScore(G);
    var bt = doc && doc.backtest && doc.backtest.games;
    var bits = [];
    if (m.p_home != null) bits.push(short(G.home) + ' win ' + fmtPct(m.p_home));
    if (m.p_home_cover != null) bits.push(short(G.home) + ' cover ' + fmtPct(m.p_home_cover));
    if (m.p_over != null) bits.push('over ' + fmtPct(m.p_over));
    var ap = m.absence_points || {}, adj = [];
    [['away', G.s.away_abbr, G.away], ['home', G.s.home_abbr, G.home]].forEach(function (t) {
      if ((ap[t[0]] || 0) <= -0.5) {
        var sd = (G.s.sidelined || {})[t[1]] || {};
        adj.push(short(t[2]) + ' ' + ap[t[0]].toFixed(1) + (sd.qb_name ? ' without ' + sd.qb_name : ' short-handed'));
      }
    });
    return h('div', { class: 'scorebox' },
      h('div', { class: 'scorerow' },
        h('div', null, h('span', { class: 'k' }, 'Stats model'),
          h('span', { class: 'score' }, short(G.away) + ' ' + m.away_pts.toFixed(1) + ' \u2013 ' + m.home_pts.toFixed(1) + ' ' + short(G.home))),
        mk ? h('div', null, h('span', { class: 'k' }, 'Betting line implies'),
          h('span', { class: 'score muted' }, short(G.away) + ' ' + mk.away.toFixed(1) + ' \u2013 ' + mk.home.toFixed(1) + ' ' + short(G.home))) : null),
      h('span', { class: 'statline' }, bits.map(function (b) { return h('span', null, b); })),
      adj.length ? h('span', { class: 'adjnote' }, 'Injury adjustment: ' + adj.join(', ') + '.') : null,
      mk ? modelLean(G, m, mk) : null,
      (mk && Math.abs(m.margin - mk.margin) >= 4) ? h('span', { class: 'adjnote' }, 'The model and the line disagree by ' + Math.abs(m.margin - mk.margin).toFixed(1) + ' points here. The line is the better guide: this model has never beaten a closing spread.') : null,
      toggle('score' + G.id, function () {
        return h('p', { class: 'fine' }, st.sport === 'nfl' && bt && bt.ats_all && bt.ats_all.hit != null
          ? 'From opponent-adjusted scoring, then docked ' + Math.abs(bt.qb_out_cost || 0) + ' points for a starting quarterback ruled out, which is what that cost teams in past games. Against closing spreads this score picked the right side ' + fmtPct(bt.ats_all.hit) + ' of the time over ' + bt.ats_all.n + ' games, no better than a coin flip. Trust the market chance for game lines.'
          : 'From opponent-adjusted scoring. No injury adjustment is applied: across ' + ((bt && bt.absence_check && bt.absence_check.n) || 0) + ' team games missing 12 or more points of usual scoring, teams scored no differently against this rating than at full strength, so there was nothing measurable to dock. That is a limit of this measure, not proof a missing star does not matter, and the betting line often disagrees sharply.' + (bt && bt.winner_hit ? ' This score picked the winner ' + fmtPct(bt.winner_hit) + ' of the time over ' + bt.games + ' past games, and has never been tested against betting lines. Do not bet game lines off it.' : ''));
      }));
  }
  function statusChip(pl) {
    if (!pl.status) return null;
    return h('span', { class: 'status-chip' + (isOut(pl) ? ' out' : ''), title: pl.status_detail || null },
      pl.status + (pl.status_detail ? ' · ' + pl.status_detail : ''));
  }
  function lineCard(p) {
    return h('article', { class: 'pick' + (p.tag === 'value' ? ' is-value' : ''), id: 'pick-' + safeId(p.id) },
      h('div', { class: 'pick-head' }, h('h4', null, p.title), p.tag === 'value' ? h('span', { class: 'tag good' }, 'Value') : null),
      h('div', { class: 'stats' },
        h('div', null, h('span', { class: 'k' }, 'Market chance'), h('span', { class: 'v num' }, fmtPct(p.p, 1))),
        h('div', null, h('span', { class: 'k' }, p.n < 2 ? 'Listed' : 'Best price'), h('span', { class: 'v num' }, fmtAm(p.best.am)), h('span', { class: 's' }, p.best.title)),
        h('div', null, h('span', { class: 'k' }, 'Fair'), h('span', { class: 'v num' }, fmtAm(p.fairAm)), h('span', { class: 's' }, p.n < 2 ? 'one source' : p.n + ' books'))),
      b365Block(p));
  }
  function calcState(r) {
    return calc[r.id] || { line: r.ref, side: r.shift >= 0 ? 'over' : 'under', am: null };
  }
  function calibOffset(stat) {
    var c = st.docs[st.sport] && st.docs[st.sport].calibration;
    return (c && c[stat] && c[stat].applied) || 0;
  }
  function calcOut(r) {
    var c = calcState(r);
    // same correction the bet list uses, so a hand-typed line is judged on the same basis
    var po = Math.min(Math.max(pOver(r.cv, r.x.proj, c.line) - calibOffset(r.k), 0.01), 0.99);
    var p = c.side === 'over' ? po : 1 - po;
    var out = [h('span', { class: 'pct' }, fmtPct(p)), h('span', null, 'chance of ' + c.side + ' ' + c.line + ' · fair odds ' + fmtAm(PB.probToAm(Math.min(Math.max(p, 0.01), 0.99))))];
    if (r.market && r.market.point === c.line) out.push(h('span', { class: 'hint' }, 'Market says ' + fmtPct(c.side === 'over' ? r.market.p : 1 - r.market.p) + '.'));
    if (c.am) {
      var e = PB.evalPrice(p, c.am, Number(settings.bankroll) || 0, Number(settings.kelly) || 0.25, 0.02);
      if (e) out.push(h('span', { class: 'b365-words' }, [h('span', { class: 'b365-price' }, 'At ' + fmtAm(c.am) + ' '),
        e.ev > 0.15 ? h('span', { class: 'chip flat' }, 'Check line') : evChip(e.ev, 0.04), ' ',
        e.ev > 0.15 ? 'The stats and this price are far apart. Books see injuries and roles first, so treat this as a flag, not an edge.'
          : e.ev >= 0.04 ? 'The stats like this price. Suggested stake $' + e.stake + '.' : e.ev > 0 ? 'A small lean, under the 4% bar for props.' : 'No edge at this price.']));
    } else out.push(h('span', { class: 'hint' }, 'Add the bet365 price for value and a stake.'));
    return out;
  }
  function playerCard(pl, G) {
    var rows = G.rows.filter(function (r) { return r.pl.id === pl.id; });
    var selKey = st.statSel[pl.id] && rows.some(function (r) { return r.k === st.statSel[pl.id]; }) ? st.statSel[pl.id] : rows[0].k;
    var r = rows.filter(function (x) { return x.k === selKey; })[0];
    var c = calcState(r), sid = safeId(r.id), outEl;
    function save(patch) {
      c = Object.assign({}, c, patch, { t: Date.now() }); calc[r.id] = c; store.set('calc', calc);
      outEl.textContent = ''; append(outEl, calcOut(r));
    }
    var lineInput = h('input', { class: 'lineinput', id: 'line-' + sid, type: 'number', step: '0.5', min: '0', inputmode: 'decimal', value: String(c.line) });
    lineInput.addEventListener('input', function () { var v = parseFloat(lineInput.value); if (isFinite(v) && v >= 0) save({ line: v }); });
    var sideSeg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Side' }, ['over', 'under'].map(function (sv) {
      var b = h('button', { type: 'button', class: c.side === sv ? 'on' : null }, sv === 'over' ? 'Over' : 'Under');
      b.addEventListener('click', function () { save({ side: sv }); Array.prototype.forEach.call(sideSeg.children, function (x) { x.className = x === b ? 'on' : ''; }); });
      return b;
    }));
    var price = priceEntry('price-' + sid, { sign: c.am ? (c.am > 0 ? '+' : '-') : '-', digits: c.am ? String(Math.abs(c.am)) : '' }, function (sign, digits) {
      var n = parseInt(digits, 10); save({ am: digits && n >= 100 ? (sign === '+' ? n : -n) : null });
    });
    outEl = h('div', { class: 'calc-out', 'aria-live': 'polite' }, calcOut(r));
    return h('article', { class: 'player', id: 'player-' + safeId(pl.id) },
      h('div', { class: 'player-head' }, h('span', { class: 'kind' }, pl.pos), h('h4', null, pl.name), statusChip(pl)),
      rows.length > 1 ? h('div', { class: 'statchips' }, rows.map(function (x) {
        return h('button', { type: 'button', class: x.k === selKey ? 'on' : null, onclick: function () { st.statSel[pl.id] = x.k; render(); } },
          x.label.replace('points + rebounds + assists', 'pts+reb+ast'));
      })) : null,
      h('div', { class: 'projline' },
        h('div', null, h('span', { class: 'k' }, 'Projection'), h('span', { class: 'v big num' }, fmtNum(r.x.proj)), h('span', { class: 's' }, 'usually ' + fmtNum(r.usual))),
        h('div', null, h('span', { class: 'k' }, 'Adjustment'), h('span', { class: 'v' }, h('span', { class: 'chip ' + (r.shift > 0.015 ? 'good' : r.shift < -0.015 ? 'bad' : 'flat') }, fmtEV(r.shift))),
          h('span', { class: 's' }, 'vs ' + pl.opp + ((r.x.absent_lift || 0) >= 0.02 ? (st.sport === 'nba' ? ', short rotation' : ', players out') : ''))),
        h('div', null, h('span', { class: 'k' }, r.market ? 'Posted' : 'Typical'), h('span', { class: 'v num' }, String(r.ref)), h('span', { class: 's' }, 'avg ' + fmtNum(r.x.avg)))),
      isOut(pl) ? h('p', { class: 'outwarn' }, pl.status === 'Missed last game'
        ? 'He sat out his team’s last game. These numbers assume he plays.'
        : 'Ruled ' + pl.status.toLowerCase() + '. These numbers assume he plays, so treat them as void unless that changes.') : null,
      h('div', { class: 'calc' },
        h('div', { class: 'field' }, h('label', { for: 'line-' + sid }, 'bet365 line'), lineInput),
        h('div', { class: 'field' }, h('label', null, 'Side'), sideSeg),
        h('div', { class: 'field' }, h('label', { for: 'price-' + sid }, 'Price'), price),
        outEl),
      toggle('pl' + r.id, function () {
        return [h('p', { class: 'lean-why' }, why(r)), h('p', { class: 'fine' }, 'Last games: ' + r.x.last5.join(', ') + '.')];
      }));
  }
  function dvpTable(abbr) {
    var doc = st.docs[st.sport], n = cur().nTeams;
    var rows = doc.defense.filter(function (d) { return d.team === abbr; });
    if (!rows.length) return h('p', { class: 'empty-line' }, 'No read on this defense yet.');
    var order = Object.keys(doc.stats), posOrder = ['QB', 'RB', 'WR', 'TE', 'G', 'F', 'C'];
    rows.sort(function (a, b) { return order.indexOf(a.stat) - order.indexOf(b.stat) || posOrder.indexOf(a.pos) - posOrder.indexOf(b.pos); });
    return h('div', { class: 'tablewrap' }, h('table', { class: 'dvp' },
      h('thead', null, h('tr', null, h('th', null, 'Allowed to'), h('th', null, 'Stat'), h('th', null, 'vs usual'), h('th', null, 'Rank'))),
      h('tbody', null, rows.map(function (d) {
        var cls = d.factor >= 1.07 ? 'soft' : d.factor <= 0.93 ? 'tough' : '';
        return h('tr', null, h('th', null, POS[d.pos]), h('td', null, doc.stats[d.stat].label.replace('points + rebounds + assists', 'pts+reb+ast')),
          h('td', { class: 'num ' + cls }, fmtEV(d.factor - 1)), h('td', { class: 'num' }, d.rank ? ordinal(n - d.rank + 1) + ' most' : '—'));
      }))));
  }
  function weatherLine(G) {
    /* Conditions at the venue, shown as information. They are deliberately not in the projections
       -- see the note on the About page for what the testing found. */
    var w = G.s && G.s.weather;
    if (!w) return null;
    if (w.roofed) return h('p', { class: 'wx' }, h('span', { class: 'wx-ico' }, '\u2302'), 'Indoors \u00b7 weather is not a factor');
    var bits = [];
    if (w.wind != null) bits.push(Math.round(w.wind) + ' mph wind');
    if (w.rain != null) bits.push(w.rain >= 0.01 ? w.rain.toFixed(2) + '\u2033 rain an hour' : 'dry');
    if (!bits.length) return null;
    var rough = (w.wind != null && w.wind >= 15) || (w.rain != null && w.rain >= 0.05);
    return h('p', { class: 'wx' + (rough ? ' rough' : '') },
      h('span', { class: 'wx-ico' }, rough ? '\u26A0' : '\u2601'),
      bits.join(' \u00b7 '),
      h('span', { class: 'wx-note' }, rough ? ' \u2014 not in the numbers' : ''));
  }
  function renderGame(G) {
    var doc = st.docs[st.sport], out = [];
    out.push(h('button', { class: 'ghost back', type: 'button', onclick: function () { st.gameId = null; $('q').value = ''; render(); } }, '← ' + SPORTS[st.sport] + ', ' + fmtDay(G.day)));
    out.push(h('div', { class: 'matchup-head' },
      h('h2', null, short(G.away) + (st.sport === 'tennis' ? ' vs ' : ' at ') + short(G.home)),
      h('p', { class: 'pick-sub' }, fmtTime(G.time) + (G.s && G.s.week ? ' · Week ' + G.s.week : '') + (st.sport === 'tennis' && G.league ? ' · ' + G.league : '')),
      weatherLine(G)));
    if (st.error) out.push(h('div', { class: 'notice bad' }, st.error));
    var sb = scoreBox(G);
    if (sb) out.push(sb);
    var bets = G.bets || [];
    var far = (G.s && G.s.far_from_market) || [];
    out.push(h('section', { class: 'panel' }, h('h3', null, 'Best bets'),
      bets.length ? h('div', { class: 'bets' }, bets.slice(0, 5).map(function (b, i) { return betRow(b, i + 1); }))
        : h('p', { class: 'empty-line' }, noLines(G) ? 'No posted prop lines are loaded for this game, so there is nothing to bet against yet. Open a player below and type the bet365 line to get its chance.'
          : 'Nothing clears the bar in this game. The stats and the market agree, which is the usual case.'),
      far.length ? h('details', { class: 'fardet' }, h('summary', null, far.length + ' where the model is far from the books'),
        h('div', { class: 'rows' }, far.slice(0, 8).map(function (x) {
          return h('div', { class: 'recrow' },
            h('span', { class: 'row-main' }, h('span', { class: 'row-title' }, x.player + ' ' + x.side + ' ' + x.line + ' ' + x.label),
              h('span', { class: 'row-sub' }, 'books ' + fmtPct(x.ref) + ' \u00b7 stats ' + fmtPct(x.chance))),
            h('span', { class: 'tag warn' }, 'Not a bet'));
        })),
        h('p', { class: 'fine' }, 'Gaps this wide are almost always the model missing something the books already know, usually how much of a missing star\u2019s workload one player absorbs. They are shown for transparency and deliberately left out of the bets.')) : null));

    var lineCards = ['ml', 'spread', 'total'].map(function (type) {
      return G.picks.filter(function (p) { return p.type === type; }).sort(function (a, b) { return a.side - b.side; });
    }).filter(function (pair) { return pair.length === 2; });
    if (lineCards.length) {
      out.push(h('section', { class: 'panel' }, h('h3', null, 'Game lines'),
        h('p', { class: 'panel-sub' }, 'Type your bet365 price on any line to check it against fair.'),
        lineCards.map(function (pair) { return h('div', { class: 'cards two' }, pair.map(lineCard)); })));
    }
    if (G.s && doc) {
      var teams = [G.s.away_abbr, G.s.home_abbr], abbr = teams[st.teamTab] || teams[0];
      var pls = G.s.players.filter(function (p) { return p.team === abbr; });
      pls.sort(function (a, b) {
        function top(p) { return Math.max.apply(null, G.rows.filter(function (r) { return r.pl.id === p.id; }).map(function (r) { return r.x.proj / (r.k === 'pass_yds' ? 4 : 1); })); }
        if (isOut(a) !== isOut(b)) return isOut(a) ? 1 : -1;
        return top(b) - top(a);
      });
      var shown = st.showAllPlayers ? pls : pls.slice(0, 5);
      out.push(h('section', { class: 'panel', id: 'players' }, h('h3', null, 'Players'),
        h('div', { class: 'seg tabs', role: 'tablist' }, teams.map(function (t, i) {
          return h('button', { type: 'button', role: 'tab', class: i === st.teamTab ? 'on' : null, 'aria-selected': i === st.teamTab ? 'true' : 'false',
            onclick: function () { st.teamTab = i; st.showAllPlayers = false; render(); } }, short(i === 0 ? G.away : G.home));
        })),
        h('div', { class: 'cards' }, shown.map(function (p) { return playerCard(p, G); })),
        pls.length > shown.length ? h('button', { class: 'ghost wide', type: 'button', onclick: function () { st.showAllPlayers = true; render(); } }, 'Show all ' + pls.length) : null));
      out.push(h('section', { class: 'panel' }, h('h3', null, 'Defense vs position'),
        h('p', { class: 'panel-sub' }, 'Compared with what each opponent usually produces. Green helps the offense.'),
        h('div', { class: 'grid2' },
          h('div', null, h('p', { class: 'k' }, short(G.home) + ' defense'), dvpTable(G.s.home_abbr)),
          h('div', null, h('p', { class: 'k' }, short(G.away) + ' defense'), dvpTable(G.s.away_abbr)))));
    }
    return out;
  }
  function renderSearch() {
    var s = st.search;
    if (!s.hits.length) return [h('div', { class: 'empty' }, h('h3', null, 'No ' + SPORTS[st.sport] + ' matchup for “' + s.q + '”'),
      h('p', null, 'Only upcoming games are searchable. Check the spelling, or pick the right sport.'),
      h('button', { class: 'ghost', type: 'button', onclick: function () { st.search = null; $('q').value = ''; render(); } }, 'Back'))];
    return [h('h2', { class: 'sec' }, 'Matchups for “' + s.q + '”', h('span', { class: 'n' }, s.hits.length)),
      h('div', { class: 'games' }, s.hits.map(gameRow)),
      h('p', { class: 'status' }, h('button', { class: 'ghost', type: 'button',
        onclick: function () { st.search = null; $('q').value = ''; render(); } }, 'Clear search'))];
  }
  function openGame(id) {
    var G = cur().games.filter(function (g) { return g.id === id; })[0];
    if (!G) return;
    st.gameId = id; st.search = null; st.showAllPlayers = false;
    render();
    window.scrollTo(0, 0);
  }
  function openPlayer(r) {
    var G = r.G;
    st.gameId = G.id; st.search = null; st.showAllPlayers = true;
    st.teamTab = r.pl.team === G.s.home_abbr ? 1 : 0;
    st.statSel[r.pl.id] = r.k;
    render();
    var el = $('player-' + safeId(r.pl.id));
    if (el) { el.scrollIntoView({ block: 'center' }); el.classList.add('flash'); setTimeout(function () { el.classList.remove('flash'); }, 1600); }
  }
  function sideMatch(name, words) { var n = norm(name); return words.every(function (w) { return n.indexOf(ALIAS[w] || w) >= 0; }); }
  function runSearch(q) {
    q = (q || '').trim();
    if (!q) { st.search = null; st.gameId = null; render(); return; }
    var sides = norm(q.replace(/@/g, ' vs ')).split(/\s+(?:vs|v|at|versus|and)\s+/).map(function (s) { return s.split(' ').filter(Boolean); }).filter(function (a) { return a.length; });
    var hits = !sides.length ? [] : cur().games.filter(function (g) {
      if (sides.length >= 2) return (sideMatch(g.home, sides[0]) && sideMatch(g.away, sides[1])) || (sideMatch(g.away, sides[0]) && sideMatch(g.home, sides[1]));
      return sideMatch(g.home, sides[0]) || sideMatch(g.away, sides[0]);
    });
    if (hits.length === 1) openGame(hits[0].id);
    else { st.gameId = null; st.search = { q: q, hits: hits.slice(0, 12) }; render(); }
  }

  /* ---------- reference section ---------- */
  function renderBacktest() {
    var box = $('backtest');
    if (!box) return;
    box.textContent = '';
    ['nfl', 'nba'].forEach(function (sp) {
      var doc = st.docs[sp];
      if (!doc || !doc.backtest) return;
      var props = doc.backtest.props;
      append(box, h('div', { class: 'tablewrap' }, h('table', { class: 'bt' },
        h('caption', null, SPORTS[sp] + ': fitted on one season, checked on the next (' + Object.keys(props).reduce(function (a, k) { return a + props[k].n; }, 0).toLocaleString() + ' player games)'),
        h('thead', null, h('tr', null, h('th', null, 'Stat'), h('th', null, 'Avg miss'), h('th', null, 'Season-avg miss'), h('th', null, 'Easy matchups over'), h('th', null, 'Hard matchups over'), h('th', null, 'Said 60%, hit'))),
        h('tbody', null, Object.keys(props).map(function (k) {
          var v = props[k], c = v.calibration.filter(function (x) { return x.predicted > 0.56 && x.predicted < 0.66; })[0], m = v.matchup || {};
          return h('tr', null, h('th', null, v.label.replace('points + rebounds + assists', 'pts+reb+ast')), h('td', { class: 'num' }, fmtNum(v.mae_model)), h('td', { class: 'num' }, fmtNum(v.mae_season_avg)),
            h('td', { class: 'num' }, m.soft_hit != null ? fmtPct(m.soft_hit) : '—'), h('td', { class: 'num' }, m.tough_hit != null ? fmtPct(m.tough_hit) : '—'),
            h('td', { class: 'num' }, c ? fmtPct(c.actual) : '—'));
        })))));
    });
    var nba = st.docs.nba && st.docs.nba.backtest, nfl = st.docs.nfl && st.docs.nfl.backtest;
    if (nfl && nfl.props && nfl.props.rush_yds && nfl.props.rush_yds.short_rotation && nfl.props.rush_yds.short_rotation.actual_vs_base) {
      var f = nfl.props.rush_yds.short_rotation;
      append(box, h('p', { class: 'fine' }, 'Players out, NFL: in the ' + f.n + ' games where 12% or more of a backfield’s usual carries were ruled out, rushing came in ' +
        fmtEV(f.actual_vs_base - 1) + ' against the back’s usual number, against ' + fmtEV(f.full_vs_base - 1) + ' at full strength. Small sample, so the rushing lift is the least certain part.'));
    }
    if (nfl && nfl.games && nfl.games.qb_out_check && nfl.games.qb_out_check.qb_out_resid != null) {
      var q = nfl.games.qb_out_check;
      append(box, h('p', { class: 'fine' }, 'Quarterback out: across ' + q.n + ' team games, teams scored ' + q.qb_out_resid.toFixed(1) +
        ' points against the rating’s expectation, against ' + (q.qb_in_resid >= 0 ? '+' : '') + q.qb_in_resid.toFixed(1) + ' with their starter. The projected score now carries that.'));
    }
    if (nfl && nfl.props && nfl.props.rush_yds && nfl.props.rush_yds.game_script && nfl.props.rush_yds.game_script.favoured_vs_base != null) {
      var gs = nfl.props.rush_yds.game_script, ps = (nfl.props.pass_yds || {}).game_script;
      append(box, h('p', { class: 'fine' }, 'Game script, NFL: among the biggest favourites (' + gs.n_fav +
        ' games) backs ran ' + fmtEV(gs.favoured_vs_base - 1) + ' against their usual number, against ' +
        fmtEV(gs.underdog_vs_base - 1) + ' as big underdogs, so the spread sits in the rushing projection.' +
        (ps && ps.favoured_vs_base != null ? ' Passing is left almost untouched on purpose: favourites drop back less often but gain more per throw (7.6 yards an attempt against 6.5 for big underdogs), and the two cancel in yards, so the fitted weight there came out near zero.' : '')));
    }
    if (nba && nba.props && nba.props.points && nba.props.points.game_script && nba.props.points.game_script.decided_minutes_vs_base != null) {
      var ng = nba.props.points.game_script;
      append(box, h('p', { class: 'fine' }, 'Game script, NBA: on nights a game was expected to be decided by 12 or more (' +
        ng.n_decided.toLocaleString() + ' player games) rotation players ran ' + fmtEV(ng.decided_minutes_vs_base - 1) +
        ' against their minutes baseline, against ' + fmtEV(ng.close_minutes_vs_base - 1) + ' in close games. Points and pts+reb+ast carry that; ' +
        'on rebounds, assists and threes the effect changed sign between seasons, so it is left out there.'));
    }
    if (nba && nba.props && nba.props.points && nba.props.points.short_rotation) {
      var sr = nba.props.points.short_rotation;
      append(box, h('p', { class: 'fine' }, 'Players out, NBA: on nights missing 12% or more of a team’s usual minutes (' + sr.n.toLocaleString() +
        ' player games), scoring came in ' + fmtEV(sr.actual_vs_base - 1) + ' against each player’s usual number, against ' + fmtEV(sr.full_vs_base - 1) +
        ' at full strength. Team totals barely moved, so the lift goes to the players, not the team score.'));
    }
    if (!box.firstChild) append(box, h('p', { class: 'empty-line' }, 'Test results load with the data.'));
  }
  function shrinkChance(p, slope) {
    if (!slope || slope === 1) return p;
    var z = Math.log(p / (1 - p)) * slope;
    return 1 / (1 + Math.exp(-z));
  }
  function renderRecord() {
    var box = $('record');
    if (!box) return;
    box.textContent = '';
    var rc = st.record;
    if (!rc) { append(box, h('p', { class: 'empty-line' }, 'No record yet.')); return; }
    if (!rc.settled) {
      append(box, h('p', { class: 'fine' }, rc.open + ' bets are logged and waiting on results. Grades appear here once those games finish.'));
      return;
    }
    var pct = Math.min(100, Math.round(rc.settled / rc.needed * 100));
    append(box, h('div', { class: 'recsum' },
      h('div', null, h('span', { class: 'k' }, 'Graded'), h('span', { class: 'v big num' }, String(rc.settled))),
      h('div', null, h('span', { class: 'k' }, 'Said they\u2019d hit'), h('span', { class: 'v num' }, fmtPct(rc.predicted, 1))),
      h('div', null, h('span', { class: 'k' }, 'Actually hit'), h('span', { class: 'v num' }, fmtPct(rc.actual, 1)),
        h('span', { class: 's' }, 'range ' + fmtPct(rc.actual_low) + '\u2013' + fmtPct(rc.actual_high)))));
    append(box, h('div', { class: 'progress' }, h('span', { style: 'width:' + pct + '%' })));
    append(box, h('p', { class: 'fine' }, rc.settled < rc.needed
      ? rc.settled + ' of about ' + rc.needed + ' graded bets. Until then the record cannot tell a real edge from luck \u2014 the range above shows how wide the uncertainty still is.'
      : 'Past ' + rc.needed + ' graded bets, the gap between predicted and actual is worth acting on.'));
    var bands = (rc.bands || []).filter(function (b) { return b.n >= 10; });
    if (bands.length) {
      append(box, h('div', { class: 'tablewrap' }, h('table', { class: 'bt' },
        h('thead', null, h('tr', null, h('th', null, 'Confidence'), h('th', null, 'Bets'), h('th', null, 'Said'), h('th', null, 'Hit'))),
        h('tbody', null, bands.map(function (b) {
          return h('tr', null, h('th', null, Math.round(b.lo * 100) + '\u2013' + Math.round(Math.min(b.hi, 1) * 100) + '%'),
            h('td', { class: 'num' }, String(b.n)), h('td', { class: 'num' }, fmtPct(b.predicted)), h('td', { class: 'num' }, fmtPct(b.actual)));
        })))));
    }
    var oc = (st.meta && st.meta.outcomes) || null;
    var ocs = oc ? (oc.nba || oc.nfl) : null;
    if (ocs) {
      append(box, h('h3', { class: 'subsec' }, 'Learning from the record'));
      var parts = [];
      ['nba', 'nfl'].forEach(function (sp) {
        var o = oc[sp]; if (!o) return;
        if (o.active) {
          var was = 0.60, now = shrinkChance(was, o.applied);
          parts.push(h('div', { class: 'recrow' },
            h('span', { class: 'row-main' }, h('span', { class: 'row-title' }, SPORTS[sp] + ' \u00b7 correcting'),
              h('span', { class: 'row-sub' }, 'said ' + fmtPct(o.predicted) + ', hit ' + fmtPct(o.actual) + ' over ' + o.n + ' bets')),
            h('span', { class: 'num' }, fmtPct(was) + ' \u2192 ' + fmtPct(now)),
            h('span', { class: 'tag ' + (o.applied < 1 ? 'warn' : '') }, o.applied < 1 ? 'Shrinking' : 'As stated')));
        } else {
          parts.push(h('div', { class: 'recrow' },
            h('span', { class: 'row-main' }, h('span', { class: 'row-title' }, SPORTS[sp] + ' \u00b7 not yet'),
              h('span', { class: 'row-sub' }, o.n + ' graded, ' + o.needed + ' more before it corrects anything')),
            h('span', { class: 'num' }, ''),
            h('span', { class: 'tag' }, 'Dormant')));
        }
      });
      append(box, h('div', { class: 'rows' }, parts));
      append(box, h('p', { class: 'fine' }, 'Once there are enough graded bets, the stated chances are checked against what actually happened and pulled toward even money if they have been running ahead of themselves. Shrinking a chance also shrinks the claimed edge, so an overclaiming model stops finding bets rather than restating the same ones at new numbers. It can only ever shrink a chance, never raise one \u2014 a record running ahead of its claims is more likely a lucky stretch than a model being too modest.'));
    }
    if ((rc.by_day || []).length) {
      append(box, h('h3', { class: 'subsec' }, 'By night'));
      append(box, h('div', { class: 'rows' }, rc.by_day.map(function (d) {
        return h('div', { class: 'recrow' },
          h('span', { class: 'row-main' }, h('span', { class: 'row-title' }, fmtDay(d.date)),
            h('span', { class: 'row-sub' }, 'said ' + fmtPct(d.predicted))),
          h('span', { class: 'num' }, d.hit + ' of ' + d.n),
          h('span', { class: 'tag ' + (d.actual >= d.predicted ? 'good' : 'warn') }, fmtPct(d.actual)));
      })));
    }
    if ((rc.recent || []).length) {
      append(box, h('h3', { class: 'subsec' }, 'Every graded pick'));
      append(box, h('div', { class: 'rows' }, rc.recent.map(function (r) {
        return h('div', { class: 'recrow' },
          h('span', { class: 'row-main' }, h('span', { class: 'row-title' }, r.player + ' ' + r.side + ' ' + r.line + ' ' + r.label),
            h('span', { class: 'row-sub' }, fmtDay(r.date) + ' \u00b7 ' + SPORTS[r.sport] + ' \u00b7 said ' + fmtPct(r.chance))),
          h('span', { class: 'num' }, r.actual == null ? '\u2014' : fmtNum(r.actual)),
          h('span', { class: 'tag ' + (r.status === 'hit' ? 'good' : 'warn') }, r.status === 'hit' ? 'Hit' : 'Miss'));
      })));
    }
  }
  function renderCalibration() {
    var box = $('calib');
    if (!box) return;
    box.textContent = '';
    var any = false;
    ['nfl', 'nba'].forEach(function (sp) {
      var c = st.docs[sp] && st.docs[sp].calibration;
      if (!c || !Object.keys(c).length) return;
      any = true;
      var k0 = Object.keys(c)[0], n = c[k0].n || 0, off = c[k0].offset || 0, app = c[k0].applied || 0;
      append(box, h('p', { class: 'fine' }, SPORTS[sp] + ': against posted lines this model has read ' +
        Math.abs(off * 100).toFixed(1) + ' points ' + (off < 0 ? 'lower' : 'higher') + ' than the books, across ' + n +
        ' comparisons. ' + (Math.abs(app) < Math.abs(off) * 0.99
          ? Math.abs(app * 100).toFixed(1) + ' points of that is currently removed, rising to the full figure as more lines are compared.'
          : 'That gap is removed before anything is called an edge.')));
    });
    if (!any) append(box, h('p', { class: 'fine' }, 'No posted lines have been compared yet, so no correction is being applied.'));
  }
  function renderDataState() {
    var box = $('datastate');
    if (!box) return;
    box.textContent = '';
    var m = st.meta;
    append(box, h('span', null, m ? 'Data built ' + ago(m.updated) + '. ' + (m.odds_source === 'the-odds-api' ? 'Lines from The Odds API' + (m.credits_remaining != null ? ' (' + Math.round(m.credits_remaining) + ' credits left this month).' : '.') : 'No Odds API key set, so only the free NFL line source is loaded.') : 'Data status unavailable.'));
    if (m) {
      var src = null, sports = m.sports || {};
      ['nba', 'nfl'].forEach(function (sp) { if (sports[sp] && sports[sp].props_source) src = sports[sp].props_source; });
      append(box, h('span', null, m.propline_key
        ? (src === 'propline'
            ? 'PropLine key is set and prop lines are coming from it, so coverage is not limited by Odds API credits.'
            : 'PropLine key is set, but the last build still fell back to the Odds API. PropLine may have refused the key or returned nothing.')
        : 'No PropLine key is set, so prop lines come from the Odds API allowance and cover only a few games a day.'));
    }
    append(box, h('span', null, 'bet365 is not in any free feed, so its line and price are typed in by you.'));
    ['nfl', 'nba'].forEach(function (sp) {
      var d = st.docs[sp];
      if (!d || d.injury_report !== false) return;
      append(box, h('span', null, sp === 'nba'
        ? 'The NBA injury report did not load on the last build, so only players who missed their last game are flagged.'
        : 'No NFL injury report is filed for the upcoming week yet. Teams file it midweek, and the next build picks it up.'));
    });
  }

  var TABS = ['games', 'bets', 'record', 'about'];
  function setTab(t) {
    if (TABS.indexOf(t) < 0) return;
    st.tab = t;
    if (t !== 'games') { st.gameId = null; st.search = null; }
    window.scrollTo(0, 0);
    render();
  }

  function renderChrome() {
    Array.prototype.forEach.call($('sports').children, function (b) {
      var on = b.getAttribute('data-sport') === st.sport;
      b.className = on ? 'on' : ''; b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    Array.prototype.forEach.call($('tabs').children, function (b) {
      var on = b.getAttribute('data-tab') === st.tab;
      b.className = on ? 'on' : '';
      if (on) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current');
    });
    // the sport and date pickers only mean anything on the two slate tabs
    var slateTab = st.tab === 'games' || st.tab === 'bets';
    $('controls').hidden = !slateTab;
    TABS.forEach(function (t) {
      $('tab' + t.charAt(0).toUpperCase() + t.slice(1)).hidden = t !== st.tab;
    });
    var strip = $('dates'); strip.textContent = '';
    cur().days.slice(0, 14).forEach(function (d) {
      append(strip, h('button', { type: 'button', class: d.date === st.date && !st.gameId ? 'on' : null,
        onclick: function () { st.date = d.date; st.autoDate = false; st.gameId = null; st.search = null; render(); } },
        h('span', { class: 'd1' }, fmtDay(d.date)),
        h('span', { class: 'd2' }, d.n + (d.n === 1 ? ' game' : ' games'))));
    });
  }

  function render() {
    renderChrome();
    if ($('date')) $('date').value = st.date;
    var notice = $('notice');
    notice.textContent = '';
    if (st.meta && st.meta.snapshot) append(notice, h('div', { class: 'notice' }, h('b', null, 'Snapshot. '), 'Real games as of ' + fmtTime(st.meta.updated) + '. This copy does not update itself.'));
    else if (st.meta && Date.now() - new Date(st.meta.updated).getTime() > 6 * 3600000) append(notice, h('div', { class: 'notice bad' }, h('b', null, 'Data is ' + ago(st.meta.updated).replace(' ago', '') + ' old. '), 'The scheduled update may have stopped.'));

    if (st.tab === 'games') {
      var view = $('view'); view.textContent = '';
      var G = currentGame();
      if (st.loading) append(view, h('p', { class: 'empty-line' }, 'Loading\u2026'));
      else append(view, G ? renderGame(G) : st.search ? renderSearch() : renderSlate());
    } else if (st.tab === 'bets') {
      var bv = $('betsView'); bv.textContent = '';
      append(bv, st.loading ? h('p', { class: 'empty-line' }, 'Loading\u2026') : renderBets());
    } else if (st.tab === 'record') {
      renderRecord(); renderCalibration(); renderBacktest();
    } else {
      renderDataState();
    }
  }

  function init() {
    $('tabs').addEventListener('click', function (e) {
      var b = e.target.closest ? e.target.closest('[data-tab]') : null;
      if (b) setTab(b.getAttribute('data-tab'));
    });
    $('sports').addEventListener('click', function (e) {
      var s = e.target.getAttribute && e.target.getAttribute('data-sport');
      if (!s || s === st.sport) return;
      $('q').value = ''; st.autoDate = true; st.date = dateStr(new Date()); show(s);
    });
    $('date').addEventListener('change', function (e) { if (e.target.value) { st.date = e.target.value; st.autoDate = false; st.gameId = null; st.search = null; $('q').value = ''; render(); } });
    $('searchForm').addEventListener('submit', function (e) {
      e.preventDefault(); $('q').blur(); st.tab = 'games'; runSearch($('q').value);
    });
    $('q').addEventListener('search', function (e) { if (!e.target.value) runSearch(''); });
    $('bankroll').value = settings.bankroll; $('kelly').value = String(settings.kelly);
    $('setupForm').addEventListener('submit', function (e) {
      e.preventDefault();
      settings.bankroll = Math.max(0, Number($('bankroll').value) || 0); settings.kelly = Number($('kelly').value) || 0.25;
      store.set('settings2', settings); $('saved').textContent = 'Saved.'; setTimeout(function () { $('saved').textContent = ''; }, 2500); render();
    });
    $('clear365').addEventListener('click', function () { b365 = {}; calc = {}; store.set('b365', b365); store.set('calc', calc); render(); $('saved').textContent = 'Entries cleared.'; });
    getJSON('data/meta.json').then(function (m) { st.meta = m; render(); }).catch(function () { /* optional */ });
    getJSON('data/record.json').then(function (r) { st.record = r; renderRecord(); }).catch(function () { /* optional */ });
    show('nfl').then(function () { loadSport('nba').then(renderBacktest).catch(function () { /* optional */ }); });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
