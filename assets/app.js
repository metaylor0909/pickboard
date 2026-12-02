/* Pick Board: reads the data files the pipeline publishes, then renders slates, matchups and calculators. */
(function () {
  'use strict';
  var PB = window.PB;
  var SPORTS = { nfl: 'NFL', nba: 'NBA', mlb: 'MLB', tennis: 'Tennis' };
  var KIND = { ml: 'Moneyline', spread: 'Spread', total: 'Total', prop: 'Prop' };
  var POS = { QB: 'quarterbacks', RB: 'running backs', WR: 'wide receivers', TE: 'tight ends', G: 'guards', F: 'forwards', C: 'centers' };
  var MIN_DEF_GAMES = { nfl: 6, nba: 10 };
  /* smallest projection for a player to appear in the lean lists: props are only posted for real roles */
  var LEAN_MIN = { pass_yds: 150, rush_yds: 30, rec_yds: 25, receptions: 3, points: 10, rebounds: 4, assists: 3, threes: 1.5, pra: 16 };
  var ALIAS = { jags: 'jaguars', niners: '49ers', pats: 'patriots', bucs: 'buccaneers', sixers: '76ers', cavs: 'cavaliers',
    mavs: 'mavericks', wolves: 'timberwolves', dbacks: 'diamondbacks', philly: 'philadelphia', pack: 'packers', blazers: 'trail blazers' };

  var store = {
    get: function (k, d) { try { var v = localStorage.getItem('pickboard.' + k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } },
    set: function (k, v) { try { localStorage.setItem('pickboard.' + k, JSON.stringify(v)); } catch (e) { /* storage is optional */ } }
  };
  var settings = Object.assign({ bankroll: 1000, kelly: 0.25 }, store.get('settings2', {}));
  var b365 = store.get('b365', {});      // game-line prices typed in by the user
  var calc = store.get('calc', {});      // prop line + side + price typed in by the user
  (function prune() {
    var cut = Date.now() - 14 * 86400000;
    [b365, calc].forEach(function (o) { Object.keys(o).forEach(function (k) { if (!o[k] || o[k].t < cut) delete o[k]; }); });
  })();

  function pad(n) { return n < 10 ? '0' + n : '' + n; }
  function dateStr(d) { return d.getFullYear() + '-' + pad(d.getMonth() + 1) + '-' + pad(d.getDate()); }

  var st = { sport: 'nfl', date: dateStr(new Date()), docs: {}, odds: {}, meta: null, prepared: {}, loading: true, error: null,
    gameId: null, search: null, lean: 'over', teamTab: 0, statSel: {}, showAllPlayers: false, index: {}, autoDate: true };

  /* ---------- helpers ---------- */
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
  function fmtPct(p, d) { return (p * 100).toFixed(d == null ? 1 : d) + '%'; }
  function fmtEV(e) { return (e >= 0 ? '+' : '−') + Math.abs(e * 100).toFixed(1) + '%'; }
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
  function gameName(g) { return short(g.away) + (st.sport === 'tennis' ? ' vs ' : ' @ ') + short(g.home); }
  function ordinal(n) { var s = ['th', 'st', 'nd', 'rd'], v = n % 100; return n + (s[(v - 20) % 10] || s[v] || s[0]); }

  /* ---------- stats math (mirrors the pipeline) ---------- */
  function bucket(cv, proj) { var b = 0; while (b < cv.edges.length && cv.edges[b] < proj) b++; return b; }
  function pOver(cv, proj, line) {
    if (!(proj > 0)) return null;
    var i, n = 0;
    if (cv.nb_k) {                       /* small whole-number stats: negative binomial around the projection */
      var k = cv.nb_k, p = Math.pow(k / (k + proj), k), cdf = p, top = Math.floor(line);
      for (i = 0; i < top; i++) { p = p * (i + k) / (i + 1) * proj / (k + proj); cdf += p; }
      return Math.min(Math.max(1 - cdf, 0), 1);
    }
    var c = cv.curves[bucket(cv, proj)];
    for (i = 0; i < c.length; i++) if (Math.round(c[i] * proj) > line) n++;
    return n / c.length;
  }
  function midLine(cv, proj) {
    /* the half-point line a matchup-blind projection splits most evenly */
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
          G.rows.push({ id: G.id + '|' + pl.id + '|' + k, G: G, pl: pl, k: k, x: x, usual: neutral, sidelined: side, label: doc.stats[k].label, shift: x.proj / neutral - 1, typical: typical,
            ref: ref, refKind: mk ? 'market' : 'typical', pOver: pOver(cv, x.proj, ref), pBefore: mk ? mk.p : pOver(cv, neutral, ref), market: mk, cv: cv });
        });
      });
    });
    var days = {}, order = [];
    games.forEach(function (G) { if (!days[G.day]) { days[G.day] = 0; order.push(G.day); } days[G.day]++; });
    var nBooks = 0;
    (od.events || []).forEach(function (ev) { nBooks = Math.max(nBooks, (ev.bookmakers || []).length); });
    return { games: games, days: order.map(function (d) { return { date: d, n: days[d] }; }), nBooks: nBooks, oddsSource: od.source || null, oddsAt: od.fetched_at || null,
      nTeams: sport === 'nfl' ? 32 : 30 };
  }
  function cur() { return st.prepared[st.sport] || { games: [], days: [], nBooks: 0 }; }
  function slateGames() { return cur().games.filter(function (g) { return g.day === st.date; }); }
  function currentGame() { return st.gameId ? cur().games.filter(function (g) { return g.id === st.gameId; })[0] : null; }
  function reindex() {
    st.index = {};
    cur().games.forEach(function (G) { G.picks.concat(G.propPicks).forEach(function (p) { st.index[p.id] = p; }); G.rows.forEach(function (r) { st.index[r.id] = r; }); });
  }
  async function show(sport) {
    st.sport = sport; st.gameId = null; st.search = null; st.loading = true; st.error = null; st.showAllPlayers = false;
    render();
    try { await loadSport(sport); } catch (e) { st.error = 'Could not load the ' + SPORTS[sport] + ' data.'; }
    var p = cur();
    if (st.autoDate && p.days.length && !p.days.some(function (d) { return d.date === st.date; })) {
      var today = dateStr(new Date()), next = p.days.filter(function (d) { return d.date >= today; })[0] || p.days[p.days.length - 1];
      st.date = next.date;
    }
    st.loading = false; reindex(); render();
  }

  /* ---------- matchup words ---------- */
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
  function why(r) {
    var a = whyAbsence(r);
    return a ? whyMatchup(r) + ' ' + a : whyMatchup(r);
  }
  function isOut(pl) { return /\bout\b|doubtful|missed/i.test(pl.status || ''); }
  function statusChip(pl) {
    if (!pl.status) return null;
    return h('span', { class: 'status-chip' + (isOut(pl) ? ' out' : ''), title: pl.status_detail || null },
      pl.status + (pl.status_detail ? ' \u00b7 ' + pl.status_detail : ''));
  }
  function evChip(ev, thr, small) {
    var cls = ev >= thr ? 'good' : ev >= -0.01 ? 'flat' : 'bad';
    return h('span', { class: 'chip ' + cls + (small ? ' sm' : '') }, fmtEV(ev));
  }
  function panel(title, sub, body, id) {
    return h('section', { class: 'panel', id: id || null }, h('h3', null, title), sub ? h('p', { class: 'panel-sub' }, sub) : null, body);
  }

  /* ---------- stat leans ---------- */
  function leanRows(games, side, n) {
    var min = MIN_DEF_GAMES[st.sport] || 6, rows = [];
    games.forEach(function (G) {
      G.rows.forEach(function (r) {
        if (isOut(r.pl) || r.x.opp_games < min || r.pOver == null || r.x.proj < (LEAN_MIN[r.k] || 0)) return;
        r.lift = r.pOver - r.pBefore;
        if (side === 'over' ? (r.shift > 0.01 && r.lift > 0.005) : (r.shift < -0.01 && r.lift < -0.005)) rows.push(r);
      });
    });
    rows.sort(function (a, b) { return side === 'over' ? b.lift - a.lift : a.lift - b.lift; });
    var seen = {}, out = [];
    rows.forEach(function (r) { var k = r.pl.id + (r.k === 'pra' ? 'points' : r.k === 'receptions' ? 'rec_yds' : r.k); if (seen[k] || out.length >= n) return; seen[k] = 1; out.push(r); });
    return out;
  }
  function leanRow(r, side) {
    var p = side === 'over' ? r.pOver : 1 - r.pOver;
    return h('button', { class: 'lean', type: 'button', onclick: function () { openGame(r.G.id, r); } },
      h('span', { class: 'lean-main' },
        h('span', { class: 'row-title' }, r.pl.name + ' ' + side + ' ' + r.ref + ' ' + r.label, ' ', statusChip(r.pl)),
        h('span', { class: 'row-sub' }, r.pl.team + (st.sport === 'nfl' || st.sport === 'nba' ? ' vs ' : ' ') + r.pl.opp + ' · ' + fmtTime(r.G.time) + ' · projects ' + fmtNum(r.x.proj) + ', usually ' + fmtNum(r.usual)),
        h('span', { class: 'lean-why' }, why(r))),
      h('span', { class: 'lean-num' },
        h('span', { class: 'pct' }, fmtPct(p, 0)),
        h('span', { class: 'row-sub' }, (r.refKind === 'market' ? 'market ' : 'was ') + fmtPct(side === 'over' ? r.pBefore : 1 - r.pBefore, 0) + (r.refKind === 'market' ? '' : ' before adjustments'))));
  }
  function leanPanel(games, n) {
    var rows = leanRows(games, st.lean, n);
    var anyMarket = games.some(function (G) { return G.propPicks.length; });
    return panel('Matchup leans', anyMarket ? 'Stats chance at the posted line, next to the market’s own chance.'
      : 'Players whose opponent moves their chance the most. The chance is against a typical line, so type the real bet365 line on the matchup page to check it.',
      [h('div', { class: 'toolbar' }, h('div', { class: 'seg small', role: 'group', 'aria-label': 'Lean' }, [['over', 'Lean over'], ['under', 'Lean under']].map(function (o) {
        return h('button', { type: 'button', class: st.lean === o[0] ? 'on' : null, 'aria-pressed': st.lean === o[0] ? 'true' : 'false', onclick: function () { st.lean = o[0]; render(); } }, o[1]);
      }))),
      rows.length ? h('div', { class: 'rows' }, rows.map(function (r) { return leanRow(r, st.lean); }))
        : h('p', { class: 'empty-line' }, 'No clear matchup leans on this slate yet. Defenses need a few games before a read is shown.')]);
  }

  /* ---------- game lines ---------- */
  function mlFav(G) {
    var ml = G.picks.filter(function (p) { return p.type === 'ml'; }).sort(function (a, b) { return b.p - a.p; })[0];
    return ml || null;
  }
  function lineText(G) {
    var sps = G.picks.filter(function (p) { return p.type === 'spread'; });
    var sp = sps.filter(function (p) { return p.side === (p.point < 0 ? 1 : 0); })[0] || sps[0];
    var to = G.picks.filter(function (p) { return p.type === 'total'; })[0];
    var bits = [];
    if (sp) bits.push(sp.title);
    if (to) bits.push('total ' + to.point);
    return bits.join(' · ');
  }
  function leanText(G) {
    var m = G.s && G.s.model;
    if (!m) return null;
    return short(G.away) + ' ' + m.away_pts.toFixed(1) + ', ' + short(G.home) + ' ' + m.home_pts.toFixed(1);
  }
  function gameRow(G) {
    var fav = mlFav(G);
    return h('button', { class: 'gamerow', type: 'button', onclick: function () { openGame(G.id); } },
      h('span', null, h('span', { class: 'row-title' }, gameName(G)), h('span', { class: 'row-sub' }, fmtTime(G.time))),
      h('span', null, h('span', { class: 'num' }, lineText(G) || 'No line yet'), h('span', { class: 'row-sub' }, fav ? short(fav.title.replace(' to win', '')) + ' ' + fmtPct(fav.p, 0) + ' by the market' : 'market line')),
      h('span', null, h('span', { class: 'num' }, leanText(G) || '—'), h('span', { class: 'row-sub' }, 'stats score')));
  }

  /* ---------- market pick card with bet365 price ---------- */
  function evalB365(p) {
    var ent = b365[p.id];
    return ent ? PB.evalPrice(p.p, ent.am, Number(settings.bankroll) || 0, Number(settings.kelly) || 0.25, 0.02) : null;
  }
  function priceWords(ev, thr, stake, fairAm) {
    if (ev > 0.12) return 'That is far from fair (' + fmtAm(fairAm) + '). Check that bet365 shows this exact line.';
    if (ev >= thr) return 'Value at bet365. Suggested stake $' + stake + '.';
    if (ev > 0) return 'Slightly better than fair, under the ' + (thr * 100).toFixed(0) + '% value bar. Stake no more than $' + stake + '.';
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
  function pickCard(p, G) {
    var sid = safeId(p.id), ent = b365[p.id], out;
    var single = p.n < 2;
    var entry = priceEntry('b365-' + sid, { sign: ent ? (ent.am > 0 ? '+' : '-') : (p.fairAm > 0 ? '+' : '-'), digits: ent ? String(Math.abs(ent.am)) : '' }, function (sign, digits) {
      var n = parseInt(digits, 10);
      if (digits && n >= 100) b365[p.id] = { am: sign === '+' ? n : -n, t: Date.now() }; else delete b365[p.id];
      store.set('b365', b365);
      out.textContent = '';
      append(out, digits && !(n >= 100) ? h('span', { class: 'hint' }, 'American odds are 100 or higher, such as 110 or 250.') : b365Line(p));
    });
    out = h('div', { class: 'b365-out', 'aria-live': 'polite' }, b365Line(p));
    return h('article', { class: 'pick' + (p.tag === 'value' ? ' is-value' : ''), id: 'pick-' + sid },
      h('div', { class: 'pick-head' }, h('span', { class: 'kind' }, KIND[p.type]), h('h4', null, p.title), p.tag === 'value' ? h('span', { class: 'tag good' }, 'Value') : null),
      h('div', { class: 'stats' },
        h('div', null, h('span', { class: 'k' }, 'Market chance'), h('span', { class: 'v big num' }, fmtPct(p.p)), h('span', { class: 's num' }, 'fair odds ' + fmtAm(p.fairAm))),
        h('div', null, h('span', { class: 'k' }, single ? 'Listed price' : 'Best price'), h('span', { class: 'v num' }, fmtAm(p.best.am)), h('span', { class: 's' }, p.best.title)),
        h('div', null, h('span', { class: 'k' }, single ? 'Books' : 'Value at best price'), h('span', { class: 'v' }, single ? '1' : evChip(p.evBest, p.thr)),
          h('span', { class: 's' }, single ? 'one line source, rougher fair price' : p.n + ' books'))),
      h('div', { class: 'b365' }, h('label', { for: 'b365-' + sid }, 'Your bet365 price'), entry, out));
  }

  /* ---------- player card with line calculator ---------- */
  function calcState(r) {
    var c = calc[r.id];
    return c || { line: r.ref, side: r.shift >= 0 ? 'over' : 'under', am: null };
  }
  function calcOut(r) {
    var c = calcState(r), po = pOver(r.cv, r.x.proj, c.line);
    var p = c.side === 'over' ? po : 1 - po;
    var out = [h('span', { class: 'pct' }, fmtPct(p, 0)), h('span', null, 'stats chance of ' + c.side + ' ' + c.line + ' · fair odds ' + fmtAm(PB.probToAm(Math.min(Math.max(p, 0.01), 0.99))))];
    if (r.market && r.market.point === c.line) out.push(h('span', { class: 'hint' }, 'Market chance ' + fmtPct(c.side === 'over' ? r.market.p : 1 - r.market.p, 0) + '.'));
    if (c.am) {
      var e = PB.evalPrice(p, c.am, Number(settings.bankroll) || 0, Number(settings.kelly) || 0.25, 0.02);
      if (e) {
        out.push(h('span', { class: 'b365-words' }, [h('span', { class: 'b365-price' }, 'At ' + fmtAm(c.am) + ' '), e.ev > 0.15 ? h('span', { class: 'chip flat' }, 'Check line') : evChip(e.ev, 0.04), ' ',
          e.ev > 0.15 ? 'The stats and this price are far apart. Books see injuries and roles first, so treat this as a flag, not an edge.'
            : e.ev >= 0.04 ? 'The stats like this price. Suggested stake $' + e.stake + '.' : e.ev > 0 ? 'A small lean by the stats, under the 4% bar for props.' : 'No edge by the stats at this price.']));
      }
    } else out.push(h('span', { class: 'hint' }, 'Add the bet365 price to see value and a stake.'));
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
    var sideSeg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Side' }, ['over', 'under'].map(function (s) {
      var b = h('button', { type: 'button', class: c.side === s ? 'on' : null }, s === 'over' ? 'Over' : 'Under');
      b.addEventListener('click', function () { save({ side: s }); Array.prototype.forEach.call(sideSeg.children, function (x) { x.className = x === b ? 'on' : ''; }); });
      return b;
    }));
    var price = priceEntry('price-' + sid, { sign: c.am ? (c.am > 0 ? '+' : '-') : '-', digits: c.am ? String(Math.abs(c.am)) : '' }, function (sign, digits) {
      var n = parseInt(digits, 10); save({ am: digits && n >= 100 ? (sign === '+' ? n : -n) : null });
    });
    outEl = h('div', { class: 'calc-out', 'aria-live': 'polite' }, calcOut(r));
    var mx = Math.max.apply(null, r.x.last5.concat([r.x.proj, 1]));
    return h('article', { class: 'player', id: 'player-' + safeId(pl.id) },
      h('div', { class: 'player-head' }, h('span', { class: 'kind' }, pl.pos), h('h4', null, pl.name), statusChip(pl)),
      rows.length > 1 ? h('div', { class: 'statchips' }, rows.map(function (x) {
        return h('button', { type: 'button', class: x.k === selKey ? 'on' : null, onclick: function () { st.statSel[pl.id] = x.k; render(); } }, x.label.replace('points + rebounds + assists', 'pts + reb + ast'));
      })) : h('div', { class: 'statchips' }, h('button', { type: 'button', class: 'on' }, r.label)),
      h('div', { class: 'projline' },
        h('div', null, h('span', { class: 'k' }, 'Projection'), h('span', { class: 'v big num' }, fmtNum(r.x.proj)), h('span', { class: 's' }, 'usually ' + fmtNum(r.usual))),
        h('div', null, h('span', { class: 'k' }, 'Adjustment'), h('span', { class: 'v' }, h('span', { class: 'chip ' + (r.shift > 0.015 ? 'good' : r.shift < -0.015 ? 'bad' : 'flat') }, fmtEV(r.shift))),
          h('span', { class: 's' }, 'vs ' + pl.opp + ((r.x.absent_lift || 0) >= 0.02 ? (st.sport === 'nba' ? ', short rotation' : ', players out') : ''))),
        h('div', null, h('span', { class: 'k' }, r.market ? 'Posted line' : 'Typical line'), h('span', { class: 'v num' }, String(r.ref)), h('span', { class: 's' }, 'season avg ' + fmtNum(r.x.avg)))),
      isOut(pl) ? h('p', { class: 'outwarn' }, pl.status === 'Missed last game'
        ? 'He sat out his team\u2019s last game. These numbers assume he plays tonight.'
        : 'Ruled ' + pl.status.toLowerCase() + '. These numbers assume he plays, so treat them as void unless that changes.') : null,
      h('p', { class: 'lean-why' }, why(r)),
      h('div', null,
        h('div', { class: 'bars', 'aria-hidden': 'true' }, r.x.last5.map(function (v) { return h('span', { class: v > c.line ? 'hi' : null, style: 'height:' + Math.max(4, Math.round(v / mx * 100)) + '%' }); })),
        h('div', { class: 'barlabels' }, r.x.last5.map(function (v) { return h('span', null, String(v)); })),
        h('p', { class: 'fine' }, 'Last ' + r.x.last5.length + ' games, oldest first.')),
      h('div', { class: 'calc' },
        h('div', { class: 'field' }, h('label', { for: 'line-' + sid }, 'bet365 line'), lineInput),
        h('div', { class: 'field' }, h('label', null, 'Side'), sideSeg),
        h('div', { class: 'field' }, h('label', { for: 'price-' + sid }, 'Price'), price),
        outEl));
  }

  /* ---------- defense table ---------- */
  function dvpTable(abbr, sport) {
    var doc = st.docs[sport], n = cur().nTeams;
    var rows = doc.defense.filter(function (d) { return d.team === abbr; });
    if (!rows.length) return h('p', { class: 'empty-line' }, 'No read on this defense yet.');
    var order = Object.keys(doc.stats), posOrder = ['QB', 'RB', 'WR', 'TE', 'G', 'F', 'C'];
    rows.sort(function (a, b) { return order.indexOf(a.stat) - order.indexOf(b.stat) || posOrder.indexOf(a.pos) - posOrder.indexOf(b.pos); });
    return h('div', { class: 'tablewrap' }, h('table', { class: 'dvp' },
      h('thead', null, h('tr', null, h('th', null, 'Allowed to'), h('th', null, 'Stat'), h('th', null, 'vs usual'), h('th', null, 'Rank'))),
      h('tbody', null, rows.map(function (d) {
        var cls = d.factor >= 1.07 ? 'soft' : d.factor <= 0.93 ? 'tough' : null;
        return h('tr', null, h('th', null, POS[d.pos]), h('td', null, doc.stats[d.stat].label.replace('points + rebounds + assists', 'pts + reb + ast')),
          h('td', { class: 'num ' + (cls || '') }, fmtEV(d.factor - 1)), h('td', { class: 'num' }, d.rank ? ordinal(n - d.rank + 1) + ' most' : '—'));
      }))));
  }

  /* ---------- views ---------- */
  function statusLine() {
    var p = cur(), doc = st.docs[st.sport], n = slateGames().length;
    var bits = [SPORTS[st.sport], fmtDay(st.date), n + (n === 1 ? ' game' : ' games')];
    if (doc) bits.push('stats through ' + (doc.through_week ? 'Week ' + doc.through_week : fmtDay(doc.through_date)));
    if (p.oddsSource) bits.push((p.oddsSource === 'the-odds-api' ? 'lines from ' + p.nBooks + ' books, ' : 'one free line source, ') + ago(p.oddsAt));
    return h('div', { class: 'status' }, h('span', { class: 'pill live' }, 'Real data'), h('span', { class: 'status-text' }, bits.join(' · ')));
  }
  function emptyState() {
    var p = cur(), box = h('div', { class: 'empty' }, h('h3', null, 'No ' + SPORTS[st.sport] + ' games on ' + fmtDay(st.date)));
    if (p.days.length) append(box, h('p', null, 'Pick a date above.'));
    else if (st.sport === 'mlb') append(box, h('p', null, 'MLB is out of season. Game lines return in spring, and the MLB stats model is not built yet.'));
    else if (st.sport === 'tennis') append(box, h('p', null, 'No tennis lines are loaded. They appear once an Odds API key is set and a covered tournament is on. Tennis has market prices only for now, no stats model.'));
    else append(box, h('p', null, 'No upcoming games are in the data yet.'));
    return box;
  }
  function renderSlate() {
    var games = slateGames(), out = [statusLine()];
    if (st.error) out.push(h('div', { class: 'notice bad' }, st.error));
    if (!games.length) { out.push(emptyState()); return out; }
    var hasStats = games.some(function (G) { return G.rows.length; });
    if (hasStats) out.push(leanPanel(games, 8));
    out.push(panel('Games', 'Tap a game for its lines, defenses and every player projection.', h('div', { class: 'rows' }, games.map(gameRow))));
    var picks = [];
    games.forEach(function (G) { picks = picks.concat(G.picks); });
    if (picks.length) {
      var likely = picks.filter(function (p) { return p.p >= 0.5; }).sort(function (a, b) { return b.p - a.p; }).slice(0, 5);
      var multi = cur().nBooks >= 3;
      var value = multi ? picks.slice().sort(function (a, b) { return b.evBest - a.evBest; }).slice(0, 5) : [];
      function row(p, i, metric) {
        var G = cur().games.filter(function (g) { return g.ev && g.ev.id === p.eventId; })[0];
        return h('button', { class: 'row', type: 'button', onclick: function () { openGame(G.id, null, p); } },
          h('span', { class: 'rank' }, i + 1),
          h('span', { class: 'row-main' }, h('span', { class: 'row-title' }, p.title), h('span', { class: 'row-sub' }, KIND[p.type] + ' · ' + gameName(G))),
          h('span', { class: 'row-num' }, h('span', { class: 'num' }, metric === 'p' ? fmtPct(p.p) : fmtAm(p.best.am)), h('span', { class: 'row-sub' }, metric === 'p' ? 'market chance' : p.best.title)),
          h('span', { class: 'row-ev' }, multi ? evChip(p.evBest, p.thr, true) : h('span', { class: 'chip flat sm' }, fmtAm(p.best.am))));
      }
      out.push(h('div', { class: 'grid2' },
        panel('Most likely game lines', 'Highest chance by the market. Likely is not the same as profitable.', h('div', { class: 'rows' }, likely.map(function (p, i) { return row(p, i, 'p'); }))),
        multi ? panel('Best value game lines', 'Where one book’s price beats the blended fair price.', h('div', { class: 'rows' }, value.map(function (p, i) { return row(p, i, 'best'); })))
          : panel('Best value', null, h('p', { class: 'empty-line' }, 'Price shopping needs several books. With one free line source, type your bet365 price on a game line to compare it with fair.'))));
    }
    return out;
  }
  function renderGame(G) {
    var doc = st.docs[st.sport], out = [];
    out.push(h('button', { class: 'ghost back', type: 'button', onclick: function () { st.gameId = null; $('q').value = ''; render(); } }, '← ' + SPORTS[st.sport] + ' slate for ' + fmtDay(G.day)));
    out.push(h('div', { class: 'matchup-head' }, h('span', { class: 'pill live' }, 'Real data'),
      h('h2', null, G.away, h('span', { class: 'at' }, st.sport === 'tennis' ? ' vs ' : ' at '), G.home),
      h('p', { class: 'pick-sub' }, fmtTime(G.time) + (G.s && G.s.week ? ' · Week ' + G.s.week : '') + (st.sport === 'tennis' && G.league ? ' · ' + G.league : ''))));
    var m = G.s && G.s.model, bt = doc && doc.backtest && doc.backtest.games;
    var lineCards = ['ml', 'spread', 'total'].map(function (type) {
      return G.picks.filter(function (p) { return p.type === type; }).sort(function (a, b) { return a.side - b.side; });
    }).filter(function (pair) { return pair.length === 2; });
    var leanBox = null;
    if (m) {
      var bits = [];
      if (m.p_home != null) bits.push(short(G.home) + ' win ' + fmtPct(m.p_home, 0));
      if (m.p_home_cover != null) bits.push(short(G.home) + ' cover ' + fmtPct(m.p_home_cover, 0));
      if (m.p_over != null) bits.push('over ' + fmtPct(m.p_over, 0));
      leanBox = h('div', { class: 'lean-box' }, h('span', { class: 'k' }, 'Stats score'),
        h('span', { class: 'score' }, short(G.away) + ' ' + m.away_pts.toFixed(1) + ', ' + short(G.home) + ' ' + m.home_pts.toFixed(1)),
        h('span', { class: 'statline' }, bits.map(function (b) { return h('span', null, b); })),
        h('p', { class: 'fine' }, st.sport === 'nfl' && bt && bt.ats_all && bt.ats_all.hit != null
          ? 'From opponent-adjusted scoring. Against closing spreads this score picked the right side ' + fmtPct(bt.ats_all.hit, 0) + ' of the time over ' + bt.ats_all.n + ' games, no better than a coin flip. Use it as context and trust the market chance for game lines.'
          : 'From opponent-adjusted scoring.' + (bt && bt.winner_hit ? ' It picked the winner ' + fmtPct(bt.winner_hit, 0) + ' of the time over ' + bt.games + ' past games, without being tested against betting lines.' : '')));
    }
    if (lineCards.length || leanBox) {
      out.push(panel('Game lines', lineCards.length ? null : 'No betting line is loaded for this game yet.',
        [leanBox, lineCards.map(function (pair) { return h('div', { class: 'cards two' }, pair.map(function (p) { return pickCard(p, G); })); })]));
    }
    if (G.s && doc) {
      out.push(panel('Defense vs position', 'How much each defense allows compared with what its opponents usually produce. Green helps the offense, red hurts it.',
        h('div', { class: 'grid2' },
          h('div', null, h('p', { class: 'k' }, short(G.home) + ' defense'), dvpTable(G.s.home_abbr, st.sport)),
          h('div', null, h('p', { class: 'k' }, short(G.away) + ' defense'), dvpTable(G.s.away_abbr, st.sport)))));
      out.push(leanPanel([G], 5));
      var teams = [G.s.away_abbr, G.s.home_abbr], abbr = teams[st.teamTab] || teams[0];
      var pls = G.s.players.filter(function (p) { return p.team === abbr; });
      pls.sort(function (a, b) {
        function top(p) { return Math.max.apply(null, G.rows.filter(function (r) { return r.pl.id === p.id; }).map(function (r) { return r.x.proj / (r.k === 'pass_yds' ? 4 : 1); })); }
        if (isOut(a) !== isOut(b)) return isOut(a) ? 1 : -1;
        return top(b) - top(a);
      });
      var shown = st.showAllPlayers ? pls : pls.slice(0, 6);
      out.push(panel('Player projections', 'Type the bet365 line and price to get the stats chance, value and a stake.', [
        h('div', { class: 'seg tabs', role: 'tablist' }, teams.map(function (t, i) {
          return h('button', { type: 'button', role: 'tab', class: i === st.teamTab ? 'on' : null, 'aria-selected': i === st.teamTab ? 'true' : 'false', onclick: function () { st.teamTab = i; st.showAllPlayers = false; render(); } }, short(i === 0 ? G.away : G.home));
        })),
        h('div', { class: 'cards' }, shown.map(function (p) { return playerCard(p, G); })),
        pls.length > shown.length ? h('button', { class: 'ghost wide', type: 'button', onclick: function () { st.showAllPlayers = true; render(); } }, 'Show all ' + pls.length + ' players') : null], 'players'));
    }
    return out;
  }
  function renderSearch() {
    var s = st.search;
    if (!s.hits.length) return [h('div', { class: 'empty' }, h('h3', null, 'No ' + SPORTS[st.sport] + ' matchup found for “' + s.q + '”'),
      h('p', null, 'Only upcoming games in the data can be found. Check the spelling, or pick the right sport above.'),
      h('button', { class: 'ghost', type: 'button', onclick: function () { st.search = null; $('q').value = ''; render(); } }, 'Back to the slate'))];
    return [panel('Matchups for “' + s.q + '”', null, h('div', { class: 'rows' }, s.hits.map(gameRow)))];
  }
  function openGame(id, row, pick) {
    var G = cur().games.filter(function (g) { return g.id === id; })[0];
    if (!G) return;
    st.gameId = id; st.search = null; st.showAllPlayers = !!row;
    if (row) { st.teamTab = row.pl.team === G.s.home_abbr ? 1 : 0; st.statSel[row.pl.id] = row.k; }
    render();
    var el = row ? $('player-' + safeId(row.pl.id)) : pick ? $('pick-' + safeId(pick.id)) : $('board');
    if (el) {
      el.scrollIntoView({ block: row || pick ? 'center' : 'start' });
      if (row || pick) { el.classList.add('flash'); setTimeout(function () { el.classList.remove('flash'); }, 1600); }
    }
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

  /* ---------- backtest summary + data state ---------- */
  function renderBacktest() {
    var box = $('backtest'); box.textContent = '';
    ['nfl', 'nba'].forEach(function (sp) {
      var doc = st.docs[sp];
      if (!doc || !doc.backtest) return;
      var props = doc.backtest.props;
      append(box, h('div', { class: 'tablewrap' }, h('table', { class: 'bt' },
        h('caption', null, SPORTS[sp] + ': fitted on one season, then checked on the next (' + Object.keys(props).reduce(function (a, k) { return a + props[k].n; }, 0).toLocaleString() + ' player games)'),
        h('thead', null, h('tr', null, h('th', null, 'Stat'), h('th', null, 'Avg miss'), h('th', null, 'Season-average miss'), h('th', null, 'Easy matchups went over'), h('th', null, 'Hard matchups went over'), h('th', null, 'Said 60%, hit'))),
        h('tbody', null, Object.keys(props).map(function (k) {
          var v = props[k], c = v.calibration.filter(function (x) { return x.predicted > 0.56 && x.predicted < 0.66; })[0];
          return h('tr', null, h('th', null, v.label.replace('points + rebounds + assists', 'pts + reb + ast')), h('td', { class: 'num' }, fmtNum(v.mae_model)), h('td', { class: 'num' }, fmtNum(v.mae_season_avg)),
            h('td', { class: 'num' }, v.matchup ? fmtPct(v.matchup.soft_hit, 0) : '—'), h('td', { class: 'num' }, v.matchup ? fmtPct(v.matchup.tough_hit, 0) : '—'), h('td', { class: 'num' }, c ? fmtPct(c.actual, 0) : '—'));
        })))));
    });
    var nba = st.docs.nba && st.docs.nba.backtest && st.docs.nba.backtest.props;
    if (nba && nba.points && nba.points.short_rotation) {
      var sr = nba.points.short_rotation;
      var nf = st.docs.nfl && st.docs.nfl.backtest && st.docs.nfl.backtest.props;
      if (nf && nf.rush_yds && nf.rush_yds.short_rotation && nf.rush_yds.short_rotation.actual_vs_base) {
        var f = nf.rush_yds.short_rotation;
        append(box, h('p', { class: 'fine' }, 'Players out, NFL: in the ' + f.n + ' games where 12% or more of a backfield\u2019s usual carries were ruled out, rushing came in ' +
          fmtEV(f.actual_vs_base - 1) + ' against the back\u2019s usual number, against ' + fmtEV(f.full_vs_base - 1) + ' at full strength. That is a small sample, so the rushing lift is the least certain part of the model.'));
      }
      append(box, h('p', { class: 'fine' }, 'Players out, NBA: on nights when 12% or more of a team\u2019s usual minutes were missing (' + sr.n.toLocaleString() +
        ' player games), scoring came in ' + fmtEV(sr.actual_vs_base - 1) + ' against each player\u2019s usual number, against ' + fmtEV(sr.full_vs_base - 1) +
        ' at full strength. The projections now carry that lift, which moved their stated chances from about 46% to 48\u201357% on those nights, where real results landed at 50\u201358%.'));
    }
    if (!box.firstChild) append(box, h('p', { class: 'empty-line' }, 'Test results load with the data.'));
    else append(box, h('p', { class: 'fine' }, 'Easy and hard are the easiest and hardest fifth of matchups: how often the player beat the line a matchup-blind projection would set. The last column is how often outcomes rated near 60% happened. NFL samples are small, so its numbers swing more.'));
  }
  function renderDataState() {
    var box = $('datastate'); box.textContent = '';
    var m = st.meta;
    append(box, h('span', null, m ? 'Data built ' + ago(m.updated) + '. ' + (m.odds_source === 'the-odds-api' ? 'Lines come from The Odds API' + (m.credits_remaining != null ? ' (' + Math.round(m.credits_remaining) + ' credits left this month).' : '.') : 'No Odds API key is set, so only the free NFL line source is loaded.') : 'Data status unavailable.'));
    append(box, h('span', null, 'bet365 is not in any free feed, so its line and price are typed in by you.'));
    ['nfl', 'nba'].forEach(function (sp) {
      var d = st.docs[sp];
      if (!d || d.injury_report !== false) return;
      append(box, h('span', null, sp === 'nba'
        ? 'The NBA injury report did not load on the last build, so only players who missed their last game are flagged.'
        : 'No NFL injury report is filed for the upcoming week yet. Teams file it midweek, and the next build picks it up.'));
    });
  }

  function render() {
    Array.prototype.forEach.call($('sports').children, function (b) {
      var on = b.getAttribute('data-sport') === st.sport;
      b.className = on ? 'on' : ''; b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    $('date').value = st.date;
    var strip = $('dates'); strip.textContent = '';
    cur().days.slice(0, 10).forEach(function (d) {
      append(strip, h('button', { type: 'button', class: d.date === st.date && !st.gameId ? 'on' : null, onclick: function () { st.date = d.date; st.autoDate = false; st.gameId = null; st.search = null; render(); } },
        h('span', null, fmtDay(d.date)), h('span', { class: 'row-sub' }, d.n + (d.n === 1 ? ' game' : ' games'))));
    });
    var notice = $('notice'); notice.textContent = '';
    if (st.meta && st.meta.snapshot) append(notice, h('div', { class: 'notice sample' }, h('strong', null, 'Snapshot. '), 'Real games, lines and stats as of ' + fmtTime(st.meta.updated) + '. This copy does not update itself.'));
    else if (st.meta && Date.now() - new Date(st.meta.updated).getTime() > 6 * 3600000) append(notice, h('div', { class: 'notice sample' }, h('strong', null, 'Data is ' + ago(st.meta.updated).replace(' ago', '') + ' old. '), 'The scheduled update may have stopped.'));
    var view = $('view'); view.textContent = '';
    var G = currentGame();
    if (st.loading) append(view, h('p', { class: 'empty-line' }, 'Loading…'));
    else append(view, G ? renderGame(G) : st.search ? renderSearch() : renderSlate());
    renderBacktest(); renderDataState();
  }

  function init() {
    $('sports').addEventListener('click', function (e) {
      var s = e.target.getAttribute && e.target.getAttribute('data-sport');
      if (!s || s === st.sport) return;
      $('q').value = ''; st.autoDate = true; st.date = dateStr(new Date()); show(s);
    });
    $('date').addEventListener('change', function (e) { if (e.target.value) { st.date = e.target.value; st.autoDate = false; st.gameId = null; st.search = null; $('q').value = ''; render(); } });
    $('searchForm').addEventListener('submit', function (e) { e.preventDefault(); runSearch($('q').value); });
    $('q').addEventListener('search', function (e) { if (!e.target.value) runSearch(''); });
    $('bankroll').value = settings.bankroll; $('kelly').value = String(settings.kelly);
    $('setupForm').addEventListener('submit', function (e) {
      e.preventDefault();
      settings.bankroll = Math.max(0, Number($('bankroll').value) || 0); settings.kelly = Number($('kelly').value) || 0.25;
      store.set('settings2', settings); $('saved').textContent = 'Saved.'; setTimeout(function () { $('saved').textContent = ''; }, 2500); render();
    });
    $('clear365').addEventListener('click', function () { b365 = {}; calc = {}; store.set('b365', b365); store.set('calc', calc); render(); $('saved').textContent = 'Entries cleared.'; });
    getJSON('data/meta.json').then(function (m) { st.meta = m; render(); }).catch(function () { /* optional */ });
    show('nfl').then(function () { loadSport('nba').then(renderBacktest).catch(function () { /* optional */ }); });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
