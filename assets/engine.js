/* Pick Board engine: odds math, fair prices, value, stakes, parlays. Pure functions. */
(function (root) {
  'use strict';

  var SHARP_W = { pinnacle: 0.5, circasports: 0.2, betonlineag: 0.1, lowvig: 0.1 };
  var REC_POOL = 0.1;
  var TOP_SHARP = { pinnacle: 1, circasports: 1 };

  var PROP_LABELS = {
    player_pass_yds: 'passing yards', player_pass_tds: 'passing TDs',
    player_rush_yds: 'rushing yards', player_reception_yds: 'receiving yards',
    player_receptions: 'receptions', player_points: 'points',
    player_rebounds: 'rebounds', player_assists: 'assists',
    player_threes: 'threes made', player_points_rebounds_assists: 'pts + reb + ast',
    pitcher_strikeouts: 'strikeouts', batter_hits: 'hits', batter_total_bases: 'total bases'
  };

  var TWO_WORD = ['Trail Blazers', 'Red Sox', 'White Sox', 'Blue Jays'];

  function shortName(name, sportId) {
    if (!name) return '';
    if (sportId === 'tennis') return name;
    for (var i = 0; i < TWO_WORD.length; i++) {
      if (name.slice(-TWO_WORD[i].length) === TWO_WORD[i]) return TWO_WORD[i];
    }
    var parts = name.trim().split(/\s+/);
    return parts[parts.length - 1];
  }

  /* ---------- odds conversion ---------- */
  function amToDec(a) {
    a = Number(a);
    if (!isFinite(a) || Math.abs(a) < 100) return null;
    return a > 0 ? 1 + a / 100 : 1 + 100 / Math.abs(a);
  }
  function decToAm(d) {
    if (!(d > 1)) return null;
    return d >= 2 ? Math.round((d - 1) * 100) : Math.round(-100 / (d - 1));
  }
  function probToAm(p) {
    if (!(p > 0 && p < 1)) return null;
    return decToAm(1 / p);
  }
  function parseAmerican(str) {
    if (typeof str === 'number') return Math.abs(str) >= 100 && isFinite(str) ? Math.round(str) : null;
    if (!str) return null;
    var s = String(str).trim().replace(/−/g, '-').toLowerCase();
    if (s === 'even' || s === 'ev' || s === 'evs') return 100;
    if (!/^[+-]?\d{3,5}$/.test(s)) return null;
    var n = parseInt(s, 10);
    return Math.abs(n) >= 100 ? n : null;
  }

  /* ---------- vig removal for a two-way market ---------- */
  function powerDevig(q1, q2) {
    function f(k) { return Math.pow(q1, k) + Math.pow(q2, k) - 1; }
    var lo = 1, hi = 2, i;
    for (i = 0; i < 40 && f(hi) > 0; i++) hi *= 2;
    for (i = 0; i < 60; i++) {
      var mid = (lo + hi) / 2;
      if (f(mid) > 0) lo = mid; else hi = mid;
    }
    var k = (lo + hi) / 2;
    return [Math.pow(q1, k), Math.pow(q2, k)];
  }
  function devig2(q1, q2) {
    var S = q1 + q2;
    if (!(q1 > 0 && q2 > 0)) return null;
    var mult = [q1 / S, q2 / S];
    if (S <= 1.0001) return { p: mult, method: 'mult', width: S - 1 };
    if (mult[0] >= 0.3 && mult[0] <= 0.7) return { p: mult, method: 'mult', width: S - 1 };
    return { p: powerDevig(q1, q2), method: 'power', width: S - 1 };
  }

  /* ---------- turn one event's bookmaker data into two-way markets ---------- */
  function fmtPoint(pt) { return (pt > 0 ? '+' : pt < 0 ? '−' : '') + Math.abs(pt); }

  function collectMarkets(ev, sportId) {
    var groups = {};
    var home = ev.home_team, away = ev.away_team;
    var sh = shortName(home, sportId), sa = shortName(away, sportId);

    function add(type, mkey, player, point, labels, prices, book, last) {
      if (prices[0] == null || prices[1] == null) return;
      var id = [ev.id, mkey, player || '', point == null ? '' : point].join('|');
      var g = groups[id];
      if (!g) {
        g = groups[id] = { id: id, eventId: ev.id, type: type, mkey: mkey, player: player,
          point: point, labels: labels, books: [] };
      }
      g.books.push({ key: book.key, title: book.title || book.key, am: prices, last: last });
    }

    (ev.bookmakers || []).forEach(function (b) {
      (b.markets || []).forEach(function (mk) {
        var last = Date.parse(mk.last_update || b.last_update || '') || 0;
        var o = mk.outcomes || [];
        var a, h2, over, under;
        if (mk.key === 'h2h') {
          if (o.length !== 2) return;
          a = o.filter(function (x) { return x.name === away; })[0];
          h2 = o.filter(function (x) { return x.name === home; })[0];
          if (!a || !h2) return;
          add('ml', 'h2h', null, null, [sa + ' to win', sh + ' to win'], [a.price, h2.price], b, last);
        } else if (mk.key === 'spreads') {
          if (o.length !== 2) return;
          a = o.filter(function (x) { return x.name === away; })[0];
          h2 = o.filter(function (x) { return x.name === home; })[0];
          if (!a || !h2 || h2.point == null || a.point == null) return;
          add('spread', 'spreads', null, Number(h2.point),
            [sa + ' ' + fmtPoint(Number(a.point)), sh + ' ' + fmtPoint(Number(h2.point))],
            [a.price, h2.price], b, last);
        } else if (mk.key === 'totals') {
          over = o.filter(function (x) { return x.name === 'Over'; })[0];
          under = o.filter(function (x) { return x.name === 'Under'; })[0];
          if (!over || !under || over.point == null) return;
          add('total', 'totals', null, Number(over.point),
            ['Over ' + over.point, 'Under ' + over.point], [over.price, under.price], b, last);
        } else if (/^(player_|batter_|pitcher_)/.test(mk.key)) {
          var byP = {};
          o.forEach(function (x) {
            if (!x.description || x.point == null) return;
            var k = x.description + '|' + x.point;
            (byP[k] = byP[k] || {})[x.name] = x;
          });
          Object.keys(byP).forEach(function (k) {
            var pr = byP[k];
            if (!pr.Over || !pr.Under) return;
            var what = PROP_LABELS[mk.key] || mk.key.replace(/^(player_|batter_|pitcher_)/, '').replace(/_/g, ' ');
            add('prop', mk.key, pr.Over.description, Number(pr.Over.point),
              [pr.Over.description + ' over ' + pr.Over.point + ' ' + what,
               pr.Over.description + ' under ' + pr.Over.point + ' ' + what],
              [pr.Over.price, pr.Under.price], b, last);
          });
        }
      });
    });

    /* keep one line per market: the point most books agree on */
    var best = {};
    Object.keys(groups).forEach(function (id) {
      var g = groups[id];
      var fam = g.mkey + '|' + (g.player || '');
      var score = g.books.length * 10 + (g.books.some(function (b) { return TOP_SHARP[b.key]; }) ? 5 : 0);
      if (!best[fam] || score > best[fam].score) best[fam] = { g: g, score: score };
    });
    return Object.keys(best).map(function (k) { return best[k].g; });
  }

  /* ---------- fair price from a sharp-weighted consensus ---------- */
  function consensus(rows, excludeKey) {
    var use = rows.filter(function (r) { return r.inConsensus && r.key !== excludeKey; });
    if (!use.length) return null;
    var anySharp = use.some(function (r) { return SHARP_W[r.key] != null; });
    var nRec = use.filter(function (r) { return SHARP_W[r.key] == null; }).length;
    var tw = 0, p0 = 0;
    use.forEach(function (r) {
      var w = !anySharp ? 1 : (SHARP_W[r.key] != null ? SHARP_W[r.key] : REC_POOL / nRec);
      tw += w; p0 += w * r.p[0];
    });
    p0 /= tw;
    return { p: [p0, 1 - p0], n: use.length };
  }

  function thresholdFor(type, sportId) {
    if (type === 'prop') return { ev: 0.04, books: 3 };
    if (sportId === 'tennis') return { ev: 0.03, books: 3 };
    return { ev: 0.02, books: 4 };
  }

  function evalMarket(m, ev, sportId, cfg) {
    cfg = cfg || {};
    var staleMs = cfg.staleMs == null ? 15 * 60000 : cfg.staleMs;
    var cap = m.type === 'prop' ? 0.12 : 0.08;
    var newest = 0;
    m.books.forEach(function (b) { if (b.last > newest) newest = b.last; });

    var rows = [];
    m.books.forEach(function (b) {
      var d = [amToDec(b.am[0]), amToDec(b.am[1])];
      if (!d[0] || !d[1]) return;
      var dv = devig2(1 / d[0], 1 / d[1]);
      if (!dv) return;
      var fresh = !newest || !b.last || (newest - b.last) <= staleMs;
      rows.push({ key: b.key, title: b.title, am: b.am, dec: d, p: dv.p, method: dv.method,
        width: dv.width, fresh: fresh,
        inConsensus: fresh && dv.width <= cap && dv.width > -0.03 });
    });
    var all = consensus(rows, null);
    if (!all) return [];

    var thr = thresholdFor(m.type, sportId);
    var hasTop = rows.some(function (r) { return r.inConsensus && TOP_SHARP[r.key]; });
    var hasAnySharp = rows.some(function (r) { return r.inConsensus && SHARP_W[r.key] != null; });
    var conf = (hasTop && all.n >= 4) ? 'high' : ((all.n >= 3 && hasAnySharp) || all.n >= 5) ? 'med' : 'low';
    var usedPower = rows.some(function (r) { return r.inConsensus && r.method === 'power'; });

    return [0, 1].map(function (i) {
      var bestRow = null;
      rows.forEach(function (r) {
        if (!r.fresh) return;
        if (!bestRow || r.dec[i] > bestRow.dec[i]) bestRow = r;
      });
      var loo = bestRow ? consensus(rows, bestRow.key) : null;
      var pForBest = loo ? loo.p[i] : all.p[i];
      var evBest = bestRow ? pForBest * bestRow.dec[i] - 1 : null;
      var tag = 'none';
      if (evBest != null && evBest >= thr.ev) {
        tag = (all.n >= thr.books && conf !== 'low') ? 'value' : 'thin';
      }
      return {
        id: m.id + '|' + i, marketId: m.id, side: i, eventId: m.eventId, sportId: sportId,
        type: m.type, mkey: m.mkey, player: m.player, point: m.point,
        title: m.labels[i], away: ev.away_team, home: ev.home_team, time: ev.commence_time,
        league: ev.sport_title || '', sample: !!ev.sample,
        p: all.p[i], fairAm: probToAm(all.p[i]),
        best: bestRow ? { am: bestRow.am[i], dec: bestRow.dec[i], key: bestRow.key, title: bestRow.title } : null,
        evBest: evBest, n: all.n, conf: conf, thr: thr.ev, tag: tag,
        method: usedPower ? 'power' : 'mult', sharp: hasTop,
        prices: rows.map(function (r) { return { key: r.key, title: r.title, am: r.am[i], dec: r.dec[i], used: r.inConsensus }; })
      };
    });
  }

  function picksForEvent(ev, sportId, cfg) {
    var out = [];
    collectMarkets(ev, sportId).forEach(function (m) {
      out = out.concat(evalMarket(m, ev, sportId, cfg));
    });
    return out;
  }

  /* ---------- value and stake at a price the user types in ---------- */
  function kellyFraction(p, dec) {
    var b = dec - 1;
    if (!(b > 0)) return 0;
    return Math.max(0, (b * p - (1 - p)) / b);
  }
  function evalPrice(p, american, bankroll, frac, capPct) {
    var dec = amToDec(american);
    if (!dec) return null;
    var ev = p * dec - 1;
    var f = Math.min(kellyFraction(p, dec) * (frac == null ? 0.25 : frac), capPct == null ? 0.02 : capPct);
    return { dec: dec, implied: 1 / dec, ev: ev, stake: Math.round((bankroll || 0) * f) };
  }

  /* ---------- parlays: independent legs only, one book per ticket ---------- */
  function buildParlays(legs, maxLegs) {
    maxLegs = maxLegs || 3;
    var byBook = {};
    legs.forEach(function (l) {
      if (!(l.ev > 0) || l.type === 'prop' && false) return;
      (byBook[l.book] = byBook[l.book] || []).push(l);
    });
    var out = [];
    Object.keys(byBook).forEach(function (book) {
      var seen = {}, pool = [];
      byBook[book].sort(function (a, b) { return b.ev - a.ev; }).forEach(function (l) {
        if (seen[l.eventId]) return;
        seen[l.eventId] = 1; pool.push(l);
      });
      for (var n = 2; n <= Math.min(maxLegs, pool.length); n++) {
        var pick = pool.slice(0, n), P = 1, D = 1;
        pick.forEach(function (l) { P *= l.p; D *= l.dec; });
        out.push({ book: book, bookTitle: pick[0].bookTitle, legs: pick, p: P, dec: D,
          am: decToAm(D), fairAm: probToAm(P), ev: P * D - 1 });
      }
    });
    return out.sort(function (a, b) { return b.ev - a.ev; });
  }

  root.PB = {
    amToDec: amToDec, decToAm: decToAm, probToAm: probToAm, parseAmerican: parseAmerican,
    devig2: devig2, powerDevig: powerDevig, collectMarkets: collectMarkets, evalMarket: evalMarket,
    picksForEvent: picksForEvent, evalPrice: evalPrice, kellyFraction: kellyFraction,
    buildParlays: buildParlays, shortName: shortName, thresholdFor: thresholdFor, PROP_LABELS: PROP_LABELS
  };
})(typeof window !== 'undefined' ? window : globalThis);
