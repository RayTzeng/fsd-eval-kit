/* FullSpectrum scorecard: alternative aggregate views (ES5, no libraries).
 *
 * Every view function has the same signature:
 *   fn(sets, models, opts) -> {
 *     id:      view id,
 *     models:  the model ids used (the shown models),
 *     sets:    keys of the sets that entered the aggregate,
 *     overall: {modelId: {value, n}},            value = mean of the per-set contributions, n = sets counted
 *     groups:  {groupName: {modelId: {value, n}}},
 *     perSet:  {setKey: {modelId: contribution}} (number or null), for drill-down
 *   }
 * sets   = D.sets, or any filtered subset of it (e.g. the page's activeSets()).
 * models = ids of the shown models, e.g. MODELS.map(function(m){ return m.id; }).
 * opts (all optional):
 *   plain    true = use the plain twin (r.hl2, base.v2) on sets that have one, as the page's ASR switch does
 *   setList  'common' = only sets where every shown model has a usable value (default for all views except rank)
 *            'own'    = each model is averaged over its own usable sets (default for rank, as on the page today)
 *   groupBy  set field name (default 'family') or function(set) -> group name
 *   floor    lower bound on the normalised score (default -1, doc decision #6); null = unbounded
 *   delta    margin in normalised-score units for nearBest and clearWin (default 0.05)
 *   tol      relative tolerance of the "at or below baseline" rule (default 0.10, same as the page)
 *   baseline 'naive' (default) or 'maj' for aboveBase
 *
 * Usage on the page:  FSAgg.VIEWS.forEach(function(v){ ... v.fn(activeSets(), shownIds, {plain: state.plain}) ... })
 */
var FSAgg = (function(){
  var EPS = 1e-12;
  // per-metric scale overrides (doc decisions #2, #4, #5): baseline b and ceiling c
  var SCALE = { geval_mean: {b: 1, c: 5} };

  function opt(o, k, d){ return (o && o[k] !== undefined) ? o[k] : d; }
  function isNum(x){ return typeof x === 'number' && isFinite(x); }
  function usePlain(s, o){ return !!(opt(o, 'plain', false) && s.plain); }

  // the value a set is scored on (headline, or the plain twin when opts.plain)
  function value(s, m, o){
    var r = s.res && s.res[m]; if (!r) return null;
    var v = usePlain(s, o) ? r.hl2 : r.hl;
    return isNum(v) ? v : null;
  }
  // naive baseline b: SCALE override, else base.v (base.v2 for the plain twin)
  function baseline(s, o){
    var sc = SCALE[s.headline];
    if (sc && !usePlain(s, o)) return sc.b;
    var b = s.base; if (!b) return null;
    var x = usePlain(s, o) ? b.v2 : b.v;
    return isNum(x) ? x : null;
  }
  function majority(s, o){
    if (usePlain(s, o)) return null;               // majority is only defined for the headline (as on the page)
    var b = s.base; return b && isNum(b.maj) ? b.maj : null;
  }
  // ceiling c: perfect score, 1 for higher-is-better, 0 for error metrics (decision #2); SCALE overrides
  function ceiling(s, o){
    var sc = SCALE[s.headline];
    if (sc && !usePlain(s, o)) return sc.c;
    return s.hib ? 1 : 0;
  }
  // normalised score NS = (v - b) / (c - b), bounded below by opts.floor (default -1)
  function normScore(s, m, o){
    var v = value(s, m, o), b = baseline(s, o), c = ceiling(s, o);
    if (v == null || b == null) return null;
    var d = c - b;
    if (s.hib ? d <= EPS : d >= -EPS) return null; // baseline at or past the ceiling: set cannot be normalised
    var x = (v - b) / d;
    var f = opt(o, 'floor', -1);
    if (f != null && x < f) x = f;
    return x;
  }
  // "at or below baseline": worse than b, or better by at most tol * |b| (the page's rule)
  function atOrBelow(v, b, hib, tol){ var t = tol * Math.abs(b) + EPS; return hib ? v <= b + t : v >= b - t; }

  function groupOf(s, o){
    var g = opt(o, 'groupBy', 'family');
    return typeof g === 'function' ? g(s) : s[g];
  }

  // Generic driver. score(s, ids, o) -> {modelId: contribution or null} for one set.
  // usable(s, m, o) -> true when model m can be scored on set s (used to build the common set list).
  function aggregate(id, sets, models, o, usable, score, defList){
    var mode = opt(o, 'setList', defList || 'common');
    var used = [], perSet = {}, overall = {}, groups = {}, acc = {}, gacc = {};
    models.forEach(function(m){ acc[m] = {s: 0, n: 0}; });
    sets.forEach(function(s){
      if (mode === 'common'){
        for (var i = 0; i < models.length; i++) if (!usable(s, models[i], o)) return;
      }
      var c = score(s, models, o);
      var any = false;
      models.forEach(function(m){ if (c[m] != null) any = true; });
      if (!any) return;
      used.push(s.key); perSet[s.key] = c;
      var g = groupOf(s, o);
      if (!gacc[g]){ gacc[g] = {}; models.forEach(function(m){ gacc[g][m] = {s: 0, n: 0}; }); }
      models.forEach(function(m){
        if (c[m] == null) return;
        acc[m].s += c[m]; acc[m].n += 1;
        gacc[g][m].s += c[m]; gacc[g][m].n += 1;
      });
    });
    function fin(a){ return {value: a.n ? a.s / a.n : null, n: a.n}; }
    models.forEach(function(m){ overall[m] = fin(acc[m]); });
    Object.keys(gacc).forEach(function(g){ groups[g] = {}; models.forEach(function(m){ groups[g][m] = fin(gacc[g][m]); }); });
    return {id: id, models: models.slice(), sets: used, overall: overall, groups: groups, perSet: perSet};
  }

  function hasValue(s, m, o){ return value(s, m, o) != null; }
  function hasNS(s, m, o){ return normScore(s, m, o) != null; }

  // ---- views ---------------------------------------------------------------

  // 1. Mean rank (current page). Rank = 1 + number of shown models strictly better; a set counts when 2+ models have values.
  function meanRank(sets, models, o){
    return aggregate('rank', sets, models, o, hasValue, function(s, ids, o){
      var out = {}, vals = [];
      ids.forEach(function(m){ var v = value(s, m, o); if (v != null) vals.push({m: m, v: v}); out[m] = null; });
      if (vals.length < 2) return out;
      vals.forEach(function(x){
        var better = 0;
        vals.forEach(function(y){ if (s.hib ? y.v > x.v + EPS : y.v < x.v - EPS) better++; });
        out[x.m] = better + 1;
      });
      return out;
    }, 'own');
  }

  // 2. Mean normalised score (the doc's proposal). NS = (v - b) / (c - b), floor -1, plain mean over common sets.
  function normalised(sets, models, o){
    return aggregate('ns', sets, models, o, hasNS, function(s, ids, o){
      var out = {}; ids.forEach(function(m){ out[m] = normScore(s, m, o); }); return out;
    });
  }

  // 3. Share of sets above the naive (or majority) baseline, by the page's 10% rule.
  function aboveBase(sets, models, o){
    var which = opt(o, 'baseline', 'naive'), tol = opt(o, 'tol', 0.10);
    function bOf(s){ return which === 'maj' ? majority(s, o) : baseline(s, o); }
    return aggregate('above', sets, models, o, function(s, m, o){ return hasValue(s, m, o) && bOf(s) != null; }, function(s, ids, o){
      var out = {}, b = bOf(s);
      ids.forEach(function(m){ var v = value(s, m, o); out[m] = (v == null || b == null) ? null : (atOrBelow(v, b, s.hib, tol) ? 0 : 1); });
      return out;
    });
  }

  // 4. Near-best share: 1 on a set when the model's NS is within delta of the best shown NS on that set.
  function nearBest(sets, models, o){
    var delta = opt(o, 'delta', 0.05);
    return aggregate('nearbest', sets, models, o, hasNS, function(s, ids, o){
      var out = {}, best = null, ns = {};
      ids.forEach(function(m){ ns[m] = normScore(s, m, o); if (ns[m] != null && (best == null || ns[m] > best)) best = ns[m]; });
      ids.forEach(function(m){ out[m] = ns[m] == null ? null : (ns[m] >= best - delta - EPS ? 1 : 0); });
      return out;
    });
  }

  // 5. Clear-win rate: head-to-head over shown models; a win needs an NS gap above delta, smaller gaps are ties (0.5).
  //    Per-set contribution = mean over the opponents present on that set.
  function clearWin(sets, models, o){
    var delta = opt(o, 'delta', 0.05);
    return aggregate('clearwin', sets, models, o, hasNS, function(s, ids, o){
      var out = {}, ns = {}, have = [];
      ids.forEach(function(m){ ns[m] = normScore(s, m, o); if (ns[m] != null) have.push(m); });
      ids.forEach(function(m){
        if (ns[m] == null || have.length < 2){ out[m] = null; return; }
        var t = 0;
        have.forEach(function(p){ if (p === m) return; var d = ns[m] - ns[p]; t += d > delta + EPS ? 1 : (d < -delta - EPS ? 0 : 0.5); });
        out[m] = t / (have.length - 1);
      });
      return out;
    });
  }

  // 6. Mean z-score (not recommended: depends on the pool, blows tiny spreads up). Raw value, sign-flipped for
  //    lower-is-better, population SD over the shown models; a set where all values are equal gives 0 to everyone.
  function zScore(sets, models, o){
    return aggregate('z', sets, models, o, hasValue, function(s, ids, o){
      var out = {}, xs = [];
      ids.forEach(function(m){ var v = value(s, m, o); out[m] = null; if (v != null) xs.push({m: m, v: s.hib ? v : -v}); });
      if (xs.length < 2) return out;
      var mu = 0; xs.forEach(function(x){ mu += x.v; }); mu /= xs.length;
      var sd = 0; xs.forEach(function(x){ sd += (x.v - mu) * (x.v - mu); }); sd = Math.sqrt(sd / xs.length);
      xs.forEach(function(x){ out[x.m] = sd > EPS ? (x.v - mu) / sd : 0; });
      return out;
    });
  }

  var VIEWS = [
    {id: 'ns', name: 'Normalised score', higherIsBetter: true, recommended: true, format: 'num2', fn: normalised,
     desc: 'Share of the gap from the naive baseline (0) to a perfect score (1) the model closes, averaged over sets; below-baseline sets count negative, down to -1.'},
    {id: 'above', name: 'Above baseline', higherIsBetter: true, recommended: true, format: 'pct', fn: aboveBase,
     desc: 'Share of sets where the model beats the naive baseline by more than 10% of its value.'},
    {id: 'nearbest', name: 'Near the best', higherIsBetter: true, recommended: true, format: 'pct', fn: nearBest,
     desc: 'Share of sets where the model is within 0.05 normalised score of the best shown model (ties for first count).'},
    {id: 'clearwin', name: 'Clear-win rate', higherIsBetter: true, recommended: true, format: 'pct', fn: clearWin,
     desc: 'Head-to-head against each other shown model, set by set: a win needs a gap above 0.05 normalised score, smaller gaps count as half.'},
    {id: 'rank', name: 'Mean rank', higherIsBetter: false, recommended: true, format: 'num2', fn: meanRank,
     desc: 'Average place among the shown models per set (1 = best); ignores how large the gaps are.'},
    {id: 'z', name: 'Mean z-score', higherIsBetter: true, recommended: false, format: 'num2', fn: zScore,
     desc: 'Standard deviations above the shown models’ mean per set, averaged; depends on which models are shown.'}
  ];

  var api = {VIEWS: VIEWS, normScore: normScore, value: value, baseline: baseline, ceiling: ceiling,
             meanRank: meanRank, normalised: normalised, aboveBase: aboveBase, nearBest: nearBest,
             clearWin: clearWin, zScore: zScore};
  return api;
})();
if (typeof module !== 'undefined' && module.exports) module.exports = FSAgg;
