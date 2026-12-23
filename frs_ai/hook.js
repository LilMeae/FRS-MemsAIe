(() => {
  if (window.__frsHook) return 'already';
  const EXPORTS = []; let CACHE = null;
  const wrapCtx = (ctx) => {
    if (!ctx || ctx.__frsHook) return ctx;
    try { if (!CACHE && ctx.c instanceof Map) CACHE = ctx.c; } catch (_) {}
    const orig = ctx.s;
    if (typeof orig === 'function') {
      ctx.s = function (list, id) { const r = orig.apply(this, arguments); try { EXPORTS.push(list); } catch (_) {} return r; };
    }
    try { ctx.__frsHook = true; } catch (_) {}
    return ctx;
  };
  const wrapChunk = (chunk) => {
    if (!Array.isArray(chunk)) return chunk;
    for (let i = 1; i < chunk.length; i++) {
      const f = chunk[i];
      if (typeof f === 'function' && !f.__frsHook) {
        const g = function (ctx, ...rest) { return f.call(this, wrapCtx(ctx), ...rest); };
        g.__frsHook = true; chunk[i] = g;
      }
    }
    return chunk;
  };
  const proxyFor = (target) => new Proxy(target, {
    get(t, k) {
      if (k === 'push') return (...chunks) => t.push(...chunks.map(wrapChunk));
      const v = t[k]; return typeof v === 'function' ? v.bind(t) : v;
    }
  });
  let realTP = window.TURBOPACK || [];
  if (Array.isArray(realTP)) realTP.forEach(wrapChunk);
  let tpProxy = proxyFor(realTP);
  try {
    Object.defineProperty(window, 'TURBOPACK', { configurable: true,
      get() { return tpProxy; }, set(v) { realTP = v; if (Array.isArray(v)) v.forEach(wrapChunk); tpProxy = v && typeof v === 'object' ? proxyFor(v) : v; }
    });
  } catch (_) {}
  const probe = () => {
    if (CACHE) return true;
    const rt = realTP;
    if (!rt || Array.isArray(rt) || typeof rt.push !== 'function') return false;
    try {
      const id = 'frsprobe-' + Math.random().toString(36).slice(2);
      rt.push(['frsprobe.js', id, function (ctx) { try { if (ctx && ctx.c instanceof Map) CACHE = ctx.c; } catch (_) {} }]);
      rt.push(['frsprobe-run.js', { otherChunks: [], runtimeModuleIds: [id] }]);
      return !!CACHE;
    } catch (_) { return false; }
  };
  const exportValues = function* () {
    if (CACHE) for (const mod of CACHE.values()) {
      const ex = mod && mod.exports; if (!ex || typeof ex !== 'object') continue;
      let keys; try { keys = Object.keys(ex); } catch (_) { continue; }
      for (const k of keys) { let v; try { v = ex[k]; } catch (_) { continue; } if (v && typeof v === 'object') yield v; }
    }
    for (const L of EXPORTS) for (let i = 0; i < L.length; i++) {
      if (typeof L[i] !== 'string') continue; let v = L[i+1];
      if (v === 0) v = L[i+2]; else if (typeof v === 'function' && v.length === 0) { try { v = v(); } catch (_) { v = null; } }
      if (v && typeof v === 'object') yield v;
    }
  };
  const findGame = () => {
    probe();
    for (const v of exportValues()) {
      if (v && typeof v === 'object' && 'view' in v && 'prev' in v && 'alpha' in v) return v;
    }
    return null;
  };
  const summary = () => {
    const g = findGame();
    if (!g) return {found:false, cache: !!CACHE, exports: EXPORTS.length};
    const v = g.view || {};
    return {
      found: true,
      gameKeys: Object.keys(g),
      viewKeys: Object.keys(v),
      localId: g.localId,
      alpha: g.alpha,
      phase: v.phase,
      clock: v.clock,
      score: v.score,
      hubs: v.hubs,
      robots: (v.robots || []).map(r => ({id:r.id, alliance:r.alliance, local:r.local, pos:r.pos, quat:r.quat, state:r.state, hopper:r.hopper, fuel:r.fuel, team:r.team})),
      fuel: v.fuel ? {count:v.fuel.count, whereLen:v.fuel.where && v.fuel.where.length, posLen:v.fuel.pos && v.fuel.pos.length} : null,
      drivers: v.drivers,
    };
  };

  const findRobotConfig = (team) => {
    for (const v of exportValues()) {
      for (const c of Array.isArray(v) ? v : [v]) {
        if (c && c.number === team && c.intake && c.intake.mouth) return c;
      }
      if (v && !Array.isArray(v)) for (const k in v) {
        let c; try { c = v[k]; } catch (_) { continue; }
        if (c && typeof c === 'object' && c.number === team && c.intake && c.intake.mouth) return c;
      }
    }
    return null;
  };
  window.__frsHook = { values: exportValues, probe, findGame, summary, findRobotConfig };
  return 'installed';
})()
