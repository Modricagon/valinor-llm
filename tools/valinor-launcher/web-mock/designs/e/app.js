/* Valinor Launcher: everything on one ruled sheet. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const num = (v, d = 0) => Number(v || 0).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  const gib = (mib, d = 1) => (Number(mib || 0) / 1024).toFixed(d);
  const bytes = b => {
    if (!b || b <= 0) return '0 B';
    const u = ['B', 'KiB', 'MiB', 'GiB', 'TiB']; let i = 0;
    while (b >= 1024 && i < 4) { b /= 1024; i++; }
    return (b >= 100 ? b.toFixed(0) : b >= 10 ? b.toFixed(1) : b.toFixed(2)) + ' ' + u[i];
  };
  const ctxK = v => (!v ? '' : v >= 1048576 ? v / 1048576 + 'M' : Math.round(v / 1024) + 'K');
  const baseName = p => String(p || '').split(/[\\/]/).pop();
  const stem = p => baseName(p).replace(/\.(gguf|bin)$/i, '').replace(/-0*1-of-0*\d+$/, '');
  const set = (el, txt) => { if (el && el.textContent !== txt) el.textContent = txt; };
  const html = (el, h) => { if (el && el._h !== h) { el._h = h; el.innerHTML = h; return true; } return false; };
  const fit = (el, ...p) => html(el, p.filter(Boolean).map(x => '<s>' + x + '</s>').join(''));
  const show = (el, on) => { if (el) el.hidden = !on; };

  async function api(url, method = 'GET', body = null) {
    const o = { method, headers: {} };
    if (body !== null) { o.headers['Content-Type'] = 'application/json'; o.body = JSON.stringify(body); }
    return (await fetch(url, o)).json();
  }
  const post = (url, body = null) => api(url, 'POST', body);

  let S = null, T = null, SETTINGS = null, UPD = null;
  let MODELS = { models: [], drafters: [], mmprojs: [], vocabs: [] };
  let KEYS = { keys: [] };
  let LAUNCHED = null;          // config the running server was started with, when we saw it
  let going = '';               // 'starting' | 'stopping' | 'restarting' while a request is in flight
  let loadSince = 0;
  let modelsRev = -1, vramRev = -1;

  const LOOKS = [
    { id: 'greenbar', name: 'Green bar', c: ['#fbfefc', '#e3f1e8', '#0b6240'] },
    { id: 'bluebar', name: 'Blue bar', c: ['#fbfcff', '#e4ecf8', '#1d4a94'] },
    { id: 'night', name: 'Night shift', c: ['#0e1513', '#15201c', '#58c795'] }
  ];

  /* ------------------------------------------------------------ Settings schema
     k: config key, l: label, f: CLI flag, t: help key, d: name the backend uses in state.diff,
     live: can be applied without a restart, rc: false skips recomputing the plan */
  const TRI = [['auto', 'Auto'], ['on', 'On'], ['off', 'Off']];
  const ENV = [['auto', 'Auto'], ['1', 'On'], ['0', 'Off']];
  const ENV_INV = [['auto', 'Auto'], ['0', 'On'], ['1', 'Off']];
  const KV = [['auto', 'Auto'], ['f16', 'f16'], ['q8_0', 'q8'], ['q6_0', 'q6'], ['q4_0', 'q4']];
  const nums = a => a.map(v => [String(v), num(v)]);
  const isAuto = v => ['', 'auto', 'Auto', '-1', 'default'].includes(String(v));

  function parseCtx(raw, fb) {
    const m = /^(\d+(?:\.\d+)?)(k|ki|kib|m|mi|mib)?$/.exec(String(raw ?? '').trim().toLowerCase().replace(/[,_\s]+/g, ''));
    if (!m || !(Number(m[1]) > 0)) return fb;
    const u = m[2] || '';
    return clamp(Math.round(Number(m[1]) * (u[0] === 'm' ? 1048576 : u[0] === 'k' ? 1024 : 1)), 512, 2097152);
  }
  function parseMib(raw, fb) {
    const s = String(raw ?? '').trim().toLowerCase().replace(/[,_\s]+/g, '');
    if (s === 'off' || s === 'none') return 0;
    const m = /^(\d+(?:\.\d+)?)(g|gb|gib|m|mb|mib)?$/.exec(s);
    if (!m) return fb;
    return clamp(Math.round(Number(m[1]) * ((m[2] || '')[0] === 'g' ? 1024 : 1)), 0, 1048576);
  }
  const showMib = v => (!Number(v) ? 'Off' : v % 1024 === 0 ? num(v / 1024) + ' GiB' : num(v) + ' MiB');
  const int = (lo, hi, auto) => (raw, fb) => { const s = String(raw).trim(); if (s === '' && auto !== undefined) return auto; const n = Number(s); return Number.isFinite(n) && s !== '' ? clamp(Math.round(n), lo, hi) : fb; };

  const row = (l, t, ...c) => ({ l, t, c });
  const sel = (k, d, o, x = {}) => ({ k, d, type: 'sel', o, ...x });
  const txt = (k, d, x = {}) => ({ k, d, type: 'txt', ...x });
  const chk = (k, d, x = {}) => ({ k, d, type: 'chk', ...x });
  const samp = (k, l, t, f, d, ph) => ({ l, t, f, c: [txt(k, d, { ph, rc: false, live: 1 })] });

  const COL_A = [
    { h: 'Run', rows: [
      { ...row('Autopilot', 'autopilot', chk('autopilot', 'Autopilot', { on: 'Safe settings', off: 'Off' })) },
      { ...row('Engine', 'engine_mode', { k: '@engine', d: 'Inference Engine', type: 'sel', o: [['classic', 'Classic'], ['native', 'Native preview']] }) },
      { ...row('GPUs', 'topology', sel('topology', 'Topology', [['0', 'Auto'], ['1', 'One GPU'], ['2', 'Two GPUs together'], ['3', 'One GPU as two (test)']], { num: 1, auto: '0' })) },
      { ...row('PLE table', 'ple_ram', sel('ple_ram', 'PLE in RAM', [['0', 'Auto'], ['1', 'In RAM'], ['2', 'On disk']], { num: 1, auto: '0' })), id: 'row-ple' },
      { ...row('Address', 'host', txt('host', 'Host', { rc: false, w: 1.3, t: 'host', al: 'Host' }), txt('port', 'Port', { rc: false, t: 'port', al: 'Port', parse: int(1, 65535, 18480) })), join: 1 }
    ] },
    { h: 'Context and KV cache', rows: [
      { ...row('Context', 'n_ctx', txt('n_ctx', 'Context (-c)', { parse: parseCtx, show: v => num(v), list: [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576].map(v => [num(v), v >= 1048576 ? '1M' : v / 1024 + 'K']) })), f: '-c' },
      { l: 'KV keys, values', f: '-ctk -ctv', t: 'kv_type_k', c: [sel('kv_type_k', 'KV Cache K', KV, { al: 'KV cache keys' }), sel('kv_type_v', 'KV Cache V', KV, { al: 'KV cache values', t: 'kv_type_v' })] },
      { ...row('Prompt cache', 'cache_ram', txt('cache_ram', 'Cache RAM', { parse: parseMib, show: showMib, unit: 'RAM', list: [0, 1024, 2048, 4096, 8192, 16384, 32768].map(v => [showMib(v), '']) })), f: '--cache-ram' },
      { ...row('KV disk cache', 'cache_disk', txt('cache_disk_mib', 'KV Disk Cache', { parse: parseMib, show: showMib, unit: 'SSD', list: [0, 4096, 8192, 16384, 32768, 65536].map(v => [showMib(v), '']) })), f: '--cache-disk', id: 'row-disk' },
      { ...row('Host sparse KV', 'kv_host_sparse', sel('kv_host_sparse', 'Host Sparse KV', TRI)) }
    ] },
    { h: 'Thinking', live: 1, id: 'sec-think', rows: [
      { ...row('Mode', 'reasoning', sel('reasoning', 'Thinking', TRI, { rc: false })), id: 'row-think' },
      { ...row('Effort', 'reasoning_effort', sel('reasoning_effort', 'Reasoning Level', [['default', 'Model default']], { rc: false })), id: 'row-effort' },
      { ...row('Token budget', 'reasoning_budget', sel('reasoning_budget', 'Thinking Budget', [['-1', 'No limit'], ['0', '0, answer at once'], ...nums([1024, 4096, 8192, 16384])], { num: 1, rc: false })), id: 'row-budget' },
      { ...row('Keep in history', 'reasoning_preserve', sel('reasoning_preserve', 'Preserve Thinking', TRI, { rc: false })), id: 'row-keep' }
    ] },
    { h: 'Drafting', rows: [
      { ...row('Tokens ahead', 'draft_nmax', sel('draft_nmax', 'Draft n_max', [['Auto', 'Auto'], ...['7', '6', '5', '4', '2'].map(v => [v, v]), ['0', '0, paused']], { live: 1 })), f: 'n_max' },
      { ...row('Evict for prefill', 'spec_prefill_evict', sel('spec_prefill_evict', 'Spec Prefill Evict', [['-1', 'Auto'], ['0', 'Off'], ['8192', 'Over 8,192 tokens'], ['16384', 'Over 16,384 tokens'], ['32768', 'Over 32,768 tokens']], { num: 1 })) },
      { ...row('Skip prefill taps', 'spec_skip_taps', sel('spec_skip_taps', 'Skip Prefill Taps', TRI)) }
    ] },
    { h: 'Looping models', rows: [
      { ...row('Adapter file', 'loop_adapter_path', txt('loop_adapter_path', 'Loop Adapter', { rc: false, ph: 'none', m: 1 })) },
      { ...row('Passes', 'loop_count', txt('loop_count', 'Loop Count', { rc: false, live: 1, parse: int(0, 16, 0), show: v => (Number(v) ? String(v) : ''), ph: 'Auto', auto: '0' })) },
      { l: 'First, last layer', t: 'loop_start', c: ['start', 'end'].map(x => txt('loop_' + x, x === 'start' ? 'Loop Start' : 'Loop End', { rc: false, t: 'loop_' + x, al: 'Loop ' + x + ' layer', parse: int(-1, 256, -1), show: v => (Number(v) === -1 ? '' : String(v)), ph: 'Auto' })) },
      { ...row('Loop KV', 'loop_kv_mode', sel('loop_kv_mode', 'Loop KV Mode', [['auto', 'Auto'], ['shared', 'Shared'], ['per_iter', 'One per pass']], { rc: false })) }
    ] },
    { h: 'Extra arguments', rows: [{ full: 1, l: 'Extra arguments', t: 'extra_args', c: [txt('extra_args', 'Extra Args', { rc: false, ph: 'none, for example --metrics', m: 1 })] }] }
  ];
  const COL_B = [
    { h: 'Compute', rows: [
      { ...row('GPU layers', 'n_gpu_layers', txt('n_gpu_layers', 'GPU Layers', { parse: int(0, 999, 99), show: v => (Number(v) >= 99 ? 'All (' + v + ')' : String(v)), raw: 1 })), f: '-ngl' },
      { l: 'Batch, micro', f: '-b -ub', t: 'n_batch', c: [sel('n_batch', 'Batch (-b)', nums([1024, 2048, 4096, 8192, 16384, 32768]), { num: 1, al: 'Batch' }), sel('n_ubatch', 'UBatch (-ub)', nums([512, 1024, 2048, 4096, 8192, 16384]), { num: 1, al: 'Micro-batch', t: 'n_ubatch' })] },
      { ...row('Fit micro-batch', 'ubatch_fit_nkv', sel('ubatch_fit_nkv', 'Dynamic UBatch', TRI)) },
      { ...row('Flash attention', 'flash_attn', sel('flash_attn', 'Flash Attention', TRI)), f: '-fa' },
      { ...row('Parallel slots', 'parallel', sel('parallel', 'Parallel Slots', [['0', 'Auto'], ...['1', '2', '4', '8'].map(v => [v, v])], { num: 1, auto: '0' })), f: '-np' },
      { ...row('CPU threads', 'threads', txt('threads', 'CPU Threads', { rc: false, parse: int(0, 256, 0), show: v => (Number(v) ? String(v) : ''), ph: 'Auto', auto: '0' })), f: '-t' },
      { ...row('Decode deadline', 'decode_deadline_ms', sel('decode_deadline_ms', 'Decode Deadline', [['-1', 'Auto'], ['0', 'Off'], ['100', '100 ms'], ['200', '200 ms'], ['500', '500 ms']], { num: 1, rc: false, live: 1 })) },
      { ...row('Unload when idle', 'idle_unload_sec', txt('idle_unload_sec', 'Idle Unload TTL', { rc: false, live: 1, parse: (r, fb) => { const s = String(r).trim().toLowerCase(); if (!s || s === 'never') return 0; const m = /^(\d+)\s*(s|sec|m|min)?$/.exec(s); return m ? clamp(m[1] * ((m[2] || '')[0] === 'm' ? 60 : 1), 0, 86400) : fb; }, show: v => (Number(v) ? num(v).replace(/,/g, '') + ' s' : ''), ph: 'Never', auto: '0' })) },
      { ...row('Lock in RAM', 'mlock', chk('mlock', 'mlock', { rc: false, on: 'On', off: 'Off' })), f: '--mlock' },
      { ...row('No mmap', 'no_mmap', chk('no_mmap', 'no-mmap', { rc: false, on: 'On', off: 'Off' })) }
    ] },
    { h: 'Experts and vision', rows: [
      { ...row('Expert cache', 'moe_cache', sel('moe_cache', 'MoE Cache Mode', TRI)) },
      { ...row('Skip cold experts', 'moe_tail_skip', sel('moe_tail_skip', 'MoE Tail Skip', [['-1', 'Auto'], ['0', 'Never, exact'], ['5', 'From rank 5'], ['6', 'From rank 6'], ['7', 'From rank 7']], { num: 1 })) },
      { ...row('Experts in RAM', 'cpu_moe', sel('cpu_moe', 'CPU MoE', TRI)), f: '-cmoe' },
      { ...row('Vision on demand', 'mmproj_lazy_gpu', sel('mmproj_lazy_gpu', 'Lazy Vision GPU', TRI)) }
    ] },
    { h: 'Sampling', live: 1, act: ['samp-clear', 'Clear'], two: 1, rows: [
      samp('samp_temp', 'Temperature', 'samp_temp', '--temp', 'Temperature', '0.70'), samp('samp_top_p', 'Top-P', 'samp_top_p', '--top-p', 'Top-P', '0.90'),
      samp('samp_top_k', 'Top-K', 'samp_top_k', '--top-k', 'Top-K', '40'), samp('samp_min_p', 'Min-P', 'samp_min_p', '--min-p', 'Min-P', '0.05'),
      samp('samp_repeat_penalty', 'Repeat', 'samp_repeat_penalty', '', 'Repeat Penalty', 'Off'), samp('samp_repeat_last_n', 'Over last', 'samp_repeat_last_n', '', 'Repeat Last N', '64'),
      samp('samp_presence_penalty', 'Presence', 'samp_presence_penalty', '', 'Presence Penalty', 'Off'), samp('samp_frequency_penalty', 'Frequency', 'samp_frequency_penalty', '', 'Frequency Penalty', 'Off'),
      samp('samp_dry_multiplier', 'DRY', 'samp_dry_multiplier', '', 'DRY Multiplier', 'Off'), samp('samp_xtc_probability', 'XTC', 'samp_xtc_probability', '', 'XTC Probability', 'Off'),
      samp('samp_typical_p', 'Typical-P', 'samp_typical_p', '', 'Typical-P', 'Off'), samp('samp_seed', 'Seed', 'samp_seed', '', 'Seed', 'Any')
    ] },
    { h: 'Kernels', live: 1, rows: [
      { ...row('HIP graphs', 'env_disable_graphs', sel('env_disable_graphs', 'HIP Graphs', ENV_INV, { rc: false })) },
      { ...row('Kernel fusion', 'env_disable_fusion', sel('env_disable_fusion', 'Kernel Fusion', ENV_INV, { rc: false })) },
      { ...row('Dense FP16', 'env_dense_f16', sel('env_dense_f16', 'Dense FP16 WMMA', ENV, { rc: false })) },
      { ...row('WRES fusion', 'env_wres_fuse', sel('env_wres_fuse', 'WRES Fusion', ENV, { rc: false })) },
      { ...row('Shadow patch', 'env_moe_shadow_patch', sel('env_moe_shadow_patch', 'MoE Shadow Patch', ENV, { rc: false })) }
    ] }
  ];

  const FIELDS = {}, BY_DIFF = { Model: 'model_path', Drafter: 'draft_path', 'Draft Vocab': 'vocab_path', 'Vision (mmproj)': 'mmproj_path' };

  function buildSheet() {
    const ctl = (c, r) => {
      const id = 'c-' + c.k.replace('@', ''), al = ' aria-label="' + esc(c.al || r.l) + '"', tip = c.t ? ' data-tip="' + c.t + '"' : '';
      FIELDS[c.k] = c; BY_DIFF[c.d] = c.k; c.id = id;
      let h;
      if (c.type === 'sel') h = '<select id="' + id + '"' + al + '>' + c.o.map(o => '<option value="' + esc(o[0]) + '">' + esc(o[1]) + '</option>').join('') + '</select>';
      else if (c.type === 'chk') h = '<label class="ck1"><input type="checkbox" id="' + id + '"' + al + '><span></span></label>';
      else h = '<input type="text" id="' + id + '"' + al + (c.m ? ' class="m"' : '') + ' placeholder="' + esc(c.ph || '') + '" autocomplete="off" autocapitalize="none" spellcheck="false"' + (c.list ? ' list="dl-' + id + '"' : '') + '>' +
        (c.list ? '<datalist id="dl-' + id + '">' + c.list.map(o => '<option value="' + esc(o[0]) + '">' + esc(o[1]) + '</option>').join('') + '</datalist>' : '');
      return '<span class="v" data-k="' + c.k + '"' + tip + (c.w ? ' style="flex:' + c.w + '"' : '') + '>' + h + (c.unit ? '<i class="u">' + c.unit + '</i>' : '') + '</span>';
    };
    const line = r => '<div class="r' + (r.full ? ' full' : '') + '" data-tip="' + r.t + '"' + (r.id ? ' id="' + r.id + '"' : '') + '>' +
      (r.full ? '' : '<label for="c-' + r.c[0].k.replace('@', '') + '">' + esc(r.l) + (r.f ? ' <i class="fl">' + esc(r.f) + '</i>' : '') + '</label>') +
      '<span class="vs">' + r.c.map(c => ctl(c, r)).join('') + '</span></div>';
    const sec = s => '<section class="sec' + (s.two ? ' two' : '') + '"' + (s.id ? ' id="' + s.id + '"' : '') + '><div class="h"><h2>' + s.h + '</h2>' +
      (s.live ? '<span class="live">applies live</span>' : '') + (s.act ? '<button type="button" class="t" id="' + s.act[0] + '">' + s.act[1] + '</button>' : '') + '</div>' + s.rows.map(line).join('') + '</section>';
    $('colA').innerHTML = COL_A.map(sec).join('');
    $('colB').innerHTML = COL_B.map(sec).join('');

    for (const c of Object.values(FIELDS)) {
      const el = $(c.id);
      if (c.k === '@engine') { el.addEventListener('change', () => saveEngine(el.value)); continue; }
      if (c.type === 'sel') el.addEventListener('change', () => patch({ [c.k]: c.num ? Number(el.value) : el.value }, c));
      else if (c.type === 'chk') el.addEventListener('change', () => patch({ [c.k]: el.checked }, { ...c, safe: c.k === 'autopilot' && el.checked }));
      else {
        const commit = () => {
          if (!S) return;
          const cur = S.config[c.k];
          const v = c.parse ? c.parse(el.value.replace(/^all.*$/i, '99'), cur) : el.value.trim();
          el.value = c.show ? c.show(v) : v;
          if (String(v) !== String(cur)) patch({ [c.k]: v }, c);
        };
        el.addEventListener('focus', () => { if (c.raw) el.value = String(S ? S.config[c.k] : ''); el.select(); });
        el.addEventListener('change', commit);
        el.addEventListener('blur', () => { if (S) el.value = c.show ? c.show(S.config[c.k]) : (S.config[c.k] ?? ''); });
        el.addEventListener('keydown', e => {
          if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); commit(); el.select(); }
          if (e.key === 'Escape') { el.value = c.show ? c.show(S.config[c.k]) : (S.config[c.k] ?? ''); el.blur(); e.stopPropagation(); }
        });
      }
    }
    $('samp-clear').addEventListener('click', () => {
      patch(Object.fromEntries(Object.keys(FIELDS).filter(k => k.startsWith('samp_')).map(k => [k, ''])), { rc: false });
      toast('Sampling is back to the model’s own defaults');
    });
  }

  let patchBusy = 0;
  async function patch(p, c = {}) {
    patchBusy++;
    if (S) Object.assign(S.config, p);
    try {
      const r = await post('/api/config', { patch: p, recompute: c.rc !== false, overwrite_safe: !!c.safe });
      if (r.models) { MODELS = r.models; }
      if (r.state && patchBusy === 1) { S = r.state; renderState(); }
    } catch (_) { toast('That change was not saved. The launcher did not answer.', true); }
    patchBusy--;
  }
  async function refresh() { S = await api('/api/state'); renderState(); }

  async function saveEngine(mode) {
    const r = await post('/api/settings', { engine_mode: mode === 'native' ? 'native' : 'classic' });
    if (r.settings) SETTINGS = r.settings;
    if (r.state) S = r.state;
    renderState(); renderSetup();
  }

  /* ------------------------------------------------------------ State */
  const ready = p => ['Ready (Idle)', 'Ready', 'Prefilling', 'Decoding'].includes(p);
  const failed = () => S && S.phase === 'Error' && !S.server_running;
  const hasModel = () => !!(S && S.config.model_path);
  const modelName = p => { const m = (MODELS.models || []).find(x => x.path === p); return m ? m.display_name.replace(/-0*1-of-0*\d+$/, '') : stem(p); };
  const address = () => {
    const c = S.config, h = ['0.0.0.0', '::'].includes(c.host) ? '127.0.0.1' : (c.host || '127.0.0.1');
    return String(S.listening_url || 'http://' + h + ':' + c.port + '/').replace(/^(https?:\/\/)(?:0\.0\.0\.0|\[::\]|::):/i, '$1127.0.0.1:');
  };

  function renderStrip() {
    if (!S) return;
    const rocm = S.rocm && S.rocm.available, on = S.server_running, ph = S.phase || 'Stopped';
    const loading = on && !ready(ph);
    let word, s;
    if (!rocm) { word = 'ROCm missing'; s = 'bad'; }
    else if (going === 'stopping') { word = 'Stopping'; s = 'load'; }
    else if (going === 'starting' || going === 'restarting' || loading) { word = going === 'restarting' ? 'Restarting' : loading ? 'Loading model' : 'Starting'; s = 'load'; }
    else if (on) { word = ph === 'Ready (Idle)' ? 'Ready' : ph; s = 'on'; }
    else if (failed()) { word = 'Error'; s = 'bad'; }
    else { word = 'Stopped'; s = 'off'; }
    $('strip').dataset.s = s;
    set($('st-word'), word);
    const c = on && LAUNCHED ? LAUNCHED : S.config;
    set($('st-model'), c.model_path ? modelName(c.model_path) : 'No model chosen');
    $('st-model').title = c.model_path || '';
    const eng = (on ? S.active_engine : S.effective_engine) === 'valinor-native' ? 'Native preview' : 'Classic';
    set($('st-sub'), !c.model_path ? '' : on && ready(ph) ? address().replace(/^https?:\/\//, '').replace(/\/$/, '') + ', ' + eng : eng);

    const run = $('b-run');
    set(run, going === 'stopping' ? 'Stopping' : going === 'starting' ? 'Starting' : on ? 'Stop' : failed() ? 'Start again' : 'Start');
    run.className = on || going === 'stopping' ? 'stop' : 'go';
    run.disabled = !!going || (!on && (!rocm || !hasModel()));
    run.title = !on && !rocm ? 'Install ROCm first' : !on && !hasModel() ? 'Choose a model first' : '';
    $('b-chat').disabled = !(on && going !== 'stopping' && (ready(ph) || S.listening_url));
  }

  const showVal = (k, v) => {
    if (/_path$/.test(k)) return v === '__model_default__' ? 'built in' : v ? stem(v) : 'none';
    const c = FIELDS[k];
    if (!c) return String(v);
    if (c.type === 'chk') return v ? 'on' : 'off';
    if (c.type === 'sel') { const o = c.o.find(x => x[0] === String(v)); return o ? o[1] : String(v); }
    return (c.show ? c.show(v) : String(v)) || c.ph || 'none';
  };

  function renderPending() {
    const d = S.diff || {}, on = S.server_running && !going, pend = !!(on && d.has_changes);
    if (S.server_running && !d.has_changes) LAUNCHED = { ...S.config, '@engine': S.engine_mode };
    if (!S.server_running) LAUNCHED = null;
    const names = [...(d.cold_fields || []), ...(d.hot_fields || [])], live = pend && d.can_hot_reload;
    const b = $('b-apply');
    show(b, pend);
    if (pend) { set(b, live ? 'Apply live' : 'Restart to apply'); b.dataset.live = live ? '1' : ''; }
    $('msg').classList.toggle('pend', pend);
    show($('b-undo'), pend && !!LAUNCHED);
    document.querySelectorAll('.chg').forEach(e => e.classList.remove('chg'));
    if (pend) {
      const parts = names.map(n => {
        const k = BY_DIFF[n], el = k && document.querySelector('[data-k="' + k + '"], [data-f="' + k + '"] .fv');
        if (el) el.classList.add('chg');
        const l = n.replace(/ \(-\w+\)/, ''), now = k === '@engine' ? S.engine_mode : k && S.config[k];
        return k ? l + ' ' + (LAUNCHED && String(LAUNCHED[k]) !== String(now) ? showVal(k, LAUNCHED[k]) + ' → ' : '') + showVal(k, now) : l;
      });
      set($('msg-text'), 'Not in use yet: ' + parts.join(', '));
      set($('msg-side'), live ? 'No restart needed' : 'Needs a restart');
    } else {
      set($('msg-text'), !(S.rocm && S.rocm.available) ? 'Models cannot start until ROCm is installed.' : !hasModel() ? 'The plan for your hardware shows here once a model is chosen.' : String(S.plan_summary || '').replace(/^Safe Plan:/, 'Plan:').replace(/ \| /g, ', '));
      set($('msg-side'), '');
    }
    $('msg').title = $('msg-text').textContent;
    renderUpdLine();
  }

  function renderFiles() {
    const c = S.config, caps = S.model_caps || {};
    const facts = (list, p) => { const it = (MODELS[list] || []).find(x => x.path === p); return it ? it : null; };
    const def = [
      ['model_path', 'Model', 'models', ''],
      ['draft_path', 'Drafter', 'drafters', caps.has_builtin_drafter ? (caps.builtin_drafter_label || 'Built-in drafter') : ''],
      ['vocab_path', 'Draft vocab', 'vocabs', S.default_vocab_path ? stem(S.default_vocab_path) + ', found with the model' : ''],
      ['mmproj_path', 'Vision', 'mmprojs', caps.has_builtin_vision ? (caps.builtin_vision_label || 'Built-in vision') : '']
    ];
    for (const [k, l, list, builtin] of def) {
      const p = c[k] || '', it = facts(list, p), box = document.querySelector('[data-f="' + k + '"]');
      const isDef = p === '__model_default__';
      const compat = (MODELS[list] || []).filter(x => x.compatible !== false).length;
      const name = isDef ? (builtin || 'Built into the model') : p ? (it ? it.display_name.replace(/-0*1-of-0*\d+$/, '') : stem(p)) : 'None';
      let more = [];
      if (it) more = [k === 'draft_path' ? it.caps.family_label : '', k === 'model_path' && it.caps.context_length ? ctxK(it.caps.context_length) + ' context' : '', k === 'model_path' && it.caps.expert_count ? it.caps.expert_count + ' experts' : '', it.shard_count > 1 ? it.shard_count + ' parts' : ''].filter(Boolean);
      else if (!p && k !== 'model_path') more = [compat || builtin ? '1 available' : 'nothing here fits this model'];
      if (!p && compat + (builtin ? 1 : 0) > 1) more = [compat + (builtin ? 1 : 0) + ' available'];
      box.dataset.path = isDef ? (k === 'vocab_path' ? S.default_vocab_path : '') : p;
      html(box, '<label for="fb-' + k + '">' + l + '</label><span class="fv"><button type="button" class="pickb' + (p ? '' : ' auto') + '" id="fb-' + k + '" data-pick="' + k + '" aria-haspopup="listbox"><b class="cut">' + esc(name) + '</b><i>' + more.map(x => '<s>' + esc(x) + '</s>').join('') + '</i></button></span>' +
        '<span class="fs">' + (it ? bytes(it.total_bytes) : '') + '</span>' +
        '<button type="button" class="x" data-clear="' + k + '"' + (p ? '' : ' disabled') + ' aria-label="Clear ' + l.toLowerCase() + '" title="Clear"><svg viewBox="0 0 12 12" aria-hidden="true"><path d="M3 3l6 6M9 3l-6 6"/></svg></button>');
    }
  }

  function renderEst(e) {
    if (!S) return;
    const w = $('est-word'), box = $('est');
    if (!e || !e.available) { box.dataset.v = 'none'; set($('est-num'), 'Choose a model to see what it needs'); set(w, ''); html($('est-bar'), ''); html($('est-parts'), ''); return; }
    const tot = Number(e.total_vram_mib) || 0, bud = Number(e.budget_vram_mib) || 0, ws = Math.max(1, Number(e.world_size) || 1);
    const pct = bud ? tot / bud * 100 : 0, moe = (S.model_caps || {}).expert_count > 0, str = Number(e.host_stream_ffn_layers) || 0;
    const over = e.fits === false || pct > 100.5;
    const tight = !over && pct >= 85 && !moe;
    box.dataset.v = e.pending ? 'wait' : over ? 'over' : tight ? 'tight' : 'ok';
    set($('est-num'), gib(tot) + (bud ? ' of ' + gib(bud) : '') + ' GiB' + (ws > 1 ? ' on each of ' + ws + ' GPUs' : ''));
    $('est-num').title = (e.gpu_total_mib ? 'Card has ' + gib(e.gpu_total_mib) + ' GiB, ' + gib(bud) + ' GiB usable. ' : '') + (e.source === 'native-dry-run' ? 'From a Native dry run.' : 'From the hardware plan.');
    set(w, e.pending ? 'Working it out' : over ? (bud ? gib(tot - bud) + ' GiB too much' : 'Does not fit') : str ? 'Fits, ' + str + ' layer' + (str > 1 ? 's' : '') + ' from RAM' : e.host_embed ? 'Fits, embeddings in RAM' : tight ? 'Tight' : 'Fits');
    const parts = [['Weights', e.weights_mib], ['KV' + (e.kv_host_sparse ? ' (rest in RAM)' : ''), e.kv_mib], ['Scratch', e.scratch_mib], [moe ? 'Expert cache' : 'Drafter', e.dynamic_mib]];
    if (e.has_mmproj) parts.push([!Number(e.vision_mib) && e.mmproj_lazy_gpu ? 'Vision, on demand' : 'Vision', e.vision_mib]);
    const scale = Math.max(tot, bud, 1);
    html($('est-bar'), parts.map((p, i) => Number(p[1]) > 0 ? '<i class="p' + i + '" style="width:' + (p[1] / scale * 100).toFixed(2) + '%"></i>' : '').join('') + (over && bud < tot ? '<s style="left:' + (bud / scale * 100).toFixed(2) + '%"></s>' : ''));
    $('est-bar').setAttribute('aria-label', gib(tot) + ' of ' + gib(bud) + ' GiB');
    $('est-parts').title = over ? e.summary || '' : '';
    html($('est-parts'), parts.map((p, i) => '<span><i class="p' + i + '"></i>' + p[0] + ' <b>' + gib(p[1]) + '</b></span>').join(''));
    if (e.pending) pollEst(); else estTries = 0;
  }
  let estTimer = null, estTries = 0;
  function pollEst() {
    if (estTimer || estTries > 25) return;
    estTimer = setTimeout(async () => {
      estTimer = null; estTries++;
      try { const v = await api('/api/vram-estimate'); S.vram_estimate = v; if (typeof v.revision === 'number') vramRev = v.revision; renderEst(v); renderHead(); } catch (_) {}
    }, 150);
  }

  function renderFields() {
    const c = S.config, caps = S.model_caps || {}, el = S.native_eligibility || {}, native = S.effective_engine === 'valinor-native';
    const lv = caps.reasoning_effort_levels && caps.reasoning_effort_levels.length ? caps.reasoning_effort_levels : ['low', 'medium', 'high'];
    FIELDS.reasoning_effort.o = [['default', 'Model default'], ...lv.map(l => [l, l[0].toUpperCase() + l.slice(1)])];
    html($('c-reasoning_effort'), FIELDS.reasoning_effort.o.map(o => '<option value="' + esc(o[0]) + '">' + esc(o[1]) + '</option>').join(''));
    show($('row-ple'), S.plan_has_ple);
    const think = caps.probed && (caps.supports_thinking || caps.supports_reasoning_effort);
    show($('sec-think'), think); show($('row-think'), caps.supports_thinking); show($('row-budget'), caps.supports_thinking);
    show($('row-effort'), caps.supports_reasoning_effort); show($('row-keep'), caps.supports_reasoning_preserve);
    $('row-disk').classList.toggle('dim', !native);
    set($('row-disk').querySelector('.u'), native ? 'SSD' : 'Native only');

    for (const f of Object.values(FIELDS)) {
      const e = $(f.id), v = f.k === '@engine' ? (el.eligible && S.engine_mode === 'native' ? 'native' : 'classic') : c[f.k];
      const cell = e.closest('.v');
      cell.classList.toggle('auto', f.type !== 'chk' && (isAuto(v) || (f.auto !== undefined && String(v) === f.auto)));
      if (f.type === 'chk') { e.checked = !!v; set(cell.querySelector('span'), v ? f.on : f.off); cell.classList.toggle('auto', !v); continue; }
      if (f.type === 'sel') {
        const s = String(v ?? '');
        if (![...e.options].some(o => o.value === s)) e.add(new Option(s, s));
        if (e.value !== s) e.value = s;
      } else if (document.activeElement !== e) e.value = f.show ? f.show(v) : (v ?? '');
    }
    for (const id of ['c-engine', 'set-engine']) {
      const s = $(id), o = s.querySelector('[value=native]');
      o.disabled = !el.eligible;
      s.value = el.eligible && S.engine_mode === 'native' ? 'native' : 'classic';
      s.closest('.r').dataset.extra = el.eligible ? 'This model and GPU can use Native.' : (el.lock_reason || 'Only Classic works with this model and GPU.');
    }
    set($('set-engine-note'), $('set-engine').closest('.r').dataset.extra);
    for (const k of ['kv_type_k', 'kv_type_v']) {
      const o = $('c-' + k).querySelector('[value=q6_0]');
      o.disabled = !native; set(o, native ? 'q6' : 'q6, Native only');
    }
  }

  function renderProfiles() {
    const ps = S.profiles || [], a = S.active_profile || '';
    if (html($('prof-sel'), '<option value="">' + (ps.length ? 'None loaded, ' + ps.length + ' saved' : 'None saved yet') + '</option>' + ps.map(p => '<option value="' + esc(p) + '">' + esc(p) + '</option>').join('')) || $('prof-sel').value !== a) $('prof-sel').value = a;
    $('prof-sel').classList.toggle('auto', !a);
    $('prof-del').disabled = !a;
    $('prof-save').disabled = !a;
    $('prof-save').title = a ? 'Save the current settings over “' + a + '”' : 'Use “Save as” to name a new profile';
  }

  function renderState() {
    if (!S) return;
    renderPending(); renderStrip(); renderProfiles(); renderFiles(); renderFields();
    if (typeof S.vram_estimate_revision === 'number') vramRev = S.vram_estimate_revision;
    renderEst(S.vram_estimate);
    const first = !hasModel();
    show($('cfg'), !first); show($('pick'), first);
    if (first) renderPick();
    renderHead(); renderCli();
    show($('memd'), S.platform === 'linux');
  }

  async function renderCli() {
    try {
      const r = await api('/api/cli');
      const t = r.cli || '';
      html($('cli-pane'), esc(t).replace(/(^|\s)(--?[a-z][\w-]*)/g, '$1<b>$2</b>'));
      $('cli-pane').dataset.cli = t;
    } catch (_) {}
  }

  /* ------------------------------------------------------------ File picker */
  const KINDS = {
    model_path: { list: 'models', what: 'model', filter: 'gguf' }, draft_path: { list: 'drafters', what: 'drafter', filter: 'gguf' },
    vocab_path: { list: 'vocabs', what: 'draft vocab', filter: 'bin' }, mmproj_path: { list: 'mmprojs', what: 'vision projector', filter: 'gguf' }
  };
  const folderOf = it => it.folder || it.path.slice(0, Math.max(it.path.lastIndexOf('\\'), it.path.lastIndexOf('/')));
  const mrow = (it, model) => {
    const k = it.caps || {};
    return '<b class="cut">' + esc(it.display_name.replace(/-0*1-of-0*\d+$/, '')) + '</b><span class="cut">' + esc(k.family_label || '') + '</span>' +
      (model ? '<span class="n1">' + (k.expert_count ? k.expert_count : '') + '</span><span class="n1">' + ctxK(k.context_length) + '</span>' : '') +
      '<span class="n1">' + bytes(it.total_bytes) + '</span>';
  };
  const mhead = model => '<div class="mh" aria-hidden="true"><span>Name</span><span>Family</span>' + (model ? '<span class="n1">Experts</span><span class="n1">Context</span>' : '') + '<span class="n1">Size</span></div>';
  let pk = null;
  function openPicker(k, btn) {
    const K = KINDS[k], caps = S.model_caps || {};
    pk = { k, btn, i: 0, items: [] };
    const all = (MODELS[K.list] || []).filter(x => k === 'model_path' || x.compatible !== false).map(it => ({ v: it.path, it }));
    if (k === 'draft_path' && caps.has_builtin_drafter) all.unshift({ v: '__model_default__', t: 'Built into the model', s: caps.builtin_drafter_label });
    if (k === 'vocab_path' && S.default_vocab_path) all.unshift({ v: '__model_default__', t: stem(S.default_vocab_path), s: 'Found with the model' });
    if (k === 'mmproj_path' && caps.has_builtin_vision) all.unshift({ v: '__model_default__', t: 'Built into the model', s: caps.builtin_vision_label });
    if (k !== 'model_path') all.push({ v: '', t: 'None', s: k === 'mmproj_path' ? 'Text only' : k === 'draft_path' ? 'No drafting' : '' });
    const cur = S.config[k] || '';
    if (cur && !all.some(x => x.v === cur)) all.unshift({ v: cur, t: stem(cur), s: 'Chosen by hand' });
    pk.all = all;
    $('picker').className = k === 'model_path' ? 'wide' : '';
    const q = $('pk-q'); q.value = ''; q.placeholder = 'Filter ' + (k === 'model_path' ? 'models' : K.what + 's') + ' by name or folder'; q.setAttribute('aria-label', q.placeholder);
    show($('picker'), true); btn.setAttribute('aria-expanded', 'true');
    drawPicker(Math.max(0, all.findIndex(x => x.v === cur)));
    const r = btn.closest('.f').getBoundingClientRect(), p = $('picker');
    p.style.left = r.left + 'px'; p.style.top = r.bottom + 'px';
    p.style.width = Math.min(Math.max(r.width, k === 'model_path' ? 690 : 0), innerWidth - r.left - 16) + 'px';
    q.focus();
  }
  function drawPicker(i = 0) {
    const q = $('pk-q').value.trim().toLowerCase(), model = pk.k === 'model_path', cur = S.config[pk.k] || '';
    pk.items = pk.all.filter(x => !q || (x.it ? x.it.display_name + ' ' + folderOf(x.it) + ' ' + (x.it.caps || {}).family_label : x.t + ' ' + x.s).toLowerCase().includes(q));
    pk.i = clamp(i, 0, Math.max(0, pk.items.length - 1));
    $('pk-list').innerHTML = pk.items.length ? mhead(model) + pk.items.map((x, n) => '<div class="mr" role="option" id="pk-' + n + '" data-n="' + n + '" aria-selected="' + (x.v === cur) + '" title="' + esc(x.it ? x.it.path : '') + '">' +
      (x.it ? mrow(x.it, model) : '<b class="cut">' + esc(x.t) + '</b><span class="cut">' + esc(x.s || '') + '</span>') + '</div>').join('') : '<p class="n">' + (q ? 'Nothing matches “' + esc(q) + '”.' : 'No files found in your model folders.') + '</p>';
    markPicker();
  }
  function markPicker() {
    $('pk-list').querySelectorAll('.mr').forEach(e => { const on = Number(e.dataset.n) === pk.i; e.classList.toggle('at', on); if (on) e.scrollIntoView({ block: 'nearest' }); });
    $('pk-q').setAttribute('aria-activedescendant', pk.items.length ? 'pk-' + pk.i : '');
  }
  function closePicker(back = true) {
    if (!pk) return;
    const id = pk.btn.id; pk = null; show($('picker'), false);
    const b = $(id); if (b) { b.setAttribute('aria-expanded', 'false'); if (back) b.focus(); }
  }
  function choose(n) { const x = pk.items[n], k = pk.k; if (!x) return; closePicker(); if (x.v !== (S.config[k] || '')) patch({ [k]: x.v }); }
  async function browseFile(k) {
    const r = await post('/api/dialog/file', { title: 'Select ' + k, filter: KINDS[k].filter });
    if (r.ok && r.path) patch({ [k]: r.path });
    else if (!r.has_gui) toast('No file window on this machine. Add the folder under Settings instead.', true);
  }
  async function rescan() {
    const r = await post('/api/models/rescan');
    if (r.models) { MODELS = r.models; if (S) renderState(); toast(MODELS.models.length + ' model' + (MODELS.models.length === 1 ? '' : 's') + ' found'); }
  }

  /* ------------------------------------------------------------ First run */
  function renderPick() {
    const m = MODELS.models || [], d = (SETTINGS && SETTINGS.scan_dirs) || [];
    set($('pick-sub'), m.length ? m.length + ' found on this machine. Pick one and the settings are worked out for your hardware. You can change any of them before starting.'
      : 'No .gguf files were found in your model folders. Add the folder where you keep them, or choose a file directly.');
    html($('pick-list'), m.length ? mhead(true) + m.map(it => '<button type="button" class="mr" data-model="' + esc(it.path) + '" title="' + esc(it.path) + '">' + mrow(it, true) + '</button>').join('') : '');
    renderDirs(d);
  }
  function renderDirs(d) {
    document.querySelectorAll('.dirs').forEach(el => html(el, d.length ? d.map((x, i) => '<div class="dir"><span class="m cut" title="' + esc(x) + '">' + esc(x) + '</span><button type="button" class="t" data-dir="' + i + '" aria-label="Remove ' + esc(x) + '">Remove</button></div>').join('') : '<p class="n">No folders yet.</p>'));
  }
  async function saveDirs(dirs) {
    const r = await post('/api/settings', { scan_dirs: dirs });
    SETTINGS = r.settings; MODELS = await api('/api/models'); renderState(); renderSetup();
  }
  async function addDir(path) {
    if (path && !((SETTINGS.scan_dirs || []).includes(path))) { await saveDirs([...(SETTINGS.scan_dirs || []), path]); toast('Added ' + path); }
  }
  async function askDir(title) { const d = await post('/api/dialog/folder', { title }); return d.ok && d.path ? d.path : ''; }

  /* ------------------------------------------------------------ Headline: what matters now */
  let headKey = '';
  function renderHead() {
    if (!S) return;
    const rocm = S.rocm || {}, on = S.server_running, loading = going === 'starting' || going === 'restarting' || (on && !ready(S.phase));
    const mode = !rocm.available ? 'rocm' : loading ? 'load' : on ? 'num' : failed() ? 'err' : !hasModel() ? 'first' : 'stop';
    show($('h-num'), mode === 'num'); show($('h-msg'), mode !== 'num');
    $('head').dataset.m = mode;
    if (mode === 'load' && !loadSince) loadSince = Date.now();
    if (mode !== 'load') loadSince = 0;
    if (mode !== headKey) { headKey = mode; phaseLog(mode); }
    if (mode === 'num') return;
    const e = S.vram_estimate || {}, hw = (T && T.hw) || {}, gp = gpuList(hw), ws = Math.max(1, e.world_size || 1);
    const need = e.available ? gib(e.total_vram_mib) + ' of ' + gib(e.budget_vram_mib) + ' GiB' + (ws > 1 ? ' on each GPU' : '') : '';
    const gpus = gp.map(g => shortGpu(g.name) + ' ' + Math.round(g.vram_total_mib / 1024) + ' GiB').join(', ') || S.hw_banner;
    const runtime = rocm.available ? (/([\d.]+)[\\/]?$/.exec(rocm.detected_dir || '') ? 'ROCm ' + /([\d.]+)[\\/]?$/.exec(rocm.detected_dir)[1] : 'ROCm') + ' found' : '';
    let t, p = '', l = [], a = '', bar = -1;
    if (mode === 'rocm') {
      const dl = UPD && UPD.rocm_state || {}, act = ['downloading', 'applying'].includes(dl.phase);
      t = rocm.error_kind === 'runtime' ? 'A runtime file is missing' : 'The ROCm runtime is missing';
      p = act ? (dl.message || 'Downloading') + (dl.speed_bps > 0 ? ', ' + bytes(dl.downloaded_bytes) + ' of ' + bytes(dl.total_bytes) + ' at ' + bytes(dl.speed_bps) + '/s' : '') : (rocm.error || 'AMD ROCm was not found.');
      if (act) bar = dl.total_bytes ? dl.downloaded_bytes / dl.total_bytes * 100 : 0;
      else a = '<button type="button" class="b go" data-rocm="download">Download ROCm 10.2</button><button type="button" class="b" data-rocm="browse">Choose folder…</button><button type="button" class="b" data-rocm="recheck">Check again</button><button type="button" class="b" data-rocm="guide">Install guide</button>';
    } else if (mode === 'load') {
      const g = gp[0], want = (e.total_vram_mib || 0) + 0, sec = Math.floor((Date.now() - loadSince) / 1000);
      t = (going === 'restarting' ? 'Restarting' : 'Loading') + ', ' + (sec < 60 ? sec + ' s' : Math.floor(sec / 60) + ' min ' + (sec % 60) + ' s');
      if (g && want) { bar = clamp(g.vram_used_mib / want * 100, 0, 100); l.push(['Video memory', gib(g.vram_used_mib) + ' GiB in use on GPU 0, about ' + gib(want) + ' when loaded']); }
      const mf = (MODELS.models || []).find(x => x.path === S.config.model_path);
      l.push(['Reading', rate(hw.disk_read_bps) + ' from disk' + (mf ? ', the model is ' + bytes(mf.total_bytes) : '')]);
    } else if (mode === 'err') {
      const why = (T && T.last_error) || 'The server exited while starting.';
      t = 'The server stopped with an error'; p = why.replace(/[.\s]*$/, '.');
      if (/memory|alloc|oom/i.test(why)) { l.push(['Likely cause', 'Not enough video memory for this context']); l.push(['Try', 'A smaller context, or q4 for KV keys and values']); a = '<button type="button" class="b" data-go="c-n_ctx">Change context</button>'; }
      a += '<button type="button" class="b" data-go="log">Read the log</button>';
    } else if (mode === 'first') {
      t = 'This machine'; l = [['Runtime', runtime], ['GPUs', gpus], ['Memory', S.hw_banner.split('·').pop().trim()]];
    } else {
      const over = e.available && e.fits === false;
      t = over ? 'This will not fit' : 'Ready to start';
      p = over ? (e.summary || '') : '';
      l = over ? [['GPUs', gpus]] : [['Runtime', runtime], ['GPUs', gpus]];
      if (!over) { l.push(['Needs', need]); l.push(['Address', address().replace(/\/$/, '')]); }
      if (over) a = '<button type="button" class="b" data-go="c-n_ctx">Change context</button><button type="button" class="b" data-go="c-kv_type_k">Change KV types</button>';
    }
    $('h-msg').className = mode === 'rocm' || mode === 'err' || (mode === 'stop' && e.available && e.fits === false) ? 'bad' : '';
    set($('hm-t'), t); set($('hm-p'), p); show($('hm-p'), !!p);
    show($('hm-bar'), bar >= 0); if (bar >= 0) $('hm-bar').firstChild.style.width = bar.toFixed(1) + '%';
    html($('hm-l'), l.filter(x => x[1]).map(x => '<div><dt>' + x[0] + '</dt><dd class="cut" title="' + esc(x[1]) + '">' + esc(x[1]) + '</dd></div>').join(''));
    html($('hm-a'), a); show($('hm-a'), !!a);
  }

  /* ------------------------------------------------------------ Telemetry */
  const gpuList = hw => { const a = hw.gpus || [], d = a.filter(g => g.is_discrete); return d.length ? d : a.filter(g => g.is_amd); };
  const shortGpu = n => String(n || '').replace(/^AMD\s+/i, '').replace(/^Radeon(\(TM\))?\s+/i, '');
  const rate = bps => { const m = Number(bps || 0) / 1e6; return m >= 1000 ? (m / 1000).toFixed(1) + ' GB/s' : (m < 10 ? m.toFixed(1) : m.toFixed(0)) + ' MB/s'; };
  const own = {};               // per-GPU history the API does not keep
  const N = 90;
  function plot(id, arr, o = {}) {
    // one form for every reading: frame = full scale, area = history, right edge = now
    const max = o.max || 100, v = (arr || []).slice(-N), n = v.length, X = i => (N - n + i) / (N - 1) * 180, Y = x => 38 - clamp(x, 0, max) / max * 36;
    let d = '';
    if (n > 1) d = v.map((x, i) => (i ? 'L' : 'M') + X(i).toFixed(1) + ' ' + Y(x).toFixed(1)).join('');
    const now = n ? v[n - 1] : 0;
    return '<svg class="pl' + (o.cls ? ' ' + o.cls : '') + '" id="' + id + '" viewBox="0 0 180 40" preserveAspectRatio="none" role="img" aria-label="' + esc(o.al || '') + '">' +
      (o.level && n ? '<rect class="lv" x="0" width="180" y="' + Y(now).toFixed(1) + '" height="' + (38 - Y(now)).toFixed(1) + '"/>' : '') +
      (n < N ? '<path class="no" d="M0 38.5H' + X(0).toFixed(1) + '"/>' : '') +
      (d && !o.level ? '<path class="ar" d="' + d + 'L180 38L' + X(0).toFixed(1) + ' 38Z"/>' : '') +
      '<path class="bl" d="M' + (n < N && !o.level ? X(0).toFixed(1) : 0) + ' 38.5H180"/>' + (o.mark ? '<path class="mk" d="M0 ' + Y(o.mark).toFixed(1) + 'H180"/>' : '') + (d ? '<path class="ln" d="' + d + '"/>' : '') + '</svg>';
  }
  const cell = (a, b, cls = '') => '<div class="rd ' + cls + '"><b>' + a + '</b><span>' + b + '</span></div>';

  function renderHw(d) {
    const hw = d.hw || {}, H = hw.history || {}, gp = gpuList(hw), e = S && S.vram_estimate || {}, on = d.server_running;
    const inf = d.inference || {};
    let h = '', marked = false;
    gp.forEach((g, i) => {
      const o = own[i] || (own[i] = { u: [], v: [] });
      o.u.push(g.gpu_util_pct || 0); o.v.push(g.vram_pct || 0); if (o.u.length > N) { o.u.shift(); o.v.shift(); }
      const u = i === 0 && H.gpu && H.gpu.length > 1 ? H.gpu : o.u, v = i === 0 && H.vram && H.vram.length > 1 ? H.vram : o.v;
      const mark = e.available && i < (e.world_size || 1) && g.vram_total_mib ? e.total_vram_mib / g.vram_total_mib * 100 : 0;
      if (mark > 0 && mark <= 100) marked = true;
      h += '<div class="dv"><div class="nm"><b>GPU ' + i + '</b><span class="cut" title="' + esc(g.name) + '">' + esc(shortGpu(g.name)) + '</span></div>' +
        cell(Math.round(g.gpu_util_pct || 0) + '%', 'load') + plot('g' + i, u, { al: 'GPU ' + i + ' load' }) +
        cell(gib(g.vram_used_mib), 'of ' + gib(g.vram_total_mib, 0) + ' GiB', g.vram_pct > 97 ? 'hot' : '') + plot('v' + i, v, { level: 1, mark: mark > 100 ? 0 : mark, al: 'GPU ' + i + ' memory' }) + '</div>';
    });
    h += '<div class="dv"><div class="nm"><b>System</b><span>CPU, RAM</span></div>' + cell(Math.round(hw.cpu_pct || 0) + '%', 'load') + plot('cpu', H.cpu, { al: 'CPU load' }) +
      cell(gib(hw.ram_used_mib), 'of ' + gib(hw.ram_total_mib, 0) + ' GiB', hw.ram_pct > 95 ? 'hot' : '') + plot('ram', H.ram, { level: 1, al: 'RAM in use' }) + '</div>';
    const w = Math.max(hw.disk_write_bps || 0, hw.disk_hot_write_bps || 0), high = hw.has_disk && w >= 50e6, warm = hw.has_disk && !high && w >= 20e6;
    const sp = b => (hw.has_disk ? rate(b).split(' ') : ['—', '']);
    const r1 = sp(hw.disk_read_bps), w1 = sp(w), mx = a => Math.max(100, ...(a || []).filter(Number.isFinite));
    h += '<div class="dv"><div class="nm"><b>Disk</b><span>all drives</span></div>' + cell(r1[0], r1[1] + ' read') + plot('dr', H.disk_r, { max: mx(H.disk_r), al: 'Disk read' }) +
      cell(w1[0], w1[1] + ' write', high ? 'hot' : warm ? 'warm' : '') + plot('dw', H.disk_w, { max: mx(H.disk_w), cls: high ? 'hot' : '', al: 'Disk write' }) + '</div>';
    html($('hw-rows'), h);
    set($('hw-note'), 'last 90 seconds' + (marked ? ', dashed line is the VRAM estimate' : ''));

    let a;
    if (on && inf.arena_alloc_mib > 0) {
      a = ['Expert arena in RAM <b>' + gib(inf.arena_alloc_mib) + ' GiB</b>', hw.ram_total_mib && Math.round(inf.arena_alloc_mib / hw.ram_total_mib * 100) + '% of RAM',
        inf.arena_used_mib > 0 && gib(inf.arena_used_mib) + ' used', inf.arena_pinned_mib > 0 && inf.arena_pinned_mib < inf.arena_alloc_mib && gib(inf.arena_pinned_mib) + ' pinned', inf.arena_slots > 0 && num(inf.arena_slots) + ' slots'];
    } else if (on) a = hw.engine_ram_mib > 0 ? 'The server itself uses <b>' + gib(hw.engine_ram_mib) + ' GiB</b> of RAM, with no arena' : 'No arena in RAM';
    else a = 'The server is not using any RAM';
    fit($('arena'), ...[].concat(a));
    show($('wear'), high);
    if (high) set($('wear'), 'Heavy writes to ' + (hw.disk_hot_write_dev || 'the disk') + ' are wearing the SSD. RAM is probably full and paging.');
  }

  let recent = [], active = [];
  function renderNumbers(d) {
    const i = d.inference || {}, caps = S && S.model_caps || {};
    const n = i.current_tg_tps > 0;
    set($('tg'), n ? i.current_tg_tps.toFixed(1) : '—');
    $('big').classList.toggle('past', !i.is_live_tg);
    set($('tg-sub'), i.is_live_tg ? 'tokens/s, ' + num(i.live_gen_tokens) + ' written' : n ? 'tokens/s, last request' : 'no requests yet');
    set($('pp'), i.current_pp_tps > 0 ? num(i.current_pp_tps) : '—');
    fit($('pp-sub'), i.is_live_pp ? 'prefill t/s' : 'prefill tokens/s', i.is_live_pp && Math.round((i.live_prompt_progress || 0) * 100) + '% read');
    set($('da'), i.has_draft_stats ? clamp(i.last_draft_acc_pct, 0, 100).toFixed(1) + '%' : '—');
    fit($('da-sub'), i.has_draft_stats || (S && S.config.draft_path) ? 'draft accepted' : 'no drafter', i.has_draft_stats && i.last_draft_mean_len > 0 && i.last_draft_mean_len.toFixed(1) + ' a step');
    set($('moe'), i.has_moe_stats ? i.moe_hit_pct.toFixed(1) + '%' : '—');
    fit($('moe-sub'), i.has_moe_stats || !caps.expert_count ? 'expert hits' : 'expert cache idle', i.has_moe_stats ? num(i.moe_pool_used) + '/' + num(i.moe_pool_cap) : !caps.expert_count && 'not MoE');
  }
  function renderSky() {
    const done = recent.filter(r => r.tg_tps > 0 && r.gen_tokens > 1).slice(0, 80).reverse(), live = active.filter(r => r.phase === 'decode' && r.tg_tps > 0);
    const all = [...done, ...live], slots = Math.max(36, all.length), max = Math.max(1, ...all.map(r => r.tg_tps)) * 1.06, W = slots * 5;
    const svg = $('sky-svg');
    const srt = done.map(r => r.tg_tps).sort((a, b) => a - b), med = srt.length ? srt[Math.floor(srt.length / 2)] : 0;
    svg.setAttribute('viewBox', '0 0 ' + W + ' 60');
    html(svg, all.map((r, i) => { const y = 60 - r.tg_tps / max * 60, x = (slots - all.length + i) * 5; return '<g data-i="' + i + '"><rect class="hit" x="' + x + '" y="0" width="5" height="60"/><rect class="' + (i >= done.length ? 'now' : '') + '" x="' + (x + 1) + '" y="' + y.toFixed(1) + '" width="4" height="' + (60 - y).toFixed(1) + '"/></g>'; }).join('') +
      (med ? '<path class="md" d="M0 ' + (60 - med / max * 60).toFixed(1) + 'H' + W + '"/>' : ''));
    svg._rows = all;
    if (!svg._at) set($('sky-note'), done.length ? 'last ' + done.length + ' request' + (done.length === 1 ? '' : 's') + ', median ' + med.toFixed(1) : '');
  }

  const NIL = '<i>—</i>';
  let reqCount = 0;
  function renderReq() {
    const pics = r => { const n = r.vision_images > 0 ? r.vision_images : r.has_vision ? 1 : 0; return n ? ' <i title="' + n + ' image' + (n > 1 ? 's' : '') + ' in this request">+' + n + ' img</i>' : ''; };
    const a = active.map(r => {
      const pre = r.phase !== 'decode', pc = Math.round((r.prompt_progress || 0) * 100), tot = r.prompt_total || r.prompt_tokens;
      return '<tr class="on"><td><u style="width:' + (pre ? (pc / .21).toFixed(1) + '%' : 'calc(' + (100 / .21).toFixed(1) + '% + .9rem)') + '"></u>' + esc(r.timestamp) + pics(r) + '</td><td>' + (tot ? num(tot) : NIL) + '</td><td>' + (pre ? pc + '%' : r.pp_tps > 0 ? num(r.pp_tps) : NIL) + '</td><td>' + (pre ? NIL : num(r.gen_tokens)) + '</td><td>' + (!pre && r.gen_tokens > 1 && r.tg_tps > 0 ? r.tg_tps.toFixed(1) : NIL) + '</td><td>' + (pre ? 'reading' : 'writing') + '</td><td>' + (Number(r.elapsed_ms || 0) / 1000).toFixed(1) + ' s</td></tr>';
    });
    const b = recent.map(r => '<tr><td>' + esc(r.timestamp) + pics(r) + '</td><td>' + num(r.prompt_tokens) + '</td><td>' + (r.pp_tps > 0 ? num(r.pp_tps) : NIL) + '</td><td>' + num(r.gen_tokens) + '</td><td>' + (r.gen_tokens > 1 && r.tg_tps > 0 ? r.tg_tps.toFixed(1) : NIL) + '</td><td>' + (r.has_draft ? Math.round(clamp(r.draft_acc_pct, 0, 100)) + '%' + (r.draft_mean_len > 0 ? ' ×' + r.draft_mean_len.toFixed(1) : '') : NIL) + '</td><td>' + (Number(r.total_ms || 0) / 1000).toFixed(1) + ' s</td></tr>');
    const w = $('req-wrap'), rows = a.concat(b), u = w.querySelector('tbody tr') ? w.querySelector('tbody tr').offsetHeight : 20, keep = w.scrollTop > 4 && rows.length > reqCount;
    if (html($('req-body'), rows.length ? rows.join('') : '<tr class="none"><td colspan="7">' + (S && S.server_running ? 'Waiting for the first request.' : 'Requests show up here while the server runs.') + '</td></tr>') && keep) w.scrollTop += (rows.length - reqCount) * u;
    reqCount = rows.length;
    set($('req-note'), rows.length ? (active.length ? active.length + ' active, ' : '') + recent.length + ' finished' : '');
  }

  async function pollTel() {
    let d;
    try { d = await api('/api/telemetry'); } catch (_) { return; }
    T = d;
    if (!S) return;
    const flip = S.server_running !== d.server_running || (S.phase !== d.phase && (ready(d.phase) !== ready(S.phase)));
    Object.assign(S, { server_running: d.server_running, phase: d.phase, listening_url: d.listening_url });
    if (d.active_engine) S.active_engine = d.active_engine;
    if (typeof d.models_revision === 'number' && d.models_revision !== modelsRev) {
      const first = modelsRev < 0; modelsRev = d.models_revision;
      if (!first) api('/api/models').then(m => { MODELS = m; renderState(); }).catch(() => {});
    }
    if (d.vram_estimate && d.vram_estimate_revision !== vramRev) { vramRev = d.vram_estimate_revision; S.vram_estimate = d.vram_estimate; renderEst(d.vram_estimate); }
    active = d.server_running ? (d.active_requests || []) : [];
    recent = (d.recent_requests || []).slice(0, 80);
    renderStrip(); renderHw(d); renderNumbers(d); renderSky(); renderReq(); renderHead();
    if (flip && !going) refresh().catch(() => {});
  }

  /* ------------------------------------------------------------ Log */
  let seq = 0, kept = 0, logPref = false, logNow = null, logAuto = false;
  async function pollLog() {
    try {
      const r = await api('/api/logs?since=' + seq);
      if (!r.lines || !r.lines.length) return;
      const p = $('log-pane'), f = document.createDocumentFragment();
      for (const l of r.lines) { const e = document.createElement('div'); e.textContent = l.text; if (/\b(error|failed|fatal|exception|out of memory|OutOfMemory)\b/i.test(l.text)) e.className = 'er'; f.append(e); }
      p.append(f);
      while (p.childElementCount > 2000) p.firstChild.remove();
      seq = r.last_seq; kept = r.total_kept;
      if ($('follow').checked) p.scrollTop = p.scrollHeight;
      logNote();
    } catch (_) {}
  }
  const cliTab = () => $('tab-cli').getAttribute('aria-selected') === 'true';
  function logNote() { set($('log-note'), cliTab() ? 'What Start runs, with the current settings' : num(kept) + ' lines'); }
  function logSize() {
    const auto = logAuto && logNow === null, open = auto || (logNow === null ? logPref : logNow);
    document.body.classList.toggle('log-open', open); document.body.classList.toggle('log-auto', auto && !logPref);
    set($('log-size'), open ? 'Shrink' : 'Expand'); $('log-size').setAttribute('aria-expanded', String(open));
    if ($('follow').checked) requestAnimationFrame(() => { $('log-pane').scrollTop = $('log-pane').scrollHeight; });
  }
  function phaseLog(mode) { logAuto = mode === 'load' || mode === 'err'; logNow = null; logSize(); }
  function logTab(cli) {
    $('tab-log').setAttribute('aria-selected', String(!cli)); $('tab-cli').setAttribute('aria-selected', String(cli));
    document.body.classList.toggle('cli-tab', cli); show($('log-pane'), !cli); show($('cli-pane'), cli); show($('follow-l'), !cli); show($('log-clear'), !cli); logNote();
    if (!cli && $('follow').checked) $('log-pane').scrollTop = $('log-pane').scrollHeight;
  }

  /* ------------------------------------------------------------ Help: one fixed place, no question marks */
  function bindHelp() {
    const box = $('help'); let cur = null, tm = null;
    const draw = el => {
      const d = (window.VALINOR_TOOLTIPS || {})[el.dataset.tip];
      if (!d) return;
      const up = el.closest('[data-extra]'), path = el.dataset.path, x = (path ? path : '') || (up ? up.dataset.extra : '');
      const good = String(d.good || '').replace(/\s*Hot-reloadable( live)?( without restarting| via [^!.]*)?[!.]/i, '');
      html(box, '<p><b>' + esc(d.title) + '</b>' + (d.hot ? '<i>Applies live</i>' : '') + (x ? '<span class="' + (path ? 'm ' : '') + 'cut" title="' + esc(x) + '">' + esc(x) + '</span>' : '') + '</p><p>' + esc(d.eli5) + (good ? ' <b>Good for</b> ' + esc(good) : '') + '</p>');
      box.classList.add('on');
    };
    const hide = () => { cur = null; box.classList.remove('on'); };
    const over = (el, wait) => { if (el === cur) return; clearTimeout(tm); if (!el) { tm = setTimeout(hide, 220); cur = null; return; } cur = el; tm = setTimeout(() => draw(el), box.classList.contains('on') ? 60 : wait); };
    document.addEventListener('mouseover', e => { if (!e.target.closest('#help')) over(e.target.closest('[data-tip]'), 380); });
    document.addEventListener('mouseleave', () => over(null));
    document.addEventListener('focusin', e => { const el = e.target.closest('[data-tip]'); if (el && e.target.matches(':focus-visible')) { over(el, 0); e.target.setAttribute('aria-describedby', 'help'); } });
    document.addEventListener('focusout', e => { if (e.target.closest && e.target.closest('[data-tip]')) over(null); });
  }

  /* ------------------------------------------------------------ Updates and ROCm download */
  let updLater = false, rocmWas = '';
  const UPD_BUSY = ['downloading', 'verifying', 'applying', 'restarting'];
  function renderUpdLine() {
    const i = UPD && UPD.info || {}, st = UPD && UPD.state || {}, busy = UPD_BUSY.includes(st.phase), b = $('b-upd-line');
    const pend = $('msg').classList.contains('pend');
    const on = !pend && !busy && i.checked && i.update_available && !updLater;
    show(b, on); show($('b-upd-later'), on);
    set(b, 'Version ' + (i.remote_tag || i.remote_short_commit || '') + ' is out');
    if (!pend) set($('msg-side'), busy ? st.message + (st.total_bytes && st.phase === 'downloading' ? ' ' + Math.round(st.downloaded_bytes / st.total_bytes * 100) + '%' : '') : '');
    $('b-setup').classList.toggle('dot', !!(i.checked && i.update_available));
  }
  async function pollUpd() {
    try { UPD = await api('/api/update'); } catch (_) { return; }
    const i = UPD.info || {}, st = UPD.state || {}, r = UPD.rocm_state || {}, avail = !!(i.checked && i.update_available), busy = UPD_BUSY.includes(st.phase);
    if (S) renderUpdLine();
    set($('upd-cur'), (i.current_short_commit || 'unknown') + ', built ' + String(i.current_date || 'unknown').replace('T', ' ').replace(/:\d\dZ$/, ''));
    set($('upd-word'), busy ? 'Updating' : avail ? i.remote_tag + ' available' : i.checked ? 'Up to date' : '');
    set($('upd-text'), i.error ? i.error : busy ? st.message + (st.speed_bps > 0 ? ', ' + bytes(st.speed_bps) + '/s' : '') : avail ? (i.remote_tag || i.remote_short_commit) + (i.asset_size ? ', ' + bytes(i.asset_size) : '') + '. ' + (i.notes || '')
      : i.checked ? 'You have the latest release' + (i.remote_tag ? ', ' + i.remote_tag : '') + '.' : 'Not checked yet.');
    show($('upd-prog'), busy); if (busy && st.total_bytes) $('upd-prog').querySelector('i').style.width = Math.min(100, st.downloaded_bytes / st.total_bytes * 100) + '%';
    $('upd-apply').disabled = !avail || busy; $('upd-back').disabled = !i.can_rollback || busy;
    const act = ['downloading', 'applying'].includes(r.phase);
    show($('rocm-prog'), act || r.phase === 'error');
    set($('rocm-prog').querySelector('p'), (r.message || '') + (r.speed_bps > 0 ? ', ' + bytes(r.speed_bps) + '/s' : ''));
    if (r.total_bytes) $('rocm-prog').querySelector('i').style.width = Math.min(100, r.downloaded_bytes / r.total_bytes * 100) + '%';
    if (act) renderHead();
    if (r.phase !== rocmWas) {
      rocmWas = r.phase;
      if (r.phase === 'done' || r.phase === 'error') { SETTINGS = await api('/api/settings'); await refresh(); renderSetup(); if (r.phase === 'done') toast('ROCm is installed'); }
    }
  }
  async function rocm(what) {
    if (what === 'guide') return post('/api/open-url', { url: 'https://rocm.docs.amd.com/projects/install-on-' + (S && S.platform === 'linux' ? 'linux' : 'windows') + '/en/latest/' });
    if (what === 'download') {
      const r = await post('/api/rocm/download', {});
      if (!r.ok) toast(r.error || 'The download did not start', true);
      return pollUpd();
    }
    let r;
    if (what === 'browse') { const d = await askDir('Select AMD ROCm Folder'); if (!d) return; r = await post('/api/rocm/set', { dir: d }); }
    else if (what === 'set') r = await post('/api/rocm/set', { dir: $('rocm-dir').value.trim() });
    else r = await post('/api/rocm/recheck');
    SETTINGS = await api('/api/settings'); await refresh(); renderSetup();
    toast(r.ok ? 'ROCm found' : (r.rocm_error || 'ROCm was not found there'), !r.ok);
  }

  /* ------------------------------------------------------------ Settings sheet */
  function look(id, save) {
    const l = LOOKS.find(x => x.id === id) || LOOKS[0];
    document.documentElement.dataset.theme = l.id;
    try { localStorage.setItem('valinor-theme', l.id); } catch (_) {}
    if (SETTINGS) SETTINGS.theme = l.id;
    $('looks').querySelectorAll('input').forEach(i => { i.checked = i.value === l.id; });
    if (save) post('/api/settings', { theme: l.id }).catch(() => {});
  }
  function renderSetup() {
    if (!SETTINGS) return;
    const s = SETTINGS, put = (id, v) => { const e = $(id); if (document.activeElement !== e) e.value = v; };
    renderDirs(s.scan_dirs || []);
    put('upd-repo', s.update_repo || 'chaples55/valinor-llm'); $('upd-auto').checked = !!s.auto_check_updates;
    put('rocm-dir', s.rocm_dir || '');
    set($('rocm-word'), s.rocm_available ? 'Found' : 'Missing'); $('rocm-word').className = s.rocm_available ? '' : 'badt';
    set($('rocm-text'), s.rocm_available ? s.rocm_detected_dir : (s.rocm_error || 'Choose a folder or download it.'));
    $('rocm-text').classList.toggle('m', !!s.rocm_available);
    $('set-hot').checked = !!s.enable_hot_reload; $('set-memd').checked = !!s.use_memd; put('set-sock', s.memd_socket || '/run/valinor-memd.sock');
    for (const [id, v] of [['p-cfg', s.config_dir], ['p-data', s.data_dir], ['p-exe', s.exe_dir]]) { set($(id), v || ''); $(id).title = v || ''; }
  }
  async function saveSet(p) { const r = await post('/api/settings', p); if (r.settings) SETTINGS = r.settings; if (r.state) { S = r.state; renderState(); } }

  let renaming = null;
  function renderKeys() {
    const k = KEYS.keys || [], full = $('ak-show').checked, n = KEYS.active_count || 0;
    $('ak-req').checked = !!KEYS.require_auth;
    set($('ak-word'), KEYS.auth_active ? 'Required, ' + n + ' active' : KEYS.require_auth ? 'No active key, so still open' : 'Open to anyone who can reach it');
    html($('ak-body'), k.length ? k.map(x => '<tr class="' + (x.enabled ? '' : 'offk') + '"><td>' + (renaming === x.id
      ? '<input type="text" id="ak-ren" maxlength="120" value="' + esc(x.name) + '" aria-label="New name">' : '<b class="cut" title="' + esc(x.name) + '">' + esc(x.name) + '</b>') +
      '</td><td class="m">' + esc(x.masked_key) + '</td><td>' + esc(String(x.created_at || '').slice(0, 10)) + '</td><td>' + (renaming === x.id
      ? '<button type="button" class="t" data-ak="save" data-id="' + esc(x.id) + '">Save name</button><button type="button" class="t" data-ak="cancel">Cancel</button>'
      : ['copy:Copy', 'rename:Rename', 'toggle:' + (x.enabled ? 'Turn off' : 'Turn on'), 'delete:Delete'].map(a => { const [i, l] = a.split(':'); return '<button type="button" class="t" data-ak="' + i + '" data-id="' + esc(x.id) + '">' + l + '</button>'; }).join('')) + '</td></tr>' + (full ? '<tr class="fk"><td colspan="4" class="m">' + esc(x.key) + '</td></tr>' : '')).join('')
      : '<tr class="none"><td colspan="4">No keys yet.</td></tr>');
    if (renaming) { const i = $('ak-ren'); if (i && document.activeElement !== i) { i.focus(); i.select(); } }
  }
  function tookKeys(r, msg) {
    if (!r.ok) { toast(r.error || 'That did not work', true); return false; }
    if (r.api_keys) KEYS = r.api_keys;
    if (r.state) { S = r.state; renderState(); }
    renderKeys(); if (msg) toast(msg); return true;
  }
  async function copyKey(id) {
    const r = await post('/api/api-keys/copy', { id });
    if (!r.ok) { toast(r.error || 'Could not copy the key', true); return; }
    if (navigator.clipboard && r.key) navigator.clipboard.writeText(r.key).catch(() => {});
    toast('Copied the key for ' + r.name);
  }
  const saveName = async id => { const v = $('ak-ren').value.trim(), r = await post('/api/api-keys/update', { id, name: v }); if (r.ok) renaming = null; tookKeys(r, 'Renamed to ' + v); };
  const newKey = async () => { const r = await post('/api/api-keys/generate'); if (r.ok) $('ak-key').value = r.key; };

  async function openSetup(on) {
    show($('setup'), on); show($('run'), !on);
    $('help').classList.remove('on'); (on ? $('setup') : $('log')).append($('help'));
    document.body.dataset.view = on ? 'setup' : 'run';
    const b = $('b-setup'); b.setAttribute('aria-pressed', String(on)); set(b, on ? 'Close settings' : 'Settings');
    renaming = null;
    if (!on) { if ($('follow').checked) $('log-pane').scrollTop = $('log-pane').scrollHeight; b.focus(); return; }
    [SETTINGS, KEYS] = await Promise.all([api('/api/settings'), api('/api/api-keys')]);
    if (!$('ak-key').value) newKey();
    renderSetup(); renderKeys(); pollUpd();
  }

  /* ------------------------------------------------------------ Dialog, toast */
  function ask(title, text, yes) {
    const d = $('ask'), from = document.activeElement;
    set($('ask-t'), title); set($('ask-p'), text); set($('ask-yes'), yes);
    d.returnValue = ''; d.showModal();
    return new Promise(ok => d.addEventListener('close', () => { if (from && from.isConnected) from.focus(); ok(d.returnValue === 'yes'); }, { once: true }));
  }
  let toastT = null;
  function toast(t, bad) { const e = $('toast'); set(e, t); e.className = bad ? 'bad' : ''; show(e, true); clearTimeout(toastT); toastT = setTimeout(() => show(e, false), bad ? 6000 : 3200); }

  /* ------------------------------------------------------------ Events */
  async function serverDo(what) {
    if (going) return;
    going = { start: 'starting', stop: 'stopping', restart: 'restarting' }[what];
    renderStrip(); renderHead(); renderPending();
    try { const r = await post('/api/server/' + what); if (!r.ok) toast(r.error || 'The server did not ' + what, true); }
    catch (_) { toast('The launcher did not answer', true); }
    going = ''; await refresh(); pollTel();
    if (document.activeElement === document.body) $('b-run').focus();
  }
  const copy = (t, msg) => { if (navigator.clipboard) navigator.clipboard.writeText(t).catch(() => {}); toast(msg); };

  function bind() {
    $('b-run').addEventListener('click', () => serverDo(S && S.server_running ? 'stop' : 'start'));
    $('b-chat').addEventListener('click', () => post('/api/open-url', { url: address() }));
    $('b-setup').addEventListener('click', () => openSetup($('setup').hidden));
    $('b-apply').addEventListener('click', async e => {
      if (!e.target.dataset.live) return serverDo('restart');
      e.target.disabled = true;
      const r = await post('/api/server/hot-reload', { clear_kv: false, clear_prompt_cache: false });
      e.target.disabled = false;
      toast(r.ok ? 'Applied in ' + (r.elapsed_ms || 0).toFixed(0) + ' ms, without a restart' : (r.error || 'Could not apply live'), !r.ok);
      await refresh(); if (document.activeElement === document.body) $('b-run').focus();
    });
    $('b-undo').addEventListener('click', async () => {
      if (!LAUNCHED) return;
      const p = {}; let eng = null;
      for (const n of [...(S.diff.cold_fields || []), ...(S.diff.hot_fields || [])]) { const k = BY_DIFF[n]; if (k === '@engine') eng = LAUNCHED[k]; else if (k) p[k] = LAUNCHED[k]; }
      if (eng) await saveEngine(eng);
      if (Object.keys(p).length) await patch(p);
    });
    $('b-upd-line').addEventListener('click', async () => { await openSetup(true); $('upd-apply').focus(); $('upd-apply').scrollIntoView({ block: 'center' }); });

    $('b-upd-later').addEventListener('click', () => { updLater = true; renderUpdLine(); $('b-setup').focus(); });

    // files
    $('files').addEventListener('click', e => {
      const p = e.target.closest('[data-pick]'), c = e.target.closest('[data-clear]');
      if (p) { if (pk && pk.k === p.dataset.pick) closePicker(); else { closePicker(false); openPicker(p.dataset.pick, p); } }
      if (c) patch({ [c.dataset.clear]: '' });
    });
    $('pk-q').addEventListener('input', () => drawPicker());
    $('pk-q').addEventListener('keydown', e => {
      const n = pk ? pk.items.length : 0;
      if (e.key === 'ArrowDown') { e.preventDefault(); pk.i = (pk.i + 1) % Math.max(1, n); markPicker(); }
      else if (e.key === 'ArrowUp') { e.preventDefault(); pk.i = (pk.i - 1 + n) % Math.max(1, n); markPicker(); }
      else if (e.key === 'Enter') { e.preventDefault(); choose(pk.i); }
      else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closePicker(); }
    });
    $('pk-list').addEventListener('mousedown', e => e.preventDefault());
    $('pk-list').addEventListener('click', e => { const r = e.target.closest('.mr'); if (r) choose(Number(r.dataset.n)); });
    $('pk-list').addEventListener('mousemove', e => { const r = e.target.closest('.mr'); if (r && Number(r.dataset.n) !== pk.i) { pk.i = Number(r.dataset.n); markPicker(); } });
    $('pk-browse').addEventListener('click', () => { const k = pk.k; closePicker(); browseFile(k); });
    $('pk-rescan').addEventListener('click', async () => { const { k } = pk; closePicker(); await rescan(); openPicker(k, $('fb-' + k)); });
    document.addEventListener('mousedown', e => { if (pk && !e.target.closest('#picker') && !e.target.closest('[data-pick]')) closePicker(false); });
    $('picker').addEventListener('focusout', e => { if (pk && e.relatedTarget && !$('picker').contains(e.relatedTarget)) closePicker(false); });
    addEventListener('resize', () => { closePicker(false); if ($('follow').checked) $('log-pane').scrollTop = $('log-pane').scrollHeight; });

    // first run
    $('pick-list').addEventListener('click', async e => { const m = e.target.closest('[data-model]'); if (m) { await patch({ model_path: m.dataset.model }); $('b-run').focus(); } });
    $('pick-browse').addEventListener('click', () => browseFile('model_path'));
    $('pick-rescan').addEventListener('click', rescan);
    $('pick-add').addEventListener('click', async () => addDir(await askDir('Add Local Model Folder')));

    // profiles
    $('prof-sel').addEventListener('change', async e => {
      const name = e.target.value; if (!name) { e.target.value = S.active_profile || ''; return; }
      const r = await post('/api/profiles/load', { name });
      if (r.models) MODELS = r.models;
      if (r.ok && r.state) { S = r.state; renderState(); } else toast(r.error || 'Could not load that profile', true);
    });
    const saveProf = async name => { const r = await post('/api/profiles/save', { name }); if (r.ok) { await refresh(); toast('Saved as ' + name); } else toast(r.error || 'Could not save the profile', true); return r.ok; };
    const naming = on => { show($('prof-edit'), on); show($('prof-view'), !on); set($('prof-as'), on ? 'Cancel' : 'Save as'); set($('prof-save'), 'Save'); if (on) { $('prof-save').disabled = false; const m = stem(S.config.model_path); $('prof-name').value = S.active_profile ? S.active_profile + ' 2' : m; $('prof-name').focus(); $('prof-name').select(); } else renderProfiles(); };
    const isNaming = () => !$('prof-edit').hidden;
    const doSave = async () => { const n = isNaming() ? $('prof-name').value.trim() : S.active_profile; if (!n) { toast('Give the profile a name', true); $('prof-name').focus(); return; } if (await saveProf(n) && isNaming()) { naming(false); $('prof-sel').focus(); } };
    $('prof-save').addEventListener('click', doSave);
    $('prof-as').addEventListener('click', () => { const on = !isNaming(); naming(on); if (!on) $('prof-as').focus(); });
    $('prof-name').addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); doSave(); } if (e.key === 'Escape') { e.stopPropagation(); naming(false); $('prof-as').focus(); } });
    $('prof-del').addEventListener('click', async () => {
      const name = S.active_profile;
      if (!name || !await ask('Delete this profile?', '“' + name + '” will be removed. The settings on screen stay as they are.', 'Delete profile')) return;
      const r = await post('/api/profiles/delete', { name }); if (r.ok) { await refresh(); toast('Deleted ' + name); } else toast(r.error || 'Could not delete it', true);
    });
    $('prof-reset').addEventListener('click', async () => { const r = await post('/api/reset-defaults'); if (r.state) { S = r.state; renderState(); toast('Back to safe defaults. Files and address are kept.'); } });

    // headline and ROCm buttons, anywhere
    document.addEventListener('click', e => {
      const r = e.target.closest('[data-rocm]'), g = e.target.closest('[data-go]');
      if (r) rocm(r.dataset.rocm);
      if (g) { if (g.dataset.go === 'log') { logTab(false); logNow = true; logSize(); $('log-pane').focus(); } else { const el = $(g.dataset.go); el.scrollIntoView({ block: 'center' }); el.focus(); } }
    });

    // speed chart readout
    const sky = $('sky-svg');
    sky.addEventListener('mousemove', e => { const g = e.target.closest('g'), r = g && sky._rows && sky._rows[g.dataset.i]; if (!r) return; sky._at = 1; set($('sky-note'), r.timestamp + ', ' + r.tg_tps.toFixed(1) + ' tokens/s over ' + num(r.gen_tokens) + ' tokens'); });
    sky.addEventListener('mouseleave', () => { sky._at = 0; renderSky(); });

    // log
    $('tab-log').addEventListener('click', () => logTab(false));
    $('tab-cli').addEventListener('click', () => logTab(true));
    document.querySelector('.tabs').addEventListener('keydown', e => { if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { const c = !cliTab(); logTab(c); $(c ? 'tab-cli' : 'tab-log').focus(); } });
    $('log-size').addEventListener('click', () => { const open = !document.body.classList.contains('log-open');
      if (logAuto) { logNow = open; logSize(); return; }   // opened for you: closing it is for this once
      logPref = open; logNow = null; logSize(); try { localStorage.setItem('valinor-log', open ? '1' : ''); } catch (_) {} post('/api/settings', { log_collapsed: !open }).catch(() => {}); });
    $('log-copy').addEventListener('click', async () => {
      if (cliTab()) { const r = await post('/api/copy-cli'); copy(r.cli || $('cli-pane').dataset.cli, 'Copied the command'); }
      else copy([...$('log-pane').children].map(x => x.textContent).join('\n'), 'Copied the log');
    });
    $('log-clear').addEventListener('click', async () => { await post('/api/logs/clear'); $('log-pane').textContent = ''; kept = 0; logNote(); });
    $('follow').addEventListener('change', e => { if (e.target.checked) $('log-pane').scrollTop = $('log-pane').scrollHeight; });

    // settings sheet
    html($('looks'), LOOKS.map(l => '<label><input type="radio" name="look" value="' + l.id + '"><span class="sw" style="--a:' + l.c[0] + ';--b:' + l.c[1] + ';--c:' + l.c[2] + '"></span>' + l.name + '</label>').join(''));
    $('looks').addEventListener('change', e => look(e.target.value, true));
    document.addEventListener('click', e => { const b = e.target.closest('[data-dir]'); if (b) saveDirs((SETTINGS.scan_dirs || []).filter((_, i) => i !== Number(b.dataset.dir))); });
    $('dir-rescan').addEventListener('click', rescan);
    $('dir-browse').addEventListener('click', async () => { const d = await askDir('Add Local Model Folder'); if (d) $('dir-new').value = d; });
    $('dir-form').addEventListener('submit', async e => { e.preventDefault(); const v = $('dir-new').value.trim(); if (!v) { $('dir-new').focus(); return; } await addDir(v); $('dir-new').value = ''; });
    $('set-engine').addEventListener('change', e => saveEngine(e.target.value));
    $('set-hot').addEventListener('change', e => saveSet({ enable_hot_reload: e.target.checked }));
    $('set-memd').addEventListener('change', e => saveSet({ use_memd: e.target.checked, memd_socket: $('set-sock').value.trim() }));
    $('set-sock').addEventListener('change', e => saveSet({ memd_socket: e.target.value.trim() }));
    $('rocm-browse').addEventListener('click', async () => { const d = await askDir('Select AMD ROCm Directory'); if (d) $('rocm-dir').value = d; });
    $('rocm-form').addEventListener('submit', e => { e.preventDefault(); rocm('set'); });
    $('upd-repo').addEventListener('change', e => saveSet({ update_repo: e.target.value.trim() }));
    $('upd-auto').addEventListener('change', e => saveSet({ auto_check_updates: e.target.checked }));
    $('upd-check').addEventListener('click', async () => { set($('upd-text'), 'Checking…'); await post('/api/update/check'); updLater = false; pollUpd(); });
    $('upd-apply').addEventListener('click', async () => { const r = await post('/api/update/apply'); if (!r.ok) toast(r.error || 'The update did not start', true); pollUpd(); });
    $('upd-back').addEventListener('click', async () => {
      if (!await ask('Go back to the previous version?', 'The launcher closes and opens again on the version you had before.', 'Go back')) return;
      const r = await post('/api/update/rollback'); toast(r.ok ? 'Going back, the launcher will restart' : (r.error || 'Could not go back'), !r.ok);
    });

    // API keys
    $('ak-req').addEventListener('change', async e => tookKeys(await post('/api/api-keys/settings', { require_auth: e.target.checked })));
    $('ak-show').addEventListener('change', renderKeys);
    $('ak-gen').addEventListener('click', newKey);
    $('ak-form').addEventListener('submit', async e => {
      e.preventDefault();
      const name = $('ak-name').value.trim(), r = await post('/api/api-keys/add', { name, key: $('ak-key').value.trim() });
      if (!tookKeys(r)) { $(name ? 'ak-key' : 'ak-name').focus(); return; }
      if (r.entry) await copyKey(r.entry.id);
      $('ak-name').value = ''; await newKey(); $('ak-name').focus();
    });
    $('ak-body').addEventListener('click', async e => {
      const b = e.target.closest('[data-ak]'); if (!b) return;
      const id = b.dataset.id, k = (KEYS.keys || []).find(x => x.id === id);
      switch (b.dataset.ak) {
        case 'copy': return copyKey(id);
        case 'rename': renaming = id; return renderKeys();
        case 'cancel': renaming = null; return renderKeys();
        case 'save': return saveName(id);
        case 'toggle': return tookKeys(await post('/api/api-keys/update', { id, enabled: !k.enabled }), k.name + (k.enabled ? ' is turned off' : ' is turned on'));
        case 'delete':
          if (await ask('Delete the key for ' + k.name + '?', 'Anything that uses it loses access at once. This cannot be undone.', 'Delete key')) { tookKeys(await post('/api/api-keys/delete', { id }), 'Deleted the key for ' + k.name); $('ak-show').focus(); }
      }
    });
    $('ak-body').addEventListener('keydown', e => { if (e.target.id !== 'ak-ren') return; if (e.key === 'Enter') { e.preventDefault(); saveName(renaming); } if (e.key === 'Escape') { e.stopPropagation(); renaming = null; renderKeys(); } });

    document.addEventListener('keydown', e => {
      if (e.key !== 'Escape' || $('ask').open) return;
      if (pk) closePicker(); else if (!$('setup').hidden) openSetup(false); else $('help').classList.remove('on');
    });
  }

  async function boot() {
    buildSheet(); bind(); bindHelp();
    try { if (localStorage.getItem('valinor-log')) { logPref = true; logSize(); } } catch (_) {}
    const [s, m, c] = await Promise.all([api('/api/state'), api('/api/models'), api('/api/settings')]);
    S = s; MODELS = m; SETTINGS = c;
    look(SETTINGS.theme, false);
    renderState(); renderSetup();
    await Promise.all([pollTel(), pollLog()]);
    pollUpd();
    setInterval(pollTel, 1000); setInterval(pollLog, 700); setInterval(pollUpd, 3000);
  }
  boot().catch(e => console.error('Launcher did not start:', e));
})();
