/* Valinor Launcher, "Brim" design. Plain JS, no dependencies.
 * Everything is built once and then only patched, so the 1 Hz poll never steals focus, closes a menu or moves a scroll position. */
(() => {
  const $ = id => document.getElementById(id);
  const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const base = p => String(p || '').split(/[\\/]/).pop();
  const int = n => Math.round(Number(n) || 0).toLocaleString('en-US');
  const gib = mib => ((Number(mib) || 0) / 1024).toFixed(1);
  const gibShort = mib => { const g = (Number(mib) || 0) / 1024; return Math.abs(g - Math.round(g)) < 0.05 ? String(Math.round(g)) : g.toFixed(1); };
  const bytes = b => { const u = ['B', 'KiB', 'MiB', 'GiB', 'TiB']; let v = Number(b) || 0, i = 0; while (v >= 1024 && i < 4) { v /= 1024; i++; } return (v >= 100 || !i ? v.toFixed(0) : v.toFixed(1)) + ' ' + u[i]; };
  const mbs = bps => { const m = (Number(bps) || 0) / 1e6; return (m < 10 ? m.toFixed(1) : m.toFixed(0)) + ' MB/s'; };
  const speed = v => (v >= 20 ? int(v) : (Number(v) || 0).toFixed(1));
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const list = a => (a.length < 2 ? a.join('') : a.length > 3 ? a.slice(0, 2).join(', ') + ' and ' + (a.length - 2) + ' more' : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1]);
  const setHTML = (el, html) => { if (el._html !== html) { el._html = html; el.innerHTML = html; } };
  const setText = (el, t) => { if (el && el.textContent !== t) el.textContent = t; };
  const DEFAULT = '__model_default__';
  const DISK_WRITE_HIGH = 50e6;

  /* ================================================================ settings schema
   * k config key · l label · t control · o options · d label used by the backend in state.diff
   * tip key in VALINOR_TOOLTIPS (defaults to k) · light: no plan recompute needed */
  const AUTO = [['auto', 'Auto'], ['on', 'On'], ['off', 'Off']];
  const FORCE = [['auto', 'Auto'], ['1', 'On'], ['0', 'Off']];
  const UNFORCE = [['auto', 'Auto'], ['0', 'On'], ['1', 'Off']];
  const YES = [['1', 'On'], ['0', 'Off']];
  const nums = a => a.map(n => [String(n), int(n)]);
  const samp = (k, l, d, ph, min, max, step) => ({ k, l, d, t: 'num', str: true, light: true, ph, min, max, step });
  const KV = [['auto', 'Auto'], ['f16', 'f16, full size'], ['q8_0', 'q8'], ['q6_0', 'q6, Native only'], ['q4_0', 'q4, smallest']];
  const isNative = () => !!STATE && STATE.effective_engine === 'valinor-native';
  const caps = () => (STATE && STATE.model_caps) || {};

  const SECTIONS = [
    { id: 'main', title: 'Essentials', rows: [
      { k: 'autopilot', l: 'Autopilot', d: 'Autopilot', t: 'seg', bool: true, o: YES },
      { k: 'n_ctx', l: 'Context', d: 'Context (-c)', t: 'text', parse: parseCtx, show: showCtx, scale: [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576] },
      { k: 'kv_type_k', l: 'KV cache, keys', d: 'KV Cache K', t: 'sel', o: KV },
      { k: 'kv_type_v', l: 'KV cache, values', d: 'KV Cache V', t: 'sel', o: KV },
      { k: 'cache_ram', l: 'Prompt cache in RAM', d: 'Cache RAM', t: 'text', parse: parseMib, show: showMib, presets: ['Off', '1 GiB', '2 GiB', '4 GiB', '8 GiB', '16 GiB', '32 GiB'] },
      { k: 'cache_disk_mib', tip: 'cache_disk', l: 'Prompt cache on disk', sub: () => (isNative() ? '' : 'Used by the Native engine only'), dim: () => !isNative(), d: 'KV Disk Cache', t: 'text', parse: parseMib, show: showMib, presets: ['Off', '4 GiB', '8 GiB', '16 GiB', '32 GiB', '64 GiB'] },
      { k: 'kv_host_sparse', l: 'Sparse KV in system RAM', d: 'Host Sparse KV', t: 'seg', o: AUTO },
      { k: 'topology', l: 'Graphics cards', d: 'Topology', t: 'sel', num: true, o: [['0', 'Auto'], ['1', 'One GPU'], ['2', 'Two GPUs together'], ['3', 'Two ranks on one GPU (test)']] },
      { k: 'draft_nmax', l: 'Draft length', d: 'Draft n_max', t: 'sel', o: [['Auto', 'Auto'], ['7', '7'], ['6', '6'], ['5', '5'], ['4', '4'], ['2', '2'], ['0', '0, drafting paused']] },
      { k: 'ple_ram', l: 'PLE table', d: 'PLE in RAM', t: 'seg', num: true, o: [['0', 'Auto'], ['1', 'RAM'], ['2', 'Disk']], when: () => STATE.plan_has_ple },
      { k: 'engine_mode', setting: true, l: 'Engine', sub: () => (isNative() ? 'Developer preview' : ''), d: 'Inference Engine', t: 'seg', o: [['classic', 'Classic'], ['native', 'Native']], note: engineNote, lock: v => v === 'native' && !elig().eligible },
      { k: 'host', l: 'Address', d: 'Host', t: 'text', light: true, parse: (v, was) => v.trim() || was },
      { k: 'port', l: 'Port', d: 'Port', t: 'num', light: true, min: 1, max: 65535, note: () => (STATE.listening_url ? 'Apps connect to ' + loopback(STATE.listening_url) : '') }
    ], after: '<div class="acts tight after"><button type="button" class="btn small" data-do="reset-safe">Reset to safe defaults</button></div><h2>What Autopilot decided</h2><ul class="plan" id="plan"></ul>' },
    { id: 'thinking', title: 'Thinking', when: () => caps().probed && (caps().supports_thinking || caps().supports_reasoning_effort), rows: [
      { k: 'reasoning', l: 'Think before answering', d: 'Thinking', t: 'seg', light: true, o: AUTO, when: () => caps().supports_thinking },
      { k: 'reasoning_effort', l: 'Effort', d: 'Reasoning Level', t: 'seg', light: true, dyn: () => [['default', 'Default'], ...((caps().reasoning_effort_levels || []).length ? caps().reasoning_effort_levels : ['low', 'medium', 'high']).map(x => [x, x[0].toUpperCase() + x.slice(1)])], when: () => caps().supports_reasoning_effort },
      { k: 'reasoning_budget', l: 'Token limit', d: 'Thinking Budget', t: 'sel', num: true, light: true, o: [['-1', 'No limit'], ['0', '0, stop at once'], ...nums([1024, 4096, 8192, 16384])], when: () => caps().supports_thinking },
      { k: 'reasoning_preserve', l: 'Keep earlier thoughts', d: 'Preserve Thinking', t: 'seg', light: true, o: AUTO, when: () => caps().supports_reasoning_preserve }
    ] },
    { id: 'sampling', title: 'Sampling', lead: 'Blank means the model’s own default. Apps can still override these per request.', rows: [
      samp('samp_temp', 'Temperature', 'Temperature', 'Auto (0.70)', 0, 5, 0.05),
      samp('samp_top_p', 'Top-P', 'Top-P', 'Auto (0.90)', 0, 1, 0.01),
      samp('samp_top_k', 'Top-K', 'Top-K', 'Auto (40)', 0, null, 1),
      samp('samp_min_p', 'Min-P', 'Min-P', 'Auto (0.05)', 0, 1, 0.01),
      samp('samp_typical_p', 'Typical-P', 'Typical-P', 'Auto (1.00, off)', 0, 1, 0.05),
      samp('samp_repeat_penalty', 'Repeat penalty', 'Repeat Penalty', 'Auto (1.00, off)', 0.01, 5, 0.05),
      samp('samp_repeat_last_n', 'Repeat window', 'Repeat Last N', 'Auto (64)', -1, null, 1),
      samp('samp_presence_penalty', 'Presence penalty', 'Presence Penalty', 'Auto (0.00)', -2, 2, 0.05),
      samp('samp_frequency_penalty', 'Frequency penalty', 'Frequency Penalty', 'Auto (0.00)', -2, 2, 0.05),
      samp('samp_dry_multiplier', 'DRY multiplier', 'DRY Multiplier', 'Auto (0.00, off)', 0, 5, 0.05),
      samp('samp_xtc_probability', 'XTC probability', 'XTC Probability', 'Auto (0.00, off)', 0, 1, 0.05),
      samp('samp_seed', 'Seed', 'Seed', 'Auto (-1, random)', -1, null, 1)
    ], after: '<div class="acts tight after"><button type="button" class="btn small" data-do="reset-sampling">Clear all</button></div>' },
    { id: 'compute', title: 'Compute', rows: [
      { k: 'n_batch', l: 'Batch', d: 'Batch (-b)', t: 'sel', num: true, o: nums([1024, 2048, 4096, 8192, 16384, 32768]) },
      { k: 'n_ubatch', l: 'Micro-batch', d: 'UBatch (-ub)', t: 'sel', num: true, o: nums([512, 1024, 2048, 4096, 8192, 16384]) },
      { k: 'n_gpu_layers', l: 'Layers on the GPU', d: 'GPU Layers', t: 'num', min: 0, max: 999 },
      { k: 'flash_attn', l: 'Flash attention', d: 'Flash Attention', t: 'seg', o: AUTO },
      { k: 'parallel', l: 'Requests at once', d: 'Parallel Slots', t: 'seg', num: true, o: [['0', 'Auto'], ['1', '1'], ['2', '2'], ['4', '4'], ['8', '8']] },
      { k: 'threads', l: 'CPU threads', d: 'CPU Threads', t: 'num', light: true, min: 0, max: 256, sub: () => '0 is automatic' },
      { k: 'decode_deadline_ms', l: 'Decode deadline', d: 'Decode Deadline', t: 'sel', num: true, light: true, o: [['-1', 'Auto'], ['0', 'Off'], ['100', '100 ms'], ['200', '200 ms'], ['500', '500 ms']] },
      { k: 'mlock', l: 'Lock model in RAM', d: 'mlock', t: 'seg', bool: true, light: true, o: YES },
      { k: 'no_mmap', l: 'Read the whole file up front', d: 'no-mmap', t: 'seg', bool: true, light: true, o: YES }
    ] },
    { id: 'memory', title: 'VRAM and MoE', rows: [
      { k: 'ubatch_fit_nkv', l: 'Fit micro-batch to chat length', d: 'Dynamic UBatch', t: 'seg', o: AUTO },
      { k: 'spec_prefill_evict', l: 'Move drafter out for long prompts', d: 'Spec Prefill Evict', t: 'sel', num: true, o: [['-1', 'Auto'], ['0', 'Off'], ['8192', 'From 8,192 tokens'], ['16384', 'From 16,384 tokens'], ['32768', 'From 32,768 tokens']] },
      { k: 'spec_skip_taps', l: 'Skip prefill taps', d: 'Skip Prefill Taps', t: 'seg', o: AUTO },
      { k: 'mmproj_lazy_gpu', l: 'Load vision only when needed', d: 'Lazy Vision GPU', t: 'seg', o: AUTO },
      { k: 'moe_cache', l: 'Expert cache', d: 'MoE Cache Mode', t: 'seg', o: AUTO },
      { k: 'moe_tail_skip', l: 'Skip rarely used experts', d: 'MoE Tail Skip', t: 'sel', num: true, o: [['-1', 'Auto'], ['0', 'Off, exact'], ['5', 'From rank 5'], ['6', 'From rank 6'], ['7', 'From rank 7']] },
      { k: 'cpu_moe', l: 'Keep experts in system RAM', d: 'CPU MoE', t: 'seg', o: AUTO },
      { k: 'idle_unload_sec', l: 'Unload when idle', d: 'Idle Unload TTL', t: 'num', light: true, min: 0, max: 86400, sub: () => 'Seconds, 0 is never' }
    ] },
    { id: 'looping', title: 'Looping', lead: 'For models built to run some of their layers more than once.', rows: [
      { k: 'loop_adapter_path', l: 'Adapter file', d: 'Loop Adapter', t: 'text', light: true, ph: 'None', parse: v => v.trim() },
      { k: 'loop_count', l: 'Loops', d: 'Loop Count', t: 'num', light: true, min: 0, max: 16, sub: () => '0 follows the model' },
      { k: 'loop_start', l: 'First layer', d: 'Loop Start', t: 'num', light: true, min: -1, max: 256, sub: () => '-1 is automatic' },
      { k: 'loop_end', l: 'Last layer', d: 'Loop End', t: 'num', light: true, min: -1, max: 256, sub: () => '-1 is automatic' },
      { k: 'loop_kv_mode', l: 'KV cache', d: 'Loop KV Mode', t: 'seg', light: true, o: [['auto', 'Auto'], ['shared', 'Shared'], ['per_iter', 'Per loop']] }
    ] },
    { id: 'kernels', title: 'Kernels', lead: 'These can change while the server runs, without reloading the model.', rows: [
      { k: 'env_disable_graphs', l: 'HIP graphs', d: 'HIP Graphs', t: 'seg', light: true, o: UNFORCE },
      { k: 'env_disable_fusion', l: 'Kernel fusion', d: 'Kernel Fusion', t: 'seg', light: true, o: UNFORCE },
      { k: 'env_dense_f16', l: 'Dense FP16 WMMA', d: 'Dense FP16 WMMA', t: 'seg', light: true, o: FORCE },
      { k: 'env_wres_fuse', l: 'WRES fusion', d: 'WRES Fusion', t: 'seg', light: true, o: FORCE },
      { k: 'env_moe_shadow_patch', l: 'MoE shadow patch', d: 'MoE Shadow Patch', t: 'seg', light: true, o: FORCE }
    ] },
    { id: 'cli', title: 'Command line', rows: [
      { k: 'extra_args', l: 'Extra arguments', d: 'Extra Args', t: 'text', light: true, ph: '--metrics --slots', parse: v => v }
    ], after: '<h2>The command Valinor will run</h2><p class="cli" id="cli"></p><div class="acts tight after"><button type="button" class="btn small" data-do="copy-cli">Copy command</button></div>' }
  ];
  const ROWS = SECTIONS.flatMap(s => s.rows.map(r => Object.assign(r, { sec: s.id })));
  const DIFF_NAMES = { 'Model': 'Model', 'Drafter': 'Drafter', 'Draft Vocab': 'Draft vocabulary', 'Vision (mmproj)': 'Vision' };
  ROWS.forEach(r => { DIFF_NAMES[r.d] = r.l; });
  DIFF_NAMES['Loop KV Mode'] = 'Loop KV cache';

  const APP_SECTIONS = [
    { id: 'appearance', title: 'Appearance', words: 'theme light dark day night color' },
    { id: 'folders', title: 'Model folders', words: 'scan gguf rescan directory' },
    { id: 'keys', title: 'API keys', words: 'auth token password access bearer' },
    { id: 'updates', title: 'Updates', words: 'version release rollback github repository' },
    { id: 'rocm', title: 'ROCm', words: 'runtime amd driver download' },
    { id: 'reload', title: 'Hot reload', words: 'developer memd reconfigure engine' }
  ];
  const PAGES = {
    model: { title: 'Model', sections: [{ id: 'models', title: 'Models' }, { id: 'setups', title: 'Saved setups', wide: true }] },
    activity: { title: 'Activity', wide: true, sections: [{ id: 'requests', title: 'Requests' }, { id: 'hardware', title: 'Hardware' }, { id: 'log', title: 'Log' }] },
    settings: { title: 'Settings', sections: [...SECTIONS, ...APP_SECTIONS.map(s => ({ ...s, wide: true }))] }
  };

  /* ================================================================ data */
  let STATE = null, MODELS = { models: [], drafters: [], mmprojs: [], vocabs: [] }, SETTINGS = null, UPDATE = null, TELE = null;
  let KEYS = { keys: [] }, showKeys = false, renaming = null;
  let transition = '';           // 'starting' | 'stopping' while a request is in flight
  let runningName = '';          // name of the model the server was started with
  let errorFor = null;           // model path the last error belongs to
  let needNow = null;            // MiB the plan called for when the server last matched the settings
  let vramRev = -1, modelsRev = -1, vramTries = 0, vramTimer = 0;
  let route = { page: 'home', sec: '' }, lastHome = null;

  async function api(url, method = 'GET', body = null) {
    const o = { method, headers: {} };
    if (body !== null) { o.headers['Content-Type'] = 'application/json'; o.body = JSON.stringify(body); }
    return (await fetch(url, o)).json();
  }
  const post = (url, body = null) => api(url, 'POST', body);
  const reload = async () => { STATE = await api('/api/state'); render(); };

  function elig() { return (STATE && STATE.native_eligibility) || {}; }
  function engineNote() { return elig().eligible ? '' : (elig().lock_reason || 'This model and GPU run on the Classic engine.'); }
  const loopback = u => String(u || '').replace(/^(https?:\/\/)(?:0\.0\.0\.0|\[::\]|::):/i, '$1127.0.0.1:');
  const isReady = p => /^(Ready|Prefilling|Decoding)/.test(p || '');

  function parseCtx(raw, was) {
    const m = /^(\d+(?:\.\d+)?)(k|ki|kib|m|mi|mib)?$/.exec(String(raw).trim().toLowerCase().replace(/[,_\s]+/g, ''));
    if (!m || !(Number(m[1]) > 0)) return was;
    return clamp(Math.round(Number(m[1]) * ((m[2] || '')[0] === 'm' ? 1048576 : m[2] ? 1024 : 1)), 512, 2097152);
  }
  function parseMib(raw, was) {
    const s = String(raw).trim().toLowerCase().replace(/[,_\s]+/g, '');
    if (s === 'off' || s === 'none') return 0;
    const m = /^(\d+(?:\.\d+)?)(g|gb|gib|m|mb|mib)?$/.exec(s);
    return m ? clamp(Math.round(Number(m[1]) * ((m[2] || '')[0] === 'g' ? 1024 : 1)), 0, 1048576) : was;
  }
  function showCtx(n) { return n >= 1048576 && n % 1048576 === 0 ? n / 1048576 + 'M' : n % 1024 === 0 ? n / 1024 + 'K' : int(n); }
  function showMib(n) { return !n ? 'Off' : n % 1024 === 0 ? n / 1024 + ' GiB' : int(n) + ' MiB'; }

  const modelName = () => {
    const c = caps(), p = STATE.config.model_path;
    const it = (MODELS.models || []).find(m => m.path === p);
    return (c.probed && c.model_name) || (it && it.display_name) || base(p).replace(/\.gguf$/i, '');
  };
  const gpuName = n => String(n || 'GPU').replace(/^AMD\s+/i, '');
  function gpus() {
    const all = (TELE && TELE.hw && TELE.hw.gpus) || [], d = all.filter(g => g.is_discrete);
    return d.length ? d : all.filter(g => g.is_amd);
  }

  let toastTimer = 0;
  function toast(msg, err) {
    const t = $('toast');
    t.textContent = msg; t.className = 'on' + (err ? ' err' : '');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.className = err ? 'err' : ''; }, err ? 6000 : 3200);
  }
  const copy = t => { if (navigator.clipboard && t) navigator.clipboard.writeText(t).catch(() => {}); };
  function ask(title, text, yes) {
    const d = $('confirm');
    $('confirm-title').textContent = title; $('confirm-text').textContent = text; $('confirm-yes').textContent = yes;
    d.returnValue = '';
    d.showModal();
    return new Promise(ok => d.addEventListener('close', () => ok(d.returnValue === 'yes'), { once: true }));
  }

  async function patch(p, opts = {}) {
    try {
      const r = await post('/api/config', { patch: p, recompute: opts.recompute !== false, overwrite_safe: !!opts.safe });
      if (r.models) MODELS = r.models;
      if (r.state) { STATE = r.state; render(); }
    } catch (_) { toast('That change could not be saved.', true); }
  }

  /* ================================================================ controls */
  const radios = (name, opts) => '<span class="seg" role="radiogroup" aria-labelledby="l-' + name + '">' +
    opts.map(([v, l]) => '<label><input type="radio" name="' + name + '" value="' + esc(v) + '"><span>' + esc(l) + '</span></label>').join('') + '</span>';
  const options = opts => opts.map(([v, l]) => '<option value="' + esc(v) + '">' + esc(l) + '</option>').join('');

  function rowHTML(r) {
    let c;
    const id = 'f-' + r.k, ph = r.ph ? ' placeholder="' + esc(r.ph) + '"' : '';
    if (r.t === 'seg') c = '<div data-slot>' + (r.dyn ? '' : radios(r.k, r.o)) + '</div>';
    else if (r.t === 'sel') c = '<select id="' + id + '" aria-describedby="help">' + options(r.o) + '</select>';
    else c = '<input type="text" id="' + id + '" autocomplete="off" spellcheck="false" aria-describedby="help"' + (r.t === 'num' ? ' inputmode="decimal"' : '') + ph + (r.presets ? ' list="dl-' + r.k + '"' : '') + '>' +
      (r.presets ? '<datalist id="dl-' + r.k + '">' + r.presets.map(p => '<option value="' + p + '">').join('') + '</datalist>' : '');
    const tag = r.t === 'seg' ? '<span class="row-l" id="l-' + r.k + '">' : '<label class="row-l" id="l-' + r.k + '" for="' + id + '">';
    return '<div class="row" data-k="' + r.k + '" data-tip="' + (r.tip || r.k) + '">' + tag + esc(r.l) + '<em data-sub hidden></em>' + (r.t === 'seg' ? '</span>' : '</label>') +
      '<div class="row-v">' + c + '</div>' +
      (r.scale ? '<div class="scale seg" role="group" aria-label="Common sizes">' + r.scale.map(n => '<button type="button" data-size="' + n + '">' + showCtx(n) + '</button>').join('') + '</div>' : '') +
      '<p class="row-n" data-note hidden></p></div>';
  }

  function buildSettings() {
    $('settings-sections').innerHTML = SECTIONS.map(s => '<section class="sec" id="s-settings-' + s.id + '">' +
      (s.lead ? '<p class="soft lead">' + esc(s.lead) + '</p>' : '') + '<div class="rows">' + s.rows.map(rowHTML).join('') + '</div>' +
      (s.after ? '<div class="sec-after">' + s.after + '</div>' : '') + '</section>').join('');
    ROWS.forEach(r => {
      const el = $('settings-sections').querySelector('[data-k="' + r.k + '"]');
      r.el = el; r.input = el.querySelector('select, .row-v input[type="text"]');
      el.addEventListener('change', e => commit(r, e.target));
      if (r.scale) el.addEventListener('click', e => { const b = e.target.closest('[data-size]'); if (b) save(r, Number(b.dataset.size)); });
      if (r.input && r.t !== 'sel') {
        r.input.addEventListener('focus', () => r.input.select());
        r.input.addEventListener('keydown', e => {
          if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); r.input.blur(); }
          else if (e.key === 'Escape') { e.stopPropagation(); r.input.value = showValue(r); r.input.blur(); }
        });
      }
    });
    const reload = { id: 'enable_hot_reload', l: 'Hot reload', n: 'Lets the server take on sampling, thinking and kernel changes in a fraction of a second, without reloading the model.' };
    $('dev-rows').innerHTML = plainRow(reload.id, reload.l, radios(reload.id, YES), reload.n) +
      '<div id="memd" hidden>' + plainRow('use_memd', 'Keep the model in RAM between restarts', radios('use_memd', YES), 'Uses the valinor-memd service, so a restart does not read the model from disk again.') +
      '<div class="row"><label class="row-l" for="memd-socket">memd socket</label><div class="row-v"><input type="text" id="memd-socket" class="path" spellcheck="false" autocomplete="off"></div></div></div>';
    $('upd-rows').innerHTML = '<div class="after"></div>' + plainRow('auto_check_updates', 'Check when Valinor opens', radios('auto_check_updates', YES)) +
      '<div class="row"><label class="row-l" for="upd-repo">GitHub repository</label><div class="row-v"><input type="text" id="upd-repo" class="path" spellcheck="false" autocomplete="off"></div></div>';
    $('ak-rows').innerHTML = plainRow('require_auth', 'Require a key', radios('require_auth', YES), '', 'api_keys_require') + plainRow('show_keys', 'Show full keys', radios('show_keys', YES));
    $('log-follow-slot').innerHTML = '<span class="sr" id="l-follow">Follow new lines</span>' + radios('follow', [['1', 'Following'], ['0', 'Paused']]);
    const day = ['#F5F7F8', '#F4C542', '#BFC9D2', '#14171A'], night = ['#131619', '#7A4D00', '#3A444E', '#F4F6F7'];
    const pic = (c, x = 0, w = 208) => '<g transform="translate(' + x + ')"><rect width="' + w + '" height="136" fill="' + c[0] + '"/><rect y="66" width="' + w / 2 + '" height="70" fill="' + c[1] + '"/><rect x="' + w / 2 + '" y="50" width="' + w / 2 + '" height="86" fill="' + c[2] + '"/><rect x="14" y="26" width="' + w * 0.36 + '" height="5" fill="' + c[3] + '"/><rect x="14" y="42" width="' + w * 0.24 + '" height="30" fill="' + c[3] + '"/></g>';
    $('looks').innerHTML = [['day', 'Day', pic(day)], ['night', 'Night', pic(night)], ['auto', 'Same as the system', pic(day, 0, 104) + pic(night, 104, 104)]].map(([v, l, p]) =>
      '<label class="look"><input type="radio" name="look" value="' + v + '"><svg viewBox="0 0 208 136" aria-hidden="true">' + p + '</svg><b>' + l + '</b></label>').join('');
  }
  const plainRow = (name, label, control, note = '', tip = '') => '<div class="row"' + (tip ? ' data-tip="' + tip + '"' : '') + '><span class="row-l" id="l-' + name + '">' + esc(label) + '</span><div class="row-v">' + control + '</div>' + (note ? '<p class="row-n">' + esc(note) + '</p>' : '') + '</div>';
  const setRadio = (name, v) => $$('input[name="' + name + '"]').forEach(i => { i.checked = i.value === String(v); });

  const rawValue = r => (r.setting ? (elig().eligible && STATE.engine_mode === 'native' ? 'native' : 'classic') : STATE.config[r.k]);
  const showValue = r => (r.show ? r.show(rawValue(r)) : String(rawValue(r) ?? ''));

  function commit(r, target) {
    let v = target.value;
    const was = rawValue(r);
    if (r.setting) return saveEngine(v);
    if (r.bool) v = v === '1';
    else if (r.t === 'seg' || r.t === 'sel') v = r.num ? Number(v) : v;
    else if (r.parse) v = r.parse(v, was);
    else if (r.str) { v = v.trim().replace(',', '.'); if (v !== '') { if (isFinite(Number(v))) v = String(limit(r, Number(v))); else v = was; } }
    else v = v.trim() === '' || !isFinite(Number(v)) ? was : Math.round(limit(r, Number(v)));
    save(r, v);
  }
  function save(r, v) {
    if (r.input && r.t !== 'sel') r.input.value = r.show ? r.show(v) : String(v);
    if (v === rawValue(r)) return;
    patch({ [r.k]: v }, { recompute: !r.light, safe: r.k === 'autopilot' && v === true });
  }
  const limit = (r, n) => clamp(n, r.min ?? -Infinity, r.max ?? Infinity);

  async function saveEngine(mode) {
    const r = await post('/api/settings', { engine_mode: mode === 'native' ? 'native' : 'classic' });
    if (r.settings) SETTINGS = r.settings;
    if (r.state) STATE = r.state;
    render();
  }

  function syncRows() {
    const diff = STATE.diff || {}, waiting = new Set(STATE.server_running ? [...(diff.hot_fields || []), ...(diff.cold_fields || [])] : []);
    for (const r of ROWS) {
      r.el.hidden = !!(r.when && !r.when());
      const v = rawValue(r);
      if (r.dyn) setHTML(r.el.querySelector('[data-slot]'), radios(r.k, r.dyn()));
      if (r.t === 'seg') {
        const want = r.bool ? (v ? '1' : '0') : String(v);
        $$('input[name="' + r.k + '"]', r.el).forEach(i => { i.checked = i.value === want; if (r.lock) i.disabled = r.lock(i.value); });
      } else if (document.activeElement !== r.input || r.t === 'sel') {
        const s = showValue(r);
        if (r.t === 'sel') {
          if (![...r.input.options].some(o => o.value === s)) r.input.add(new Option(s, s));
          if (r.o === KV) [...r.input.options].forEach(o => { if (o.value === 'q6_0') o.disabled = !isNative(); });
        }
        if (r.input.value !== s) r.input.value = s;
      }
      if (r.scale) $$('[data-size]', r.el).forEach(b => b.setAttribute('aria-pressed', String(Number(b.dataset.size) === v)));
      const sub = r.el.querySelector('[data-sub]'), t = waiting.has(r.d) ? 'Changed, not applied yet' : (r.sub ? r.sub() : '');
      setText(sub, t); sub.hidden = !t;
      const note = r.el.querySelector('[data-note]'), n = r.note ? r.note() : '';
      setText(note, n); note.hidden = !n;
      r.el.classList.toggle('off', !!(r.dim && r.dim()));
    }
    setHTML($('plan'), String(STATE.plan_summary || '').replace(/^Safe Plan:\s*/, '').split(' | ').map(x => '<li>' + esc(x) + '</li>').join(''));
    api('/api/cli').then(r => setText($('cli'), r.cli || '')).catch(() => {});
  }

  /* ================================================================ help and memory (right column) */
  const FLAG = /\s*\((-[^)]*)\)\s*$/;
  let helpFor = '';
  function showHelp(key, el) {
    $$('.row.at').forEach(x => x.classList.remove('at'));
    if (el) el.classList.add('at');
    if (key === helpFor) return;
    helpFor = key;
    const d = key !== 'model_path' && (window.VALINOR_TOOLTIPS || {})[key];
    setHTML($('help'), key === 'model_path' ? '<h3>Models</h3><p>Every model file found in your folders. A model that is split into several files shows up once.</p><p>Pick one to choose the drafter and vision files that go with it. Only files that match the model are offered.</p>' : d ? '<h3>' + esc(d.title.replace(FLAG, '')) + '</h3>' + (FLAG.test(d.title) ? '<p class="path">' + esc(d.title.match(FLAG)[1]) + '</p>' : '') + '<p>' + esc(d.eli5) + '</p><p><b>Good for:</b> ' + esc(d.good.replace(/\s*Hot-reloadable[^.!]*[.!]/i, '')) + '</p>' + (d.hot ? '<p>Can change while the server runs.</p>' : '')
      : '<p>Point at a setting to see what it does.</p>');
    $('help').scrollTop = 0;
  }
  const tipFrom = e => { const el = e.target.closest && e.target.closest('[data-tip]'); if (el && !$('aside').contains(el)) showHelp(el.dataset.tip, el.classList.contains('row') ? el : null); };

  function fit(est) {
    if (!est || !est.available) return null;
    const total = Number(est.total_vram_mib) || 0, budget = Number(est.budget_vram_mib) || 0, ws = Math.max(1, Number(est.world_size) || 1);
    const over = est.fits === false || (budget > 0 && total / budget > 0.98 && est.fits === false), tight = !over && budget > 0 && total / budget >= 0.85;
    return { total, budget, ws, over, tight, pending: !!est.pending, each: ws > 1 ? ' on each GPU' : '' };
  }

  function renderMemory() {
    const e = STATE.vram_estimate, f = fit(e), el = $('memory');
    el.className = f && f.over ? 'over' : '';
    if (!f) return setHTML(el, '<p class="soft">Choose a model to see how much graphics memory it needs.</p>');
    const parts = [['Weights', gib(e.weights_mib)], ['KV cache' + (e.kv_host_sparse ? ', part in RAM' : ''), gib(e.kv_mib)], ['Working space', gib(e.scratch_mib)]];
    if (e.dynamic_mib > 0) parts.push([caps().expert_count > 0 ? 'Drafter and experts' : 'Drafter', gib(e.dynamic_mib)]);
    if (e.has_mmproj) parts.push(e.vision_mib > 0 || !e.mmproj_lazy_gpu ? ['Vision', gib(e.vision_mib)] : ['Vision, when needed', '0.0']);
    if (e.host_stream_ffn_layers > 0) parts.push(['Layers streamed from RAM', e.host_stream_ffn_layers]);
    if (e.host_embed) parts.push(['Embeddings', 'in RAM']);
    setHTML(el, '<strong>' + (f.pending ? 'Working it out' : f.over ? 'Won’t fit' : f.tight ? 'A tight fit' : 'Fits') + '</strong><p>' + gib(f.total) + (f.budget ? ' of ' + gib(f.budget) : '') + ' GiB' + f.each + '</p>' +
      (f.over && e.summary ? '<p class="soft">' + esc(e.summary) + '</p>' : '<dl>' + parts.map(([a, b]) => '<dt>' + esc(a) + '</dt><dd>' + esc(b) + '</dd>').join('') + '</dl>'));
    if (f.pending) pollEstimate(); else vramTries = 0;
  }
  function pollEstimate() {
    if (vramTimer || vramTries >= 25) return;
    vramTimer = setTimeout(async () => {
      vramTimer = 0; vramTries++;
      try { const v = await api('/api/vram-estimate'); STATE.vram_estimate = v; if (typeof v.revision === 'number') vramRev = v.revision; renderMemory(); renderLevel(); renderHome(); } catch (_) {}
    }, 150);
  }

  /* ================================================================ the level: the window as a gauge */
  function renderLevel() {
    const gs = gpus(), f = fit(STATE.vram_estimate), box = $('level'), on = STATE.server_running;
    if (!gs.length) return;
    if (box.children.length !== gs.length) box.innerHTML = gs.map(() => '<div class="lv"><i class="ghost"></i><i class="fill"></i><i class="edge"></i></div>').join('');
    const cold = ((STATE.diff || {}).cold_fields || []).length > 0, loading = on && !isReady(STATE.phase), bad = route.page === 'home' && ['error', 'rocm', 'over'].includes(mode());
    if (on && !cold && f && !f.pending) needNow = f.total;
    const pending = on && cold && (needNow === null || Math.abs(f ? f.total - needNow : 0) > 100);
    gs.forEach((g, i) => {
      const el = box.children[i], up = p => 'translateY(' + (100 - clamp(p, 0, 100)).toFixed(2) + '%)';
      const need = f && i < f.ws ? (f.over ? 100 : f.total / (g.vram_total_mib || 1) * 100) : 0;
      const ghost = need && !bad && (!on || loading), edge = need && pending && !loading;
      el.classList.toggle('over', !!(f && f.over && !on && i < f.ws));
      el.children[0].style.transform = up(ghost ? need : 0);
      el.children[1].style.transform = up(g.vram_pct || 0);
      el.children[2].style.transform = edge ? up(need) : 'translateY(calc(100% + 4px))';
    });
    // The labels rest on the level while it is low and sink into it once it is deep enough to hold them
    const deep = window.innerHeight - 72, low = gs.map(g => (g.vram_pct || 0) / 100 * deep).filter(h => h < 96);
    $('h-gpus').style.bottom = Math.round(low.length ? Math.max(...low) + 14 : 36) + 'px';
    document.body.dataset.gpus = gs.length;
    setHTML($('h-gpus'), gs.map(() => '<div><b></b><span></span></div>').join(''));
    gs.forEach((g, i) => {
      const el = $('h-gpus').children[i];
      setText(el.children[0], gpuName(g.name));
      setText(el.children[1], gib(g.vram_used_mib) + ' of ' + gibShort(g.vram_total_mib) + ' GiB in use' + (on && !loading ? ', ' + Math.round(g.gpu_util_pct || 0) + '% busy' : ''));
    });
  }

  /* ================================================================ start screen: one sentence, one big thing */
  const door = (href, text) => '<button type="button" class="door" data-go="' + href + '">' + esc(text) + '</button>';
  const btn = (act, text, cls = '') => '<button type="button" class="btn ' + cls + '" data-do="' + act + '">' + esc(text) + '</button>';
  const slab = (act, text, off) => '<button type="button" class="slab" data-do="' + act + '"' + (off ? ' disabled' : '') + '>' + esc(text) + '</button>';

  function mode() {
    const rocm = STATE.rocm || {}, f = fit(STATE.vram_estimate), dl = ((UPDATE || {}).rocm_state || rocm.download_state || {}).phase;
    if (STATE.server_running) return isReady(STATE.phase) && transition !== 'restarting' ? 'run' : 'loading';
    if (transition === 'restarting') return 'loading';
    if (!rocm.available) return dl === 'downloading' || dl === 'applying' ? 'rocm-get' : 'rocm';
    if (STATE.phase === 'Error') {
      if (errorFor === null) errorFor = STATE.config.model_path;
      if (errorFor === STATE.config.model_path) return 'error';
    } else errorFor = null;
    if (!STATE.config.model_path) return 'pick';
    return f && f.over && !f.pending ? 'over' : 'off';
  }

  function renderHome() {
    const m = mode(), c = STATE.config, f = fit(STATE.vram_estimate), inf = (TELE && TELE.inference) || {};
    const act = (TELE && TELE.active_requests) || [];
    document.body.dataset.mode = m;
    document.body.toggleAttribute('data-bad', m === 'error' || m === 'rocm' || m === 'over');
    if (STATE.server_running && !((STATE.diff || {}).cold_fields || []).includes('Model')) { runningName = modelName(); try { sessionStorage.setItem('valinor-running', runningName); } catch (_) {} }
    const name = c.model_path ? modelName() : '';
    const run = STATE.server_running || transition === 'restarting' ? (runningName || 'The server') : name;
    let line = '', big = '', tail = '', more = '', acts = '', num = null, status = '';
    const who = n => door('model', n) + '<br>';

    if (m === 'run') {
      const live = !!inf.is_live_tg, tg = Number(inf.current_tg_tps) || 0, pp = Number(inf.current_pp_tps) || 0;
      const verb = transition === 'stopping' ? 'is stopping.' : !tg ? 'is running.' : act.length > 1 && live ? 'is writing ' + act.length + ' replies at once.' : live ? 'is writing.' : inf.is_live_pp ? 'is reading a prompt.' : 'is ready.';
      line = who(run) + '<span id="h-verb"></span>';
      if (tg > 0) { big = '<button type="button" class="num door-plain" data-go="activity" id="h-num" style="padding:0;border:0;background:none" aria-label="Speed, open Activity"></button>'; tail = 'tokens a second<span id="h-when"></span>'; }
      else if (inf.is_live_pp || act.length) { big = '<span class="words">Reading</span>'; tail = 'its first prompt.'; }
      else { big = '<span class="words">Ready</span>'; tail = 'Send it a message to see how fast it is.'; }
      more = '<span id="h-extra"></span><br><span id="h-extra2"></span>';
      acts = btn('chat', 'Open chat', 'fill') + btn('stop', transition === 'stopping' ? 'Stopping' : 'Stop');
      num = () => {
        setText($('h-verb'), verb);
        if (tg > 0) { setText($('h-num'), speed(tg)); $('h-num').classList.toggle('dim', !live); setText($('h-when'), live ? '.' : ' in the last reply.'); }
        setText($('h-extra'), pp > 0 ? 'It reads prompts at ' + speed(pp) + ' tokens a second.' : '');
        setText($('h-extra2'), inf.has_draft_stats ? Math.round(inf.last_draft_acc_pct) + '% of drafted tokens are used.' : '');
        $$('#h-acts button').forEach(b => { b.disabled = transition === 'stopping'; });
      };
      status = run + (live ? ' is writing at ' + speed(tg) + ' tokens a second' : inf.is_live_pp ? ' is reading a prompt' : ' is ready');
    } else if (m === 'loading' && transition === 'restarting') {
      line = who(run) + 'is restarting.'; big = '<span class="words">One moment</span>'; status = run + ' is restarting';
    } else if (m === 'loading') {
      line = who(run) + (transition === 'stopping' ? 'is stopping.' : 'is loading.');
      big = '<span class="num" id="h-num"></span>';
      tail = f ? 'of about ' + gib(f.total) + ' GiB' + (f.each || ' of graphics memory') + '.' : 'GiB of graphics memory in use.';
      more = '<button type="button" class="mono" data-go="activity/log" title="Open the log" id="h-last"></button>';
      acts = btn('stop', 'Cancel');
      num = () => { $$('#h-acts button').forEach(b => { b.disabled = !!transition; }); const g = gpus()[0]; setText($('h-num'), g ? gib(g.vram_used_mib) : '0.0'); setText($('h-last'), lastLine); };
      status = run + ' is loading';
    } else if (m === 'pick') {
      const ms = MODELS.models || [];
      line = ms.length ? 'Which model do you want to run?' : TELE && TELE.models_scanning ? 'Looking for models.' : 'There are no models in your folders.';
      more = ms.length ? '<div id="picks">' + ms.slice(0, 8).map(x => '<button type="button" class="pick" data-pick="' + esc(x.path) + '" title="' + esc(x.path) + '"><span>' + esc((x.caps && x.caps.model_name) || x.display_name) + '</span><span>' + bytes(x.total_bytes) + '</span></button>').join('') + '</div>'
        : 'Add the folder that holds your .gguf files, or pick one file.';
      acts = (ms.length > 8 ? btn('all-models', 'All ' + ms.length + ' models') : '') + btn('browse-model', 'Browse for a file', ms.length ? '' : 'fill') + btn('folders', 'Add a folder');
      status = 'No model chosen';
    } else if (m === 'rocm') {
      const rt = STATE.rocm.error_kind === 'runtime', failed = ((UPDATE || {}).rocm_state || {}).phase === 'error' ? UPDATE.rocm_state.message : '';
      line = rt ? 'A ROCm runtime file is missing.<br>Your GPU can’t be used without it.' : 'AMD’s ROCm runtime isn’t installed.<br>Valinor needs it to use your GPU.';
      big = slab('rocm-get', 'Get ROCm');
      more = esc(failed || STATE.rocm.error || '');
      acts = btn('rocm-folder', 'Choose its folder') + btn('rocm-check', 'Check again') + btn('rocm-guide', 'Install guide');
      status = 'ROCm is missing';
    } else if (m === 'rocm-get') {
      line = 'Getting ROCm ready.<br>You can leave this window open.';
      big = '<span class="num" id="h-num"></span>'; tail = '<span id="h-dl"></span>';
      num = () => { const s = ((UPDATE || {}).rocm_state) || {}; const p = s.total_bytes > 0 ? s.downloaded_bytes / s.total_bytes * 100 : 0; setText($('h-num'), Math.floor(p) + '%'); setText($('h-dl'), s.phase === 'applying' ? s.message : bytes(s.downloaded_bytes) + ' of ' + bytes(s.total_bytes) + ', ' + bytes(s.speed_bps) + ' a second'); };
      status = 'Downloading ROCm';
    } else if (m === 'error') {
      const e = (TELE && TELE.last_error) || '', oom = /out ?of ?memory|oom/i.test(e);
      line = who(name) + 'stopped with an error.';
      big = '<span class="words">' + (oom ? 'Out of memory' : 'It didn’t run') + '</span>';
      more = '<p>' + esc(e || 'The server quit without saying why. The log may show more.') + (oom ? '. A smaller context or smaller KV cache types need less memory.' : '') + '</p>';
      acts = btn('start', transition ? 'Starting' : 'Try again', 'fill') + btn('settings', 'Change settings') + btn('log', 'Open the log');
      status = name + ' stopped with an error';
    } else if (m === 'over') {
      line = who(name) + 'with ' + door('settings/main/n_ctx', showCtx(c.n_ctx) + ' of context') + ' is too big.';
      big = '<span class="words">Won’t fit</span>';
      more = '<p>' + esc(STATE.vram_estimate.summary || 'It needs ' + gib(f.total) + ' GiB' + f.each + ' and only ' + gib(f.budget) + ' GiB is usable.') + '</p>';
      acts = btn('settings', 'Change settings', 'fill') + btn('start', transition ? 'Starting' : 'Start anyway');
      status = name + ' won’t fit';
    } else {
      line = who(name) + 'is off.';
      big = slab('start', transition === 'starting' ? 'Starting' : 'Start', transition === 'starting');
      tail = !f ? '' : f.pending ? 'Working out the memory it needs.' : 'With ' + door('settings/main/n_ctx', showCtx(c.n_ctx) + ' of context') + ' it takes<br>' + gib(f.total) + ' of ' + gib(f.budget) + ' GiB' + f.each + (f.tight ? ', a tight fit.' : '.');
      status = name + ' is off';
    }
    const held = document.activeElement, inside = $('home').contains(held);
    setHTML($('h-line'), line); setHTML($('h-big'), big); setHTML($('h-tail'), tail); setHTML($('h-more'), more); setHTML($('h-acts'), acts);
    $('h-tail').hidden = !tail; $('h-acts').hidden = !acts;
    if (inside && !document.contains(held)) $('h-line').focus({ preventScroll: true }); // what was pressed is gone
    if (num) num();
    setText($('bar-status'), status);
    $('bar-status').title = status;
    announce(m, status);
    renderNotice(m);
    renderBar(m);
  }
  let lastMode = '';
  function announce(m, text) {
    if (lastMode && lastMode !== m) $('announce').textContent = m === 'run' ? (runningName || 'The server') + ' is ready' : text;
    lastMode = m;
  }

  function renderNotice(m) {
    const d = STATE.diff || {}, names = [...(d.cold_fields || []), ...(d.hot_fields || [])].map(x => DIFF_NAMES[x] || x), hw = (TELE && TELE.hw) || {};
    const wr = Math.max(hw.disk_write_bps || 0, hw.disk_hot_write_bps || 0);
    let html = '';
    if (STATE.server_running && names.length && !transition) {
      const hot = d.can_hot_reload && !d.requires_restart;
      html = '<div>You changed <b>' + esc(list(names)) + '</b>. ' + (hot ? 'This can be applied without a restart.' : 'The server has to restart to use ' + (names.length > 1 ? 'them.' : 'it.')) + '</div>' +
        '<button type="button" class="btn small fill" data-do="' + (hot ? 'hot' : 'restart') + '">' + (hot ? 'Apply now' : 'Restart to apply') + '</button>';
    } else if (wr >= DISK_WRITE_HIGH) {
      html = '<div>The disk' + (hw.disk_hot_write_dev ? ' ' + esc(hw.disk_hot_write_dev) : '') + ' is being <b>written to heavily</b>, over 50 MB/s. This is often the page file, and it wears the drive.</div>';
    }
    for (const id of ['h-notice', 'p-notice']) { setHTML($(id), html); $(id).hidden = !html; }
    if (m === 'run') $('h-more').hidden = !!html; // the notice takes the place of the small print
    else $('h-more').hidden = false;
    const slim = STATE.server_running && names.length > 0;
    $$('#h-acts .btn').forEach(b => { if (b.dataset.do === 'chat') b.classList.toggle('fill', !slim); });
  }

  function renderBar(m) {
    const b = $('bar-act'), on = STATE.server_running;
    b.hidden = route.page === 'home' || !(on || m === 'off' || m === 'over' || m === 'error');
    b.dataset.do = on ? 'stop' : 'start';
    b.classList.toggle('fill', !on);
    setText(b, transition === 'starting' ? 'Starting' : transition === 'stopping' ? 'Stopping' : on ? (m === 'loading' ? 'Cancel' : 'Stop') : 'Start');
    if (transition === 'restarting') setText(b, 'Restarting');
    b.disabled = !!transition;
  }

  /* ================================================================ model page */
  const NONE = { draft_path: 'None', vocab_path: 'None', mmproj_path: 'None, text only' };
  const COMPANIONS = [['draft_path', 'Drafter', 'drafters', 'gguf'], ['vocab_path', 'Draft words', 'vocabs', 'bin'], ['mmproj_path', 'Vision', 'mmprojs', 'gguf']];
  function companionHTML([k, label, key]) {
    const c = STATE.config, cur = c[k] || '', cp = caps(), ok = (MODELS[key] || []).filter(x => x.compatible !== false);
    const own = k === 'draft_path' ? (cp.has_builtin_drafter && (cp.builtin_drafter_label || 'built in')) : k === 'mmproj_path' ? (cp.has_builtin_vision && (cp.builtin_vision_label || 'built in')) : (STATE.default_vocab_path && base(STATE.default_vocab_path));
    const opts = [];
    if (own || cur === DEFAULT) opts.push([DEFAULT, 'Model default' + (own ? ' (' + own + ')' : '')]);
    opts.push(['', NONE[k]]);
    ok.forEach(x => opts.push([x.path, x.display_name + ', ' + bytes(x.total_bytes)]));
    if (cur && cur !== DEFAULT && !ok.some(x => x.path === cur)) opts.push([cur, base(cur)]);
    opts.push(['__browse__', 'Browse for a file…']);
    return '<div class="row" data-tip="' + k + '"><label class="row-l" for="c-' + k + '">' + label + '</label><div class="row-v"><select id="c-' + k + '" data-companion="' + k + '">' +
      opts.map(([v, l]) => '<option value="' + esc(v) + '"' + (v === cur ? ' selected' : '') + '>' + esc(l) + '</option>').join('') + '</select></div></div>';
  }
  function renderModels() {
    const cur = STATE.config.model_path, ms = [...(MODELS.models || [])];
    if (cur && !ms.some(x => x.path === cur)) ms.unshift({ path: cur, display_name: base(cur), total_bytes: 0, caps: caps() });
    const html = ms.map(x => {
      const on = x.path === cur, nm = (x.caps && x.caps.model_name) || x.display_name;
      return '<div class="model' + (on ? ' on' : '') + '" data-tip="model_path"><button type="button" data-model="' + esc(x.path) + '" aria-pressed="' + on + '"><b>' + esc(nm) + '</b><span class="size">' + (x.total_bytes ? bytes(x.total_bytes) : '') + '</span><small>' + esc(x.display_name) + (x.shard_count > 1 ? ', ' + x.shard_count + ' files' : '') + '</small></button>' +
        (on ? '<div class="with">' + COMPANIONS.map(companionHTML).join('') + '<p class="path">' + esc(x.path) + '</p><div class="acts tight after"><button type="button" class="btn small" data-do="clear-model">Unselect this model</button></div></div>' : '') + '</div>';
    }).join('');
    const box = $('model-list');
    if (box._html !== html) {
      const a = document.activeElement, id = box.contains(a) ? (a.id ? '#' + a.id : a.dataset.model ? '[data-model="' + CSS.escape(a.dataset.model) + '"]' : '') : '';
      setHTML(box, html);
      const back = id && box.querySelector(id);
      if (back) back.focus({ preventScroll: true });
    }
    const n = (MODELS.models || []).length + (MODELS.drafters || []).length + (MODELS.mmprojs || []).length;
    setText($('scan-count'), TELE && TELE.models_scanning ? 'Looking' : n + ' files found');
  }
  function renderSetups() {
    const ps = STATE.profiles || [];
    setHTML($('setup-list'), ps.length ? ps.map(p => '<div class="item" data-tip="profile"><button type="button" class="name" data-setup="' + esc(p) + '" title="Load this setup">' + esc(p) + '</button>' + (p === STATE.active_profile ? '<span class="soft">In use</span>' : '') + '<button type="button" class="door" data-setup-del="' + esc(p) + '" aria-label="Delete ' + esc(p) + '">Delete</button></div>').join('') : '<p class="soft">No setups saved yet.</p>');
    if (document.activeElement !== $('setup-name')) $('setup-name').value = STATE.active_profile || '';
  }

  /* ================================================================ activity page */
  const pct = (v, d = 0) => (Number(v) || 0).toFixed(d) + '%';
  let doneKey = '';
  function renderRequests() {
    const inf = TELE.inference || {}, act = TELE.server_running ? TELE.active_requests || [] : [], done = (TELE.recent_requests || []).slice(0, 80);
    const fig = [['Writing' + (inf.is_live_tg ? '' : ', last reply'), inf.current_tg_tps > 0 ? inf.current_tg_tps.toFixed(1) + '<small>tok/s</small>' : '–'], ['Reading' + (inf.is_live_pp ? '' : ', last prompt'), inf.current_pp_tps > 0 ? int(inf.current_pp_tps) + '<small>tok/s</small>' : '–']];
    if (inf.has_draft_stats) fig.push(['Drafts used', pct(inf.last_draft_acc_pct) + '<small>' + (Number(inf.last_draft_mean_len) || 0).toFixed(1) + ' a step</small>']);
    if (inf.has_moe_stats) fig.push(['Experts found in VRAM', pct(inf.moe_hit_pct, 1) + '<small>' + int(inf.moe_pool_used) + ' of ' + int(inf.moe_pool_cap) + ' slots</small>']);
    setHTML($('figures'), fig.map(([l, v]) => '<div><dt>' + l + '</dt><dd>' + v + '</dd></div>').join(''));
    const img = r => (r.has_vision ? ' <span class="soft">+ ' + (r.vision_images || 1) + ' image' + (r.vision_images > 1 ? 's' : '') + '</span>' : '');
    const cells = a => '<tr>' + a.map(x => '<td>' + x + '</td>').join('') + '</tr>', no = '<span class="soft">–</span>';
    setHTML($('req-live'), act.map(r => { const w = r.phase === 'decode'; return cells([w ? 'Writing now' : 'Reading now', (w || !r.prompt_total ? int(r.prompt_tokens || r.prompt_total) : int(r.prompt_tokens) + ' of ' + int(r.prompt_total)) + img(r), r.pp_tps > 0 ? int(r.pp_tps) : no, w ? int(r.gen_tokens) : no, w && r.tg_tps > 0 ? r.tg_tps.toFixed(1) : no, no, ((r.elapsed_ms || 0) / 1000).toFixed(1) + ' s']); }).join(''));
    const key = done.length ? done.length + done[0].timestamp + done[0].total_ms : '';
    if (key !== doneKey) {
      doneKey = key;
      const sc = document.querySelector('.table-wrap'), was = sc.scrollTop, h = sc.scrollHeight;
      $('req-done').innerHTML = done.map(r => cells([esc(r.timestamp), int(r.prompt_tokens) + img(r), r.pp_tps > 0 ? int(r.pp_tps) : no, int(r.gen_tokens), r.gen_tokens > 1 && r.tg_tps > 0 ? r.tg_tps.toFixed(1) : no, r.has_draft ? pct(r.draft_acc_pct) : no, ((Number(r.total_ms) || 0) / 1000).toFixed(1) + ' s'])).join('');
      if (was > 0) sc.scrollTop = was + sc.scrollHeight - h; // keep the rows being read in place
    }
    const none = !act.length && !done.length;
    $('req-empty').hidden = !none; document.querySelector('.table-wrap').hidden = none;
  }

  /* The API keeps history for the first GPU only, so the second one is recorded here */
  const own = {};
  function record() { gpus().forEach((g, i) => { if (!i) return; for (const [k, v] of [['m' + i, g.vram_pct], ['c' + i, g.gpu_util_pct]]) { (own[k] = own[k] || []).push(v || 0); if (own[k].length > 90) own[k].shift(); } }); }
  function hwRows() {
    const h = TELE.hw || {}, inf = TELE.inference || {}, hist = h.history || {}, rows = [], on = TELE.server_running;
    const perc = v => pct(v);
    gpus().forEach((g, i) => {
      rows.push({ id: 'gm' + i, cls: 'g' + (i % 2), n: gpuName(g.name), s: 'Memory', v: gib(g.vram_used_mib) + ' GiB', x: pct(g.vram_pct) + ' of ' + gibShort(g.vram_total_mib) + ' GiB', a: i ? own['m' + i] : hist.vram, max: 100, f: perc });
      rows.push({ id: 'gc' + i, cls: 'g' + (i % 2), n: gpuName(g.name), s: 'Compute', v: pct(g.gpu_util_pct), x: 'busy', a: i ? own['c' + i] : hist.gpu, max: 100, f: perc });
    });
    rows.push({ id: 'cpu', n: 'Processor', v: pct(h.cpu_pct), x: 'busy', a: hist.cpu, max: 100, f: perc });
    rows.push({ id: 'ram', n: 'System RAM', v: gib(h.ram_used_mib) + ' GiB', x: pct(h.ram_pct) + ' of ' + gibShort(h.ram_total_mib) + ' GiB', a: hist.ram, max: 100, f: perc });
    if (on && inf.arena_alloc_mib > 0) rows.push({ id: 'arena', n: 'Expert arena', s: int(inf.arena_slots) + ' slots in system RAM', v: gib(inf.arena_alloc_mib) + ' GiB', x: gib(inf.arena_used_mib) + ' used, ' + gib(inf.arena_pinned_mib) + ' pinned', a: hist.arena, max: 100, f: perc });
    else rows.push({ id: 'arena', n: 'Engine RAM', v: on && h.engine_ram_mib > 0 ? gib(h.engine_ram_mib) + ' GiB' : 'None', x: on ? 'no arena in use' : 'server is off' });
    const wr = Math.max(h.disk_write_bps || 0, h.disk_hot_write_bps || 0), hot = wr >= DISK_WRITE_HIGH, mb = v => mbs(v * 1e6);
    if (h.has_disk) {
      rows.push({ id: 'dr', n: 'Disk read', v: mbs(h.disk_read_bps), x: '', a: hist.disk_r, max: Math.max(100, ...(hist.disk_r || [0])), f: mb });
      rows.push({ id: 'dw', n: 'Disk write', cls: hot ? 'bad' : '', v: mbs(wr), x: hot ? 'wears the drive' + (h.disk_hot_write_dev ? ' ' + h.disk_hot_write_dev : '') : '', a: hist.disk_w, max: Math.max(100, ...(hist.disk_w || [0])), f: mb });
    }
    return rows;
  }
  let hwNow = [], hover = null;
  function renderHardware() {
    hwNow = hwRows();
    setHTML($('hw-rows'), hwNow.map(r => '<div class="hw" id="hw-' + r.id + '"><div class="n">' + esc(r.n) + (r.s ? '<small>' + esc(r.s) + '</small>' : '') + '</div>' + (r.a !== undefined || r.max ? '<div class="plot" data-plot="' + r.id + '"><svg viewBox="0 0 89 40" preserveAspectRatio="none" aria-hidden="true"><path class="a"/><path class="l"/></svg><span class="x"></span></div>' : '<div></div>') + '<div class="v"><b></b><small></small></div></div>').join(''));
    for (const r of hwNow) {
      const el = $('hw-' + r.id), a = r.a || [];
      el.className = 'hw ' + (r.cls || '');
      if (a.length > 1) {
        const pts = a.map((v, i) => (89 - (a.length - 1 - i)) + ' ' + (39 - clamp(v / r.max, 0, 1) * 38).toFixed(1));
        el.querySelector('.l').setAttribute('d', 'M' + pts.join('L'));
        el.querySelector('.a').setAttribute('d', 'M' + (90 - a.length) + ' 40L' + pts.join('L') + 'L89 40Z');
      }
      if (hover && hover.id === r.id) showMoment(); else { setText(el.querySelector('.v b'), r.v); setText(el.querySelector('.v small'), r.x || ''); }
    }
  }
  function showMoment() {
    const r = hwNow.find(x => x.id === hover.id), el = r && $('hw-' + r.id);
    if (!el || !(r.a || []).length) return;
    const ago = Math.round((1 - hover.x) * 89), v = r.a[r.a.length - 1 - ago], line = el.querySelector('.x');
    line.style.display = 'block'; line.style.left = (1 - ago / 89) * 100 + '%';
    setText(el.querySelector('.v b'), v === undefined ? '–' : r.f(v)); setText(el.querySelector('.v small'), ago ? ago + ' seconds ago' : 'now');
  }

  let logSeq = 0, lastLine = '', follow = true, logTop = 0;
  async function pollLogs() {
    try {
      const r = await api('/api/logs?since=' + logSeq);
      if (!r.lines || !r.lines.length) return;
      const pre = $('log-pre');
      pre.append(r.lines.map(l => l.text).join('\n') + '\n');
      if (pre.childNodes.length > 200 || pre.textContent.length > 260000) pre.textContent = pre.textContent.slice(-200000);
      logSeq = r.last_seq; lastLine = r.lines[r.lines.length - 1].text;
      setText($('log-count'), int(r.total_kept) + ' lines');
      if (follow) toEnd();
    } catch (_) {}
  }
  const toEnd = () => { const p = $('log-pre'); p.scrollTop = p.scrollHeight; logTop = p.scrollTop; };
  function setFollow(on) { follow = on; setRadio('follow', on ? 1 : 0); if (on) toEnd(); }

  /* ================================================================ app settings */
  function applyLook(id, save) {
    const v = ['day', 'night', 'auto'].includes(id) ? id : 'day';
    document.documentElement.dataset.look = v === 'night' || (v === 'auto' && matchMedia('(prefers-color-scheme: dark)').matches) ? 'night' : 'day';
    try { localStorage.setItem('valinor-theme', v); } catch (_) {}
    setRadio('look', v);
    if (SETTINGS) SETTINGS.theme = v;
    if (save) post('/api/settings', { theme: v }).catch(() => {});
  }
  function renderSettingsPages() {
    if (!SETTINGS) return;
    const dirs = SETTINGS.scan_dirs || [];
    setHTML($('folder-list'), dirs.length ? dirs.map((d, i) => '<div class="item"><span class="path" title="' + esc(d) + '">' + esc(d) + '</span><button type="button" class="door" data-folder-del="' + i + '" aria-label="Remove ' + esc(d) + '">Remove</button></div>').join('') : '<p class="soft">No folders yet.</p>');
    const put = (id, v) => { if (document.activeElement !== $(id)) $(id).value = v || ''; };
    put('upd-repo', SETTINGS.update_repo); put('rocm-dir', SETTINGS.rocm_dir); put('memd-socket', SETTINGS.memd_socket || '/run/valinor-memd.sock');
    setRadio('auto_check_updates', SETTINGS.auto_check_updates ? 1 : 0);
    setRadio('enable_hot_reload', SETTINGS.enable_hot_reload ? 1 : 0);
    setRadio('use_memd', SETTINGS.use_memd ? 1 : 0);
    $('memd').hidden = !STATE || STATE.platform !== 'linux';
  }
  function renderKeys() {
    const n = KEYS.active_count || 0;
    setRadio('require_auth', KEYS.require_auth ? 1 : 0); setRadio('show_keys', showKeys ? 1 : 0);
    setText($('ak-lead'), KEYS.require_auth ? (n ? 'Only apps with one of ' + n + ' working key' + (n > 1 ? 's' : '') + ' can use the server.' : 'No key is turned on, so the server is still open to anyone who can reach it.') : 'Anyone who can reach the server’s address can use it.');
    setHTML($('ak-list'), (KEYS.keys || []).length ? KEYS.keys.map(k => {
      const id = esc(k.id);
      return '<div class="key' + (k.enabled ? '' : ' offkey') + '"><div class="top">' + (renaming === k.id
        ? '<form data-ak-form="' + id + '"><input type="text" id="ak-rename" maxlength="120" value="' + esc(k.name) + '" aria-label="New name"><button type="submit" class="btn small">Save</button></form>'
        : '<span title="' + esc(k.name) + '">' + esc(k.name) + '</span>') + '<span class="soft">' + (k.enabled ? 'On' : 'Off') + ', added ' + esc(String(k.created_at || '').slice(0, 10)) + '</span></div>' +
        '<div class="sub"><span class="path">' + esc(showKeys ? k.key : k.masked_key) + '</span><button type="button" class="door last" data-ak="copy" data-id="' + id + '">Copy</button><button type="button" class="door" data-ak="rename" data-id="' + id + '">Rename</button><button type="button" class="door" data-ak="toggle" data-id="' + id + '">Turn ' + (k.enabled ? 'off' : 'on') + '</button><button type="button" class="door" data-ak="delete" data-id="' + id + '">Delete</button></div></div>';
    }).join('') : '<p class="soft">No keys yet.</p>');
  }
  const takeKeys = r => { if (r.api_keys) KEYS = r.api_keys; if (r.state) { STATE = r.state; render(); } renderKeys(); };
  const newKey = async () => { const r = await post('/api/api-keys/generate'); if (r.key) $('ak-key').value = r.key; };
  async function copyKey(id, quiet) {
    const r = await post('/api/api-keys/copy', { id });
    if (!r.ok) return toast(r.error || 'The key could not be copied.', true);
    copy(r.key);
    if (!quiet) toast('Copied the key for ' + r.name);
  }

  async function pollUpdate() {
    try {
      UPDATE = await api('/api/update');
      const i = UPDATE.info || {}, s = UPDATE.state || {}, r = UPDATE.rocm_state || {};
      const avail = !!(i.checked && i.update_available), busy = ['downloading', 'verifying', 'applying', 'restarting'].includes(s.phase);
      const day = d => { const t = new Date(d); return isNaN(t) ? '' : t.toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' }); };
      const here = 'You have build ' + (i.current_short_commit || 'unknown') + (day(i.current_date) ? ' from ' + day(i.current_date) : '') + '.';
      const rate = x => (x.speed_bps > 0 ? ', ' + bytes(x.speed_bps) + ' a second' : '');
      setText($('upd-status'), busy ? (s.message || 'Updating') + rate(s) : i.error ? i.error : avail ? 'Version ' + (i.remote_tag || i.remote_short_commit || '').replace(/^v/, '') + ' is ready' + (i.asset_size ? ', ' + bytes(i.asset_size) + '.' : '.') + (i.notes ? ' ' + i.notes : '') + ' ' + here : i.checked ? 'Valinor is up to date. ' + here : here);
      $('nav-update').hidden = !avail && !busy; setText($('nav-update'), busy ? 'Updating' : 'Update ready');
      $('upd-prog').hidden = !busy;
      if (s.total_bytes > 0) $('upd-prog').firstElementChild.style.width = clamp(s.downloaded_bytes / s.total_bytes * 100, 0, 100) + '%';
      $('btn-upd-apply').hidden = !avail; $('btn-upd-apply').disabled = busy; $('btn-upd-rollback').hidden = !i.can_rollback; $('btn-upd-rollback').disabled = busy;
      const getting = r.phase === 'downloading' || r.phase === 'applying';
      $('rocm-prog').hidden = !getting; $('btn-rocm-get').disabled = getting;
      if (r.total_bytes > 0) $('rocm-prog').firstElementChild.style.width = clamp(r.downloaded_bytes / r.total_bytes * 100, 0, 100) + '%';
      const ok = STATE && STATE.rocm && STATE.rocm.available;
      setText($('rocm-status'), getting ? (r.message || 'Downloading') + rate(r) : r.phase === 'error' ? r.message : ok ? 'ROCm is working, from ' + ((SETTINGS && SETTINGS.rocm_detected_dir) || STATE.rocm.detected_dir) : (STATE && STATE.rocm && STATE.rocm.error) || 'ROCm was not found.');
      if (r.phase === 'done' && STATE && !STATE.rocm.available) { SETTINGS = await api('/api/settings'); await reload(); toast('ROCm is ready'); }
      else if (STATE && !STATE.rocm.available) renderHome();
      return busy || getting;
    } catch (_) { return false; }
  }

  /* ================================================================ pages */
  const sectionList = page => PAGES[page].sections.filter(s => !s.when || s.when());
  let indexKey = '';
  function renderIndex() {
    if (route.page === 'home' || !STATE) return;
    const html = sectionList(route.page).map(s => '<a href="#' + route.page + '/' + s.id + '"' + (s.id === 'appearance' ? ' class="gap"' : '') + '>' + esc(s.title) + '</a>').join('');
    if (indexKey !== route.page + html) { indexKey = route.page + html; $('index-list').innerHTML = html; }
    const q = $('find').value.trim() && route.page === 'settings';
    $$('#index-list a').forEach(a => { if (!q && a.getAttribute('href') === '#' + route.page + '/' + route.sec) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); });
  }

  function go(hash) { if (location.hash === '#' + hash) navigate(); else location.hash = hash; }
  function navigate(ev) {
    let [page, sec, key] = decodeURIComponent(location.hash.slice(1)).split('/');
    if (!PAGES[page]) { page = 'home'; sec = ''; }
    const from = route.page, changed = from !== page;
    if (page !== 'home') { const ss = sectionList(page); if (!ss.some(s => s.id === sec)) sec = ss[0].id; }
    route = { page, sec };
    document.body.dataset.page = page;
    $('home').hidden = page !== 'home'; $('page').hidden = page === 'home';
    $$('#bar nav a').forEach(a => { if (a.dataset.nav === page) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); });
    if (page === 'home') {
      renderHome(); renderLevel();
      if (changed && ev) { const b = lastHome && document.contains(lastHome) ? lastHome : $('h-line'); b.focus({ preventScroll: true }); }
      return;
    }
    if (changed || sec !== $('body').dataset.sec) { $('find').value = ''; $('body').scrollTop = 0; renaming = null; }
    $('body').dataset.sec = sec;
    showSection();
    renderLevel(); renderBar(mode());
    if (page === 'settings') openSettings(sec);
    if (page === 'activity' && TELE) { renderRequests(); renderHardware(); if (sec === 'log' && follow) toEnd(); }
    const row = key && ROWS.find(r => r.k === key);
    if (row && row.input) { row.input.focus(); showHelp(row.tip || row.k, row.el); }
    else if (changed && ev) $('title').focus({ preventScroll: true });
  }

  function showSection() {
    const { page, sec } = route, q = page === 'settings' ? $('find').value.trim().toLowerCase() : '';
    const def = PAGES[page].sections.find(s => s.id === sec), wide = !q && (PAGES[page].wide || def.wide);
    document.body.toggleAttribute('data-wide', !!wide);
    $('title').textContent = q ? 'Settings with “' + $('find').value.trim() + '”' : def.title;
    $$('.sec').forEach(el => el.classList.toggle('on', !q && el.id === 's-' + page + '-' + sec));
    let hits = 0;
    const text = (r, s) => { const d = (window.VALINOR_TOOLTIPS || {})[r.tip || r.k] || {}; return (r.l + ' ' + r.d + ' ' + r.k + ' ' + (d.title || '') + ' ' + s.title).toLowerCase().replace(/_/g, ' '); };
    // Word starts first ("top" is Top-P, not Autopilot), any part of a word only when that finds nothing
    const starts = x => (' ' + x.replace(/[^a-z0-9]/g, ' ')).includes(' ' + q.replace(/[^a-z0-9]/g, ' ').trim()), part = x => x.includes(q);
    const match = q && SECTIONS.some(s => s.rows.some(r => !r.el.hidden && starts(text(r, s)))) ? starts : part;
    for (const s of SECTIONS) {
      let any = 0;
      for (const r of s.rows) {
        const hit = !q || match(text(r, s));
        r.el.style.display = hit ? '' : 'none';
        if (q && hit && !r.el.hidden) any++;
      }
      const el = $('s-settings-' + s.id);
      if (q) el.classList.toggle('on', any > 0 && (!s.when || s.when()));
      $$('.sec-after, .lead', el).forEach(x => { x.style.display = q ? 'none' : ''; });
      hits += any;
    }
    let box = $('find-more');
    if (!box) { box = document.createElement('div'); box.id = 'find-more'; $('settings-sections').after(box); }
    const apps = q ? APP_SECTIONS.filter(s => (s.title + ' ' + s.words).toLowerCase().includes(q)) : [];
    setHTML(box, !q ? '' : apps.map(s => '<div class="item"><button type="button" class="name" data-go="settings/' + s.id + '">' + esc(s.title) + '</button></div>').join('') || (hits ? '' : '<p class="soft">Nothing matches. Try the name of the flag, such as “top-k” or “ngl”.</p>'));
    const first = page === 'settings' && ROWS.find(r => r.el.style.display !== 'none' && !r.el.hidden && r.el.closest('.sec.on'));
    helpFor = ' '; showHelp(first ? first.tip || first.k : page === 'model' ? 'model_path' : '');
    renderIndex();
  }

  async function openSettings(sec) {
    const [s, k] = await Promise.all([api('/api/settings'), sec === 'keys' ? api('/api/api-keys') : null]);
    SETTINGS = { ...s, theme: SETTINGS ? SETTINGS.theme : s.theme };
    renderSettingsPages();
    if (k) { KEYS = k; renderKeys(); if (!$('ak-key').value) newKey(); }
    if (sec === 'updates' || sec === 'rocm') pollUpdate();
  }

  function render() {
    if (!STATE) return;
    if (typeof STATE.vram_estimate_revision === 'number') vramRev = STATE.vram_estimate_revision;
    syncRows(); renderMemory(); renderLevel(); renderHome(); renderModels(); renderSetups();
    if (route.page !== 'home') {
      const ss = sectionList(route.page);
      if (!ss.some(s => s.id === route.sec)) go(route.page + '/' + ss[0].id); else renderIndex();
    }
  }

  async function pollTelemetry() {
    try {
      const d = await api('/api/telemetry'), was = STATE.server_running, phase = STATE.phase;
      TELE = d;
      STATE.server_running = d.server_running; STATE.phase = d.phase; STATE.listening_url = d.listening_url;
      if (d.active_engine) STATE.active_engine = d.active_engine;
      if (typeof d.models_revision === 'number' && d.models_revision !== modelsRev) { const first = modelsRev < 0; modelsRev = d.models_revision; if (!first) api('/api/models').then(m => { MODELS = m; renderModels(); renderHome(); }).catch(() => {}); }
      if (d.vram_estimate && d.vram_estimate_revision !== vramRev) { vramRev = d.vram_estimate_revision; STATE.vram_estimate = d.vram_estimate; renderMemory(); }
      if (was !== d.server_running || (phase !== d.phase && (phase === 'Loading Model...' || d.phase === 'Error'))) { if (!transition) await reload(); }
      record(); renderLevel(); renderHome();
      if (route.page === 'activity') { if (route.sec === 'requests') renderRequests(); else if (route.sec === 'hardware') renderHardware(); }
    } catch (_) {}
  }

  /* ================================================================ actions */
  async function serverCall(kind, url, fail) {
    if (transition) return;
    transition = kind; renderHome();
    let ok = false;
    try { const r = await post(url); ok = r.ok; if (!r.ok) toast(r.error || fail, true); } catch (_) { toast(fail, true); }
    transition = '';
    await reload();
    return ok;
  }
  const openUrl = url => post('/api/open-url', { url });
  async function browse(field, filter, title) {
    const r = await post('/api/dialog/file', { title: title || 'Select ' + field, filter });
    if (r.ok && r.path) { await patch({ [field]: r.path }); return true; }
    if (r.has_gui === false) toast('File windows are not available here. Add a model folder in Settings instead.', true);
    return false;
  }
  const rocmGet = async () => { const r = await post('/api/rocm/download', {}); if (!r.ok) toast(r.error || 'The download could not start.', true); await pollUpdate(); renderHome(); };
  const rocmSet = async dir => { const r = await post('/api/rocm/set', { dir }); SETTINGS = await api('/api/settings'); await reload(); renderSettingsPages(); pollUpdate(); toast(r.ok ? 'ROCm is ready' : (r.rocm_error || 'ROCm was not found in that folder.'), !r.ok); };
  const rocmCheck = async () => { const r = await post('/api/rocm/recheck'); await reload(); pollUpdate(); toast(r.ok ? 'ROCm is working' : 'ROCm still was not found.', !r.ok); };
  const rocmGuide = () => openUrl('https://rocm.docs.amd.com/projects/install-on-' + (STATE.platform === 'linux' ? 'linux' : 'windows') + '/en/latest/');
  const rescan = async () => { setText($('scan-count'), 'Looking'); const r = await post('/api/models/rescan'); if (r.models) MODELS = r.models; renderModels(); renderHome(); toast('Found ' + (MODELS.models || []).length + ' models'); };

  const DO = {
    start: () => { errorFor = null; return serverCall('starting', '/api/server/start', 'The server could not start.'); },
    stop: () => serverCall('stopping', '/api/server/stop', 'The server could not be stopped.'),
    restart: () => serverCall('restarting', '/api/server/restart', 'The server could not restart.'),
    hot: async () => { const r = await post('/api/server/hot-reload', { clear_kv: false, clear_prompt_cache: false }); toast(r.ok ? 'Applied in ' + Math.round(r.elapsed_ms || 0) + ' ms' : (r.error || 'The change could not be applied.'), !r.ok); await reload(); },
    chat: () => openUrl(loopback(STATE.listening_url || 'http://' + (/^(0\.0\.0\.0|::)?$/.test(STATE.config.host) ? '127.0.0.1' : STATE.config.host) + ':' + STATE.config.port + '/')),
    settings: () => go('settings/main'), log: () => go('activity/log'), folders: () => go('settings/folders'), 'all-models': () => go('model/models'),
    'browse-model': () => browse('model_path', 'gguf', 'Select model'),
    'clear-model': () => patch({ model_path: '' }),
    'rocm-get': rocmGet, 'rocm-check': rocmCheck, 'rocm-guide': rocmGuide,
    'rocm-folder': async () => { const d = await post('/api/dialog/folder', { title: 'Select AMD ROCm folder' }); if (d.ok && d.path) await rocmSet(d.path); },
    'reset-safe': async () => { const r = await post('/api/reset-defaults'); if (r.state) { STATE = r.state; render(); toast('Back to safe defaults'); } },
    'reset-sampling': () => patch(Object.fromEntries(SECTIONS.find(s => s.id === 'sampling').rows.map(r => [r.k, ''])), { recompute: false }),
    'copy-cli': async () => { const r = await post('/api/copy-cli'); copy(r.cli); toast('Copied the command'); }
  };

  function bind() {
    document.addEventListener('click', e => {
      const t = e.target.closest('[data-do], [data-go], [data-pick], [data-model]');
      if (!t || t.disabled) return;
      if (route.page === 'home') lastHome = t;
      if (t.dataset.do) DO[t.dataset.do]();
      else if (t.dataset.go) go(t.dataset.go);
      else if (t.dataset.pick) patch({ model_path: t.dataset.pick }).then(() => $('h-line').focus({ preventScroll: true }));
      else if (t.dataset.model !== STATE.config.model_path) patch({ model_path: t.dataset.model });
    });
    $$('#bar nav a').forEach(a => a.addEventListener('click', () => { if (route.page === 'home') lastHome = a; }));
    $('go-home').addEventListener('click', () => go(''));
    window.addEventListener('hashchange', navigate);
    document.addEventListener('mouseover', tipFrom);
    document.addEventListener('focusin', tipFrom);
    document.addEventListener('keydown', e => {
      if ($('confirm').open) return;
      const typing = /^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement.tagName) && document.activeElement.type !== 'radio';
      if (e.key === 'Escape') {
        if (renaming) { renaming = null; renderKeys(); }
        else if ($('find').value) { $('find').value = ''; showSection(); $('find').focus(); }
        else if (typing && document.activeElement !== $('find')) document.activeElement.blur();
        else if (route.page !== 'home') go('');
      } else if (e.key === '/' && !typing && !e.ctrlKey && !e.metaKey && !e.altKey) { e.preventDefault(); if (route.page !== 'settings') go('settings/main'); setTimeout(() => $('find').focus(), 60); }
    });
    $('find').addEventListener('input', () => { $('body').scrollTop = 0; showSection(); });

    // Model page
    $('btn-model-browse').addEventListener('click', DO['browse-model']);
    $('btn-rescan').addEventListener('click', rescan); $('btn-folder-rescan').addEventListener('click', rescan);
    $('model-list').addEventListener('change', async e => {
      const k = e.target.dataset.companion;
      if (!k) return;
      if (e.target.value !== '__browse__') return patch({ [k]: e.target.value });
      const old = STATE.config[k] || '', c = COMPANIONS.find(x => x[0] === k);
      if (!await browse(k, c[3])) e.target.value = old;
    });
    $('setup-list').addEventListener('click', async e => {
      const l = e.target.closest('[data-setup]'), d = e.target.closest('[data-setup-del]');
      if (l) {
        const r = await post('/api/profiles/load', { name: l.dataset.setup });
        if (r.models) MODELS = r.models;
        if (r.ok && r.state) { STATE = r.state; render(); toast('Loaded ' + l.dataset.setup); } else toast(r.error || 'That setup could not be loaded.', true);
      } else if (d && await ask('Delete “' + d.dataset.setupDel + '”?', 'The model files stay where they are. Only the saved settings are removed.', 'Delete setup')) {
        const r = await post('/api/profiles/delete', { name: d.dataset.setupDel });
        if (r.ok) { await reload(); toast('Deleted ' + d.dataset.setupDel); $('title').focus(); } else toast(r.error || 'That setup could not be deleted.', true);
      }
    });
    $('setup-form').addEventListener('submit', async e => {
      e.preventDefault();
      const name = $('setup-name').value.trim();
      if (!name) { toast('Give the setup a name first.', true); return $('setup-name').focus(); }
      const r = await post('/api/profiles/save', { name });
      if (r.ok) { await reload(); toast('Saved ' + name); } else toast(r.error || 'The setup could not be saved.', true);
    });

    // Activity
    const plotAt = e => e.target.closest && e.target.closest('.plot');
    const clearHover = () => { if (hover) { const x = $('hw-' + hover.id); if (x) x.querySelector('.x').style.display = 'none'; hover = null; renderHardware(); } };
    $('hw-rows').addEventListener('pointermove', e => { const p = plotAt(e); if (!p) return clearHover(); if (hover && hover.id !== p.dataset.plot) clearHover(); const b = p.getBoundingClientRect(); hover = { id: p.dataset.plot, x: clamp((e.clientX - b.left) / b.width, 0, 1) }; showMoment(); });
    $('hw-rows').addEventListener('pointerleave', clearHover);
    $('log-pre').addEventListener('scroll', () => { const p = $('log-pre'); if (follow && p.scrollTop < logTop - 8 && p.scrollTop + p.clientHeight < p.scrollHeight - 8) setFollow(false); logTop = p.scrollTop; });
    $('btn-log-copy').addEventListener('click', () => { copy($('log-pre').textContent); toast('Copied the log'); });
    $('btn-log-clear').addEventListener('click', async () => { await post('/api/logs/clear'); $('log-pre').textContent = ''; logTop = 0; setText($('log-count'), 'Empty'); });

    // App settings
    const saveSetting = async p => { const r = await post('/api/settings', p); if (r.settings) SETTINGS = r.settings; if (r.state) { STATE = r.state; render(); } renderSettingsPages(); };
    document.addEventListener('change', async e => {
      const { name, value } = e.target, on = value === '1';
      if (name === 'look') applyLook(value, true);
      else if (name === 'follow') setFollow(on);
      else if (name === 'show_keys') { showKeys = on; renderKeys(); }
      else if (name === 'require_auth') takeKeys(await post('/api/api-keys/settings', { require_auth: on }));
      else if (['auto_check_updates', 'enable_hot_reload', 'use_memd'].includes(name)) saveSetting({ [name]: on });
    });
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { if (SETTINGS && SETTINGS.theme === 'auto') applyLook('auto'); });
    $('memd-socket').addEventListener('change', e => saveSetting({ memd_socket: e.target.value.trim() }));
    $('upd-repo').addEventListener('change', e => saveSetting({ update_repo: e.target.value.trim() }));
    const setDirs = async (dirs, msg) => { await saveSetting({ scan_dirs: dirs }); MODELS = await api('/api/models'); render(); toast(msg); };
    $('folder-list').addEventListener('click', e => { const b = e.target.closest('[data-folder-del]'); if (b) setDirs(SETTINGS.scan_dirs.filter((_, i) => i !== Number(b.dataset.folderDel)), 'Folder removed from the list'); });
    $('btn-folder-browse').addEventListener('click', async () => { const d = await post('/api/dialog/folder', { title: 'Add a model folder' }); if (d.ok && d.path) $('folder-new').value = d.path; });
    $('folder-form').addEventListener('submit', async e => { e.preventDefault(); const v = $('folder-new').value.trim(); if (!v) return $('folder-new').focus(); await setDirs([...(SETTINGS.scan_dirs || []), v], 'Folder added'); $('folder-new').value = ''; });

    $('ak-generate').addEventListener('click', newKey);
    $('ak-form').addEventListener('submit', async e => {
      e.preventDefault();
      const name = $('ak-name').value.trim(), r = await post('/api/api-keys/add', { name, key: $('ak-key').value.trim() });
      if (!r.ok) { toast(r.error || 'The key could not be added.', true); return (name ? $('ak-key') : $('ak-name')).focus(); }
      takeKeys(r);
      if (r.entry) await copyKey(r.entry.id, true);
      $('ak-name').value = ''; await newKey(); $('ak-name').focus();
      toast('Added ' + name + ' and copied its key');
    });
    $('ak-list').addEventListener('submit', async e => {
      e.preventDefault();
      const r = await post('/api/api-keys/update', { id: e.target.dataset.akForm, name: $('ak-rename').value.trim() });
      if (!r.ok) { toast(r.error || 'The key could not be renamed.', true); return $('ak-rename').focus(); }
      const id = renaming; renaming = null; takeKeys(r);
      const back = $('ak-list').querySelector('[data-ak="rename"][data-id="' + CSS.escape(id) + '"]'); if (back) back.focus();
    });
    $('ak-list').addEventListener('click', async e => {
      const b = e.target.closest('[data-ak]');
      if (!b) return;
      const id = b.dataset.id, k = KEYS.keys.find(x => x.id === id), what = b.dataset.ak;
      if (!k) return;
      if (what === 'copy') copyKey(id);
      else if (what === 'rename') { renaming = id; renderKeys(); $('ak-rename').focus(); $('ak-rename').select(); }
      else if (what === 'toggle') { const r = await post('/api/api-keys/update', { id, enabled: !k.enabled }); if (!r.ok) return toast(r.error || 'The key could not be changed.', true); takeKeys(r); const x = $('ak-list').querySelector('[data-ak="toggle"][data-id="' + CSS.escape(id) + '"]'); if (x) x.focus(); }
      else if (await ask('Delete the key for ' + k.name + '?', 'Anything using this key loses access right away. This can’t be undone.', 'Delete key')) {
        const r = await post('/api/api-keys/delete', { id });
        if (!r.ok) return toast(r.error || 'The key could not be deleted.', true);
        takeKeys(r); $('title').focus(); toast('Deleted the key for ' + k.name);
      }
    });

    $('btn-upd-check').addEventListener('click', async () => { setText($('upd-status'), 'Checking for a new version.'); await post('/api/update/check'); pollUpdate(); });
    $('btn-upd-apply').addEventListener('click', async () => { const r = await post('/api/update/apply'); if (!r.ok) toast(r.error || 'The update could not start.', true); pollUpdate(); });
    $('btn-upd-rollback').addEventListener('click', async () => {
      if (!await ask('Go back to the previous version?', 'Valinor closes and reopens with the version you had before.', 'Go back')) return;
      const r = await post('/api/update/rollback'); toast(r.ok ? 'Going back and restarting' : (r.error || 'That did not work.'), !r.ok);
    });
    $('btn-rocm-get').addEventListener('click', rocmGet); $('btn-rocm-check').addEventListener('click', rocmCheck); $('btn-rocm-guide').addEventListener('click', rocmGuide);
    $('btn-rocm-browse').addEventListener('click', async () => { const d = await post('/api/dialog/folder', { title: 'Select AMD ROCm folder' }); if (d.ok && d.path) $('rocm-dir').value = d.path; });
    $('rocm-form').addEventListener('submit', e => { e.preventDefault(); rocmSet($('rocm-dir').value.trim()); });
  }

  /* ================================================================ start */
  async function boot() {
    buildSettings(); bind(); setRadio('follow', 1);
    try { runningName = sessionStorage.getItem('valinor-running') || ''; } catch (_) {}
    [STATE, MODELS, SETTINGS, TELE] = await Promise.all([api('/api/state'), api('/api/models'), api('/api/settings'), api('/api/telemetry')]);
    modelsRev = TELE.models_revision;
    let saved = SETTINGS.theme;
    if (!['day', 'night', 'auto'].includes(saved)) { try { saved = localStorage.getItem('valinor-theme'); } catch (_) {} }
    applyLook(saved);
    await pollLogs();
    render(); navigate();
    pollTelemetry();
    setInterval(pollTelemetry, 1000);
    setInterval(pollLogs, 800);
    (async function loop() { const busy = await pollUpdate(); setTimeout(loop, busy ? 1000 : 3000); })();
  }
  boot().catch(e => console.error('Boot failed:', e));
})();
