/* Valinor Launcher: "Recorder" UI.
 * Left: one searchable sheet with every launch setting. Right: speed, requests and hardware on one shared 90 s time axis. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const num = v => (typeof v === 'number' && isFinite(v)) ? v : 0;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const base = p => String(p || '').split(/[\\/]/).pop();
  const gib = (mib, d = 1) => (num(mib) / 1024).toFixed(d);
  const int = n => Math.round(num(n)).toLocaleString('en-US');
  const DEF = '__model_default__';

  const fmtBytes = b => {
    if (!b || b <= 0) return '0 B';
    const u = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
    let i = 0, v = b;
    while (v >= 1024 && i < 4) { v /= 1024; i++; }
    return (v >= 100 ? v.toFixed(0) : v.toFixed(1)) + ' ' + u[i];
  };
  const fmtRate = bps => { const m = num(bps) / 1e6; return m >= 1000 ? (m / 1000).toFixed(2) + ' GB/s' : (m < 10 ? m.toFixed(1) : m.toFixed(0)) + ' MB/s'; };
  const fmtTok = n => n >= 1048576 && n % 1048576 === 0 ? n / 1048576 + 'M' : n >= 1024 ? +(n / 1024).toFixed(n % 1024 ? 1 : 0) + 'K' : String(n);
  const fmtMib = n => !n ? 'Off' : n >= 1024 ? +(n / 1024).toFixed(1) + ' GiB' : n + ' MiB';
  const fmtTps = v => v >= 1000 ? int(v) : v.toFixed(1);
  /* Long names keep their tail (the quant), and lose the middle. */
  const mid = s => '<span class="mid" data-full="' + esc(s) + '">' + esc(s) + '</span>';
  const pen = document.createElement('canvas').getContext('2d');
  function fitMids(root) {
    root.querySelectorAll('.mid').forEach(el => {
      const w = el.clientWidth, s = el.dataset.full; if (!w || el._w === w) return;
      el._w = w;
      const cs = getComputedStyle(el); pen.font = cs.fontWeight + ' ' + cs.fontSize + ' ' + cs.fontFamily;
      const wide = t => pen.measureText(t).width > w - 1;
      let t = s;
      if (wide(s)) {
        const dash = s.lastIndexOf('-'), tail = clamp(s.length - (dash > 0 ? dash : s.length - 9), 6, 14);
        let n = s.length - tail - 1; while (n > 3 && wide(s.slice(0, n) + '…' + s.slice(-tail))) n--;
        t = s.slice(0, n) + '…' + s.slice(-tail);
      }
      el.textContent = t;
    });
  }

  const setText = (el, t) => { if (el && el.textContent !== t) el.textContent = t; };
  const setHtml = (el, h) => { if (el && el._h !== h) { el._h = h; el.innerHTML = h; return true; } return false; };

  let STATE = null, SETTINGS = null, UPDATE = null, TEL = null;
  let MODELS = { models: [], drafters: [], mmprojs: [], vocabs: [] };
  let KEYS = { keys: [] };
  let transition = '', updLater = false, editingKey = null;
  let runningName = '', lastLog = '', scanning = false;
  let lastModelsRev = -1, lastVramRev = -1;

  async function api(url, method = 'GET', body = null) {
    const o = { method, headers: {} };
    if (body !== null) { o.headers['Content-Type'] = 'application/json'; o.body = JSON.stringify(body); }
    return (await fetch(url, o)).json();
  }

  /* ---------------------------------------------------------------- Small UI helpers */
  let toastT = 0;
  function toast(msg, bad) {
    const t = $('toast');
    t.textContent = msg; t.className = 'toast on' + (bad ? ' bad' : '');
    clearTimeout(toastT); toastT = setTimeout(() => { t.className = 'toast'; }, 3600);
  }
  const copy = text => { if (navigator.clipboard) navigator.clipboard.writeText(text).catch(() => {}); };

  /* One dialog for every confirmation and the profile name. Resolves to null when cancelled. */
  function ask({ title, msg = '', ok = 'OK', danger = false, input = null }) {
    return new Promise(done => {
      const d = $('dlg'), i = $('dlg-i');
      $('dlg-t').textContent = title; $('dlg-m').textContent = msg; $('dlg-m').hidden = !msg;
      $('dlg-ok').textContent = ok; $('dlg-ok').className = 'btn ' + (danger ? 'danger' : 'solid');
      i.hidden = input === null; i.value = input || ''; i.setAttribute('aria-label', title);
      d.returnValue = '';
      d.addEventListener('close', () => done(d.returnValue === 'ok' ? (input === null ? true : i.value.trim()) : null), { once: true });
      d.showModal();
      if (input !== null) { i.focus(); i.select(); } else (danger ? $('dlg-no') : $('dlg-ok')).focus();
    });
  }

  /* Popover list: files, profiles, presets. Built once per opening, so polling never touches it. */
  const Menu = {
    anchor: null,
    open(anchor, { items, actions = [], onPick, width = 0, label = '' }) {
      if (this.anchor === anchor) return this.close(true);
      this.close();
      const m = $('menu');
      this.anchor = anchor;
      anchor.setAttribute('aria-expanded', 'true');
      m.innerHTML = (items.length > 12 ? '<div class="menu-find"><input type="text" placeholder="Filter" aria-label="Filter"></div>' : '') +
        '<div class="menu-list" role="listbox" aria-label="' + esc(label) + '">' + items.map((it, i) =>
          '<button type="button" role="option" data-i="' + i + '" aria-selected="' + !!it.on + '"' + (it.tip ? ' title="' + esc(it.tip) + '"' : '') + '><span class="mi-t">' + (it.mid ? mid(it.title) : esc(it.title)) + '</span>' + (it.meta ? '<span class="mi-m">' + esc(it.meta) + '</span>' : '') + '</button>').join('') +
        (items.length ? '' : '<p class="empty">Nothing found.</p>') + '</div>' +
        (actions.length ? '<div class="menu-acts">' + actions.map((a, i) => '<button type="button" data-a="' + i + '"' + (a.off ? ' disabled' : '') + (a.danger ? ' class="danger-t"' : '') + '>' + esc(a.label) + '</button>').join('') + '</div>' : '');
      m.hidden = false;
      const r = anchor.getBoundingClientRect(), w = clamp(Math.max(r.width, width), 120, innerWidth - 16);
      m.style.width = w + 'px';
      const below = innerHeight - r.bottom - 12, above = r.top - 12;
      m.style.maxHeight = Math.min(460, Math.max(below, above)) + 'px';
      const h = m.offsetHeight;
      m.style.left = clamp(r.left, 8, innerWidth - w - 8) + 'px';
      m.style.top = (h <= below || below >= above ? r.bottom + 3 : r.top - h - 3) + 'px';
      m.onclick = e => {
        const o = e.target.closest('[data-i]'), a = e.target.closest('[data-a]');
        if (o) { this.close(true); onPick(items[+o.dataset.i]); }
        else if (a) { this.close(true); actions[+a.dataset.a].fn(); }
      };
      const f = m.querySelector('.menu-find input');
      if (f) f.oninput = () => m.querySelectorAll('[data-i]').forEach(b => { b.hidden = !b.textContent.toLowerCase().includes(f.value.toLowerCase()); });
      const cur = m.querySelector('[aria-selected="true"]') || m.querySelector('button');
      fitMids(m);
      if (cur) { cur.scrollIntoView({ block: 'nearest' }); }
      (f || cur || m).focus();
    },
    close(refocus) {
      if (!this.anchor) return;
      const a = this.anchor;
      this.anchor = null; $('menu').hidden = true; $('menu').innerHTML = '';
      a.setAttribute('aria-expanded', 'false');
      if (refocus && a.isConnected) a.focus();
    },
    key(e) {
      const m = $('menu');
      if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); return this.close(true); }
      if (e.key === 'Tab') return this.close(true);
      const bs = [...m.querySelectorAll('button')].filter(b => !b.hidden && !b.disabled), i = bs.indexOf(document.activeElement);
      const go = { ArrowDown: i + 1, ArrowUp: i < 0 ? bs.length - 1 : i - 1, Home: 0, End: bs.length - 1 }[e.key];
      if (go !== undefined && !(document.activeElement.tagName === 'INPUT' && (e.key === 'Home' || e.key === 'End'))) { e.preventDefault(); const b = bs[(go + bs.length) % bs.length]; if (b) b.focus(); }
    }
  };

  /* ---------------------------------------------------------------- Number parsing (same rules as the shipping UI) */
  function parseCtx(raw, fb) {
    const m = /^(\d+(?:\.\d+)?)(k|ki|kib|m|mi|mib)?$/.exec(String(raw ?? '').trim().toLowerCase().replace(/[,_\s]+/g, ''));
    if (!m || !(Number(m[1]) > 0)) return fb;
    const u = m[2] || '', x = u[0] === 'm' ? 1048576 : u[0] === 'k' ? 1024 : 1;
    return clamp(Math.round(Number(m[1]) * x), 512, 2097152);
  }
  function parseMib(raw, fb) {
    const s = String(raw ?? '').trim().toLowerCase().replace(/[,_\s]+/g, '');
    if (s === 'off' || s === 'none') return 0;
    const m = /^(\d+(?:\.\d+)?)(g|gb|gib|m|mb|mib)?$/.exec(s);
    if (!m) return fb;
    return clamp(Math.round(Number(m[1]) * ((m[2] || '')[0] === 'g' ? 1024 : 1)), 0, 1048576);
  }

  /* ---------------------------------------------------------------- Settings: one table drives the whole sheet.
     k key, l label, f short flag, t control, o options, d name used in state.diff, tip tooltip key (defaults to k),
     n numeric value, rc:false skips the plan recompute. */
  const AOO = [['auto', 'Auto'], ['on', 'On'], ['off', 'Off']], A10 = [['auto', 'Auto'], ['1', 'On'], ['0', 'Off']], A01 = [['auto', 'Auto'], ['0', 'On'], ['1', 'Off']];
  const samp = (k, l, d, ph, a) => ({ k: 'samp_' + k, l, d, t: 'num', str: true, ph, a, rc: false });
  const caps = () => (STATE && STATE.model_caps) || {};
  const isNative = () => STATE && STATE.effective_engine === 'valinor-native';
  const SECTIONS = [
    { id: 'files', t: 'Model and files', open: true },
    { id: 'memory', t: 'Context and memory', open: true, sum: c => fmtTok(c.n_ctx) + ' context, ' + q(c.kv_type_k) + ' / ' + q(c.kv_type_v) + ' cache', f: [
      { k: 'n_ctx', l: 'Context', f: '-c', t: 'combo', d: 'Context (-c)', parse: parseCtx, show: fmtTok, o: [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576] },
      { k: 'kv_type_k', l: 'KV cache keys', f: '-ctk', t: 'sel', d: 'KV Cache K', o: [['auto', 'Auto'], ['f16', 'f16, full'], ['q8_0', 'q8, recommended'], ['q6_0', 'q6, Native engine only'], ['q4_0', 'q4, compact']] },
      { k: 'kv_type_v', l: 'KV cache values', f: '-ctv', t: 'sel', d: 'KV Cache V', o: [['auto', 'Auto'], ['f16', 'f16, full'], ['q8_0', 'q8, high'], ['q6_0', 'q6, Native engine only'], ['q4_0', 'q4, recommended']] },
      { k: 'cache_ram', l: 'Prompt cache in RAM', t: 'combo', d: 'Cache RAM', parse: parseMib, show: fmtMib, o: [0, 1024, 2048, 4096, 8192, 16384, 32768] },
      { k: 'cache_disk_mib', l: 'KV disk cache', tip: 'cache_disk', t: 'combo', d: 'KV Disk Cache', parse: parseMib, show: fmtMib, o: [0, 4096, 8192, 16384, 32768, 65536], dim: () => !isNative(), dimNote: 'Native only' },
      { k: 'kv_host_sparse', l: 'Sparse KV in RAM', t: 'seg', d: 'Host Sparse KV', o: AOO },
      { k: 'ple_ram', l: 'PLE table', t: 'seg', n: true, d: 'PLE in RAM', o: [[0, 'Auto'], [1, 'RAM'], [2, 'Disk']], when: () => STATE.plan_has_ple }
    ] },
    { id: 'engine', t: 'Engine and GPUs', open: true, sum: c => (isNative() ? 'Native' : 'Classic') + ', Autopilot ' + (c.autopilot ? 'on' : 'off'), f: [
      { k: 'autopilot', l: 'Autopilot', t: 'tog', d: 'Autopilot' },
      { k: 'engine_mode', l: 'Engine', t: 'seg', d: 'Inference Engine', o: [['classic', 'Classic'], ['native', 'Native']], setting: true },
      { k: 'topology', l: 'GPUs', t: 'sel', n: true, d: 'Topology', o: [[0, 'Auto'], [1, 'Single GPU'], [2, 'Dual GPU, TP=2'], [3, 'Same GPU twice, test']] },
      { k: 'draft_nmax', l: 'Draft length', t: 'sel', d: 'Draft n_max', o: [['Auto', 'Auto'], ['7', '7 tokens'], ['6', '6 tokens'], ['5', '5 tokens'], ['4', '4 tokens'], ['2', '2 tokens'], ['0', '0, drafting paused']] }
    ] },
    { id: 'thinking', t: 'Thinking', open: true, hot: true, when: () => caps().probed && (caps().supports_thinking || caps().supports_reasoning_effort), sum: c => c.reasoning === 'auto' ? 'Model default' : 'Thinking ' + c.reasoning, f: [
      { k: 'reasoning', l: 'Thinking', t: 'seg', d: 'Thinking', rc: false, o: AOO, when: () => caps().supports_thinking },
      { k: 'reasoning_effort', l: 'Effort', t: 'sel', d: 'Reasoning Level', rc: false, o: [], when: () => caps().supports_reasoning_effort },
      { k: 'reasoning_budget', l: 'Token budget', t: 'sel', n: true, d: 'Thinking Budget', rc: false, o: [[-1, 'No limit'], [0, '0, end at once'], [1024, '1,024 tokens'], [4096, '4,096 tokens'], [8192, '8,192 tokens'], [16384, '16,384 tokens']], when: () => caps().supports_thinking },
      { k: 'reasoning_preserve', l: 'Keep past thinking', t: 'seg', d: 'Preserve Thinking', rc: false, o: AOO, when: () => caps().supports_reasoning_preserve }
    ] },
    { id: 'server', t: 'Address and access', sum: c => c.host + ':' + c.port + ', ' + keySummary(), f: [
      { k: 'host', l: 'Host', t: 'text', d: 'Host', rc: false, ph: '127.0.0.1', mono: true, empty: '' },
      { k: 'port', l: 'Port', t: 'num', d: 'Port', rc: false, ph: '18480', fix: v => clamp(Math.round(Number(v)) || 18480, 1, 65535) }
    ] },
    { id: 'sampling', t: 'Sampling', hot: true, two: true, sum: c => { const s = SAMP.filter(f => String(c[f.k]).trim() !== '').map(f => f.l.toLowerCase() + ' ' + c[f.k]); return s.length ? s.join(', ') : 'Model defaults'; }, f: [
      samp('temp', 'Temperature', 'Temperature', '0.70', { step: .05, min: 0, max: 5 }), samp('top_p', 'Top-P', 'Top-P', '0.90', { step: .01, min: 0, max: 1 }),
      samp('top_k', 'Top-K', 'Top-K', '40', { step: 1, min: 0 }), samp('min_p', 'Min-P', 'Min-P', '0.05', { step: .01, min: 0, max: 1 }),
      samp('repeat_penalty', 'Repeat penalty', 'Repeat Penalty', '1.00', { step: .05, min: .01, max: 5 }), samp('repeat_last_n', 'Repeat window', 'Repeat Last N', '64', { step: 1, min: -1 }),
      samp('presence_penalty', 'Presence', 'Presence Penalty', '0.00', { step: .05, min: -2, max: 2 }), samp('frequency_penalty', 'Frequency', 'Frequency Penalty', '0.00', { step: .05, min: -2, max: 2 }),
      samp('dry_multiplier', 'DRY', 'DRY Multiplier', '0.00', { step: .05, min: 0, max: 5 }), samp('xtc_probability', 'XTC', 'XTC Probability', '0.00', { step: .05, min: 0, max: 1 }),
      samp('typical_p', 'Typical-P', 'Typical-P', '1.00', { step: .05, min: 0, max: 1 }), samp('seed', 'Seed', 'Seed', '-1', { step: 1, min: -1 })
    ] },
    { id: 'compute', t: 'Compute', sum: c => 'batch ' + c.n_batch + ' / ' + c.n_ubatch + ', ' + c.n_gpu_layers + ' GPU layers', f: [
      { k: 'n_batch', l: 'Batch', f: '-b', t: 'sel', n: true, d: 'Batch (-b)', o: [1024, 2048, 4096, 8192, 16384, 32768] },
      { k: 'n_ubatch', l: 'Micro-batch', f: '-ub', t: 'sel', n: true, d: 'UBatch (-ub)', o: [512, 1024, 2048, 4096, 8192, 16384] },
      { k: 'n_gpu_layers', l: 'GPU layers', f: '-ngl', t: 'num', d: 'GPU Layers', a: { min: 0, max: 999 }, fix: v => clamp(Math.round(Number(v)) || 0, 0, 999) },
      { k: 'flash_attn', l: 'Flash attention', f: '-fa', t: 'seg', d: 'Flash Attention', o: AOO },
      { k: 'parallel', l: 'Parallel slots', f: '-np', t: 'seg', n: true, d: 'Parallel Slots', o: [[0, 'Auto'], [1, '1'], [2, '2'], [4, '4'], [8, '8']] },
      { k: 'threads', l: 'CPU threads, 0 = auto', t: 'num', d: 'CPU Threads', rc: false, a: { min: 0, max: 256 }, fix: v => clamp(Math.round(Number(v)) || 0, 0, 256) },
      { k: 'decode_deadline_ms', l: 'Decode deadline', t: 'sel', n: true, d: 'Decode Deadline', rc: false, o: [[-1, 'Auto'], [0, 'Off'], [100, '100 ms'], [200, '200 ms'], [500, '500 ms']] },
      { k: 'mlock', l: 'Lock model in RAM', t: 'tog', d: 'mlock', rc: false },
      { k: 'no_mmap', l: 'Disable memory mapping', t: 'tog', d: 'no-mmap', rc: false }
    ] },
    { id: 'experts', t: 'VRAM and experts', auto: true, f: [
      { k: 'ubatch_fit_nkv', l: 'Dynamic micro-batch', t: 'seg', d: 'Dynamic UBatch', o: AOO },
      { k: 'spec_prefill_evict', l: 'Evict drafter in prefill', t: 'sel', n: true, d: 'Spec Prefill Evict', o: [[-1, 'Auto'], [0, 'Off'], [8192, 'from 8,192 tokens'], [16384, 'from 16,384 tokens'], [32768, 'from 32,768 tokens']] },
      { k: 'spec_skip_taps', l: 'Skip prefill taps', t: 'seg', d: 'Skip Prefill Taps', o: AOO },
      { k: 'mmproj_lazy_gpu', l: 'Lazy vision on GPU', t: 'seg', d: 'Lazy Vision GPU', o: AOO },
      { k: 'moe_cache', l: 'MoE expert cache', t: 'seg', d: 'MoE Cache Mode', o: AOO },
      { k: 'moe_tail_skip', l: 'MoE tail skip', t: 'sel', n: true, d: 'MoE Tail Skip', o: [[-1, 'Auto'], [0, 'Off, exact'], [5, 'Rank 5'], [6, 'Rank 6'], [7, 'Rank 7']] },
      { k: 'cpu_moe', l: 'MoE experts on CPU', t: 'seg', d: 'CPU MoE', o: AOO }
    ] },
    { id: 'looping', t: 'Looping and idle unload', sum: c => (c.loop_count || c.loop_adapter_path ? 'Loop count ' + (c.loop_count || 'auto') : 'No looping') + ', ' + (c.idle_unload_sec ? 'unload after ' + c.idle_unload_sec + ' s' : 'never unload'), f: [
      { k: 'loop_adapter_path', l: 'Loop adapter', t: 'text', d: 'Loop Adapter', rc: false, ph: 'Path to a .gguf', mono: true },
      { k: 'loop_count', l: 'Loop count, 0 = auto', t: 'num', d: 'Loop Count', rc: false, a: { min: 0, max: 16 }, fix: v => clamp(Math.round(Number(v)) || 0, 0, 16) },
      { k: 'loop_start', l: 'First layer, -1 = auto', t: 'num', d: 'Loop Start', rc: false, a: { min: -1, max: 256 }, fix: v => v === '' ? -1 : clamp(Math.round(Number(v)), -1, 256) },
      { k: 'loop_end', l: 'Last layer, -1 = auto', t: 'num', d: 'Loop End', rc: false, a: { min: -1, max: 256 }, fix: v => v === '' ? -1 : clamp(Math.round(Number(v)), -1, 256) },
      { k: 'loop_kv_mode', l: 'Loop KV', t: 'seg', d: 'Loop KV Mode', rc: false, o: [['auto', 'Auto'], ['shared', 'Shared'], ['per_iter', 'Per pass']] },
      { k: 'idle_unload_sec', l: 'Unload when idle, sec', t: 'num', d: 'Idle Unload TTL', rc: false, a: { min: 0, max: 86400 }, fix: v => clamp(Math.round(Number(v)) || 0, 0, 86400) }
    ] },
    { id: 'kernels', t: 'Kernel switches', hot: true, auto: true, f: [
      { k: 'env_disable_graphs', l: 'HIP graphs', t: 'seg', d: 'HIP Graphs', rc: false, o: A01 },
      { k: 'env_disable_fusion', l: 'Kernel fusion', t: 'seg', d: 'Kernel Fusion', rc: false, o: A01 },
      { k: 'env_dense_f16', l: 'Dense FP16 WMMA', t: 'seg', d: 'Dense FP16 WMMA', rc: false, o: A10 },
      { k: 'env_wres_fuse', l: 'WRES fusion', t: 'seg', d: 'WRES Fusion', rc: false, o: A10 },
      { k: 'env_moe_shadow_patch', l: 'MoE shadow patch', t: 'seg', d: 'MoE Shadow Patch', rc: false, o: A10 }
    ] },
    { id: 'command', t: 'Command line', sum: c => c.extra_args ? c.extra_args : 'No extra arguments', f: [
      { k: 'extra_args', l: 'Extra arguments', t: 'text', d: 'Extra Args', rc: false, ph: '--metrics --slots', mono: true, wide: true }
    ] }
  ];
  const FIELDS = SECTIONS.flatMap(s => s.f || []);
  const SAMP = FIELDS.filter(f => f.str);
  const BY_KEY = Object.fromEntries(FIELDS.map(f => [f.k, f]));
  const FILES = [
    { k: 'model_path', l: 'Model', f: '-m', d: 'Model', list: 'models', filter: 'gguf', title: 'Select model' },
    { k: 'draft_path', l: 'Drafter', f: '-md', d: 'Drafter', list: 'drafters', filter: 'gguf', title: 'Select draft model' },
    { k: 'vocab_path', l: 'Draft vocab', d: 'Draft Vocab', list: 'vocabs', filter: 'bin', title: 'Select draft vocabulary' },
    { k: 'mmproj_path', l: 'Vision', d: 'Vision (mmproj)', list: 'mmprojs', filter: 'gguf', title: 'Select vision projector (mmproj)' }
  ];
  const q = t => String(t || 'auto').replace('_0', '');
  const opt = o => Array.isArray(o) ? o : [o, int(o)];
  function keySummary() {
    const a = (STATE && STATE.api_keys) || {};
    return a.auth_active ? a.active_count + (a.active_count === 1 ? ' key' : ' keys') + ' required' : 'no key needed';
  }

  /* ---------------------------------------------------------------- Build the sheet (once) */
  let openMap = {};
  try { openMap = JSON.parse(localStorage.getItem('recorder-open') || '{}'); } catch (_) {}
  let bareMap = {}; // before a model is chosen only the file rows start open

  function control(f) {
    const id = 'f-' + f.k, a = Object.entries(f.a || {}).map(([k, v]) => ' ' + k + '="' + v + '"').join('');
    switch (f.t) {
      case 'seg': return '<div class="seg" role="radiogroup" aria-labelledby="l-' + f.k + '" id="' + id + '">' + f.o.map(opt).map(([v, t]) =>
        '<label><input type="radio" name="' + f.k + '" value="' + esc(v) + '"><span>' + esc(t) + '</span></label>').join('') + '</div>';
      case 'sel': return '<select id="' + id + '">' + f.o.map(opt).map(([v, t]) => '<option value="' + esc(v) + '">' + esc(t) + '</option>').join('') + '</select>';
      case 'tog': return '<label class="tog"><input type="checkbox" id="' + id + '" aria-labelledby="l-' + f.k + '"><i></i></label>';
      case 'combo': return '<div class="combo"><input type="text" id="' + id + '" inputmode="numeric" autocomplete="off" spellcheck="false"><span class="unit" id="u-' + f.k + '"></span>' +
        '<button type="button" data-presets="' + f.k + '" aria-label="Presets for ' + esc(f.l) + '" aria-haspopup="listbox"><svg viewBox="0 0 10 6" aria-hidden="true"><path d="M1 1 L5 5 L9 1"/></svg></button></div>';
      case 'num': return '<input type="number" id="' + id + '"' + a + (f.ph ? ' placeholder="' + esc(f.ph) + '"' : '') + '>';
      default: return '<input type="text" id="' + id + '" autocomplete="off" spellcheck="false"' + (f.mono ? ' class="mono"' : '') + ' placeholder="' + esc(f.ph || '') + '">';
    }
  }
  function buildSheet() {
    const T = window.VALINOR_TOOLTIPS || {};
    const find = (f, s) => esc([f.l, f.f, f.d, f.k, s.t, (T[f.tip || f.k] || {}).title].join(' ').toLowerCase());
    $('sheet').innerHTML = SECTIONS.map(s =>
      '<section class="sec" id="s-' + s.id + '"><h2><button type="button" class="sec-h" data-sec="' + s.id + '" aria-expanded="false" aria-controls="b-' + s.id + '">' +
      '<svg viewBox="0 0 6 10" aria-hidden="true"><path d="M1 1 L5 5 L1 9"/></svg><span class="sec-t">' + esc(s.t) + '</span><span class="sec-s"></span><span class="sec-p" hidden></span></button></h2>' +
      '<div class="sec-b' + (s.two ? ' two' : '') + '" id="b-' + s.id + '">' +
      (s.id === 'files' ? FILES.map(f =>
        '<div class="row file' + (f.k === 'model_path' ? ' main' : '') + '" data-k="' + f.k + '" data-tip="' + f.k + '" data-find="' + find(f, s) + ' gguf file"><span class="row-l" id="l-' + f.k + '">' + f.l + (f.f ? ' <code>' + f.f + '</code>' : '') + '</span>' +
        '<button type="button" class="pick" id="f-' + f.k + '" data-file="' + f.k + '" aria-haspopup="listbox" aria-expanded="false" aria-labelledby="l-' + f.k + ' f-' + f.k + '"><span class="pick-v"></span><span class="pick-m"></span></button></div>').join('') : '') +
      (s.f || []).map(f => '<div class="row' + (f.wide ? ' wide' : '') + '" data-k="' + f.k + '" data-tip="' + (f.tip || f.k) + '" data-find="' + find(f, s) + '">' +
        (f.t === 'seg' || f.t === 'tog' ? '<span class="row-l" id="l-' + f.k + '">' : '<label class="row-l" id="l-' + f.k + '" for="f-' + f.k + '">') + '<span>' + esc(f.l) + '</span>' + (f.f ? ' <code>' + f.f + '</code>' : '') + '<em class="row-n"></em>' + (f.t === 'seg' || f.t === 'tog' ? '</span>' : '</label>') +
        '<div class="row-c">' + control(f) + '</div></div>').join('') +
      (s.id === 'server' ? '<div class="row" data-tip="api_keys_require" data-find="api keys auth access"><span class="row-l">API keys</span><div class="row-c"><button type="button" class="btn sm" id="btn-goto-keys"></button></div></div>' : '') +
      (s.id === 'sampling' ? '<div class="sec-foot"><span>Blank uses the model default. Clients can still override each request.</span><button type="button" class="btn sm" id="btn-samp-reset">Clear all</button></div>' : '') +
      (s.id === 'command' ? '<div class="cli" data-find="command cli launch flags copy"><pre id="cli" tabindex="0" aria-label="Launch command"></pre><button type="button" class="btn sm" id="btn-cli-copy">Copy command</button></div>' : '') +
      '</div></section>').join('');
  }

  const hasModel = () => !!(STATE && STATE.config && STATE.config.model_path);
  const isOpen = s => $('find').value.trim() ? true : hasModel() ? (openMap[s.id] ?? !!s.open) : (bareMap[s.id] ?? s.id === 'files');
  function layoutSheet() {
    if (!STATE) return;
    const words = $('find').value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const changedOnly = words.length === 1 && words[0] === 'changed';
    let any = false;
    for (const s of SECTIONS) {
      const el = $('s-' + s.id), avail = !s.when || s.when();
      let hits = 0;
      el.querySelectorAll('.sec-b > *').forEach(r => {
        const f = r.dataset.k && BY_KEY[r.dataset.k];
        let show = !(f && f.when && !f.when());
        if (show && words.length) show = changedOnly ? r.classList.contains('pending') : words.every(w => (r.dataset.find || '').includes(w));
        r.classList.toggle('off', !show);
        if (show) hits++;
      });
      el.hidden = !avail || (words.length > 0 && !hits);
      if (!el.hidden) any = true;
      const open = isOpen(s);
      el.classList.toggle('open', open);
      el.querySelector('.sec-h').setAttribute('aria-expanded', String(open));
    }
    $('btn-find-clear').hidden = !words.length;
    $('sheet').classList.toggle('none', !any);
    if ($('s-command').classList.contains('open')) refreshCli();
    fitMids($('sheet'));
  }

  /* Write state into controls. Never touches the control that has focus. */
  function syncSheet() {
    const c = STATE.config, diff = STATE.diff || {}, changed = new Set([...(diff.hot_fields || []), ...(diff.cold_fields || [])]);
    const elig = STATE.native_eligibility || {}, act = document.activeElement;
    for (const f of FIELDS) {
      const el = $('f-' + f.k), row = el.closest('.row');
      let v = f.setting ? (elig.eligible && STATE.engine_mode === 'native' ? 'native' : 'classic') : c[f.k];
      row.classList.toggle('pending', changed.has(f.d));
      if (f.dim) { const dim = f.dim(); row.classList.toggle('dim', dim); setText(row.querySelector('.row-n'), dim ? f.dimNote : ''); }
      if (f.k === 'reasoning_effort') {
        const lv = (caps().reasoning_effort_levels || []).length ? caps().reasoning_effort_levels : ['low', 'medium', 'high'];
        if (act !== el) setHtml(el, '<option value="default">Model default</option>' + lv.map(l => '<option value="' + esc(l) + '">' + esc(l[0].toUpperCase() + l.slice(1)) + '</option>').join(''));
      }
      if (f.t === 'seg') { el.querySelectorAll('input').forEach(i => { const on = i.value === String(v); if (i.checked !== on) i.checked = on; }); }
      else if (f.t === 'tog') el.checked = !!v;
      else if (act !== el) {
        v = String(v ?? f.empty ?? '');
        if (f.t === 'sel') {
          if (![...el.options].some(o => o.value === v)) el.add(new Option(v, v));
          if (f.k.startsWith('kv_type')) { const o = [...el.options].find(o => o.value === 'q6_0'); if (o) o.disabled = !isNative(); }
        }
        if (el.value !== v) el.value = v;
      }
      if (f.t === 'combo') setText($('u-' + f.k), f.show(num(c[f.k])));
    }
    const nat = $('f-engine_mode').querySelector('[value="native"]');
    nat.disabled = !elig.eligible;
    setText($('f-engine_mode').closest('.row').querySelector('.row-n'), elig.eligible || !hasModel() ? '' : 'locked');
    FILES.forEach(f => syncFile(f, changed.has(f.d)));
    setText($('btn-goto-keys'), keySummary().replace(/^./, x => x.toUpperCase()));

    for (const s of SECTIONS) {
      const el = $('s-' + s.id), n = el.querySelectorAll('.row.pending').length, p = el.querySelector('.sec-p');
      p.hidden = !n; setText(p, n + ' changed');
      let t = '';
      if (s.id === 'files') t = scanning ? 'Scanning folders' : ((MODELS.models || []).length + (MODELS.drafters || []).length + (MODELS.mmprojs || []).length) + ' files found';
      else if (s.auto) { const on = s.f.filter(f => !['auto', '-1'].includes(String(c[f.k]))).length; t = on ? on + ' set by hand' : 'All automatic'; }
      else if (s.sum) t = s.sum(c);
      setText(el.querySelector('.sec-s'), t);
      el.classList.toggle('keep-sum', s.id === 'files');
    }
    renderPending();
    layoutSheet();
    renderHelp();
  }

  function fileInfo(f) {
    const cur = (STATE.config[f.k] || ''), cp = caps();
    const list = (MODELS[f.list] || []).filter(x => f.k === 'model_path' || x.compatible !== false);
    let def = null;
    if (f.k === 'draft_path' && cp.has_builtin_drafter) def = { label: cp.builtin_drafter_label || 'Built-in drafter', meta: 'Built into the model' };
    if (f.k === 'vocab_path' && STATE.default_vocab_path) def = { label: base(STATE.default_vocab_path), meta: 'Found automatically', tip: STATE.default_vocab_path };
    if (f.k === 'mmproj_path' && cp.has_builtin_vision) def = { label: cp.builtin_vision_label || 'Built-in vision', meta: 'Built into the model' };
    return { cur, list, def, hit: list.find(x => x.path === cur) };
  }
  const fileMeta = x => [x.caps && x.caps.family_label, fmtBytes(x.total_bytes), x.shard_count > 1 ? x.shard_count + ' parts' : ''].filter(Boolean).join(', ');
  function syncFile(f, pending) {
    const b = $('f-' + f.k), { cur, list, def, hit } = fileInfo(f), main = f.k === 'model_path';
    let html, meta = '', tip = cur, none = false;
    if (cur === DEF) { html = '<span class="cut">' + esc(def ? def.label : 'Model default') + '</span>'; meta = 'Model default'; tip = (def && def.tip) || 'Built into the model'; }
    else if (hit) { html = mid(hit.display_name); meta = main ? fileMeta(hit) : fmtBytes(hit.total_bytes); }
    else if (cur) { html = mid(base(cur)); meta = main ? 'Picked by hand' : ''; }
    else { none = true; html = '<span class="cut">' + (main ? 'Choose a model' : !hasModel() ? 'Choose a model first' : list.length || def ? 'None' : 'None found for this model') + '</span>'; }
    setHtml(b.querySelector('.pick-v'), html); setText(b.querySelector('.pick-m'), meta);
    b.title = tip; b.disabled = !main && !hasModel(); b.classList.toggle('none', none);
    b.closest('.row').classList.toggle('pending', pending);
  }
  function openFiles(f, anchor) {
    const { cur, list, def } = fileInfo(f), items = [];
    if (def) items.push({ v: DEF, title: def.label, meta: 'Model default. ' + def.meta, on: cur === DEF });
    if (f.k !== 'model_path') items.push({ v: '', title: 'None', meta: { draft_path: 'No speculative drafting', vocab_path: 'Drafter uses its full vocabulary', mmproj_path: 'Text only' }[f.k], on: !cur });
    list.forEach(x => items.push({ v: x.path, title: x.display_name, meta: fileMeta(x) + (x.folder ? ', in ' + x.folder : ''), on: x.path === cur, mid: true, tip: x.path }));
    if (cur && cur !== DEF && !list.some(x => x.path === cur)) items.push({ v: cur, title: base(cur), meta: cur, on: true, mid: true });
    Menu.open(anchor, {
      items, label: f.l, width: 460, onPick: it => { if (it.v !== cur) patch({ [f.k]: it.v }); },
      actions: [{ label: 'Browse for a file', fn: () => browseFile(f) }, { label: 'Rescan folders', fn: rescan }, ...(cur && f.k === 'model_path' ? [{ label: 'Clear the model', fn: () => patch({ [f.k]: '' }) }] : [])]
    });
  }
  async function browseFile(f) {
    const r = await api('/api/dialog/file', 'POST', { title: f.title, filter: f.filter });
    if (r.ok && r.path) await patch({ [f.k]: r.path });
    else if (!r.has_gui) toast('No file dialog on this machine. Add the folder in App settings instead.', true);
  }
  async function rescan() {
    scanning = true; if (STATE) syncSheet();
    try { const r = await api('/api/models/rescan', 'POST'); if (r.models) MODELS = r.models; toast('Rescanned model folders'); } finally { scanning = false; }
    renderAll();
  }

  async function patch(p, o = {}) {
    try {
      const r = await api('/api/config', 'POST', { patch: p, recompute: o.rc !== false, overwrite_safe: !!o.safe });
      if (r.models) MODELS = r.models;
      if (r.state) { STATE = r.state; renderAll(); }
    } catch (_) { toast('That change could not be saved', true); }
  }
  async function setEngine(v) {
    const r = await api('/api/settings', 'POST', { engine_mode: v });
    if (r.settings) SETTINGS = r.settings;
    if (r.state) STATE = r.state;
    renderAll(); renderSettings();
  }

  /* ---------------------------------------------------------------- Pinned under the sheet: VRAM, pending edits, help */
  let vramT = 0, vramTries = 0;
  function renderFit() {
    const e = STATE && STATE.vram_estimate, box = $('fit'), word = $('fit-word');
    if (!e || !e.available) {
      box.className = 'fit'; setText($('fit-num'), 'No model chosen'); word.hidden = true;
      setHtml($('fit-bar'), ''); setText($('fit-sub'), 'Shown as soon as a model is chosen'); return;
    }
    const f = fitOf(e), ws = Math.max(1, num(e.world_size)), parts = [['Weights', e.weights_mib], ['KV', e.kv_mib, e.kv_host_sparse ? ' in RAM' : ''], ['Scratch', e.scratch_mib]];
    if (e.dynamic_mib > 0) parts.push([caps().expert_count > 0 ? 'Experts' : 'Draft', e.dynamic_mib]);
    if (e.has_mmproj) parts.push(['Vision', e.vision_mib]);
    box.className = 'fit ' + f.cls + (e.pending ? ' busy' : '');
    setText($('fit-num'), gib(e.total_vram_mib) + (e.budget_vram_mib ? ' of ' + gib(e.budget_vram_mib) : '') + ' GiB' + (ws > 1 ? ' on each GPU' : ''));
    word.hidden = false; setText(word, e.pending ? 'Updating' : f.word);
    const scale = Math.max(num(e.budget_vram_mib), num(e.total_vram_mib), 1);
    setHtml($('fit-bar'), parts.map((p, i) => '<i class="p' + i + '" style="width:' + (num(p[1]) / scale * 100).toFixed(2) + '%"></i>').join(''));
    const extra = e.host_stream_ffn_layers > 0 ? '<span>' + e.host_stream_ffn_layers + ' layers streamed from RAM</span>' : e.host_embed ? '<span>Embeddings in RAM</span>' : '';
    setHtml($('fit-sub'), parts.map((p, i) => '<span><i class="p' + i + '"></i>' + p[0] + ' ' + gib(p[1]) + (p[2] || '') + '</span>').join('') + extra);
    box.dataset.note = (!f.ok && e.summary ? e.summary + ' ' : '') + (e.gpu_total_mib ? 'Each card has ' + gib(e.gpu_total_mib, 0) + ' GiB; ' + gib(e.budget_vram_mib) + ' GiB is usable. ' : '') + (e.source === 'native-dry-run' ? 'Source: Native dry run.' : 'Source: hardware plan.');
    if (e.pending) {
      if (!vramT && vramTries < 25) vramT = setTimeout(async () => {
        vramT = 0; vramTries++;
        try { const v = await api('/api/vram-estimate'); if (STATE) STATE.vram_estimate = v; if (typeof v.revision === 'number') lastVramRev = v.revision; renderFit(); renderStage(); } catch (_) {}
      }, 150);
    } else vramTries = 0;
  }
  function fitOf(e) {
    const pct = e.budget_vram_mib ? e.total_vram_mib / e.budget_vram_mib * 100 : 0;
    if (e.fits === false || pct > 100) return { cls: 'over', word: 'Too big' + (pct > 100 ? ' by ' + gib(e.total_vram_mib - e.budget_vram_mib) : ''), ok: false };
    if (pct > (caps().expert_count > 0 ? 98 : 92)) return { cls: 'tight', word: 'Tight', ok: true };
    if (e.host_stream_ffn_layers > 0 || e.host_embed) return { cls: '', word: 'Fits, partly in RAM', ok: true };
    return { cls: '', word: 'Fits', ok: true };
  }

  function renderPending() {
    const d = STATE.diff || {}, hot = d.hot_fields || [], cold = d.cold_fields || [], all = [...cold, ...hot];
    const show = STATE.server_running && all.length > 0 && !transition;
    $('pending').hidden = !show;
    if (!show) return;
    const live = d.can_hot_reload, b = $('btn-apply');
    setText($('pending-h'), all.length + (all.length === 1 ? ' change' : ' changes') + (live ? ' ready to apply live' : d.requires_restart ? (all.length === 1 ? ' needs' : ' need') + ' a restart' : ' waiting, hot reload is off'));
    setText($('pending-f'), all.join(', '));
    setText(b, live ? 'Hot reload' : 'Apply and restart');
    b.dataset.mode = live ? 'hot' : 'restart';
  }

  let helpKey = '';
  function renderHelp(key) {
    if (key !== undefined) helpKey = key;
    const d = (window.VALINOR_TOOLTIPS || {})[helpKey];
    const plan = STATE && hasModel() && rocmOk() ? String(STATE.plan_summary || '').replace(/^(Safe |Generic )?Plan: /, '').replace(/ [—–] /g, '. ').split(' | ').join(', ') : '';
    if (!d) { setHtml($('help-in'), (plan ? '<h3>Launch plan</h3><p>' + esc(plan) + '</p>' : '') + '<p>Point at a setting, or tab to it, to see what it does.</p>'); return; }
    let extra = helpKey === 'autopilot' && plan ? '<p><b>Plan now:</b> ' + esc(plan) + '</p>' : '';
    const elig = (STATE && STATE.native_eligibility) || {};
    if (helpKey === 'engine_mode' && elig.lock_reason) extra = '<p><b>Locked now:</b> ' + esc(elig.lock_reason) + '</p>';
    if (helpKey === 'vram_estimate' && $('fit').dataset.note) extra = '<p>' + esc($('fit').dataset.note) + '</p>';
    if (setHtml($('help-in'), '<h3>' + esc(d.title) + (d.hot ? '<span>applies live</span>' : '') + '</h3>' + extra + '<p>' + esc(d.eli5) + '</p><p><b>Good for:</b> ' + esc(d.good) + '</p>')) $('help').scrollTop = 0;
  }

  /* ---------------------------------------------------------------- Header and stage */
  const isReady = p => p === 'Ready (Idle)' || p === 'Ready' || p === 'Prefilling' || p === 'Decoding';
  const rocmOk = () => !!(STATE && STATE.rocm && STATE.rocm.available);
  function phaseNow() {
    if (!STATE) return 'Connecting';
    if (!rocmOk()) return 'Missing';
    if (transition === 'stopping') return 'Stopping';
    if (transition === 'restarting' || transition === 'starting' && !isReady(STATE.phase)) return 'Loading';
    return STATE.phase || 'Stopped';
  }
  const PH = { Missing: ['ROCm missing', 'bad'], Stopping: ['Stopping', 'busy'], Loading: ['Loading model', 'busy'], 'Loading Model...': ['Loading model', 'busy'], 'Ready (Idle)': ['Ready', 'ready'], Ready: ['Ready', 'ready'], Prefilling: ['Prefilling', 'pre'], Decoding: ['Decoding', 'dec'], Error: ['Error', 'bad'], Stopped: ['Stopped', 'off'], Connecting: ['Connecting', 'busy'] };
  const modelTitle = () => { const c = caps(); if (c.probed && c.model_name) return c.model_name; return base(STATE.config.model_path).replace(/\.gguf$/i, ''); };
  const fileTitle = () => { const h = (MODELS.models || []).find(m => m.path === STATE.config.model_path); return h ? h.display_name : base(STATE.config.model_path).replace(/\.gguf$/i, ''); };

  function renderHeader() {
    const ph = phaseNow(), [text, cls] = PH[ph] || [ph, 'off'], run = STATE.server_running, d = STATE.diff || {};
    setText($('status-text'), text); $('status-mark').className = 'mark ' + cls;
    if (run && !(d.cold_fields || []).includes('Model')) runningName = fileTitle();
    if (!run) runningName = '';
    setText($('status-model'), run ? runningName : !rocmOk() ? 'The server cannot start without it' : hasModel() ? fileTitle() : 'No model chosen');
    const nat = STATE.active_engine === 'valinor-native' && run;
    $('engine-badge').hidden = !nat; setText($('engine-badge'), 'Native engine, preview');
    const url = run && STATE.listening_url ? loopback(STATE.listening_url) : '';
    $('btn-addr').hidden = !url; setText($('btn-addr'), url.replace(/^https?:\/\//, ''));
    const b = $('btn-run'), stop = run || transition === 'stopping';
    setText($('run-txt'), transition === 'stopping' ? 'Stopping' : transition === 'starting' ? 'Starting' : transition === 'restarting' ? 'Restarting' : stop ? 'Stop server' : 'Start server');
    b.classList.toggle('solid', !stop); b.disabled = !!transition || (!run && (!rocmOk() || !hasModel()));
    b.title = !run && !rocmOk() ? 'Install ROCm first' : !run && !hasModel() ? 'Choose a model first' : '';
    $('run-ico').setAttribute('d', stop ? 'M2 2 H10 V10 H2 Z' : 'M2.5 1.2 L10.5 6 L2.5 10.8 Z');
    $('btn-chat').disabled = !(run && transition !== 'stopping' && (isReady(STATE.phase) || !!STATE.listening_url));
    setText($('profile-name'), STATE.active_profile || 'None'); $('btn-prof-save').disabled = !hasModel();
  }
  const loopback = u => String(u || '').replace(/^(https?:\/\/)(?:0\.0\.0\.0|\[::\]|::):/i, '$1127.0.0.1:');

  function stageKind() {
    const ph = phaseNow();
    if (ph === 'Missing') return 'rocm';
    if (STATE.phase === 'Error' && !transition) return 'error';
    if (!STATE.server_running && !transition && !hasModel()) return 'pick';
    if (ph === 'Loading' || ph === 'Loading Model...') return 'loading';
    if (STATE.server_running) return 'live';
    return transition === 'stopping' ? 'live' : 'stopped';
  }
  const facts = rows => '<dl class="facts">' + rows.filter(Boolean).map(r => '<dt>' + r[0] + '</dt><dd>' + r[1] + '</dd>').join('') + '</dl>';
  const go = (k, t) => '<button type="button" class="btn" data-goto="' + k + '">' + esc(t) + '</button>';
  let lastKind = '';
  function renderStage() {
    if (!STATE) return;
    const k = stageKind(), c = STATE.config, e = STATE.vram_estimate || {}, el = $('stage');
    const set = !$('view-settings').hidden;
    $('view-pick').hidden = set || k !== 'pick'; $('view-live').hidden = set || k === 'pick';
    $('app').dataset.stage = k;
    el.hidden = k === 'live' || k === 'pick';
    if (k !== lastKind) { lastKind = k; el.className = 'stage ' + k; renderLanes(); }
    if (k === 'pick') return renderPick();
    if (k === 'live' || (k === 'error' && !TEL)) return;
    let h = '';
    if (k === 'stopped') {
      const f = fitOf(e), over = e.available && !f.ok, info = kk => fileInfo(FILES.find(x => x.k === kk));
      const nameOf = i => i.cur === DEF ? (i.def ? i.def.label : 'Model default') : i.cur ? ((i.hit && i.hit.caps && i.hit.caps.family_label) || base(i.cur)) : 'None';
      const rs = (TEL && TEL.recent_requests) || [], avg = (key, ok) => { const a = rs.filter(ok); return a.length ? a.reduce((n, r) => n + r[key], 0) / a.length : 0; };
      const tg = avg('tg_tps', r => r.gen_tokens > 1 && r.tg_tps > 0), pp = avg('pp_tps', r => r.pp_tps > 0);
      h = '<h1>' + esc(modelTitle()) + (over ? ' does not fit in VRAM' : ' is ready to start') + '</h1>' +
        (over ? '<p class="lead">' + esc(e.summary || 'The plan needs more VRAM than your cards have.') + '</p><div class="inline">' + go('n_ctx', 'Lower the context, now ' + fmtTok(c.n_ctx)) + go('kv_type_k', 'Smaller KV cache, now ' + q(c.kv_type_k) + ' / ' + q(c.kv_type_v)) + go('model_path', 'Another model') + '</div>' : '') +
        '<div class="cols">' + facts([
          ['Drafter', esc(nameOf(info('draft_path')))],
          ['Vision', c.mmproj_path ? 'On' : 'Off'],
          ['Context', fmtTok(c.n_ctx) + ' tokens']]) + facts([
          ['GPUs', esc(String(STATE.plan_summary || '').split(' | ')[0].replace(/^(Safe|Generic) Plan: /, ''))],
          e.available && ['VRAM', gib(e.total_vram_mib) + ' of ' + gib(e.budget_vram_mib) + ' GiB' + (e.world_size > 1 ? ' on each GPU' : '')],
          tg ? ['Last speeds', fmtTps(tg) + ' t/s decode, ' + fmtTps(pp) + ' t/s prefill'] : ['Address', esc(c.host + ':' + c.port)]]) + '</div>';
    } else if (k === 'loading') {
      h = '<h1>Loading ' + esc(modelTitle()) + '</h1><div class="fills" id="fills"></div><p class="logline mono cut" id="stage-log"></p>';
    } else if (k === 'error') {
      const err = (TEL && TEL.last_error) || '', mem = /out ?of ?memory|alloc/i.test(err), port = /bind|address|listen|port/i.test(err);
      h = '<h1>' + (mem ? 'The server ran out of memory' : port ? 'The server could not open its port' : 'The server stopped with an error') + '</h1>' +
        (err ? '<p class="lead mono">' + esc(err) + '</p>' : '') +
        '<p>' + (mem ? 'Free some VRAM, then start it again:' : port ? 'Another program may be using port ' + c.port + '.' : 'The last log lines below usually say why.') + '</p>' +
        '<div class="inline">' + (mem ? go('n_ctx', 'Lower the context, now ' + fmtTok(c.n_ctx)) + go('kv_type_k', 'Smaller KV cache, now ' + q(c.kv_type_k) + ' / ' + q(c.kv_type_v)) + go('model_path', 'Another model') : port ? go('port', 'Change the port') : go('extra_args', 'Check the command line')) + '</div>';
    } else {
      const r = STATE.rocm || {}, rt = r.error_kind === 'runtime';
      h = '<h1>' + (rt ? 'A ROCm library is missing' : 'AMD ROCm is not installed') + '</h1><p class="lead">' + esc(r.error || 'AMD ROCm runtime not detected.') + '</p>' +
        '<div class="inline" id="rocm-acts"><button type="button" class="btn solid" data-act="rocm-auto">Download ROCm 10.2 for ' + esc(r.gpu_family || 'your GPU') + '</button><button type="button" class="btn" data-act="rocm-folder">Choose a folder</button><button type="button" class="btn" data-act="rocm-check">Check again</button><button type="button" class="btn" data-act="rocm-guide">Install guide</button></div>' +
        '<div class="dl" id="stage-dl" hidden><span class="bar"><i></i></span><span id="stage-dl-t"></span></div>';
    }
    if (setHtml(el, h) && k === 'rocm') renderRocmProgress();
    if (k === 'loading') renderFills();
  }
  function renderFills() {
    const box = $('fills'), e = (STATE && STATE.vram_estimate) || {}, hw = TEL && TEL.hw;
    if (!box || !hw) return;
    const gs = gpusOf(hw).slice(0, Math.max(1, num(e.world_size))), want = num(e.total_vram_mib);
    const rows = gs.map((g, i) => ['GPU ' + i + ' memory', g.vram_used_mib, want || g.vram_total_mib]);
    setHtml(box, rows.map((r, i) => '<div class="fill"><span>' + r[0] + '</span><span class="bar"><i id="fill-' + i + '"></i></span><b id="fillv-' + i + '"></b></div>').join('') + '<div class="fill"><span>Read from disk</span><b id="fill-disk"></b></div>');
    rows.forEach((r, i) => { $('fill-' + i).style.width = clamp(r[1] / r[2] * 100, 0, 100) + '%'; setText($('fillv-' + i), gib(r[1]) + ' of about ' + gib(r[2]) + ' GiB'); });
    setText($('fill-disk'), hw.has_disk ? fmtRate(hw.disk_read_bps) : 'unknown');
    setText($('stage-log'), lastLog);
  }

  /* First run: the model list takes the whole right side */
  function renderPick() {
    const ms = MODELS.models || [], vram = TEL && TEL.hw ? gpusOf(TEL.hw).reduce((n, g) => n + g.vram_total_mib, 0) * 1048576 : 0;
    setText($('pick-title'), ms.length ? 'Choose a model to run' : scanning ? 'Looking for models' : 'No models found yet');
    setText($('pick-sub'), ms.length ? (vram ? 'The line on each bar marks the ' + Math.round(vram / 1073741824) + ' GiB of VRAM on your GPUs. Bigger models keep the rest in system RAM and run slower.' : (STATE.hw_banner || '')) : 'Add the folder that holds your .gguf files, or pick one file.');
    const max = Math.max(vram * 1.05, ...ms.map(m => m.total_bytes), 1);
    setHtml($('pick-list'), ms.map(m => '<button type="button" class="pm" data-path="' + esc(m.path) + '" title="' + esc(m.path) + '"><span class="pm-n"><b>' + esc((m.caps && m.caps.model_name) || m.display_name) + '</b><span class="cut">' + esc(m.display_name) + (m.shard_count > 1 ? ', ' + m.shard_count + ' parts' : '') + '</span></span>' +
      '<span class="pm-s">' + fmtBytes(m.total_bytes) + '</span><span class="pm-b"><i style="width:' + (m.total_bytes / max * 100).toFixed(1) + '%"></i>' + (vram ? '<u style="left:' + (vram / max * 100).toFixed(1) + '%"></u>' : '') + '</span></button>').join(''));
  }

  /* ---------------------------------------------------------------- Recorder: every lane shares one 90 s axis */
  const WIN = 90, TICKS = 6;
  let own = [], live = [], done = [], recKeys = [], clockEnds = null, scrub = null, laneSig = '', scaleTg = 1, scalePp = 1;
  const gpusOf = hw => { const a = (hw && hw.gpus) || [], d = a.filter(g => g.is_discrete); return d.length ? d : a.filter(g => g.is_amd); };
  const nice = v => { if (!(v > 0)) return 1; const p = Math.pow(10, Math.floor(Math.log10(v))); return [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(m => m * p >= v) * p; };
  function parseClock(s, now) {
    const m = /^(\d+):(\d+):(\d+)$/.exec(s || ''); if (!m) return 0;
    const d = new Date(now); d.setHours(+m[1], +m[2], +m[3], 0);
    let t = d.getTime(); if (t > now + 432e5) t -= 864e5; else if (t < now - 432e5) t += 864e5;
    return t;
  }
  const recKey = r => [r.timestamp, r.prompt_tokens, r.gen_tokens, r.total_ms].join('|');
  function block(r, t0) { const pre = r.pp_tps > 0 ? r.prompt_tokens / r.pp_tps * 1000 : 0; return { t0, t1: t0 + Math.min(pre, r.total_ms), t2: t0 + r.total_ms, pp: r.pp_tps, tg: r.gen_tokens > 1 ? r.tg_tps : 0, acc: r.has_draft ? r.draft_acc_pct : null }; }

  function trackRequests(d, now) {
    const rec = d.recent_requests || [], keys = rec.map(recKey), act = d.server_running ? (d.active_requests || []) : [];
    if (clockEnds === null && (rec.length || act.length)) {
      /* A row's clock time is its start on some builds and its end on others: use the reading that overlaps less. */
      const over = ends => { let o = 0, next = act.length ? now - Math.max(...act.map(a => num(a.elapsed_ms))) : now + 1000; for (const r of rec.slice(0, 20)) { const t = parseClock(r.timestamp, now) - (ends ? r.total_ms : 0); o += Math.max(0, t + r.total_ms - next); next = t; } return o; };
      clockEnds = over(true) < over(false);
    }
    const fresh = recKeys.length ? Math.max(0, keys.indexOf(recKeys[0])) : rec.length;
    const n = recKeys.length && !keys.includes(recKeys[0]) ? Math.min(rec.length, 6) : fresh;
    const used = new Set();
    for (let i = n - 1; i >= 0; i--) {
      const r = rec[i], seen = live.find(b => !used.has(b.id) && b.total === r.prompt_tokens);
      if (seen) used.add(seen.id);
      done.push(block(r, seen ? seen.t0 : parseClock(r.timestamp, now) - (clockEnds ? r.total_ms : 0)));
    }
    recKeys = keys;
    done = done.filter(b => b.t2 > now - (WIN + 5) * 1000);
    live = act.map(a => {
      const t0 = now - num(a.elapsed_ms), total = a.prompt_total || a.prompt_tokens, dec = a.phase === 'decode', pre = a.pp_tps > 0 ? total / a.pp_tps * 1000 : 0;
      return { id: a.task_id, total, t0, t1: dec ? Math.min(now, t0 + pre) : now, t2: now, pp: a.pp_tps, tg: dec ? a.tg_tps : 0, acc: null, live: true };
    });
    const inf = d.inference || {};
    scaleTg = nice(Math.max(...rec.map(r => r.gen_tokens > 1 ? num(r.tg_tps) : 0), ...live.map(b => num(b.tg)), num(inf.current_tg_tps), 10));
    scalePp = nice(Math.max(...rec.map(r => num(r.pp_tps)), ...live.map(b => num(b.pp)), num(inf.current_pp_tps), 100));
  }

  function renderLanes() {
    const st = TEL, k = lastKind; if (!st) return;
    const gs = gpusOf(st.hw), inf = st.inference || {}, liveMode = k === 'live';
    const draft = liveMode && (inf.has_draft_stats || (STATE && STATE.config.draft_path)), moe = liveMode && (inf.has_moe_stats || caps().expert_count > 0);
    const sig = [liveMode, draft, moe, gs.map(g => g.name).join()].join('|');
    if (sig === laneSig) return;
    laneSig = sig;
    const plot = (id, cls = '') => '<div class="plot ' + cls + '" id="p-' + id + '"><svg viewBox="0 0 90 100" preserveAspectRatio="none" aria-hidden="true"></svg></div>';
    const lane = (id, cls, head, p) => '<div class="lane ' + cls + '" id="lane-' + id + '"><div class="lh">' + head + '</div>' + (p || plot(id)) + '</div>';
    const row = (id, name) => '<span class="ln">' + name + '</span><b class="lv" id="v-' + id + '"></b>';
    $('rec').innerHTML = '<div class="lanes" id="lanes">' +
      (liveMode ? lane('tg', 'speed big dec', '<span class="ln"><i class="key dec"></i>Decode<span class="ls" id="s-tg"></span></span><span class="top-of" id="m-tg"></span><span class="bigv"><b id="v-tg"></b><span>tokens/s</span></span>') +
        lane('pp', 'speed pre', '<span class="ln"><i class="key pre"></i>Prefill<span class="ls" id="s-pp"></span></span><span class="top-of" id="m-pp"></span><span class="bigv"><b id="v-pp"></b><span>tokens/s</span></span>') : '') +
      (draft ? lane('acc', 'thin', '<span class="ln">Draft accepted<span class="ls" id="s-acc"></span></span><b class="lv" id="v-acc"></b>') : '') +
      (moe ? lane('moe', 'thin', '<span class="ln">MoE cache hits</span><b class="lv" id="v-moe"></b>') : '') +
      gs.map((g, i) => lane('g' + i, 'gpu', '<span class="ln">GPU ' + i + '<span class="ls" title="' + esc(g.name) + '">' + esc(g.name.replace(/^AMD Radeon\s*(\(TM\))?\s*/i, '')) + '</span></span><b class="lv" id="v-g' + i + '"></b><span class="vr"><span class="vb"><i id="vb-' + i + '"></i></span><span id="vv-' + i + '"></span></span>')).join('') +
      lane('cpu', '', row('cpu', 'CPU')) + lane('ram', '', row('ram', 'System RAM')) +
      lane('eng', '', '<span class="ln"><span id="n-eng">Engine RAM</span><span class="ls" id="s-eng"></span></span><b class="lv" id="v-eng"></b>') +
      lane('dr', '', row('dr', 'Disk read<span class="ls" id="s-dr"></span>')) + lane('dw', '', row('dw', 'Disk write<span class="ls" id="s-dw"></span>'), '<div class="plot" id="p-dw"><svg viewBox="0 0 90 100" preserveAspectRatio="none" aria-hidden="true"></svg><span class="wear" id="wear" hidden></span></div>') +
      '<div class="hair" id="hair" hidden></div></div>' +
      '<div class="axis"><span class="axis-l">Last 90 seconds</span><div class="axis-t" id="axis">' + Array.from({ length: TICKS + 1 }, (_, i) => { const s = WIN - i * WIN / TICKS; return '<span style="left:' + (i / TICKS * 100) + '%">' + (s ? '-' + s + ' s' : 'now') + '</span>'; }).join('') + '<b id="axis-now" hidden></b></div></div>';
  }

  const X = (t, now) => WIN - (now - t) / 1000;
  const area = pts => pts.length < 2 ? '' : '<path class="a" d="M' + pts[0][0].toFixed(2) + ' 100 L' + pts.map(p => p[0].toFixed(2) + ' ' + p[1].toFixed(1)).join(' L') + ' L' + pts[pts.length - 1][0].toFixed(2) + ' 100 Z"/><path class="l" d="M' + pts.map(p => p[0].toFixed(2) + ' ' + p[1].toFixed(1)).join(' L') + '"/>';
  const line = pts => pts.length < 2 ? '' : '<path class="l2" d="M' + pts.map(p => p[0].toFixed(2) + ' ' + p[1].toFixed(1)).join(' L') + '"/>';
  const pts = (arr, max) => (arr || []).map((v, i) => [WIN - (arr.length - 1 - i), 98 - clamp(num(v) / max, 0, 1) * 94]);
  const ownPts = (key, max, now) => own.filter(s => s[key] != null).map(s => [X(s.t, now), 98 - clamp(s[key] / max, 0, 1) * 94]);
  const svg = (id, h) => { const p = $('p-' + id); if (p) p.firstElementChild.innerHTML = h; };
  function blocksSvg(now, sel, max) {
    return [...done, ...live].map(b => {
      const [a, z, v] = sel(b); if (!(v > 0) || z <= a) return '';
      const x0 = Math.max(0, X(a, now)), x1 = Math.max(x0 + .28, X(z, now)); if (X(z, now) < 0) return '';
      const y = 100 - clamp(v / max, 0, 1) * 92;
      return '<path class="a" d="M' + x0.toFixed(2) + ' 100V' + y.toFixed(1) + 'H' + x1.toFixed(2) + 'V100Z"/><path class="l" d="M' + x0.toFixed(2) + ' ' + y.toFixed(1) + 'H' + x1.toFixed(2) + '"/>';
    }).join('');
  }
  const SEL = { tg: b => [b.t1, b.t2, b.tg], pp: b => [b.t0, b.t1, b.pp], acc: b => [b.t1, b.t2, b.acc] };
  let drawNow = 0;
  function drawLanes(d, now) {
    const hw = d.hw || {}, h = hw.history || {}, inf = d.inference || {}, gs = gpusOf(hw);
    drawNow = now;
    svg('tg', blocksSvg(now, SEL.tg, scaleTg)); svg('pp', blocksSvg(now, SEL.pp, scalePp)); svg('acc', blocksSvg(now, SEL.acc, 100));
    const cap = (id, v) => setText($('m-' + id), v);
    cap('tg', int(scaleTg)); cap('pp', int(scalePp));
    svg('moe', area(ownPts('moe', 100, now)));
    gs.forEach((g, i) => svg('g' + i, i === 0 ? area(pts(h.gpu, 100)) + line(pts(h.vram, 100)) : area(ownPts('u' + i, 100, now)) + line(ownPts('v' + i, 100, now))));
    svg('cpu', area(pts(h.cpu, 100))); svg('ram', area(pts(h.ram, 100)));
    svg('eng', inf.arena_alloc_mib > 0 ? area(pts(h.arena, 100)) : area(ownPts('eng', 100, now)));
    const mr = nice(Math.max(100, ...(h.disk_r || []).map(num))), mw = nice(Math.max(100, ...(h.disk_w || []).map(num)));
    svg('dr', area(pts(h.disk_r, mr))); svg('dw', area(pts(h.disk_w, mw)));
    const mbs = v => v >= 1000 ? +(v / 1000).toFixed(1) + ' GB/s' : v + ' MB/s';
    setText($('s-dr'), '0–' + mbs(mr)); setText($('s-dw'), '0–' + mbs(mw));
    /* These lanes have no history in the API, so say why they start empty. */
    const late = own.length && now - own[0].t < 60000;
    ['moe', ...gs.map((_, i) => 'g' + i).slice(1), ...(inf.arena_alloc_mib > 0 ? [] : ['eng'])].forEach(id => { const p = $('p-' + id); if (!p) return; if (late) p.dataset.since = 'Recording started ' + new Date(own[0].t).toTimeString().slice(0, 8); else delete p.dataset.since; });
  }

  function readouts() {
    const d = TEL; if (!d || !$('lanes')) return;
    const hw = d.hw || {}, h = hw.history || {}, inf = d.inference || {}, gs = gpusOf(hw), run = d.server_running, s = scrub;
    const put = (id, v, dimmed) => { const e = $('v-' + id); if (e) { setText(e, v); e.classList.toggle('dim', !!dimmed); e.classList.toggle('no', v === '–'); } };
    const sub = (id, v) => setText($('s-' + id), v);
    const at = a => a && a.length > s ? num(a[a.length - 1 - s]) : null;
    const mine = key => { const t = drawNow - s * 1000, o = own.find(x => Math.abs(x.t - t) < 700); return o && o[key] != null ? o[key] : null; };
    const pc = v => v == null ? '–' : v.toFixed(0) + '%';
    if (s === null) {
      const lt = inf.is_live_tg, lp = inf.is_live_pp;
      put('tg', inf.current_tg_tps > 0 ? fmtTps(inf.current_tg_tps) : '–', !lt); sub('tg', lt ? int(inf.live_gen_tokens) + ' tokens so far' : inf.current_tg_tps > 0 ? 'last request' : 'nothing yet');
      put('pp', inf.current_pp_tps > 0 ? fmtTps(inf.current_pp_tps) : '–', !lp); sub('pp', lp ? Math.round(num(inf.live_prompt_progress) * 100) + '% read' + (inf.live_vision_images ? ', ' + inf.live_vision_images + (inf.live_vision_images === 1 ? ' image' : ' images') : '') : inf.current_pp_tps > 0 ? 'last request' : 'nothing yet');
      put('acc', inf.has_draft_stats ? clamp(num(inf.last_draft_acc_pct), 0, 100).toFixed(1) + '%' : '–'); sub('acc', inf.last_draft_mean_len > 0 ? inf.last_draft_mean_len.toFixed(1) + '/step' : '');
      put('moe', inf.has_moe_stats ? inf.moe_hit_pct.toFixed(1) + '%' : '–'); $('lane-moe') && ($('lane-moe').title = inf.has_moe_stats ? int(inf.moe_pool_used) + ' of ' + int(inf.moe_pool_cap) + ' cache slots in use' : '');
      put('cpu', pc(num(hw.cpu_pct))); put('ram', gib(hw.ram_used_mib) + ' of ' + gib(hw.ram_total_mib, 0) + ' GiB');
      gs.forEach((g, i) => { put('g' + i, pc(num(g.gpu_util_pct))); });
      const ar = run ? num(inf.arena_alloc_mib) : 0;
      setText($('n-eng'), ar ? 'Expert arena' : 'Engine RAM');
      put('eng', ar ? gib(ar) + ' GiB' : run ? gib(hw.engine_ram_mib) + ' GiB' : '0 GiB', !run); sub('eng', ar ? gib(inf.arena_used_mib) + ' used' : '');
      $('lane-eng').title = ar ? [gib(inf.arena_used_mib) + ' GiB used', inf.arena_pinned_mib > 0 ? gib(inf.arena_pinned_mib) + ' GiB pinned' : '', inf.arena_slots ? inf.arena_slots + ' slots' : ''].filter(Boolean).join(', ') : '';
      put('dr', hw.has_disk ? fmtRate(hw.disk_read_bps) : '–'); put('dw', hw.has_disk ? fmtRate(Math.max(num(hw.disk_write_bps), num(hw.disk_hot_write_bps))) : '–');
    } else {
      const t = drawNow - s * 1000, all = [...done, ...live], bl = sel => all.map(sel).filter(b => b[0] <= t + 500 && b[1] >= t - 500 && b[2] > 0).map(b => b[2]);
      const show = (id, sel, f) => { const v = bl(sel); put(id, v.length ? f(id === 'tg' ? v.reduce((a, b) => a + b, 0) : v[v.length - 1]) : '–', !v.length); sub(id, 'request average'); };
      show('tg', SEL.tg, fmtTps); show('pp', SEL.pp, fmtTps); show('acc', SEL.acc, v => v.toFixed(1) + '%'); sub('acc', '');
      const m = mine('moe'); put('moe', m == null ? '–' : m.toFixed(1) + '%');
      put('cpu', pc(at(h.cpu))); const rv = at(h.ram); put('ram', rv == null ? '–' : gib(rv / 100 * num(hw.ram_total_mib)) + ' of ' + gib(hw.ram_total_mib, 0) + ' GiB');
      gs.forEach((g, i) => put('g' + i, pc(i === 0 ? at(h.gpu) : mine('u' + i))));
      const ev = inf.arena_alloc_mib > 0 ? at(h.arena) : mine('eng'); put('eng', ev == null ? '–' : gib(ev / 100 * num(hw.ram_total_mib)) + ' GiB'); sub('eng', '');
      const r = at(h.disk_r), w = at(h.disk_w); put('dr', r == null ? '–' : fmtRate(r * 1e6)); put('dw', w == null ? '–' : fmtRate(w * 1e6));
    }
    gs.forEach((g, i) => { const p = s === null ? num(g.vram_pct) : i === 0 ? at(h.vram) : mine('v' + i), e = $('vb-' + i); if (!e) return; e.style.width = clamp(num(p), 0, 100) + '%'; setText($('vv-' + i), p == null ? '–' : (s === null ? gib(g.vram_used_mib) : gib(p / 100 * g.vram_total_mib)) + ' of ' + gib(g.vram_total_mib, 0) + ' GiB'); });
    const wr = hw.has_disk ? Math.max(num(hw.disk_write_bps), num(hw.disk_hot_write_bps)) : 0, wear = $('wear');
    if (wear) {
      wear.hidden = wr < 20e6;
      if (!wear.hidden) setText(wear, wr >= 50e6 ? 'Heavy writes' + (hw.disk_hot_write_dev ? ' on ' + hw.disk_hot_write_dev : '') + ' wear the SSD, often from swapping' : 'Writes are higher than usual');
    }
  }

  /* ---------------------------------------------------------------- Requests table: rows are added, not rebuilt, so scroll and selection survive */
  let rowKeys = [];
  const td = (v, c) => '<td' + (c ? ' class="' + c + '"' : '') + '>' + v + '</td>', nil = '<span class="nil">–</span>';
  const imgs = r => { const n = num(r.vision_images) || (r.has_vision ? 1 : 0); return n ? '<span class="img">' + n + (n === 1 ? ' image' : ' images') + '</span>' : ''; };
  let maxMs = 1;
  const split = (pre, dec) => { const t = pre + dec, w = Math.max(3, clamp(t / maxMs, 0, 1) * 100); return '<span class="split" aria-hidden="true"><i class="pre" style="width:' + (w * pre / (t || 1)).toFixed(1) + '%"></i><i class="dec" style="width:' + (w * dec / (t || 1)).toFixed(1) + '%"></i></span>'; };
  function doneRow(r) {
    const pre = r.pp_tps > 0 ? Math.min(r.prompt_tokens / r.pp_tps * 1000, r.total_ms) : 0;
    return td(esc(r.timestamp) + imgs(r)) + td(int(r.prompt_tokens)) + td(r.pp_tps > 0 ? fmtTps(r.pp_tps) : nil) + td(int(r.gen_tokens)) + td(r.gen_tokens > 1 && r.tg_tps > 0 ? fmtTps(r.tg_tps) : nil, 'strong') +
      td(r.has_draft ? clamp(num(r.draft_acc_pct), 0, 100).toFixed(0) + '%' + (r.draft_mean_len > 0 ? '<span class="sub"> ' + r.draft_mean_len.toFixed(1) + '/step</span>' : '') : nil) + td('<span class="tm">' + split(pre, Math.max(0, num(r.total_ms) - pre)) + (num(r.total_ms) / 1000).toFixed(1) + ' s</span>', 'c-time');
  }
  function liveRow(r) {
    const pre = r.phase !== 'decode', el = num(r.elapsed_ms), pm = pre ? el : Math.min(el, r.pp_tps > 0 ? (r.prompt_total || r.prompt_tokens) / r.pp_tps * 1000 : 0);
    return '<tr class="now">' + td('<i class="key ' + (pre ? 'pre' : 'dec') + '" title="' + (pre ? 'Prefilling' : 'Decoding') + '"></i>' + esc(r.timestamp || '') + imgs(r)) +
      td(pre && r.prompt_total > 0 ? Math.round(num(r.prompt_progress) * 100) + '% of ' + int(r.prompt_total) : int(r.prompt_total || r.prompt_tokens)) + td(r.pp_tps > 0 ? fmtTps(r.pp_tps) + (r.pp_tps_est ? '<span class="sub"> est.</span>' : '') : nil) +
      td(pre ? nil : int(r.gen_tokens)) + td(!pre && r.gen_tokens > 1 && r.tg_tps > 0 ? fmtTps(r.tg_tps) : nil, 'strong') + td(nil) + td('<span class="tm">' + split(pm, el - pm) + (el / 1000).toFixed(1) + ' s</span>', 'c-time') + '</tr>';
  }
  function renderRequests(d) {
    const act = d.server_running ? (d.active_requests || []) : [], rec = (d.recent_requests || []).slice(0, 80 - act.length), box = $('req-scroll'), tb = $('req-done');
    const top = box.scrollTop, before = $('req-live').offsetHeight + tb.offsetHeight;
    const sorted = rec.map(r => num(r.total_ms)).sort((a, b) => a - b), m = nice(sorted.length ? sorted[Math.floor(sorted.length * .9)] : 1000);
    const rebuild = m > maxMs * 1.6 || m < maxMs / 1.6; if (rebuild) maxMs = m;
    $('req-live').innerHTML = act.map(liveRow).join('');
    const keys = rec.map(recKey), k = rowKeys.length ? keys.indexOf(rowKeys[0]) : -1;
    if (k < 0 || rebuild) tb.innerHTML = rec.map(r => '<tr>' + doneRow(r) + '</tr>').join('');
    else {
      for (let i = k - 1; i >= 0; i--) tb.insertAdjacentHTML('afterbegin', '<tr>' + doneRow(rec[i]) + '</tr>');
      while (tb.rows.length > rec.length) tb.deleteRow(-1);
    }
    rowKeys = keys;
    if (top > 0) box.scrollTop = top + ($('req-live').offsetHeight + tb.offsetHeight - before) * (k < 0 ? 0 : 1);
    const none = !act.length && !rec.length;
    $('req-empty').hidden = !none; $('dock').classList.toggle('noreq', none);
    setText($('req-count'), none ? '' : (act.length ? act.length + ' active, ' : '') + rec.length + ' recent');
  }

  /* ---------------------------------------------------------------- Log */
  let logSeq = 0, logN = 0;
  async function pollLogs() {
    try {
      const r = await api('/api/logs?since=' + logSeq);
      if (!r.lines || !r.lines.length) return;
      const box = $('log'), fr = document.createDocumentFragment();
      for (const l of r.lines) { const p = document.createElement('div'); p.textContent = l.text; if (/\b(error|failed|fatal|out of memory|OutOfMemory|exited with code [1-9])/i.test(l.text)) p.className = 'err'; fr.append(p); }
      box.append(fr);
      while (box.childElementCount > 2000) box.firstElementChild.remove();
      logSeq = r.last_seq; logN = r.total_kept; lastLog = r.lines[r.lines.length - 1].text;
      setText($('log-count'), int(logN) + ' lines'); setText($('stage-log'), lastLog);
      if ($('log-follow').checked) box.scrollTop = box.scrollHeight;
    } catch (_) {}
  }

  /* ---------------------------------------------------------------- Polling */
  let misses = 0;
  async function pollTelemetry() {
    let d;
    try { d = await api('/api/telemetry'); misses = 0; $('notice-lost').hidden = true; } catch (_) { if (++misses >= 3) $('notice-lost').hidden = false; return; }
    if (!STATE) return;
    TEL = d;
    const was = STATE.server_running, now = Date.now();
    Object.assign(STATE, { server_running: d.server_running, phase: d.phase, listening_url: d.listening_url });
    if (d.active_engine) STATE.active_engine = d.active_engine;
    if (transition === 'starting' && d.server_running && isReady(d.phase)) transition = '';
    if (was !== d.server_running && !transition) refreshState();
    if (typeof d.models_revision === 'number' && d.models_revision !== lastModelsRev) { lastModelsRev = d.models_revision; api('/api/models').then(m => { MODELS = m; renderAll(); }).catch(() => {}); }
    if (!!d.models_scanning !== scanning) { scanning = !!d.models_scanning; syncSheet(); }
    if (d.vram_estimate && d.vram_estimate_revision !== lastVramRev) { lastVramRev = d.vram_estimate_revision; STATE.vram_estimate = d.vram_estimate; renderFit(); }
    const hw = d.hw || {}, s = { t: now, eng: d.server_running && hw.ram_total_mib ? num(hw.engine_ram_mib) / hw.ram_total_mib * 100 : 0, moe: d.inference && d.inference.has_moe_stats ? d.inference.moe_hit_pct : null };
    gpusOf(hw).forEach((g, i) => { s['u' + i] = num(g.gpu_util_pct); s['v' + i] = num(g.vram_pct); });
    own.push(s); own = own.filter(x => x.t > now - (WIN + 2) * 1000);
    trackRequests(d, now);
    renderHeader(); renderStage(); renderLanes(); drawLanes(d, now); readouts(); renderRequests(d);
    if (lastKind === 'loading') renderFills();
  }
  async function refreshState() { try { STATE = await api('/api/state'); renderAll(); } catch (_) {} }
  function renderAll() { if (!STATE) return; if (typeof STATE.vram_estimate_revision === 'number') lastVramRev = STATE.vram_estimate_revision; renderHeader(); renderFit(); syncSheet(); renderStage(); }
  async function refreshCli() { try { const r = await api('/api/cli'); setText($('cli'), r.cli || ''); } catch (_) {} }

  const pctOf = s => s.total_bytes > 0 ? clamp(s.downloaded_bytes / s.total_bytes * 100, 0, 100) : 0;
  const speed = s => s.message + (s.speed_bps > 0 ? ', ' + fmtBytes(s.speed_bps) + '/s' : '');
  function renderRocmProgress() {
    const r = (UPDATE && UPDATE.rocm_state) || {}, on = r.phase === 'downloading' || r.phase === 'applying';
    $('rocm-prog').hidden = !on && r.phase !== 'done' && r.phase !== 'error';
    setText($('rocm-msg'), r.message ? speed(r) : ''); $('rocm-bar').hidden = !on; $('rocm-bar').firstElementChild.style.width = pctOf(r) + '%';
    document.querySelectorAll('[data-act="rocm-auto"]').forEach(b => { b.disabled = on; });
    const dl = $('stage-dl');
    if (dl) { dl.hidden = !on && r.phase !== 'error'; dl.querySelector('i').style.width = pctOf(r) + '%'; setText($('stage-dl-t'), on ? speed(r) + ', ' + fmtBytes(r.downloaded_bytes) + ' of ' + fmtBytes(r.total_bytes) : r.message || ''); }
  }
  async function pollUpdate() {
    try { UPDATE = await api('/api/update'); } catch (_) { return; }
    const i = UPDATE.info || {}, s = UPDATE.state || {}, avail = !!(i.checked && i.update_available), busy = ['downloading', 'verifying', 'applying', 'restarting'].includes(s.phase);
    $('notice-update').hidden = !(busy || (avail && !updLater));
    setText($('notice-update-text'), busy ? speed(s) : 'Version ' + (i.remote_tag || i.remote_short_commit || '') + ' is available' + (i.asset_size ? ', ' + fmtBytes(i.asset_size) : '') + '. ' + (i.notes || ''));
    $('btn-notice-update').hidden = $('btn-notice-later').hidden = busy;
    for (const id of ['notice-update-bar', 'upd-bar']) { $(id).hidden = !busy; $(id).firstElementChild.style.width = pctOf(s) + '%'; }
    setText($('upd-cur'), (i.current_short_commit || 'unknown') + ', built ' + String(i.current_date || 'unknown').replace('T', ' ').replace(/:\d\dZ$/, ' UTC'));
    setText($('upd-status'), i.error ? i.error : busy ? speed(s) : avail ? (i.remote_tag || i.remote_short_commit) + ' is ready to download. ' + (i.notes || '') : i.checked ? 'Up to date' + (i.remote_tag ? ' (' + i.remote_tag + ')' : '') : 'Not checked yet');
    $('btn-upd-apply').disabled = !avail || busy; $('btn-upd-back').disabled = !i.can_rollback || busy;
    renderRocmProgress();
    if ((UPDATE.rocm_state || {}).phase === 'done' && STATE && !rocmOk()) { await refreshState(); SETTINGS = await api('/api/settings'); renderSettings(); toast('ROCm is installed'); }
  }

  /* ---------------------------------------------------------------- App settings */
  const LOOKS = [['recorder-paper', 'Paper', 'Light, blue and orange'], ['recorder-night', 'Night', 'Dark, brighter blue and orange'], ['recorder-auto', 'Match system', 'Follows Windows or your desktop']];
  const lookId = t => LOOKS.some(l => l[0] === t) ? t : 'recorder-paper';
  const mq = window.matchMedia ? matchMedia('(prefers-color-scheme: dark)') : { matches: false };
  function applyLook(t) {
    t = lookId(t);
    document.documentElement.dataset.look = t === 'recorder-night' || (t === 'recorder-auto' && mq.matches) ? 'night' : 'paper';
    try { localStorage.setItem('valinor-theme', t); } catch (_) {}
  }
  function keepFocus(box, fn) { const a = document.activeElement, k = box.contains(a) && a.dataset.fk; fn(); if (k) { const e = box.querySelector('[data-fk="' + CSS.escape(k) + '"]'); if (e) e.focus(); } }
  function renderSettings() {
    if (!SETTINGS) return;
    const s = SETTINGS, cur = lookId(s.theme), setV = (id, v) => { if (document.activeElement !== $(id)) $(id).value = v; };
    if (!$('looks').firstChild) $('looks').innerHTML = LOOKS.map(l => '<label class="look"><input type="radio" name="look" value="' + l[0] + '"><span class="sw ' + l[0] + '" aria-hidden="true"><i></i><i></i><i></i></span><b>' + l[1] + '</b><span>' + l[2] + '</span></label>').join('');
    $('looks').querySelectorAll('input').forEach(i => { i.checked = i.value === cur; });
    setHtml($('dirs'), (s.scan_dirs || []).map((d, i) => '<li><span class="mono cut" title="' + esc(d) + '">' + esc(d) + '</span><button type="button" class="link" data-rm="' + i + '" aria-label="Remove ' + esc(d) + '">Remove</button></li>').join('') || '<li class="mute">No folders yet. Add one below.</li>');
    setText($('dir-count'), (MODELS.models || []).length + ' models, ' + (MODELS.drafters || []).length + ' drafters, ' + (MODELS.mmprojs || []).length + ' vision projectors');
    setV('upd-repo', s.update_repo || ''); $('upd-auto').checked = !!s.auto_check_updates;
    setV('rocm-dir', s.rocm_dir || '');
    setText($('rocm-status'), s.rocm_available ? 'In use: ' + s.rocm_detected_dir : s.rocm_error || 'Not found.'); $('rocm-status').className = s.rocm_available ? '' : 'bad-t';
    $('set-hot').checked = !!s.enable_hot_reload; $('memd').hidden = !STATE || STATE.platform !== 'linux'; $('set-memd').checked = !!s.use_memd; setV('memd-sock', s.memd_socket || '');
    const el = s.native_eligibility || {};
    if (!$('set-eng').firstChild) $('set-eng').innerHTML = [['classic', 'Classic, llama.cpp'], ['native', 'Native, preview']].map(o => '<label><input type="radio" name="set-eng" value="' + o[0] + '"><span>' + o[1] + '</span></label>').join('');
    $('set-eng').querySelectorAll('input').forEach(i => { i.checked = i.value === (el.eligible && s.engine_mode === 'native' ? 'native' : 'classic'); if (i.value === 'native') i.disabled = !el.eligible; });
    setText($('set-eng-note'), el.eligible ? 'This model and GPU can use either engine.' : el.lock_reason || 'Only Classic works with this model and GPU.');
    setText($('set-dir'), 'Settings are stored in ' + (s.config_dir || ''));
  }
  function renderKeys() {
    const a = KEYS || {}, ks = a.keys || [], full = $('ak-show').checked;
    $('ak-require').checked = !!a.require_auth;
    setText($('ak-status'), a.auth_active ? 'On. ' + a.active_count + (a.active_count === 1 ? ' key works.' : ' keys work.') : a.require_auth ? 'On, but there is no active key, so the server is still open to anyone who can reach it.' : 'Off. Anyone who can reach the server can use it.');
    setText($('ak-count'), ks.length + (ks.length === 1 ? ' saved key' : ' saved keys'));
    keepFocus($('ak-list'), () => {
      $('ak-list').innerHTML = ks.map(k => { const id = esc(k.id); return '<div class="ak' + (k.enabled ? '' : ' offk') + '">' +
        (editingKey === k.id ? '<div class="ak-n edit"><input type="text" data-ren="' + id + '" maxlength="120" value="' + esc(k.name) + '" aria-label="Key name"><button type="button" class="btn sm" data-k="save" data-id="' + id + '">Save</button><button type="button" class="btn sm" data-k="cancel">Cancel</button></div>'
          : '<div class="ak-n"><b class="cut" title="' + esc(k.name) + '">' + esc(k.name) + '</b><span>Added ' + esc(k.created_at || 'earlier') + '</span></div>') +
        '<code>' + esc(full ? k.key : k.masked_key) + '</code>' +
        '<label class="tog" title="' + (k.enabled ? 'On' : 'Off') + '"><input type="checkbox" data-tog="' + id + '" data-fk="t' + id + '"' + (k.enabled ? ' checked' : '') + ' aria-label="' + esc(k.name) + ' enabled"><i></i></label>' +
        '<div class="ak-a"><button type="button" class="link" data-k="copy" data-id="' + id + '" data-fk="c' + id + '">Copy</button><button type="button" class="link" data-k="ren" data-id="' + id + '" data-fk="r' + id + '">Rename</button><button type="button" class="link bad-t" data-k="del" data-id="' + id + '" data-fk="d' + id + '">Delete</button></div></div>'; }).join('') || '<p class="mute">No keys yet. Add one for each person or app, so you can switch one off without touching the rest.</p>';
    });
  }
  const newKey = async () => { const r = await api('/api/api-keys/generate', 'POST'); if (r.ok) $('ak-key').value = r.key; };
  const tookKeys = r => { if (r.api_keys) KEYS = r.api_keys; if (r.state) { STATE = r.state; renderAll(); } renderKeys(); };
  async function openSettings(to) {
    Menu.close();
    [SETTINGS, KEYS] = await Promise.all([api('/api/settings'), api('/api/api-keys')]);
    if (!$('ak-key').value) await newKey();
    editingKey = null; renderSettings(); renderKeys(); pollUpdate();
    $('view-settings').hidden = false; $('btn-settings').setAttribute('aria-pressed', 'true'); renderStage();
    if (to) jump(to, true); else { $('set-body').scrollTop = 0; spy(); }
    $('set-title').focus({ preventScroll: true });
  }
  function closeSettings(focus) {
    if ($('view-settings').hidden) return;
    $('view-settings').hidden = true; $('btn-settings').setAttribute('aria-pressed', 'false'); editingKey = null; renderStage();
    if (focus !== false) $('btn-settings').focus();
  }
  const calm = () => window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  let spyHold = 0;
  function jump(to, now) { const b = $('set-body'), t = $('set-' + to); mark(to); spyHold = Date.now() + 700; b.scrollTo({ top: t.offsetTop - b.offsetTop, behavior: now || calm() ? 'auto' : 'smooth' }); }
  const mark = to => $('set-nav').querySelectorAll('button').forEach(b => { if (b.dataset.to === to) b.setAttribute('aria-current', 'true'); else b.removeAttribute('aria-current'); });
  function spy() { if (Date.now() < spyHold) return; const b = $('set-body'); let cur = 'look'; b.querySelectorAll('.set').forEach(s => { if (s.offsetTop - b.offsetTop <= b.scrollTop + 60) cur = s.id.slice(4); }); mark(cur); }

  /* Jump to one setting from anywhere */
  function gotoField(k) {
    closeSettings(false); $('find').value = '';
    const s = SECTIONS.find(x => (x.f || []).some(f => f.k === k)) || SECTIONS[0];
    (hasModel() ? openMap : bareMap)[s.id] = true; layoutSheet();
    const el = $('f-' + k), row = el.closest('.row'), focusEl = el.matches('.seg') ? el.querySelector('input:checked') || el.querySelector('input') : el;
    row.scrollIntoView({ block: 'center' }); focusEl.focus(); if (focusEl.select) focusEl.select();
    row.classList.remove('flash'); void row.offsetWidth; row.classList.add('flash');
  }

  /* ---------------------------------------------------------------- Actions */
  async function startStop() {
    if (transition) return;
    const stopping = STATE.server_running;
    transition = stopping ? 'stopping' : 'starting'; renderAll();
    try {
      const r = await api('/api/server/' + (stopping ? 'stop' : 'start'), 'POST');
      if (!r.ok) toast(r.error || (stopping ? 'The server did not stop' : 'The server did not start'), true);
    } catch (_) { toast('The launcher did not answer', true); }
    transition = ''; await refreshState(); pollTelemetry();
  }
  async function applyEdits() {
    const b = $('btn-apply'), hot = b.dataset.mode === 'hot'; b.disabled = true;
    try {
      if (hot) {
        const r = await api('/api/server/hot-reload', 'POST', { clear_kv: false, clear_prompt_cache: false });
        toast(r.ok ? 'Applied live in ' + num(r.elapsed_ms).toFixed(0) + ' ms' : r.error || 'Hot reload failed', !r.ok);
      } else {
        transition = 'restarting'; renderHeader(); renderStage(); renderPending();
        const r = await api('/api/server/restart', 'POST'); if (!r.ok) toast(r.error || 'Restart failed', true);
      }
    } catch (_) { toast('The launcher did not answer', true); }
    transition = ''; b.disabled = false;
    if ($('find').value.trim() === 'changed') $('find').value = '';
    await refreshState(); $('btn-run').focus({ preventScroll: true });
  }
  async function saveProfile(asNew) {
    let name = asNew ? '' : STATE.active_profile;
    if (!name) {
      name = await ask({ title: 'Save profile', msg: 'Saves the model, files and every setting on the left.', ok: 'Save', input: STATE.active_profile || (hasModel() ? modelTitle() : '') });
      if (name === null) return;
      if (!name) return toast('A profile needs a name', true);
    }
    const r = await api('/api/profiles/save', 'POST', { name });
    if (r.ok) { await refreshState(); toast('Saved profile ' + name); } else toast(r.error || 'Could not save the profile', true);
  }
  function openProfiles() {
    const act = STATE.active_profile, ps = STATE.profiles || [];
    Menu.open($('btn-profile'), {
      label: 'Profiles', width: 280, items: ps.map(p => ({ v: p, title: p, on: p === act })),
      onPick: async it => { const r = await api('/api/profiles/load', 'POST', { name: it.v }); if (r.models) MODELS = r.models; if (r.ok && r.state) { STATE = r.state; renderAll(); toast('Loaded profile ' + it.v); } else toast(r.error || 'Could not load the profile', true); },
      actions: [{ label: 'Save as new profile', fn: () => saveProfile(true) },
        { label: 'Reset settings to safe defaults', fn: async () => { const r = await api('/api/reset-defaults', 'POST'); if (r.state) { STATE = r.state; renderAll(); toast('Settings are back to safe defaults'); } } },
        { label: act ? 'Delete ' + act : 'Delete profile', danger: true, off: !act, fn: async () => {
          if (!await ask({ title: 'Delete this profile?', msg: act + ' will be removed. Your current settings stay as they are.', ok: 'Delete', danger: true })) return;
          const r = await api('/api/profiles/delete', 'POST', { name: act }); if (r.ok) { await refreshState(); toast('Deleted profile ' + act); } } }]
    });
  }
  const ROCM = {
    'rocm-auto': async () => { const r = await api('/api/rocm/download', 'POST', {}); if (!r.ok) toast(r.error || 'The download did not start', true); pollUpdate(); },
    'rocm-folder': async () => { const d = await api('/api/dialog/folder', 'POST', { title: 'Select AMD ROCm Folder' }); if (d.ok && d.path) useRocm(d.path); },
    'rocm-check': async () => { const r = await api('/api/rocm/recheck', 'POST'); SETTINGS = await api('/api/settings'); await refreshState(); renderSettings(); toast(r.ok ? 'ROCm found' : 'Still not found', !r.ok); },
    'rocm-guide': () => api('/api/open-url', 'POST', { url: 'https://rocm.docs.amd.com/projects/install-on-' + (STATE && STATE.platform === 'linux' ? 'linux' : 'windows') + '/en/latest/' })
  };
  async function useRocm(dir) { const r = await api('/api/rocm/set', 'POST', { dir }); SETTINGS = await api('/api/settings'); await refreshState(); renderSettings(); toast(r.ok ? 'ROCm loaded' : r.rocm_error || 'No ROCm in that folder', !r.ok); }
  async function addDir(path) { if (!path || !SETTINGS) return; const r = await api('/api/settings', 'POST', { scan_dirs: [...(SETTINGS.scan_dirs || []), path] }); SETTINGS = r.settings; MODELS = await api('/api/models'); renderSettings(); renderAll(); toast('Added ' + path); }

  function bind() {
    const on = (id, ev, fn) => $(id).addEventListener(ev, fn);
    on('btn-run', 'click', startStop); on('btn-apply', 'click', applyEdits); on('btn-profile', 'click', openProfiles); on('btn-prof-save', 'click', () => saveProfile(false));
    on('btn-chat', 'click', () => { const c = STATE.config; api('/api/open-url', 'POST', { url: loopback(STATE.listening_url || 'http://' + c.host + ':' + c.port + '/') }); });
    on('btn-addr', 'click', () => { copy(loopback(STATE.listening_url)); toast('Copied the server address'); });
    on('btn-settings', 'click', () => $('view-settings').hidden ? openSettings() : closeSettings()); on('btn-set-close', 'click', () => closeSettings());
    on('pending-f', 'click', () => { $('find').value = 'changed'; layoutSheet(); $('sheet').scrollTop = 0; });

    /* Sheet */
    const sheet = $('sheet');
    sheet.addEventListener('click', e => {
      const h = e.target.closest('.sec-h'), f = e.target.closest('[data-file]'), p = e.target.closest('[data-presets]');
      if (h) { if ($('find').value.trim()) return; const s = SECTIONS.find(x => x.id === h.dataset.sec), m = hasModel() ? openMap : bareMap; m[s.id] = !isOpen(s); if (m === openMap) try { localStorage.setItem('recorder-open', JSON.stringify(openMap)); } catch (_) {} layoutSheet(); }
      else if (f) openFiles(FILES.find(x => x.k === f.dataset.file), f);
      else if (p) { const fd = BY_KEY[p.dataset.presets], cur = STATE.config[fd.k]; Menu.open(p.closest('.combo').querySelector('button'), { label: fd.l, width: 150, items: fd.o.map(v => ({ v, title: fd.show(v), meta: v ? int(v) + (fd.k === 'n_ctx' ? ' tokens' : ' MiB') : '', on: v === cur })), onPick: it => patch({ [fd.k]: it.v }) }); }
    });
    sheet.addEventListener('scroll', () => Menu.close());
    sheet.addEventListener('change', e => {
      const row = e.target.closest('.row'), f = row && BY_KEY[row.dataset.k]; if (!f) return;
      let v = f.t === 'tog' ? e.target.checked : e.target.value;
      if (f.setting) return setEngine(v);
      if (f.t === 'combo') { v = f.parse(v, STATE.config[f.k]); e.target.value = v; }
      else if (f.fix) { v = f.fix(v); e.target.value = v; }
      else if (f.n) v = Number(v);
      else if (typeof v === 'string') v = v.trim();
      if (v === STATE.config[f.k]) return;
      patch({ [f.k]: v }, { rc: f.rc, safe: f.k === 'autopilot' && v });
    });
    sheet.addEventListener('keydown', e => { if (e.key === 'Enter' && e.target.matches('input[type=text],input[type=number]')) { e.preventDefault(); e.target.blur(); e.target.focus(); } });
    on('btn-goto-keys', 'click', () => openSettings('keys'));
    on('btn-samp-reset', 'click', () => { patch(Object.fromEntries(SAMP.map(f => [f.k, ''])), { rc: false }); toast('Sampling is back to model defaults'); });
    on('btn-cli-copy', 'click', async () => { const r = await api('/api/copy-cli', 'POST'); copy(r.cli || ''); toast('Copied the launch command'); });
    on('find', 'input', () => { layoutSheet(); sheet.scrollTop = 0; });
    on('find', 'keydown', e => { if (e.key === 'Escape' && $('find').value) { e.stopPropagation(); $('find').value = ''; layoutSheet(); } });
    on('btn-find-clear', 'click', () => { $('find').value = ''; layoutSheet(); $('find').focus(); });

    /* Help follows the pointer and the keyboard, and stays on the last setting */
    const tip = e => { const t = e.target.closest && e.target.closest('[data-tip]'); if (t && t.dataset.tip !== helpKey) renderHelp(t.dataset.tip); };
    document.addEventListener('mouseover', tip); document.addEventListener('focusin', tip);
    document.querySelector('.setup').addEventListener('mouseleave', e => { if (!e.currentTarget.contains(document.activeElement)) renderHelp(''); });

    /* Stage and picker */
    document.addEventListener('click', e => {
      const g = e.target.closest('[data-goto]'), a = e.target.closest('[data-act]'), m = e.target.closest('.pm');
      if (g) gotoField(g.dataset.goto); else if (a && ROCM[a.dataset.act]) ROCM[a.dataset.act]();
      else if (m) patch({ model_path: m.dataset.path }).then(() => $('btn-run').focus());
    });
    on('btn-pick-browse', 'click', () => browseFile(FILES[0])); on('btn-pick-rescan', 'click', rescan);
    on('btn-pick-folder', 'click', async () => { const d = await api('/api/dialog/folder', 'POST', { title: 'Add Local Model Folder' }); if (d.ok && d.path) { SETTINGS = SETTINGS || await api('/api/settings'); addDir(d.path); } else if (!d.has_gui) openSettings('folders'); });

    /* Recorder: one crosshair reads every lane */
    const rec = $('rec'), off = () => { if (scrub === null) return; scrub = null; $('hair').hidden = $('axis-now').hidden = true; $('axis').classList.remove('scrub'); readouts(); };
    rec.addEventListener('pointermove', e => {
      const p = $('axis'); if (!p) return;
      const r = p.getBoundingClientRect(), f = (e.clientX - r.left) / r.width;
      if (f < 0 || f > 1) return off();
      scrub = clamp(Math.round((1 - f) * WIN), 0, WIN - 1);
      const x = (1 - scrub / WIN) * 100, hr = $('hair');
      hr.hidden = false; hr.style.left = (r.left - $('lanes').getBoundingClientRect().left + r.width * x / 100) + 'px';
      const n = $('axis-now'); n.hidden = false; n.style.left = clamp(x, 4, 96) + '%'; setText(n, scrub ? '-' + scrub + ' s' : 'now'); $('axis').classList.add('scrub');
      readouts();
    });
    rec.addEventListener('pointerleave', off);

    /* Dock */
    $('dock').addEventListener('click', e => {
      const m = e.target.closest('.link[data-max]'), t = e.target.closest('[data-dock]'), v = $('view-live');
      if (t) { $('dock').dataset.tab = t.dataset.dock; if (v.dataset.max) v.dataset.max = t.dataset.dock; }
      if (m) { v.dataset.max = v.dataset.max === m.dataset.max ? '' : m.dataset.max; $('dock').dataset.tab = m.dataset.max; }
      $('dock').querySelectorAll('.link[data-max]').forEach(b => setText(b, v.dataset.max === b.dataset.max ? 'Restore' : 'Expand'));
      if ($('log-follow').checked) $('log').scrollTop = $('log').scrollHeight;
    });
    on('log-follow', 'change', () => { if ($('log-follow').checked) $('log').scrollTop = $('log').scrollHeight; });
    on('log', 'wheel', e => { if (e.deltaY < 0) $('log-follow').checked = false; });
    on('btn-log-copy', 'click', () => { copy([...$('log').children].map(x => x.textContent).join('\n')); toast('Copied the log'); });
    on('btn-log-clear', 'click', async () => { await api('/api/logs/clear', 'POST'); $('log').textContent = ''; logN = 0; setText($('log-count'), 'cleared'); });

    /* Notices */
    const doUpdate = async () => { const r = await api('/api/update/apply', 'POST'); if (!r.ok) toast(r.error || 'The update did not start', true); pollUpdate(); };
    on('btn-notice-update', 'click', doUpdate); on('btn-notice-later', 'click', () => { updLater = true; $('notice-update').hidden = true; });

    /* App settings */
    on('set-nav', 'click', e => { const b = e.target.closest('[data-to]'); if (b) jump(b.dataset.to); }); on('set-body', 'scroll', spy);
    on('looks', 'change', async e => { applyLook(e.target.value); const r = await api('/api/settings', 'POST', { theme: e.target.value }); if (r.settings) SETTINGS = r.settings; });
    if (mq.addEventListener) mq.addEventListener('change', () => applyLook(SETTINGS && SETTINGS.theme));
    on('dirs', 'click', async e => { const b = e.target.closest('[data-rm]'); if (!b) return; const r = await api('/api/settings', 'POST', { scan_dirs: SETTINGS.scan_dirs.filter((_, i) => i !== +b.dataset.rm) }); SETTINGS = r.settings; MODELS = await api('/api/models'); renderSettings(); renderAll(); $('new-dir').focus(); });
    on('btn-dir-browse', 'click', async () => { const d = await api('/api/dialog/folder', 'POST', { title: 'Add Local Model Folder' }); if (d.ok && d.path) $('new-dir').value = d.path; });
    const add = () => { const v = $('new-dir').value.trim(); if (!v) return $('new-dir').focus(); $('new-dir').value = ''; addDir(v); };
    on('btn-dir-add', 'click', add); on('new-dir', 'keydown', e => { if (e.key === 'Enter') add(); }); on('btn-dir-rescan', 'click', () => rescan().then(renderSettings));
    const saveUpd = async () => { const r = await api('/api/settings', 'POST', { update_repo: $('upd-repo').value.trim(), auto_check_updates: $('upd-auto').checked }); SETTINGS = r.settings; };
    on('upd-repo', 'change', saveUpd); on('upd-auto', 'change', saveUpd);
    on('btn-upd-check', 'click', async () => { const b = $('btn-upd-check'); b.disabled = true; b.textContent = 'Checking'; await saveUpd(); await api('/api/update/check', 'POST'); updLater = false; await pollUpdate(); b.disabled = false; b.textContent = 'Check now'; b.focus(); });
    on('btn-upd-apply', 'click', doUpdate);
    on('btn-upd-back', 'click', async () => { if (!await ask({ title: 'Roll back to the previous version?', msg: 'The launcher restarts, and a running server stops.', ok: 'Roll back', danger: true })) return; const r = await api('/api/update/rollback', 'POST'); toast(r.ok ? 'Rolling back' : r.error || 'Rollback failed', !r.ok); pollUpdate(); });
    on('btn-rocm-browse', 'click', async () => { const d = await api('/api/dialog/folder', 'POST', { title: 'Select AMD ROCm Directory' }); if (d.ok && d.path) $('rocm-dir').value = d.path; });
    on('btn-rocm-save', 'click', () => useRocm($('rocm-dir').value.trim()));
    on('set-eng', 'change', e => setEngine(e.target.value));
    const saveDev = async () => { const r = await api('/api/settings', 'POST', { enable_hot_reload: $('set-hot').checked, use_memd: $('set-memd').checked, memd_socket: $('memd-sock').value.trim() }); SETTINGS = r.settings; if (r.state) STATE = r.state; renderAll(); toast('Saved'); };
    ['set-hot', 'set-memd', 'memd-sock'].forEach(id => on(id, 'change', saveDev));

    /* API keys */
    const liveNote = () => STATE && STATE.server_running ? ', effective now' : '';
    on('ak-require', 'change', async e => { const r = await api('/api/api-keys/settings', 'POST', { require_auth: e.target.checked }); tookKeys(r); toast((KEYS.require_auth ? 'Keys are now required' : 'Keys are no longer required') + liveNote(), !r.ok); });
    on('ak-show', 'change', renderKeys); on('ak-gen', 'click', newKey);
    const copyKey = async id => { const r = await api('/api/api-keys/copy', 'POST', { id }); if (!r.ok) return toast(r.error || 'Could not copy the key', true); copy(r.key); return r.name; };
    on('ak-form', 'submit', async e => {
      e.preventDefault(); const name = $('ak-name').value.trim(), r = await api('/api/api-keys/add', 'POST', { name, key: $('ak-key').value.trim() });
      if (!r.ok) { toast(r.error || 'Could not add the key', true); return $(name ? 'ak-key' : 'ak-name').focus(); }
      tookKeys(r); if (r.entry) await copyKey(r.entry.id); $('ak-name').value = ''; await newKey(); $('ak-name').focus(); toast('Added ' + name + ' and copied its key');
    });
    const endRename = (id) => { editingKey = null; renderKeys(); const b = $('ak-list').querySelector('[data-fk="r' + CSS.escape(id) + '"]'); if (b) b.focus(); };
    const saveRename = async id => { const i = $('ak-list').querySelector('[data-ren]'), r = await api('/api/api-keys/update', 'POST', { id, name: i.value.trim() }); if (!r.ok) { toast(r.error || 'Rename failed', true); return i.focus(); } editingKey = null; tookKeys(r); endRename(id); };
    on('ak-list', 'change', async e => { const id = e.target.dataset.tog; if (!id) return; const r = await api('/api/api-keys/update', 'POST', { id, enabled: e.target.checked }); if (!r.ok) toast(r.error || 'Update failed', true); tookKeys(r); });
    on('ak-list', 'click', async e => {
      const b = e.target.closest('[data-k]'); if (!b) return; const id = b.dataset.id, k = (KEYS.keys || []).find(x => x.id === id);
      if (b.dataset.k === 'copy') { const n = await copyKey(id); if (n) toast('Copied the key for ' + n); }
      else if (b.dataset.k === 'ren') { editingKey = id; renderKeys(); const i = $('ak-list').querySelector('[data-ren]'); i.focus(); i.select(); }
      else if (b.dataset.k === 'save') saveRename(id); else if (b.dataset.k === 'cancel') endRename(editingKey);
      else if (b.dataset.k === 'del' && k) {
        if (!await ask({ title: 'Delete the key for ' + k.name + '?', msg: 'Anything using this key loses access at once. This cannot be undone.', ok: 'Delete key', danger: true })) return;
        const r = await api('/api/api-keys/delete', 'POST', { id }); if (!r.ok) return toast(r.error || 'Delete failed', true); tookKeys(r); $('ak-name').focus({ preventScroll: true }); toast('Deleted the key for ' + k.name);
      }
    });
    on('ak-list', 'keydown', e => { const i = e.target.closest('[data-ren]'); if (!i) return; if (e.key === 'Enter') { e.preventDefault(); saveRename(i.dataset.ren); } else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); endRename(i.dataset.ren); } });

    /* Overlays */
    $('dlg').addEventListener('click', e => { if (e.target === $('dlg')) $('dlg').close(''); });
    $('menu').addEventListener('keydown', e => Menu.key(e));
    document.addEventListener('pointerdown', e => { if (Menu.anchor && !$('menu').contains(e.target) && !Menu.anchor.contains(e.target)) Menu.close(); });
    window.addEventListener('resize', () => { Menu.close(); fitMids($('sheet')); if ($('log-follow').checked) $('log').scrollTop = $('log').scrollHeight; });
    document.addEventListener('keydown', e => {
      if ($('dlg').open) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'f') { e.preventDefault(); $('find').focus(); $('find').select(); }
      else if (e.key === 'Escape') { if (!$('view-settings').hidden) closeSettings(); else if ($('view-live').dataset.max) $('dock').querySelector('.link[data-max="' + $('view-live').dataset.max + '"]').click(); }
    });
  }

  /* ---------------------------------------------------------------- Boot */
  async function boot() {
    buildSheet(); bind(); renderHelp('');
    const [st, mods, sets] = await Promise.all([api('/api/state'), api('/api/models'), api('/api/settings')]);
    STATE = st; MODELS = mods; SETTINGS = sets;
    applyLook(sets.theme && LOOKS.some(l => l[0] === sets.theme) ? sets.theme : (() => { try { return localStorage.getItem('valinor-theme'); } catch (_) { return ''; } })());
    renderAll(); await pollTelemetry(); pollLogs(); pollUpdate();
    setInterval(pollTelemetry, 1000); setInterval(pollLogs, 700); setInterval(pollUpdate, 3000);
  }
  boot().catch(e => console.error('Boot failed:', e));
})();
