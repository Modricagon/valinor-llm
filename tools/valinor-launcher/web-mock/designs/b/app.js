/* Valinor Launcher, "Horizon" design */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const num = v => Number(v) || 0;
  const int = v => Math.round(num(v)).toLocaleString('en-US');
  const gib = mib => (num(mib) / 1024).toFixed(1);
  const speed = v => (num(v) <= 0 ? '–' : v >= 1000 ? int(v) : v >= 100 ? v.toFixed(0) : v.toFixed(1));
  const base = p => String(p || '').split(/[\\/]/).pop();
  const DEF = '__model_default__';
  const setText = (el, t) => { if (el && el.textContent !== t) el.textContent = t; };
  const setHtml = (el, h) => { if (el && el._h !== h) { el._h = h; el.innerHTML = h; } };
  const bytes = b => {
    if (!(b > 0)) return '0 B';
    const u = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
    let i = 0;
    while (b >= 1024 && i < 4) { b /= 1024; i++; }
    return (b >= 100 ? b.toFixed(0) : b.toFixed(1)) + ' ' + u[i];
  };
  const mbs = bps => { const m = num(bps) / 1e6; return m >= 1000 ? (m / 1000).toFixed(1) + ' GB/s' : (m < 10 ? m.toFixed(1) : m.toFixed(0)) + ' MB/s'; };
  const kctx = n => (n % 1048576 === 0 ? n / 1048576 + 'M' : n % 1024 === 0 ? n / 1024 + 'K' : int(n));
  const mibText = v => (v === 0 ? 'Off' : v % 1024 === 0 ? int(v / 1024) + ' GiB' : int(v) + ' MiB');
  const list = a => (a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1]);

  let STATE = null, MODELS = { models: [], drafters: [], mmprojs: [], vocabs: [] }, SETTINGS = null, UPDATE = null, KEYS = { keys: [] };
  let TELE = null, transition = '', mode = 'boot', view = 'home';

  async function api(url, method = 'GET', body = null) {
    const o = { method, headers: {} };
    if (body !== null) { o.headers['Content-Type'] = 'application/json'; o.body = JSON.stringify(body); }
    return (await fetch(url, o)).json();
  }
  const post = (url, body = {}) => api(url, 'POST', body);

  let toastTimer = 0;
  function toast(msg, bad) {
    const el = $('toast');
    el.textContent = msg;
    el.className = 'toast on' + (bad ? ' bad' : '');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('on'), bad ? 6000 : 3200);
  }

  function ask(title, text, yes) {
    const d = $('dlg');
    setText($('dlg-title'), title); setText($('dlg-text'), text); setText($('dlg-yes'), yes);
    d.returnValue = '';
    d.showModal();
    return new Promise(ok => d.addEventListener('close', () => ok(d.returnValue === 'yes'), { once: true }));
  }
  function copy(text, msg) { if (navigator.clipboard) navigator.clipboard.writeText(text).catch(() => {}); toast(msg); }

  /* ------------------------------------------------------------ Settings, one definition each
     l label, f flag, t type, o options, h help key, d label used in state.diff, r false = no VRAM recompute */
  const OOO = [['auto', 'Auto'], ['on', 'On'], ['off', 'Off']];
  const ENV = [['auto', 'Auto'], ['1', 'On'], ['0', 'Off']];
  const NOT = [['auto', 'Auto'], ['0', 'On'], ['1', 'Off']];
  const nums = (a, unit = '') => a.map(n => [n, int(n) + unit]);
  const samp = (l, f, h, ph, step, min, max) => ({ l, f, h, t: 'samp', ph, step, min, max, r: false, d: l });
  const F = {
    model_path: { l: 'Model', f: '-m', t: 'file', src: 'models', filter: 'gguf', d: 'Model' },
    draft_path: { l: 'Drafter', f: '-md', t: 'file', src: 'drafters', filter: 'gguf', d: 'Drafter' },
    vocab_path: { l: 'Draft vocabulary', f: '--spec-draft-vocab', t: 'file', src: 'vocabs', filter: 'bin', d: 'Draft Vocab' },
    mmproj_path: { l: 'Vision projector', f: '--mmproj', t: 'file', src: 'mmprojs', filter: 'gguf', d: 'Vision (mmproj)' },

    n_ctx: { l: 'Context', f: '-c', t: 'ctx', d: 'Context (-c)', ph: '65536 or 64k', pre: [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576].map(n => [int(n), kctx(n)]) },
    kv_type_k: { l: 'KV cache K', f: '-ctk', t: 'sel', d: 'KV Cache K', o: [['auto', 'Auto'], ['f16', 'f16, full size'], ['q8_0', 'q8, recommended'], ['q6_0', 'q6, Native only'], ['q4_0', 'q4, compact']] },
    kv_type_v: { l: 'KV cache V', f: '-ctv', t: 'sel', d: 'KV Cache V', o: [['auto', 'Auto'], ['f16', 'f16, full size'], ['q8_0', 'q8, high'], ['q6_0', 'q6, Native only'], ['q4_0', 'q4, recommended']] },
    kv_host_sparse: { l: 'Host sparse KV', f: '--kv-host-sparse', t: 'sel', d: 'Host Sparse KV', o: OOO },
    cache_ram: { l: 'Cache RAM', f: '--cache-ram', t: 'mib', d: 'Cache RAM', ph: '4g, or 0 for off', pre: [0, 1024, 2048, 4096, 8192, 16384, 32768].map(n => [mibText(n), '']) },
    cache_disk_mib: { l: 'KV disk cache', f: '--cache-disk', t: 'mib', h: 'cache_disk', d: 'KV Disk Cache', ph: '16g, or 0 for off', pre: [0, 4096, 8192, 16384, 32768, 65536].map(n => [mibText(n), '']) },
    ple_ram: { l: 'PLE table', f: 'LLAMA_PLE_RAM', t: 'sel', n: 1, d: 'PLE in RAM', o: [[0, 'Auto'], [1, 'Keep in RAM'], [2, 'Read from disk']] },

    autopilot: { l: 'Autopilot', f: 'VALINOR_AUTO', t: 'sw', d: 'Autopilot' },
    engine_mode: { l: 'Engine', f: '', t: 'engine', d: 'Inference Engine', o: [['classic', 'Classic (llama.cpp)'], ['native', 'Native (developer preview)']] },
    topology: { l: 'GPUs to use', f: 'LLAMA_TP', t: 'sel', n: 1, d: 'Topology', o: [[0, 'Auto'], [1, 'One GPU'], [2, 'Both GPUs (TP=2)'], [3, 'One GPU as two (diagnostic)']] },
    n_gpu_layers: { l: 'GPU layers', f: '-ngl', t: 'int', min: 0, max: 999, d: 'GPU Layers' },
    flash_attn: { l: 'Flash attention', f: '-fa', t: 'sel', d: 'Flash Attention', o: [['on', 'On, recommended'], ['auto', 'Auto'], ['off', 'Off']] },

    draft_nmax: { l: 'Draft length', f: '--spec-draft-n-max', t: 'sel', d: 'Draft n_max', o: [['Auto', 'Auto'], ['7', '7 tokens'], ['6', '6 tokens'], ['5', '5 tokens'], ['4', '4 tokens'], ['2', '2 tokens'], ['0', 'Pause drafting']] },
    spec_prefill_evict: { l: 'Move drafter out during prefill', f: '--spec-prefill-evict', t: 'sel', n: 1, d: 'Spec Prefill Evict', o: [[-1, 'Auto'], [0, 'Off'], ...nums([8192, 16384, 32768], ' tokens')] },
    spec_skip_taps: { l: 'Skip prefill taps', f: '--spec-skip-prefill-taps', t: 'sel', d: 'Skip Prefill Taps', o: OOO },

    reasoning: { l: 'Thinking', f: '--reasoning', t: 'sel', r: false, d: 'Thinking', o: [['auto', 'Up to the model'], ['on', 'On'], ['off', 'Off, answer directly']] },
    reasoning_effort: { l: 'Thinking level', f: '--reasoning-effort', t: 'sel', r: false, d: 'Reasoning Level', o: [['default', 'Up to the model']] },
    reasoning_budget: { l: 'Thinking limit', f: '--reasoning-budget', t: 'sel', n: 1, r: false, d: 'Thinking Budget', o: [[-1, 'No limit'], [0, 'Stop right away'], ...nums([1024, 4096, 8192, 16384], ' tokens')] },
    reasoning_preserve: { l: 'Keep earlier thinking', f: '', t: 'sel', r: false, d: 'Preserve Thinking', o: OOO },

    samp_temp: samp('Temperature', '--temp', 'samp_temp', '0.70', 0.05, 0, 5),
    samp_top_p: samp('Top-P', '--top-p', 'samp_top_p', '0.90', 0.01, 0, 1),
    samp_top_k: samp('Top-K', '--top-k', 'samp_top_k', '40', 1, 0),
    samp_min_p: samp('Min-P', '--min-p', 'samp_min_p', '0.05', 0.01, 0, 1),
    samp_repeat_penalty: samp('Repeat Penalty', '--repeat-penalty', 'samp_repeat_penalty', '1.00, off', 0.05, 0.01, 5),
    samp_repeat_last_n: samp('Repeat Last N', '--repeat-last-n', 'samp_repeat_last_n', '64', 1, -1),
    samp_presence_penalty: samp('Presence Penalty', '--presence-penalty', 'samp_presence_penalty', '0.00', 0.05, -2, 2),
    samp_frequency_penalty: samp('Frequency Penalty', '--frequency-penalty', 'samp_frequency_penalty', '0.00', 0.05, -2, 2),
    samp_dry_multiplier: samp('DRY Multiplier', '--dry-multiplier', 'samp_dry_multiplier', '0.00, off', 0.05, 0, 5),
    samp_xtc_probability: samp('XTC Probability', '--xtc-probability', 'samp_xtc_probability', '0.00, off', 0.05, 0, 1),
    samp_typical_p: samp('Typical-P', '--typical', 'samp_typical_p', '1.00, off', 0.05, 0, 1),
    samp_seed: samp('Seed', '--seed', 'samp_seed', '-1, random', 1, -1),

    n_batch: { l: 'Batch', f: '-b', t: 'sel', n: 1, d: 'Batch (-b)', o: nums([1024, 2048, 4096, 8192, 16384, 32768], ' tokens') },
    n_ubatch: { l: 'Micro-batch', f: '-ub', t: 'sel', n: 1, d: 'UBatch (-ub)', o: nums([512, 1024, 2048, 4096, 8192, 16384], ' tokens') },
    ubatch_fit_nkv: { l: 'Fit micro-batch to the chat', f: '--ubatch-fit-nkv', t: 'sel', d: 'Dynamic UBatch', o: OOO },
    parallel: { l: 'Requests at once', f: '-np', t: 'sel', n: 1, d: 'Parallel Slots', o: [[0, 'Auto'], [1, '1'], [2, '2'], [4, '4'], [8, '8']] },
    threads: { l: 'CPU threads', f: '-t', t: 'int', min: 0, max: 256, ph: '0 for auto', r: false, d: 'CPU Threads' },
    decode_deadline_ms: { l: 'Decode deadline', f: '--decode-deadline-ms', t: 'sel', n: 1, r: false, d: 'Decode Deadline', o: [[-1, 'Auto'], [0, 'Off'], [100, '100 ms'], [200, '200 ms'], [500, '500 ms']] },
    mlock: { l: 'Lock model in RAM', f: '--mlock', t: 'sw', r: false, d: 'mlock' },
    no_mmap: { l: 'Read the whole file up front', f: '--no-mmap', t: 'sw', r: false, d: 'no-mmap' },

    moe_cache: { l: 'Expert cache', f: '--moe-cache', t: 'sel', d: 'MoE Cache Mode', o: OOO },
    moe_tail_skip: { l: 'Skip cold experts', f: '--moe-tail-skip', t: 'sel', n: 1, d: 'MoE Tail Skip', o: [[-1, 'Auto'], [0, 'Off, exact'], [5, 'From rank 5'], [6, 'From rank 6'], [7, 'From rank 7']] },
    cpu_moe: { l: 'Keep experts in RAM', f: '-cmoe', t: 'sel', d: 'CPU MoE', o: OOO },
    mmproj_lazy_gpu: { l: 'Load vision only when needed', f: '--mmproj-lazy-gpu', t: 'sel', d: 'Lazy Vision GPU', o: [['auto', 'Auto, recommended'], ['on', 'On'], ['off', 'Off']] },

    loop_adapter_path: { l: 'Loop adapter file', f: '--loop-adapter', t: 'txt', r: false, ph: 'Optional .gguf path', d: 'Loop Adapter' },
    loop_count: { l: 'Loop count', f: '--loop-count', t: 'int', min: 0, max: 16, ph: '0 for the model default', r: false, d: 'Loop Count' },
    loop_start: { l: 'Loop start layer', f: '--loop-start', t: 'int', min: -1, max: 256, ph: '-1 for auto', r: false, d: 'Loop Start' },
    loop_end: { l: 'Loop end layer', f: '--loop-end', t: 'int', min: -1, max: 256, ph: '-1 for auto', r: false, d: 'Loop End' },
    loop_kv_mode: { l: 'Loop KV mode', f: '--loop-kv-mode', t: 'sel', r: false, d: 'Loop KV Mode', o: [['auto', 'Auto'], ['shared', 'Shared'], ['per_iter', 'One per pass']] },

    env_disable_graphs: { l: 'HIP graphs', f: '', t: 'sel', r: false, d: 'HIP Graphs', o: NOT },
    env_disable_fusion: { l: 'Kernel fusion', f: '', t: 'sel', r: false, d: 'Kernel Fusion', o: NOT },
    env_dense_f16: { l: 'Dense FP16 WMMA', f: '--dense-f16', t: 'sel', r: false, d: 'Dense FP16 WMMA', o: ENV },
    env_wres_fuse: { l: 'WRES fusion', f: '--wres-fuse', t: 'sel', r: false, d: 'WRES Fusion', o: ENV },
    env_moe_shadow_patch: { l: 'MoE shadow patch', f: '--moe-shadow-patch', t: 'sel', r: false, d: 'MoE Shadow Patch', o: ENV },

    host: { l: 'Address', f: '--host', t: 'txt', r: false, ph: '127.0.0.1', d: 'Host' },
    port: { l: 'Port', f: '--port', t: 'int', min: 1, max: 65535, fb: 18480, r: false, d: 'Port' },
    idle_unload_sec: { l: 'Unload when idle, in seconds', f: '--idle-unload-sec', t: 'int', min: 0, max: 86400, ph: '0 for never', r: false, d: 'Idle Unload TTL' },
    extra_args: { l: 'Extra arguments', f: '', t: 'txt', r: false, ph: '--metrics --slots', d: 'Extra Args' }
  };
  const GROUPS = [
    ['files', 'Files', ['model_path', 'draft_path', 'vocab_path', 'mmproj_path']],
    ['memory', 'Memory', ['n_ctx', 'kv_type_k', 'kv_type_v', 'kv_host_sparse', 'cache_ram', 'cache_disk_mib', 'ple_ram']],
    ['engine', 'Engine and GPUs', ['autopilot', 'engine_mode', 'topology', 'n_gpu_layers', 'flash_attn']],
    ['drafting', 'Drafting', ['draft_nmax', 'spec_prefill_evict', 'spec_skip_taps']],
    ['thinking', 'Thinking', ['reasoning', 'reasoning_effort', 'reasoning_budget', 'reasoning_preserve']],
    ['sampling', 'Sampling', Object.keys(F).filter(k => k.startsWith('samp_'))],
    ['compute', 'Batching and CPU', ['n_batch', 'n_ubatch', 'ubatch_fit_nkv', 'parallel', 'threads', 'decode_deadline_ms', 'mlock', 'no_mmap']],
    ['experts', 'Experts and vision', ['moe_cache', 'moe_tail_skip', 'cpu_moe', 'mmproj_lazy_gpu']],
    ['looping', 'Looping models', ['loop_adapter_path', 'loop_count', 'loop_start', 'loop_end', 'loop_kv_mode']],
    ['kernels', 'Kernels', Object.keys(F).filter(k => k.startsWith('env_'))],
    ['server', 'Server', ['host', 'port', 'idle_unload_sec', 'extra_args']],
    ['command', 'Command line', []]
  ];
  const KEY_OF = {};
  for (const k in F) KEY_OF[F[k].d] = k;

  const tipOf = key => (window.VALINOR_TOOLTIPS || {})[F[key] ? F[key].h || key : key];
  function noteHtml(key) {
    const d = tipOf(key);
    if (!d) return '';
    return '<h3>' + esc(d.title) + '</h3><p>' + esc(d.eli5) + '</p><p><b>Good for</b> ' + esc(d.good) + '</p>' +
      (d.hot ? '<p class="hot">A running server can take this change without a restart.</p>' : '');
  }

  /* ---- Field markup ---- */
  const opts = o => o.map(([v, l]) => '<option value="' + esc(v) + '">' + esc(l) + '</option>').join('');
  function control(key, id) {
    const f = F[key], a = ' id="' + id + '" data-cfg="' + key + '"';
    switch (f.t) {
      case 'sw': return '<input type="checkbox" role="switch"' + a + '>';
      case 'sel': case 'engine': return '<select' + a + '>' + opts(f.o) + '</select>';
      case 'file': return '<select' + a + '></select><span class="f-btns"><button type="button" class="link" data-browse="' + key + '">Browse…</button><button type="button" class="link" data-clear="' + key + '">Clear</button></span>';
      case 'int': return '<input type="number"' + a + ' min="' + f.min + '" max="' + f.max + '" placeholder="' + esc(f.ph || '') + '">';
      case 'samp': return '<input type="number"' + a + ' step="' + f.step + '"' + (f.min !== undefined ? ' min="' + f.min + '"' : '') + (f.max !== undefined ? ' max="' + f.max + '"' : '') + ' placeholder="' + esc(f.ph) + '">';
      default: return '<input type="text"' + a + ' autocomplete="off" spellcheck="false" placeholder="' + esc(f.ph || '') + '"' +
        (f.pre ? ' list="' + id + '-l"><datalist id="' + id + '-l">' + f.pre.map(([v, l]) => '<option value="' + esc(v) + '">' + esc(l) + '</option>').join('') + '</datalist>' : '>');
    }
  }
  function field(key, scope) {
    const f = F[key], id = scope + '-' + key;
    return '<div class="f' + (f.t === 'file' ? ' f-file' : '') + '" data-key="' + key + '"><div class="f-l"><label for="' + id + '">' + esc(f.l) + '</label><span class="f-mark" hidden>changed</span>' +
      (f.f ? '<code>' + esc(f.f) + '</code>' : '') + '<small class="f-hint" hidden></small></div><div class="f-c">' + control(key, id) + '</div></div>';
  }

  /* ---- Values in, values out ---- */
  function parseCtx(raw, fb) {
    const m = /^(\d+(?:\.\d+)?)(k|ki|kib|m|mi|mib)?$/.exec(String(raw).trim().toLowerCase().replace(/[,_\s]+/g, ''));
    if (!m || !(Number(m[1]) > 0)) return fb;
    const u = m[2] || '';
    return clamp(Math.round(Number(m[1]) * (u[0] === 'm' ? 1048576 : u[0] === 'k' ? 1024 : 1)), 512, 2097152);
  }
  function parseMib(raw, fb) {
    const s = String(raw).trim().toLowerCase().replace(/[,_\s]+/g, '');
    if (s === 'off' || s === 'none') return 0;
    const m = /^(\d+(?:\.\d+)?)(g|gb|gib|m|mb|mib)?$/.exec(s);
    return m ? clamp(Math.round(Number(m[1]) * ((m[2] || '')[0] === 'g' ? 1024 : 1)), 0, 1048576) : fb;
  }
  const show = (f, v) => (f.t === 'ctx' ? int(v) : f.t === 'mib' ? mibText(num(v)) : String(v ?? ''));

  const inflight = {};
  function commit(el) {
    const key = el.dataset.cfg, f = F[key], cur = STATE.config[key];
    if (f.t === 'engine') return saveEngine(el.value);
    let v = el.value;
    if (f.t === 'sw') v = el.checked;
    else if (f.t === 'ctx') v = parseCtx(v, cur);
    else if (f.t === 'mib') v = parseMib(v, cur);
    else if (f.t === 'int') v = v.trim() === '' || !isFinite(Number(v)) ? (f.fb ?? (f.min < 0 ? -1 : key === 'n_gpu_layers' ? cur : 0)) : clamp(Math.round(Number(v)), f.min, f.max);
    else if (f.n) v = Number(v);
    else if (f.t === 'txt' || f.t === 'samp') v = v.trim();
    if (f.t !== 'sw' && f.t !== 'sel' && f.t !== 'file') el.value = show(f, v);
    if ((key in inflight ? inflight[key] : cur) === v) return;
    inflight[key] = v;
    patchConfig({ [key]: v }, { recompute: f.r !== false, overwrite_safe: key === 'autopilot' && v }).finally(() => { if (inflight[key] === v) delete inflight[key]; });
  }
  async function patchConfig(patch, o = {}) {
    try {
      const r = await post('/api/config', { patch, recompute: o.recompute !== false, overwrite_safe: !!o.overwrite_safe });
      if (r.models) MODELS = r.models;
      if (r.state) { STATE = r.state; render(); }
    } catch (_) { toast('That change could not be saved', true); }
  }
  async function saveEngine(v) {
    const r = await post('/api/settings', { engine_mode: v === 'native' ? 'native' : 'classic' });
    if (r.settings) SETTINGS = r.settings;
    if (r.state) STATE = r.state;
    render(); renderPrefs();
  }

  /* ---- File lists (compatible ones only, plus the model's own default) ---- */
  function choices(key) {
    const c = STATE.config, caps = STATE.model_caps || {}, out = [];
    const row = it => ({ v: it.path, name: it.display_name, kind: (it.caps && it.caps.family_label) || '', size: bytes(it.total_bytes) + (it.shard_count > 1 ? ', ' + it.shard_count + ' parts' : ''), it });
    if (key !== 'model_path') {
      const none = { draft_path: 'No drafter', vocab_path: 'No draft vocabulary', mmproj_path: 'Text only' }[key];
      const def = key === 'draft_path' ? caps.has_builtin_drafter && (caps.builtin_drafter_label || 'Built-in drafter')
        : key === 'mmproj_path' ? caps.has_builtin_vision && (caps.builtin_vision_label || 'Built-in vision')
        : STATE.default_vocab_path && base(STATE.default_vocab_path);
      if (def) out.push({ v: DEF, name: 'Model default', kind: def, size: '' });
      out.push({ v: '', name: none, kind: '', size: '' });
    }
    if (key === 'model_path' || c.model_path) for (const it of MODELS[F[key].src] || []) if (it.compatible !== false) out.push(row(it));
    const cur = c[key];
    if (cur && !out.some(x => x.v === cur)) out.push({ v: cur, name: cur === DEF ? 'Model default' : base(cur), kind: cur === DEF ? '' : 'Picked by hand', size: '' });
    return out;
  }
  const fileName = (key, path) => { const x = choices(key).find(o => o.v === path); return x ? x.name : base(path); };
  const traits = caps => [caps.expert_count > 0 ? 'MoE, ' + caps.expert_count + ' experts' : 'Dense', caps.supports_thinking && 'thinking', caps.has_builtin_drafter && 'own drafter', caps.has_builtin_vision && 'vision', caps.context_length && kctx(caps.context_length) + ' max context'].filter(Boolean).join(', ');
  const sizeBar = (mib, vs) => '<span class="vs" aria-hidden="true"><i style="width:' + (Math.min(mib, vs.all) / vs.big * 100).toFixed(1) + '%"></i>' + (mib > vs.all ? '<i class="more" style="width:' + ((mib - vs.all) / vs.big * 100).toFixed(1) + '%"></i>' : '') + '<em style="left:' + (vs.all / vs.big * 100).toFixed(1) + '%"></em></span>';
  function fileRows(key, rich, vs) {
    const cur = STATE.config[key];
    return choices(key).map(o => '<button type="button" class="file" data-pick="' + key + '" data-val="' + esc(o.v) + '" aria-pressed="' + (o.v === cur) + '" title="' + esc(o.v && o.v !== DEF ? o.v : '') + '">' +
      '<b>' + esc(o.name) + '</b>' + (rich && o.it ? '<span class="tr">' + esc(traits(o.it.caps || {})) + '</span>' : '<span class="tr">' + esc(o.kind) + '</span>') + '<span class="sz">' + esc(o.size) + '</span>' + (vs && o.it ? sizeBar(o.it.total_bytes / 1048576, vs) : '') + '</button>').join('');
  }

  /* ---- Keep every visible control in step with STATE without stealing focus ---- */
  function changedKeys() {
    const d = STATE.diff || {};
    return new Set([...(d.hot_fields || []), ...(d.cold_fields || [])].map(x => KEY_OF[x]).filter(Boolean));
  }
  function setSelect(el, v) {
    v = String(v);
    if (el.value === v) return;
    if (![...el.options].some(o => o.value === v)) el.add(new Option(v, v));
    el.value = v;
  }
  function syncFields(root = document) {
    if (!STATE) return;
    const c = STATE.config, caps = STATE.model_caps || {}, native = STATE.effective_engine === 'valinor-native', el8 = STATE.native_eligibility || {}, changed = changedKeys();
    for (const el of $$('[data-cfg]', root)) {
      const key = el.dataset.cfg, f = F[key];
      if (f.t === 'sw') { el.checked = !!c[key]; continue; }
      if (f.t === 'engine') {
        const nat = el.querySelector('[value="native"]');
        nat.disabled = !el8.eligible;
        setSelect(el, el8.eligible && STATE.engine_mode === 'native' ? 'native' : 'classic');
        continue;
      }
      if (f.t === 'file') {
        const ch = choices(key), sig = JSON.stringify(ch.map(o => [o.v, o.name, o.size]));
        if (el._sig !== sig) {
          el._sig = sig;
          el.innerHTML = (key === 'model_path' && !c.model_path ? '<option value="">Choose a model</option>' : '') + ch.map(o => '<option value="' + esc(o.v) + '">' + esc(o.name + (key !== 'model_path' && o.kind ? ' (' + o.kind + ')' : o.size ? ' (' + o.size + ')' : '')) + '</option>').join('');
        }
        setSelect(el, c[key] || '');
        el.disabled = key !== 'model_path' && !c.model_path;
        continue;
      }
      if (key === 'reasoning_effort') {
        const lv = caps.reasoning_effort_levels && caps.reasoning_effort_levels.length ? caps.reasoning_effort_levels : ['low', 'medium', 'high'], sig = lv.join();
        if (el._sig !== sig) { el._sig = sig; el.innerHTML = opts([['default', 'Up to the model'], ...lv.map(x => [x, x[0].toUpperCase() + x.slice(1)])]); }
      }
      if (f.t === 'sel') {
        const q6 = el.querySelector('[value="q6_0"]');
        if (q6) q6.disabled = !native;
        setSelect(el, c[key]);
      } else if (document.activeElement !== el) el.value = show(f, c[key]);
    }
    const visible = { ple_ram: !!STATE.plan_has_ple, reasoning: caps.supports_thinking, reasoning_budget: caps.supports_thinking, reasoning_effort: caps.supports_reasoning_effort, reasoning_preserve: caps.supports_thinking && caps.supports_reasoning_preserve };
    for (const row of $$('.f', root)) {
      const key = row.dataset.key;
      if (key in visible) row.classList.toggle('gone', !visible[key]);
      row.querySelector('.f-mark').hidden = !changed.has(key);
      let hint = '';
      if (key === 'engine_mode') hint = el8.eligible ? '' : el8.lock_reason || 'This model only runs on Classic.';
      else if (key === 'cache_disk_mib' && !native) hint = 'Only the Native engine uses this.';
      else if ((key === 'kv_type_k' || key === 'kv_type_v') && c[key] === 'q6_0' && !native) hint = 'Classic falls back to q8 for q6.';
      else if (F[key].t === 'file') hint = c[key] === DEF ? (key === 'vocab_path' ? STATE.default_vocab_path || '' : 'Built into the model file') : c[key] ? 'in ' + (c[key].replace(/[\\/][^\\/]*$/, '') || c[key]) : '';
      const h = row.querySelector('.f-hint');
      h.hidden = !hint; setText(h, hint); h.title = F[key].t === 'file' && c[key] !== DEF ? c[key] : '';
      if (key === 'cache_disk_mib') row.classList.toggle('dim', !native);
    }
    for (const b of $$('[data-pick]', root)) b.setAttribute('aria-pressed', String(b.dataset.val === (c[b.dataset.pick] || '')));
    for (const b of $$('[data-ctx]', root)) b.setAttribute('aria-pressed', String(Number(b.dataset.ctx) === c.n_ctx));
  }

  /* ------------------------------------------------------------ VRAM estimate */
  function fit(est) {
    if (!est || !est.available) return { kind: 'none', title: 'Not known yet', sub: 'Choose a model to see how much GPU memory it needs.' };
    const tot = num(est.total_vram_mib), bud = num(est.budget_vram_mib), ws = Math.max(1, num(est.world_size)), pct = bud ? tot / bud * 100 : 0;
    const each = ws > 1 ? ' on each GPU' : '';
    const sub = gib(tot) + (bud ? ' of ' + gib(bud) + ' GiB usable' : ' GiB') + each;
    if (est.pending) return { kind: 'pending', title: 'Working it out…', sub };
    if (est.fits === false || pct > 98) return { kind: 'over', title: tot > bud ? 'Too big by ' + gib(tot - bud) + ' GiB' : 'Too big for this GPU', sub, why: est.summary || '' };
    const extra = est.host_stream_ffn_layers > 0 ? est.host_stream_ffn_layers + ' layers streamed from RAM' : est.host_embed ? 'embeddings kept in RAM' : '';
    return { kind: pct >= 85 ? 'tight' : 'ok', title: (pct >= 85 ? 'Tight fit, ' : 'Fits, ') + gib(bud - tot) + ' GiB to spare', sub: sub + (extra ? ', ' + extra : '') };
  }
  function parts(est) {
    const moe = STATE && STATE.model_caps && STATE.model_caps.expert_count > 0;
    const p = [['v1', 'Weights', est.weights_mib], ['v2', 'KV cache' + (est.kv_host_sparse ? ', rest in RAM' : ''), est.kv_mib], ['v3', 'Scratch', est.scratch_mib]];
    if (est.dynamic_mib > 0) p.push(['v4', moe ? 'Drafter and expert cache' : 'Drafter', est.dynamic_mib]);
    if (est.has_mmproj) p.push(['v5', est.vision_mib === 0 && est.mmproj_lazy_gpu ? 'Vision, loaded on demand' : 'Vision', est.vision_mib]);
    return p;
  }
  function vramBand(el, est) {
    if (!est || !est.available) { setHtml(el, ''); el.className = 'band'; return; }
    const tot = num(est.total_vram_mib), bud = num(est.budget_vram_mib) || tot, over = fit(est).kind === 'over', scale = Math.max(tot, bud);
    el.className = 'band vram' + (over ? ' over' : '') + (est.pending ? ' pending' : '');
    const ps = parts(est);
    if (el.childElementCount !== ps.length + 1 || !el.querySelector('.cap')) { el._h = ''; el.innerHTML = ps.map(p => '<i class="' + p[0] + '"></i>').join('') + '<span class="cap" hidden></span>'; }
    ps.forEach((p, i) => { el.children[i].className = p[0]; el.children[i].style.width = (num(p[2]) / scale * 100).toFixed(2) + '%'; });
    const cap = el.querySelector('.cap');
    cap.hidden = !(over && tot > bud);
    cap.style.left = (bud / scale * 100).toFixed(2) + '%';
  }
  let vramTimer = 0, vramTries = 0;
  function renderVram() {
    const est = STATE.vram_estimate, f = fit(est);
    for (const [t, s] of [['fit-title', 'fit-sub'], ['fit2-title', 'fit2-sub']]) { setText($(t), f.title); setText($(s), s === 'fit-sub' && f.why ? f.why : f.sub); }
    document.body.dataset.fit = f.kind;
    setHtml($('legend-home'), est && est.available ? parts(est).map(p => '<div><i class="' + p[0] + '"></i><span>' + esc(p[1]) + '</span>' + (num(p[2]) > 0 ? '<b>' + gib(p[2]) + ' GiB</b>' : '') + '</div>').join('') : '');
    setText($('fit2-parts'), est && est.available ? parts(est).filter(p => p[2] > 0).map(p => p[1].split(',')[0].replace('expert cache', 'experts') + ' ' + gib(p[2])).join('  ·  ') : '');
    vramBand($('band-tuning'), est);
    setHtml($('fit-fixes'), f.kind === 'over' ? fixes() : '');
    setText($('btn-start'), f.kind === 'over' ? 'Start anyway' : 'Start');
    $('btn-start').classList.toggle('gold', f.kind !== 'over');
    const pf = $('pop').querySelector('.pop-fit');
    if (pf) { setText(pf.querySelector('b'), f.title); setText(pf.querySelector('span'), f.sub); vramBand(pf.querySelector('.band'), est); }
    renderHomeBand();
    if (est && est.pending && !vramTimer && vramTries < 25) {
      vramTimer = setTimeout(async () => {
        vramTimer = 0; vramTries++;
        try { const v = await api('/api/vram-estimate'); if (STATE) { STATE.vram_estimate = v; renderVram(); } } catch (_) {}
      }, 150);
    } else if (est && !est.pending) vramTries = 0;
  }
  /* One-click ways out of "does not fit", using only settings the launcher has */
  function fixes() {
    const c = STATE.config, out = [];
    if (c.n_ctx > 8192) out.push(['n_ctx', Math.max(8192, Math.floor(c.n_ctx / 2 / 1024) * 1024), 'Context down to ' + kctx(Math.max(8192, Math.floor(c.n_ctx / 2 / 1024) * 1024))]);
    if (c.kv_type_k === 'f16' || c.kv_type_v === 'f16' || c.kv_type_v === 'q8_0') out.push(['kv', '', 'KV cache to q8 / q4']);
    if (c.kv_host_sparse === 'off') out.push(['kv_host_sparse', 'auto', 'Host sparse KV to Auto']);
    return out.length ? '<span>Try</span>' + out.map(o => '<button type="button" class="btn sm" data-fix="' + o[0] + '" data-v="' + o[1] + '">' + esc(o[2]) + '</button>').join('') : '';
  }

  /* ------------------------------------------------------------ Mode: what situation are we in */
  const READY = /^(Ready|Prefilling|Decoding)/;
  function phaseNow() { return (TELE && TELE.phase) || (STATE && STATE.phase) || 'Stopped'; }
  function running() { return TELE ? !!TELE.server_running : !!(STATE && STATE.server_running); }
  function currentMode() {
    if (!STATE) return 'boot';
    if (!(STATE.rocm && STATE.rocm.available)) return 'rocm';
    if (transition === 'stopping') return 'stopping';
    if (transition === 'starting') return 'loading';
    if (running()) return READY.test(phaseNow()) ? 'live' : 'loading';
    if (!STATE.config.model_path) return 'first';
    return phaseNow() === 'Error' ? 'error' : 'stopped';
  }
  function renderMode() {
    const next = currentMode();
    if (next !== mode) {
      mode = next;
      document.body.dataset.mode = mode;
      for (const el of $$('[data-for]')) el.hidden = !el.dataset.for.split(' ').includes(mode);
      if (mode === 'live') requestAnimationFrame(() => TELE && renderLive());
    }
    const p = phaseNow();
    setText($('status-text'), { rocm: rocmPct >= 0 ? 'Downloading ROCm' : 'ROCm missing', stopping: 'Stopping', loading: 'Loading', first: 'Stopped', stopped: 'Stopped', error: 'Error', live: p.startsWith('Ready') ? 'Ready' : p, boot: 'Connecting' }[mode]);
    $('status').classList.toggle('busy', mode === 'rocm' && rocmPct >= 0);
    const run = $('btn-run'), on = mode === 'live' || mode === 'loading' || mode === 'stopping';
    const heroHas = view === 'home' && (mode === 'stopped' || mode === 'error');
    run.hidden = mode === 'first' || mode === 'rocm' || mode === 'boot' || heroHas;
    setText(run, mode === 'stopping' ? 'Stopping…' : on ? 'Stop' : 'Start');
    run.classList.toggle('gold', !on);
    run.disabled = mode === 'stopping' || transition === 'starting';
    $('btn-start').disabled = mode === 'stopping';
    $('btn-chat').hidden = mode !== 'live';
  }

  /* ------------------------------------------------------------ The sentence */
  function gpuWords() {
    const c = STATE.config, ws = num((STATE.vram_estimate || {}).world_size) || 1;
    return c.topology === 3 ? 'one GPU as two' : c.topology === 2 || (c.topology === 0 && ws > 1) ? 'both GPUs' : 'one GPU';
  }
  function renderSentence() {
    const el = $('sentence'), c = STATE.config, caps = STATE.model_caps || {}, ch = changedKeys();
    let h;
    if (mode === 'rocm') h = rocmPct >= 0 ? 'Getting AMD’s ROCm runtime.' : 'Valinor needs AMD’s ROCm runtime before it can use your GPU.';
    else if (mode === 'first') h = (MODELS.models || []).length ? 'Choose a model to run.' : 'No model files found yet.';
    else {
      const tok = (id, text, keys) => '<span class="tok' + (id === 'model' ? ' tok-m' : '') + (keys.some(k => ch.has(k)) ? ' changed' : '') + '" role="button" tabindex="0" data-pop="' + id + '" aria-haspopup="dialog" aria-expanded="' + (popKind === id) + '">' + esc(text) + '</span>';
      h = { live: 'Running ', loading: 'Loading ', stopping: 'Stopping ', error: 'Could not run ', stopped: 'Ready to run ' }[mode] || '';
      h += tok('model', fileName('model_path', c.model_path), ['model_path']);
      const dn = c.draft_path === DEF ? 'its own drafter' : c.draft_path ? 'the ' + ((choices('draft_path').find(o => o.v === c.draft_path) || {}).kind || 'chosen').replace('Picked by hand', 'chosen') + ' drafter' : 'no drafter';
      h += ' with ' + tok('drafter', dn + (c.draft_path && c.draft_nmax === '0' ? ' (paused)' : ''), ['draft_path', 'vocab_path', 'draft_nmax']);
      const canSee = caps.has_builtin_vision || c.mmproj_path || (MODELS.mmprojs || []).some(x => x.compatible !== false);
      if (canSee) h += (c.mmproj_path ? ' and ' : ', ') + tok('vision', c.mmproj_path ? 'vision' : 'text only', ['mmproj_path', 'mmproj_lazy_gpu']);
      h += ', on ' + tok('gpus', gpuWords(), ['topology', 'n_gpu_layers']) + ' with ' + tok('context', kctx(c.n_ctx) + ' context', ['n_ctx', 'kv_type_k', 'kv_type_v', 'kv_host_sparse', 'cache_ram', 'cache_disk_mib', 'ple_ram']);
      if (caps.supports_thinking || caps.supports_reasoning_effort) h += ' and ' + tok('thinking', { auto: 'automatic thinking', on: 'thinking on', off: 'thinking off' }[c.reasoning] || 'thinking', ['reasoning', 'reasoning_effort', 'reasoning_budget', 'reasoning_preserve']);
      h += '. It ' + (mode === 'live' ? 'listens' : mode === 'error' ? 'would listen' : 'will listen') + ' on ' + tok('address', c.host + ':' + c.port, ['host', 'port']) + ' and ' + (mode === 'live' ? 'uses' : 'use') + ' the ' + tok('engine', (STATE.effective_engine === 'valinor-native' ? 'Native' : 'Classic') + ' engine', ['engine_mode', 'autopilot']) + '.';
    }
    if (el._h === h) return;
    const f = document.activeElement && document.activeElement.closest ? document.activeElement.closest('#sentence .tok') : null, id = f && f.dataset.pop;
    setHtml(el, h);
    if (id) { const t = el.querySelector('[data-pop="' + id + '"]'); if (t) t.focus({ preventScroll: true }); }
    if (popKind && popKind !== 'setups') { popAnchor = el.querySelector('[data-pop="' + popKind + '"]') || popAnchor; placePop(); }
  }

  /* ------------------------------------------------------------ Popover behind each word */
  let popKind = '', popAnchor = null;
  const fitBlock = '<div class="pop-fit"><p><b></b> <span></span></p><div class="band"></div></div>';
  const POPS = {
    model: { t: 'Model', g: 'files', n: 'model_path', wide: true, b: () => '<div class="files">' + fileRows('model_path', true) + '</div>' + fileFoot('model_path') },
    drafter: { t: 'Drafter', g: 'drafting', n: 'draft_path', b: () => '<div class="files">' + fileRows('draft_path') + '</div>' + fileFoot('draft_path') + field('draft_nmax', 'p') + field('vocab_path', 'p') },
    vision: { t: 'Vision', g: 'experts', n: 'mmproj_path', b: () => '<div class="files">' + fileRows('mmproj_path') + '</div>' + fileFoot('mmproj_path') + field('mmproj_lazy_gpu', 'p') },
    gpus: { t: 'GPUs', g: 'engine', n: 'topology', b: () => '<p class="pop-p">' + esc(STATE.hw_banner || '') + '</p>' + field('topology', 'p') + field('n_gpu_layers', 'p') },
    context: { t: 'Context and memory', g: 'memory', n: 'n_ctx', b: () => {
      const max = num((STATE.model_caps || {}).context_length) || 1048576;
      return '<div class="chips" role="group" aria-label="Context presets">' + [16384, 32768, 65536, 131072, 262144, 524288, 1048576].filter(n => n <= Math.max(max, 32768)).map(n => '<button type="button" data-ctx="' + n + '">' + kctx(n) + '</button>').join('') + '</div>' +
        fitBlock + ['n_ctx', 'kv_type_k', 'kv_type_v', 'kv_host_sparse', 'cache_ram', 'cache_disk_mib', 'ple_ram'].map(k => field(k, 'p')).join('');
    } },
    thinking: { t: 'Thinking', g: 'thinking', n: 'reasoning', b: () => ['reasoning', 'reasoning_effort', 'reasoning_budget', 'reasoning_preserve'].map(k => field(k, 'p')).join('') },
    address: { t: 'Where it listens', g: 'server', n: 'host', b: () => field('host', 'p') + field('port', 'p') +
      '<p class="acts"><button type="button" class="btn sm" data-act="copy-url">Copy address</button><button type="button" class="link" data-act="keys">' + (STATE.api_keys && STATE.api_keys.auth_active ? 'API key required' : 'No API key required') + '</button></p>' },
    engine: { t: 'Engine', g: 'engine', n: 'engine_mode', b: () => field('engine_mode', 'p') + field('autopilot', 'p') + '<p class="pop-p mono plan"></p>' },
    setups: { t: 'Saved setups', n: 'profile', b: () => '<div class="files" id="pop-setups"></div><form class="inline" id="form-setup"><input type="text" id="setup-name" placeholder="Name for this setup" aria-label="Name for this setup" autocomplete="off"><button type="submit" class="btn">Save</button></form><p class="acts"><button type="button" class="link" data-act="reset-safe">Reset tuning to safe defaults</button></p>' }
  };
  const fileFoot = key => '<p class="acts foot"><button type="button" class="btn sm" data-browse="' + key + '">Browse…</button><button type="button" class="link" data-act="rescan">Rescan folders</button></p>';

  function openPop(kind, anchor) {
    if (popKind === kind) return closePop(true);
    closePop(false);
    const p = POPS[kind], el = $('pop');
    popKind = kind; popAnchor = anchor;
    el.className = 'pop' + (p.wide ? ' wide' : '');
    el.setAttribute('aria-label', p.t);
    el.innerHTML = '<div class="pop-h"><h2>' + esc(p.t) + '</h2>' + (p.g ? '<button type="button" class="link" data-go="tuning" data-group="' + p.g + '">All settings</button>' : '') + '</div><div class="pop-b">' + p.b() + '</div><div class="pop-note">' + noteHtml(p.n) + '</div>';
    if (kind === 'setups') { renderSetups(); $('setup-name').value = STATE.active_profile || ''; }
    if (el.querySelector('.plan')) setText(el.querySelector('.plan'), STATE.plan_summary || '');
    el.hidden = false;
    syncFields(el); renderVram(); placePop();
    anchor.setAttribute('aria-expanded', 'true');
    const first = el.querySelector('[aria-pressed="true"], .pop-b select:not(:disabled), .pop-b input, .pop-b button');
    if (first) first.focus({ preventScroll: true });
  }
  function placePop() {
    const el = $('pop');
    if (el.hidden || !popAnchor || !popAnchor.isConnected) return;
    const rects = popAnchor.getClientRects(), r = rects[rects.length - 1] || popAnchor.getBoundingClientRect(), vw = document.documentElement.clientWidth, vh = innerHeight;
    el.style.maxHeight = '';
    const top = r.bottom + 10, room = vh - top - 16;
    el.style.left = clamp(r.left - 12, 16, Math.max(16, vw - el.offsetWidth - 16)) + 'px';
    if (room < 300 && r.top > vh / 2) { el.style.maxHeight = r.top - 26 + 'px'; el.style.top = Math.max(16, r.top - 10 - el.offsetHeight) + 'px'; }
    else { el.style.maxHeight = Math.max(260, room) + 'px'; el.style.top = Math.min(top, vh - 276) + 'px'; }
  }
  function closePop(refocus) {
    if (!popKind) return;
    const a = popAnchor;
    popKind = ''; popAnchor = null;
    $('pop').hidden = true; $('pop').innerHTML = '';
    if (a && a.isConnected) { a.setAttribute('aria-expanded', 'false'); if (refocus) a.focus({ preventScroll: true }); }
  }

  /* ---- Saved setups ---- */
  function renderSetups() {
    const names = STATE.profiles || [], cur = STATE.active_profile;
    setText($('btn-setups'), cur || 'Saved setups');
    const rows = names.map(n => '<div class="setup"><button type="button" class="file" data-setup="' + esc(n) + '" aria-pressed="' + (n === cur) + '"><b>' + esc(n) + '</b></button><button type="button" class="link" data-setup-del="' + esc(n) + '" aria-label="Delete ' + esc(n) + '">Delete</button></div>').join('');
    if ($('pop-setups')) setHtml($('pop-setups'), rows || '<p class="empty">Nothing saved yet. Name this setup below to come back to it later.</p>');
    setHtml($('setups-home'), names.map(n => '<button type="button" class="card-btn" data-setup="' + esc(n) + '" aria-pressed="' + (n === cur) + '"><b>' + esc(n) + '</b><small>' + (n === cur ? 'Loaded' : 'Switch to this') + '</small></button>').join('') +
      '<button type="button" class="card-btn new" data-act="save-setup"><b>Save this setup…</b><small>' + (names.length ? 'Or manage saved ones' : 'Switch back to it later in one click') + '</small></button>');
  }

  /* ------------------------------------------------------------ Pending edits */
  function renderPending() {
    const d = STATE.diff || {}, el = $('pending'), on = running() && d.has_changes && !transition;
    el.hidden = !on;
    document.body.classList.toggle('has-pending', !!on);
    if (!on) return;
    const names = [...(d.cold_fields || []), ...(d.hot_fields || [])].map(x => (F[KEY_OF[x]] || { l: x }).l), many = names.length > 4;
    setText($('pending-text'), (many ? names.length + ' settings' : list(names)) + ' changed. ' + (d.can_hot_reload ? 'The server can take this without a restart.' : 'The model has to load again to use this.'));
    $('pending-text').title = names.join(', ');
    setText($('btn-apply'), d.can_hot_reload ? 'Apply now' : 'Restart to apply');
  }

  /* ------------------------------------------------------------ Everything from STATE */
  function render() {
    if (!STATE) return;
    renderMode(); renderSentence(); syncFields(); renderVram(); renderSetups(); renderPending(); renderRocm(); renderFirst(); renderError();
    const th = STATE.model_caps || {}, thOn = !!(th.supports_thinking || th.supports_reasoning_effort);
    $$('[data-group-id="thinking"], [data-to="thinking"]').forEach(e => e.classList.toggle('gone', !thOn));
    setText($('plan'), STATE.plan_summary || '');
    const pl = $('pop').querySelector('.plan'); if (pl) setText(pl, STATE.plan_summary || '');
    refreshCli();
  }
  async function refreshCli() {
    if (view !== 'tuning') return;
    try { setText($('cli'), (await api('/api/cli')).cli || ''); } catch (_) {}
  }
  async function reload() { try { STATE = await api('/api/state'); render(); } catch (_) {} }
  async function loadModels() { try { MODELS = await api('/api/models'); if (STATE) { renderSentence(); syncFields(); renderFirst(); renderCounts(); refillFiles(); } } catch (_) {} }
  function refillFiles() {
    const box = popKind && { model: 'model_path', drafter: 'draft_path', vision: 'mmproj_path' }[popKind];
    if (box) { const f = $('pop').querySelector('.files'), at = document.activeElement && document.activeElement.dataset.val; f.innerHTML = fileRows(box, popKind === 'model'); if (at !== undefined) { const b = $$('.file', f).find(x => x.dataset.val === at); if (b) b.focus(); } }
  }
  function renderCounts() {
    const n = ['models', 'drafters', 'mmprojs', 'vocabs'].reduce((s, k) => s + (MODELS[k] || []).length, 0);
    setText($('scan-count'), TELE && TELE.models_scanning ? 'Scanning…' : n + ' files found');
  }

  /* ---- First run ---- */
  const vramAll = () => gpuList().reduce((s, g) => s + num(g.vram_total_mib), 0);
  function rig() {
    const g = gpuList().map(x => x.name.replace(/^AMD |Radeon /g, '')), n = g.length === 2 && g[0] === g[1] ? 'two ' + g[0] + ' cards' : list(g);
    return n || 'computer';
  }
  function renderFirst() {
    if (mode !== 'first') return;
    const n = (MODELS.models || []).length, dirs = (SETTINGS && SETTINGS.scan_dirs) || [];
    setText($('first-sub'), (n ? n + (n === 1 ? ' model' : ' models') + ' found in ' + list(dirs) + '. Pick one and the launcher works out settings for your ' + rig() + '.'
      : dirs.length ? 'Looked in ' + list(dirs) + '. Add the folder where you keep .gguf files, or pick one file.' : 'Add the folder where you keep .gguf files, or pick one file.'));
    const all = vramAll(), big = Math.max(all, ...(MODELS.models || []).map(m => num(m.total_bytes) / 1048576));
    setHtml($('first-list'), (n && all ? '<p class="scale">File size against your ' + gib(all).replace('.0', '') + ' GiB of GPU memory</p>' : '') + fileRows('model_path', true, all ? { all, big } : null));
  }

  /* ---- Error ---- */
  function renderError() {
    if (mode !== 'error') return;
    const e = (TELE && TELE.last_error) || '', oom = /memory|alloc|oom/i.test(e);
    setText($('err-title'), oom ? 'Not enough GPU memory' : 'The server stopped');
    setText($('err-sub'), (e ? 'The server reported “' + e + '”. ' : 'The server closed while loading. ') + (oom ? 'A shorter context, smaller KV types or a smaller file will help.' : 'The last lines of the log usually say why.'));
    setHtml($('err-fixes'), oom ? fixes() : '');
  }

  /* ---- ROCm ---- */
  function renderRocm() {
    const r = STATE.rocm || {}, st = (UPDATE && UPDATE.rocm_state) || r.download_state || {}, busy = st.phase === 'downloading' || st.phase === 'applying' || st.phase === 'verifying';
    const pct = st.total_bytes > 0 ? clamp(st.downloaded_bytes / st.total_bytes * 100, 0, 100) : 0;
    setText($('rocm-text'), (st.phase === 'error' && st.message ? st.message : (r.error || 'The runtime was not found.')) + ' The launcher can download the right build for your card' + (r.gpu_family ? ' (' + r.gpu_family + ')' : '') + ', or use a copy you already have.');
    $('rocm-text').hidden = $('rocm-acts').hidden = busy;
    $('rocm-prog').hidden = !busy;
    setText($('rocm-pct'), String(Math.floor(pct)));
    const line = (st.message || '') + (st.phase === 'downloading' && st.total_bytes ? ', ' + bytes(st.downloaded_bytes) + ' of ' + bytes(st.total_bytes) + (st.speed_bps > 0 ? ' at ' + mbs(st.speed_bps) : '') : '');
    setText($('rocm-prog-text'), line);
    const turned = busy !== rocmPct >= 0;
    rocmPct = busy ? pct : -1;
    if (turned && mode === 'rocm') { renderMode(); renderSentence(); }
    setHtml($('rocm2-state'), busy ? esc(line) : r.available ? 'ROCm is ready.<small class="mono">' + esc(r.detected_dir || '') + '</small>' : '<b class="bad">ROCm is missing.</b><small>' + esc(r.error || '') + '</small>');
    $('rocm2-prog').hidden = !busy;
    $('rocm2-prog').firstElementChild.style.width = pct + '%';
    $('btn-rocm2-auto').disabled = busy;
    renderHomeBand();
  }
  let rocmPct = -1;

  /* ---- The band on the horizon says the one thing that matters in each mode ---- */
  let idleVram = 0;
  function loadProgress() {
    const est = STATE.vram_estimate || {}, g = gpuList()[0], want = num(est.total_vram_mib);
    const got = g ? clamp(num(g.vram_used_mib) - idleVram, 0, want || Infinity) : 0;
    return { got, want, pct: want ? got / want * 100 : 0 };
  }
  function renderHomeBand() {
    const el = $('band-home');
    if (mode === 'stopped' || mode === 'stopping') return vramBand(el, STATE.vram_estimate);
    const pct = mode === 'loading' ? loadProgress().pct : mode === 'rocm' ? rocmPct : -1;
    el.className = 'band' + (pct >= 0 ? ' fill' : mode === 'error' ? ' err' : ' none');
    if (pct < 0) return setHtml(el, '');
    if (!el.querySelector('.p')) { el._h = ''; el.innerHTML = '<i class="p" style="width:0"></i>'; }
    el.firstElementChild.style.width = pct.toFixed(1) + '%';
  }

  /* ------------------------------------------------------------ Telemetry */
  const gpuList = () => { const a = ((TELE && TELE.hw) || {}).gpus || [], d = a.filter(g => g.is_discrete); return d.length ? d : a.filter(g => g.is_amd); };
  let lastRun = '', modelsRev = -1, vramRev = -1;
  /* With one reply in progress, its row, its bar and the big number are the same measurement */
  function settle(d) {
    const a = (d && d.active_requests) || [], inf = (d && d.inference) || {};
    if (a.length === 1 && a[0].phase === 'decode' && inf.is_live_tg && inf.current_tg_tps > 0) a[0].tg_tps = inf.current_tg_tps;
    return d;
  }
  async function pollTelemetry() {
    let d;
    try { d = await api('/api/telemetry'); } catch (_) { return; }
    TELE = settle(d);
    if (!STATE) return;
    if (d.vram_estimate && d.vram_estimate_revision !== vramRev) { vramRev = d.vram_estimate_revision; STATE.vram_estimate = d.vram_estimate; renderVram(); }
    if (d.models_revision !== modelsRev) { modelsRev = d.models_revision; loadModels(); }
    const key = d.server_running + '|' + (READY.test(d.phase) ? 'ready' : d.phase);
    if (key !== lastRun) { const first = !lastRun; lastRun = key; if (!first && !transition) reload(); }
    const was = mode;
    renderMode();
    if (was !== mode) { renderSentence(); renderError(); renderFirst(); renderPending(); renderVram(); renderCounts(); }
    if (!d.server_running && gpuList()[0]) idleVram = num(gpuList()[0].vram_used_mib);
    if (mode === 'loading') {
      const p = loadProgress(), rd = num((d.hw || {}).disk_read_bps);
      setText($('load-num'), gib(p.got));
      setText($('load-sub'), (p.want ? 'of about ' + gib(p.want) + ' GiB loaded into ' + (num((STATE.vram_estimate || {}).world_size) > 1 ? 'each GPU' : 'the GPU') : 'in GPU memory') + (rd > 2e7 ? ', reading ' + mbs(rd) + ' from disk' : ''));
      renderHomeBand();
    }
    if (mode === 'live') renderLive();
    if (view === 'requests') { drawChart($('chart-req')); renderTable('all', 80); }
    renderHardware();
  }

  function renderLive() {
    const inf = TELE.inference || {}, act = TELE.active_requests || [];
    setText($('hero-num'), speed(inf.current_tg_tps));
    const dec = act.filter(r => r.phase === 'decode').length, pre = act.length - dec;
    setText($('hero-sub'), act.length > 1 ? [dec && 'writing ' + dec, pre && 'reading ' + pre].filter(Boolean).join(', ').replace(/^./, c => c.toUpperCase()) + ' at once'
      : inf.is_live_tg ? 'Writing, ' + int(inf.live_gen_tokens) + ' tokens so far' : inf.is_live_pp ? 'Reading the prompt, ' + Math.round(num(inf.live_prompt_progress) * 100) + '%'
      : inf.current_tg_tps > 0 ? 'Speed of the last reply' : 'No replies yet');
    setText($('mini-pp'), num(inf.current_pp_tps) > 0 ? speed(inf.current_pp_tps) + ' t/s' : '–');
    $('row-draft').hidden = !STATE.config.draft_path && !inf.has_draft_stats;
    setText($('mini-draft'), inf.has_draft_stats ? num(inf.last_draft_acc_pct).toFixed(0) + '%' + (inf.last_draft_mean_len > 0 ? ', ' + num(inf.last_draft_mean_len).toFixed(1) + ' per step' : '') : '–');
    $('row-moe').hidden = !inf.has_moe_stats;
    setText($('mini-moe'), inf.has_moe_stats ? num(inf.moe_hit_pct).toFixed(1) + '%' : '–');
    $('row-moe').title = inf.has_moe_stats ? inf.moe_pool_used + ' of ' + inf.moe_pool_cap + ' slots in use' : '';
    if (view === 'home') { drawChart($('chart-home')); renderTable('home', homeRows()); }
  }
  const homeRows = () => clamp(Math.floor((innerHeight - 640) / 34), 4, 14);

  /* ---- Request chart: one stem per reply, height is decode speed ---- */
  const niceTop = v => { const p = Math.pow(10, Math.floor(Math.log10(v))); return [1, 1.5, 2, 3, 4, 5, 6, 8, 10].map(m => m * p).find(x => x >= v) || v; };
  function reqLine(r) {
    return r.timestamp + '   prompt ' + int(r.prompt_tokens) + ' at ' + speed(r.pp_tps) + ' t/s   reply ' + int(r.gen_tokens) + ' at ' + speed(r.tg_tps) + ' t/s   ' + (num(r.total_ms) / 1000).toFixed(1) + ' s in total';
  }
  function drawChart(el) {
    if (!el || !el.clientWidth || !TELE) return;
    if (!el.firstElementChild) {
      el.innerHTML = '<p class="read"></p><div class="plot"><span class="g g1"><em></em></span><span class="g g2"><em></em></span><div class="stems past"></div><div class="stems now"></div></div>';
      el.addEventListener('mouseover', e => { const b = e.target.closest('.b[data-i]'); el._hover = b ? Number(b.dataset.i) : -1; readout(el); });
      el.addEventListener('mouseleave', () => { el._hover = -1; readout(el); });
      el._hover = -1;
    }
    const plot = el.querySelector('.plot'), act = running() ? TELE.active_requests || [] : [], all = (TELE.recent_requests || []).slice(0, 80);
    const w = plot.clientWidth - 40, pitch = clamp(w / Math.max(1, all.length + act.length), 11, 22), room = Math.max(1, Math.floor(w / pitch) - act.length);
    const rec = all.slice(0, room).reverse(), live = act.map(r => (r.phase === 'decode' ? num(r.tg_tps) : 0));
    const top = niceTop(Math.max(20, ...rec.map(r => num(r.tg_tps)), ...live));
    const sig = top + '|' + Math.round(pitch) + '|' + rec.length + '|' + (rec.length ? rec[rec.length - 1].timestamp + rec[rec.length - 1].gen_tokens : '');
    el._rec = rec;
    plot.style.setProperty('--pitch', pitch.toFixed(2) + 'px');
    if (el._sig !== sig) {
      el._sig = sig;
      el.querySelector('.past').innerHTML = rec.map((r, i) => '<span class="b" data-i="' + i + '"><i style="height:' + clamp(num(r.tg_tps) / top * 100, 1, 100).toFixed(1) + '%"></i></span>').join('');
      setText(el.querySelector('.g1 em'), int(top)); setText(el.querySelector('.g2 em'), int(top / 2));
      el._hover = -1;
    }
    const now = el.querySelector('.now');
    while (now.childElementCount < act.length) now.insertAdjacentHTML('beforeend', '<span class="b"><i></i></span>');
    while (now.childElementCount > act.length) now.lastElementChild.remove();
    act.forEach((r, i) => {
      const b = now.children[i], pre = r.phase !== 'decode';
      b.className = 'b ' + (pre ? 'pre' : 'dec');
      b.firstElementChild.style.height = (pre ? clamp(num(r.prompt_progress) * 100, 2, 100) : clamp(live[i] / top * 100, 2, 100)).toFixed(1) + '%';
    });
    readout(el);
  }
  function readout(el) {
    const rec = el._rec || [], r = rec[el._hover];
    if (r) return setText(el.querySelector('.read'), reqLine(r));
    const v = rec.map(x => num(x.tg_tps)).filter(x => x > 0).sort((a, b) => a - b);
    setText(el.querySelector('.read'), v.length ? 'Decode speed of the last ' + rec.length + (rec.length === 1 ? ' reply' : ' replies') + ', median ' + speed(v[v.length >> 1]) + ' t/s' : 'Each reply will stand here, as tall as it was fast');
  }

  /* ---- Request table ---- */
  const TH = '<tr><th>Time</th><th>Prompt tokens</th><th>Prefill t/s</th><th>Reply tokens</th><th>Decode t/s</th><th>Drafts accepted</th><th>Total</th></tr>';
  const pics = r => { const n = r.vision_images > 0 ? r.vision_images : r.has_vision ? 1 : 0; return n ? '<span class="pic">' + n + (n > 1 ? ' images' : ' image') + '</span>' : ''; };
  function renderTable(where, max) {
    const act = running() ? TELE.active_requests || [] : [], rec = (TELE.recent_requests || []).slice(0, Math.max(0, max - act.length)), dash = '<span class="muted">–</span>';
    const live = $('req-live-' + where), done = $('req-done-' + where), head = done.parentElement.tHead;
    setHtml(head, TH);
    setHtml(live, act.map(r => {
      const pre = r.phase !== 'decode';
      return '<tr class="live"><td>' + esc(r.timestamp) + '<span class="ph ' + (pre ? 'pre' : 'dec') + '">' + (pre ? 'reading' : 'writing') + '</span>' + pics(r) + '</td><td>' + (pre && r.prompt_total ? int(r.prompt_tokens) + ' of ' + int(r.prompt_total) : int(r.prompt_tokens || r.prompt_total)) + '</td><td>' + (r.pp_tps > 0 ? speed(r.pp_tps) : dash) + '</td><td>' + (pre ? dash : int(r.gen_tokens)) + '</td><td>' + (!pre && r.tg_tps > 0 ? '<b>' + speed(r.tg_tps) + '</b>' : dash) + '</td><td>' + dash + '</td><td>' + (num(r.elapsed_ms) / 1000).toFixed(1) + ' s</td></tr>';
    }).join(''));
    const sig = rec.length + '|' + (rec[0] ? rec[0].timestamp + rec[0].gen_tokens : '');
    if (done._sig !== sig) {
      done._sig = sig;
      done.innerHTML = rec.map(r => '<tr><td>' + esc(r.timestamp) + pics(r) + '</td><td>' + int(r.prompt_tokens) + '</td><td>' + speed(r.pp_tps) + '</td><td>' + int(r.gen_tokens) + '</td><td><b>' + (r.gen_tokens > 1 ? speed(r.tg_tps) : '–') + '</b></td><td>' + (r.has_draft ? num(r.draft_acc_pct).toFixed(0) + '%' + (r.draft_mean_len > 0 ? ' <span class="muted">' + num(r.draft_mean_len).toFixed(1) + '/step</span>' : '') : dash) + '</td><td>' + (num(r.total_ms) / 1000).toFixed(1) + ' s</td></tr>').join('');
    }
    if (where === 'all') { const none = !act.length && !rec.length; $('req-empty').hidden = !none; $('req-table').hidden = none; }
    else { if (!act.length && !rec.length) setHtml(live, '<tr><td colspan="7" class="muted">Nothing yet. Open the chat, or point an app at ' + esc(TELE.listening_url || STATE.config.host + ':' + STATE.config.port) + '.</td></tr>'); setText($('req-more'), 'See all ' + (TELE.recent_requests || []).length); }
  }

  /* ---- Hardware strip ---- */
  const N = 90, gpuHist = [];
  let hwSig = '', wearUntil = 0;
  function spark(svg, series, max) {
    let h = '';
    series.forEach((a, k) => {
      if (!a || a.length < 2) return;
      const pts = a.slice(-N).map((v, i, arr) => [(N - arr.length + i) / (N - 1) * 100, 38 - clamp(num(v) / max, 0, 1) * 36]);
      const line = pts.map(p => p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join('L');
      if (!k) h += '<path class="a" d="M' + pts[0][0].toFixed(1) + ' 40L' + line + 'L100 40Z"/>';
      h += '<path class="l' + k + '" d="M' + line + '"/>';
    });
    svg.innerHTML = h;
  }
  function renderHardware() {
    const hw = TELE.hw || {}, H = hw.history || {}, inf = TELE.inference || {}, gpus = gpuList(), on = !!TELE.server_running, box = $('hw');
    const sig = gpus.map(g => g.name).join('|') + hw.has_disk;
    if (sig !== hwSig) {
      hwSig = sig;
      const col = (id, t, n) => '<div class="hc" id="hc-' + id + '"><h3 title="' + esc(t + ' ' + n) + '">' + esc(t) + '<span class="hn">' + esc(n) + '</span></h3><svg viewBox="0 0 100 40" preserveAspectRatio="none" aria-hidden="true"></svg><p class="hv"></p><p class="hs"></p></div>';
      box.innerHTML = gpus.map((g, i) => col('g' + i, gpus.length > 1 ? 'GPU ' + i : 'GPU', g.name.replace(/^AMD |Radeon /g, ''))).join('') + col('ram', 'Memory', gib(hw.ram_total_mib).replace('.0', '') + ' GiB') + col('cpu', 'Processor', '') + (hw.has_disk ? col('disk', 'Disk', '') : '');
      gpuHist.length = 0;
      gpus.forEach((g, i) => gpuHist.push(i ? [] : (H.gpu || []).slice()));
    }
    gpus.forEach((g, i) => { gpuHist[i].push(num(g.gpu_util_pct)); if (gpuHist[i].length > N) gpuHist[i].shift(); });
    if (view !== 'home' || mode === 'first') return;
    const put = (id, v, s, series, max) => { const c = $('hc-' + id); setHtml(c.querySelector('.hv'), v); setHtml(c.querySelector('.hs'), s); spark(c.querySelector('svg'), series, max); };
    gpus.forEach((g, i) => {
      put('g' + i, '<b>' + num(g.gpu_util_pct).toFixed(0) + '%</b> busy', '<span class="meter"><i style="width:' + clamp(num(g.vram_pct), 0, 100) + '%"></i></span>' + gib(g.vram_used_mib) + ' of ' + gib(g.vram_total_mib).replace('.0', '') + ' GiB', [i ? gpuHist[i] : H.gpu], 100);
    });
    const arena = on ? num(inf.arena_alloc_mib) : 0, eng = on ? num(hw.engine_ram_mib) : 0, tot = num(hw.ram_total_mib) || 1;
    const part = arena || eng;
    put('ram', '<b>' + gib(hw.ram_used_mib) + '</b> GiB used', '<span class="meter two"><i style="width:' + clamp(num(hw.ram_pct), 0, 100) + '%"></i><i class="in" style="width:' + clamp(part / tot * 100, 0, 100) + '%"></i></span>' +
      (arena ? 'Arena ' + gib(arena) + ' GiB' + (inf.arena_used_mib > 0 ? ', ' + gib(inf.arena_used_mib) + ' used' : '') + (inf.arena_pinned_mib > 0 && inf.arena_pinned_mib < arena ? ', ' + gib(inf.arena_pinned_mib) + ' pinned' : '') : eng ? 'Engine ' + gib(eng) + ' GiB' : 'Engine stopped'), [H.ram, arena ? H.arena : null], 100);
    $('hc-ram').title = arena && inf.arena_slots ? inf.arena_slots + ' arena slots' : '';
    put('cpu', '<b>' + num(hw.cpu_pct).toFixed(0) + '%</b> busy', '', [H.cpu], 100);
    if (hw.has_disk) {
      const wr = Math.max(num(hw.disk_write_bps), num(hw.disk_hot_write_bps)), high = wr >= 50e6, warm = wr >= 20e6;
      put('disk', '<b>' + mbs(hw.disk_read_bps).replace(' ', '</b> ') + ' read', '<span class="' + (warm ? 'bad' : '') + '">' + mbs(wr) + ' write</span>', [H.disk_r, H.disk_w], Math.max(100, ...(H.disk_r || [0]), ...(H.disk_w || [0])));
      if (high) wearUntil = Date.now() + 10000;
      const w = $('wear');
      w.hidden = Date.now() > wearUntil;
      if (high) setText(w, 'Writing ' + mbs(wr) + (hw.disk_hot_write_dev ? ' to ' + hw.disk_hot_write_dev.replace(/^([A-Z]):\\?$/i, 'drive $1') : '') + '. Sustained writes like this wear out an SSD, and usually mean RAM is full and the system is swapping. A smaller model or context would stop it.');
    }
  }

  /* ------------------------------------------------------------ Log */
  let logSeq = 0;
  const LOG = [], BADLINE = /\b(error|failed|fatal|exception|out of memory)\b|OutOfMemory|exited with code [1-9]/i;
  async function pollLogs() {
    let r;
    try { r = await api('/api/logs?since=' + logSeq); } catch (_) { return; }
    if (!r.lines || !r.lines.length) return;
    logSeq = r.last_seq;
    const box = $('log'), frag = document.createDocumentFragment();
    for (const l of r.lines) { LOG.push(l.text); const d = document.createElement('div'); d.textContent = l.text; if (BADLINE.test(l.text)) d.className = 'bad'; frag.append(d); }
    if (LOG.length > 2000) LOG.splice(0, LOG.length - 2000);
    box.append(frag);
    while (box.childElementCount > 2000) box.firstElementChild.remove();
    if ($('chk-autoscroll').checked) box.scrollTop = box.scrollHeight;
    logInfo();
  }
  function logInfo() {
    setText($('log-count'), int(LOG.length) + ' lines');
    setHtml($('tail-load'), LOG.slice(-6).map(t => '<div>' + esc(t) + '</div>').join(''));
    setHtml($('tail-err'), LOG.slice(-8).map(t => '<div' + (BADLINE.test(t) ? ' class="bad"' : '') + '>' + esc(t) + '</div>').join(''));
  }

  /* ------------------------------------------------------------ Updates */
  let stripLater = false;
  async function pollUpdate() {
    try { UPDATE = await api('/api/update'); } catch (_) { return; }
    const i = UPDATE.info || {}, st = UPDATE.state || {}, busy = ['downloading', 'verifying', 'applying', 'restarting'].includes(st.phase), avail = !!(i.checked && i.update_available);
    const pct = st.total_bytes > 0 ? clamp(st.downloaded_bytes / st.total_bytes * 100, 0, 100) : 0, ver = i.remote_tag || i.remote_short_commit || '';
    const line = (st.message || 'Updating') + (st.speed_bps > 0 ? ', ' + bytes(st.downloaded_bytes) + ' of ' + bytes(st.total_bytes) + ' at ' + mbs(st.speed_bps) : '');
    $('update-dot').hidden = !avail;
    $('strip-update').hidden = (view === 'preferences' && pref === 'updates') || !(busy || (avail && !stripLater));
    setText($('strip-update-text'), busy ? line : 'Version ' + ver + ' is out. ' + (i.notes || '') + (i.asset_size ? ' ' + bytes(i.asset_size) + '.' : ''));
    $('strip-prog').hidden = !busy; $('strip-prog').firstElementChild.style.width = pct + '%';
    $('btn-strip-update').parentElement.hidden = busy;
    const cur = (i.current_short_commit || '').toLowerCase(), rem = (i.remote_short_commit || '').toLowerCase(), same = cur && rem && (cur.startsWith(rem) || rem.startsWith(cur));
    setHtml($('upd-state'), i.error ? '<b class="bad">' + esc(i.error) + '</b>' : busy ? esc(line) : avail ? 'Version ' + esc(ver) + ' is ready to install.<small>' + esc((i.notes || '') + (i.remote_built_at ? ' Built ' + i.remote_built_at.slice(0, 10) + '.' : '') + (i.asset_size ? ' ' + bytes(i.asset_size) + ' to download.' : '')) + '</small>'
      : !i.checked ? 'Not checked yet.' : same || !i.remote_tag ? 'You have the latest version' + (i.remote_tag ? ', ' + esc(i.remote_tag) : '') + '.' : 'Your build is newer than the latest release, ' + esc(i.remote_tag) + '.');
    $('upd-prog').hidden = !busy; $('upd-prog').firstElementChild.style.width = pct + '%';
    $('btn-upd-apply').hidden = !avail || busy;
    $('btn-upd-check').disabled = busy;
    $('btn-upd-back').disabled = !i.can_rollback || busy;
    setText($('upd-build'), (i.current_short_commit || 'unknown') + (i.current_date ? ', built ' + i.current_date.slice(0, 10) : ''));
    const done = (UPDATE.rocm_state || {}).phase === 'done';
    if (STATE) { if (done && !STATE.rocm.available) { await reload(); refreshPrefs(); } else if (mode === 'rocm' || view === 'preferences') renderRocm(); }
  }

  /* ------------------------------------------------------------ Look */
  const LOOKS = [['day', 'Day', 'Pale sky, gold for what is live'], ['night', 'Night', 'Deep blue, the same gold'], ['system', 'Match system', 'Day or Night, following your desktop']];
  const darkMq = matchMedia('(prefers-color-scheme: dark)');
  let look = 'day';
  function applyLook(id, save) {
    look = LOOKS.some(l => l[0] === id) ? id : 'day';
    document.documentElement.dataset.look = look === 'system' ? (darkMq.matches ? 'night' : 'day') : look;
    try { localStorage.setItem('valinor-theme', look); } catch (_) {}
    if (save) { if (SETTINGS) SETTINGS.theme = look; post('/api/settings', { theme: look }).catch(() => {}); }
    $$('[data-look-id]').forEach(b => { const on = b.dataset.lookId === look; b.setAttribute('aria-checked', String(on)); b.tabIndex = on ? 0 : -1; });
  }
  const stems = [22, 34, 28, 40, 31, 37, 26];
  const lookArt = c => '<svg viewBox="0 0 200 112" class="art art-' + c + '" aria-hidden="true"><rect class="s" width="200" height="66"/><rect class="g" y="66" width="200" height="46"/>' + stems.map((h, i) => '<rect class="' + (i === 6 ? 'n' : 'p') + '" x="' + (100 + i * 12) + '" y="' + (66 - h) + '" width="6" height="' + h + '"/>').join('') + '<rect class="t" x="18" y="16" width="64" height="5"/><rect class="t" x="18" y="27" width="46" height="5"/><rect class="u" x="18" y="80" width="44" height="4"/><rect class="u" x="78" y="80" width="44" height="4"/><rect class="u" x="138" y="80" width="44" height="4"/></svg>';

  /* ------------------------------------------------------------ Preferences */
  const PREF = { look: ['Look', 'How the launcher is drawn.'], folders: ['Model folders', 'Where the launcher looks for model files.'], keys: ['API keys', 'Who may talk to the server.'], updates: ['Updates', 'New versions of the launcher and the engines it ships.'], rocm: ['ROCm', 'The AMD runtime that everything runs on.'], engine: ['Engine and reload', 'Which server runs the model, and how it takes changes.'] };
  let pref = 'look', editKey = '';
  function showPref(id) {
    pref = PREF[id] ? id : 'look';
    editKey = '';
    setText($('pref-title'), PREF[pref][0]); setText($('pref-sub'), PREF[pref][1]);
    $$('[data-pane]').forEach(p => { p.hidden = p.dataset.pane !== pref; });
    $$('[data-pref]').forEach(b => { if (b.dataset.pref === pref) b.setAttribute('aria-current', 'true'); else b.removeAttribute('aria-current'); });
    refreshPrefs();
  }
  async function refreshPrefs() {
    try { [SETTINGS, KEYS] = await Promise.all([api('/api/settings'), api('/api/api-keys')]); } catch (_) { return; }
    renderPrefs(); renderKeys();
    if (!$('ak-key').value) newKey();
    pollUpdate();
  }
  const setIdle = (id, v) => { if (document.activeElement !== $(id)) $(id).value = v; };
  function renderPrefs() {
    if (!SETTINGS) return;
    const dirs = SETTINGS.scan_dirs || [];
    setHtml($('scan-list'), dirs.length ? dirs.map((d, i) => '<li><span class="mono cut" title="' + esc(d) + '">' + esc(d) + '</span><button type="button" class="link" data-rm-dir="' + i + '" aria-label="Remove ' + esc(d) + '">Remove</button></li>').join('') : '<li class="muted">No folders yet.</li>');
    renderCounts();
    $('upd-auto').checked = !!SETTINGS.auto_check_updates;
    setIdle('upd-repo', SETTINGS.update_repo || '');
    setIdle('rocm-dir', SETTINGS.rocm_dir || '');
    $('set-hot').checked = !!SETTINGS.enable_hot_reload;
    $('wrap-memd').hidden = !STATE || STATE.platform !== 'linux';
    $('set-memd').checked = !!SETTINGS.use_memd;
    setIdle('set-memd-sock', SETTINGS.memd_socket || '');
    setText($('pref-foot'), 'Preferences are stored in ' + (SETTINGS.config_dir || 'the launcher folder'));
  }
  function renderKeys() {
    const ks = KEYS.keys || [], full = $('ak-show').checked;
    $('ak-require').checked = !!KEYS.require_auth;
    setText($('ak-state'), KEYS.auth_active ? KEYS.active_count + (KEYS.active_count === 1 ? ' key works right now.' : ' keys work right now.') : KEYS.require_auth ? 'There is no active key, so the server is still open to anyone who can reach it.' : 'Off. Anyone who can reach the server can use it.');
    $('ak-show-wrap').hidden = !ks.length;
    setHtml($('ak-list'), ks.length ? ks.map(k => '<li class="' + (k.enabled ? '' : 'off') + '">' + (editKey === k.id
      ? '<form class="inline" data-rename="' + esc(k.id) + '"><input type="text" value="' + esc(k.name) + '" maxlength="120" aria-label="Name"><button type="submit" class="btn sm">Save</button><button type="button" class="link" data-ak="cancel">Cancel</button></form>'
      : '<span class="k-n"><b title="' + esc(k.name) + '">' + esc(k.name) + '</b><small>Added ' + esc((k.created_at || '').slice(0, 10)) + '</small></span><button type="button" class="k-k mono" data-ak="copy" data-id="' + esc(k.id) + '" title="Copy this key">' + esc(full ? k.key : k.masked_key) + '</button>' +
        '<button type="button" class="link" data-ak="rename" data-id="' + esc(k.id) + '">Rename</button><button type="button" class="link" data-ak="delete" data-id="' + esc(k.id) + '">Delete</button><label class="sw" title="' + (k.enabled ? 'Active' : 'Disabled') + '"><input type="checkbox" role="switch" data-ak-on="' + esc(k.id) + '" aria-label="' + esc(k.name) + ' is active"' + (k.enabled ? ' checked' : '') + '></label>') + '</li>').join('')
      : '<li class="muted">No keys yet.</li>');
    $$('[data-ak-on]').forEach(c => { const k = ks.find(x => x.id === c.dataset.akOn); if (k) c.checked = k.enabled; });
    const e = $('ak-list').querySelector('[data-rename] input');
    if (e && document.activeElement !== e) { e.focus(); e.select(); }
  }
  async function newKey() { const r = await post('/api/api-keys/generate'); if (r.ok) $('ak-key').value = r.key; }
  function keysDone(r, msg) {
    if (!r.ok) { toast(r.error || 'That did not work', true); renderKeys(); return false; }
    if (r.api_keys) KEYS = r.api_keys;
    if (r.state) { STATE = r.state; render(); }
    renderKeys(); if (msg) toast(msg);
    return true;
  }
  async function copyKey(id, msg) { const r = await post('/api/api-keys/copy', { id }); if (r.ok) copy(r.key, msg || 'Copied the key for ' + r.name); else toast(r.error || 'Could not copy the key', true); }
  async function saveSettings(b) { const r = await post('/api/settings', b); if (r.settings) SETTINGS = r.settings; if (r.state) STATE = r.state; render(); renderPrefs(); return r; }
  async function addDir(d) { if (!d) return; await saveSettings({ scan_dirs: [...((SETTINGS && SETTINGS.scan_dirs) || []), d] }); await loadModels(); toast('Added ' + d); }

  /* ------------------------------------------------------------ Views */
  function go(v, group) {
    if (!$('view-' + v)) v = 'home';
    closePop(false);
    const same = v === view;
    view = v;
    document.body.dataset.view = v;
    $$('.view').forEach(s => { s.hidden = s.id !== 'view-' + v; });
    $$('#nav [data-go]').forEach(b => { if (b.dataset.go === v) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current'); });
    const hash = '#' + v + (v === 'preferences' && group ? '/' + group : '');
    if (location.hash !== hash) history.replaceState(null, '', v === 'home' ? location.pathname + location.search : hash);
    if (!same) scrollTo(0, 0);
    if (v === 'preferences') showPref(group || pref);
    else if (UPDATE) pollUpdate();
    if (v === 'tuning') { refreshCli(); if (group) requestAnimationFrame(() => jump(group)); else spy(); }
    if (v === 'log' && $('chk-autoscroll').checked) $('log').scrollTop = $('log').scrollHeight;
    if (STATE) { renderMode(); if (TELE) { if (mode === 'live') renderLive(); if (v === 'requests') { drawChart($('chart-req')); renderTable('all', 80); } renderHardware(); } }
  }
  const topGap = () => $('view-tuning').querySelector('.sky').getBoundingClientRect().bottom + 24;
  function jump(id) {
    const s = document.querySelector('[data-group-id="' + id + '"]');
    const g = GROUPS.find(x => x[0] === id);
    if (g && g[2][0]) setHtml($('tune-note'), noteHtml(g[2][0]));
    if (s) scrollTo({ top: s.getBoundingClientRect().top + scrollY - topGap(), behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
  }
  function spy() {
    if (view !== 'tuning') return;
    const gap = topGap() + 40, secs = $$('#tune-fields > section').filter(s => s.offsetParent);
    let cur = secs[0];
    for (const s of secs) if (s.getBoundingClientRect().top <= gap) cur = s;
    if (innerHeight + scrollY >= document.documentElement.scrollHeight - 4) cur = secs[secs.length - 1];
    $$('#tune-nav [data-to]').forEach(b => { if (cur && b.dataset.to === cur.dataset.groupId) b.setAttribute('aria-current', 'true'); else b.removeAttribute('aria-current'); });
  }
  function find(q) {
    q = q.trim().toLowerCase();
    let any = false;
    for (const s of $$('#tune-fields > section')) {
      let hit = !q;
      for (const f of $$('.f', s)) {
        const d = F[f.dataset.key], tip = tipOf(f.dataset.key) || {}, ok = !q || (d.l + ' ' + d.f + ' ' + d.d + ' ' + (tip.title || '')).toLowerCase().includes(q);
        f.classList.toggle('miss', !ok); hit = hit || (ok && !f.classList.contains('gone'));
      }
      if (s.dataset.groupId === 'command') hit = !q || 'command line cli'.includes(q);
      s.classList.toggle('miss', !hit); any = any || hit;
    }
    $('tune-none').hidden = any;
    spy();
  }
  function buildTuning() {
    const extra = {
      files: '<p class="acts"><button type="button" class="btn sm" data-act="rescan">Rescan folders</button><button type="button" class="link" data-go="preferences" data-group="folders">Change folders</button></p>',
      engine: '<p class="help mono" id="plan"></p>',
      sampling: '<p class="acts"><button type="button" class="btn sm" data-act="reset-sampling">Clear all sampling settings</button></p>',
      command: '<pre class="cli" id="cli"></pre><p class="acts"><button type="button" class="btn sm" data-act="copy-cli">Copy command</button></p>'
    };
    const intro = { sampling: 'Leave a field empty to use the default shown in grey. Apps can still ask for their own values.', kernels: 'For comparing speeds and chasing bugs. A running server takes these without a restart.', command: 'This is exactly what the launcher will run.' };
    $('tune-fields').innerHTML = GROUPS.map(([id, t, keys]) => '<section data-group-id="' + id + '"><h2>' + t + '</h2>' + (intro[id] ? '<p class="help">' + intro[id] + '</p>' : '') + keys.map(k => field(k, 't')).join('') + (extra[id] || '') + '</section>').join('') + '<p class="empty" id="tune-none" hidden>No setting matches that.</p>';
    $('tune-nav').innerHTML = GROUPS.map(([id, t]) => '<button type="button" data-to="' + id + '">' + t + '</button>').join('');
    setHtml($('tune-note'), noteHtml('model_path') + '<p>Point at any setting, or tab to it, to read about it here.</p>');
    $('pref-engine').innerHTML = field('engine_mode', 'e');
    $('looks').innerHTML = LOOKS.map(([id, n, d]) => '<button type="button" role="radio" class="look" data-look-id="' + id + '">' + (id === 'system' ? '<span class="split">' + lookArt('day') + lookArt('night') + '</span>' : lookArt(id)) + '<b>' + n + '</b><small>' + d + '</small></button>').join('');
  }

  /* ------------------------------------------------------------ Actions */
  async function startStop() {
    if (transition) return;
    const stop = running();
    transition = stop ? 'stopping' : 'starting';
    render(); $('status').focus({ preventScroll: true });
    try {
      const r = await post('/api/server/' + (stop ? 'stop' : 'start'));
      if (!r.ok) toast(r.error || (stop ? 'The server did not stop' : 'The server did not start'), true);
    } catch (_) { toast('The launcher did not answer', true); }
    await finish();
  }
  async function finish() { try { TELE = settle(await api('/api/telemetry')); } catch (_) {} lastRun = ''; transition = ''; await reload(); if (TELE && mode === 'live') renderLive(); }
  async function applyPending() {
    const d = STATE.diff || {};
    if (d.can_hot_reload) {
      $('btn-apply').disabled = true;
      const r = await post('/api/server/hot-reload', { clear_kv: false, clear_prompt_cache: false });
      $('btn-apply').disabled = false;
      toast(r.ok ? 'Applied in ' + num(r.elapsed_ms).toFixed(0) + ' ms' : r.error || 'The change could not be applied', !r.ok);
      return reload();
    }
    transition = 'starting'; render();
    try { const r = await post('/api/server/restart'); if (!r.ok) toast(r.error || 'The server did not restart', true); } catch (_) { toast('The launcher did not answer', true); }
    finish();
  }
  async function loadSetup(name) {
    const r = await post('/api/profiles/load', { name });
    if (!r.ok) return toast(r.error || 'That setup could not be loaded', true);
    if (r.models) MODELS = r.models;
    STATE = r.state; closePop(true); render(); toast('Loaded ' + name);
  }
  async function browse(key) {
    const r = await post('/api/dialog/file', { title: 'Select ' + key, filter: F[key].filter });
    if (r.ok && r.path) { if (key === 'model_path') closePop(true); await patchConfig({ [key]: r.path }); await loadModels(); }
    else if (!r.has_gui) toast('No file window is available here. Add a model folder in Preferences instead.', true);
  }
  const pickFolder = async title => { const d = await post('/api/dialog/folder', { title }); return d.ok ? d.path : ''; };
  async function setRocm(dir) {
    const r = await post('/api/rocm/set', { dir });
    await reload(); refreshPrefs();
    toast(r.ok ? 'ROCm is ready' : r.rocm_error || 'No ROCm in that folder', !r.ok);
  }
  async function rocmDownload() { const r = await post('/api/rocm/download'); if (!r.ok) toast(r.error || 'The download did not start', true); await pollUpdate(); }
  async function applyUpdate() { const r = await post('/api/update/apply'); if (!r.ok) toast(r.error || 'The update did not start', true); pollUpdate(); }
  const ACT = {
    'rescan': async () => { toast('Scanning folders…'); const r = await post('/api/models/rescan'); if (r.models) { MODELS = r.models; render(); refillFiles(); renderCounts(); toast((MODELS.models || []).length + ' models found'); } },
    'add-folder': async () => addDir(await pickFolder('Add Local Model Folder')),
    'rocm-browse': async () => { const d = await pickFolder('Select AMD ROCm Folder'); if (d) setRocm(d); },
    'rocm-recheck': async () => { const r = await post('/api/rocm/recheck'); await reload(); refreshPrefs(); toast(r.ok ? 'ROCm is ready' : r.rocm_error || 'Still not found', !r.ok); },
    'rocm-guide': () => post('/api/open-url', { url: 'https://rocm.docs.amd.com/projects/install-on-' + (STATE && STATE.platform === 'linux' ? 'linux' : 'windows') + '/en/latest/' }),
    'save-setup': () => openPop('setups', $('btn-setups')),
    'reset-safe': async () => { const r = await post('/api/reset-defaults'); if (r.state) { STATE = r.state; render(); toast('Tuning is back to safe defaults'); } },
    'reset-sampling': () => { const p = {}; Object.keys(F).filter(k => k.startsWith('samp_')).forEach(k => { p[k] = ''; }); patchConfig(p, { recompute: false }).then(() => toast('Sampling settings cleared')); },
    'copy-cli': async () => copy((await post('/api/copy-cli')).cli || '', 'Copied the command'),
    'copy-url': () => copy(chatUrl(), 'Copied ' + chatUrl()),
    'keys': () => go('preferences', 'keys')
  };
  function chatUrl() {
    const c = STATE.config, h = !c.host || c.host === '0.0.0.0' || c.host === '::' ? '127.0.0.1' : c.host;
    return String((TELE && TELE.listening_url) || STATE.listening_url || 'http://' + h + ':' + c.port).replace(/^(https?:\/\/)(?:0\.0\.0\.0|\[::\]|::):/i, '$1127.0.0.1:');
  }

  /* ------------------------------------------------------------ Events */
  function bind() {
    document.addEventListener('change', e => { if (e.target.dataset && e.target.dataset.cfg) commit(e.target); });
    document.addEventListener('keydown', e => {
      const t = e.target;
      if (e.key === 'Escape') {
        if ($('dlg').open) return;
        if (editKey) { editKey = ''; renderKeys(); return; }
        if (popKind) { e.preventDefault(); closePop(true); }
        return;
      }
      if (t.matches && t.matches('.tok') && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); openPop(t.dataset.pop, t); }
      else if (e.key === 'Enter' && !e.isComposing && t.dataset && t.dataset.cfg && t.tagName === 'INPUT' && t.type !== 'checkbox') { e.preventDefault(); commit(t); }
      else if (t.matches && t.matches('.look') && /^Arrow/.test(e.key)) { e.preventDefault(); const b = $$('.look'), n = b[(b.indexOf(t) + (/(Right|Down)$/.test(e.key) ? 1 : b.length - 1)) % b.length]; applyLook(n.dataset.lookId, true); n.focus(); }
    });
    document.addEventListener('pointerdown', e => { if (popKind && !$('pop').contains(e.target) && !(popAnchor && popAnchor.contains(e.target)) && !$('dlg').contains(e.target)) closePop(false); });
    document.addEventListener('focusin', e => {
      if (popKind && !$('pop').contains(e.target) && !(popAnchor && popAnchor.contains(e.target)) && !$('dlg').contains(e.target) && e.target !== document.body) closePop(false);
      note(e);
    });
    document.addEventListener('mouseover', note);
    function note(e) {
      const f = e.target.closest && e.target.closest('.f, [data-pick]');
      if (!f || !tipOf(f.dataset.key || f.dataset.pick)) return;
      const box = f.closest('.pop') ? $('pop').querySelector('.pop-note') : f.closest('#view-tuning') ? $('tune-note') : null;
      if (box) setHtml(box, noteHtml(f.dataset.key || f.dataset.pick));
    }

    document.addEventListener('click', async e => {
      const t = e.target.closest('button, .tok');
      if (!t || t.disabled) return;
      const d = t.dataset;
      if (d.pop) return openPop(d.pop, t);
      if (d.go) return go(d.go, d.group);
      if (d.act) return ACT[d.act]();
      if (d.browse) return browse(d.browse);
      if (d.clear) return patchConfig({ [d.clear]: '' });
      if (d.pick) { const k = d.pick; if (k === 'model_path') closePop(true); return patchConfig({ [k]: d.val }); }
      if (d.ctx) return patchConfig({ n_ctx: Number(d.ctx) });
      if (d.fix) return patchConfig(d.fix === 'kv' ? { kv_type_k: 'q8_0', kv_type_v: 'q4_0' } : { [d.fix]: d.fix === 'n_ctx' ? Number(d.v) : d.v });
      if (d.setup) return loadSetup(d.setup);
      if (d.setupDel) {
        if (!await ask('Delete this setup?', '“' + d.setupDel + '” will be removed. The model files stay where they are.', 'Delete setup')) return;
        await post('/api/profiles/delete', { name: d.setupDel }); await reload(); return toast('Deleted ' + d.setupDel);
      }
      if (d.to) return jump(d.to);
      if (d.pref) return go('preferences', d.pref);
      if (d.lookId) return applyLook(d.lookId, true);
      if (d.rmDir) { await saveSettings({ scan_dirs: SETTINGS.scan_dirs.filter((_, i) => i !== Number(d.rmDir)) }); return loadModels(); }
      if (d.ak === 'cancel') { editKey = ''; return renderKeys(); }
      if (d.ak === 'copy') return copyKey(d.id);
      if (d.ak === 'rename') { editKey = d.id; return renderKeys(); }
      if (d.ak === 'delete') {
        const k = KEYS.keys.find(x => x.id === d.id);
        if (k && await ask('Delete the key for ' + k.name + '?', 'Anything that uses it loses access straight away. This cannot be undone.', 'Delete key')) keysDone(await post('/api/api-keys/delete', { id: k.id }), 'Deleted the key for ' + k.name);
      }
    });

    document.addEventListener('submit', async e => {
      const f = e.target;
      if (f.method === 'dialog') return;
      e.preventDefault();
      if (f.id === 'form-setup') {
        const name = $('setup-name').value.trim();
        if (!name) { $('setup-name').focus(); return toast('Give the setup a name first', true); }
        const r = await post('/api/profiles/save', { name });
        if (!r.ok) return toast(r.error || 'The setup was not saved', true);
        await reload(); closePop(true); toast('Saved ' + name);
      } else if (f.id === 'form-folder') { await addDir($('new-folder').value.trim()); $('new-folder').value = ''; }
      else if (f.id === 'ak-form') {
        const name = $('ak-name').value.trim(), r = await post('/api/api-keys/add', { name, key: $('ak-key').value.trim() });
        if (!r.ok) $(name ? 'ak-key' : 'ak-name').focus();
        if (!keysDone(r)) return;
        if (r.entry) await copyKey(r.entry.id, 'Added ' + name + ' and copied its key');
        $('ak-name').value = ''; await newKey(); $('ak-name').focus();
      } else if (f.dataset.rename) {
        const r = await post('/api/api-keys/update', { id: f.dataset.rename, name: f.querySelector('input').value.trim() });
        if (r.ok) editKey = '';
        keysDone(r, 'Renamed');
      }
    });

    $('btn-run').onclick = $('btn-start').onclick = $('btn-retry').onclick = startStop;
    $('btn-apply').onclick = applyPending;
    $('btn-chat').onclick = () => post('/api/open-url', { url: chatUrl() });
    $('btn-setups').onclick = () => openPop('setups', $('btn-setups'));
    $('btn-strip-update').onclick = $('btn-upd-apply').onclick = applyUpdate;
    $('btn-strip-later').onclick = () => { stripLater = true; $('strip-update').hidden = true; };
    $('btn-rocm-auto').onclick = $('btn-rocm2-auto').onclick = rocmDownload;
    $('btn-rocm2-browse').onclick = async () => { const d = await pickFolder('Select AMD ROCm Directory'); if (d) $('rocm-dir').value = d; };
    $('btn-rocm2-use').onclick = () => setRocm($('rocm-dir').value.trim());
    $('btn-folder-browse').onclick = async () => { const d = await pickFolder('Add Local Model Folder'); if (d) $('new-folder').value = d; };
    $('btn-upd-check').onclick = async () => { setHtml($('upd-state'), 'Checking…'); await post('/api/update/check'); pollUpdate(); };
    $('btn-upd-back').onclick = async () => { const r = await post('/api/update/rollback'); toast(r.ok ? 'Going back to the previous version and restarting' : r.error || 'That did not work', !r.ok); pollUpdate(); };
    $('upd-auto').onchange = $('upd-repo').onchange = () => saveSettings({ update_repo: $('upd-repo').value.trim(), auto_check_updates: $('upd-auto').checked });
    $('set-hot').onchange = $('set-memd').onchange = $('set-memd-sock').onchange = () => saveSettings({ enable_hot_reload: $('set-hot').checked, use_memd: $('set-memd').checked, memd_socket: $('set-memd-sock').value.trim() });
    $('ak-require').onchange = async e => { const on = e.target.checked; keysDone(await post('/api/api-keys/settings', { require_auth: on }), on ? 'The server now asks for a key' : 'The server is open again'); };
    $('ak-show').onchange = renderKeys;
    $('ak-generate').onclick = newKey;
    $('ak-list').addEventListener('change', async e => { const id = e.target.dataset.akOn; if (id) keysDone(await post('/api/api-keys/update', { id, enabled: e.target.checked })); });

    const log = $('log');
    $('chk-autoscroll').onchange = e => { if (e.target.checked) log.scrollTop = log.scrollHeight; };
    log.addEventListener('wheel', e => { if (e.deltaY < 0) $('chk-autoscroll').checked = false; }, { passive: true });
    log.addEventListener('scroll', () => { if (log.scrollTop + log.clientHeight >= log.scrollHeight - 4) $('chk-autoscroll').checked = true; });
    $('btn-log-copy').onclick = () => copy(LOG.join('\n'), 'Copied the log');
    $('btn-log-clear').onclick = async () => { await post('/api/logs/clear'); LOG.length = 0; log.innerHTML = ''; logInfo(); };

    $('tune-find').addEventListener('input', e => find(e.target.value));
    addEventListener('scroll', () => { document.body.classList.toggle('scrolled', scrollY > 4); placePop(); spy(); }, { passive: true });
    addEventListener('resize', () => { placePop(); if (TELE && mode === 'live') renderLive(); if (view === 'requests') drawChart($('chart-req')); });
    addEventListener('hashchange', fromHash);
    darkMq.addEventListener('change', () => { if (look === 'system') applyLook('system'); });
  }
  function fromHash() { const [v, g] = location.hash.slice(1).split('/'); go(v || 'home', g); }

  async function boot() {
    buildTuning(); bind();
    [STATE, MODELS, SETTINGS] = await Promise.all([api('/api/state'), api('/api/models'), api('/api/settings')]);
    applyLook(SETTINGS.theme);
    try { TELE = settle(await api('/api/telemetry')); vramRev = TELE.vram_estimate_revision; modelsRev = TELE.models_revision; } catch (_) {}
    render(); fromHash(); renderCounts();
    pollTelemetry(); pollLogs(); pollUpdate();
    setInterval(pollTelemetry, 1000);
    setInterval(pollLogs, 700);
    setInterval(pollUpdate, 3000);
    setInterval(() => { if ((mode === 'rocm' && rocmPct >= 0) || !$('strip-prog').hidden) pollUpdate(); }, 1000);
  }
  boot().catch(e => console.error('Boot failed:', e));
})();
