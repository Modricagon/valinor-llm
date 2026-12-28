(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);

  const state = {
    apiKey: localStorage.getItem('valinor_api_key') || '',
    messages: [],
    pendingImages: [],
    activeAbort: null,
    benchPolling: false,
    autotunePolling: false,
    lastBenchMarkdown: '',
  };

  const apiKeyInput = $('api-key-input');
  apiKeyInput.value = state.apiKey;
  apiKeyInput.addEventListener('change', () => {
    state.apiKey = apiKeyInput.value.trim();
    localStorage.setItem('valinor_api_key', state.apiKey);
    pollSnapshot();
  });

  function authHeaders(extra = {}) {
    const h = Object.assign({}, extra);
    if (state.apiKey) {
      h['Authorization'] = 'Bearer ' + state.apiKey;
    }
    return h;
  }

  function fmtMiB(bytes) {
    if (!bytes || bytes <= 0) return '0 MiB';
    if (bytes >= 1024 * 1024 * 1024) {
      return (bytes / (1024 * 1024 * 1024)).toFixed(2) + ' GiB';
    }
    return Math.round(bytes / (1024 * 1024)) + ' MiB';
  }

  function parsePrometheus(text) {
    const out = {};
    for (const line of text.split('\n')) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith('#')) continue;
      const sp = trimmed.lastIndexOf(' ');
      if (sp <= 0) continue;
      const key = trimmed.slice(0, sp).split('{')[0];
      const val = Number(trimmed.slice(sp + 1));
      if (!Number.isNaN(val)) out[key] = val;
    }
    return out;
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  async function pollSnapshot() {
    try {
      const [snapRes, metRes] = await Promise.all([
        fetch('/api/snapshot', { headers: authHeaders() }),
        fetch('/metrics'),
      ]);
      if (!snapRes.ok) {
        $('conn-dot').className = 'brand-dot err';
        return;
      }
      const snap = await snapRes.json();
      const metricsText = metRes.ok ? await metRes.text() : '';
      const pm = parsePrometheus(metricsText);

      $('conn-dot').className = snap.loaded ? 'brand-dot ok' : 'brand-dot';
      $('hdr-model').textContent = snap.loaded ? (snap.model || 'loaded') : 'standby (unloaded)';
      $('hdr-arch').textContent = 'arch: ' + (snap.arch || 'none');
      $('hdr-tp').textContent = 'TP: ' + (snap.world_size || 0) + 'x';
      $('hdr-loop').textContent = 'loop: ' + (snap.loop_count || 1) + 'x';

      const healthEl = $('hdr-health');
      const thState = snap.throttle_state || 'normal';
      const tempSuffix = snap.temp_available ? (' · ' + Number(snap.max_temp_c || 0).toFixed(0) + '°C') : '';
      healthEl.textContent = 'health: ' + thState + tempSuffix;
      healthEl.className = 'pill ' + (thState === 'critical' ? 'pill-danger' : (thState === 'warm' || thState === 'soft') ? 'pill-warn' : 'pill-ok');

      $('hdr-vram').textContent = 'VRAM: ' + fmtMiB(snap.vram_used_bytes) + ' / ' + fmtMiB(snap.vram_total_bytes);

      const active = snap.active_slots || 0;
      const queued = snap.queued_requests || 0;
      const aggTps = Number(snap.aggregate_decode_tok_per_s || 0).toFixed(1);
      $('slots-summary').textContent = active + ' active · ' + queued + ' queued · ' + aggTps + ' tok/s';

      const tbody = $('slots-tbody');
      const slots = Array.isArray(snap.slots) ? snap.slots : [];
      if (slots.length === 0) {
        tbody.innerHTML = '<tr><td colspan="7" class="muted">No slots</td></tr>';
      } else {
        tbody.innerHTML = slots.map((s) => {
          const pct = Math.round((s.prompt_progress || 0) * 100);
          const visBadge = s.vision ? ' <span class="pill pill-vision">VISION</span>' : '';
          const stateCls = s.state === 'decode' ? 'pill-ok' : s.state === 'prefill' ? 'pill-accent' : '';
          return '<tr>' +
            '<td>#' + s.slot_id + '</td>' +
            '<td><span class="pill ' + stateCls + '">' + escapeHtml(s.state || 'idle') + '</span>' + visBadge + '</td>' +
            '<td><span class="prog-bar"><span class="prog-fill" style="width:' + pct + '%"></span></span>' +
              (s.prompt_processed || 0) + '/' + (s.prompt_tokens || 0) + '</td>' +
            '<td>' + (s.generated_tokens || 0) + '</td>' +
            '<td>' + Number(s.prompt_tok_per_s || 0).toFixed(1) + '</td>' +
            '<td>' + Number(s.decode_tok_per_s || 0).toFixed(1) + '</td>' +
            '<td>' + Number(s.tok_per_upd || 0).toFixed(2) + '</td>' +
            '</tr>';
        }).join('');
      }

      $('metrics-kv').textContent = 'KV: ' + (snap.kv_blocks_used || 0) + ' / ' + (snap.kv_blocks_total || 0);
      $('kpi-ram-cache').textContent = fmtMiB(snap.cache_ram_used_bytes) + ' / ' + fmtMiB(snap.cache_ram_budget_bytes);
      $('kpi-ram-hits').textContent = (snap.cache_ram_entries || 0) + ' entries · ' + (snap.cache_ram_hits_total || 0) + ' hits';
      $('kpi-disk-cache').textContent = fmtMiB(snap.cache_disk_used_bytes) + ' / ' + fmtMiB(snap.cache_disk_budget_bytes);
      $('kpi-disk-hits').textContent = (snap.cache_disk_entries || 0) + ' entries · ' + (snap.cache_disk_hits_total || 0) + ' hits';
      $('kpi-learned').textContent = (snap.learned_prefixes_pinned || 0) + ' pinned';
      $('kpi-learned-sub').textContent = (snap.learned_prefixes_prewarmed || 0) + ' prewarmed · ' + (snap.learned_prefix_hits_total || 0) + ' hits';

      const visVram = snap.vision_gpu_resident_bytes ?? pm['valinor_vision_gpu_resident_bytes'] ?? 0;
      const visEnc = snap.vision_encodes_total ?? pm['valinor_vision_encodes_total'] ?? 0;
      const visHits = snap.vision_cache_hits_total ?? pm['valinor_vision_cache_hits_total'] ?? 0;
      const visLeases = snap.vision_gpu_leases_total ?? pm['valinor_vision_gpu_leases_total'] ?? 0;
      $('kpi-vis-vram').textContent = fmtMiB(visVram) + ' VRAM';
      $('kpi-vis-sub').textContent = visEnc + ' enc · ' + visHits + ' SHA hits · ' + visLeases + ' leases';
    } catch (_e) {
      $('conn-dot').className = 'brand-dot err';
    }
  }

  async function loadReconfigureState() {
    try {
      const res = await fetch('/dev/reconfigure', { headers: authHeaders() });
      if (!res.ok) {
        $('reconf-state').textContent = 'disabled (--enable-dev-reconfigure)';
        return;
      }
      const rc = await res.json();
      $('reconf-state').textContent = 'enabled';
      if (rc.loop_count != null) $('rc-loop').value = rc.loop_count;
      if (rc.draft_n_max != null) $('rc-draft').value = rc.draft_n_max;
      if (rc.idle_unload_sec != null) $('rc-idle').value = rc.idle_unload_sec;
      if (rc.decode_deadline_ms != null) $('rc-deadline').value = rc.decode_deadline_ms;
    } catch (_e) {
      $('reconf-state').textContent = 'offline';
    }
  }

  async function postReconfigure(payload) {
    const msg = $('reconf-msg');
    msg.textContent = 'applying...';
    try {
      const res = await fetch('/dev/reconfigure', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        msg.textContent = 'error: ' + (data.error ? data.error.message : res.status);
        return;
      }
      msg.textContent = 'applied cleanly';
      loadReconfigureState();
      pollSnapshot();
    } catch (e) {
      msg.textContent = 'error: ' + e.message;
    }
  }

  $('btn-reconf-apply').addEventListener('click', () => {
    postReconfigure({
      loop_count: Number($('rc-loop').value) || 1,
      draft_n_max: Number($('rc-draft').value) || 15,
      idle_unload_sec: Number($('rc-idle').value) || 0,
      decode_deadline_ms: Number($('rc-deadline').value) || 0,
    });
  });

  $('btn-reconf-clear-kv').addEventListener('click', () => {
    postReconfigure({ clear_kv: true });
  });

  // Model Hot-Swap Drawer
  $('btn-hotswap-toggle').addEventListener('click', () => {
    $('hotswap-drawer').classList.toggle('hidden');
  });

  $('btn-hs-load').addEventListener('click', async () => {
    const model = $('hs-model-path').value.trim();
    if (!model) {
      $('hs-status').textContent = 'enter a model GGUF path';
      return;
    }
    const payload = { model };
    const draft = $('hs-draft-path').value.trim();
    const mmproj = $('hs-mmproj-path').value.trim();
    const ctx = Number($('hs-ctx').value);
    const loop = Number($('hs-loop').value);
    if (draft) payload.draft_model = draft;
    if (mmproj) payload.mmproj = mmproj;
    if (ctx >= 64) payload.ctx = ctx;
    if (loop >= 1) payload.loop_count = loop;

    $('hs-status').textContent = 'loading model...';
    try {
      const res = await fetch('/api/models/load', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => ({}));
      $('hs-status').textContent = res.ok
        ? ('loaded: ' + (data.model_id || model))
        : ('error: ' + (data.error ? data.error.message : res.status));
      pollSnapshot();
    } catch (e) {
      $('hs-status').textContent = 'error: ' + e.message;
    }
  });

  $('btn-hs-unload').addEventListener('click', async () => {
    $('hs-status').textContent = 'unloading...';
    try {
      const res = await fetch('/api/models/unload', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ force: false }),
      });
      const data = await res.json().catch(() => ({}));
      $('hs-status').textContent = res.ok
        ? 'model unloaded (0 MiB VRAM)'
        : ('error: ' + (data.error ? data.error.message : res.status));
      pollSnapshot();
    } catch (e) {
      $('hs-status').textContent = 'error: ' + e.message;
    }
  });

  // One-Click Benchmark & Auto-Tune
  async function pollBenchStatus() {
    try {
      const res = await fetch('/api/bench/status', { headers: authHeaders() });
      if (!res.ok) return;
      const st = await res.json();
      if (st.status === 'running') {
        $('bench-status').textContent = 'Benchmark running...';
        setTimeout(pollBenchStatus, 500);
        return;
      }
      state.benchPolling = false;
      $('btn-run-bench').disabled = false;
      if (st.status === 'completed') {
        const rep = st.report || {};
        const sum = rep.summary || {};
        $('bench-status').textContent = 'Benchmark completed (' +
          Number(sum.weighted_decode_tok_s || 0).toFixed(1) + ' tok/s weighted)';
        $('bench-headline').textContent = 'Benchmark · ' +
          Number(sum.weighted_decode_tok_s || 0).toFixed(1) + ' tok/s · ' +
          Number(sum.achieved_gbps || 0).toFixed(0) + ' GB/s';
        state.lastBenchMarkdown = st.markdown || JSON.stringify(rep, null, 2);
        $('bench-markdown').textContent = state.lastBenchMarkdown;
        $('bench-output-wrap').classList.remove('hidden');
      } else if (st.status === 'failed') {
        $('bench-status').textContent = 'Benchmark failed: ' + (st.error || 'unknown');
      }
    } catch (_e) {
      state.benchPolling = false;
      $('btn-run-bench').disabled = false;
    }
  }

  $('btn-run-bench').addEventListener('click', async () => {
    const scale = $('bench-scale').value;
    $('btn-run-bench').disabled = true;
    $('bench-status').textContent = 'Starting ' + scale + ' benchmark...';
    try {
      const res = await fetch('/api/bench/run', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ scale }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        $('bench-status').textContent = 'Error: ' + (data.error ? data.error.message : res.status);
        $('btn-run-bench').disabled = false;
        return;
      }
      state.benchPolling = true;
      pollBenchStatus();
    } catch (e) {
      $('bench-status').textContent = 'Error: ' + e.message;
      $('btn-run-bench').disabled = false;
    }
  });

  $('btn-copy-md').addEventListener('click', async () => {
    if (!state.lastBenchMarkdown) return;
    try {
      await navigator.clipboard.writeText(state.lastBenchMarkdown);
      $('bench-status').textContent = 'Copied Markdown table to clipboard!';
    } catch (_e) {
      $('bench-status').textContent = 'Copy unavailable in insecure context';
    }
  });

  async function pollAutoTuneStatus() {
    try {
      const res = await fetch('/api/autotune/status', { headers: authHeaders() });
      if (!res.ok) return;
      const st = await res.json();
      if (st.status === 'running') {
        $('bench-status').textContent = 'Auto-Tune running (0 disk reloads)...';
        setTimeout(pollAutoTuneStatus, 500);
        return;
      }
      state.autotunePolling = false;
      $('btn-run-autotune').disabled = false;
      if (st.status === 'completed') {
        const rep = st.report || {};
        $('bench-status').textContent = 'Auto-Tune completed (speedup: ' +
          Number(rep.speedup_pct || 0).toFixed(1) + '%)';
        $('autotune-headline').textContent = 'Auto-Tune · Saved: ' + (st.saved_profile_path || 'memory');
        $('autotune-summary').textContent = JSON.stringify(rep, null, 2);
        $('autotune-output-wrap').classList.remove('hidden');
      } else if (st.status === 'failed') {
        $('bench-status').textContent = 'Auto-Tune failed: ' + (st.error || 'unknown');
      }
    } catch (_e) {
      state.autotunePolling = false;
      $('btn-run-autotune').disabled = false;
    }
  }

  $('btn-run-autotune').addEventListener('click', async () => {
    $('btn-run-autotune').disabled = true;
    $('bench-status').textContent = 'Starting live Auto-Tune...';
    try {
      const res = await fetch('/api/autotune/run', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ quick: true }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        $('bench-status').textContent = 'Error: ' + (data.error ? data.error.message : res.status);
        $('btn-run-autotune').disabled = false;
        return;
      }
      state.autotunePolling = true;
      pollAutoTuneStatus();
    } catch (e) {
      $('bench-status').textContent = 'Error: ' + e.message;
      $('btn-run-autotune').disabled = false;
    }
  });

  // Multimodal Image Attachment + Drag & Drop
  function renderAttachments() {
    const strip = $('attach-strip');
    if (state.pendingImages.length === 0) {
      strip.classList.add('hidden');
      strip.innerHTML = '';
      return;
    }
    strip.classList.remove('hidden');
    strip.innerHTML = state.pendingImages.map((img, i) =>
      '<span class="attach-chip"><img src="' + img.dataUrl + '" alt="attachment" />' +
      '<span>' + escapeHtml(img.name) + '</span>' +
      '<button type="button" data-idx="' + i + '">&times;</button></span>'
    ).join('');
    strip.querySelectorAll('button').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.pendingImages.splice(Number(btn.dataset.idx), 1);
        renderAttachments();
      });
    });
  }

  function addImageFiles(fileList) {
    for (const f of fileList) {
      if (!f.type.startsWith('image/')) continue;
      const reader = new FileReader();
      reader.onload = () => {
        state.pendingImages.push({ name: f.name, dataUrl: String(reader.result || '') });
        renderAttachments();
      };
      reader.readAsDataURL(f);
    }
  }

  $('chat-image-file').addEventListener('change', (ev) => {
    if (ev.target.files) addImageFiles(ev.target.files);
    ev.target.value = '';
  });

  const dropzone = $('chat-dropzone');
  dropzone.addEventListener('dragover', (ev) => {
    ev.preventDefault();
    dropzone.classList.add('dragover');
  });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', (ev) => {
    ev.preventDefault();
    dropzone.classList.remove('dragover');
    if (ev.dataTransfer && ev.dataTransfer.files) addImageFiles(ev.dataTransfer.files);
  });

  // Interactive Streaming Chat
  function appendChatBubble(role, text, images = []) {
    const log = $('chat-log');
    const empty = log.querySelector('.chat-empty');
    if (empty) empty.remove();

    const wrap = document.createElement('div');
    wrap.className = 'msg msg-' + role;
    const roleEl = document.createElement('div');
    roleEl.className = 'msg-role';
    roleEl.textContent = role;
    wrap.appendChild(roleEl);

    if (images.length > 0) {
      const imgRow = document.createElement('div');
      imgRow.className = 'msg-imgs';
      for (const u of images) {
        const im = document.createElement('img');
        im.src = u;
        imgRow.appendChild(im);
      }
      wrap.appendChild(imgRow);
    }

    const rsnEl = document.createElement('details');
    rsnEl.className = 'reasoning-box hidden';
    const rsnSum = document.createElement('summary');
    rsnSum.textContent = 'Reasoning';
    const rsnBody = document.createElement('div');
    rsnEl.appendChild(rsnSum);
    rsnEl.appendChild(rsnBody);
    wrap.appendChild(rsnEl);

    const bodyEl = document.createElement('div');
    bodyEl.textContent = text;
    wrap.appendChild(bodyEl);

    const toolsEl = document.createElement('div');
    wrap.appendChild(toolsEl);

    log.appendChild(wrap);
    log.scrollTop = log.scrollHeight;
    return { wrap, rsnEl, rsnBody, bodyEl, toolsEl };
  }

  async function sendChat() {
    const prompt = $('chat-input').value.trim();
    if (!prompt && state.pendingImages.length === 0) return;

    const images = state.pendingImages.map((i) => i.dataUrl);
    let userContent;
    if (images.length > 0) {
      userContent = [];
      for (const url of images) {
        userContent.push({ type: 'image_url', image_url: { url } });
      }
      if (prompt) userContent.push({ type: 'text', text: prompt });
    } else {
      userContent = prompt;
    }

    state.messages.push({ role: 'user', content: userContent });
    appendChatBubble('user', prompt, images);
    $('chat-input').value = '';
    state.pendingImages = [];
    renderAttachments();

    const asst = appendChatBubble('assistant', '');
    const ctrl = new AbortController();
    state.activeAbort = ctrl;
    $('btn-chat-send').disabled = true;
    $('btn-chat-stop').classList.remove('hidden');
    $('chat-meta').textContent = 'streaming...';

    let contentAcc = '';
    let reasoningAcc = '';
    const t0 = performance.now();

    try {
      const res = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        signal: ctrl.signal,
        body: JSON.stringify({
          messages: state.messages,
          stream: true,
          temperature: Number($('chat-temp').value) || 0.0,
          max_tokens: Number($('chat-max-tok').value) || 512,
        }),
      });
      if (!res.ok || !res.body) {
        const err = await res.text();
        asst.bodyEl.textContent = 'HTTP ' + res.status + ': ' + err;
        return;
      }

      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith('data:')) continue;
          const payload = line.slice(5).trim();
          if (!payload || payload === '[DONE]') continue;
          let obj;
          try { obj = JSON.parse(payload); } catch (_e) { continue; }
          if (obj.error) {
            asst.bodyEl.textContent += '\n[Error: ' + (obj.error.message || 'unknown') + ']';
            continue;
          }
          const delta = obj.choices && obj.choices[0] && obj.choices[0].delta;
          if (delta) {
            if (delta.reasoning_content) {
              reasoningAcc += delta.reasoning_content;
              asst.rsnEl.classList.remove('hidden');
              asst.rsnBody.textContent = reasoningAcc;
            }
            if (delta.content) {
              contentAcc += delta.content;
              asst.bodyEl.textContent = contentAcc;
            }
            if (Array.isArray(delta.tool_calls)) {
              for (const tc of delta.tool_calls) {
                const box = document.createElement('div');
                box.className = 'tool-box';
                box.textContent = 'tool_call: ' + JSON.stringify(tc.function || tc);
                asst.toolsEl.appendChild(box);
              }
            }
          }
          if (obj.timings) {
            $('chat-meta').textContent =
              Number(obj.timings.prompt_per_second || 0).toFixed(0) + ' pp t/s · ' +
              Number(obj.timings.predicted_per_second || 0).toFixed(1) + ' dec t/s';
          }
          $('chat-log').scrollTop = $('chat-log').scrollHeight;
        }
      }
      state.messages.push({ role: 'assistant', content: contentAcc });
      if ($('chat-meta').textContent === 'streaming...') {
        $('chat-meta').textContent = ((performance.now() - t0) / 1000).toFixed(2) + 's';
      }
    } catch (e) {
      if (e.name !== 'AbortError') {
        asst.bodyEl.textContent += '\n[Stream error: ' + e.message + ']';
      }
    } finally {
      state.activeAbort = null;
      $('btn-chat-send').disabled = false;
      $('btn-chat-stop').classList.add('hidden');
      pollSnapshot();
    }
  }

  $('btn-chat-send').addEventListener('click', sendChat);
  $('btn-chat-stop').addEventListener('click', () => {
    if (state.activeAbort) state.activeAbort.abort();
  });
  $('btn-chat-clear').addEventListener('click', () => {
    state.messages = [];
    state.pendingImages = [];
    renderAttachments();
    $('chat-log').innerHTML = '<div class="chat-empty">Conversation cleared.</div>';
    $('chat-meta').textContent = '';
  });
  $('chat-input').addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter' && (ev.ctrlKey || ev.metaKey)) {
      ev.preventDefault();
      sendChat();
    }
  });

  // Boot polling
  pollSnapshot();
  loadReconfigureState();
  setInterval(pollSnapshot, 1000);
})();
