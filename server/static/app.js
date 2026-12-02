(function () {
  "use strict";

  const state = {
    context: null,
    takes: [],
    listMode: "normal",
    refAudioBase64: null,
    refDurationSec: 0,
    audioUrl: null,
  };

  const els = {
    modeChip: document.getElementById("header-mode-chip"),
    navTabs: document.querySelectorAll(".nav-tab"),
    views: {
      studio: document.getElementById("view-studio"),
      training: document.getElementById("view-training"),
      hardware: document.getElementById("view-hardware"),
    },
    scriptInput: document.getElementById("script-input"),
    scriptError: document.getElementById("script-error"),
    charCount: document.getElementById("char-count"),
    promptBudget: document.getElementById("prompt-budget-readout"),
    refFileInput: document.getElementById("ref-file-input"),
    refFileName: document.getElementById("ref-file-name"),
    refTextInput: document.getElementById("ref-text-input"),
    refDurationBadge: document.getElementById("ref-duration-badge"),
    refError: document.getElementById("ref-error"),
    btnClearRef: document.getElementById("btn-clear-ref"),
    paramTemp: document.getElementById("param-temp"),
    paramTopP: document.getElementById("param-top-p"),
    paramSeed: document.getElementById("param-seed"),
    seedReason: document.getElementById("seed-reason"),
    btnSynthesize: document.getElementById("btn-synthesize"),
    btnLoadSample: document.getElementById("btn-load-sample"),
    audioPlayer: document.getElementById("audio-player"),
    downloadLink: document.getElementById("download-wav-link"),
    canvas: document.getElementById("waveform-canvas"),
    monitorFilename: document.getElementById("monitor-filename"),
    monitorRetried: document.getElementById("monitor-retried"),
    monitorTrimmed: document.getElementById("monitor-trimmed"),
    monitorBackend: document.getElementById("monitor-backend"),
    filterBtns: document.querySelectorAll("[data-list-mode]"),
    takesLoading: document.getElementById("takes-loading"),
    takesEmpty: document.getElementById("takes-empty"),
    takesError: document.getElementById("takes-error"),
    takesErrorDetail: document.getElementById("takes-error-detail"),
    takesTableWrap: document.getElementById("takes-table-wrap"),
    takesTbody: document.getElementById("takes-tbody"),
    btnEmptyFill: document.getElementById("btn-empty-fill"),
    btnRetryTakes: document.getElementById("btn-retry-takes"),
    trainPreset: document.getElementById("train-preset"),
    trainQuant: document.getElementById("train-quant"),
    trainRawDir: document.getElementById("train-raw-dir"),
    trainOutDir: document.getElementById("train-out-dir"),
    trainCmdPreview: document.getElementById("train-cmd-preview"),
    btnStartLocalTrain: document.getElementById("btn-start-local-train"),
    trainDisabledReason: document.getElementById("train-disabled-reason"),
    btnCopyTrainCmd: document.getElementById("btn-copy-train-cmd"),
    diagEnvBadge: document.getElementById("diag-env-badge"),
    diagKvList: document.getElementById("diag-kv-list"),
    routingTbody: document.getElementById("routing-tbody"),
    cliModal: document.getElementById("cli-modal"),
    btnOpenCliModal: document.getElementById("btn-open-cli-modal"),
    btnCloseCliModal: document.getElementById("btn-close-cli-modal"),
    toast: document.getElementById("toast"),
  };

  function showToast(msg) {
    els.toast.textContent = msg;
    els.toast.classList.add("show");
    window.setTimeout(() => els.toast.classList.remove("show"), 2600);
  }

  function escapeHtml(text) {
    return String(text)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function updatePromptBudget() {
    const text = els.scriptInput.value || "";
    els.charCount.textContent = `${text.length} 字`;
    const utf8Bytes = new TextEncoder().encode(text).length;
    const textRows = Math.max(16, Math.ceil(utf8Bytes * 0.75) + 32);
    const refRows = state.refDurationSec > 0 ? Math.ceil(state.refDurationSec * 21.5332) + 24 : 0;
    const total = textRows + refRows;
    const cap = state.context?.capabilities?.max_prompt_rows || 8192;
    els.promptBudget.textContent = `估算行数 ${total} / ${cap}`;
  }

  function drawPlaceholderWaveform() {
    const ctx = els.canvas.getContext("2d");
    const w = els.canvas.width;
    const h = els.canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = "#343f52";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();
  }

  async function drawAudioBufferWaveform(arrayBuffer) {
    const ctx = els.canvas.getContext("2d");
    const w = els.canvas.width;
    const h = els.canvas.height;
    ctx.clearRect(0, 0, w, h);

    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const audioCtx = new AudioCtx();
      const decoded = await audioCtx.decodeAudioData(arrayBuffer.slice(0));
      const data = decoded.getChannelData(0);
      const step = Math.max(1, Math.floor(data.length / w));
      const mid = h / 2;

      ctx.strokeStyle = "#4680f2";
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      for (let x = 0; x < w; x += 2) {
        let min = 1.0;
        let max = -1.0;
        const offset = x * step;
        for (let i = 0; i < step && offset + i < data.length; i += 16) {
          const val = data[offset + i];
          if (val < min) min = val;
          if (val > max) max = val;
        }
        const yTop = mid + min * (mid - 6);
        const yBot = mid + max * (mid - 6);
        ctx.moveTo(x, yTop);
        ctx.lineTo(x, yBot);
      }
      ctx.stroke();
      await audioCtx.close();
    } catch (_) {
      drawPlaceholderWaveform();
    }
  }

  function setMonitorAudio(blob, filename, retriedLabel, trimmedLabel) {
    if (state.audioUrl) {
      URL.revokeObjectURL(state.audioUrl);
    }
    state.audioUrl = URL.createObjectURL(blob);
    els.audioPlayer.src = state.audioUrl;
    els.downloadLink.href = state.audioUrl;
    els.downloadLink.download = filename;
    els.downloadLink.classList.remove("hidden");
    els.monitorFilename.textContent = filename;
    els.monitorRetried.textContent = retriedLabel;
    els.monitorTrimmed.textContent = trimmedLabel;
    blob.arrayBuffer().then((buf) => drawAudioBufferWaveform(buf));
  }

  function renderContext(ctx) {
    state.context = ctx;
    const res = ctx.resolved;
    const hw = ctx.hardware;
    const cap = ctx.capabilities;

    const modeTag = ctx.mode === "demo" ? "演示合成模式" : "真实推理模式";
    els.modeChip.textContent = `${modeTag} · ${res.profile_name}`;
    els.monitorBackend.textContent = `${res.backend} · ${res.model_id}`;

    if (cap.seed_disabled) {
      els.paramSeed.disabled = true;
      els.paramSeed.value = "";
      els.seedReason.textContent = cap.seed_disabled_reason;
    } else {
      els.paramSeed.disabled = false;
      els.seedReason.textContent = cap.seed_disabled_reason;
    }

    els.btnStartLocalTrain.disabled = !cap.can_train_locally;
    els.trainDisabledReason.textContent = cap.can_train_locally
      ? `本机显卡满足训练条件，可执行 ${els.trainPreset.value}。`
      : cap.train_disabled_reason;

    // Diagnostics view
    els.diagEnvBadge.textContent = `${res.env_name} · ${res.profile_name}`;
    const gpuText = hw.primary_gpu
      ? `${hw.primary_gpu.name}（${hw.primary_gpu.vram_total_gb.toFixed(2)} GB / SM ${hw.primary_gpu.sm_version}）`
      : "未检测到 NVIDIA GPU";

    const diagItems = [
      ["运行环境与平台", `${res.env_name} (${hw.platform.os_type}/${hw.platform.arch}${hw.platform.is_wsl2 ? " · WSL2" : ""}${hw.platform.is_colab ? " · Colab" : ""})`],
      ["主显卡探测", gpuText],
      ["系统物理内存", `${hw.system_ram_total_gb.toFixed(2)} GB（可用 ${hw.system_ram_available_gb.toFixed(2)} GB）`],
      ["工作区可用磁盘", `${hw.disk_free_gb.toFixed(2)} GB`],
      ["推理后端与模型", `${res.backend} · ${res.model_id}`],
      ["模型权重缓存路径", res.cache_dir],
      ["隔离虚拟环境目录", res.venvs_dir],
      ["公网隧道地址", res.tunnel_url || "未开启（可通过 --tunnel 启动）"],
    ];
    els.diagKvList.innerHTML = diagItems
      .map(
        ([k, v]) =>
          `<div class="kv-item"><span class="kv-key">${escapeHtml(k)}</span><span class="kv-val num">${escapeHtml(v)}</span></div>`
      )
      .join("");

    // Routing matrix table
    els.routingTbody.innerHTML = (ctx.routing_matrix || [])
      .map((row) => {
        const matched = row.name === res.profile_name;
        const vramCond = row.min_vram_gb
          ? `${row.min_vram_gb}${row.max_vram_gb ? "–" + row.max_vram_gb : "+"} GB${row.min_sm ? " / SM>=" + row.min_sm : ""}`
          : `Unified >= ${row.min_system_ram_gb || 30} GB`;
        return `
          <tr>
            <td class="num">${row.priority}</td>
            <td>${escapeHtml(row.name)}</td>
            <td>${escapeHtml(row.backend)}</td>
            <td class="num">${escapeHtml(vramCond)}</td>
            <td>${escapeHtml(row.model_id)}</td>
            <td>${matched ? '<span class="badge badge-progress">当前匹配</span>' : '<span class="badge">备选档位</span>'}</td>
          </tr>`;
      })
      .join("");

    updatePromptBudget();
    updateTrainingCommands();
  }

  function updateTrainingCommands() {
    const cfg = els.trainPreset.value;
    const quant = els.trainQuant.value;
    const rawDir = els.trainRawDir.value.trim() || "./raw_audio";
    const outDir = els.trainOutDir.value.trim() || "./exported_drama3";
    const isL4 = cfg.includes("l4");

    const lines = [
      "# 1. 初始化独立训练环境 (.venvs/train)",
      "python cli.py setup --with-training",
      "",
      "# 2. FFmpeg 44.1 kHz 响度归一化 + Silero VAD 切分 + 10 码本序列打包",
      `python cli.py prep-data --input-dir ${rawDir} --output-dir ./dataset`,
      "",
    ];
    if (isL4) {
      lines.push(
        "# 3. (可选) 先基于目标语料对 256 路由专家剪枝至 64 专家（第 0 层保留全量 256）",
        "python -m training.prune_experts --config configs/training/prune_zh_en.yaml --checkpoint-dir ./checkpoints/drama-3 --output-dir ./checkpoints/drama-3-e64-zh-en",
        ""
      );
    }
    lines.push(
      "# 4. 联合微调（Attention LoRA lr=2e-4 + Token Embedding lr=2e-5 + Audio Decoder lr=5e-5）",
      `python cli.py train --config ${cfg} --data-dir ./dataset --output-dir ./checkpoints/lora_run`,
      "",
      "# 5. 合并权重并导出 Safetensors 与单文件 GGUF",
      `python cli.py export --lora-dir ./checkpoints/lora_run --output-dir ${outDir} --to-gguf --quant ${quant}`,
      "",
      "# 6. 在本地 8GB / T4 / L4 电脑部署微调产物",
      `python cli.py serve --checkpoint ${outDir}/drama3-merged-${quant}.gguf --port 8080`
    );
    els.trainCmdPreview.textContent = lines.join("\n");
  }

  function renderTakesList(takes) {
    els.takesLoading.classList.add("hidden");
    els.takesEmpty.classList.add("hidden");
    els.takesError.classList.add("hidden");

    const filtered =
      state.listMode === "in_progress"
        ? takes.filter((t) => t.status === "in_progress")
        : takes;

    if (!filtered.length) {
      els.takesTableWrap.classList.add("hidden");
      els.takesEmpty.classList.remove("hidden");
      return;
    }

    els.takesTableWrap.classList.remove("hidden");
    els.takesTbody.innerHTML = filtered
      .map((item) => {
        let badgeClass = "badge";
        if (item.status === "in_progress") badgeClass = "badge badge-progress";
        else if (item.status === "partial_failed") badgeClass = "badge badge-danger";
        else if (item.retried_count > 0 || item.trimmed_silence_sec > 0) badgeClass = "badge badge-warning";

        const playAttr = item.playable
          ? `data-play-id="${escapeHtml(item.id)}" data-play-name="${escapeHtml(item.filename)}" data-retried="${item.retried_count}" data-trimmed="${item.trimmed_silence_sec}"`
          : `disabled title="${escapeHtml(item.disabled_reason || "暂不可播放")}"`;

        const reasonNote = !item.playable && item.disabled_reason
          ? `<div class="take-sub">${escapeHtml(item.disabled_reason)}</div>`
          : "";

        return `
          <tr>
            <td>
              <div class="take-filename">${escapeHtml(item.filename)}</div>
              <div class="take-sub">${escapeHtml(item.text_preview)}</div>
            </td>
            <td class="num">${item.ref_count} 段</td>
            <td class="num">${item.duration_sec.toFixed(2)} s / 截断 ${item.trimmed_silence_sec.toFixed(2)} s</td>
            <td class="num">${escapeHtml(item.created_at)}</td>
            <td>
              <span class="${badgeClass}">${escapeHtml(item.status_label)}</span>
              <div class="take-sub">${escapeHtml(item.guardrail_note)}</div>
            </td>
            <td>
              <button type="button" class="btn btn-sm" ${playAttr}>加载试听</button>
              ${reasonNote}
            </td>
          </tr>`;
      })
      .join("");
  }

  async function fetchTakes(mode) {
    state.listMode = mode;
    els.filterBtns.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.listMode === mode);
    });

    if (mode === "loading") {
      els.takesTableWrap.classList.add("hidden");
      els.takesEmpty.classList.add("hidden");
      els.takesError.classList.add("hidden");
      els.takesLoading.classList.remove("hidden");
      return;
    }

    const queryView = mode === "empty" || mode === "error" ? mode : "normal";
    els.takesLoading.classList.remove("hidden");
    els.takesTableWrap.classList.add("hidden");
    els.takesEmpty.classList.add("hidden");
    els.takesError.classList.add("hidden");

    try {
      const resp = await fetch(`/api/studio/takes?view=${encodeURIComponent(queryView)}`);
      if (!resp.ok) {
        const errJson = await resp.json().catch(() => ({}));
        throw new Error(errJson.detail || `HTTP ${resp.status}`);
      }
      const data = await resp.json();
      state.takes = data.takes || [];
      renderTakesList(state.takes);
    } catch (err) {
      els.takesLoading.classList.add("hidden");
      els.takesTableWrap.classList.add("hidden");
      els.takesEmpty.classList.add("hidden");
      els.takesError.classList.remove("hidden");
      els.takesErrorDetail.textContent = err.message || "无法读取合成列表。";
    }
  }

  async function loadAudioRecord(takeId, filename, retriedCount, trimmedSec) {
    try {
      const resp = await fetch(`/api/studio/takes/${encodeURIComponent(takeId)}/audio`);
      if (!resp.ok) throw new Error(`音频加载失败 (${resp.status})`);
      const blob = await resp.blob();
      setMonitorAudio(
        blob,
        filename,
        `${retriedCount} 次`,
        trimmedSec > 0 ? `已截断 ${trimmedSec.toFixed(2)} s` : "未截断 (0.00 s)"
      );
      els.audioPlayer.play().catch(() => {});
    } catch (err) {
      showToast(err.message);
    }
  }

  async function handleReferenceUpload(file) {
    els.refError.classList.add("hidden");
    if (!file) {
      state.refAudioBase64 = null;
      state.refDurationSec = 0;
      if (els.refFileName) els.refFileName.textContent = "未选择参考音频文件";
      els.refDurationBadge.textContent = "未上传参考";
      updatePromptBudget();
      return;
    }
    if (els.refFileName) els.refFileName.textContent = file.name;

    const buf = await file.arrayBuffer();
    const bytes = new Uint8Array(buf);
    let binary = "";
    const chunk = 8192;
    for (let i = 0; i < bytes.length; i += chunk) {
      binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
    }
    const b64 = btoa(binary);

    let dur = 0;
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const audioCtx = new AudioCtx();
      const decoded = await audioCtx.decodeAudioData(buf.slice(0));
      dur = decoded.duration;
      await audioCtx.close();
    } catch (_) {
      dur = 0;
    }

    const maxDur = state.context?.capabilities?.max_reference_audio_seconds || 60.0;
    if (dur > maxDur) {
      els.refError.textContent = `参考音频时长 ${dur.toFixed(2)} s 超出上限 ${maxDur.toFixed(1)} s，请裁剪后重新选择。`;
      els.refError.classList.remove("hidden");
      els.refFileInput.value = "";
      state.refAudioBase64 = null;
      state.refDurationSec = 0;
      els.refDurationBadge.textContent = "超限已拦截";
      updatePromptBudget();
      return;
    }

    state.refAudioBase64 = b64;
    state.refDurationSec = dur;
    els.refDurationBadge.textContent = `${file.name} (${dur > 0 ? dur.toFixed(2) + " s" : "WAV 已就绪"})`;
    updatePromptBudget();
  }

  async function handleSynthesize() {
    els.scriptError.classList.add("hidden");
    els.refError.classList.add("hidden");

    const text = els.scriptInput.value.trim();
    if (!text) {
      els.scriptError.textContent = "请输入待合成的剧本或台词文本。";
      els.scriptError.classList.remove("hidden");
      return;
    }

    const refs = [];
    if (state.refAudioBase64) {
      const refText = els.refTextInput.value.trim();
      if (!refText) {
        els.refError.textContent = "已选择参考音频，请填写对应的参考音频逐字稿。";
        els.refError.classList.remove("hidden");
        return;
      }
      refs.push({ audio_base64: state.refAudioBase64, text: refText });
    }

    const payload = {
      text,
      references: refs,
      temperature: Number(els.paramTemp.value) || 1.0,
      top_p: Number(els.paramTopP.value) || 0.9,
      response_format: "wav",
    };
    if (!els.paramSeed.disabled && els.paramSeed.value.trim() !== "") {
      payload.seed = parseInt(els.paramSeed.value.trim(), 10);
    }

    // Insert immediate live in-progress row in table
    const tempTake = {
      id: "pending_live",
      filename: "正在实时合成当前台词.wav",
      text_preview: text.slice(0, 80),
      status: "in_progress",
      status_label: "进行中",
      ref_count: refs.length,
      duration_sec: 0.0,
      trimmed_silence_sec: 0.0,
      retried_count: 0,
      created_at: "正在执行",
      guardrail_note: "已提交至 /v1/tts，正在解码波形并运行静音护栏...",
      playable: false,
      disabled_reason: "正在生成音频中",
    };
    if (state.listMode === "normal" || state.listMode === "in_progress") {
      renderTakesList([tempTake, ...state.takes]);
    }

    els.btnSynthesize.disabled = true;
    els.btnSynthesize.textContent = "正在合成与校验波形...";
    try {
      const resp = await fetch("/v1/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        const errJson = await resp.json().catch(() => ({}));
        throw new Error(errJson.detail || `合成请求失败 (HTTP ${resp.status})`);
      }

      const retried = resp.headers.get("X-Drama3-Retried") === "true";
      const trimmed = resp.headers.get("X-Drama3-Trimmed") === "true";
      const guardrail = resp.headers.get("X-Drama3-Guardrail") || "ok";
      const blob = await resp.blob();

      setMonitorAudio(
        blob,
        "drama3_live_output.wav",
        retried ? "1 次（触发自动重试）" : "0 次",
        trimmed ? `已自动截断 (${guardrail})` : "正常（未截断）"
      );
      els.audioPlayer.play().catch(() => {});
      await fetchTakes("normal");
      showToast("合成完成，已通过 44.1 kHz 静音护栏校验。");
    } catch (err) {
      els.scriptError.textContent = err.message;
      els.scriptError.classList.remove("hidden");
      renderTakesList(state.takes);
    } finally {
      els.btnSynthesize.disabled = false;
      els.btnSynthesize.innerHTML =
        '<svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="5 3 19 12 5 21 5 3"/></svg>立即合成语音';
    }
  }

  function bindEvents() {
    els.navTabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        const target = tab.dataset.tab;
        els.navTabs.forEach((t) => t.classList.toggle("active", t === tab));
        Object.entries(els.views).forEach(([k, sec]) => {
          sec.classList.toggle("active", k === target);
        });
      });
    });

    document.querySelectorAll("[data-insert]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const snippet = btn.dataset.insert;
        const ta = els.scriptInput;
        const start = ta.selectionStart || 0;
        const end = ta.selectionEnd || 0;
        ta.value = ta.value.slice(0, start) + snippet + ta.value.slice(end);
        ta.focus();
        ta.selectionStart = ta.selectionEnd = start + snippet.length;
        updatePromptBudget();
      });
    });

    els.btnLoadSample.addEventListener("click", () => {
      els.scriptInput.value =
        "<|speaker:0|> [sighs] 档案室的监控在十点零五分准时断开了。\n" +
        "<|speaker:1|> [laughs] 那正好省得我们自己动手，走吧。";
      updatePromptBudget();
    });

    els.scriptInput.addEventListener("input", updatePromptBudget);
    els.refFileInput.addEventListener("change", (e) => handleReferenceUpload(e.target.files?.[0]));
    els.btnClearRef.addEventListener("click", () => {
      els.refFileInput.value = "";
      els.refTextInput.value = "";
      handleReferenceUpload(null);
    });

    els.btnSynthesize.addEventListener("click", handleSynthesize);

    els.filterBtns.forEach((btn) => {
      btn.addEventListener("click", () => fetchTakes(btn.dataset.listMode));
    });
    els.btnEmptyFill.addEventListener("click", () => {
      els.btnLoadSample.click();
      fetchTakes("normal");
    });
    els.btnRetryTakes.addEventListener("click", () => fetchTakes("normal"));

    els.takesTbody.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-play-id]");
      if (!btn) return;
      loadAudioRecord(
        btn.dataset.playId,
        btn.dataset.playName,
        Number(btn.dataset.retried || 0),
        Number(btn.dataset.trimmed || 0)
      );
    });

    [els.trainPreset, els.trainQuant, els.trainRawDir, els.trainOutDir].forEach((input) => {
      input.addEventListener("input", updateTrainingCommands);
      input.addEventListener("change", updateTrainingCommands);
    });

    els.btnCopyTrainCmd.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(els.trainCmdPreview.textContent);
        showToast("已复制训练与导出命令到剪贴板。");
      } catch (_) {
        showToast("当前浏览器未授予剪贴板权限，请手动全选复制。");
      }
    });

    els.btnOpenCliModal.addEventListener("click", () => els.cliModal.classList.add("open"));
    els.btnCloseCliModal.addEventListener("click", () => els.cliModal.classList.remove("open"));
    els.cliModal.addEventListener("click", (e) => {
      if (e.target === els.cliModal) els.cliModal.classList.remove("open");
    });
  }

  async function init() {
    drawPlaceholderWaveform();
    bindEvents();
    updatePromptBudget();
    updateTrainingCommands();

    try {
      const ctxResp = await fetch("/api/studio/context");
      if (ctxResp.ok) {
        renderContext(await ctxResp.json());
      }
    } catch (_) {
      els.modeChip.textContent = "后端离线";
    }

    await fetchTakes("normal");
    // Auto-load first playable seeded clip into monitor without auto-playing
    const firstPlayable = state.takes.find((t) => t.playable);
    if (firstPlayable) {
      fetch(`/api/studio/takes/${encodeURIComponent(firstPlayable.id)}/audio`)
        .then((r) => (r.ok ? r.blob() : null))
        .then((blob) => {
          if (blob) {
            setMonitorAudio(
              blob,
              firstPlayable.filename,
              `${firstPlayable.retried_count} 次`,
              firstPlayable.trimmed_silence_sec > 0
                ? `已截断 ${firstPlayable.trimmed_silence_sec.toFixed(2)} s`
                : "未截断 (0.00 s)"
            );
          }
        })
        .catch(() => {});
    }
  }

  init();
})();
