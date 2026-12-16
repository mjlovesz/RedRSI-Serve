// Copyright 2026 RedRSI Team, RAI Studio (Xiaohongshu Inc.)
// SPDX-License-Identifier: Apache-2.0
// ott6: 站点观测台新增诊断报告与分析计划展示（兼容 RedRSI-Serve 原有 Apache-2.0 协议）

(function () {
  "use strict";

  const FALLBACK_FEED = {
    schema_version: "1.0",
    updated_at: "2026-12-15T16:30:00+08:00",
    poll_interval_seconds: 15,
    runs: [
      {
        id: "ascend-950dt-qwenvl-19x",
        status: "VERIFIED",
        featured: true,
        title_en: "16× Ascend 950DT · Qwen-VL Multimodal Agent Serving",
        title_zh: "16× Ascend 950DT · Qwen-VL 多模态 Agent 在线推理进化",
        engine: "vLLM-Ascend (v0.32.0rc / v0.34.0rc1)",
        cluster: "16× Huawei Ascend 950DT (4×4 NPUs, 96GB HBM, HCCS + Mooncake)",
        model: "Qwen-VL (~40K Context, Native Vision Resolution)",
        metric_unit: "QPS",
        baseline: 0.5,
        human_expert: 3.2,
        current_best: 9.6,
        speedup: "19.2×",
        expert_ratio: "3.0× vs. Expert",
        total_rounds: 160,
        accepted_count: 23,
        fidelity: "100% Online Eval (>2,000 tasks) · Δp = 0.0000",
        release_pkg: "vllm-ascend-16xAscend950DT-Qwen-VL",
        active_agents: ["global_coordinator", "pd_kv_transport", "spec_graph", "kernel_attn", "schedule", "comm_compile"],
        milestones: [
          { id: "M00", round: 0, val: 0.5, gain: "1.00×", tier: "Baseline", role: "runtime", scope: "Initial 1×TP16 Bring-Up", desc_en: "Out-of-the-box runnable multimodal bring-up under strict 4-metric tail-latency SLOs.", desc_zh: "原生单实例多模态跑通起点（4 项严苛尾延迟 SLO 约束）。" },
          { id: "M01", round: 6, val: 0.54, gain: "+8.0%", tier: "Tier-2", role: "schedule", scope: "mm_processor::async_decode", desc_en: "Asynchronous multimodal image decoding and host pre-processing pipeline overlap.", desc_zh: "多模态图像异步解码与 Host 预处理流水线重叠。" },
          { id: "M03", round: 16, val: 0.72, gain: "+26.3%", tier: "Tier-2", role: "kernel_attn", scope: "npu_block_sparse_attn", desc_en: "Enable block-sparse NPU attention dispatch for ~40K long-context prefill.", desc_zh: "针对 ~40K 长上下文 Prefill 启用 NPU 块稀疏注意力分发。" },
          { id: "M05", round: 24, val: 1.02, gain: "+34.2%", tier: "Tier-3", role: "pd_kv_transport", scope: "topology::8P8D_head_folding", desc_en: "Symmetric 8P:8D prefill-decode disaggregation with attention head folding.", desc_zh: "引入对称 8P:8D Prefill-Decode 分离架构与注意力头折叠。" },
          { id: "M07", round: 34, val: 2.62, gain: "+127.8%", tier: "Tier-3", role: "global_coordinator", scope: "topology::12P4D_6xP2_1xD4", desc_en: "Rebalance to asymmetric 12P:4D (6×P2 + 1×D4) topology, eliminating DP lockstep & 32K chunk splits.", desc_zh: "重构为非对称 12P:4D（6×P2 + 1×D4）分离拓扑，消除 Prefill 排队雪崩。" },
          { id: "M09", round: 48, val: 3.34, gain: "+21.5%", tier: "Tier-1", role: "schedule", scope: "prefix_stable_chat_template", desc_en: "Prefix-stabilized Jinja template eliminating cross-turn prefix drift, surpassing Human Expert (3.20 QPS).", desc_zh: "前缀稳定化多轮模板消除思考前缀漂移，超越人类专家基线（3.20 QPS）。" },
          { id: "M11", round: 63, val: 4.68, gain: "+29.3%", tier: "Tier-2", role: "schedule", scope: "mamba_manager::dual_anchor_ckpt", desc_en: "Hybrid KV/GDN tail-block prefix cache protection and dual-anchor Mamba state checkpointing.", desc_zh: "混合 KV/GDN 尾块前缀缓存保护与双锚点状态检查点复用。" },
          { id: "M12", round: 71, val: 5.9, gain: "+26.1%", tier: "Tier-2", role: "spec_graph", scope: "mtp4_bf16 + 29_bucket_static_graph", desc_en: "Lossless MTP=4 speculative decoding (BF16 lm_head) with 29-bucket NPU StaticKernel graphs.", desc_zh: "无损 MTP=4 投机解码配合 29 分桶 NPU StaticKernel 静态图捕获。" },
          { id: "M14", round: 87, val: 7.25, gain: "+16.0%", tier: "Tier-2", role: "kernel_attn", scope: "npu_chunk_gated_delta_rule_tnd", desc_en: "Native CANN TND npu_chunk_gated_delta_rule kernel eliminating layout transposes (109 → 55 ms).", desc_zh: "切换原生 CANN TND 布局 GDN 核函数消除张量转置（109 → 55 ms）。" },
          { id: "M19", round: 125, val: 8.6, gain: "+4.9%", tier: "Tier-1", role: "schedule", scope: "srpt_scheduler + numa_pin_48c", desc_en: "Work-conserving SRPT scheduling + disjoint 48-core NUMA pinning.", desc_zh: "工作守恒 SRPT 调度与 48 核无冲突 NUMA 绑核。" },
          { id: "M23", round: 157, val: 9.6, gain: "+2.1% (19.2×)", tier: "Tier-2", role: "global_coordinator", scope: "ddr5_l2_vit_cache + deep_turn_lane", desc_en: "Host DDR5 L2 shared ViT feature cache (~100 GiB) + deep-turn priority fast-lane → 9.60 QPS (19.2×).", desc_zh: "Host DDR5 L2 共享 ViT 缓存与深轮次优先快车道，最终达 9.60 QPS（19.2×）。" }
        ]
      }
    ]
  };

  const state = {
    lang: "en",
    theme: "light",
    feed: FALLBACK_FEED,
    activeRunId: "ascend-950dt-qwenvl-19x",
    selectedMilestoneIdx: -1,
    replayTimer: null,
    pollTimer: null,
    envPreset: "deepseek"
  };

  function getLang() {
    return document.documentElement.getAttribute("data-lang") || "en";
  }

  function setLang(lang) {
    const normalized = lang === "zh" ? "zh" : "en";
    state.lang = normalized;
    document.documentElement.setAttribute("data-lang", normalized);
    try { localStorage.setItem("redrsi_lang", normalized); } catch (_) {}
    const btn = document.getElementById("lang-toggle");
    if (btn) {
      btn.textContent = normalized === "en" ? "中文 / EN" : "EN / 中文";
    }
    document.querySelectorAll("option[data-en][data-zh]").forEach((opt) => {
      opt.textContent = opt.getAttribute(normalized === "zh" ? "data-zh" : "data-en");
    });
    document.querySelectorAll("input[data-val-en][data-val-zh]").forEach((inp) => {
      inp.value = inp.getAttribute(normalized === "zh" ? "data-val-zh" : "data-val-en");
    });
    document.querySelectorAll(".copy-btn").forEach((cb) => {
      if (!cb.textContent.includes("✓")) {
        const isBib = cb.hasAttribute("data-is-bibtex");
        cb.textContent = normalized === "zh" ? (isBib ? "复制 BibTeX" : "复制") : (isBib ? "Copy BibTeX" : "Copy");
      }
    });
    renderObservatory();
    updateCommandBuilder();
    updateEnvPreset(state.envPreset);
  }

  function setTheme(theme) {
    const normalized = theme === "dark" ? "dark" : "light";
    state.theme = normalized;
    document.documentElement.setAttribute("data-theme", normalized);
    try { localStorage.setItem("redrsi_theme", normalized); } catch (_) {}
    const btn = document.getElementById("theme-toggle");
    if (btn) {
      btn.textContent = normalized === "dark" ? "☀️" : "🌙";
      btn.setAttribute("title", normalized === "dark" ? "Switch to Light Editorial Theme" : "Switch to Dark Observatory Theme");
    }
  }

  function escapeHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function tierClass(tier) {
    const t = String(tier || "").toLowerCase();
    if (t.includes("1")) return "t1";
    if (t.includes("2")) return "t2";
    if (t.includes("3")) return "t3";
    return "base";
  }

  // ---------------- Live & Continuous Optimization Observatory ----------------
  function getActiveRun() {
    const runs = (state.feed && state.feed.runs) || [];
    return runs.find((r) => r.id === state.activeRunId) || runs[0] || null;
  }

  function stopReplay() {
    if (state.replayTimer) {
      clearInterval(state.replayTimer);
      state.replayTimer = null;
    }
    const btn = document.getElementById("replay-toggle-btn");
    if (btn) {
      btn.innerHTML = getLang() === "zh" ? "▶ 回放自主进化轨迹" : "▶ Replay Evolution";
    }
  }

  function toggleReplay() {
    if (state.replayTimer) {
      stopReplay();
      return;
    }
    const run = getActiveRun();
    if (!run || !run.milestones || !run.milestones.length) return;
    state.selectedMilestoneIdx = 0;
    renderObservatoryMain(run);
    const btn = document.getElementById("replay-toggle-btn");
    if (btn) {
      btn.innerHTML = getLang() === "zh" ? "⏸ 暂停回放" : "⏸ Pause Replay";
    }
    state.replayTimer = setInterval(() => {
      const currentRun = getActiveRun();
      if (!currentRun) {
        stopReplay();
        return;
      }
      if (state.selectedMilestoneIdx < currentRun.milestones.length - 1) {
        state.selectedMilestoneIdx += 1;
        renderObservatoryMain(currentRun);
      } else {
        stopReplay();
      }
    }, 950);
  }

  function renderObservatory() {
    const listEl = document.getElementById("run-selector-list");
    const updatedEl = document.getElementById("feed-updated-label");
    if (!listEl) return;

    const runs = (state.feed && state.feed.runs) || [];
    const zh = getLang() === "zh";

    if (updatedEl && state.feed && state.feed.updated_at) {
      updatedEl.textContent = state.feed.updated_at.slice(0, 10);
    }

    if (!runs.find((r) => r.id === state.activeRunId) && runs.length) {
      state.activeRunId = runs[0].id;
    }

    const summaryEl = document.getElementById("run-selector-summary");
    if (summaryEl) {
      const totalTrials = runs.reduce((acc, r) => acc + (Number(r.total_rounds) || 0), 0);
      const totalAcc = runs.reduce((acc, r) => acc + (Number(r.accepted_count) || 0), 0);
      summaryEl.innerHTML = zh
        ? `<span>共 <strong>${runs.length}</strong> 条真机轨迹</span><span><strong>${totalTrials}</strong> 轮 / <strong>${totalAcc}</strong> 项无损提交</span>`
        : `<span><strong>${runs.length}</strong> cluster streams</span><span><strong>${totalTrials}</strong> trials · <strong>${totalAcc}</strong> commits</span>`;
    }

    listEl.innerHTML = runs
      .map((r) => {
        const isActive = r.id === state.activeRunId;
        const isLive = String(r.status).toUpperCase() === "LIVE";
        const badgeLabel = isLive ? (zh ? "直播中 LIVE" : "LIVE STREAM") : (zh ? "已验证存档" : "VERIFIED");
        const title = zh ? (r.title_zh || r.title_en) : r.title_en;
        return `
          <button type="button" class="run-item-btn ${isActive ? "active" : ""}" data-run-id="${escapeHtml(r.id)}">
            <div class="run-item-top">
              <span class="status-badge ${isLive ? "live" : "verified"}">
                ${isLive ? '<span class="pulse-dot"></span>' : "✓"} ${escapeHtml(badgeLabel)}
              </span>
              <span class="run-speedup-pill">${escapeHtml(r.speedup)}</span>
            </div>
            <div class="run-item-title">${escapeHtml(title)}</div>
            <div class="run-item-meta">${escapeHtml(r.engine)} · ${escapeHtml(r.accepted_count)} ${zh ? "项无损提交" : "lossless commits"}</div>
          </button>
        `;
      })
      .join("");

    listEl.querySelectorAll(".run-item-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        stopReplay();
        state.activeRunId = btn.getAttribute("data-run-id");
        state.selectedMilestoneIdx = -1;
        renderObservatory();
      });
    });

    const activeRun = getActiveRun();
    if (activeRun) {
      if (state.selectedMilestoneIdx < 0 || state.selectedMilestoneIdx >= activeRun.milestones.length) {
        state.selectedMilestoneIdx = activeRun.milestones.length - 1;
      }
      renderObservatoryMain(activeRun);
    }
  }

  function buildTrajectorySvg(run, activeIdx) {
    const ms = run.milestones || [];
    if (!ms.length) return "";
    const zh = getLang() === "zh";
    const W = 760;
    const H = 235;
    const padL = 54;
    const padR = 24;
    const padT = 22;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const maxRound = Math.max(1, ...ms.map((m) => Number(m.round) || 0));
    const vals = ms.map((m) => Number(m.val) || 0);
    if (run.human_expert) vals.push(Number(run.human_expert));
    const minVal = 0;
    const maxVal = Math.max(...vals) * 1.12 || 1;

    const xOf = (r) => padL + (Number(r) / maxRound) * plotW;
    const yOf = (v) => padT + plotH - ((Number(v) - minVal) / (maxVal - minVal)) * plotH;

    // Grid lines
    let gridSvg = "";
    for (let i = 0; i <= 4; i++) {
      const gv = minVal + ((maxVal - minVal) * i) / 4;
      const gy = yOf(gv);
      const label = gv >= 100 ? Math.round(gv) : gv.toFixed(1);
      gridSvg += `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="rgba(148,163,184,0.16)" stroke-dasharray="3,3" />`;
      gridSvg += `<text x="${padL - 8}" y="${(gy + 4).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="11" font-family="monospace">${label}</text>`;
    }

    // X-axis ticks
    [0, 0.25, 0.5, 0.75, 1].forEach((f) => {
      const r = Math.round(maxRound * f);
      const gx = xOf(r);
      gridSvg += `<text x="${gx.toFixed(1)}" y="${H - 9}" text-anchor="middle" fill="#94a3b8" font-size="11" font-family="monospace">R${r}</text>`;
    });

    // Optional Human Expert reference line
    let expertSvg = "";
    if (run.human_expert) {
      const ey = yOf(run.human_expert);
      const elabel = zh
        ? `人类专家基线 (${run.human_expert} ${run.metric_unit})`
        : `Human Expert (${run.human_expert} ${run.metric_unit})`;
      expertSvg = `
        <line x1="${padL}" y1="${ey.toFixed(1)}" x2="${W - padR}" y2="${ey.toFixed(1)}" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="6,4" />
        <text x="${W - padR - 4}" y="${(ey - 6).toFixed(1)}" text-anchor="end" fill="#fbbf24" font-size="11" font-weight="700">${escapeHtml(elabel)}</text>
      `;
    }

    // Visible monotonic step path up to activeIdx
    const visibleMs = ms.slice(0, activeIdx + 1);
    const fullPts = ms.map((m) => `${xOf(m.round).toFixed(1)},${yOf(m.val).toFixed(1)}`).join(" ");
    const ghostLine = `<polyline points="${fullPts}" fill="none" stroke="rgba(148,163,184,0.25)" stroke-width="1.6" stroke-dasharray="3,3" />`;

    let lineD = "";
    let areaD = "";
    visibleMs.forEach((m, idx) => {
      const px = xOf(m.round).toFixed(1);
      const py = yOf(m.val).toFixed(1);
      if (idx === 0) {
        lineD += `M ${px} ${py}`;
        areaD += `M ${px} ${yOf(0).toFixed(1)} L ${px} ${py}`;
      } else {
        const prevY = yOf(visibleMs[idx - 1].val).toFixed(1);
        lineD += ` L ${px} ${prevY} L ${px} ${py}`;
        areaD += ` L ${px} ${prevY} L ${px} ${py}`;
      }
      if (idx === visibleMs.length - 1) {
        areaD += ` L ${px} ${yOf(0).toFixed(1)} Z`;
      }
    });

    const dotsSvg = ms
      .map((m, idx) => {
        const cx = xOf(m.round).toFixed(1);
        const cy = yOf(m.val).toFixed(1);
        const isCurrent = idx === activeIdx;
        const isPast = idx <= activeIdx;
        const r = isCurrent ? 6.5 : 4.2;
        const fill = isCurrent ? "#10b981" : isPast ? "#fe2345" : "#475569";
        const stroke = isCurrent ? "#ffffff" : "#0d1321";
        return `
          <g class="svg-ms-node" data-ms-idx="${idx}" style="cursor:pointer">
            <circle cx="${cx}" cy="${cy}" r="11" fill="transparent" />
            <circle cx="${cx}" cy="${cy}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="1.8" />
          </g>
        `;
      })
      .join("");

    const cur = ms[activeIdx] || ms[ms.length - 1];
    const rawCx = xOf(cur.round);
    const rawCy = yOf(cur.val);
    let anchor = "middle";
    let labelX = rawCx;
    let labelY = rawCy - 13;
    if (rawCx > W - 155) {
      anchor = "end";
      labelX = rawCx - 11;
      labelY = rawCy < padT + 22 ? rawCy + 4 : rawCy - 8;
    } else if (rawCx < padL + 95) {
      anchor = "start";
      labelX = rawCx + 11;
      labelY = rawCy - 8;
    } else if (rawCy < padT + 18) {
      labelY = rawCy + 18;
    }
    const callout = `<text x="${labelX.toFixed(1)}" y="${labelY.toFixed(1)}" text-anchor="${anchor}" fill="#34d399" font-size="11.5" font-weight="800" font-family="monospace">${escapeHtml(cur.id)}: ${cur.val} ${escapeHtml(run.metric_unit)}</text>`;

    return `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="235" role="img" aria-label="Monotonic optimization trajectory">
        <defs>
          <linearGradient id="rsiAreaGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#fe2345" stop-opacity="0.34" />
            <stop offset="100%" stop-color="#fe2345" stop-opacity="0.02" />
          </linearGradient>
        </defs>
        ${gridSvg}
        ${expertSvg}
        ${ghostLine}
        <path d="${areaD}" fill="url(#rsiAreaGrad)" />
        <path d="${lineD}" fill="none" stroke="#fe2345" stroke-width="2.6" stroke-linecap="round" />
        ${dotsSvg}
        ${callout}
      </svg>
    `;
  }

  // ott6: 新增函数：在站点观测台中渲染持久化的诊断报告、分析计划与任务笔记摘要
  function renderDiagnosisPlan(run) {
    const diag = run && run.diagnosis_report;
    const plan = run && run.analysis_plan;
    if (!diag && !plan) return "";
    const zh = getLang() === "zh";
    const d = diag || {};
    const p = plan || {};
    const base = d.baseline || {};
    const wf = base.stage_waterfall || {};
    const roof = base.roofline || {};
    const obj = p.objective || {};
    const proto = p.search_protocol || {};
    const diagnoses = (d.diagnoses || []).slice(-8).reverse();
    const directives = (p.doctor_directives || []).slice(-4).reverse();
    const latestPlans = Object.values(p.latest_by_agent || {});
    const plans = (latestPlans.length ? latestPlans : (p.plans || []).slice(-8)).slice(-10);
    const notes = p.task_notes || {};
    const hot = (d.hotspots || []).slice(0, 5);

    const diagHtml = diagnoses.map((x) => {
      const meta = [x.source || "", x.kind || "", x.agent_id || x.role || "",
        (x.round !== undefined && x.round !== null) ? `R${x.round}` : ""].filter(Boolean).map(escapeHtml).join(" · ");
      return `<div style="border:1px solid var(--border,#d8dee9);border-radius:8px;padding:8px 10px;margin-bottom:7px;">
        <div style="font-size:0.74rem;color:var(--text-muted);display:flex;justify-content:space-between;gap:8px;">
          <span>${meta || "diagnosis"}</span><span>${escapeHtml(x.status || "")}</span>
        </div>
        <div style="font-size:0.83rem;margin-top:3px;">${escapeHtml(x.diagnosis || "")}</div>
        ${x.next_round_directive && x.next_round_directive !== x.diagnosis ? `<div style="font-size:0.76rem;color:var(--text-muted);margin-top:3px;">${zh ? "指令" : "Directive"}: ${escapeHtml(x.next_round_directive)}</div>` : ""}
      </div>`;
    }).join("") || `<div style="font-size:0.8rem;color:var(--text-muted);">${zh ? "暂无诊断事件" : "No diagnosis events yet."}</div>`;

    const directiveHtml = directives.map((x) =>
      `<div style="border-left:3px solid #f59e0b;padding:5px 9px;margin-bottom:6px;font-size:0.8rem;">
        <div style="font-weight:700;">${escapeHtml(x.agent_id || x.role || "")} · R${escapeHtml(x.round ?? "—")} · ${escapeHtml(x.root_cause_category || "")}</div>
        <div>${escapeHtml(x.diagnosis || "")}</div>
        <div style="color:var(--text-muted);">${zh ? "下一轮指令" : "Next directive"}: ${escapeHtml(x.next_round_directive || "")}</div>
      </div>`).join("");

    const planHtml = plans.map((x) =>
      `<div style="border:1px solid var(--border,#d8dee9);border-radius:8px;padding:8px 10px;margin-bottom:7px;">
        <div style="font-size:0.74rem;color:var(--text-muted);display:flex;justify-content:space-between;gap:8px;">
          <span>${escapeHtml(x.agent_id || x.role || "")} · R${escapeHtml(x.round ?? "—")}</span>
          <span>${escapeHtml(x.source || "analyze")}${x.eval_mode ? " · " + escapeHtml(x.eval_mode) : ""}</span>
        </div>
        <div style="font-size:0.83rem;margin-top:3px;">${escapeHtml(x.summary || x.diagnosis || "")}</div>
        ${x.target_scope ? `<div style="font-size:0.74rem;font-family:var(--font-mono);color:#14b8a6;margin-top:3px;word-break:break-all;">${escapeHtml(x.target_scope)}</div>` : ""}
      </div>`).join("") || `<div style="font-size:0.8rem;color:var(--text-muted);">${zh ? "暂无分析计划" : "No analysis plans yet."}</div>`;

    const facts = (notes.confirmed_facts || []).slice(-8).reverse();
    const falsified = (notes.falsified_hypotheses || []).slice(-8).reverse();
    const clues = (notes.open_clues || []).slice(-8);
    const noteList = (arr, empty) => arr.length
      ? `<ul style="margin:4px 0 0;padding-left:17px;font-size:0.79rem;line-height:1.45;">${arr.map((v) => `<li style="margin-bottom:4px;">${escapeHtml(v)}</li>`).join("")}</ul>`
      : `<div style="font-size:0.78rem;color:var(--text-muted);">${empty}</div>`;

    return `
      <div class="milestone-spotlight" style="margin-bottom:12px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
          <strong>🔎 ${zh ? "诊断报告与分析计划" : "Diagnosis Report & Analysis Plan"}</strong>
          <span style="font-size:0.76rem;color:var(--text-muted);">analysis_report.json / analysis_plan.json</span>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;font-size:0.78rem;">
          <span class="meta-chip">${zh ? "主瓶颈" : "Bottleneck"}: ${escapeHtml(base.primary_bottleneck_stage || obj.primary_bottleneck_stage || "—")}</span>
          ${wf.estimated_prefill_share_pct !== undefined ? `<span class="meta-chip">Prefill ~${escapeHtml(wf.estimated_prefill_share_pct)}% / Decode ~${escapeHtml(wf.estimated_decode_share_pct ?? "—")}%</span>` : ""}
          ${roof.sol_max_output_tok_s ? `<span class="meta-chip">SOL ${escapeHtml(roof.sol_max_output_tok_s)} ${escapeHtml(run.metric_unit || "")}</span>` : ""}
          ${proto.agent_mode ? `<span class="meta-chip">${zh ? "搜索模式" : "Mode"}: ${escapeHtml(proto.agent_mode)}</span>` : ""}
          ${hot.map((h) => `<span class="meta-chip">${escapeHtml(h.kernel || "")} · ${escapeHtml(h.share_pct ?? "—")}%</span>`).join("")}
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:12px;">
          <div>
            <div style="font-size:0.82rem;font-weight:700;margin-bottom:6px;">${zh ? "📋 诊断报告" : "📋 Diagnosis Report"}</div>
            <div style="max-height:260px;overflow-y:auto;">${diagHtml}</div>
          </div>
          <div>
            <div style="font-size:0.82rem;font-weight:700;margin-bottom:6px;">${zh ? "🧭 分析计划（各角色最新）" : "🧭 Analysis Plan (latest per role)"}</div>
            ${directiveHtml ? `<div style="margin-bottom:8px;">${directiveHtml}</div>` : ""}
            <div style="max-height:260px;overflow-y:auto;">${planHtml}</div>
          </div>
        </div>
        <details style="margin-top:10px;">
          <summary style="cursor:pointer;font-size:0.8rem;font-weight:700;">🗒️ ${zh ? "持久化任务笔记（已确认事实 / 已证伪假设 / 待验证线索）" : "Persistent Task Notes (facts / falsified / open clues)"}</summary>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;margin-top:8px;">
            <div><div style="font-size:0.78rem;font-weight:700;color:#10b981;">${zh ? "已确认事实" : "Confirmed Facts"}</div>${noteList(facts, zh ? "暂无" : "None")}</div>
            <div><div style="font-size:0.78rem;font-weight:700;color:#ef4444;">${zh ? "已证伪假设" : "Falsified Hypotheses"}</div>${noteList(falsified.map((x) => `[R${x.round ?? "?"}] ${x.hypothesis || ""}${x.reason ? " — " + x.reason : ""}`), zh ? "暂无" : "None")}</div>
            <div><div style="font-size:0.78rem;font-weight:700;color:#f59e0b;">${zh ? "待验证线索" : "Open Clues"}</div>${noteList(clues, zh ? "暂无" : "None")}</div>
          </div>
        </details>
      </div>`;
  }

  function renderObservatoryMain(run) {
    const box = document.getElementById("observatory-main");
    if (!box || !run) return;
    const zh = getLang() === "zh";
    const ms = run.milestones || [];
    const activeIdx = Math.max(0, Math.min(state.selectedMilestoneIdx, ms.length - 1));
    const cur = ms[activeIdx] || ms[0];
    const title = zh ? (run.title_zh || run.title_en) : run.title_en;
    const expertSub = zh ? (run.expert_ratio_zh || run.expert_ratio || "") : (run.expert_ratio || "");
    const fidelityLabel = zh ? (run.fidelity_zh || run.fidelity || "") : (run.fidelity || "");

    const isPlaying = Boolean(state.replayTimer);
    const agentTags = (run.active_agents || [])
      .map((a) => `<span class="meta-chip">🤖 ${escapeHtml(a)}</span>`)
      .join("");

    const safePkg = /^[A-Za-z0-9._-]+$/.test(String(run.release_pkg || "")) ? String(run.release_pkg) : "";
    const releaseLink = safePkg
      ? `<a class="btn btn-outline" style="padding:6px 12px;font-size:0.8rem;" href="https://github.com/redai-studio/RedRSI-Serve/tree/main/engines/releases/${encodeURIComponent(safePkg)}" target="_blank" rel="noopener">📦 ${zh ? "获取该场景引擎 Patch" : "Get Engine Patch"}</a>`
      : "";

    const ledgerRows = ms
      .map((m, idx) => {
        const desc = zh ? (m.desc_zh || m.desc_en) : m.desc_en;
        return `
          <tr class="clickable-row ${idx === activeIdx ? "selected-row" : ""}" data-row-idx="${idx}">
            <td><code>${escapeHtml(m.id)}</code> <span style="color:var(--text-muted);font-size:0.76rem;">(R${escapeHtml(m.round)})</span></td>
            <td><span class="tier-pill ${tierClass(m.tier)}">${escapeHtml(m.tier)}</span></td>
            <td><code>${escapeHtml(m.role)}</code></td>
            <td>${escapeHtml(desc)}</td>
            <td style="font-family:var(--font-mono);font-weight:700;white-space:nowrap;">${escapeHtml(m.val)} ${escapeHtml(run.metric_unit)} <span style="color:var(--emerald);">(${escapeHtml(m.gain)})</span></td>
          </tr>
        `;
      })
      .join("");

    box.innerHTML = `
      <div class="obs-header">
        <div>
          <h3 class="obs-title">${escapeHtml(title)}</h3>
          <div class="obs-meta-row">
            <span>🖥️ ${escapeHtml(run.cluster)}</span>
            <span>·</span>
            <span>⚙️ ${escapeHtml(run.engine)}</span>
            <span>·</span>
            <span>🧠 ${escapeHtml(run.model)}</span>
          </div>
        </div>
        <div>${releaseLink}</div>
      </div>

      <div class="obs-kpis">
        <div class="obs-kpi">
          <div class="obs-kpi-label">${zh ? "起点 → 最优吞吐" : "Baseline → Best"}</div>
          <div class="obs-kpi-val">${escapeHtml(run.baseline)} → ${escapeHtml(run.current_best)} <span style="font-size:0.78rem;font-weight:600;">${escapeHtml(run.metric_unit)}</span></div>
        </div>
        <div class="obs-kpi">
          <div class="obs-kpi-label">${zh ? "总无损加速比" : "Lossless Speedup"}</div>
          <div class="obs-kpi-val highlight">${escapeHtml(run.speedup)} <span style="font-size:0.73rem;color:var(--text-muted);font-weight:600;">${escapeHtml(expertSub)}</span></div>
        </div>
        <div class="obs-kpi">
          <div class="obs-kpi-label">${zh ? "探索轮次 / 采纳提交" : "Trials / Accepted"}</div>
          <div class="obs-kpi-val">${escapeHtml(run.total_rounds)} / ${escapeHtml(run.accepted_count)}</div>
        </div>
        <div class="obs-kpi">
          <div class="obs-kpi-label">${zh ? "端到端无损验收" : "Fidelity Gate"}</div>
          <div class="obs-kpi-val emerald">✓ ${escapeHtml(fidelityLabel)}</div>
        </div>
      </div>

      <div class="chart-box">
        <div class="chart-toolbar">
          <div style="font-size:0.81rem;font-weight:700;color:#cbd5e1;">
            ${zh ? "严格单调性能前沿轨迹（点击任意节点检视代码改动）" : "Strictly Monotonic Frontier Trajectory (Click any node to inspect commit)"}
          </div>
          <div class="chart-controls">
            <button type="button" id="replay-toggle-btn" class="replay-btn">
              ${isPlaying ? (zh ? "⏸ 暂停回放" : "⏸ Pause Replay") : (zh ? "▶ 回放自主进化轨迹" : "▶ Replay Evolution")}
            </button>
          </div>
        </div>
        <div class="chart-svg-wrap">
          ${buildTrajectorySvg(run, activeIdx)}
        </div>
      </div>

      ${cur ? `
      <div class="milestone-spotlight">
        <div class="spotlight-top">
          <strong>${escapeHtml(cur.id)} (Round ${escapeHtml(cur.round)})</strong>
          <span class="tier-pill ${tierClass(cur.tier)}">${escapeHtml(cur.tier)}</span>
          <span>Agent: <code>${escapeHtml(cur.role)}</code></span>
          <span>Scope: <code>${escapeHtml(cur.scope)}</code></span>
          <span style="color:var(--emerald);font-weight:800;">→ ${escapeHtml(cur.val)} ${escapeHtml(run.metric_unit)} (${escapeHtml(cur.gain)})</span>
        </div>
        <div style="font-size:0.88rem;color:var(--text-main);">
          ${escapeHtml(zh ? (cur.desc_zh || cur.desc_en) : cur.desc_en)}
        </div>
      </div>
      ` : ""}

      ${renderDiagnosisPlan(run)}

      <div style="margin-bottom:10px;display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
        <span style="font-size:0.77rem;font-weight:700;color:var(--text-muted);">${zh ? "协同专家流：" : "Active Specialist Streams:"}</span>
        ${agentTags}
      </div>

      <div class="ledger-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>${zh ? "里程碑 (轮次)" : "ID (Round)"}</th>
              <th>${zh ? "热更新层级" : "Verify Tier"}</th>
              <th>${zh ? "专家角色" : "Agent Role"}</th>
              <th>${zh ? "自主合成引擎 / 系统优化内容" : "Synthesized Engine / System Optimization"}</th>
              <th>${zh ? "实测收益" : "Verified Metric"}</th>
            </tr>
          </thead>
          <tbody>${ledgerRows}</tbody>
        </table>
      </div>
    `;

    const replayBtn = document.getElementById("replay-toggle-btn");
    if (replayBtn) {
      replayBtn.addEventListener("click", toggleReplay);
    }

    box.querySelectorAll(".svg-ms-node").forEach((node) => {
      node.addEventListener("click", () => {
        stopReplay();
        state.selectedMilestoneIdx = Number(node.getAttribute("data-ms-idx")) || 0;
        renderObservatoryMain(run);
      });
    });

    box.querySelectorAll("tr.clickable-row").forEach((row) => {
      row.addEventListener("click", () => {
        stopReplay();
        state.selectedMilestoneIdx = Number(row.getAttribute("data-row-idx")) || 0;
        renderObservatoryMain(run);
      });
    });
  }

  async function loadFeedAndSchedulePoll() {
    // Security: strictly load same-origin ./data/live_runs.json committed by repository maintainers only.
    // Arbitrary external ?feed= URLs are intentionally forbidden to prevent feed spoofing / injection attacks.
    const feedUrl = "./data/live_runs.json";
    try {
      const resp = await fetch(feedUrl, { cache: "no-store", credentials: "same-origin" });
      if (resp.ok) {
        const data = await resp.json();
        if (data && Array.isArray(data.runs) && data.runs.length) {
          state.feed = data;
          const liveRun = data.runs.find((r) => String(r.status).toUpperCase() === "LIVE");
          if (liveRun && !state._initializedLive) {
            state.activeRunId = liveRun.id;
            state._initializedLive = true;
          }
          renderObservatory();
        }
      }
    } catch (_) {
      // Offline file:// fallback stays on FALLBACK_FEED seamlessly
    }

    if (state.pollTimer) clearTimeout(state.pollTimer);
    const hasLive = ((state.feed && state.feed.runs) || []).some((r) => String(r.status).toUpperCase() === "LIVE");
    if (hasLive) {
      const sec = Math.max(10, Number(state.feed.poll_interval_seconds) || 15);
      state.pollTimer = setTimeout(loadFeedAndSchedulePoll, sec * 1000);
    }
  }

  // ---------------- Interactive Tutorial Command Builder ----------------
  function updateEnvPreset(preset) {
    state.envPreset = preset;
    document.querySelectorAll("[data-env-preset]").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-env-preset") === preset);
    });
    const out = document.getElementById("env-preset-code");
    if (!out) return;
    const zh = getLang() === "zh";
    const keyComment = zh ? "sk-替换为你的真实API_KEY" : "sk-your-real-api-key";
    let baseUrl = "https://api.deepseek.com/v1";
    let model = "deepseek-chat";
    if (preset === "openai") {
      baseUrl = "https://api.openai.com/v1";
      model = "gpt-5.4";
    } else if (preset === "local") {
      baseUrl = "http://127.0.0.1:8000/v1";
      model = "DeepSeek-V3";
    }
    out.textContent =
`cp .redrsi.env.example .redrsi.env
cat > .redrsi.env << 'EOF'
OPENAI_BASE_URL="${baseUrl}"
OPENAI_API_KEY="${preset === "local" ? "EMPTY" : keyComment}"
OPENAI_MODEL="${model}"
EOF

# ${zh ? "一键校验模型路径、加速器与大模型 API 连通性：" : "Verify model directory, accelerators, and LLM API connectivity:"}
./redrsi-serve doctor --model /path/to/your/local/model --check-api${zh ? " --lang zh" : ""}`;
  }

  function updateCommandBuilder() {
    const engineEl = document.getElementById("cb-engine");
    const modelEl = document.getElementById("cb-model");
    const budgetEl = document.getElementById("cb-budget");
    const baselineEl = document.getElementById("cb-baseline");
    const modeEl = document.getElementById("cb-mode");
    const outEl = document.getElementById("cb-output-code");
    if (!engineEl || !outEl) return;

    const engine = engineEl.value;
    const model = (modelEl.value || "/workspace/models/Qwen-27B").trim();
    const budget = budgetEl.value;
    const baseline = baselineEl.value;
    const execMode = modeEl.value;
    const zh = getLang() === "zh";

    const engineKind = engine === "vllm-ascend" ? "vllm" : engine;
    const lines = [
      "./redrsi-serve start \\",
      `  --model ${model} \\`,
      "  --engine-src auto \\",
      `  --engine-kind ${engineKind} \\`
    ];
    if (baseline === "minimal") {
      lines.push("  --minimal-baseline \\");
    }
    lines.push("  --allow-cold-restart \\");
    lines.push(`  --max-minutes ${budget}${execMode === "daemon" ? " \\" : ""}`);
    if (execMode === "daemon") {
      lines.push("  --daemon");
    }

    const followUp = execMode === "daemon"
      ? `\n\n# ${zh ? "查看实时双语终端看板（按 L 切换中英，按 Q 退出看板不中断后台优化）：" : "Attach live bilingual Terminal TUI ([L] toggles EN/中文, [Q] detaches safely):"}\n./redrsi-serve tui${zh ? " --lang zh" : ""}\n# ${zh ? "或通过 SSH 端口转发打开本地网页观测台：http://127.0.0.1:8899" : "Or view the auto-started Web Observatory at http://127.0.0.1:8899"}`
      : `\n\n# ${zh ? "当前为前台交互看板模式；若通过 SSH 远程连接，推荐切回后台守护模式 (--daemon)" : "Running attached interactive TUI; use Detached Daemon mode over remote SSH"}`;

    outEl.textContent = lines.join("\n") + followUp;
  }

  // ---------------- Generic Tabs, Filters, Copy, Lightbox ----------------
  function initTabs() {
    document.querySelectorAll("[data-tab-group]").forEach((bar) => {
      const group = bar.getAttribute("data-tab-group");
      bar.querySelectorAll("[data-tab-target]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const targetId = btn.getAttribute("data-tab-target");
          bar.querySelectorAll("[data-tab-target]").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          document.querySelectorAll(`[data-tab-panel="${group}"]`).forEach((panel) => {
            panel.classList.toggle("active", panel.id === targetId);
          });
        });
      });
    });
  }

  function initEngineFilters() {
    const filterBar = document.getElementById("engine-filter-bar");
    if (!filterBar) return;
    filterBar.querySelectorAll("[data-engine-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tag = btn.getAttribute("data-engine-filter");
        filterBar.querySelectorAll("[data-engine-filter]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const visibleCards = [];
        document.querySelectorAll("[data-engine-tags]").forEach((card) => {
          card.style.gridColumn = "";
          const tags = (card.getAttribute("data-engine-tags") || "").split(/\s+/);
          const show = tag === "all" || tags.includes(tag);
          card.style.display = show ? "" : "none";
          if (show) visibleCards.push(card);
        });
        // Prevent any half-row empty slot when filtered card count is odd (e.g., 5 SGLang or 1 vLLM)
        if (visibleCards.length % 2 === 1) {
          visibleCards[visibleCards.length - 1].style.gridColumn = "1 / -1";
        }
      });
    });
  }

  function initCopyButtons() {
    document.addEventListener("click", (e) => {
      const btn = e.target.closest(".copy-btn");
      if (!btn) return;
      const targetId = btn.getAttribute("data-copy-target");
      let text = "";
      if (targetId) {
        const el = document.getElementById(targetId);
        if (el) text = el.textContent;
      } else {
        const win = btn.closest(".code-window");
        const pre = win ? win.querySelector("pre") : null;
        if (pre) text = pre.textContent;
      }
      if (!text) return;
      navigator.clipboard.writeText(text.trim()).then(() => {
        const orig = btn.textContent;
        btn.textContent = getLang() === "zh" ? "✓ 已复制" : "✓ Copied!";
        setTimeout(() => { btn.textContent = orig; }, 1600);
      });
    });
  }

  function initLightbox() {
    const modal = document.getElementById("img-lightbox");
    const modalImg = document.getElementById("img-lightbox-target");
    if (!modal || !modalImg) return;
    document.querySelectorAll(".figure-frame img").forEach((img) => {
      img.addEventListener("click", () => {
        modalImg.src = img.currentSrc || img.src;
        modalImg.alt = img.alt || "";
        modal.classList.add("open");
      });
    });
    modal.addEventListener("click", () => modal.classList.remove("open"));
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") modal.classList.remove("open");
    });
  }

  function initAssetFallbacks() {
    // Seamless dual compatibility: "./assets/..." on deployed GitHub Pages root, "../assets/..." when previewed from /site/
    document.querySelectorAll("img[data-fallback-src]").forEach((img) => {
      img.addEventListener("error", function onErr() {
        const fb = img.getAttribute("data-fallback-src");
        if (fb && img.getAttribute("src") !== fb) {
          img.setAttribute("src", fb);
        }
        img.removeEventListener("error", onErr);
      });
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initAssetFallbacks();
    initTabs();
    initEngineFilters();
    initCopyButtons();
    initLightbox();

    const urlParams = new URLSearchParams(window.location.search);
    let savedLang = urlParams.get("lang");
    if (!savedLang) {
      try { savedLang = localStorage.getItem("redrsi_lang"); } catch (_) {}
    }
    if (!savedLang) {
      savedLang = (navigator.language || "").toLowerCase().startsWith("zh") ? "zh" : "en";
    }

    let savedTheme = null;
    try { savedTheme = localStorage.getItem("redrsi_theme"); } catch (_) {}

    setTheme(savedTheme || "light");
    setLang(savedLang);

    const langBtn = document.getElementById("lang-toggle");
    if (langBtn) {
      langBtn.addEventListener("click", () => setLang(getLang() === "en" ? "zh" : "en"));
    }
    const themeBtn = document.getElementById("theme-toggle");
    if (themeBtn) {
      themeBtn.addEventListener("click", () => setTheme(state.theme === "dark" ? "light" : "dark"));
    }

    document.querySelectorAll("[data-env-preset]").forEach((b) => {
      b.addEventListener("click", () => updateEnvPreset(b.getAttribute("data-env-preset")));
    });

    ["cb-engine", "cb-model", "cb-budget", "cb-baseline", "cb-mode"].forEach((id) => {
      const el = document.getElementById(id);
      if (el) {
        el.addEventListener("change", updateCommandBuilder);
        el.addEventListener("input", updateCommandBuilder);
      }
    });

    loadFeedAndSchedulePoll();
  });
})();
