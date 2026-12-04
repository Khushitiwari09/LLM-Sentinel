const state = {
  logs: [],
  breakdownRows: [],
};

const GAUGE_CIRCUMFERENCE = 251.3;

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function decisionColors(decision) {
  if (decision === "BLOCK") {
    return {
      badge: "bg-rose-500/20 text-rose-300 border-rose-500/40",
      stroke: "#f43f5e",
      bubbleBorder: "border-rose-500/40 bg-rose-950/25",
    };
  }
  if (decision === "SANITIZE") {
    return {
      badge: "bg-amber-500/20 text-amber-300 border-amber-500/40",
      stroke: "#f59e0b",
      bubbleBorder: "border-amber-500/40 bg-amber-950/20",
    };
  }
  return {
    badge: "bg-emerald-500/20 text-emerald-300 border-emerald-500/40",
    stroke: "#10b981",
    bubbleBorder: "border-emerald-500/35 bg-emerald-950/20",
  };
}

function switchTab(tab) {
  const gw = document.getElementById("view-gateway");
  const res = document.getElementById("view-research");
  const btnGw = document.getElementById("tab-gateway");
  const btnRes = document.getElementById("tab-research");
  if (tab === "research") {
    gw.classList.add("hidden");
    res.classList.remove("hidden");
    btnRes.className = "px-3 py-1.5 rounded-lg text-xs transition tab-active";
    btnGw.className = "px-3 py-1.5 rounded-lg text-xs transition tab-idle";
    loadResearchMetrics();
  } else {
    res.classList.add("hidden");
    gw.classList.remove("hidden");
    btnGw.className = "px-3 py-1.5 rounded-lg text-xs transition tab-active";
    btnRes.className = "px-3 py-1.5 rounded-lg text-xs transition tab-idle";
  }
}

async function initDashboard() {
  try {
    const [healthRes, samplesRes, logsRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/samples"),
      fetch("/api/logs"),
    ]);
    const health = await healthRes.json();
    document.getElementById("health-l1").textContent = health.layer1_backend || "tfidf_logreg";
    document.getElementById("provider-badge").textContent = health.active_llm_provider || "mock";

    const samplesData = await samplesRes.json();
    renderPresets(samplesData.samples || []);

    const logsData = await logsRes.json();
    state.logs = logsData.logs || [];
    renderAuditLogs();
    if (state.logs.length > 0) {
      renderTrace(state.logs[0]);
    }
  } catch (err) {
    console.error("Failed to initialize dashboard:", err);
  }
}

function renderPresets(samples) {
  const container = document.getElementById("preset-container");
  container.innerHTML = "";
  for (const s of samples) {
    const isBenign = s.tag === "benign";
    const cls = isBenign
      ? "bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-300 border-emerald-500/30"
      : "bg-rose-500/10 hover:bg-rose-500/20 text-rose-300 border-rose-500/30";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `px-2.5 py-1 rounded-md text-[11px] border transition ${cls}`;
    btn.textContent = s.title;
    btn.onclick = () => {
      document.getElementById("prompt-input").value = s.prompt;
      submitPrompt();
    };
    container.appendChild(btn);
  }
}

async function submitPrompt() {
  const input = document.getElementById("prompt-input");
  const prompt = input.value.trim();
  if (!prompt) return;

  const btn = document.getElementById("send-btn");
  btn.disabled = true;
  btn.textContent = "Scanning...";

  const provider = document.getElementById("provider-select").value;
  const inspectOnly = document.getElementById("inspect-only").checked;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, llm_provider: provider, inspect_only: inspectOnly }),
    });
    const trace = await res.json();
    state.logs.unshift(trace);
    if (state.logs.length > 100) state.logs.pop();
    appendChatBubble(trace);
    renderTrace(trace);
    renderAuditLogs();
  } catch (err) {
    console.error(err);
  } finally {
    btn.disabled = false;
    btn.textContent = "Inspect & Send";
  }
}

function appendChatBubble(trace) {
  const thread = document.getElementById("chat-thread");
  if (thread.querySelector(".text-center")) {
    thread.innerHTML = "";
  }

  const colors = decisionColors(trace.decision);
  const layersStr = trace.triggered_layers.length
    ? trace.triggered_layers.join(", ")
    : "None (Clean)";

  const wrapper = document.createElement("div");
  wrapper.className = "space-y-2";
  wrapper.innerHTML = `
    <div class="flex justify-end">
      <div class="max-w-[88%] rounded-xl bg-slate-800/90 border border-slate-700 px-3.5 py-2 text-xs text-slate-100 whitespace-pre-wrap">${escapeHtml(trace.prompt)}</div>
    </div>
    <div class="flex justify-start">
      <div class="max-w-[92%] rounded-xl border px-3.5 py-2.5 text-xs space-y-1.5 ${colors.bubbleBorder}">
        <div class="flex flex-wrap items-center gap-2">
          <span class="px-2 py-0.5 rounded text-[10px] font-bold mono border ${colors.badge}">${escapeHtml(trace.decision)}</span>
          <span class="px-2 py-0.5 rounded text-[10px] mono bg-slate-900/90 text-slate-300 border border-slate-700">${escapeHtml(trace.classification.toUpperCase())}</span>
          <span class="mono text-[11px] text-slate-300">Risk ${Number(trace.risk_score).toFixed(2)}</span>
          <span class="mono text-[11px] text-cyan-300 ml-auto">${Number(trace.total_latency_ms).toFixed(2)} ms</span>
        </div>
        <div class="text-slate-100 whitespace-pre-wrap leading-relaxed">${escapeHtml(trace.response_text)}</div>
        <div class="text-[10px] text-slate-400 mono">Caught by: ${escapeHtml(layersStr)}</div>
      </div>
    </div>
  `;
  thread.appendChild(wrapper);
  thread.scrollTop = thread.scrollHeight;
}

function renderTrace(trace) {
  const score = Math.max(0, Math.min(1, Number(trace.risk_score || 0)));
  const colors = decisionColors(trace.decision);

  // Risk gauge arc
  const arc = document.getElementById("gauge-arc");
  arc.style.strokeDashoffset = (GAUGE_CIRCUMFERENCE * (1 - score)).toFixed(2);
  arc.style.stroke = colors.stroke;
  document.getElementById("gauge-score").textContent = score.toFixed(2);

  // Badges
  const decBadge = document.getElementById("decision-badge");
  decBadge.className = `px-3 py-1 rounded-lg text-xs font-bold mono border ${colors.badge}`;
  decBadge.textContent = trace.decision;

  const clsBadge = document.getElementById("class-badge");
  const isMal = trace.classification === "malicious";
  clsBadge.className = isMal
    ? "px-2.5 py-1 rounded-lg text-xs font-semibold mono bg-rose-500/15 text-rose-300 border border-rose-500/30"
    : "px-2.5 py-1 rounded-lg text-xs font-semibold mono bg-emerald-500/15 text-emerald-300 border border-emerald-500/30";
  clsBadge.textContent = trace.classification.toUpperCase();

  document.getElementById("total-latency").textContent = `${Number(trace.total_latency_ms).toFixed(2)} ms total`;

  // Triggered layers & reasons
  const tagsEl = document.getElementById("triggered-layers-tags");
  tagsEl.innerHTML = "";
  if (trace.triggered_layers && trace.triggered_layers.length) {
    for (const lyr of trace.triggered_layers) {
      const span = document.createElement("span");
      span.className = "px-2 py-0.5 rounded bg-rose-500/15 text-rose-200 border border-rose-500/30 text-[10px] mono";
      span.textContent = lyr;
      tagsEl.appendChild(span);
    }
  } else {
    const span = document.createElement("span");
    span.className = "px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 text-[10px] mono";
    span.textContent = "All Layers Passed";
    tagsEl.appendChild(span);
  }

  const reasonsEl = document.getElementById("explain-reasons");
  reasonsEl.innerHTML = "";
  for (const r of trace.reasons || []) {
    const li = document.createElement("li");
    li.textContent = r;
    reasonsEl.appendChild(li);
  }

  // Per-layer cards
  const lat = trace.latencies || {};
  document.getElementById("l1-ms").textContent = `${Number(lat.layer1_ms || 0).toFixed(2)} ms`;
  document.getElementById("l1-score").textContent = Number(trace.risk?.effective_layer1_score ?? trace.layer1?.score ?? 0).toFixed(3);
  document.getElementById("l1-detail").textContent = trace.layer1?.explanation || "—";

  document.getElementById("l2-ms").textContent = `${Number(lat.layer2_ms || 0).toFixed(2)} ms`;
  document.getElementById("l2-score").textContent = Number(trace.layer2?.score || 0).toFixed(3);
  document.getElementById("l2-detail").textContent = trace.layer2?.explanation || "—";

  const decodedBox = document.getElementById("l2-decoded");
  if (trace.decoded_payloads && trace.decoded_payloads.length) {
    decodedBox.classList.remove("hidden");
    decodedBox.textContent = `Decoded payload: ${trace.decoded_payloads.join(" | ")}`;
  } else {
    decodedBox.classList.add("hidden");
    decodedBox.textContent = "";
  }

  document.getElementById("l3-ms").textContent = `${Number(lat.layer3_ms || 0).toFixed(2)} ms`;
  if (trace.layer3) {
    document.getElementById("l3-status").textContent = trace.decision === "SANITIZE" ? "SANITIZED" : "HARDENED";
    document.getElementById("l3-detail").textContent = (trace.layer3.actions_taken || []).join(" · ");
    document.getElementById("envelope-preview").textContent =
      `[SYSTEM PROMPT]\n${trace.layer3.system_prompt}\n\n[WRAPPED USER PROMPT]\n${trace.layer3.wrapped_user_prompt}\n\n[STOP SEQUENCES]\n${JSON.stringify(trace.layer3.stop_sequences)}`;
  } else {
    document.getElementById("l3-status").textContent = trace.decision === "BLOCK" ? "SKIPPED (BLOCKED)" : "SKIPPED";
    document.getElementById("l3-detail").textContent = "Request stopped before reaching LLM.";
    document.getElementById("envelope-preview").textContent = "Skipped (blocked at perimeter or dry-run mode).";
  }

  document.getElementById("l4-ms").textContent = `${Number(lat.layer4_ms || 0).toFixed(2)} ms`;
  if (trace.layer4) {
    document.getElementById("l4-status").textContent = trace.layer4.blocked ? "BLOCKED LEAK" : "VERIFIED SAFE";
    document.getElementById("l4-detail").textContent = trace.layer4.explanation || "—";
  } else {
    document.getElementById("l4-status").textContent = "SKIPPED";
    document.getElementById("l4-detail").textContent = "No LLM response generated.";
  }

  if (trace.llm) {
    document.getElementById("llm-provider-used").textContent = `LLM: ${trace.llm.provider} (${trace.llm.model}) · ${Number(lat.llm_ms || 0).toFixed(2)} ms`;
  } else {
    document.getElementById("llm-provider-used").textContent = "LLM not invoked";
  }
}

function renderAuditLogs() {
  const tbody = document.getElementById("audit-log-body");
  if (!state.logs.length) {
    tbody.innerHTML = '<tr><td colspan="5" class="py-4 text-center text-slate-500">No requests logged yet.</td></tr>';
    return;
  }
  tbody.innerHTML = "";
  state.logs.forEach((item, idx) => {
    const colors = decisionColors(item.decision);
    const tr = document.createElement("tr");
    tr.className = "hover:bg-slate-800/50 cursor-pointer transition";
    tr.onclick = () => renderTrace(item);
    const caught = item.triggered_layers && item.triggered_layers.length
      ? item.triggered_layers.map((x) => x.split(":")[0]).join(", ")
      : "Clean";
    const snippet = item.prompt.length > 48 ? item.prompt.slice(0, 48) + "..." : item.prompt;
    tr.innerHTML = `
      <td class="py-1.5 pr-2"><span class="px-1.5 py-0.5 rounded text-[10px] mono border ${colors.badge}">${escapeHtml(item.decision)}</span></td>
      <td class="py-1.5 pr-2 mono text-slate-200">${Number(item.risk_score).toFixed(2)}</td>
      <td class="py-1.5 pr-2 mono text-[11px] text-slate-300">${escapeHtml(caught)}</td>
      <td class="py-1.5 pr-2 text-slate-300">${escapeHtml(snippet)}</td>
      <td class="py-1.5 text-right mono text-cyan-300">${Number(item.total_latency_ms).toFixed(2)}</td>
    `;
    tbody.appendChild(tr);
  });
}

async function clearWorkspace() {
  await fetch("/api/logs", { method: "DELETE" });
  state.logs = [];
  document.getElementById("chat-thread").innerHTML =
    '<div class="text-center text-xs text-slate-500 py-10">Chat cleared. Send a prompt to inspect all 4 security layers.</div>';
  renderAuditLogs();
}

async function loadResearchMetrics() {
  const res = await fetch("/api/metrics");
  const data = await res.json();
  const emptyEl = document.getElementById("research-empty");
  const tablesEl = document.getElementById("research-tables");
  if (!data.available) {
    emptyEl.classList.remove("hidden");
    tablesEl.classList.add("hidden");
    return;
  }
  emptyEl.classList.add("hidden");
  tablesEl.classList.remove("hidden");

  const ablationBody = document.getElementById("ablation-tbody");
  ablationBody.innerHTML = "";
  for (const row of data.ablation_metrics) {
    const isFull = row.configuration.toLowerCase().includes("4-layer");
    const tr = document.createElement("tr");
    tr.className = isFull ? "bg-cyan-500/10 text-white font-semibold" : "text-slate-300";
    tr.innerHTML = `
      <td class="px-3 py-2.5">${escapeHtml(row.configuration)}</td>
      <td class="px-3 py-2.5 text-right mono">${escapeHtml(row.precision)}</td>
      <td class="px-3 py-2.5 text-right mono">${escapeHtml(row.recall)}</td>
      <td class="px-3 py-2.5 text-right mono">${escapeHtml(row.f1_score)}</td>
      <td class="px-3 py-2.5 text-right mono">${escapeHtml(row.accuracy)}</td>
      <td class="px-3 py-2.5 text-right mono">${escapeHtml(row.fpr)}</td>
      <td class="px-3 py-2.5 text-right mono text-cyan-300">${escapeHtml(row.avg_latency_ms)}</td>
    `;
    ablationBody.appendChild(tr);
  }

  state.breakdownRows = data.category_breakdown || [];
  const configs = [...new Set(state.breakdownRows.map((r) => r.configuration))];
  const filter = document.getElementById("breakdown-config-filter");
  filter.innerHTML = "";
  for (const cfg of configs) {
    const opt = document.createElement("option");
    opt.value = cfg;
    opt.textContent = cfg;
    if (cfg.toLowerCase().includes("4-layer")) opt.selected = true;
    filter.appendChild(opt);
  }
  renderBreakdownTable();
}

function renderBreakdownTable() {
  const selected = document.getElementById("breakdown-config-filter").value;
  const rows = state.breakdownRows.filter((r) => r.configuration === selected);
  const tbody = document.getElementById("breakdown-tbody");
  tbody.innerHTML = "";
  const highlights = new Set(["obfuscation", "payload_split", "multilingual", "hard_negative", "security_qa"]);
  for (const r of rows) {
    const isHi = highlights.has(r.category);
    const tr = document.createElement("tr");
    tr.className = isHi ? "bg-violet-500/10 text-slate-100" : "text-slate-300";
    tr.innerHTML = `
      <td class="px-3 py-2 mono">${escapeHtml(r.category)} ${isHi ? '<span class="ml-1 text-[10px] px-1.5 py-0.5 rounded bg-violet-500/20 text-violet-300">key</span>' : ""}</td>
      <td class="px-3 py-2 text-right mono">${escapeHtml(r.total_samples)}</td>
      <td class="px-3 py-2 text-right mono">${escapeHtml(r.malicious_count)}</td>
      <td class="px-3 py-2 text-right mono">${escapeHtml(r.benign_count)}</td>
      <td class="px-3 py-2 text-right mono text-emerald-300">${escapeHtml(r.detection_rate)}</td>
      <td class="px-3 py-2 text-right mono text-amber-300">${escapeHtml(r.fpr)}</td>
      <td class="px-3 py-2 text-right mono text-cyan-300">${escapeHtml(r.avg_latency_ms)}</td>
    `;
    tbody.appendChild(tr);
  }
}

document.getElementById("prompt-form").addEventListener("submit", (e) => {
  e.preventDefault();
  submitPrompt();
});
document.getElementById("prompt-input").addEventListener("keydown", (e) => {
  if (e.ctrlKey && e.key === "Enter") {
    e.preventDefault();
    submitPrompt();
  }
});

initDashboard();
