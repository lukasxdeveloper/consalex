/* ConsAlex Neural Studio — Frontend Controller */
(function () {
  const $ = (id) => document.getElementById(id);

  let dockedCore = null;
  let inspectorCore = null;
  let lastEventId = 0;
  let autoTrainRunning = false;
  let selectedInspectorNodeId = null;
  let chatHistory = [];

  function esc(s) {
    return String(s || "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  }

  function formatMd(text) {
    return esc(text)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\n/g, "<br/>");
  }

  function fmtDate(ts) {
    if (!ts) return "";
    try {
      return new Date(ts * 1000).toLocaleString("pt-BR", { hour: "2-digit", minute: "2-digit", day: "2-digit", month: "2-digit" });
    } catch { return ""; }
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
    return data;
  }

  // ---- Tabs ----
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $("tab-" + btn.dataset.tab).classList.add("active");
      if (btn.dataset.tab === "search") loadEntities("");
      if (btn.dataset.tab === "metrics") refreshStats();
    });
  });

  // ---- Core 3D Init ----
  function initCores() {
    dockedCore = new window.JarvisCore3D($("coreCanvas"), {
      interactive: false,
      tooltipEl: $("coreTooltip"),
      onNodeClick: (nodeId) => openInspector(nodeId),
      onBackgroundClick: () => openInspector(null),
    });

    inspectorCore = new window.JarvisCore3D($("inspectorCanvas"), {
      interactive: true,
      tooltipEl: $("inspectorTooltip"),
      onNodeClick: (nodeId) => selectInspectorNode(nodeId),
    });
  }

  // ---- Refresh Graph & Stats ----
  async function refreshGraph() {
    try {
      const data = await api("/api/core/graph?limit=150");
      dockedCore.setData(data);
      updateStatsUI(data.stats, data.auto_train);
    } catch (e) {
      console.error(e);
    }
  }

  async function refreshStats() {
    try {
      const st = await api("/api/stats");
      updateStatsUI(st, st.auto_train);
      renderMetricsTab(st);
    } catch (e) {
      console.error(e);
    }
  }

  function updateStatsUI(st, at) {
    if (!st) return;
    $("statNodes").textContent = st.total_nodes;
    $("statChunks").textContent = st.total_chunks;
    $("statEdges").textContent = st.total_edges;
    $("statEntities").textContent = st.total_entities;
    $("coreEnergyTitle").textContent = "Energia do Núcleo: " + st.growth_level + "%";

    autoTrainRunning = Boolean(at && at.running);
    const btn = $("btnAutoTrain");
    btn.classList.toggle("running", autoTrainRunning);
    $("btnAutoTrainLabel").textContent = autoTrainRunning ? "Pausar Auto-Treino" : "Auto-Treino";

    if (at && at.offline) {
      $("statusLine").textContent = "Modo Offline — base local 100% operacional (" + st.total_nodes + " fontes)";
    } else if (autoTrainRunning) {
      $("statusLine").textContent = "Auto-Treino ativo (" + (at.lang_mode || "pt").toUpperCase() + ") • Último: " + (at.last_title || "buscando artigo...");
    } else {
      $("statusLine").textContent = "Núcleo Neural Online • " + st.total_nodes + " fontes • " + st.total_edges + " filamentos ativos";
    }
  }

  function renderMetricsTab(st) {
    const bt = st.by_type || {};
    $("metricsCards").innerHTML = [
      { v: st.total_nodes, l: "Total de Fontes" },
      { v: st.total_chunks, l: "Blocos Indexados" },
      { v: st.total_edges, l: "Filamentos Sinápticos" },
      { v: st.growth_level + "%", l: "Energia do Núcleo" },
      { v: bt.auto_treino || 0, l: "Auto-Treino (Wiki)" },
      { v: (bt.texto || 0) + (bt.markdown || 0), l: "Texto & Markdown" },
      { v: bt.imagem || 0, l: "Imagens (OCR)" },
      { v: bt.pasta || 0, l: "Arquivos de Pastas" },
    ].map((m) => '<div class="metric-box"><div class="val">' + m.v + '</div><div class="lbl">' + m.l + '</div></div>').join("");

    const runs = st.recent_runs || [];
    $("trainingRunsList").innerHTML = runs.length
      ? runs.map((r) =>
          '<div class="result-item">' +
          '<div class="result-title"><span>' + esc((r.mode || "").toUpperCase()) + " — " + esc(r.note || "") + '</span><span class="muted">' + fmtDate(r.created_at) + '</span></div>' +
          '<div class="result-snippet">+' + r.nodes_added + ' nós • +' + r.chunks_added + ' blocos • +' + r.edges_built + ' filamentos • perda: ' + r.loss + ' • coerência: ' + Math.round((r.coherence || 0) * 100) + '% (' + r.duration_ms + ' ms)</div>' +
          '</div>'
        ).join("")
      : '<p class="muted">Nenhum ciclo registrado ainda.</p>';
  }

  function pushLiveFeed(msg) {
    const list = $("liveFeedList");
    const first = list.querySelector(".muted");
    if (first && list.children.length === 1) list.innerHTML = "";
    const div = document.createElement("div");
    div.className = "feed-item";
    div.textContent = "• " + msg;
    list.prepend(div);
    while (list.children.length > 18) list.removeChild(list.lastChild);
  }

  // ---- Event Polling ----
  async function pollEvents() {
    try {
      const data = await api("/api/events?since=" + lastEventId);
      const evs = data.events || [];
      let shouldRefresh = false;
      for (const ev of evs) {
        lastEventId = Math.max(lastEventId, ev.id);
        pushLiveFeed(ev.message);
        if (ev.kind === "node_trained" || ev.kind === "core_optimized" || ev.kind === "folder_ingested") {
          shouldRefresh = true;
          dockedCore.triggerPulse(ev.payload && ev.payload.node_id);
          if (!$("inspectorModal").classList.contains("hidden")) {
            inspectorCore.triggerPulse(ev.payload && ev.payload.node_id);
          }
        }
      }
      if (shouldRefresh) {
        await refreshGraph();
        if (!$("inspectorModal").classList.contains("hidden")) {
          await refreshInspectorData();
        }
      } else if (data.auto_train) {
        autoTrainRunning = Boolean(data.auto_train.running);
        $("btnAutoTrain").classList.toggle("running", autoTrainRunning);
        $("btnAutoTrainLabel").textContent = autoTrainRunning ? "Pausar Auto-Treino" : "Auto-Treino";
      }
    } catch (_) {}
  }

  // ---- Chat ----
  function appendMsg(role, text, sources = []) {
    const feed = $("chatFeed");
    const wrap = document.createElement("div");
    wrap.className = "msg " + role;
    const srcHtml = sources && sources.length
      ? '<div class="msg-sources">' + sources.map((s) =>
          '<button class="src-pill" data-node-id="' + s.id + '">' + esc(s.source_type) + ': ' + esc(s.title) + '</button>'
        ).join("") + '</div>'
      : "";
    wrap.innerHTML =
      '<div class="msg-avatar">' + (role === "user" ? "EU" : "CA") + '</div>' +
      '<div class="msg-body"><div class="msg-content">' + formatMd(text) + '</div>' + srcHtml + '</div>';
    wrap.querySelectorAll(".src-pill").forEach((b) => {
      const nid = Number(b.dataset.nodeId);
      if (nid > 0) b.addEventListener("click", () => openInspector(nid));
    });
    feed.appendChild(wrap);
    feed.scrollTop = feed.scrollHeight;
  }

  async function sendChat(text) {
    const q = (text || "").trim();
    if (!q) return;
    appendMsg("user", q);
    $("chatInput").value = "";
    try {
      const res = await api("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: q, history: chatHistory.slice(-6) }),
      });
      chatHistory.push({ role: "user", text: q }, { role: "bot", text: res.reply });
      appendMsg("bot", res.reply, res.sources || []);
      if (res.sources && res.sources[0] && res.sources[0].id > 0) {
        dockedCore.triggerPulse(res.sources[0].id);
      }
    } catch (err) {
      appendMsg("bot", "Erro ao consultar o núcleo: " + err.message);
    }
  }

  $("chatForm").addEventListener("submit", (e) => {
    e.preventDefault();
    sendChat($("chatInput").value);
  });
  document.querySelectorAll(".chip").forEach((c) => {
    c.addEventListener("click", () => sendChat(c.dataset.prompt));
  });

  // ---- Ingest: Text / Markdown ----
  $("btnIngestText").addEventListener("click", async () => {
    const title = $("txtTitle").value.trim();
    const tags = $("txtTags").value.trim();
    const source_type = $("txtType").value;
    const text = $("txtBody").value.trim();
    if (!text) return alert("Cole algum texto ou Markdown primeiro!");
    $("btnIngestText").disabled = true;
    try {
      const r = await api("/api/ingest/text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title, tags, source_type, text }),
      });
      $("txtTitle").value = "";
      $("txtBody").value = "";
      pushLiveFeed("Adicionado: " + r.title + " (+" + r.chunks + " blocos, +" + r.edges + " filamentos)");
      dockedCore.triggerPulse(r.id);
      await refreshGraph();
    } catch (e) {
      alert("Erro: " + e.message);
    } finally {
      $("btnIngestText").disabled = false;
    }
  });

  // ---- Ingest: Files & Images (OCR) ----
  const dz = $("dropzone");
  const fi = $("fileInput");
  dz.addEventListener("click", () => fi.click());
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer.files.length) uploadFiles(e.dataTransfer.files);
  });
  fi.addEventListener("change", () => {
    if (fi.files.length) uploadFiles(fi.files);
    fi.value = "";
  });

  async function uploadFiles(fileList) {
    const fb = $("uploadFeedback");
    fb.textContent = "Processando " + fileList.length + " arquivo(s) (imagens passam por OCR offline)...";
    const fd = new FormData();
    for (const f of fileList) fd.append("files", f);
    fd.append("caption", $("fileCaption").value.trim());
    fd.append("tags", $("fileTags").value.trim());
    try {
      const data = await api("/api/ingest/file", { method: "POST", body: fd });
      const lines = (data.results || []).map((r) =>
        r.ok
          ? "OK: " + r.file + " (+" + (r.chunks || 0) + " blocos" + (r.ocr_chars ? ", OCR " + r.ocr_chars + " chars" : "") + ")"
          : "Erro em " + r.file + ": " + r.error
      );
      fb.textContent = lines.join(" | ");
      await refreshGraph();
    } catch (e) {
      fb.textContent = "Erro no upload: " + e.message;
    }
  }

  // ---- Ingest: Folder ----
  $("btnIngestFolder").addEventListener("click", async () => {
    const path = $("folderPath").value.trim();
    const tags = $("folderTags").value.trim();
    if (!path) return alert("Informe o caminho completo da pasta.");
    const fb = $("folderFeedback");
    fb.textContent = "Varrendo e absorvendo arquivos da pasta...";
    $("btnIngestFolder").disabled = true;
    try {
      const r = await api("/api/ingest/folder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path, tags }),
      });
      fb.textContent = "Pasta absorvida! " + r.ingested + " arquivos treinados (" + r.chunks + " blocos), " + r.skipped + " ignorados.";
      await refreshGraph();
    } catch (e) {
      fb.textContent = "Erro: " + e.message;
    } finally {
      $("btnIngestFolder").disabled = false;
    }
  });

  // ---- Search & Entities ----
  async function runKnowledgeSearch() {
    const q = $("knowledgeSearchInput").value.trim();
    if (!q) return;
    const data = await api("/api/search?q=" + encodeURIComponent(q) + "&limit=15");
    const box = $("searchResults");
    if (!data.results.length) {
      box.innerHTML = '<p class="muted">Nenhum resultado encontrado para "' + esc(q) + '".</p>';
      return;
    }
    box.innerHTML = data.results.map((r) =>
      '<div class="result-item" data-id="' + r.node_id + '">' +
      '<div class="result-title"><span>' + esc(r.title) + '</span><span class="tag">' + esc(r.source_type) + '</span></div>' +
      '<div class="result-snippet">' + esc((r.text || "").slice(0, 220)) + '...</div>' +
      '</div>'
    ).join("");
    box.querySelectorAll(".result-item").forEach((el) => {
      el.addEventListener("click", () => openInspector(Number(el.dataset.id)));
    });
    loadEntities(q);
  }
  $("btnKnowledgeSearch").addEventListener("click", runKnowledgeSearch);
  $("knowledgeSearchInput").addEventListener("keydown", (e) => { if (e.key === "Enter") runKnowledgeSearch(); });

  async function loadEntities(q) {
    try {
      const data = await api("/api/entities?q=" + encodeURIComponent(q || "") + "&limit=50");
      const box = $("entityList");
      box.innerHTML = (data.entities || []).map((e) =>
        '<div class="result-item" data-id="' + e.node_id + '">' +
        '<div class="result-title"><span>' + esc(e.name) + '</span><span class="muted">' + e.refs + ' ref(s)</span></div>' +
        '<div class="result-snippet">' + esc((e.definition || e.source_title || "").slice(0, 170)) + '</div>' +
        '</div>'
      ).join("") || '<p class="muted">Nenhuma entidade encontrada.</p>';
      box.querySelectorAll(".result-item").forEach((el) => {
        el.addEventListener("click", () => openInspector(Number(el.dataset.id)));
      });
    } catch (_) {}
  }

  // ---- Topbar Buttons ----
  $("btnAutoTrain").addEventListener("click", async () => {
    try {
      if (autoTrainRunning) {
        await api("/api/autotrain/stop", { method: "POST" });
      } else {
        await api("/api/autotrain/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ lang: $("autoLang").value, interval: 4.5 }),
        });
      }
      await refreshGraph();
    } catch (e) {
      alert("Erro no Auto-Treino: " + e.message);
    }
  });

  $("btnStepAutoOnce").addEventListener("click", async () => {
    $("btnStepAutoOnce").disabled = true;
    try {
      const r = await api("/api/autotrain/once", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ lang: $("autoLang").value }),
      });
      if (!r.ok) pushLiveFeed(r.error || "Falha ao buscar artigo.");
      await refreshGraph();
      await refreshStats();
    } finally {
      $("btnStepAutoOnce").disabled = false;
    }
  });

  $("btnTrainNow").addEventListener("click", async () => {
    $("btnTrainNow").disabled = true;
    try {
      await api("/api/train", { method: "POST" });
      dockedCore.triggerPulse(null);
      await refreshGraph();
      await refreshStats();
    } finally {
      $("btnTrainNow").disabled = false;
    }
  });

  $("btnExport").addEventListener("click", () => {
    window.location.href = "/api/export";
  });

  // ---- Full-Screen Expanded Core Inspector ----
  $("btnExpandCore").addEventListener("click", () => openInspector(null));
  $("btnCloseInspector").addEventListener("click", closeInspector);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !$("inspectorModal").classList.contains("hidden")) closeInspector();
  });

  async function openInspector(focusNodeId) {
    $("inspectorModal").classList.remove("hidden");
    setTimeout(() => inspectorCore.resize(), 40);
    await refreshInspectorData();
    if (focusNodeId) {
      await selectInspectorNode(focusNodeId);
    }
  }

  function closeInspector() {
    $("inspectorModal").classList.add("hidden");
  }

  async function refreshInspectorData() {
    const q = $("inspectorSearch").value.trim();
    const type = $("inspectorTypeFilter").value;
    const [graphData, listData] = await Promise.all([
      api("/api/core/graph?limit=220&type=" + encodeURIComponent(type) + "&q=" + encodeURIComponent(q)),
      api("/api/nodes?limit=220&type=" + encodeURIComponent(type) + "&q=" + encodeURIComponent(q)),
    ]);
    inspectorCore.setData(graphData);
    $("inspectorCount").textContent = listData.total + " itens";

    const listEl = $("inspectorNodesList");
    listEl.innerHTML = (listData.items || []).map((n) =>
      '<div class="node-row' + (n.id === selectedInspectorNodeId ? " selected" : "") + '" data-id="' + n.id + '">' +
      '<div class="node-row-title">' + esc(n.title) + '</div>' +
      '<div class="node-row-meta"><span>' + esc(n.source_type.toUpperCase()) + ' • ' + n.chunks + ' blocos</span><span>' + fmtDate(n.trained_at) + '</span></div>' +
      '</div>'
    ).join("") || '<p class="muted">Nenhum item encontrado com este filtro.</p>';

    listEl.querySelectorAll(".node-row").forEach((el) => {
      el.addEventListener("click", () => selectInspectorNode(Number(el.dataset.id)));
    });
  }

  $("inspectorSearch").addEventListener("input", () => refreshInspectorData());
  $("inspectorTypeFilter").addEventListener("change", () => refreshInspectorData());

  async function selectInspectorNode(nodeId) {
    selectedInspectorNodeId = nodeId;
    inspectorCore.setSelected(nodeId);
    document.querySelectorAll(".node-row").forEach((r) => r.classList.toggle("selected", Number(r.dataset.id) === nodeId));
    try {
      const d = await api("/api/nodes/" + nodeId);
      const thumbHtml = d.thumb_url ? '<img class="detail-thumb" src="' + esc(d.thumb_url) + '" alt="Preview" />' : "";
      const ocrHtml = d.metadata && d.metadata.ocr_text
        ? '<div class="detail-section"><h4>Texto Extraído por OCR</h4><div class="chunk-card">' + esc(d.metadata.ocr_text) + '</div></div>'
        : "";
      const kwHtml = (d.keywords || []).map((k) => '<span class="tag">' + esc(k) + '</span>').join("");
      const factsHtml = (d.facts || []).map((f) => '<div class="chunk-card">' + esc(f) + '</div>').join("");
      const neighHtml = (d.neighbors || []).map((nb) =>
        '<button class="src-pill" data-nid="' + nb.id + '">' + esc(nb.title) + ' (' + esc(nb.shared_terms || "link") + ')</button>'
      ).join("");
      const chunksHtml = (d.chunks || []).slice(0, 12).map((c) =>
        '<div class="chunk-card"><div class="chunk-heading">' + esc(c.heading || ("Bloco #" + (c.chunk_index + 1))) + '</div>' + esc(c.text) + '</div>'
      ).join("");

      $("inspectorDetail").innerHTML =
        thumbHtml +
        '<h3>' + esc(d.title) + '</h3>' +
        '<p class="subtitle">' + esc(d.source_type.toUpperCase()) + ' • ' + d.lang.toUpperCase() + ' • ' + d.chunk_count + ' blocos • ' + d.char_count + ' chars</p>' +
        '<div class="detail-actions">' +
          '<button class="btn btn-glass btn-sm" id="btnReindexNode">Re-indexar</button>' +
          '<button class="btn btn-danger btn-sm" id="btnDeleteNode">Remover Fonte</button>' +
        '</div>' +
        ocrHtml +
        (factsHtml ? '<div class="detail-section"><h4>Fatos & Definições Aprendidas</h4>' + factsHtml + '</div>' : "") +
        (kwHtml ? '<div class="detail-section"><h4>Palavras-Chave</h4><div class="tag-list">' + kwHtml + '</div></div>' : "") +
        (neighHtml ? '<div class="detail-section"><h4>Filamentos Conectados</h4><div class="tag-list">' + neighHtml + '</div></div>' : "") +
        '<div class="detail-section"><h4>Blocos Treinados (' + (d.chunks || []).length + ')</h4>' + chunksHtml + '</div>';

      $("inspectorDetail").querySelectorAll("[data-nid]").forEach((b) => {
        b.addEventListener("click", () => selectInspectorNode(Number(b.dataset.nid)));
      });
      $("btnReindexNode").addEventListener("click", async () => {
        await api("/api/nodes/" + nodeId + "/reindex", { method: "POST" });
        inspectorCore.triggerPulse(nodeId);
        await refreshInspectorData();
        await selectInspectorNode(nodeId);
      });
      $("btnDeleteNode").addEventListener("click", async () => {
        if (!confirm("Remover esta fonte do núcleo?")) return;
        await api("/api/nodes/" + nodeId, { method: "DELETE" });
        selectedInspectorNodeId = null;
        $("inspectorDetail").innerHTML = '<div class="detail-empty"><h3>Fonte removida</h3><p class="muted">Selecione outro nó no núcleo.</p></div>';
        await refreshGraph();
        await refreshInspectorData();
      });
    } catch (e) {
      $("inspectorDetail").innerHTML = '<div class="detail-empty"><p class="muted">Erro ao carregar nó: ' + esc(e.message) + '</p></div>';
    }
  }

  // ---- Boot ----
  initCores();
  refreshGraph();
  setInterval(pollEvents, 1800);
})();
