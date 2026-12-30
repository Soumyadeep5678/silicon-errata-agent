"use strict";

(() => {
  const els = {
    statRecords: document.getElementById("stat-records"),
    statSocs: document.getElementById("stat-socs"),
    statTriples: document.getElementById("stat-triples"),
    statSha: document.getElementById("stat-sha"),
    readyIndicator: document.getElementById("ready-indicator"),
    readyLabel: document.getElementById("ready-label"),
    modeBanner: document.getElementById("mode-banner"),
    socSelect: document.getElementById("soc-select"),
    revSelect: document.getElementById("rev-select"),
    periphSelect: document.getElementById("periph-select"),
    composeBtn: document.getElementById("compose-btn"),
    form: document.getElementById("triage-form"),
    queryInput: document.getElementById("query-input"),
    includeGithub: document.getElementById("include-github"),
    clearBtn: document.getElementById("clear-btn"),
    submitBtn: document.getElementById("submit-btn"),
    presetList: document.getElementById("preset-list"),
    errorBanner: document.getElementById("error-banner"),
    emptyState: document.getElementById("empty-state"),
    resultContent: document.getElementById("result-content"),
    verdictBadge: document.getElementById("verdict-badge"),
    verdictTarget: document.getElementById("verdict-target"),
    verdictRoute: document.getElementById("verdict-route"),
    statConfidence: document.getElementById("stat-confidence"),
    statVerify: document.getElementById("stat-verify"),
    statLatency: document.getElementById("stat-latency"),
    statSteps: document.getElementById("stat-steps"),
    verdictSummary: document.getElementById("verdict-summary"),
    countTriples: document.getElementById("count-triples"),
    countChunks: document.getElementById("count-chunks"),
    countTrace: document.getElementById("count-trace"),
    affectedSection: document.getElementById("affected-section"),
    affectedList: document.getElementById("affected-list"),
    workaroundsSection: document.getElementById("workarounds-section"),
    workaroundsList: document.getElementById("workarounds-list"),
    boundarySection: document.getElementById("boundary-section"),
    boundaryList: document.getElementById("boundary-list"),
    driverSection: document.getElementById("driver-section"),
    driverList: document.getElementById("driver-list"),
    questionsSection: document.getElementById("questions-section"),
    questionsList: document.getElementById("questions-list"),
    citationsSection: document.getElementById("citations-section"),
    citationsList: document.getElementById("citations-list"),
    triplesTbody: document.getElementById("triples-tbody"),
    chunksList: document.getElementById("chunks-list"),
    traceList: document.getElementById("trace-list"),
  };

  let socCatalog = [];

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clearEl(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function showError(msg) {
    els.errorBanner.textContent = msg;
    els.errorBanner.classList.remove("hidden");
  }

  function hideError() {
    els.errorBanner.textContent = "";
    els.errorBanner.classList.add("hidden");
  }

  function safeHref(url) {
    if (typeof url === "string" && url.startsWith("https://")) {
      return url;
    }
    return null;
  }

  function activateTab(tabName) {
    document.querySelectorAll(".tab").forEach((btn) => {
      const isActive = btn.dataset.tab === tabName;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", String(isActive));
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `panel-${tabName}`);
    });
  }

  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });

  function updateModeBanner(info) {
    if (!els.modeBanner) return;
    const budgetTripped = Boolean(info.daily_budget_tripped);
    const llmFallback = Boolean(info.llm_fallback);
    const effectiveMode = String(info.effective_llm_mode || info.llm_mode || "mock");

    if (budgetTripped) {
      els.modeBanner.textContent =
        "Daily token budget reached — automatically degraded to deterministic ontology synthesis until the next UTC day.";
      els.modeBanner.className = "mode-banner degraded";
    } else if (llmFallback) {
      els.modeBanner.textContent =
        "Upstream model unavailable — automatically degraded to deterministic ontology synthesis for this evaluation.";
      els.modeBanner.className = "mode-banner degraded";
    } else if (effectiveMode === "mock") {
      els.modeBanner.textContent =
        "Deterministic Ontology Synthesis Mode active — verdicts, revision boundaries, and citations are evaluated locally against the pinned corpus snapshot with zero token spend.";
      els.modeBanner.className = "mode-banner";
    } else {
      els.modeBanner.textContent = "";
      els.modeBanner.className = "mode-banner hidden";
    }
  }

  async function loadBootstrap() {
    try {
      const [readyRes, catRes] = await Promise.all([
        fetch("/readyz"),
        fetch("/api/v1/catalog"),
      ]);
      if (readyRes.ok) {
        els.readyIndicator.classList.add("ready");
        els.readyLabel.textContent = "Ready";
      } else {
        els.readyLabel.textContent = "Degraded";
      }
      if (!catRes.ok) return;
      const cat = await catRes.json();
      socCatalog = cat.socs || [];
      els.statRecords.textContent = String(cat.corpus?.record_count ?? "--");
      els.statSocs.textContent = String(socCatalog.length);
      els.statTriples.textContent = String(cat.corpus?.rdf_triples ?? "--");
      const sha = String(cat.corpus?.corpus_sha ?? "");
      if (els.statSha) {
        els.statSha.textContent = sha ? sha.slice(0, 8) : "--";
      }
      if (cat.runtime) {
        updateModeBanner(cat.runtime);
      }

      socCatalog.forEach((s) => {
        const opt = el("option", "", s.name);
        opt.value = s.name;
        els.socSelect.appendChild(opt);
      });
      (cat.peripherals || []).forEach((p) => {
        const opt = el("option", "", p);
        opt.value = p;
        els.periphSelect.appendChild(opt);
      });
      (cat.presets || []).forEach((preset) => {
        const chip = el("button", "preset-chip", preset.label);
        chip.type = "button";
        chip.addEventListener("click", () => {
          els.queryInput.value = preset.query;
          runTriage(preset.query, els.includeGithub.checked);
        });
        els.presetList.appendChild(chip);
      });
    } catch (_err) {
      els.readyLabel.textContent = "Offline";
    }
  }

  els.socSelect.addEventListener("change", () => {
    clearEl(els.revSelect);
    const placeholder = el("option", "", "Select revision...");
    placeholder.value = "";
    els.revSelect.appendChild(placeholder);
    const found = socCatalog.find((s) => s.name === els.socSelect.value);
    if (!found) {
      els.revSelect.disabled = true;
      return;
    }
    els.revSelect.disabled = false;
    found.revisions.forEach((r) => {
      const label = r.aliases && r.aliases.length
        ? `${r.label} (${r.aliases.join(", ")})`
        : r.label;
      const opt = el("option", "", label);
      opt.value = r.aliases && r.aliases.length ? r.label : r.label;
      els.revSelect.appendChild(opt);
    });
  });

  els.composeBtn.addEventListener("click", () => {
    const soc = els.socSelect.value;
    const rev = els.revSelect.value;
    const periph = els.periphSelect.value;
    if (!soc) {
      showError("Select an SoC family before composing a query.");
      return;
    }
    hideError();
    const parts = ["Does", soc];
    if (rev) parts.push(rev);
    parts.push("have");
    parts.push(periph ? `${periph} errata` : "any errata");
    parts.push("and what is the workaround?");
    els.queryInput.value = parts.join(" ");
  });

  els.clearBtn.addEventListener("click", () => {
    els.queryInput.value = "";
    els.socSelect.value = "";
    clearEl(els.revSelect);
    const placeholder = el("option", "", "Select revision...");
    placeholder.value = "";
    els.revSelect.appendChild(placeholder);
    els.revSelect.disabled = true;
    els.periphSelect.value = "";
    els.includeGithub.checked = false;
    hideError();
    els.resultContent.classList.add("hidden");
    els.emptyState.classList.remove("hidden");
  });

  els.form.addEventListener("submit", (event) => {
    event.preventDefault();
    const query = els.queryInput.value.trim();
    if (query.length < 3) {
      showError("Enter at least 3 characters describing the target board and peripheral.");
      return;
    }
    runTriage(query, els.includeGithub.checked);
  });

  async function runTriage(query, includeGithub) {
    hideError();
    els.submitBtn.disabled = true;
    els.submitBtn.textContent = "Analyzing...";
    try {
      const res = await fetch("/api/v1/triage", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, include_github: includeGithub }),
      });
      const data = await res.json();
      if (!res.ok) {
        showError(data.detail || `Request failed with HTTP ${res.status}.`);
        return;
      }
      renderResult(data);
    } catch (_err) {
      showError("Unable to reach the triage service. Please check connectivity and retry.");
    } finally {
      els.submitBtn.disabled = false;
      els.submitBtn.textContent = "Run Impact Analysis";
    }
  }

  function parseRevTuple(revStr) {
    const m = /^v(\d+)\.(\d+)$/i.exec(String(revStr || "").trim());
    return m ? [Number(m[1]), Number(m[2])] : null;
  }

  function compareRev(a, b) {
    const ta = parseRevTuple(a);
    const tb = parseRevTuple(b);
    if (!ta || !tb) return 0;
    return ta[0] !== tb[0] ? ta[0] - tb[0] : ta[1] - tb[1];
  }

  function renderErrataCard(item, isBoundary, targetResolvedRev) {
    const card = el("article", "record-card");
    const head = el("div", "record-card-head");
    head.appendChild(el("span", "record-code", item.errata_code));

    const badges = el("div", "badge-row");
    badges.appendChild(el("span", "rev-pill", item.peripheral));
    badges.appendChild(el("span", `sev-badge sev-${item.severity}`, item.severity));
    if (item.fixed_in_revision) {
      badges.appendChild(el("span", "rev-pill fix", `Fixed in ${item.fixed_in_revision}`));
    }
    head.appendChild(badges);
    card.appendChild(head);
    card.appendChild(el("h4", "record-title", item.title));

    const revs = item.affected_revisions || [];
    let revText;
    if (isBoundary && targetResolvedRev && revs.length > 0) {
      const allLater = revs.every((r) => compareRev(r, targetResolvedRev) > 0);
      const allEarlier = revs.every((r) => compareRev(r, targetResolvedRev) < 0);
      if (allLater) {
        revText = `Introduced in later revision(s): ${revs.join(", ")}`;
      } else if (allEarlier) {
        revText = `Fixed before ${targetResolvedRev} (previously affected: ${revs.join(", ")})`;
      } else {
        revText = `Affects other revision(s): ${revs.join(", ")}`;
      }
    } else if (isBoundary) {
      revText = `Affects other revision(s): ${revs.join(", ") || "other revisions"}`;
    } else {
      revText = `Affected revision(s): ${revs.join(", ")}`;
    }
    card.appendChild(el("p", "record-body", revText));

    const href = safeHref(item.source_url);
    if (href) {
      const a = el("a", "source-link", "View upstream errata source →");
      a.href = href;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      card.appendChild(a);
    }
    return card;
  }

  function renderResult(data) {
    const rep = data.report;
    els.emptyState.classList.add("hidden");
    els.resultContent.classList.remove("hidden");

    els.verdictBadge.textContent = rep.status;
    els.verdictBadge.className = `verdict-badge status-${rep.status}`;

    const revDisplay = rep.revision
      ? (rep.resolved_revision && rep.resolved_revision !== rep.revision
          ? `${rep.revision} → ${rep.resolved_revision}`
          : rep.revision)
      : "revision unspecified";
    if (data.metrics) {
      updateModeBanner(data.metrics);
    }
    const shortTrace = data.trace_id ? ` · trace: ${String(data.trace_id).slice(0, 12)}` : "";
    const shortSha = data.corpus_sha ? ` · sha: ${String(data.corpus_sha).slice(0, 8)}` : "";
    els.verdictTarget.textContent = `${rep.soc || "Unspecified target"} · ${revDisplay}`;
    els.verdictRoute.textContent = `route: ${data.route}${shortTrace}${shortSha}`;

    els.statConfidence.textContent = `${Math.round((rep.confidence || 0) * 100)}%`;
    els.statVerify.textContent = data.metrics.verification_status;
    els.statLatency.textContent = `${data.metrics.total_latency_ms} ms`;
    els.statSteps.textContent = String(data.metrics.step_count);
    els.verdictSummary.textContent = rep.summary;

    // Affected
    clearEl(els.affectedList);
    const affected = rep.affected_errata || [];
    els.affectedSection.classList.toggle("hidden", affected.length === 0);
    affected.forEach((item) => els.affectedList.appendChild(renderErrataCard(item, false)));

    // Workarounds
    clearEl(els.workaroundsList);
    const workarounds = rep.workarounds || [];
    els.workaroundsSection.classList.toggle("hidden", workarounds.length === 0);
    workarounds.forEach((wa) => {
      const card = el("article", "record-card");
      card.appendChild(el("div", "record-code", `${wa.errata_code} · Mitigation`));
      card.appendChild(el("p", "record-body", wa.summary));
      card.appendChild(el("span", "", ""));
      els.workaroundsList.appendChild(card);
    });

    // Boundary
    clearEl(els.boundaryList);
    const boundary = rep.not_affected_errata || [];
    els.boundarySection.classList.toggle("hidden", boundary.length === 0);
    boundary.forEach((item) =>
      els.boundaryList.appendChild(renderErrataCard(item, true, rep.resolved_revision))
    );

    // Driver issues
    clearEl(els.driverList);
    const issues = rep.driver_issues || [];
    els.driverSection.classList.toggle("hidden", issues.length === 0);
    issues.forEach((iss) => {
      const card = el("article", "record-card");
      const title = iss.number ? `#${iss.number} ${iss.title}` : iss.title;
      card.appendChild(el("h4", "record-title", title));
      if (iss.note) card.appendChild(el("p", "record-body", iss.note));
      const href = safeHref(iss.url);
      if (href) {
        const a = el("a", "source-link", "Open upstream issue →");
        a.href = href;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        card.appendChild(a);
      }
      els.driverList.appendChild(card);
    });

    // Open questions
    clearEl(els.questionsList);
    const questions = rep.open_questions || [];
    els.questionsSection.classList.toggle("hidden", questions.length === 0);
    questions.forEach((q) => els.questionsList.appendChild(el("li", "", q)));

    // Citations
    clearEl(els.citationsList);
    const citations = rep.citations || [];
    els.citationsSection.classList.toggle("hidden", citations.length === 0);
    citations.forEach((c) => {
      els.citationsList.appendChild(
        el("span", "citation-chip", `${c.source_type}: ${c.errata_id}`)
      );
    });

    // Triples tab
    const triples = data.sparql_triples || [];
    els.countTriples.textContent = String(triples.length);
    clearEl(els.triplesTbody);
    triples.forEach((t) => {
      const tr = el("tr");
      tr.appendChild(el("td", "", t.subject));
      tr.appendChild(el("td", "", t.predicate));
      tr.appendChild(el("td", "", t.object));
      els.triplesTbody.appendChild(tr);
    });

    // Chunks tab
    const chunks = data.rag_chunks || [];
    els.countChunks.textContent = String(chunks.length);
    clearEl(els.chunksList);
    chunks.forEach((ch) => {
      const card = el("article", "record-card");
      const head = el("div", "record-card-head");
      head.appendChild(el("span", "record-code", ch.chunk_id));
      const badges = el("div", "badge-row");
      badges.appendChild(el("span", "rev-pill", ch.section));
      badges.appendChild(el("span", "rev-pill", `score ${Number(ch.score).toFixed(3)}`));
      head.appendChild(badges);
      card.appendChild(head);
      card.appendChild(el("p", "record-body", ch.text));
      els.chunksList.appendChild(card);
    });

    // Trace tab
    const trace = data.trace_log || [];
    els.countTrace.textContent = String(trace.length);
    clearEl(els.traceList);
    trace.forEach((step) => {
      const row = el("div", "trace-row");
      row.appendChild(el("span", "trace-node", step.node));
      row.appendChild(el("span", `trace-status ${step.status}`, step.status));
      row.appendChild(el("span", "trace-latency", `${step.latency_ms} ms`));
      row.appendChild(el("span", "trace-diff", JSON.stringify(step.output_summary || {})));
      els.traceList.appendChild(row);
    });

    activateTab("report");
  }

  loadBootstrap();
})();
