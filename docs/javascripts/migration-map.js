(() => {
  "use strict";

  const PAGE_SIZES = [25, 50, 100, 250];
  const STATUS_LABELS = {
    ported: "ported",
    partial: "partial",
    inert_unless_enabled: "inert_unless_enabled",
    headless_plotting: "headless_plotting",
    unused: "unused",
    unimplemented: "unimplemented",
    deferred: "deferred",
    not_applicable: "not_applicable",
  };
  const payloadCache = new Map();

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function addUnique(set, value) {
    if (!value) {
      return;
    }
    const norm = String(value).trim().toLowerCase();
    if (norm) {
      set.add(norm);
    }
  }

  function buildExactKeys(row) {
    const keys = new Set();
    addUnique(keys, row.mesa_name);
    if (row.kind === "control" && row.namelist) {
      addUnique(keys, `${row.namelist}::${row.mesa_name}`);
      addUnique(keys, `${row.namelist}.${row.mesa_name}`);
    }
    if (row.kind === "routine" && row.mesa_name && row.mesa_name.includes("::")) {
      const idx = row.mesa_name.indexOf("::");
      const canonical = row.mesa_name.slice(idx + 2);
      addUnique(keys, canonical);
      if (canonical.includes("::")) {
        addUnique(keys, canonical.slice(canonical.lastIndexOf("::") + 2));
      }
      if (canonical.includes("@") && !canonical.startsWith("@")) {
        const bare = canonical.split("@", 1)[0];
        addUnique(keys, bare);
        if (bare.includes("::")) {
          addUnique(keys, bare.slice(bare.lastIndexOf("::") + 2));
        }
      }
    }
    if (row.python_name) {
      addUnique(keys, row.python_name);
      if (row.python_name.includes(".")) {
        addUnique(
          keys,
          row.python_name.slice(row.python_name.lastIndexOf(".") + 1)
        );
      }
    }
    if (row.rust_target) {
      addUnique(keys, row.rust_target);
      const sepIdx = row.rust_target.indexOf("::");
      const head =
        sepIdx === -1 ? row.rust_target : row.rust_target.slice(0, sepIdx);
      const symPart =
        sepIdx === -1 ? "" : row.rust_target.slice(sepIdx + 2);
      addUnique(keys, head.split(":", 1)[0]);
      if (symPart) {
        for (const sym of symPart.split("+")) {
          addUnique(keys, sym);
          if (sym.includes("::")) {
            addUnique(keys, sym.slice(sym.lastIndexOf("::") + 2));
          }
        }
      }
    }
    return keys;
  }

  function indexRows(rows) {
    return rows.map((row) => {
      const pkg =
        row.mesa_source && row.mesa_source.includes("/")
          ? row.mesa_source.split("/", 1)[0]
          : "";
      const issuesText = Array.isArray(row.issues) ? row.issues.join(" ") : "";
      const evidenceTag =
        row.evidence_measured === false ? "not measured (#2058)" : "measured";
      const haystack = [
        row.namelist || "",
        row.mesa_name || "",
        row.mesa_source || "",
        row.rust_target || "",
        row.python_name || "",
        row.transform || "",
        row.evidence || "",
        evidenceTag,
        issuesText,
        row.read_when || "",
        row.notes || "",
      ]
        .join("\n")
        .toLowerCase();
      return {
        row,
        pkg,
        haystack,
        exactKeys: buildExactKeys(row),
      };
    });
  }

  function resolveJsonUrl(root) {
    const link = root.querySelector(".spyres-map-json-source a");
    if (link && link.getAttribute("href")) {
      return new URL(link.getAttribute("href"), window.location.href).href;
    }
    const fallback = root.dataset.mapJson || "";
    return new URL(fallback, window.location.href).href;
  }

  async function loadPayload(url) {
    if (payloadCache.has(url)) {
      return payloadCache.get(url);
    }
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} loading ${url}`);
    }
    const data = await resp.json();
    payloadCache.set(url, data);
    return data;
  }

  function parseIssueHref(tag, issueBase) {
    const hashIdx = tag.indexOf("#");
    if (hashIdx === -1) {
      return null;
    }
    const num = tag.slice(hashIdx + 1).trim();
    if (!/^[1-9][0-9]*$/.test(num)) {
      return null;
    }
    const repoPrefix = tag.slice(0, hashIdx).trim();
    if (repoPrefix && /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(repoPrefix)) {
      return `https://github.com/${repoPrefix}/issues/${num}`;
    }
    if (!issueBase) {
      return null;
    }
    return `${issueBase.replace(/\/+$/, "")}/${num}`;
  }

  function renderCellMeta(parent, label, value, isCode) {
    if (!value) {
      return;
    }
    const line = el("div", "spyres-map-meta");
    const keySpan = el("span", "spyres-map-meta-label", `${label}: `);
    line.appendChild(keySpan);
    if (isCode) {
      line.appendChild(el("code", "spyres-map-code", value));
    } else {
      line.appendChild(document.createTextNode(value));
    }
    parent.appendChild(line);
  }

  function renderRows(tbody, slice, issueBase) {
    const frag = document.createDocumentFragment();
    if (slice.length === 0) {
      const tr = el("tr", "spyres-map-empty-row");
      const td = el(
        "td",
        "spyres-map-empty-cell",
        "No matching entries found. Clear filters or broaden your search."
      );
      td.colSpan = 5;
      tr.appendChild(td);
      frag.appendChild(tr);
      tbody.replaceChildren(frag);
      return;
    }

    for (const item of slice) {
      const row = item.row;
      const tr = document.createElement("tr");

      // 1. MESA Item
      const tdMesa = el("td", "spyres-map-col-mesa");
      const head = el("div", "spyres-map-primary");
      if (row.namelist) {
        head.appendChild(el("span", "spyres-map-namelist", `&${row.namelist}`));
        head.appendChild(document.createTextNode(" "));
      }
      head.appendChild(el("code", "spyres-map-code", row.mesa_name));
      tdMesa.appendChild(head);
      renderCellMeta(tdMesa, "Source", row.mesa_source, true);
      tr.appendChild(tdMesa);

      // 2. Status
      const tdStatus = el("td", "spyres-map-col-status");
      const badge = el(
        "span",
        `spyres-map-badge spyres-map-badge--${row.status}`,
        STATUS_LABELS[row.status] || row.status
      );
      tdStatus.appendChild(badge);
      tr.appendChild(tdStatus);

      // 3. SPYRES Target
      const tdTarget = el("td", "spyres-map-col-target");
      if (row.rust_target) {
        const rustDiv = el("div", "spyres-map-primary");
        rustDiv.appendChild(el("code", "spyres-map-code", row.rust_target));
        tdTarget.appendChild(rustDiv);
      } else {
        tdTarget.appendChild(el("span", "spyres-map-muted", "(none)"));
      }
      renderCellMeta(tdTarget, "Python", row.python_name, true);
      tr.appendChild(tdTarget);

      // 4. Transform & Read-When
      const tdTransform = el("td", "spyres-map-col-transform");
      if (row.transform) {
        tdTransform.appendChild(el("code", "spyres-map-code", row.transform));
      } else {
        tdTransform.appendChild(el("span", "spyres-map-muted", "(none)"));
      }
      renderCellMeta(tdTransform, "Read when", row.read_when, false);
      tr.appendChild(tdTransform);

      // 5. Evidence, Issues & Notes
      const tdEvidence = el("td", "spyres-map-col-evidence");
      if (row.evidence) {
        tdEvidence.appendChild(
          el("div", "spyres-map-evidence-text", row.evidence)
        );
      } else {
        tdEvidence.appendChild(el("span", "spyres-map-muted", "(none)"));
      }
      if (row.evidence_measured === false) {
        const marker = el("div", "spyres-map-unmeasured", "not measured (");
        const href2058 = parseIssueHref("#2058", issueBase);
        if (href2058) {
          const a = el("a", "spyres-map-issue-link", "#2058");
          a.href = href2058;
          a.target = "_blank";
          a.rel = "noopener noreferrer";
          marker.appendChild(a);
        } else {
          marker.appendChild(document.createTextNode("#2058"));
        }
        marker.appendChild(document.createTextNode(")"));
        tdEvidence.appendChild(marker);
      }
      if (Array.isArray(row.issues) && row.issues.length > 0) {
        const issuesDiv = el("div", "spyres-map-issues");
        issuesDiv.appendChild(el("span", "spyres-map-meta-label", "Issues: "));
        row.issues.forEach((tag, idx) => {
          if (idx > 0) {
            issuesDiv.appendChild(document.createTextNode(", "));
          }
          const href = parseIssueHref(tag, issueBase);
          if (href) {
            const a = el("a", "spyres-map-issue-link", tag);
            a.href = href;
            a.target = "_blank";
            a.rel = "noopener noreferrer";
            issuesDiv.appendChild(a);
          } else {
            issuesDiv.appendChild(document.createTextNode(tag));
          }
        });
        tdEvidence.appendChild(issuesDiv);
      }
      renderCellMeta(tdEvidence, "Notes", row.notes, false);
      tr.appendChild(tdEvidence);

      frag.appendChild(tr);
    }

    tbody.replaceChildren(frag);
  }

  function buildWidget(root, payload) {
    const mount = root.querySelector("[data-map-mount]");
    if (!mount) {
      return;
    }
    const issueBase = root.dataset.issueBase || "";
    const totalEl = root.querySelector("[data-map-total]");
    if (totalEl && typeof payload.total === "number") {
      totalEl.textContent = payload.total.toLocaleString();
    }

    const items = indexRows(payload.rows || []);
    const params = new URLSearchParams(window.location.search);

    const state = {
      query: params.get("q") || "",
      status: params.get("status") || "",
      namelist: params.get("namelist") || "",
      pkg: params.get("pkg") || "",
      exact: params.get("exact") === "1",
      pageSize: 50,
      page: 1,
    };

    const wrapper = el("div", "spyres-map-widget");
    const toolbar = el("div", "spyres-map-toolbar");

    // Search input + Clear
    const searchGroup = el("div", "spyres-map-field spyres-map-field--search");
    const searchLabel = el("label", "spyres-map-label", "Search");
    const searchInputId = `spyres-map-q-${payload.kind || "map"}`;
    searchLabel.htmlFor = searchInputId;
    const searchInput = document.createElement("input");
    searchInput.type = "search";
    searchInput.id = searchInputId;
    searchInput.className = "spyres-map-input";
    searchInput.placeholder =
      "MESA name, Rust target, Python name, source, or #issue";
    searchInput.value = state.query;
    searchGroup.appendChild(searchLabel);
    searchGroup.appendChild(searchInput);
    toolbar.appendChild(searchGroup);

    // Status select
    const statusGroup = el("div", "spyres-map-field");
    const statusId = `spyres-map-status-${payload.kind || "map"}`;
    const statusLabel = el("label", "spyres-map-label", "Status");
    statusLabel.htmlFor = statusId;
    const statusSelect = document.createElement("select");
    statusSelect.id = statusId;
    statusSelect.className = "spyres-map-select";
    statusSelect.appendChild(el("option", "", "All statuses"));
    statusSelect.firstChild.value = "";
    const sc = payload.status_counts || {};
    for (const [stKey, stVal] of Object.entries(sc)) {
      const opt = el("option", "", `${stKey} (${stVal.toLocaleString()})`);
      opt.value = stKey;
      if (state.status === stKey) {
        opt.selected = true;
      }
      statusSelect.appendChild(opt);
    }
    statusGroup.appendChild(statusLabel);
    statusGroup.appendChild(statusSelect);
    toolbar.appendChild(statusGroup);

    // Optional namelist filter
    let namelistSelect = null;
    if (Array.isArray(payload.namelists) && payload.namelists.length > 0) {
      const nlGroup = el("div", "spyres-map-field");
      const nlId = `spyres-map-nl-${payload.kind || "map"}`;
      const nlLabel = el("label", "spyres-map-label", "Namelist");
      nlLabel.htmlFor = nlId;
      namelistSelect = document.createElement("select");
      namelistSelect.id = nlId;
      namelistSelect.className = "spyres-map-select";
      const allNl = el("option", "", "All namelists");
      allNl.value = "";
      namelistSelect.appendChild(allNl);
      for (const nl of payload.namelists) {
        const opt = el("option", "", `&${nl}`);
        opt.value = nl;
        if (state.namelist === nl) {
          opt.selected = true;
        }
        namelistSelect.appendChild(opt);
      }
      nlGroup.appendChild(nlLabel);
      nlGroup.appendChild(namelistSelect);
      toolbar.appendChild(nlGroup);
    }

    // Optional MESA package filter
    let pkgSelect = null;
    if (Array.isArray(payload.packages) && payload.packages.length > 1) {
      const pkgGroup = el("div", "spyres-map-field");
      const pkgId = `spyres-map-pkg-${payload.kind || "map"}`;
      const pkgLabel = el("label", "spyres-map-label", "MESA module");
      pkgLabel.htmlFor = pkgId;
      pkgSelect = document.createElement("select");
      pkgSelect.id = pkgId;
      pkgSelect.className = "spyres-map-select";
      const allPkg = el("option", "", "All modules");
      allPkg.value = "";
      pkgSelect.appendChild(allPkg);
      for (const pkg of payload.packages) {
        const opt = el("option", "", pkg);
        opt.value = pkg;
        if (state.pkg === pkg) {
          opt.selected = true;
        }
        pkgSelect.appendChild(opt);
      }
      pkgGroup.appendChild(pkgLabel);
      pkgGroup.appendChild(pkgSelect);
      toolbar.appendChild(pkgGroup);
    }

    // Page size select
    const sizeGroup = el("div", "spyres-map-field");
    const sizeId = `spyres-map-size-${payload.kind || "map"}`;
    const sizeLabel = el("label", "spyres-map-label", "Rows / page");
    sizeLabel.htmlFor = sizeId;
    const sizeSelect = document.createElement("select");
    sizeSelect.id = sizeId;
    sizeSelect.className = "spyres-map-select";
    for (const sz of PAGE_SIZES) {
      const opt = el("option", "", String(sz));
      opt.value = String(sz);
      if (sz === state.pageSize) {
        opt.selected = true;
      }
      sizeSelect.appendChild(opt);
    }
    sizeGroup.appendChild(sizeLabel);
    sizeGroup.appendChild(sizeSelect);
    toolbar.appendChild(sizeGroup);

    // Exact checkbox + Reset button
    const optionsRow = el("div", "spyres-map-options");
    const exactLabel = el("label", "spyres-map-checkbox-label");
    const exactCheck = document.createElement("input");
    exactCheck.type = "checkbox";
    exactCheck.checked = state.exact;
    exactLabel.appendChild(exactCheck);
    exactLabel.appendChild(document.createTextNode(" Exact identifier match"));
    optionsRow.appendChild(exactLabel);

    const resetBtn = el("button", "spyres-map-btn", "Reset filters");
    resetBtn.type = "button";
    optionsRow.appendChild(resetBtn);

    const summaryBar = el("div", "spyres-map-summary");

    // Table container
    const tableWrap = el("div", "spyres-map-table-wrap");
    const table = el("table", "spyres-map-table");
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    for (const title of [
      "MESA Item & Source",
      "Status",
      "SPYRES Target",
      "Transform & Read-When",
      "Evidence & Issues",
    ]) {
      headRow.appendChild(el("th", "", title));
    }
    thead.appendChild(headRow);
    const tbody = document.createElement("tbody");
    table.appendChild(thead);
    table.appendChild(tbody);
    tableWrap.appendChild(table);

    // Pagination bar
    const pager = el("div", "spyres-map-pager");
    const btnFirst = el("button", "spyres-map-btn", "First");
    const btnPrev = el("button", "spyres-map-btn", "Prev");
    const pageInfo = el("span", "spyres-map-page-info", "");
    const btnNext = el("button", "spyres-map-btn", "Next");
    const btnLast = el("button", "spyres-map-btn", "Last");
    for (const b of [btnFirst, btnPrev, btnNext, btnLast]) {
      b.type = "button";
    }
    pager.appendChild(btnFirst);
    pager.appendChild(btnPrev);
    pager.appendChild(pageInfo);
    pager.appendChild(btnNext);
    pager.appendChild(btnLast);

    wrapper.appendChild(toolbar);
    wrapper.appendChild(optionsRow);
    wrapper.appendChild(summaryBar);
    wrapper.appendChild(tableWrap);
    wrapper.appendChild(pager);
    mount.replaceChildren(wrapper);

    function syncUrl() {
      if (!window.history || !window.history.replaceState) {
        return;
      }
      const next = new URLSearchParams();
      if (state.query.trim()) {
        next.set("q", state.query.trim());
      }
      if (state.status) {
        next.set("status", state.status);
      }
      if (state.namelist) {
        next.set("namelist", state.namelist);
      }
      if (state.pkg) {
        next.set("pkg", state.pkg);
      }
      if (state.exact) {
        next.set("exact", "1");
      }
      const qs = next.toString();
      const target =
        window.location.pathname +
        (qs ? `?${qs}` : "") +
        window.location.hash;
      window.history.replaceState(null, "", target);
    }

    function applyAndRender() {
      const qRaw = state.query.trim().toLowerCase();
      const tokens = qRaw ? qRaw.split(/\s+/).filter(Boolean) : [];
      const filtered = [];
      for (const item of items) {
        if (state.status && item.row.status !== state.status) {
          continue;
        }
        if (state.namelist && item.row.namelist !== state.namelist) {
          continue;
        }
        if (state.pkg && item.pkg !== state.pkg) {
          continue;
        }
        if (tokens.length > 0) {
          if (state.exact) {
            if (!item.exactKeys.has(qRaw)) {
              continue;
            }
          } else {
            let ok = true;
            for (const tok of tokens) {
              if (!item.haystack.includes(tok)) {
                ok = false;
                break;
              }
            }
            if (!ok) {
              continue;
            }
          }
        }
        filtered.push(item);
      }

      const totalRows = items.length;
      const matchCount = filtered.length;
      const totalPages = Math.max(1, Math.ceil(matchCount / state.pageSize));
      if (state.page > totalPages) {
        state.page = totalPages;
      }
      if (state.page < 1) {
        state.page = 1;
      }
      const startIdx = (state.page - 1) * state.pageSize;
      const endIdx = Math.min(startIdx + state.pageSize, matchCount);
      const slice = filtered.slice(startIdx, endIdx);

      if (matchCount === 0) {
        summaryBar.textContent = `Showing 0 of ${totalRows.toLocaleString()} entries.`;
      } else {
        summaryBar.textContent =
          `Showing ${(startIdx + 1).toLocaleString()}-` +
          `${endIdx.toLocaleString()} of ${matchCount.toLocaleString()} ` +
          `matching entries (${totalRows.toLocaleString()} total).`;
      }
      pageInfo.textContent = `Page ${state.page} of ${totalPages}`;
      btnFirst.disabled = state.page <= 1;
      btnPrev.disabled = state.page <= 1;
      btnNext.disabled = state.page >= totalPages;
      btnLast.disabled = state.page >= totalPages;

      renderRows(tbody, slice, issueBase);
      syncUrl();
    }

    let debounceTimer = null;
    searchInput.addEventListener("input", () => {
      state.query = searchInput.value;
      state.page = 1;
      if (debounceTimer !== null) {
        window.clearTimeout(debounceTimer);
      }
      debounceTimer = window.setTimeout(() => {
        debounceTimer = null;
        applyAndRender();
      }, 60);
    });
    searchInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        if (debounceTimer !== null) {
          window.clearTimeout(debounceTimer);
          debounceTimer = null;
        }
        state.query = searchInput.value;
        state.page = 1;
        applyAndRender();
      }
    });

    statusSelect.addEventListener("change", () => {
      state.status = statusSelect.value;
      state.page = 1;
      applyAndRender();
    });
    if (namelistSelect) {
      namelistSelect.addEventListener("change", () => {
        state.namelist = namelistSelect.value;
        state.page = 1;
        applyAndRender();
      });
    }
    if (pkgSelect) {
      pkgSelect.addEventListener("change", () => {
        state.pkg = pkgSelect.value;
        state.page = 1;
        applyAndRender();
      });
    }
    sizeSelect.addEventListener("change", () => {
      state.pageSize = Number(sizeSelect.value) || 50;
      state.page = 1;
      applyAndRender();
    });
    exactCheck.addEventListener("change", () => {
      state.exact = exactCheck.checked;
      state.page = 1;
      applyAndRender();
    });
    resetBtn.addEventListener("click", () => {
      state.query = "";
      state.status = "";
      state.namelist = "";
      state.pkg = "";
      state.exact = false;
      state.page = 1;
      searchInput.value = "";
      statusSelect.value = "";
      if (namelistSelect) {
        namelistSelect.value = "";
      }
      if (pkgSelect) {
        pkgSelect.value = "";
      }
      exactCheck.checked = false;
      applyAndRender();
    });

    btnFirst.addEventListener("click", () => {
      state.page = 1;
      applyAndRender();
    });
    btnPrev.addEventListener("click", () => {
      if (state.page > 1) {
        state.page -= 1;
        applyAndRender();
      }
    });
    btnNext.addEventListener("click", () => {
      state.page += 1;
      applyAndRender();
    });
    btnLast.addEventListener("click", () => {
      state.page = Number.MAX_SAFE_INTEGER;
      applyAndRender();
    });

    applyAndRender();
  }

  async function initExplorer(root) {
    if (root.dataset.spyresMapBound === "1") {
      return;
    }
    root.dataset.spyresMapBound = "1";
    const mount = root.querySelector("[data-map-mount]");
    if (!mount) {
      return;
    }
    const url = resolveJsonUrl(root);
    try {
      const payload = await loadPayload(url);
      if (!root.isConnected) {
        return;
      }
      buildWidget(root, payload);
    } catch (err) {
      if (!root.isConnected) {
        return;
      }
      const msg = el(
        "p",
        "spyres-map-error",
        `Unable to fetch interactive JSON (${err.message}). ` +
          "Serve the site over HTTP (e.g. mkdocs serve) or use the JSON " +
          "download link and `spyres map lookup` CLI."
      );
      mount.replaceChildren(msg);
    }
  }

  function initAll() {
    const roots = document.querySelectorAll(".spyres-map-explorer");
    for (const root of roots) {
      initExplorer(root);
    }
  }

  if (typeof document$ !== "undefined" && document$.subscribe) {
    document$.subscribe(() => {
      initAll();
    });
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAll);
  } else {
    initAll();
  }
})();
