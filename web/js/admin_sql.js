import {
  fetchAdminSqlSchema,
  generateAdminSql,
  runAdminSqlQuery,
} from "./api.js";
import { confirmAction } from "./confirm_dialog.js";

const DEFAULT_SQL =
  "SELECT slug, display_name, version_num, voice_source, voice_id\n" +
  "FROM v_active_characters\n" +
  "ORDER BY is_builtin DESC, slug;";

const MUTATING_KEYWORD_RE = /\b(INSERT|UPDATE|DELETE|REPLACE)\b/i;

/**
 * Strip string literals, quoted identifiers, and SQL comments before scanning
 * for mutating DML keywords so `SELECT 'DELETE'` is not flagged as mutating.
 */
export function isMutatingSql(sql) {
  const src = String(sql || "");
  let stripped = "";
  let i = 0;
  const n = src.length;
  while (i < n) {
    const ch = src[i];
    const nxt = i + 1 < n ? src[i + 1] : "";
    if (ch === "-" && nxt === "-") {
      const nl = src.indexOf("\n", i + 2);
      i = nl === -1 ? n : nl + 1;
      stripped += " ";
      continue;
    }
    if (ch === "/" && nxt === "*") {
      const end = src.indexOf("*/", i + 2);
      i = end === -1 ? n : end + 2;
      stripped += " ";
      continue;
    }
    if (ch === "'" || ch === '"' || ch === "`") {
      const q = ch;
      i += 1;
      while (i < n) {
        if (src[i] === q) {
          if (i + 1 < n && src[i + 1] === q) {
            i += 2;
            continue;
          }
          i += 1;
          break;
        }
        i += 1;
      }
      stripped += " ";
      continue;
    }
    if (ch === "[") {
      const end = src.indexOf("]", i + 1);
      i = end === -1 ? n : end + 1;
      stripped += " ";
      continue;
    }
    stripped += ch;
    i += 1;
  }
  return MUTATING_KEYWORD_RE.test(stripped);
}

/**
 * Format a SQL cell value safely for display (`textContent` only).
 */
export function formatCellValue(val, maxDisplayChars = 160) {
  if (val === null || val === undefined) {
    return { text: "NULL", kind: "null", fullText: "NULL", truncated: false };
  }
  if (typeof val === "number" || typeof val === "boolean") {
    const s = String(val);
    return { text: s, kind: "number", fullText: s, truncated: false };
  }
  const s = typeof val === "string" ? val : JSON.stringify(val);
  if (/^<BLOB \d+ bytes>$/.test(s)) {
    return { text: s, kind: "blob", fullText: s, truncated: false };
  }
  if (s.length > maxDisplayChars) {
    return {
      text: `${s.slice(0, maxDisplayChars)}…`,
      kind: "text",
      fullText: s,
      truncated: true,
    };
  }
  return { text: s, kind: "text", fullText: s, truncated: false };
}

/**
 * Convert query columns and rows into RFC-4180 CSV text.
 */
export function resultsToCsv(columns, rows) {
  const escapeCell = (val) => {
    if (val === null || val === undefined) return "";
    const str = String(val);
    if (/[",\r\n]/.test(str)) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  };
  const cols = Array.isArray(columns) ? columns : [];
  const data = Array.isArray(rows) ? rows : [];
  const lines = [cols.map(escapeCell).join(",")];
  for (const row of data) {
    lines.push((Array.isArray(row) ? row : []).map(escapeCell).join(","));
  }
  return lines.join("\n");
}

/**
 * Filter live SQLite views and tables by table/view name or any column name.
 */
export function filterSchemaItems(schema, query) {
  const needle = String(query || "").trim().toLowerCase();
  const filterList = (items) => {
    const arr = Array.isArray(items) ? items : [];
    if (!needle) return arr;
    return arr.filter((item) => {
      const name = String(item?.name || "").toLowerCase();
      if (name.includes(needle)) return true;
      const cols = Array.isArray(item?.columns) ? item.columns : [];
      return cols.some((c) => String(c?.name || "").toLowerCase().includes(needle));
    });
  };
  return {
    views: filterList(schema?.views),
    tables: filterList(schema?.tables),
  };
}

function quoteSqlIdent(ident) {
  return `"${String(ident || "").replace(/"/g, '""')}"`;
}

export function createAdminSqlController({ els, logEvent }) {
  const local = {
    mounted: false,
    mounting: null,
    editor: null,
    fallbackTextarea: null,
    schemaData: null,
    allowWriteEnabled: false,
    lastColumns: [],
    lastRows: [],
    running: false,
    generating: false,
  };

  function getSql() {
    if (local.editor) return local.editor.getDoc();
    if (local.fallbackTextarea) return local.fallbackTextarea.value;
    return DEFAULT_SQL;
  }

  function setSql(text) {
    const next = String(text ?? "");
    if (local.editor) {
      local.editor.setDoc(next);
    } else if (local.fallbackTextarea) {
      local.fallbackTextarea.value = next;
    }
  }

  function insertIdentifier(text) {
    const ident = String(text || "");
    if (!ident) return;
    if (local.editor) {
      local.editor.insertText(ident);
    } else if (local.fallbackTextarea) {
      const ta = local.fallbackTextarea;
      const start = ta.selectionStart || 0;
      const end = ta.selectionEnd || start;
      ta.value = ta.value.slice(0, start) + ident + ta.value.slice(end);
      ta.selectionStart = ta.selectionEnd = start + ident.length;
      ta.focus();
    }
  }

  function setStatus(text, isError = false) {
    if (!els.adminSqlStatus) return;
    els.adminSqlStatus.textContent = text;
    els.adminSqlStatus.classList.toggle("is-error", Boolean(isError));
  }

  function setNlStatus(text, isError = false) {
    if (!els.adminNlStatus) return;
    els.adminNlStatus.textContent = text;
    els.adminNlStatus.classList.toggle("is-error", Boolean(isError));
  }

  function syncWriteUi() {
    const serverAllows = Boolean(local.allowWriteEnabled);
    if (els.adminSqlAllowWritesWrap) {
      els.adminSqlAllowWritesWrap.classList.toggle("hidden", !serverAllows);
    }
    if (els.adminServerRoPill) {
      els.adminServerRoPill.classList.toggle("hidden", serverAllows);
    }
    if (els.adminSqlAllowWrites) {
      els.adminSqlAllowWrites.disabled = !serverAllows;
      if (!serverAllows) {
        els.adminSqlAllowWrites.checked = false;
      }
      if (els.adminWriteBadge) {
        els.adminWriteBadge.classList.toggle(
          "hidden",
          !(serverAllows && els.adminSqlAllowWrites.checked)
        );
      }
    }
  }

  async function ensureEditorMounted() {
    if (local.mounted || !els.adminSqlEditor) return;
    if (local.mounting) {
      await local.mounting;
      return;
    }
    local.mounting = (async () => {
      try {
        const mod = await import("./vendor/cm6-sql.bundle.js");
        els.adminSqlEditor.replaceChildren();
        local.editor = mod.createSqlEditor(els.adminSqlEditor, {
          initialDoc: DEFAULT_SQL,
          schema: local.schemaData?.cm6_schema || {},
          onRun: () => runQuery().catch(() => {}),
        });
        local.mounted = true;
      } catch (err) {
        const ta = document.createElement("textarea");
        ta.className = "admin-fallback-textarea mono";
        ta.rows = 8;
        ta.value = DEFAULT_SQL;
        ta.addEventListener("keydown", (ev) => {
          if ((ev.metaKey || ev.ctrlKey) && ev.key === "Enter") {
            ev.preventDefault();
            runQuery().catch(() => {});
          }
        });
        els.adminSqlEditor.replaceChildren(ta);
        local.fallbackTextarea = ta;
        local.mounted = true;
        logEvent?.(`CodeMirror fallback active: ${err.message}`);
      } finally {
        local.mounting = null;
      }
    })();
    await local.mounting;
  }

  function renderExamples(examples) {
    if (!els.adminExamplesBar) return;
    els.adminExamplesBar.replaceChildren();
    (Array.isArray(examples) ? examples : []).forEach((ex) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className =
        ex.category === "glass_box"
          ? "btn btn-ghost btn-xs admin-example-chip is-glass-box"
          : "btn btn-ghost btn-xs admin-example-chip";
      btn.textContent = ex.label || ex.id || "Preset";
      if (ex.description) btn.title = ex.description;
      btn.addEventListener("click", () => {
        setSql(ex.sql || "");
        setStatus(`Loaded preset: ${ex.label || ex.id}`);
        runQuery().catch(() => {});
      });
      els.adminExamplesBar.appendChild(btn);
    });
  }

  function renderSchemaSidebar() {
    if (!els.adminSchemaList || !local.schemaData) return;
    const query = els.adminSchemaFilter ? els.adminSchemaFilter.value : "";
    const { views, tables } = filterSchemaItems(local.schemaData, query);
    els.adminSchemaList.replaceChildren();

    const addSection = (heading, items, defaultOpen) => {
      if (!items.length) return;
      const title = document.createElement("div");
      title.className = "admin-schema-section-title";
      title.textContent = `${heading} (${items.length})`;
      els.adminSchemaList.appendChild(title);

      items.forEach((item, idx) => {
        const details = document.createElement("details");
        details.className = "admin-schema-details";
        if (defaultOpen && idx < 2) details.open = true;

        const summary = document.createElement("summary");
        summary.className = "admin-schema-summary";

        const nameBtn = document.createElement("button");
        nameBtn.type = "button";
        nameBtn.className = "admin-schema-ident mono";
        nameBtn.textContent = item.name;
        nameBtn.title = "Insert table/view name at cursor";
        nameBtn.addEventListener("click", (ev) => {
          ev.preventDefault();
          ev.stopPropagation();
          insertIdentifier(item.name);
        });

        const metaSpan = document.createElement("span");
        metaSpan.className = "admin-schema-meta mono muted";
        metaSpan.textContent =
          item.row_count === null || item.row_count === undefined ? "--" : `${item.row_count}`;

        const previewBtn = document.createElement("button");
        previewBtn.type = "button";
        previewBtn.className = "btn btn-ghost btn-xs admin-schema-preview-btn";
        previewBtn.textContent = "Preview";
        previewBtn.title = `SELECT * FROM ${item.name} LIMIT 25`;
        previewBtn.addEventListener("click", (ev) => {
          ev.preventDefault();
          ev.stopPropagation();
          setSql(`SELECT *\nFROM ${quoteSqlIdent(item.name)}\nLIMIT 25;`);
          runQuery().catch(() => {});
        });

        summary.appendChild(nameBtn);
        summary.appendChild(metaSpan);
        summary.appendChild(previewBtn);
        details.appendChild(summary);

        const colsWrap = document.createElement("div");
        colsWrap.className = "admin-schema-cols";
        (Array.isArray(item.columns) ? item.columns : []).forEach((col) => {
          const colBtn = document.createElement("button");
          colBtn.type = "button";
          colBtn.className = "admin-schema-col-chip mono";
          const colLabel = col.pk ? `${col.name} PK` : col.name;
          colBtn.textContent = col.type ? `${colLabel} · ${col.type}` : colLabel;
          colBtn.title = `Insert column ${col.name}`;
          colBtn.addEventListener("click", () => {
            insertIdentifier(col.name);
          });
          colsWrap.appendChild(colBtn);
        });
        details.appendChild(colsWrap);
        els.adminSchemaList.appendChild(details);
      });
    };

    addSection("Views", views, true);
    addSection("Tables", tables, Boolean(query.trim()));

    if (!views.length && !tables.length) {
      const empty = document.createElement("p");
      empty.className = "ws-hint";
      empty.textContent = "No matching tables or views.";
      els.adminSchemaList.appendChild(empty);
    }
  }

  function renderResults(res) {
    const cols = Array.isArray(res?.columns) ? res.columns : [];
    const rows = Array.isArray(res?.rows) ? res.rows : [];
    local.lastColumns = cols;
    local.lastRows = rows;

    if (els.adminSqlCopyCsvBtn) {
      els.adminSqlCopyCsvBtn.disabled = cols.length === 0;
    }

    if (els.adminResultsMeta) {
      const parts = [];
      if (cols.length > 0) {
        parts.push(`${rows.length} row${rows.length === 1 ? "" : "s"}`);
        if (res?.truncated) parts.push("(truncated at limit)");
      } else {
        parts.push(`${Number(res?.rows_affected || 0)} rows affected`);
      }
      if (typeof res?.duration_ms === "number") {
        parts.push(`${res.duration_ms.toFixed(1)} ms`);
      }
      parts.push(res?.read_only ? "read-only" : "write-tx");
      els.adminResultsMeta.textContent = parts.join(" · ");
    }

    if (!els.adminResultsThead || !els.adminResultsTbody) return;
    els.adminResultsThead.replaceChildren();
    els.adminResultsTbody.replaceChildren();

    if (cols.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.className = "muted";
      td.textContent = `Statement executed (${Number(res?.rows_affected || 0)} rows affected).`;
      tr.appendChild(td);
      els.adminResultsTbody.appendChild(tr);
      return;
    }

    const headRow = document.createElement("tr");
    cols.forEach((colName) => {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = String(colName);
      headRow.appendChild(th);
    });
    els.adminResultsThead.appendChild(headRow);

    if (rows.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = cols.length;
      td.className = "muted";
      td.textContent = "Query returned 0 rows.";
      tr.appendChild(td);
      els.adminResultsTbody.appendChild(tr);
      return;
    }

    rows.forEach((row) => {
      const tr = document.createElement("tr");
      (Array.isArray(row) ? row : []).forEach((cellVal) => {
        const td = document.createElement("td");
        const formatted = formatCellValue(cellVal);
        if (formatted.kind === "null" || formatted.kind === "blob") {
          const badge = document.createElement("span");
          badge.className = formatted.kind === "null" ? "sql-null" : "sql-blob";
          badge.textContent = formatted.text;
          td.appendChild(badge);
        } else {
          td.textContent = formatted.text;
          if (formatted.kind === "number") td.classList.add("sql-num");
          if (formatted.truncated) {
            td.classList.add("sql-expandable");
            td.title = "Click to toggle full cell text";
            let expanded = false;
            td.addEventListener("click", () => {
              expanded = !expanded;
              td.textContent = expanded ? formatted.fullText : formatted.text;
              td.classList.toggle("is-expanded", expanded);
            });
          }
        }
        tr.appendChild(td);
      });
      els.adminResultsTbody.appendChild(tr);
    });
  }

  async function refreshSchema() {
    const data = await fetchAdminSqlSchema();
    local.schemaData = data;
    local.allowWriteEnabled = Boolean(data?.allow_write_enabled);
    if (els.adminDbName) {
      els.adminDbName.textContent = `${data.db_name || "talking_head.db"} · SQLite ${data.sqlite_version || ""}`.trim();
    }
    syncWriteUi();
    if (local.editor && data?.cm6_schema) {
      local.editor.setSchema(data.cm6_schema);
    }
    renderExamples(data?.examples || []);
    renderSchemaSidebar();
  }

  async function runQuery() {
    if (local.running) return;
    const sql = getSql().trim();
    if (!sql) {
      setStatus("Enter a SQL statement first.", true);
      return;
    }
    const allowWrites = Boolean(
      local.allowWriteEnabled && els.adminSqlAllowWrites?.checked
    );
    if (allowWrites && isMutatingSql(sql)) {
      const confirmed = await confirmAction({
        title: "Execute SQL write statement?",
        message: `This will modify ${local.schemaData?.db_name || "talking_head.db"} directly:\n\n${sql.slice(0, 320)}`,
        confirmLabel: "Run write SQL",
        cancelLabel: "Cancel",
      });
      if (!confirmed) {
        setStatus("Write query cancelled.");
        return;
      }
    }

    local.running = true;
    if (els.adminSqlRunBtn) els.adminSqlRunBtn.disabled = true;
    setStatus("Running query...");
    try {
      const maxRows = Number(els.adminSqlLimit?.value || 200);
      const res = await runAdminSqlQuery({ sql, allowWrites, maxRows });
      renderResults(res);
      const summary =
        res.columns?.length > 0
          ? `Returned ${res.row_count} row(s) in ${res.duration_ms} ms`
          : `Executed (${res.rows_affected} row(s) affected) in ${res.duration_ms} ms`;
      setStatus(summary, false);
      if (!res.read_only && res.rows_affected > 0) {
        refreshSchema().catch(() => {});
      }
    } catch (err) {
      setStatus(err.message || "Query failed", true);
      logEvent?.(`Admin SQL error: ${err.message}`);
    } finally {
      local.running = false;
      if (els.adminSqlRunBtn) els.adminSqlRunBtn.disabled = false;
    }
  }

  async function generateSqlFromPrompt() {
    if (local.generating) return;
    const prompt = (els.adminNlInput?.value || "").trim();
    if (!prompt) {
      setNlStatus("Describe what you want to inspect first.", true);
      return;
    }
    const allowWrites = Boolean(
      local.allowWriteEnabled && els.adminSqlAllowWrites?.checked
    );
    local.generating = true;
    if (els.adminNlGenerateBtn) els.adminNlGenerateBtn.disabled = true;
    setNlStatus("Generating SQL with Heylook...");
    try {
      const res = await generateAdminSql({ prompt, allowWrites });
      setSql(res.sql || "");
      local.editor?.focus();
      setNlStatus(
        `Drafted by ${res.model || "heylook"} (${res.read_only_hint ? "read-only" : "writes-enabled"}) — review and click Run SQL.`
      );
      setStatus("Draft SQL loaded into editor (not executed yet).");
    } catch (err) {
      setNlStatus(err.message || "SQL generation failed", true);
    } finally {
      local.generating = false;
      if (els.adminNlGenerateBtn) els.adminNlGenerateBtn.disabled = false;
    }
  }

  async function activate() {
    await ensureEditorMounted();
    if (!local.schemaData) {
      await refreshSchema();
    }
    local.editor?.focus();
  }

  function bindEvents() {
    els.adminSchemaRefreshBtn?.addEventListener("click", () => {
      refreshSchema().catch((err) => setStatus(err.message, true));
    });
    els.adminSchemaFilter?.addEventListener("input", () => {
      renderSchemaSidebar();
    });
    els.adminSqlAllowWrites?.addEventListener("change", () => {
      syncWriteUi();
      const writes = Boolean(
        local.allowWriteEnabled && els.adminSqlAllowWrites.checked
      );
      setStatus(
        writes
          ? "Writes unlocked (INSERT/UPDATE/DELETE only; confirmation required)"
          : "Ready (read-only · scoped to talking_head.db)"
      );
    });
    els.adminSqlRunBtn?.addEventListener("click", () => {
      runQuery().catch(() => {});
    });
    els.adminNlForm?.addEventListener("submit", (ev) => {
      ev.preventDefault();
      generateSqlFromPrompt().catch(() => {});
    });
    els.adminSqlCopyCsvBtn?.addEventListener("click", async () => {
      if (!local.lastColumns.length) return;
      try {
        const csv = resultsToCsv(local.lastColumns, local.lastRows);
        await navigator.clipboard.writeText(csv);
        setStatus(`Copied ${local.lastRows.length} row(s) as CSV.`);
      } catch (err) {
        setStatus(`Copy CSV failed: ${err.message}`, true);
      }
    });
  }

  return {
    activate,
    bindEvents,
    refreshSchema,
    runQuery,
  };
}
