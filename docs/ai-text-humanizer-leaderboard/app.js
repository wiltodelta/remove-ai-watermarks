"use strict";

const SPACE_URL = "https://huggingface.co/spaces/wiltodelta/ai-text-humanizer-leaderboard";

function esc(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtNum(val, digits = 3) {
  return val === null || val === undefined ? "-" : Number(val).toFixed(digits);
}

function buildBadgeMarkdown(row) {
  const label = encodeURIComponent("Factual Humanizer Bench");
  const summary =
    row.strict_pass_count !== null
      ? `${row.strict_pass_count}/${row.gptzero_total} strict · ${fmtNum(row.non_en_nli_min, 3)} Non-EN NLI`
      : `${row.en12_num_exact}/${row.en12_total} num · ${fmtNum(row.non_en_nli_min, 3)} Non-EN NLI`;
  const color = row.is_raiw ? "10b981" : "3b82f6";
  const badgeUrl = `https://img.shields.io/badge/${label}-${encodeURIComponent(summary)}-${color}`;
  return `[![Factual Humanizer Benchmark](${badgeUrl})](${SPACE_URL})`;
}

async function init() {
  const resp = await fetch("data/leaderboard.json");
  const data = await resp.json();
  const rows = data.results || [];
  let activeFilter = "all";
  let currentRows = [];

  const isArchived = (row) => !row.is_raiw && row.model_id.startsWith("wiltodelta/");
  const archivedRows = new Set(rows.filter(isArchived));
  const archiveToggle = document.getElementById("show-archived");
  const archiveLabel = document.getElementById("archive-label");
  const summary = document.getElementById("summary");
  const tbody = document.getElementById("board-body");
  if (archivedRows.size > 0) {
    archiveLabel.textContent = `Show archived checkpoints (${archivedRows.size})`;
  }

  const language = document.getElementById("language");
  const sort = document.getElementById("sort-select");
  const names = new Intl.DisplayNames(["en"], { type: "language" });
  for (const code of data.languages) language.add(new Option(names.of(code), code));

  const archiveNote =
    archivedRows.size > 0
      ? ` Earlier archived checkpoints remain in data/leaderboard.json and can be viewed with "Show archived checkpoints".`
      : "";
  document.getElementById("footnote").textContent =
    `Live GPTZero ${data.gptzero_version} evaluated 1-shot (no Best-of-K) on 12 real long posts/blogs; ` +
    `The 28 texts cover ${data.languages.join(", ")}. A dash means unmeasured.${archiveNote}`;

  const apiRows = rows.filter((r) => r.api_num_exact_docs !== null);
  document.getElementById("api-grid").innerHTML = apiRows
    .map(
      (r) => `
      <div class="api-item">
        <h3>${esc(r.display_name)}</h3>
        <ul>
          <li><strong>Exact numbers &amp; lists:</strong> ${r.api_num_exact_docs}/${r.api_total_docs} (100%)</li>
          <li><strong>Candidate fact fails:</strong> ${r.api_fact_fail} (vs 21 on v7, 38 on v9)</li>
          <li><strong>Unrewritten spans:</strong> ${r.api_unrewritten_pct}% · <strong>NLI:</strong> ${fmtNum(r.api_nli, 3)}</li>
        </ul>
      </div>`
    )
    .join("");

  function render() {
    const activeSort = sort.value;
    const includeArchived = archiveToggle.checked;
    const filtered = rows.filter((r) => {
      if (!includeArchived && archivedRows.has(r)) return false;
      if (activeFilter === "apache") return r.license.toLowerCase() === "apache-2.0";
      if (activeFilter === "gemma4") return r.base_family.startsWith("Gemma-4");
      if (activeFilter === "compact") return r.is_compact;
      return true;
    });

    const val = (v, fallback) => (v === null || v === undefined ? fallback : v);
    filtered.sort((a, b) => {
      if (activeSort === "all_nli") return b.all_nli_min - a.all_nli_min;
      if (activeSort === "non_en_nli") return val(b.non_en_nli_min, -1) - val(a.non_en_nli_min, -1);
      if (activeSort === "num_exact") return val(b.en12_num_exact, -1) - val(a.en12_num_exact, -1);
      if (activeSort === "gptzero") return val(b.gptzero_human_count, -1) - val(a.gptzero_human_count, -1);
      if (activeSort === "desklib") return val(a.en12_desklib_ai, 99) - val(b.en12_desklib_ai, 99);
      const sd = val(b.strict_pass_count, -1) - val(a.strict_pass_count, -1);
      if (sd !== 0) return sd;
      const nd = val(b.en12_num_exact, -1) - val(a.en12_num_exact, -1);
      if (nd !== 0) return nd;
      return val(b.non_en_nli_min, -1) - val(a.non_en_nli_min, -1);
    });

    currentRows = filtered;
    const first = filtered[0];
    const pooled = language.value !== "EN" && language.value !== "all";
    const scope = pooled
      ? `${names.of(language.value)} has no separate score. NLI is pooled across ${data.languages.filter((code) => code !== "EN").join(", ")}.`
      : "Exact numbers and strict passes use the English posts.";
    const strictPasses = first.strict_pass_count === null ? "unmeasured" : `${first.strict_pass_count}/${first.gptzero_total}`;
    const numbers = `${first.en12_num_exact}/${first.en12_total} exact numbers`;
    const meaning = `${fmtNum(first.non_en_nli_min)} non-English NLI`;
    const headline = {
      strict: `English strict passes ${strictPasses}`,
      num_exact: `English · ${numbers}`,
      non_en_nli: meaning,
      all_nli: `${fmtNum(first.all_nli_min)} all-language NLI`,
      gptzero: first.gptzero_human_count === null ? "GPTZero unmeasured" : `${first.gptzero_human_count}/${first.gptzero_total} GPTZero Human`,
      desklib: `${fmtNum(first.en12_desklib_ai)} Desklib AI`,
    };
    const details = ["num_exact", "non_en_nli", "strict"].filter((key) => key !== activeSort);
    summary.innerHTML = `
      <div class="kpi-label">FIRST ROW · ${esc(first.display_name)}</div>
      <div class="kpi-val">${headline[activeSort]}</div>
      <div>${details.map((key) => headline[key]).join(" · ")}</div>
      <div class="kpi-sub">${esc(scope)}</div>`;
    tbody.innerHTML = filtered
      .map((r, idx) => {
        const archived = includeArchived && archivedRows.has(r);
        const gz =
          r.gptzero_human_count === null
            ? "-"
            : `${r.gptzero_human_count}/${r.gptzero_total} (${Math.round((1000 * r.gptzero_human_count) / r.gptzero_total) / 10}%)`;
        const strict = r.strict_pass_count === null ? "-" : `${r.strict_pass_count}/${r.gptzero_total}`;
        const strictCls = r.strict_pass_count >= 3 ? "good" : "";
        const numCls = r.en12_num_exact >= 7 ? "good" : r.en12_num_exact <= 2 ? "warn" : "";
        const nonEnCls = r.non_en_nli_min >= 0.99 ? "good" : r.non_en_nli_min < 0.8 ? "warn" : "";
        const rowCls = archived ? "row-archived" : r.is_raiw ? "row-raiw" : "";
        const archivedTag = archived ? `<span class="badge-chip archived-chip">Archived</span>` : "";
        return `
          <tr class="${rowCls}">
            <td>
              <div class="model-name">
                <a href="https://huggingface.co/${esc(r.model_id)}" target="_blank" rel="noopener">${esc(r.display_name)}</a>${archivedTag}
              </div>
              <div class="model-sub">${esc(r.local_footprint)}</div>
            </td>
            <td>
              <span class="badge-chip">${esc(r.base_family)}</span>
              <div class="model-sub">${esc(r.license)}</div>
            </td>
            <td class="num ${strictCls}">${strict}</td>
            <td class="num">${gz}</td>
            <td class="num ${nonEnCls}">${fmtNum(r.non_en_nli_min, 3)}</td>
            <td class="num">${fmtNum(r.all_nli_min, 3)}</td>
            <td class="num ${numCls}">${r.en12_num_exact}/${r.en12_total}</td>
            <td class="num">${fmtNum(r.en12_desklib_ai, 3)}</td>
            <td class="num"><button class="copy-btn" data-idx="${idx}">Copy badge</button></td>
          </tr>`;
      })
      .join("");
  }

  tbody.addEventListener("click", async (ev) => {
    const btn = ev.target.closest(".copy-btn");
    if (!btn) return;
    const row = currentRows[Number(btn.dataset.idx)];
    if (!row) return;
    const md = buildBadgeMarkdown(row);
    try {
      await navigator.clipboard.writeText(md);
      btn.textContent = "Copied!";
      setTimeout(() => {
        btn.textContent = "Copy badge";
      }, 1500);
    } catch {
      window.prompt("Copy README badge Markdown:", md);
    }
  });

  const pills = Array.from(document.querySelectorAll(".pill"));
  pills.forEach((pill) => {
    pill.setAttribute("aria-pressed", pill.classList.contains("active"));
    pill.addEventListener("click", () => {
      pills.forEach((p) => {
        p.setAttribute("aria-pressed", p === pill);
        p.classList.remove("active");
      });
      pill.classList.add("active");
      activeFilter = pill.dataset.filter;
      render();
    });
  });

  archiveToggle.addEventListener("change", render);

  language.addEventListener("change", () => {
    sort.value = language.value === "all" ? "all_nli" : language.value === "EN" ? "num_exact" : "non_en_nli";
    render();
  });

  sort.addEventListener("change", () => {
    language.value = "all";
    render();
  });

  render();
}

init();
