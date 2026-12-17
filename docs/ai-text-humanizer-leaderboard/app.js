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
  let activeSort = "strict";
  let currentRows = [];

  const flagship = rows.find((r) => r.checkpoint_tag === data.flagship_checkpoint) || rows[0];
  const compact = rows.find((r) => r.is_compact);
  const compactPct = compact ? Math.round((100 * compact.en12_num_exact) / compact.en12_total) : 0;
  document.getElementById("kpi-grid").innerHTML = `
    <div class="kpi">
      <div class="kpi-label">FLAGSHIP NON-EN NLI</div>
      <div class="kpi-val good">${fmtNum(flagship.non_en_nli_min, 3)}</div>
      <div class="kpi-sub">mDeBERTa-v3 across 8 non-EN languages (${data.languages.join(" · ")})</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">API-MODE FACT FIDELITY</div>
      <div class="kpi-val">${flagship.api_num_exact_docs}/${flagship.api_total_docs} (100%)</div>
      <div class="kpi-sub">Exact numbers &amp; lists · 0 full rejects · ${flagship.api_fact_fail} candidate fact fails</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">STRICT 1-SHOT PASS</div>
      <div class="kpi-val">${flagship.strict_pass_count}/${flagship.gptzero_total}</div>
      <div class="kpi-sub">Live GPTZero 5.0b Human + NLI &ge; 0.80 + exact numbers (3x #1 HF)</div>
    </div>
    ${
      compact
        ? `<div class="kpi">
      <div class="kpi-label">COMPACT 4B FACT SCORE</div>
      <div class="kpi-val">${compact.en12_num_exact}/${compact.en12_total} (${compactPct}%)</div>
      <div class="kpi-sub">${esc(compact.base_family)} · ${fmtNum(compact.non_en_nli_min, 3)} Non-EN NLI · ${esc(compact.local_footprint)}</div>
    </div>`
        : ""
    }
  `;

  document.getElementById("footnote").textContent =
    `Live GPTZero ${data.gptzero_version} evaluated 1-shot (no Best-of-K) on 12 real long posts/blogs; ` +
    `28-text multilingual H2H covers ${data.languages.join(", ")}.`;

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
    const filtered = rows.filter((r) => {
      if (activeFilter === "apache") return r.license.toLowerCase() === "apache-2.0";
      if (activeFilter === "gemma4") return r.base_family.startsWith("Gemma-4");
      if (activeFilter === "compact") return r.is_compact;
      return true;
    });

    const val = (v, fallback) => (v === null || v === undefined ? fallback : v);
    filtered.sort((a, b) => {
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
    const tbody = document.getElementById("board-body");
    tbody.innerHTML = filtered
      .map((r, idx) => {
        const gz =
          r.gptzero_human_count === null
            ? "-"
            : `${r.gptzero_human_count}/${r.gptzero_total} (${Math.round((1000 * r.gptzero_human_count) / r.gptzero_total) / 10}%)`;
        const strict = r.strict_pass_count === null ? "-" : `${r.strict_pass_count}/${r.gptzero_total}`;
        const strictCls = r.strict_pass_count >= 3 ? "good" : "";
        const numCls = r.en12_num_exact >= 7 ? "good" : r.en12_num_exact <= 2 ? "warn" : "";
        const nonEnCls = r.non_en_nli_min >= 0.99 ? "good" : r.non_en_nli_min < 0.8 ? "warn" : "";
        return `
          <tr class="${r.is_raiw ? "row-raiw" : ""}">
            <td>
              <div class="model-name">
                <a href="https://huggingface.co/${esc(r.model_id)}" target="_blank" rel="noopener">${esc(r.display_name)}</a>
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

  document.getElementById("board-body").addEventListener("click", async (ev) => {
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
    pill.addEventListener("click", () => {
      pills.forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      activeFilter = pill.dataset.filter;
      render();
    });
  });

  document.getElementById("sort-select").addEventListener("change", (ev) => {
    activeSort = ev.target.value;
    render();
  });

  render();
}

init();
