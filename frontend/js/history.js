/**
 * DiaPredict-X: Dual-Model Assessment History Controller
 * File: frontend/js/history.js
 */

document.addEventListener("DOMContentLoaded", () => {
  // Tab elements
  const tabBtnSymptom = document.getElementById("tabBtnSymptom");
  const tabBtnCDC = document.getElementById("tabBtnCDC");
  const viewSymptom = document.getElementById("viewSymptomHistory");
  const viewCDC = document.getElementById("viewCDCHistory");

  // System A elements
  const tableBody = document.getElementById("historyTableBody");
  const countBadge = document.getElementById("historyTotalCount");
  const searchInput = document.getElementById("historySearchInput");
  const btnExportCsv = document.getElementById("btnExportCsv");

  // System B elements
  const cdcTableBody = document.getElementById("cdcHistoryTableBody");
  const cdcCountBadge = document.getElementById("cdcHistoryTotalCount");
  const cdcSearchInput = document.getElementById("cdcHistorySearchInput");

  // Modal elements
  const modal = document.getElementById("historyDetailModal");
  const modalTitle = document.getElementById("historyModalTitle");
  const modalBody = document.getElementById("historyModalBody");
  const btnCloseModal = document.getElementById("btnCloseHistoryModal");

  let symptomRecords = [];
  let cdcRecords = [];
  let searchTimeout = null;
  let cdcSearchTimeout = null;

  // 1. Tab Switching
  if (tabBtnSymptom && tabBtnCDC) {
    tabBtnSymptom.addEventListener("click", () => {
      tabBtnSymptom.className = "btn btn-primary";
      tabBtnCDC.className = "btn btn-outline";
      if (viewSymptom) viewSymptom.style.display = "block";
      if (viewCDC) viewCDC.style.display = "none";
    });

    tabBtnCDC.addEventListener("click", () => {
      tabBtnCDC.className = "btn btn-primary";
      tabBtnSymptom.className = "btn btn-outline";
      if (viewCDC) viewCDC.style.display = "block";
      if (viewSymptom) viewSymptom.style.display = "none";
      if (cdcRecords.length === 0) loadCDCHistory();
    });
  }

  // 2. Load Symptom History
  loadSymptomHistory();

  // 3. System A Search
  if (searchInput) {
    searchInput.addEventListener("input", (e) => {
      clearTimeout(searchTimeout);
      searchTimeout = setTimeout(() => {
        loadSymptomHistory(e.target.value.trim());
      }, 300);
    });
  }

  // 4. System B Search
  if (cdcSearchInput) {
    cdcSearchInput.addEventListener("input", (e) => {
      clearTimeout(cdcSearchTimeout);
      cdcSearchTimeout = setTimeout(() => {
        filterCDCHistory(e.target.value.trim());
      }, 300);
    });
  }

  // 5. Export Symptom CSV
  if (btnExportCsv) {
    btnExportCsv.addEventListener("click", () => {
      window.location.href = `${window.location.origin}/api/history/export/csv`;
    });
  }

  // 6. Modal close handlers
  if (btnCloseModal && modal) {
    btnCloseModal.addEventListener("click", () => {
      modal.style.display = "none";
    });
  }
  if (modal) {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) modal.style.display = "none";
    });
  }

  // =========================================================================
  // System A Methods
  // =========================================================================

  async function loadSymptomHistory(query = "") {
    try {
      const response = await DiaPredictAPI.getHistory(50, query);
      if (response && response.status === "success") {
        symptomRecords = response.data || [];
        if (countBadge) countBadge.textContent = `${response.total_count} records`;
        renderSymptomTable(symptomRecords);
      }
    } catch (error) {
      console.error("Error loading symptom history:", error);
      DiaPredictApp.showToast(`Failed to load symptom history: ${error.message}`, "danger");
    }
  }

  function renderSymptomTable(records) {
    if (!tableBody) return;

    if (!records || records.length === 0) {
      tableBody.innerHTML = `
        <tr>
          <td colspan="7" style="text-align: center; padding: 40px; color: var(--text-muted);">
            No symptom assessment records found.
          </td>
        </tr>
      `;
      return;
    }

    tableBody.innerHTML = records.map(r => {
      const isPos = r.baseline_prediction === "Positive";
      const badgeCls = isPos ? "risk-badge-high" : "risk-badge-low";
      const dateStr = r.created_at ? r.created_at.substring(0, 19).replace("T", " ") : "";

      return `
        <tr style="border-bottom: 1px solid var(--border-color);">
          <td style="padding:10px 14px;"><code style="font-weight:700; color:var(--dark-blue);">${r.assessment_id}</code></td>
          <td style="padding:10px 14px; font-size:0.85rem; color:var(--text-secondary);">${dateStr}</td>
          <td style="padding:10px 14px; font-weight:700;">${r.baseline_probability_pct}%</td>
          <td style="padding:10px 14px;"><span class="risk-badge ${badgeCls}" style="font-size:0.75rem;">${r.baseline_prediction}</span></td>
          <td style="padding:10px 14px;">${r.modified_probability_pct !== undefined && r.modified_probability_pct !== null ? r.modified_probability_pct + "%" : '<span style="color:var(--text-muted);">&mdash;</span>'}</td>
          <td style="padding:10px 14px;">${r.probability_delta_str || '<span style="color:var(--text-muted);">&mdash;</span>'}</td>
          <td style="padding:10px 14px;">
            <div style="display:flex; gap:6px;">
              <button class="btn btn-secondary btn-sm btn-inspect-symptom" data-id="${r.assessment_id}" title="Inspect Details" style="font-size:0.78rem; padding:4px 8px;">
                🔍 View
              </button>
              <button class="btn btn-outline btn-sm btn-load-symptom" data-id="${r.assessment_id}" title="Load as Active Session" style="font-size:0.78rem; padding:4px 8px;">
                📥 Load
              </button>
            </div>
          </td>
        </tr>
      `;
    }).join("");

    // Wire action buttons
    document.querySelectorAll(".btn-inspect-symptom").forEach(btn => {
      btn.addEventListener("click", () => inspectSymptomRecord(btn.getAttribute("data-id")));
    });

    document.querySelectorAll(".btn-load-symptom").forEach(btn => {
      btn.addEventListener("click", () => loadSymptomSession(btn.getAttribute("data-id")));
    });
  }

  async function inspectSymptomRecord(assessmentId) {
    if (!modal || !modalBody) return;
    modal.style.display = "flex";
    if (modalTitle) modalTitle.textContent = `Symptom Assessment: ${assessmentId}`;
    modalBody.innerHTML = `<div style="text-align:center; padding:20px;">Loading record details...</div>`;

    try {
      const res = await DiaPredictAPI.getHistoryDetail(assessmentId);
      if (res && res.status === "success") {
        const d = res.data;
        modalBody.innerHTML = `
          <div style="margin-bottom:16px;">
            <strong>Timestamp:</strong> ${d.created_at}<br>
            <strong>Baseline Risk:</strong> ${d.baseline_probability_pct}% (${d.baseline_prediction})<br>
            <strong>Notes:</strong> ${d.notes || "None"}
          </div>
          <h4 style="margin-bottom:8px; color:var(--dark-blue);">Recorded Questionnaire Inputs:</h4>
          <pre style="background:#F8FAFC; border:1px solid var(--border-color); border-radius:var(--radius-sm); padding:12px; font-size:0.85rem; max-height:220px; overflow-y:auto;">${JSON.stringify(d.baseline_inputs, null, 2)}</pre>
          ${d.modified_inputs ? `
            <h4 style="margin-top:16px; margin-bottom:8px; color:var(--dark-blue);">Modified Inputs (What-If):</h4>
            <pre style="background:#F8FAFC; border:1px solid var(--border-color); border-radius:var(--radius-sm); padding:12px; font-size:0.85rem; max-height:220px; overflow-y:auto;">${JSON.stringify(d.modified_inputs, null, 2)}</pre>
            <div style="margin-top:8px;"><strong>Delta:</strong> ${d.probability_delta_str}</div>
          ` : ""}
        `;
      }
    } catch (err) {
      modalBody.innerHTML = `<div style="color:var(--danger); padding:20px;">Failed to load detail: ${err.message}</div>`;
    }
  }

  async function loadSymptomSession(assessmentId) {
    try {
      const res = await DiaPredictAPI.getHistoryDetail(assessmentId);
      if (res && res.status === "success") {
        const d = res.data;
        DiaPredictApp.setActiveAssessment(d.baseline_inputs, {
          assessment_id: d.assessment_id,
          probability: d.baseline_probability,
          probability_pct: d.baseline_probability_pct,
          prediction_label: d.baseline_prediction
        }, d.assessment_id);
        DiaPredictApp.showToast(`Symptom assessment ${assessmentId} loaded as active session.`, "success");
        setTimeout(() => { window.location.href = "/results"; }, 400);
      }
    } catch (err) {
      DiaPredictApp.showToast(`Could not load assessment: ${err.message}`, "danger");
    }
  }

  // =========================================================================
  // System B (CDC) Methods
  // =========================================================================

  async function loadCDCHistory() {
    try {
      const res = await DiaPredictAPI.getCDCHistory(100);
      if (res && res.status === "success") {
        cdcRecords = res.data || [];
        if (cdcCountBadge) cdcCountBadge.textContent = `${cdcRecords.length} records`;
        renderCDCTable(cdcRecords);
      }
    } catch (err) {
      console.error("Error loading CDC history:", err);
      DiaPredictApp.showToast(`Failed to load CDC history: ${err.message}`, "danger");
    }
  }

  function filterCDCHistory(query) {
    if (!query) {
      renderCDCTable(cdcRecords);
      return;
    }
    const q = query.toLowerCase();
    const filtered = cdcRecords.filter(r =>
      (r.assessment_id && r.assessment_id.toLowerCase().includes(q)) ||
      (r.predicted_class && r.predicted_class.toLowerCase().includes(q)) ||
      (r.notes && r.notes.toLowerCase().includes(q))
    );
    renderCDCTable(filtered);
  }

  function renderCDCTable(records) {
    if (!cdcTableBody) return;

    if (!records || records.length === 0) {
      cdcTableBody.innerHTML = `
        <tr>
          <td colspan="7" style="text-align: center; padding: 40px; color: var(--text-muted);">
            No CDC assessment records found. Complete a questionnaire in the CDC Assessment tab.
          </td>
        </tr>
      `;
      return;
    }

    cdcTableBody.innerHTML = records.map(r => {
      const rawProb = r.probability !== undefined ? r.probability : r.model_probability;
      const probPct = r.probability_pct !== undefined ? r.probability_pct : (rawProb !== undefined && rawProb !== null ? (rawProb * 100).toFixed(1) : "--");
      const isPos = rawProb !== undefined && rawProb >= 0.1450;
      const badgeCls = isPos ? "risk-badge-high" : "risk-badge-low";
      const dateStr = r.created_at ? r.created_at.substring(0, 19).replace("T", " ") : "";
      const isSim = r.is_simulation === 1;

      return `
        <tr style="border-bottom: 1px solid var(--border-color);">
          <td style="padding:10px 14px;"><code style="font-weight:700; color:var(--dark-blue);">${r.assessment_id}</code></td>
          <td style="padding:10px 14px; font-size:0.85rem; color:var(--text-secondary);">${dateStr}</td>
          <td style="padding:10px 14px;">
            <span class="clinical-tag" style="background:${isSim ? '#E0E7FF' : '#E3F2FD'}; color:${isSim ? '#3730A3' : 'var(--primary-blue)'}; font-size:0.75rem; font-weight:700; padding:2px 8px; border-radius:4px;">
              ${isSim ? "What-If Simulation" : "Baseline Screening"}
            </span>
          </td>
          <td style="padding:10px 14px; font-weight:700;">${probPct}%</td>
          <td style="padding:10px 14px;">
            <span class="risk-badge ${badgeCls}" style="font-size:0.75rem;">
              ${isPos ? "Positive Screening" : "Negative Screening"}
            </span>
          </td>
          <td style="padding:10px 14px;">
            ${r.probability_delta !== null && r.probability_delta !== undefined ?
              `<span style="font-weight:700; color:${r.probability_delta < 0 ? '#16A34A' : '#DC2626'}">${r.probability_delta >= 0 ? '+' : ''}${r.probability_delta} pp</span>`
              : '<span style="color:var(--text-muted);">&mdash;</span>'}
          </td>
          <td style="padding:10px 14px;">
            <div style="display:flex; gap:6px;">
              <button class="btn btn-secondary btn-sm btn-inspect-cdc" data-id="${r.assessment_id}" title="Inspect Details" style="font-size:0.78rem; padding:4px 8px;">
                🔍 View
              </button>
              <button class="btn btn-outline btn-sm btn-load-cdc" data-id="${r.assessment_id}" title="Load as Active CDC Session" style="font-size:0.78rem; padding:4px 8px;">
                📥 Load
              </button>
            </div>
          </td>
        </tr>
      `;
    }).join("");

    // Wire buttons
    document.querySelectorAll(".btn-inspect-cdc").forEach(btn => {
      btn.addEventListener("click", () => inspectCDCRecord(btn.getAttribute("data-id")));
    });

    document.querySelectorAll(".btn-load-cdc").forEach(btn => {
      btn.addEventListener("click", () => loadCDCSession(btn.getAttribute("data-id")));
    });
  }

  function inspectCDCRecord(assessmentId) {
    const record = cdcRecords.find(r => r.assessment_id === assessmentId);
    if (!record || !modal || !modalBody) return;

    modal.style.display = "flex";
    if (modalTitle) modalTitle.textContent = `CDC Assessment Record: ${assessmentId}`;

    const probPct = record.probability_pct !== undefined ? record.probability_pct : (record.model_probability * 100).toFixed(1);

    modalBody.innerHTML = `
      <div style="margin-bottom:16px;">
        <strong>Assessment ID:</strong> <code>${record.assessment_id}</code><br>
        <strong>Created At:</strong> ${record.created_at}<br>
        <strong>Type:</strong> ${record.is_simulation ? "What-If Sensitivity Simulation" : "Baseline Health Assessment"}<br>
        <strong>Model Risk Probability:</strong> <span style="font-size:1.1rem; font-weight:800; color:var(--primary-blue);">${probPct}%</span><br>
        <strong>Screening Status:</strong> ${record.model_probability >= 0.145 ? "Positive (Exceeds 14.50% Cutoff)" : "Negative (< 14.50%)"}<br>
        <strong>Notes:</strong> ${record.notes || "None"}
      </div>

      <h4 style="margin-bottom:8px; color:var(--dark-blue);">CDC Health Indicator Inputs (21 Parameters):</h4>
      <pre style="background:#F8FAFC; border:1px solid var(--border-color); border-radius:var(--radius-sm); padding:12px; font-size:0.85rem; max-height:220px; overflow-y:auto;">${JSON.stringify(record.cdc_inputs, null, 2)}</pre>

      ${record.is_simulation && record.changed_features ? `
        <h4 style="margin-top:16px; margin-bottom:8px; color:var(--dark-blue);">Changed Features &amp; Shifts:</h4>
        <div style="margin-bottom:6px;"><strong>Probability Shift (&Delta;P):</strong> ${record.probability_delta} pp</div>
        <pre style="background:#F8FAFC; border:1px solid var(--border-color); border-radius:var(--radius-sm); padding:12px; font-size:0.85rem; max-height:180px; overflow-y:auto;">${JSON.stringify(record.changed_features, null, 2)}</pre>
      ` : ""}
    `;
  }

  function loadCDCSession(assessmentId) {
    const record = cdcRecords.find(r => r.assessment_id === assessmentId);
    if (!record) return;

    const inputs = record.cdc_inputs;
    const probPct = record.probability_pct !== undefined ? record.probability_pct : (record.model_probability * 100);

    DiaPredictApp.setCDCActiveAssessment(inputs, {
      assessment_id: record.assessment_id,
      probability: record.model_probability,
      probability_pct: probPct,
      screening_prediction: record.predicted_class || (record.model_probability >= 0.145 ? "Positive" : "Negative"),
      diagnostic_prediction: record.model_probability >= 0.5 ? "Positive" : "Negative",
      screening_threshold: 0.145,
      screening_threshold_pct: 14.5
    }, record.assessment_id);

    DiaPredictApp.showToast(`CDC record ${assessmentId} loaded into active session.`, "success");
    setTimeout(() => { window.location.href = "/cdc/results"; }, 400);
  }
});
