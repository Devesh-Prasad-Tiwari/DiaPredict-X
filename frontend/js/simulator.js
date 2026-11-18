/**
 * DiaPredict-X: What-If Assessment & Prevention Simulator Controller
 * File: frontend/js/simulator.js
 */

// Global String prototype utility for proper capitalization
if (!String.prototype.capitalize) {
  String.prototype.capitalize = function() {
    return this.charAt(0).toUpperCase() + this.slice(1).toLowerCase();
  };
}

const SYMPTOM_NAMES = [
  "Polyuria", "Polydipsia", "sudden weight loss", "weakness", "Polyphagia",
  "Genital thrush", "visual blurring", "Itching", "Irritability", "delayed healing",
  "partial paresis", "muscle stiffness", "Alopecia", "Obesity"
];

document.addEventListener("DOMContentLoaded", () => {
  const baselineInputs = DiaPredictApp.getActiveInputs();
  const form = document.getElementById("simulatorForm");
  const btnRun = document.getElementById("btnRunSimulation");
  const loadingOverlay = document.getElementById("simLoadingOverlay");

  // Setup segmented controls for simulator
  setupSimControls(baselineInputs);

  // Setup form-level event delegation for segmented controls as an additional robustness layer
  if (form) {
    form.addEventListener("click", (e) => {
      const btn = e.target.closest(".segment-btn");
      if (!btn) return;
      const ctrl = btn.closest(".segmented-control");
      if (!ctrl) return;
      const fieldAttr = ctrl.getAttribute("data-field");
      if (!fieldAttr) return;
      const sym = fieldAttr.replace(/^sim_/, "");
      if (btn.classList.contains("yes")) {
        setBinaryControlState(sym, "Yes");
      } else if (btn.classList.contains("no")) {
        setBinaryControlState(sym, "No");
      }
    });
  }

  // Check if simulation result exists in session, otherwise run initial
  const cachedSim = DiaPredictApp.getActiveSimulation();
  if (cachedSim) {
    renderSimulationResults(cachedSim);
  }

  if (btnRun) {
    btnRun.addEventListener("click", async () => {
      const modifiedInputs = extractSimData();

      if (loadingOverlay) loadingOverlay.style.display = "flex";

      try {
        const response = await DiaPredictAPI.runSimulation(baselineInputs, modifiedInputs, true);
        if (response && response.status === "success") {
          const simRes = response.data;
          DiaPredictApp.setActiveSimulation(simRes);
          renderSimulationResults(simRes);
          DiaPredictApp.showToast("Simulation executed successfully!", "success");
        } else {
          throw new Error("Simulation execution failed.");
        }
      } catch (error) {
        DiaPredictApp.showToast(`Simulation error: ${error.message}`, "danger");
      } finally {
        if (loadingOverlay) loadingOverlay.style.display = "none";
      }
    });
  }
});

function setBinaryControlState(sym, val) {
  const sanitizedId = sym.replace(/\s+/g, '_');
  const hiddenInput = document.getElementById(`sim_${sanitizedId}`) || document.getElementById(`sim_${sym}`);
  const ctrl = document.querySelector(`.segmented-control[data-field="sim_${sym}"], .segmented-control[data-field="sim_${sanitizedId}"]`);
  
  const isYes = (String(val).trim().toLowerCase() === "yes" || val === 1 || val === true);
  const normalizedVal = isYes ? "Yes" : "No";

  if (hiddenInput) {
    hiddenInput.value = normalizedVal;
  }

  if (ctrl) {
    const btnNo = ctrl.querySelector(".segment-btn.no");
    const btnYes = ctrl.querySelector(".segment-btn.yes");

    if (isYes) {
      if (btnYes) {
        btnYes.classList.add("active");
        btnYes.setAttribute("aria-pressed", "true");
      }
      if (btnNo) {
        btnNo.classList.remove("active");
        btnNo.setAttribute("aria-pressed", "false");
      }
    } else {
      if (btnNo) {
        btnNo.classList.add("active");
        btnNo.setAttribute("aria-pressed", "true");
      }
      if (btnYes) {
        btnYes.classList.remove("active");
        btnYes.setAttribute("aria-pressed", "false");
      }
    }
  }
}

function setupSimControls(initialData) {
  if (!initialData) initialData = {};

  // Age
  const ageInput = document.getElementById("simAge");
  if (ageInput && initialData["Age"] !== undefined) ageInput.value = initialData["Age"];

  // Gender
  const genderSelect = document.getElementById("simGender");
  if (genderSelect && initialData["Gender"] !== undefined) genderSelect.value = initialData["Gender"];

  // Symptoms
  SYMPTOM_NAMES.forEach(sym => {
    const sanitizedId = sym.replace(/\s+/g, '_');
    const rawVal = initialData[sym] !== undefined 
      ? initialData[sym] 
      : (initialData[sanitizedId] !== undefined ? initialData[sanitizedId] : "No");

    // Initialize state
    setBinaryControlState(sym, rawVal);

    // Attach direct click listeners to each button
    const ctrl = document.querySelector(`.segmented-control[data-field="sim_${sym}"], .segmented-control[data-field="sim_${sanitizedId}"]`);
    if (ctrl) {
      const btnNo = ctrl.querySelector(".segment-btn.no");
      const btnYes = ctrl.querySelector(".segment-btn.yes");

      btnNo?.addEventListener("click", (e) => {
        e.preventDefault();
        setBinaryControlState(sym, "No");
      });

      btnYes?.addEventListener("click", (e) => {
        e.preventDefault();
        setBinaryControlState(sym, "Yes");
      });
    }
  });
}

function extractSimData() {
  const ageInput = document.getElementById("simAge");
  const genderSelect = document.getElementById("simGender");

  const data = {
    "Age": parseInt(ageInput ? ageInput.value : 48, 10),
    "Gender": genderSelect ? genderSelect.value : "Male"
  };

  SYMPTOM_NAMES.forEach(sym => {
    const sanitizedId = sym.replace(/\s+/g, '_');
    const hiddenInput = document.getElementById(`sim_${sanitizedId}`) || document.getElementById(`sim_${sym}`);
    data[sym] = hiddenInput ? hiddenInput.value : "No";
  });

  return data;
}

function renderSimulationResults(simRes) {
  const resultsSection = document.getElementById("simulationResultsSection");
  if (resultsSection) resultsSection.style.display = "block";

  const baseP = simRes.baseline.probability_pct;
  const modP = simRes.modified.probability_pct;
  const deltaPp = simRes.comparison.percentage_point_change;
  const nChanged = simRes.comparison.n_changed_features;
  const direction = simRes.comparison.direction;

  // 1. Metric Cards
  document.getElementById("simMetricBaseline").textContent = `${baseP.toFixed(1)}%`;
  document.getElementById("simMetricModified").textContent = `${modP.toFixed(1)}%`;
  
  const elDelta = document.getElementById("simMetricDelta");
  elDelta.textContent = `${deltaPp > 0 ? '+' : ''}${deltaPp.toFixed(1)} percentage points`;
  elDelta.className = `metric-value ${deltaPp > 0 ? 'text-danger' : deltaPp < 0 ? 'text-success' : ''}`;
  
  const relText = simRes.comparison.relative_change_pct !== undefined ? ` (${simRes.comparison.relative_change_pct > 0 ? '+' : ''}${simRes.comparison.relative_change_pct.toFixed(1)}% relative change)` : '';
  document.getElementById("simMetricDirection").textContent = `${direction}${relText}`;
  document.getElementById("simMetricCount").textContent = `${nChanged} modified`;

  // 2. Plotly Bar Comparison Chart
  renderComparisonBar(baseP, modP, deltaPp);

  // 3. Attribution Shift Table & Bar
  renderAttributionShifts(simRes.comparison.feature_shifts);

  // 4. Detailed Differences List
  renderParameterDifferences(simRes.comparison.changed_features);
}

function renderComparisonBar(baseP, modP, deltaPp) {
  const container = document.getElementById("simComparisonBarChart");
  if (!container || !window.Plotly) return;

  const data = [{
    type: "bar",
    x: ["Baseline Assessment", "What-If Scenario"],
    y: [baseP, modP],
    text: [`${baseP.toFixed(1)}%`, `${modP.toFixed(1)}%`],
    textposition: "auto",
    marker: {
      color: [
        baseP >= 50 ? "#DC2626" : "#1565C0",
        modP >= 50 ? "#DC2626" : "#1565C0"
      ]
    }
  }];

  const layout = {
    title: { text: `Scenario Probability Comparison (Shift: ${deltaPp > 0 ? '+' : ''}${deltaPp.toFixed(1)} pp)`, font: { size: 14, color: "#0D2B45" } },
    yaxis: { title: "Positive Risk Probability (%)", range: [0, 105] },
    shapes: [{
      type: "line",
      x0: -0.5,
      x1: 1.5,
      y0: 50,
      y1: 50,
      line: { color: "gray", dash: "dash", width: 1.5 }
    }],
    annotations: [{
      x: 1.3,
      y: 52,
      text: "50% Cutoff",
      showarrow: false,
      font: { color: "gray", size: 11 }
    }],
    height: 350,
    margin: { t: 40, r: 20, l: 45, b: 40 },
    paper_bgcolor: "transparent",
    plot_bgcolor: "transparent"
  };

  Plotly.newPlot(container, data, layout, { responsive: true, displayModeBar: false });
}

function renderAttributionShifts(shifts) {
  const container = document.getElementById("simShiftsBarChart");
  const tableBody = document.getElementById("simShiftsTableBody");
  if (!container || !window.Plotly) return;

  const activeShifts = shifts.filter(s => Math.abs(s.shap_shift) > 0.001).slice(0, 8);

  if (activeShifts.length === 0) {
    container.innerHTML = `<div style="padding:40px; text-align:center; color:var(--text-muted);">No attribution shifts detected (inputs are identical to baseline).</div>`;
    if (tableBody) tableBody.innerHTML = `<tr><td colspan="4" style="text-align:center; color:var(--text-muted);">No changes made</td></tr>`;
    return;
  }

  const sorted = [...activeShifts].reverse();
  const labels = sorted.map(s => s.is_changed ? `${s.feature} (${s.baseline_value} -> ${s.modified_value})` : s.feature);
  const shiftVals = sorted.map(s => s.shap_shift * 100);
  const colors = shiftVals.map(v => v > 0 ? "#DC2626" : "#16A34A");

  const data = [{
    type: "bar",
    orientation: "h",
    x: shiftVals,
    y: labels,
    marker: { color: colors },
    text: shiftVals.map(v => `${v >= 0 ? '+' : ''}${v.toFixed(2)} pp`),
    textposition: "auto"
  }];

  const layout = {
    title: { text: "SHAP Attribution Shifts for Modified Features", font: { size: 14, color: "#0D2B45" } },
    xaxis: { title: "SHAP Shift (Percentage Points)" },
    yaxis: { tickfont: { size: 10 } },
    height: 350,
    margin: { t: 40, r: 20, l: 150, b: 40 },
    paper_bgcolor: "transparent",
    plot_bgcolor: "transparent"
  };

  Plotly.newPlot(container, data, layout, { responsive: true, displayModeBar: false });

  if (tableBody) {
    tableBody.innerHTML = activeShifts.map(s => `
      <tr>
        <td><strong>${s.feature}</strong></td>
        <td><code>${s.baseline_value}</code> &rarr; <code>${s.modified_value}</code></td>
        <td style="font-weight:700; color:${s.shap_shift > 0 ? 'var(--danger)' : 'var(--success)'};">
          ${s.shap_shift >= 0 ? '+' : ''}${(s.shap_shift * 100).toFixed(2)} pp
        </td>
        <td>
          <span class="risk-badge ${s.shap_shift > 0 ? 'risk-badge-high' : 'risk-badge-low'}" style="font-size:0.75rem;">
            ${s.shap_shift > 0 ? 'Increased Risk' : 'Decreased Risk'}
          </span>
        </td>
      </tr>
    `).join("");
  }
}

function renderParameterDifferences(changedFeatures) {
  const container = document.getElementById("simParamDifferencesList");
  if (!container) return;

  const entries = Object.entries(changedFeatures || {});
  if (entries.length === 0) {
    container.innerHTML = `<p style="font-size:0.88rem; color:var(--text-muted);">No input modifications detected.</p>`;
    return;
  }

  container.innerHTML = entries.map(([feat, diff]) => `
    <div style="background:#F8FAFC; border:1px solid var(--border-color); border-radius:var(--radius-sm); padding:10px 14px; margin-bottom:8px; display:flex; justify-content:space-between; align-items:center;">
      <span style="font-weight:600; text-transform:capitalize;">${feat}</span>
      <span>
        <code style="color:var(--text-muted);">${diff.baseline}</code> &rarr; 
        <strong style="color:var(--primary-blue);">${diff.modified}</strong>
      </span>
    </div>
  `).join("");
}

