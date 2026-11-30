/**
 * DiaPredict-X: CDC Lifestyle What-If Simulator Controller
 * File: frontend/js/cdc_simulator.js
 */

document.addEventListener("DOMContentLoaded", () => {
  const baselineInputs = DiaPredictApp.getCDCActiveInputs();
  const btnRun = document.getElementById("btnRunCDCSimulation");
  const btnReset = document.getElementById("btnSyncWithBaseline");
  const loadingOverlay = document.getElementById("cdcSimLoadingOverlay");
  const bmiInput = document.getElementById("sim_BMI");
  const bmiBadge = document.getElementById("simBMIBadge");

  // Setup form with baseline values
  setupCDCSimControls(baselineInputs);

  // Dynamic BMI badge
  if (bmiInput && bmiBadge) {
    const updateBMIBadge = () => {
      const val = parseFloat(bmiInput.value);
      if (isNaN(val)) return;
      if (val < 18.5) {
        bmiBadge.textContent = "Underweight";
        bmiBadge.className = "risk-badge risk-badge-low";
      } else if (val < 25.0) {
        bmiBadge.textContent = "Normal Weight";
        bmiBadge.className = "risk-badge risk-badge-low";
      } else if (val < 30.0) {
        bmiBadge.textContent = "Overweight";
        bmiBadge.className = "risk-badge risk-badge-mod";
      } else if (val < 35.0) {
        bmiBadge.textContent = "Class I Obesity";
        bmiBadge.className = "risk-badge risk-badge-high";
      } else if (val < 40.0) {
        bmiBadge.textContent = "Class II Obesity";
        bmiBadge.className = "risk-badge risk-badge-high";
      } else {
        bmiBadge.textContent = "Class III Severe Obesity";
        bmiBadge.className = "risk-badge risk-badge-high";
      }
    };
    bmiInput.addEventListener("input", updateBMIBadge);
    updateBMIBadge();
  }

  // Reset to baseline
  if (btnReset) {
    btnReset.addEventListener("click", () => {
      setupCDCSimControls(baselineInputs);
      DiaPredictApp.showToast("Simulator parameters reset to active baseline profile.", "info");
    });
  }

  // Check cached simulation
  const cachedSim = DiaPredictApp.getCDCActiveSimulation();
  if (cachedSim) {
    renderCDCSimulationResults(cachedSim);
  }

  // Execute simulation
  if (btnRun) {
    btnRun.addEventListener("click", async () => {
      const modifiedInputs = extractCDCSimData();

      if (loadingOverlay) loadingOverlay.style.display = "flex";

      try {
        const response = await DiaPredictAPI.runCDCSimulation(baselineInputs, modifiedInputs);
        if (response && response.status === "success" && response.simulation) {
          const simRes = response.simulation;
          DiaPredictApp.setCDCActiveSimulation(simRes);
          renderCDCSimulationResults(simRes);
          const deltaSign = simRes.delta_probability_pp >= 0 ? "+" : "";
          DiaPredictApp.showToast(`Simulation complete: ΔP = ${deltaSign}${simRes.delta_probability_pp} pp`, "success");
        } else {
          throw new Error("Simulation execution failed or returned invalid data.");
        }
      } catch (error) {
        console.error("Simulation error:", error);
        DiaPredictApp.showToast(`Simulation failed: ${error.message}`, "danger");
      } finally {
        if (loadingOverlay) loadingOverlay.style.display = "none";
      }
    });
  }
});

function setupCDCSimControls(data) {
  if (!data) return;

  // BMI
  const bmiEl = document.getElementById("sim_BMI");
  if (bmiEl && data["BMI"] !== undefined) {
    bmiEl.value = data["BMI"];
    bmiEl.dispatchEvent(new Event("input"));
  }

  // Selects
  const selects = ["GenHlth", "Age"];
  selects.forEach(field => {
    const el = document.getElementById(`sim_${field}`);
    if (el && data[field] !== undefined) el.value = String(data[field]);
  });

  // Numerics
  const numFields = ["PhysHlth", "MentHlth"];
  numFields.forEach(field => {
    const el = document.getElementById(`sim_${field}`);
    if (el && data[field] !== undefined) el.value = data[field];
  });

  // Hidden demographic features
  ["Education", "Income", "AnyHealthcare", "NoDocbcCost"].forEach(field => {
    const el = document.getElementById(`sim_${field}`);
    if (el && data[field] !== undefined) el.value = data[field];
  });

  // Segmented Binary Fields
  const binaryFields = [
    "HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "Smoker", "HvyAlcoholConsump",
    "DiffWalk", "Sex"
  ];

  binaryFields.forEach(field => {
    const hiddenInput = document.getElementById(`sim_${field}`);
    const ctrl = document.querySelector(`.segmented-control[data-field="sim_${field}"]`);
    const val = data[field] !== undefined ? parseInt(data[field], 10) : 0;

    if (hiddenInput) hiddenInput.value = String(val);
    if (ctrl) {
      const btnNo = ctrl.querySelector(".segment-btn.no");
      const btnYes = ctrl.querySelector(".segment-btn.yes");
      if (val === 1) {
        btnYes?.classList.add("active");
        btnNo?.classList.remove("active");
      } else {
        btnNo?.classList.add("active");
        btnYes?.classList.remove("active");
      }

      if (btnNo) {
        btnNo.onclick = () => {
          btnNo.classList.add("active");
          if (btnYes) btnYes.classList.remove("active");
          if (hiddenInput) hiddenInput.value = btnNo.getAttribute("data-val") || "0";
        };
      }

      if (btnYes) {
        btnYes.onclick = () => {
          btnYes.classList.add("active");
          if (btnNo) btnNo.classList.remove("active");
          if (hiddenInput) hiddenInput.value = btnYes.getAttribute("data-val") || "1";
        };
      }
    }
  });
}

function extractCDCSimData() {
  const data = {};

  // BMI
  const bmiEl = document.getElementById("sim_BMI");
  data["BMI"] = parseFloat(bmiEl ? bmiEl.value : 28.0);

  // Selects
  ["GenHlth", "Age"].forEach(field => {
    const el = document.getElementById(`sim_${field}`);
    data[field] = parseInt(el ? el.value : 1, 10);
  });

  // Numerics
  ["PhysHlth", "MentHlth"].forEach(field => {
    const el = document.getElementById(`sim_${field}`);
    data[field] = parseInt(el ? el.value : 0, 10);
  });

  // Binary fields
  const binaryFields = [
    "HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "Smoker", "HvyAlcoholConsump",
    "DiffWalk", "Sex"
  ];

  binaryFields.forEach(field => {
    const el = document.getElementById(`sim_${field}`);
    data[field] = parseInt(el ? el.value : 0, 10);
  });

  // Preserved demographics
  ["Education", "Income", "AnyHealthcare", "NoDocbcCost"].forEach(field => {
    const el = document.getElementById(`sim_${field}`);
    data[field] = parseInt(el ? el.value : 1, 10);
  });

  return data;
}

function renderCDCSimulationResults(sim) {
  const resultsSection = document.getElementById("cdcSimResultsSection");
  if (resultsSection) resultsSection.style.display = "block";

  const pBase = sim.baseline_probability_pct || (sim.baseline_probability * 100);
  const pMod = sim.modified_probability_pct || (sim.modified_probability * 100);
  const delta = sim.delta_probability_pp !== undefined ? sim.delta_probability_pp : (pMod - pBase);
  const rel = sim.relative_change_pct || 0;

  // KPI 1: Baseline
  const kpiBase = document.getElementById("simKpiBaselineProb");
  const kpiBaseClass = document.getElementById("simKpiBaselineClass");
  if (kpiBase) kpiBase.textContent = `${pBase.toFixed(1)}%`;
  if (kpiBaseClass) kpiBaseClass.textContent = sim.baseline_prediction || "Screening Profile";

  // KPI 2: Modified
  const kpiMod = document.getElementById("simKpiModifiedProb");
  const kpiModClass = document.getElementById("simKpiModifiedClass");
  if (kpiMod) kpiMod.textContent = `${pMod.toFixed(1)}%`;
  if (kpiModClass) kpiModClass.textContent = sim.modified_prediction || "Modified Profile";

  // KPI 3: Delta P
  const kpiDelta = document.getElementById("simKpiDeltaP");
  const kpiRel = document.getElementById("simKpiRelChange");
  if (kpiDelta) {
    const sign = delta > 0 ? "+" : "";
    kpiDelta.textContent = `${sign}${delta.toFixed(2)} percentage points`;
    kpiDelta.style.fontSize = "1.35rem";
    kpiDelta.style.color = delta < 0 ? "#16A34A" : (delta > 0 ? "#DC2626" : "var(--primary-blue)");
  }
  if (kpiRel) {
    const sign = rel > 0 ? "+" : "";
    kpiRel.textContent = `(${sign}${rel.toFixed(1)}% relative change)`;
  }

  // KPI 4: Changed count
  const kpiCount = document.getElementById("simKpiChangedCount");
  if (kpiCount) kpiCount.textContent = sim.num_changed_features || Object.keys(sim.changed_features || {}).length;

  // Chart: Probability Comparison
  renderCDCComparisonChart(pBase, pMod);

  // Table: Changed Features
  renderCDCChangedTable(sim.changed_features || {});

  // Table & Chart: SHAP Attribution Shifts
  renderCDCShapShifts(sim.shap_attribution_shifts || []);

  // Smooth scroll to results
  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderCDCComparisonChart(pBase, pMod) {
  const container = document.getElementById("cdcSimCompareChart");
  if (!container || !window.Plotly) return;

  const trace = {
    x: ["Baseline Assessment", "Modified Scenario"],
    y: [pBase, pMod],
    type: "bar",
    marker: {
      color: ["#0D2B45", pMod < pBase ? "#16A34A" : "#DC2626"]
    },
    text: [`${pBase.toFixed(1)}%`, `${pMod.toFixed(1)}%`],
    textposition: "auto"
  };

  const layout = {
    title: {
      text: "Baseline vs. Modified Risk Probability (T* = 14.50%)",
      font: { size: 13, color: "#0D2B45" }
    },
    yaxis: {
      title: "Model Risk Probability (%)",
      range: [0, Math.max(60, pBase + 10, pMod + 10)]
    },
    shapes: [
      {
        type: "line",
        x0: -0.5,
        x1: 1.5,
        y0: 14.5,
        y1: 14.5,
        line: { color: "#1565C0", width: 2, dash: "dash" }
      }
    ],
    annotations: [
      {
        x: 1,
        y: 14.5,
        xref: "x",
        yref: "y",
        text: "Optimal Screening Cutoff (14.50%)",
        showarrow: false,
        yshift: 12,
        font: { size: 10, color: "#1565C0" }
      }
    ],
    margin: { t: 40, r: 20, l: 50, b: 40 },
    height: 280,
    paper_bgcolor: "transparent",
    plot_bgcolor: "transparent"
  };

  const config = { responsive: true, displayModeBar: false };
  Plotly.newPlot(container, [trace], layout, config);
}

function renderCDCChangedTable(changedFeatures) {
  const tbody = document.getElementById("cdcChangedFeaturesTable");
  if (!tbody) return;

  const entries = Object.entries(changedFeatures);
  if (entries.length === 0) {
    tbody.innerHTML = `<tr><td colspan="4" style="padding:16px; text-align:center; color:var(--text-muted);">No parameters were changed from baseline.</td></tr>`;
    return;
  }

  tbody.innerHTML = entries.map(([feature, diffObj]) => {
    const diff = diffObj.diff;
    const isBeneficial = (
      (feature === "PhysActivity" && diff > 0) ||
      (feature === "Fruits" && diff > 0) ||
      (feature === "Veggies" && diff > 0) ||
      (feature === "HighBP" && diff < 0) ||
      (feature === "HighChol" && diff < 0) ||
      (feature === "Smoker" && diff < 0) ||
      (feature === "BMI" && diff < 0) ||
      (feature === "GenHlth" && diff < 0)
    );

    const badgeCls = isBeneficial ? "risk-badge-low" : "risk-badge-high";
    const dirText = isBeneficial ? "Protective Shift" : "Risk Escalation";

    return `
      <tr style="border-bottom: 1px solid var(--border-color);">
        <td style="padding:8px 10px; font-weight:700; color:var(--dark-blue);">${feature}</td>
        <td style="padding:8px 10px; font-family:monospace;">${diffObj.baseline}</td>
        <td style="padding:8px 10px; font-family:monospace; font-weight:700;">${diffObj.modified}</td>
        <td style="padding:8px 10px;">
          <span class="risk-badge ${badgeCls}" style="font-size:0.75rem;">${dirText}</span>
        </td>
      </tr>
    `;
  }).join("");
}

function renderCDCShapShifts(shifts) {
  const tbody = document.getElementById("cdcShapShiftsTable");
  const chartContainer = document.getElementById("cdcShapShiftsChart");

  // Filter top 10 shifts by absolute shift
  const topShifts = shifts.filter(s => s.abs_shift > 0.0001).slice(0, 10);

  if (tbody) {
    if (topShifts.length === 0) {
      tbody.innerHTML = `<tr><td colspan="4" style="padding:14px; text-align:center; color:var(--text-muted);">Zero feature attribution shifts observed.</td></tr>`;
    } else {
      tbody.innerHTML = topShifts.map(s => {
        const delta = s.shap_delta;
        const color = delta < 0 ? "#16A34A" : "#DC2626";
        const sign = delta > 0 ? "+" : "";

        return `
          <tr style="border-bottom: 1px solid var(--border-color);">
            <td style="padding:6px 10px; font-weight:600;">${s.feature}${s.is_changed ? " *" : ""}</td>
            <td style="padding:6px 10px; font-family:monospace; font-size:0.8rem;">${s.shap_baseline.toFixed(3)}</td>
            <td style="padding:6px 10px; font-family:monospace; font-size:0.8rem;">${s.shap_modified.toFixed(3)}</td>
            <td style="padding:6px 10px; font-family:monospace; font-weight:700; color:${color}; font-size:0.82rem;">
              ${sign}${delta.toFixed(3)}
            </td>
          </tr>
        `;
      }).join("");
    }
  }

  if (chartContainer && window.Plotly && topShifts.length > 0) {
    const reversed = [...topShifts].reverse();
    const yLabels = reversed.map(s => s.feature + (s.is_changed ? " *" : ""));
    const xValues = reversed.map(s => s.shap_delta);
    const colors = reversed.map(s => s.shap_delta < 0 ? "#16A34A" : "#DC2626");

    const trace = {
      type: "bar",
      orientation: "h",
      x: xValues,
      y: yLabels,
      marker: { color: colors },
      text: xValues.map(v => `${v >= 0 ? "+" : ""}${v.toFixed(3)}`),
      textposition: "auto"
    };

    const layout = {
      title: {
        text: "Top SHAP Attribution Shifts (&Delta;&phi;)",
        font: { size: 13, color: "#0D2B45" }
      },
      xaxis: {
        title: "&Delta;&phi; Shift (Logit Scale)",
        zeroline: true,
        zerolinecolor: "#94A3B8"
      },
      yaxis: {
        automargin: true,
        tickfont: { size: 10 }
      },
      margin: { t: 40, r: 25, l: 120, b: 40 },
      height: 380,
      paper_bgcolor: "transparent",
      plot_bgcolor: "transparent"
    };

    const config = { responsive: true, displayModeBar: false };
    Plotly.newPlot(container, [trace], layout, config);
  }
}

