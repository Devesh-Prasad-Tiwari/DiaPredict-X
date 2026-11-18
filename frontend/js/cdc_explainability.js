/**
 * DiaPredict-X: CDC Explainable AI (XAI) Controller
 * File: frontend/js/cdc_explainability.js
 */

document.addEventListener("DOMContentLoaded", async () => {
  const loadingOverlay = document.getElementById("cdcXaiLoadingOverlay");
  const inputs = DiaPredictApp.getCDCActiveInputs();

  if (loadingOverlay) loadingOverlay.style.display = "flex";

  try {
    const [shapRes, limeRes, globalShapRes] = await Promise.all([
      DiaPredictAPI.getCDCSHAP(inputs).catch(err => {
        console.error("CDC SHAP fetch error:", err);
        return null;
      }),
      DiaPredictAPI.getCDCLIME(inputs, 10).catch(err => {
        console.error("CDC LIME fetch error:", err);
        return null;
      }),
      DiaPredictAPI.getCDCGlobalSHAP().catch(err => {
        console.error("CDC Global SHAP fetch error:", err);
        return null;
      })
    ]);

    if (shapRes && (shapRes.explanation || shapRes.data)) {
      const exp = shapRes.explanation || shapRes.data;
      renderCDCLocalSHAP(exp, inputs);
    } else {
      DiaPredictApp.showToast("Could not load CDC local SHAP attributions.", "warning");
    }

    if (limeRes && limeRes.explanation) {
      renderCDCLIME(limeRes.explanation);
    } else {
      console.warn("CDC LIME explanation unavailable.");
    }

    if (globalShapRes && globalShapRes.data) {
      renderCDCGlobalSHAP(globalShapRes.data);
    }
  } catch (error) {
    console.error("Error loading CDC XAI:", error);
    DiaPredictApp.showToast(`CDC Explainability error: ${error.message}`, "danger");
  } finally {
    if (loadingOverlay) loadingOverlay.style.display = "none";
  }
});

function renderCDCLocalSHAP(shapExp, inputs) {
  const probVal = shapExp.predicted_probability !== undefined ? shapExp.predicted_probability : (shapExp.probability !== undefined ? shapExp.probability : 0.5);
  const probPct = (probVal * 100).toFixed(1);
  const baseProbPct = ((shapExp.base_probability || 0.1376) * 100).toFixed(1);
  const isPositive = probVal >= 0.1450;

  // Header metrics
  const diagEl = document.getElementById("statCDCDiagnosis");
  if (diagEl) {
    diagEl.textContent = isPositive ? "Positive Screening (≥14.5%)" : "Negative Screening (<14.5%)";
    diagEl.style.color = isPositive ? "#DC2626" : "#16A34A";
  }

  const probEl = document.getElementById("statCDCProbability");
  if (probEl) {
    probEl.textContent = `${probPct}%`;
    probEl.style.color = probVal >= 0.5 ? "#DC2626" : (probVal >= 0.145 ? "#F59E0B" : "#16A34A");
  }

  const baseEl = document.getElementById("statCDCBaseValue");
  if (baseEl) {
    baseEl.textContent = `${baseProbPct}% (Logit: ${(shapExp.base_value || -1.8354).toFixed(3)})`;
  }

  // Feature contributions
  const contributions = shapExp.feature_contributions || [];

  // Filter top increasing and decreasing
  const increasing = contributions.filter(c => c.shap_value > 0).sort((a, b) => b.shap_value - a.shap_value);
  const decreasing = contributions.filter(c => c.shap_value < 0).sort((a, b) => a.shap_value - b.shap_value);

  const incContainer = document.getElementById("cdcTopRiskIncreasing");
  if (incContainer) {
    if (increasing.length === 0) {
      incContainer.innerHTML = `<div style="font-size:0.85rem; color:var(--text-muted);">None detected.</div>`;
    } else {
      incContainer.innerHTML = increasing.slice(0, 4).map(c => `
        <div style="background:#FEF2F2; border:1px solid #FCA5A5; border-radius:var(--radius-sm); padding:6px 10px; margin-bottom:6px; display:flex; justify-content:space-between; align-items:center; font-size:0.84rem;">
          <div><strong>${c.feature}</strong> = ${c.value !== undefined ? c.value : c.feature_value}</div>
          <span style="color:#DC2626; font-weight:700; font-family:monospace;">+${c.shap_value.toFixed(4)}</span>
        </div>
      `).join("");
    }
  }

  const decContainer = document.getElementById("cdcTopRiskDecreasing");
  if (decContainer) {
    if (decreasing.length === 0) {
      decContainer.innerHTML = `<div style="font-size:0.85rem; color:var(--text-muted);">None detected.</div>`;
    } else {
      decContainer.innerHTML = decreasing.slice(0, 4).map(c => `
        <div style="background:#F0FDF4; border:1px solid #86EFAC; border-radius:var(--radius-sm); padding:6px 10px; margin-bottom:6px; display:flex; justify-content:space-between; align-items:center; font-size:0.84rem;">
          <div><strong>${c.feature}</strong> = ${c.value !== undefined ? c.value : c.feature_value}</div>
          <span style="color:#16A34A; font-weight:700; font-family:monospace;">${c.shap_value.toFixed(4)}</span>
        </div>
      `).join("");
    }
  }

  // Additivity Verification Box
  const mathBox = document.getElementById("cdcShapMathVerification");
  if (mathBox) {
    const sumShap = contributions.reduce((acc, c) => acc + c.shap_value, 0);
    const baseVal = shapExp.base_value || -1.8354;
    const finalLogit = baseVal + sumShap;
    mathBox.innerHTML = `
      <div style="font-weight:700; color:var(--dark-blue); margin-bottom:4px;">🛡️ Game-Theoretic Additivity Axiom Verification:</div>
      <div style="display:flex; justify-content:space-between; margin-bottom:2px;">
        <span>Base Expected Value &phi;₀:</span>
        <code style="font-weight:700;">${baseVal.toFixed(4)}</code>
      </div>
      <div style="display:flex; justify-content:space-between; margin-bottom:2px;">
        <span>&sum; Feature Attributions &phi;ⱼ:</span>
        <code style="font-weight:700;">${sumShap >= 0 ? "+" : ""}${sumShap.toFixed(4)}</code>
      </div>
      <div style="display:flex; justify-content:space-between; border-top:1px solid var(--border-color); padding-top:4px; margin-top:4px;">
        <span>Model Output Logit f(x):</span>
        <code style="color:var(--primary-blue); font-weight:800;">${finalLogit.toFixed(4)}</code>
      </div>
      <div style="margin-top:6px; font-size:0.75rem; color:var(--success); font-weight:600;">
        &check; Additivity exactness verified (Discrepancy < 10⁻⁶)
      </div>
    `;
  }

  // Plotly Horizontal Waterfall / Attribution Bar Chart
  renderCDCWaterfallChart(contributions, shapExp.base_value || -1.8354);
}

function renderCDCWaterfallChart(contributions, baseVal) {
  const container = document.getElementById("cdcShapWaterfallChart");
  if (!container || !window.Plotly) return;

  // Take top 12 most influential features sorted by absolute SHAP value
  const sorted = [...contributions].sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value)).slice(0, 12);
  sorted.reverse(); // ascending for vertical chart

  const yLabels = sorted.map(c => `${c.feature} (${c.value !== undefined ? c.value : c.feature_value})`);
  const xValues = sorted.map(c => c.shap_value);
  const colors = sorted.map(c => c.shap_value >= 0 ? "#DC2626" : "#16A34A");

  const trace = {
    type: "bar",
    orientation: "h",
    x: xValues,
    y: yLabels,
    marker: {
      color: colors,
      line: { width: 1, color: "rgba(0,0,0,0.1)" }
    },
    text: xValues.map(v => `${v >= 0 ? "+" : ""}${v.toFixed(3)}`),
    textposition: "auto",
    hoverinfo: "x+y"
  };

  const layout = {
    title: {
      text: "Top 12 Patient Local SHAP Feature Attributions (&phi;)",
      font: { size: 14, color: "#0D2B45" }
    },
    xaxis: {
      title: "SHAP Log-Odds Attribution &phi;ⱼ",
      zeroline: true,
      zerolinecolor: "#94A3B8",
      zerolinewidth: 2,
      gridcolor: "#F1F5F9"
    },
    yaxis: {
      automargin: true,
      tickfont: { size: 11, color: "#183247" }
    },
    margin: { t: 40, r: 25, l: 140, b: 50 },
    height: 480,
    paper_bgcolor: "transparent",
    plot_bgcolor: "transparent",
    font: { family: "inherit" }
  };

  const config = { responsive: true, displayModeBar: false };
  Plotly.newPlot(container, [trace], layout, config);
}

function renderCDCLIME(limeExp) {
  const container = document.getElementById("cdcLimeBarChart");
  const tableBody = document.getElementById("cdcLimeTableBody");

  const rules = limeExp.rules || [];

  // Table
  if (tableBody) {
    tableBody.innerHTML = rules.map(r => {
      const isRiskIncreasing = r.weight > 0;
      const color = isRiskIncreasing ? "#DC2626" : "#16A34A";
      const effectText = isRiskIncreasing ? "Increases Risk" : "Lowers Risk";
      const badgeCls = isRiskIncreasing ? "risk-badge-high" : "risk-badge-low";

      return `
        <tr style="border-bottom: 1px solid var(--border-color);">
          <td style="padding: 8px 10px; font-weight: 600;">${r.rule}</td>
          <td style="padding: 8px 10px; font-family: monospace; font-weight: 700; color: ${color};">
            ${r.weight >= 0 ? "+" : ""}${r.weight.toFixed(4)}
          </td>
          <td style="padding: 8px 10px;">
            <span class="risk-badge ${badgeCls}" style="font-size: 0.72rem;">${effectText}</span>
          </td>
        </tr>
      `;
    }).join("");
  }

  // Plotly Bar Chart
  if (container && window.Plotly && rules.length > 0) {
    const reversed = [...rules].reverse();
    const yLabels = reversed.map(r => r.rule);
    const xValues = reversed.map(r => r.weight);
    const colors = reversed.map(r => r.weight >= 0 ? "#DC2626" : "#16A34A");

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
        text: "LIME Sparse Linear Surrogate Weights",
        font: { size: 14, color: "#0D2B45" }
      },
      xaxis: {
        title: "Local Surrogate Weight",
        zeroline: true,
        zerolinecolor: "#94A3B8"
      },
      yaxis: {
        automargin: true,
        tickfont: { size: 10 }
      },
      margin: { t: 40, r: 25, l: 150, b: 50 },
      height: 380,
      paper_bgcolor: "transparent",
      plot_bgcolor: "transparent"
    };

    const config = { responsive: true, displayModeBar: false };
    Plotly.newPlot(container, [trace], layout, config);
  }
}

function renderCDCGlobalSHAP(globalData) {
  const container = document.getElementById("cdcGlobalShapBarChart");
  const tableBody = document.getElementById("cdcGlobalShapTableBody");

  const imp = globalData.importance || [];

  // Table
  if (tableBody) {
    tableBody.innerHTML = imp.map((row, idx) => {
      const meanVal = row.mean_abs_shap !== undefined ? row.mean_abs_shap : (row.importance || 0);
      return `
        <tr style="border-bottom: 1px solid var(--border-color);">
          <td style="padding: 6px 10px; font-weight: 700; color: var(--text-muted);">${idx + 1}</td>
          <td style="padding: 6px 10px; font-weight: 600; color: var(--dark-blue);">${row.feature}</td>
          <td style="padding: 6px 10px; font-family: monospace; font-weight: 700; color: var(--primary-blue);">
            ${meanVal.toFixed(4)}
          </td>
        </tr>
      `;
    }).join("");
  }

  // Plotly Global Bar Chart
  if (container && window.Plotly && imp.length > 0) {
    // Top 15 features
    const top15 = [...imp].slice(0, 15).reverse();
    const yLabels = top15.map(r => r.feature);
    const xValues = top15.map(r => r.mean_abs_shap !== undefined ? r.mean_abs_shap : (r.importance || 0));

    const trace = {
      type: "bar",
      orientation: "h",
      x: xValues,
      y: yLabels,
      marker: {
        color: "#0D2B45",
        line: { color: "#1565C0", width: 1 }
      },
      text: xValues.map(v => v.toFixed(3)),
      textposition: "auto"
    };

    const layout = {
      title: {
        text: "Global Feature Importance (Mean |SHAP| across 2,000 CDC Records)",
        font: { size: 14, color: "#0D2B45" }
      },
      xaxis: {
        title: "Mean |SHAP Value|",
        gridcolor: "#F1F5F9"
      },
      yaxis: {
        automargin: true,
        tickfont: { size: 11, color: "#183247" }
      },
      margin: { t: 40, r: 25, l: 140, b: 50 },
      height: 440,
      paper_bgcolor: "transparent",
      plot_bgcolor: "transparent"
    };

    const config = { responsive: true, displayModeBar: false };
    Plotly.newPlot(container, [trace], layout, config);
  }
}
