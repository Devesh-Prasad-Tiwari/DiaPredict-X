/**
 * DiaPredict-X: Risk Prediction Results View Controller
 * File: frontend/js/results.js
 */

document.addEventListener("DOMContentLoaded", () => {
  const inputs = DiaPredictApp.getActiveInputs();
  const pred = DiaPredictApp.getActivePrediction();

  const emptyState = document.getElementById("resultsEmptyState");
  const mainContent = document.getElementById("resultsMainContent");

  if (!pred) {
    if (emptyState) emptyState.style.display = "block";
    if (mainContent) mainContent.style.display = "none";
    return;
  }

  if (emptyState) emptyState.style.display = "none";
  if (mainContent) mainContent.style.display = "block";

  renderResults(inputs, pred);
});

function renderResults(inputs, pred) {
  const probVal = pred.probability !== undefined ? pred.probability : (pred.probability_pct / 100);
  const probPct = pred.probability_pct !== undefined ? pred.probability_pct : (probVal * 100);
  const predLabel = pred.prediction_label || (probVal >= 0.5 ? "Positive" : "Negative");
  const assessId = pred.assessment_id || DiaPredictApp.getActiveAssessmentId() || "N/A";

  // 1. Render Plotly Gauge
  renderGaugeChart(probPct);

  // 2. Risk Stratification Tier
  let tierTitle, tierColor, badgeCls, tierDesc;
  if (probPct >= 70) {
    tierTitle = "High Risk Classification";
    tierColor = "#DC2626";
    badgeCls = "risk-badge-high";
    tierDesc = "The model identifies a high concentration of hallmark glycemic indicators. A comprehensive physician evaluation and confirmatory blood glucose testing are strongly advised.";
  } else if (probPct >= 40) {
    tierTitle = "Moderate / Borderline Risk";
    tierColor = "#F59E0B";
    badgeCls = "risk-badge-mod";
    tierDesc = "The model detects secondary or borderline risk factors. Preventive lifestyle interventions and periodic clinical screening are indicated.";
  } else {
    tierTitle = "Low Risk Screening Profile";
    tierColor = "#16A34A";
    badgeCls = "risk-badge-low";
    tierDesc = "The model detects minimal hallmark indicators of diabetes. Continue routine wellness checkups and healthy lifestyle habits.";
  }

  const stratContainer = document.getElementById("stratificationDetails");
  if (stratContainer) {
    stratContainer.innerHTML = `
      <div style="background: white; border-left: 6px solid ${tierColor}; border-radius: var(--radius-md); padding: 20px; box-shadow: var(--shadow-sm); margin-bottom: 20px;">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
          <span style="font-size: 1.35rem; font-weight: 800; color: ${tierColor};">${tierTitle}</span>
          <span class="risk-badge ${badgeCls}">${predLabel} (Cutoff 50%)</span>
        </div>
        <p style="color: var(--text-primary); margin-top: 10px; font-size: 0.95rem; line-height: 1.6;">${tierDesc}</p>
        <div style="margin-top: 12px; font-size: 0.82rem; color: var(--text-secondary); display: flex; align-items: center; gap: 6px;">
          <span>Assessment Reference ID:</span>
          <code style="background: #F1F5F9; padding: 2px 6px; border-radius: 4px; font-weight: 700; color: var(--dark-blue);">${assessId}</code>
        </div>
      </div>
    `;
  }

  // 3. Render Questionnaire Summary Grid
  const summaryGrid = document.getElementById("responsesSummaryGrid");
  if (summaryGrid && inputs) {
    summaryGrid.innerHTML = Object.entries(inputs).map(([k, v]) => {
      const isPositive = v === "Yes" || (k === "Gender" && v === "Female");
      const badgeStyle = isPositive
        ? "background-color: #E0F2FE; color: #0284C7; font-weight: 700;"
        : "background-color: #F1F5F9; color: var(--text-secondary);";
      
      return `
        <div style="background: white; border: 1px solid var(--border-color); border-radius: var(--radius-sm); padding: 10px 14px; display: flex; justify-content: space-between; align-items: center;">
          <span style="font-size: 0.88rem; font-weight: 600; color: var(--text-primary); text-transform: capitalize;">${k}</span>
          <span style="padding: 2px 8px; border-radius: var(--radius-full); font-size: 0.8rem; ${badgeStyle}">${v}</span>
        </div>
      `;
    }).join("");
  }
}

function renderGaugeChart(probPct) {
  const container = document.getElementById("gaugeChartContainer");
  if (!container || !window.Plotly) return;

  const data = [
    {
      type: "indicator",
      mode: "gauge+number",
      value: probPct,
      number: {
        suffix: "%",
        font: { size: 38, color: "#0D2B45", family: "inherit" }
      },
      title: {
        text: "Estimated Positive Diabetes Risk Probability",
        font: { size: 14, color: "#64748B" }
      },
      gauge: {
        axis: { range: [0, 100], tickwidth: 1, tickcolor: "#0D2B45", tickfont: { size: 11 } },
        bar: { color: "#1565C0", thickness: 0.24 },
        bgcolor: "white",
        borderwidth: 1,
        bordercolor: "#DCE6EF",
        steps: [
          { range: [0, 40], color: "#DCFCE7" },
          { range: [40, 70], color: "#FEF3C7" },
          { range: [70, 100], color: "#FEE2E2" }
        ],
        threshold: {
          line: { color: "#DC2626", width: 4 },
          thickness: 0.75,
          value: 50
        }
      }
    }
  ];

  const layout = {
    height: 270,
    margin: { t: 40, r: 25, l: 25, b: 20 },
    paper_bgcolor: "transparent",
    font: { family: "inherit" }
  };

  const config = { responsive: true, displayModeBar: false };

  Plotly.newPlot(container, data, layout, config);
}

