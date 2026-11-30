/**
 * DiaPredict-X: CDC Lifestyle Assessment Results View Controller
 * File: frontend/js/cdc_results.js
 */

document.addEventListener("DOMContentLoaded", () => {
  const inputs = DiaPredictApp.getCDCActiveInputs();
  const pred = DiaPredictApp.getCDCActivePrediction();

  const emptyState = document.getElementById("cdcResultsEmptyState");
  const mainContent = document.getElementById("cdcResultsMainContent");

  if (!pred) {
    if (emptyState) emptyState.style.display = "block";
    if (mainContent) mainContent.style.display = "none";
    return;
  }

  if (emptyState) emptyState.style.display = "none";
  if (mainContent) mainContent.style.display = "block";

  renderCDCResults(inputs, pred);
});

function renderCDCResults(inputs, pred) {
  const probVal = pred.probability !== undefined ? pred.probability : (pred.probability_pct / 100);
  const probPct = pred.probability_pct !== undefined ? pred.probability_pct : (probVal * 100);
  const assessId = pred.assessment_id || DiaPredictApp.getCDCActiveAssessmentId() || "N/A";
  const screeningThreshold = pred.screening_threshold || 0.1450;
  const screeningThresholdPct = pred.screening_threshold_pct || 14.50;

  // 1. Render Plotly Dual-Threshold Gauge
  renderCDCGaugeChart(probPct, screeningThresholdPct);

  // 2. Risk Stratification Tier
  let tierTitle, tierColor, badgeCls, tierDesc;
  if (probPct >= 50.0) {
    tierTitle = "High Clinical Screening Priority";
    tierColor = "#DC2626";
    badgeCls = "risk-badge-high";
    tierDesc = "Model-estimated risk is substantially elevated. A comprehensive in-person medical evaluation including laboratory blood glucose testing (HbA1c or Fasting Plasma Glucose) is strongly advised.";
  } else if (probPct >= screeningThresholdPct) {
    tierTitle = "Moderate Screening Awareness Tier";
    tierColor = "#F59E0B";
    badgeCls = "risk-badge-mod";
    tierDesc = `Model-estimated probability (${probPct.toFixed(1)}%) meets or exceeds the optimal CDC population screening cutoff (14.50%). Discussing metabolic risk factors with a physician is recommended.`;
  } else {
    tierTitle = "Low Risk Screening Profile";
    tierColor = "#16A34A";
    badgeCls = "risk-badge-low";
    tierDesc = "Model-estimated risk is below the optimal population screening cutoff (14.50%). Continue proactive wellness habits and routine periodic check-ups.";
  }

  const stratContainer = document.getElementById("cdcStratificationDetails");
  if (stratContainer) {
    stratContainer.innerHTML = `
      <div style="background: white; border-left: 6px solid ${tierColor}; border-radius: var(--radius-md); padding: 20px; box-shadow: var(--shadow-sm); margin-bottom: 20px;">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
          <span style="font-size: 1.35rem; font-weight: 800; color: ${tierColor};">${tierTitle}</span>
          <span class="risk-badge ${badgeCls}">Screening: ${probPct >= screeningThresholdPct ? "Positive (Alert)" : "Negative"}</span>
        </div>
        <p style="color: var(--text-primary); margin-top: 10px; font-size: 0.95rem; line-height: 1.6;">${tierDesc}</p>
        <div style="margin-top: 12px; font-size: 0.82rem; color: var(--text-secondary); display: flex; align-items: center; gap: 6px;">
          <span>Assessment Reference ID:</span>
          <code style="background: #F1F5F9; padding: 2px 6px; border-radius: 4px; font-weight: 700; color: var(--dark-blue);">${assessId}</code>
        </div>
      </div>
    `;
  }

  // 3. Dual Threshold Badges
  const scrBadge = document.getElementById("cdcScreeningStatusBadge");
  if (scrBadge) {
    if (probPct >= screeningThresholdPct) {
      scrBadge.innerHTML = `<span class="risk-badge risk-badge-high" style="display:inline-block; margin-top:4px;">&uarr; POSITIVE (Prediabetes/Diabetes &ge; 14.5%)</span>`;
    } else {
      scrBadge.innerHTML = `<span class="risk-badge risk-badge-low" style="display:inline-block; margin-top:4px;">&check; NEGATIVE (No Diabetes &lt; 14.5%)</span>`;
    }
  }

  const diagBadge = document.getElementById("cdcDiagnosticStatusBadge");
  if (diagBadge) {
    if (probPct >= 50.0) {
      diagBadge.innerHTML = `<span class="risk-badge risk-badge-high" style="display:inline-block; margin-top:4px;">&uarr; POSITIVE (Default Threshold &ge; 50.0%)</span>`;
    } else {
      diagBadge.innerHTML = `<span class="risk-badge" style="background:#F1F5F9; color:var(--text-secondary); display:inline-block; margin-top:4px;">&check; NEGATIVE (Default Threshold &lt; 50.0%)</span>`;
    }
  }

  // 4. Primary Risk Drivers from Local SHAP
  const driversContainer = document.getElementById("cdcTopDriversContainer");
  if (driversContainer) {
    const shapData = pred.shap_explanation;
    if (shapData && shapData.feature_contributions && Array.isArray(shapData.feature_contributions)) {
      // Sort by absolute attribution magnitude
      const sorted = [...shapData.feature_contributions].sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value));
      const top4 = sorted.slice(0, 4);

      driversContainer.innerHTML = top4.map(item => {
        const isRiskIncreasing = item.direction === "increases_risk" || item.shap_value > 0;
        const color = isRiskIncreasing ? "#DC2626" : "#16A34A";
        const sign = item.shap_value > 0 ? "+" : "";
        const arrow = isRiskIncreasing ? "&uarr; Increases Risk" : "&darr; Lowers Risk";
        const bg = isRiskIncreasing ? "#FEF2F2" : "#F0FDF4";

        return `
          <div style="background: ${bg}; border: 1px solid ${color}33; border-radius: var(--radius-sm); padding: 12px 14px;">
            <div style="font-weight: 700; color: var(--dark-blue); font-size: 0.9rem; margin-bottom: 4px;">${item.feature}</div>
            <div style="font-size: 0.8rem; color: var(--text-secondary); margin-bottom: 6px;">Patient Value: <strong>${item.value !== undefined ? item.value : item.feature_value}</strong></div>
            <div style="display: flex; justify-content: space-between; align-items: center;">
              <span style="font-size: 0.78rem; font-weight: 700; color: ${color};">${arrow}</span>
              <span style="font-family: monospace; font-size: 0.85rem; font-weight: 700; color: ${color};">${sign}${item.shap_value.toFixed(3)}</span>
            </div>
          </div>
        `;
      }).join("");
    } else {
      driversContainer.innerHTML = `<p style="grid-column: 1/-1; color: var(--text-muted); font-size: 0.85rem;">SHAP attributions available in Explainable AI module.</p>`;
    }
  }

  // 5. Review Submitted CDC Survey Responses
  const responsesGrid = document.getElementById("cdcResponsesGrid");
  if (responsesGrid && inputs) {
    const ageLabels = {
      1: "18–24", 2: "25–29", 3: "30–34", 4: "35–39", 5: "40–44",
      6: "45–49", 7: "50–54", 8: "55–59", 9: "60–64", 10: "65–69",
      11: "70–74", 12: "75–79", 13: "80+"
    };
    const genHlthLabels = {
      1: "1: Excellent", 2: "2: Very Good", 3: "3: Good", 4: "4: Fair", 5: "5: Poor"
    };
    const eduLabels = {
      1: "Never/Kindergarten", 2: "Grades 1-8", 3: "Grades 9-11", 4: "High School/GED",
      5: "Some College/Tech", 6: "College Grad"
    };
    const incomeLabels = {
      1: "<$10k", 2: "$10-15k", 3: "$15-20k", 4: "$20-25k", 5: "$25-35k",
      6: "$35-50k", 7: "$50-75k", 8: ">= $75k"
    };

    responsesGrid.innerHTML = Object.entries(inputs).map(([k, v]) => {
      let displayVal = String(v);
      let isRiskFactor = false;

      if (k === "HighBP" || k === "HighChol" || k === "Stroke" || k === "HeartDiseaseorAttack" || k === "DiffWalk") {
        displayVal = v === 1 ? "Yes (Diagnosed)" : "No";
        isRiskFactor = v === 1;
      } else if (k === "Smoker" || k === "HvyAlcoholConsump" || k === "NoDocbcCost") {
        displayVal = v === 1 ? "Yes" : "No";
        isRiskFactor = v === 1;
      } else if (k === "PhysActivity" || k === "Fruits" || k === "Veggies" || k === "AnyHealthcare" || k === "CholCheck") {
        displayVal = v === 1 ? "Yes" : "No";
        isRiskFactor = v === 0; // Lack of exercise/fruits/coverage is the risk factor
      } else if (k === "Sex") {
        displayVal = v === 1 ? "Male" : "Female";
      } else if (k === "BMI") {
        displayVal = `${v} kg/m²`;
        isRiskFactor = v >= 30;
      } else if (k === "GenHlth") {
        displayVal = genHlthLabels[v] || String(v);
        isRiskFactor = v >= 4;
      } else if (k === "Age") {
        displayVal = `Bracket ${v} (${ageLabels[v] || v})`;
      } else if (k === "Education") {
        displayVal = eduLabels[v] || String(v);
      } else if (k === "Income") {
        displayVal = incomeLabels[v] || String(v);
      } else if (k === "PhysHlth" || k === "MentHlth") {
        displayVal = `${v} days/mo`;
        isRiskFactor = v >= 14;
      }

      const badgeStyle = isRiskFactor
        ? "background-color: #FEE2E2; color: #DC2626; font-weight: 700;"
        : "background-color: #F1F5F9; color: var(--text-secondary);";

      return `
        <div style="background: white; border: 1px solid var(--border-color); border-radius: var(--radius-sm); padding: 8px 12px; display: flex; justify-content: space-between; align-items: center;">
          <span style="font-size: 0.85rem; font-weight: 600; color: var(--text-primary);">${k}</span>
          <span style="padding: 2px 8px; border-radius: var(--radius-full); font-size: 0.78rem; ${badgeStyle}">${displayVal}</span>
        </div>
      `;
    }).join("");
  }
}

function renderCDCGaugeChart(probPct, thresholdPct) {
  const container = document.getElementById("cdcGaugeChartContainer");
  if (!container || !window.Plotly) return;

  // Single canonical percentage in range [0, 100]
  let normalizedPct = 0;
  if (typeof probPct === "number" && !isNaN(probPct)) {
    if (probPct > 0 && probPct <= 1.0) {
      normalizedPct = probPct * 100.0;
    } else {
      normalizedPct = probPct;
    }
  }
  normalizedPct = Math.max(0, Math.min(100, Math.round(normalizedPct * 100) / 100));

  const safeThreshold = typeof thresholdPct === "number" && !isNaN(thresholdPct) ? thresholdPct : 14.50;

  const data = [
    {
      type: "indicator",
      mode: "gauge+number",
      value: normalizedPct,
      number: {
        suffix: "%",
        font: { size: 38, color: "#0D2B45", family: "inherit" }
      },
      title: {
        text: "CDC Model Risk Probability",
        font: { size: 14, color: "#64748B" }
      },
      gauge: {
        axis: { range: [0, 100], tickwidth: 1, tickcolor: "#0D2B45", tickfont: { size: 11 } },
        bar: { color: "#0D2B45", thickness: 0.24 },
        bgcolor: "white",
        borderwidth: 1,
        bordercolor: "#DCE6EF",
        steps: [
          { range: [0, safeThreshold], color: "#DCFCE7" },
          { range: [safeThreshold, 50], color: "#FEF3C7" },
          { range: [50, 100], color: "#FEE2E2" }
        ],
        threshold: {
          line: { color: "#1565C0", width: 4 },
          thickness: 0.85,
          value: safeThreshold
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
