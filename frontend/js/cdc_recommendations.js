/**
 * DiaPredict-X: CDC Personalized Recommendations Controller
 * File: frontend/js/cdc_recommendations.js
 */

document.addEventListener("DOMContentLoaded", async () => {
  const inputs = DiaPredictApp.getCDCActiveInputs();
  const pred = DiaPredictApp.getCDCActivePrediction();

  const prob = pred ? (pred.probability !== undefined ? pred.probability : pred.probability_pct / 100) : 0.245;

  const loadingOverlay = document.getElementById("cdcRecsLoadingOverlay");
  if (loadingOverlay) loadingOverlay.style.display = "flex";

  try {
    const response = await DiaPredictAPI.getCDCRecommendations(inputs, prob);
    if (response && response.status === "success" && response.recommendations) {
      renderCDCRecommendations(response.recommendations);
    } else {
      throw new Error("Failed to generate CDC recommendations.");
    }
  } catch (error) {
    console.error("CDC recommendations error:", error);
    DiaPredictApp.showToast(`Recommendations error: ${error.message}`, "danger");
  } finally {
    if (loadingOverlay) loadingOverlay.style.display = "none";
  }
});

function renderCDCRecommendations(recsData) {
  // 1. Alert Tier Banner
  const alertContainer = document.getElementById("cdcRecsAlertBanner");
  if (alertContainer) {
    const probPct = (recsData.predicted_probability * 100).toFixed(1);
    const tierColor = recsData.tier_color || "#1565C0";

    alertContainer.innerHTML = `
      <div style="background: white; border-left: 6px solid ${tierColor}; border-radius: var(--radius-md); padding: 22px; box-shadow: var(--shadow-sm); margin-bottom: 24px;">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
          <div>
            <div style="font-size: 0.8rem; text-transform: uppercase; color: var(--text-secondary); font-weight: 700; letter-spacing: 0.05em;">Epidemiological Screening Stratification Tier</div>
            <div style="font-size: 1.35rem; font-weight: 800; color: ${tierColor}; margin-top: 4px;">${recsData.risk_tier}</div>
          </div>
          <div style="background: #F8FAFC; border: 1px solid var(--border-color); border-radius: var(--radius-sm); padding: 6px 14px; text-align: right;">
            <div style="font-size: 0.72rem; color: var(--text-muted); font-weight: 700;">MODEL RISK PROBABILITY</div>
            <div style="font-size: 1.25rem; font-weight: 800; color: ${tierColor};">${probPct}%</div>
          </div>
        </div>
        <p style="color: var(--text-primary); margin-top: 12px; font-size: 0.95rem; line-height: 1.6;">${recsData.summary}</p>
        <div style="margin-top: 10px; font-size: 0.82rem; color: var(--text-secondary);">
          Screening Benchmark: <strong>T* = ${(recsData.threshold_used * 100).toFixed(2)}%</strong> (Population Screening Cutoff)
        </div>
      </div>
    `;
  }

  // 2. Priority Clinical Flags
  const flagsContainer = document.getElementById("cdcPriorityFlagsContainer");
  if (flagsContainer && recsData.priority_flags && recsData.priority_flags.length > 0) {
    flagsContainer.style.display = "block";
    flagsContainer.innerHTML = `
      <div class="card" style="padding: 16px 20px; background: #FFFBEB; border: 1px solid #FDE68A;">
        <div style="font-size: 0.82rem; font-weight: 700; color: #92400E; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;">
          ⚠️ Key Elevated Risk Indicators Detected in Profile:
        </div>
        <div style="display: flex; flex-wrap: wrap; gap: 8px;">
          ${recsData.priority_flags.map(f => `
            <span style="background: white; border: 1px solid #F59E0B; color: #B45309; padding: 4px 10px; border-radius: 6px; font-size: 0.82rem; font-weight: 600;">
              &bull; ${f}
            </span>
          `).join("")}
        </div>
      </div>
    `;
  }

  // 3. Health Domain Guidance Cards
  const cardsContainer = document.getElementById("cdcRecsCardsContainer");
  if (cardsContainer && recsData.recommendations) {
    cardsContainer.innerHTML = recsData.recommendations.map(rec => {
      let badgeStyle = "background-color: #E2E8F0; color: #4A5568;";
      if (rec.priority === "High") {
        badgeStyle = "background-color: #FEE2E2; color: #991B1B;";
      } else if (rec.priority === "Medium" || rec.priority === "Moderate") {
        badgeStyle = "background-color: #FEF3C7; color: #B45309;";
      } else if (rec.priority === "Low" || rec.priority === "Routine") {
        badgeStyle = "background-color: #E0F2FE; color: #0369A1;";
      }

      // Domain icon
      let domainIcon = "heart-pulse";
      if (rec.domain.includes("Weight")) domainIcon = "scale";
      else if (rec.domain.includes("Pressure") || rec.domain.includes("Cardiovascular")) domainIcon = "heart";
      else if (rec.domain.includes("Activity")) domainIcon = "activity";
      else if (rec.domain.includes("Nutrition") || rec.domain.includes("Diet")) domainIcon = "apple";
      else if (rec.domain.includes("Tobacco") || rec.domain.includes("Alcohol")) domainIcon = "alert-circle";
      else if (rec.domain.includes("Clinical") || rec.domain.includes("Screening")) domainIcon = "stethoscope";

      return `
        <div class="card" style="margin-bottom: 20px;">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; flex-wrap: wrap; gap: 8px;">
            <div style="display: flex; align-items: center; gap: 8px;">
              <span style="font-size: 0.82rem; font-weight: 700; color: var(--primary-blue); text-transform: uppercase; letter-spacing: 0.05em;">
                ${rec.domain}
              </span>
            </div>
            <span style="padding: 3px 12px; border-radius: var(--radius-full); font-size: 0.78rem; font-weight: 700; ${badgeStyle}">
              ${rec.priority} Priority
            </span>
          </div>
          <h3 style="color: var(--dark-blue); font-size: 1.18rem; margin-bottom: 10px;">${rec.title}</h3>
          <p style="color: var(--text-primary); font-size: 0.95rem; line-height: 1.7; margin-bottom: 14px; white-space: pre-line;">${rec.guidance}</p>
          <div style="font-size: 0.8rem; color: var(--text-secondary); border-top: 1px dashed var(--border-color); padding-top: 10px; display: flex; align-items: center; gap: 6px;">
            <span>📚 <em>Evidence Reference:</em></span>
            <span style="font-weight: 600; color: var(--dark-blue);">${rec.evidence_source || "ADA / WHO Guidelines"}</span>
          </div>
        </div>
      `;
    }).join("");
  }
}

