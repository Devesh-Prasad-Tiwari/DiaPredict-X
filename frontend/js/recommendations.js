/**
 * DiaPredict-X: Personalized Recommendations View Controller
 * File: frontend/js/recommendations.js
 */

document.addEventListener("DOMContentLoaded", async () => {
  const inputs = DiaPredictApp.getActiveInputs();
  const pred = DiaPredictApp.getActivePrediction();

  const prob = pred ? (pred.probability !== undefined ? pred.probability : pred.probability_pct / 100) : 0.967;
  const label = pred ? pred.prediction_label : "Positive";

  const loadingOverlay = document.getElementById("recsLoadingOverlay");
  if (loadingOverlay) loadingOverlay.style.display = "flex";

  try {
    const response = await DiaPredictAPI.getRecommendations(inputs, prob, label);
    if (response && response.status === "success") {
      renderRecommendations(response.data);
    } else {
      throw new Error("Failed to generate recommendations.");
    }
  } catch (error) {
    DiaPredictApp.showToast(`Recommendations error: ${error.message}`, "danger");
  } finally {
    if (loadingOverlay) loadingOverlay.style.display = "none";
  }
});

function renderRecommendations(recsData) {
  // Alert Tier Banner
  const alertContainer = document.getElementById("recsAlertBanner");
  if (alertContainer) {
    alertContainer.innerHTML = `
      <div style="background: white; border-left: 6px solid ${recsData.alert_color}; border-radius: var(--radius-md); padding: 20px; box-shadow: var(--shadow-sm); margin-bottom: 24px;">
        <div style="font-size: 0.82rem; text-transform: uppercase; color: var(--text-secondary); font-weight: 700;">Educational Stratification Tier</div>
        <div style="font-size: 1.4rem; font-weight: 800; color: ${recsData.alert_color}; margin-top: 4px;">${recsData.alert_tier}</div>
        <div style="font-size: 0.95rem; color: var(--text-primary); margin-top: 6px;">
          Assessment output: <strong>${recsData.prediction_label} (${(recsData.predicted_probability * 100).toFixed(1)}% estimated risk)</strong>. Review evidence-based educational categories below.
        </div>
      </div>
    `;
  }

  // Cards Container
  const cardsContainer = document.getElementById("recsCardsContainer");
  if (cardsContainer && recsData.recommendations) {
    cardsContainer.innerHTML = recsData.recommendations.map(rec => {
      let badgeStyle = "background-color: #E2E8F0; color: #4A5568;";
      if (rec.priority === "High") {
        badgeStyle = "background-color: #FEE2E2; color: #991B1B;";
      } else if (rec.priority === "Moderate") {
        badgeStyle = "background-color: #FEF3C7; color: #B45309;";
      } else if (rec.priority === "Universal") {
        badgeStyle = "background-color: #E0F2FE; color: #0369A1;";
      }

      return `
        <div class="card" style="margin-bottom: 18px;">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
            <span style="font-size: 0.82rem; font-weight: 700; color: var(--primary-blue); text-transform: uppercase; letter-spacing: 0.05em;">
              ${rec.category}
            </span>
            <span style="padding: 2px 10px; border-radius: var(--radius-full); font-size: 0.78rem; font-weight: 700; ${badgeStyle}">
              ${rec.priority} Priority
            </span>
          </div>
          <h3 style="color: var(--dark-blue); font-size: 1.15rem; margin-bottom: 8px;">${rec.title}</h3>
          <p style="color: var(--text-primary); font-size: 0.95rem; line-height: 1.65; margin-bottom: 12px;">${rec.guidance}</p>
          <div style="font-size: 0.8rem; color: var(--text-secondary); border-top: 1px dashed var(--border-color); padding-top: 8px; display: flex; align-items: center; gap: 6px;">
            <span>📚 <em>Evidence Reference:</em></span>
            <span style="font-weight: 600;">${rec.evidence_reference}</span>
          </div>
        </div>
      `;
    }).join("");
  }
}

