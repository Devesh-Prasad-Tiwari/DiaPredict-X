/**
 * DiaPredict-X: Risk Assessment Form Controller
 * File: frontend/js/assessment.js
 */

document.addEventListener("DOMContentLoaded", async () => {
  const form = document.getElementById("riskAssessmentForm");
  const presetsSelect = document.getElementById("presetSelector");
  const resetBtn = document.getElementById("btnResetForm");
  const loadingOverlay = document.getElementById("formLoadingOverlay");

  // Load presets into dropdown
  try {
    const presetsRes = await DiaPredictAPI.getPresets();
    if (presetsRes && presetsRes.data && presetsSelect) {
      presetsSelect.innerHTML = `<option value="">-- Choose a Clinical Test Scenario --</option>` +
        presetsRes.data.map(p => `<option value="${p.id}">${p.label}</option>`).join("");
      
      presetsSelect.addEventListener("change", (e) => {
        const selectedId = e.target.value;
        if (!selectedId) return;
        const preset = presetsRes.data.find(p => p.id === selectedId);
        if (preset) {
          fillForm(preset.data);
          DiaPredictApp.showToast(`Loaded: ${preset.label}`, "info");
        }
      });
    }
  } catch (err) {
    console.warn("Could not load presets:", err);
  }

  // Initialize form with active inputs or default
  const initialData = DiaPredictApp.getActiveInputs();
  fillForm(initialData);

  // Setup segmented control buttons (Yes/No toggles)
  setupSegmentedControls();

  // Reset button handler
  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      DiaPredictApp.clearActiveAssessment();
      fillForm(DEFAULT_CLINICAL_CASE);
      DiaPredictApp.showToast("Form reset to default baseline values.", "info");
    });
  }

  // Form submission handler
  if (form) {
    form.addEventListener("submit", async (e) => {
      e.preventDefault();

      const patientData = extractFormData();
      
      // Validation
      if (!patientData.Age || patientData.Age < 1 || patientData.Age > 120) {
        DiaPredictApp.showToast("Please enter a valid age between 1 and 120 years.", "warning");
        document.getElementById("inputAge").focus();
        return;
      }

      // Show spinner
      if (loadingOverlay) loadingOverlay.style.display = "flex";

      try {
        const response = await DiaPredictAPI.predictAssessment(patientData);
        if (response && response.status === "success") {
          const resData = response.data;
          DiaPredictApp.setActiveAssessment(patientData, resData, resData.assessment_id);
          DiaPredictApp.showToast(`Evaluation complete! ID: ${resData.assessment_id}`, "success");

          // Navigate to results page
          setTimeout(() => {
            const isPagesDir = window.location.pathname.includes("/pages/");
            window.location.href = isPagesDir ? "results.html" : "/results";
          }, 400);
        } else {
          throw new Error("Invalid response received from prediction server.");
        }
      } catch (error) {
        DiaPredictApp.showToast(`Assessment failed: ${error.message}`, "danger");
      } finally {
        if (loadingOverlay) loadingOverlay.style.display = "none";
      }
    });
  }

  function setupSegmentedControls() {
    const controls = document.querySelectorAll(".segmented-control");
    controls.forEach(ctrl => {
      const fieldName = ctrl.getAttribute("data-field");
      const hiddenInput = document.getElementById(`input_${fieldName.replace(/\s+/g, '_')}`);
      const btnNo = ctrl.querySelector(".segment-btn.no");
      const btnYes = ctrl.querySelector(".segment-btn.yes");

      if (btnNo && btnYes && hiddenInput) {
        btnNo.addEventListener("click", () => {
          btnNo.classList.add("active");
          btnYes.classList.remove("active");
          hiddenInput.value = "No";
        });

        btnYes.addEventListener("click", () => {
          btnYes.classList.add("active");
          btnNo.classList.remove("active");
          hiddenInput.value = "Yes";
        });
      }
    });
  }

  function fillForm(data) {
    if (!data) return;

    // Age
    const ageInput = document.getElementById("inputAge");
    if (ageInput && data["Age"]) ageInput.value = data["Age"];

    // Gender
    const genderSelect = document.getElementById("inputGender");
    if (genderSelect && data["Gender"]) genderSelect.value = data["Gender"];

    // Symptoms
    const symptoms = [
      "Polyuria", "Polydipsia", "sudden weight loss", "weakness", "Polyphagia",
      "Genital thrush", "visual blurring", "Itching", "Irritability", "delayed healing",
      "partial paresis", "muscle stiffness", "Alopecia", "Obesity"
    ];

    symptoms.forEach(sym => {
      const sanitizedId = sym.replace(/\s+/g, '_');
      const hiddenInput = document.getElementById(`input_${sanitizedId}`);
      const ctrl = document.querySelector(`.segmented-control[data-field="${sym}"]`);
      
      const val = data[sym] ? String(data[sym]).capitalize() : "No";

      if (hiddenInput) hiddenInput.value = val;
      if (ctrl) {
        const btnNo = ctrl.querySelector(".segment-btn.no");
        const btnYes = ctrl.querySelector(".segment-btn.yes");
        if (val === "Yes") {
          btnYes?.classList.add("active");
          btnNo?.classList.remove("active");
        } else {
          btnNo?.classList.add("active");
          btnYes?.classList.remove("active");
        }
      }
    });
  }

  function extractFormData() {
    const ageInput = document.getElementById("inputAge");
    const genderSelect = document.getElementById("inputGender");

    const data = {
      "Age": parseInt(ageInput ? ageInput.value : 45, 10),
      "Gender": genderSelect ? genderSelect.value : "Male"
    };

    const symptoms = [
      "Polyuria", "Polydipsia", "sudden weight loss", "weakness", "Polyphagia",
      "Genital thrush", "visual blurring", "Itching", "Irritability", "delayed healing",
      "partial paresis", "muscle stiffness", "Alopecia", "Obesity"
    ];

    symptoms.forEach(sym => {
      const sanitizedId = sym.replace(/\s+/g, '_');
      const hiddenInput = document.getElementById(`input_${sanitizedId}`);
      data[sym] = hiddenInput ? hiddenInput.value : "No";
    });

    return data;
  }
});

String.prototype.capitalize = function() {
  return this.charAt(0).toUpperCase() + this.slice(1).toLowerCase();
};

