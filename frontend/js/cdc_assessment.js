/**
 * DiaPredict-X: CDC Lifestyle Assessment Form Controller
 * File: frontend/js/cdc_assessment.js
 */

document.addEventListener("DOMContentLoaded", async () => {
  const form = document.getElementById("cdcAssessmentForm");
  const presetsSelect = document.getElementById("cdcPresetSelector");
  const resetBtn = document.getElementById("btnResetCDCForm");
  const loadingOverlay = document.getElementById("formLoadingOverlay");
  const bmiInput = document.getElementById("input_BMI");
  const bmiBadge = document.getElementById("bmiCategoryBadge");

  // Sync sliders and number inputs
  setupSliders();

  // Setup segmented button controls (0 vs 1 toggles)
  setupSegmentedControls();

  // Dynamic BMI category badge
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

  // Load Presets from API
  try {
    const presetsRes = await DiaPredictAPI.getCDCPresets();
    if (presetsRes && presetsRes.data && presetsSelect) {
      presetsSelect.innerHTML = `<option value="">-- Select a CDC Survey Test Profile --</option>` +
        presetsRes.data.map(p => `<option value="${p.id}">${p.label}</option>`).join("");

      presetsSelect.addEventListener("change", (e) => {
        const selectedId = e.target.value;
        if (!selectedId) return;
        const preset = presetsRes.data.find(p => p.id === selectedId);
        if (preset) {
          fillCDCForm(preset.data);
          DiaPredictApp.showToast(`Loaded profile: ${preset.label}`, "info");
        }
      });
    }
  } catch (err) {
    console.warn("Could not load CDC presets:", err);
  }

  // Fill form with active inputs or default
  const initialData = DiaPredictApp.getCDCActiveInputs();
  fillCDCForm(initialData);

  // Reset Button
  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      DiaPredictApp.clearCDCActiveAssessment();
      fillCDCForm(DEFAULT_CDC_CASE);
      DiaPredictApp.showToast("CDC form reset to standard baseline profile.", "info");
    });
  }

  // Form Submission
  if (form) {
    form.addEventListener("submit", async (e) => {
      e.preventDefault();

      const patientData = extractCDCFormData();

      // Rigorous Client-Side Validation with descriptive alerts
      if (isNaN(patientData.BMI) || patientData.BMI < 12.0 || patientData.BMI > 98.0) {
        DiaPredictApp.showToast("Please enter a valid BMI between 12.0 and 98.0 kg/m².", "warning");
        if (bmiInput) bmiInput.focus();
        return;
      }

      if (isNaN(patientData.PhysHlth) || patientData.PhysHlth < 0 || patientData.PhysHlth > 30) {
        DiaPredictApp.showToast("Physical health days must be between 0 and 30.", "warning");
        const el = document.getElementById("input_PhysHlth");
        if (el) el.focus();
        return;
      }

      if (isNaN(patientData.MentHlth) || patientData.MentHlth < 0 || patientData.MentHlth > 30) {
        DiaPredictApp.showToast("Mental health days must be between 0 and 30.", "warning");
        const el = document.getElementById("input_MentHlth");
        if (el) el.focus();
        return;
      }

      if (isNaN(patientData.GenHlth) || patientData.GenHlth < 1 || patientData.GenHlth > 5) {
        DiaPredictApp.showToast("Please select a General Health rating between 1 and 5.", "warning");
        return;
      }

      if (isNaN(patientData.Age) || patientData.Age < 1 || patientData.Age > 13) {
        DiaPredictApp.showToast("Please select a valid Age category bracket (1 to 13).", "warning");
        return;
      }

      if (isNaN(patientData.Education) || patientData.Education < 1 || patientData.Education > 6) {
        DiaPredictApp.showToast("Please select a valid Education level (1 to 6).", "warning");
        return;
      }

      if (isNaN(patientData.Income) || patientData.Income < 1 || patientData.Income > 8) {
        DiaPredictApp.showToast("Please select a valid Income bracket (1 to 8).", "warning");
        return;
      }

      if (loadingOverlay) loadingOverlay.style.display = "flex";

      try {
        const response = await DiaPredictAPI.predictCDCAssessment(patientData);
        if (response && response.status === "success") {
          const resData = response.data;
          DiaPredictApp.setCDCActiveAssessment(patientData, resData, resData.assessment_id);
          DiaPredictApp.showToast(`CDC evaluation complete! ID: ${resData.assessment_id}`, "success");

          setTimeout(() => {
            window.location.href = "/cdc/results";
          }, 350);
        } else {
          throw new Error("Invalid response received from CDC assessment server.");
        }
      } catch (error) {
        const errorText = error && error.message ? error.message : "An unexpected error occurred during CDC assessment.";
        DiaPredictApp.showToast(`CDC assessment failed: ${errorText}`, "danger");
      } finally {
        if (loadingOverlay) loadingOverlay.style.display = "none";
      }
    });
  }

  function setupSliders() {
    const pairs = [
      { slider: "slider_PhysHlth", input: "input_PhysHlth" },
      { slider: "slider_MentHlth", input: "input_MentHlth" }
    ];

    pairs.forEach(({ slider, input }) => {
      const s = document.getElementById(slider);
      const i = document.getElementById(input);
      if (s && i) {
        s.addEventListener("input", () => { i.value = s.value; });
        i.addEventListener("input", () => {
          let v = parseInt(i.value, 10);
          if (isNaN(v)) v = 0;
          if (v < 0) v = 0;
          if (v > 30) v = 30;
          s.value = v;
        });
      }
    });
  }

  function setupSegmentedControls() {
    const controls = document.querySelectorAll(".segmented-control");
    controls.forEach(ctrl => {
      const fieldName = ctrl.getAttribute("data-field");
      const hiddenInput = document.getElementById(`input_${fieldName}`);
      const btnNo = ctrl.querySelector(".segment-btn.no");
      const btnYes = ctrl.querySelector(".segment-btn.yes");

      if (btnNo && btnYes && hiddenInput) {
        btnNo.addEventListener("click", () => {
          btnNo.classList.add("active");
          btnYes.classList.remove("active");
          hiddenInput.value = btnNo.getAttribute("data-val") || "0";
        });

        btnYes.addEventListener("click", () => {
          btnYes.classList.add("active");
          btnNo.classList.remove("active");
          hiddenInput.value = btnYes.getAttribute("data-val") || "1";
        });
      }
    });
  }

  function fillCDCForm(data) {
    if (!data) return;

    // BMI
    if (bmiInput && data["BMI"] !== undefined) {
      bmiInput.value = data["BMI"];
      bmiInput.dispatchEvent(new Event("input"));
    }

    // Select dropdowns
    const selects = ["GenHlth", "Age", "Education", "Income"];
    selects.forEach(field => {
      const el = document.getElementById(`input_${field}`);
      if (el && data[field] !== undefined) {
        el.value = String(data[field]);
      }
    });

    // Sliders & numeric inputs
    const numFields = ["PhysHlth", "MentHlth"];
    numFields.forEach(field => {
      const inputEl = document.getElementById(`input_${field}`);
      const sliderEl = document.getElementById(`slider_${field}`);
      const val = data[field] !== undefined ? data[field] : 0;
      if (inputEl) inputEl.value = val;
      if (sliderEl) sliderEl.value = val;
    });

    // Binary segmented fields
    const binaryFields = [
      "HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack",
      "DiffWalk", "Smoker", "PhysActivity", "Fruits", "Veggies",
      "HvyAlcoholConsump", "Sex", "AnyHealthcare", "NoDocbcCost"
    ];

    binaryFields.forEach(field => {
      const hiddenInput = document.getElementById(`input_${field}`);
      const ctrl = document.querySelector(`.segmented-control[data-field="${field}"]`);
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
      }
    });
  }

  function extractCDCFormData() {
    const data = {};

    // 1. BMI: continuous float [12.0 - 98.0]
    const rawBmiStr = bmiInput && bmiInput.value !== undefined ? String(bmiInput.value).trim() : "";
    data["BMI"] = rawBmiStr === "" ? NaN : parseFloat(rawBmiStr);

    // 2. Selects: discrete ordinal integers
    const selects = ["GenHlth", "Age", "Education", "Income"];
    selects.forEach(field => {
      const el = document.getElementById(`input_${field}`);
      const valStr = el && el.value !== undefined ? String(el.value).trim() : "";
      data[field] = valStr === "" ? NaN : parseInt(valStr, 10);
    });

    // 3. Numerics: physical & mental health days [0 - 30]
    const numFields = ["PhysHlth", "MentHlth"];
    numFields.forEach(field => {
      const el = document.getElementById(`input_${field}`);
      const valStr = el && el.value !== undefined ? String(el.value).trim() : "";
      data[field] = valStr === "" ? NaN : parseInt(valStr, 10);
    });

    // 4. Binary fields: strictly 0 or 1
    const binaryFields = [
      "HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack",
      "DiffWalk", "Smoker", "PhysActivity", "Fruits", "Veggies",
      "HvyAlcoholConsump", "Sex", "AnyHealthcare", "NoDocbcCost"
    ];

    binaryFields.forEach(field => {
      const hiddenInput = document.getElementById(`input_${field}`);
      const valStr = hiddenInput && hiddenInput.value !== undefined ? String(hiddenInput.value).trim() : "0";
      const parsed = parseInt(valStr, 10);
      data[field] = parsed === 1 ? 1 : 0;
    });

    return data;
  }
});

