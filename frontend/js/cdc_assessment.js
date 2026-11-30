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

  // Initialize Interactive BMI Calculator Modal
  setupBMICalculatorModal(bmiInput);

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

  // --- Interactive BMI Calculator Modal Controller ---
  function setupBMICalculatorModal(targetBmiInput) {
    if (!targetBmiInput) {
      targetBmiInput = document.getElementById("input_BMI");
    }

    const modal = document.getElementById("bmiCalcModal");
    const openBtn = document.getElementById("btnOpenBMICalc");
    const closeBtn = document.getElementById("btnCloseBMICalc");
    const cancelBtn = document.getElementById("btnCancelBMICalc");
    const calcBtn = document.getElementById("btnCalculateBMI");
    const applyBtn = document.getElementById("btnApplyBMI");

    const unitToggle = document.getElementById("bmiUnitToggle");
    const heightCmGroup = document.getElementById("bmiHeightCmGroup");
    const heightFtGroup = document.getElementById("bmiHeightFtGroup");

    const heightCmInput = document.getElementById("bmiHeightCm");
    const heightFtInput = document.getElementById("bmiHeightFt");
    const heightInInput = document.getElementById("bmiHeightIn");
    const weightKgInput = document.getElementById("bmiWeightKg");

    const errorBox = document.getElementById("bmiCalcError");
    const resultBox = document.getElementById("bmiResultBox");
    const valueDisplay = document.getElementById("bmiValueDisplay");
    const categoryBadge = document.getElementById("bmiModalCategoryBadge");

    if (!modal) return;

    let currentUnit = "cm";
    let latestCalculatedBMI = null;
    let latestCategoryText = "";

    function openModal() {
      modal.style.setProperty("display", "flex", "important");
      modal.classList.add("active");
      if (errorBox) {
        errorBox.style.display = "none";
        errorBox.textContent = "";
      }
      setTimeout(() => {
        if (currentUnit === "cm" && heightCmInput) {
          heightCmInput.focus();
        } else if (heightFtInput) {
          heightFtInput.focus();
        }
      }, 50);
    }

    function closeModal() {
      modal.style.setProperty("display", "none", "important");
      modal.classList.remove("active");
      if (errorBox) {
        errorBox.style.display = "none";
        errorBox.textContent = "";
      }
    }

    // Expose globally for inline onclick handler fallback
    window.openBMICalculator = openModal;
    window.closeBMICalculator = closeModal;

    // Direct click listener
    if (openBtn) {
      openBtn.addEventListener("click", (e) => {
        e.preventDefault();
        openModal();
      });
    }

    // Delegated click listener on document for maximum resilience
    document.addEventListener("click", (e) => {
      const btn = e.target.closest && e.target.closest("#btnOpenBMICalc");
      if (btn) {
        e.preventDefault();
        openModal();
      }
    });

    if (closeBtn) closeBtn.addEventListener("click", closeModal);
    if (cancelBtn) cancelBtn.addEventListener("click", closeModal);

    // Backdrop click to close
    modal.addEventListener("click", (e) => {
      if (e.target === modal) {
        closeModal();
      }
    });

    // Escape key to close
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && modal.classList.contains("active")) {
        closeModal();
      }
    });

    // Unit toggle handler
    if (unitToggle) {
      const unitBtns = unitToggle.querySelectorAll(".segment-btn");
      unitBtns.forEach(btn => {
        btn.addEventListener("click", () => {
          const unit = btn.getAttribute("data-unit");
          if (unit === currentUnit) return;
          currentUnit = unit;
          unitBtns.forEach(b => b.classList.toggle("active", b === btn));

          if (currentUnit === "cm") {
            if (heightCmGroup) heightCmGroup.style.display = "block";
            if (heightFtGroup) heightFtGroup.style.display = "none";
            if (heightCmInput) heightCmInput.focus();
          } else {
            if (heightCmGroup) heightCmGroup.style.display = "none";
            if (heightFtGroup) heightFtGroup.style.display = "block";
            if (heightFtInput) heightFtInput.focus();
          }

          if (errorBox) errorBox.style.display = "none";
          if (resultBox) resultBox.style.display = "none";
          if (applyBtn) applyBtn.style.display = "none";
          latestCalculatedBMI = null;
        });
      });
    }

    function performCalculation() {
      if (errorBox) {
        errorBox.style.display = "none";
        errorBox.textContent = "";
      }

      let heightCm = 0;

      if (currentUnit === "cm") {
        const rawH = heightCmInput ? heightCmInput.value.trim() : "";
        if (rawH === "") {
          showError("Please enter your height in centimetres.");
          if (heightCmInput) heightCmInput.focus();
          return;
        }
        heightCm = parseFloat(rawH);
        if (isNaN(heightCm) || heightCm <= 0) {
          showError("Height must be a positive number greater than zero.");
          if (heightCmInput) heightCmInput.focus();
          return;
        }
        if (heightCm < 50 || heightCm > 260) {
          showError("Please enter a realistic height between 50 cm and 260 cm.");
          if (heightCmInput) heightCmInput.focus();
          return;
        }
      } else {
        const rawFt = heightFtInput ? heightFtInput.value.trim() : "";
        const rawIn = heightInInput ? (heightInInput.value.trim() || "0") : "0";
        if (rawFt === "") {
          showError("Please enter height in feet.");
          if (heightFtInput) heightFtInput.focus();
          return;
        }
        const ft = parseFloat(rawFt);
        const inch = parseFloat(rawIn);
        if (isNaN(ft) || ft < 1 || ft > 8) {
          showError("Please enter a realistic height between 1 ft and 8 ft.");
          if (heightFtInput) heightFtInput.focus();
          return;
        }
        if (isNaN(inch) || inch < 0 || inch >= 12) {
          showError("Inches must be between 0 and 11.9.");
          if (heightInInput) heightInInput.focus();
          return;
        }
        const totalInches = ft * 12 + inch;
        heightCm = totalInches * 2.54;
      }

      // Weight validation
      const rawW = weightKgInput ? weightKgInput.value.trim() : "";
      if (rawW === "") {
        showError("Please enter your weight in kilograms.");
        if (weightKgInput) weightKgInput.focus();
        return;
      }
      const weightKg = parseFloat(rawW);
      if (isNaN(weightKg) || weightKg <= 0) {
        showError("Weight must be a positive number greater than zero.");
        if (weightKgInput) weightKgInput.focus();
        return;
      }
      if (weightKg < 20 || weightKg > 350) {
        showError("Please enter a realistic weight between 20 kg and 350 kg.");
        if (weightKgInput) weightKgInput.focus();
        return;
      }

      // Standard BMI Formula: Weight (kg) / [Height (m)]^2
      const heightM = heightCm / 100.0;
      const bmi = weightKg / (heightM * heightM);

      // Round to 2 decimal places per specification (e.g. 22.49, 25.35, 31.25, 21.60)
      latestCalculatedBMI = parseFloat(bmi.toFixed(2));

      // Category Determination
      let catText = "";
      let catClass = "";
      let catBg = "";
      let catColor = "";

      if (latestCalculatedBMI < 18.5) {
        catText = "Underweight";
        catClass = "risk-badge risk-badge-low";
        catBg = "#E0E7FF";
        catColor = "#1D4ED8";
      } else if (latestCalculatedBMI < 25.0) {
        catText = "Normal weight";
        catClass = "risk-badge risk-badge-low";
        catBg = "#DCFCE7";
        catColor = "#15803D";
      } else if (latestCalculatedBMI < 30.0) {
        catText = "Overweight";
        catClass = "risk-badge risk-badge-mod";
        catBg = "#FEF3C7";
        catColor = "#B45309";
      } else {
        catText = "Obesity";
        catClass = "risk-badge risk-badge-high";
        catBg = "#FEE2E2";
        catColor = "#B91C1C";
      }

      latestCategoryText = catText;

      // Update Result UI
      if (valueDisplay) valueDisplay.textContent = `${latestCalculatedBMI.toFixed(2)} kg/m²`;
      if (categoryBadge) {
        categoryBadge.textContent = catText;
        categoryBadge.className = catClass;
        categoryBadge.style.backgroundColor = catBg;
        categoryBadge.style.color = catColor;
      }

      if (resultBox) resultBox.style.display = "block";
      if (applyBtn) {
        applyBtn.style.display = "inline-flex";
        applyBtn.focus();
      }
    }

    function showError(msg) {
      if (errorBox) {
        errorBox.textContent = msg;
        errorBox.style.display = "block";
      }
      if (resultBox) resultBox.style.display = "none";
      if (applyBtn) applyBtn.style.display = "none";
      latestCalculatedBMI = null;
    }

    if (calcBtn) {
      calcBtn.addEventListener("click", performCalculation);
    }

    // Support Enter key inside input fields
    [heightCmInput, heightFtInput, heightInInput, weightKgInput].forEach(inp => {
      if (inp) {
        inp.addEventListener("keydown", (e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            performCalculation();
          }
        });
      }
    });

    // "Done — Use This BMI" handler
    if (applyBtn) {
      applyBtn.addEventListener("click", () => {
        if (latestCalculatedBMI === null || isNaN(latestCalculatedBMI)) {
          showError("Please calculate your BMI first.");
          return;
        }

        if (targetBmiInput) {
          targetBmiInput.value = latestCalculatedBMI.toFixed(2);
          targetBmiInput.dispatchEvent(new Event("input", { bubbles: true }));
          targetBmiInput.dispatchEvent(new Event("change", { bubbles: true }));
          targetBmiInput.focus();
        }

        closeModal();

        if (window.DiaPredictApp && typeof window.DiaPredictApp.showToast === "function") {
          window.DiaPredictApp.showToast(`BMI applied: ${latestCalculatedBMI.toFixed(2)} kg/m² (${latestCategoryText})`, "success");
        }
      });
    }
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

