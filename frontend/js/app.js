/**
 * DiaPredict-X: Core Application & Shared State Controller
 * File: frontend/js/app.js
 */

// Global String prototype utility for proper capitalization
if (!String.prototype.capitalize) {
  String.prototype.capitalize = function() {
    return this.charAt(0).toUpperCase() + this.slice(1).toLowerCase();
  };
}

const DEFAULT_CLINICAL_CASE = {
  "Age": 48,
  "Gender": "Female",
  "Polyuria": "Yes",
  "Polydipsia": "Yes",
  "sudden weight loss": "Yes",
  "weakness": "Yes",
  "Polyphagia": "Yes",
  "Genital thrush": "No",
  "visual blurring": "Yes",
  "Itching": "Yes",
  "Irritability": "Yes",
  "delayed healing": "Yes",
  "partial paresis": "Yes",
  "muscle stiffness": "Yes",
  "Alopecia": "No",
  "Obesity": "Yes"
};

const DEFAULT_CDC_CASE = {
  "HighBP": 1,
  "HighChol": 1,
  "CholCheck": 1,
  "BMI": 34.0,
  "Smoker": 0,
  "Stroke": 0,
  "HeartDiseaseorAttack": 0,
  "PhysActivity": 1,
  "Fruits": 1,
  "Veggies": 1,
  "HvyAlcoholConsump": 0,
  "AnyHealthcare": 1,
  "NoDocbcCost": 0,
  "GenHlth": 2,
  "MentHlth": 0,
  "PhysHlth": 0,
  "DiffWalk": 0,
  "Sex": 0,
  "Age": 7,
  "Education": 5,
  "Income": 6
};

class DiaPredictApp {
  static init() {
    this.setupSidebar();
    this.setupMobileMenu();
    this.updateSessionIndicator();
    this.initIcons();
  }

  // --- Symptom Model Session State Persistence (System A) ---
  static getActiveInputs() {
    const raw = sessionStorage.getItem("diapredict_inputs");
    if (raw) {
      try { return JSON.parse(raw); } catch (e) { /* ignore */ }
    }
    return DEFAULT_CLINICAL_CASE;
  }

  static hasUserSubmitted() {
    return sessionStorage.getItem("diapredict_prediction") !== null;
  }

  static getActivePrediction() {
    const raw = sessionStorage.getItem("diapredict_prediction");
    if (raw) {
      try { return JSON.parse(raw); } catch (e) { /* ignore */ }
    }
    return null;
  }

  static getActiveAssessmentId() {
    return sessionStorage.getItem("diapredict_assessment_id") || null;
  }

  static setActiveAssessment(inputs, prediction, assessmentId = null) {
    sessionStorage.setItem("diapredict_inputs", JSON.stringify(inputs));
    sessionStorage.setItem("diapredict_prediction", JSON.stringify(prediction));
    if (assessmentId) {
      sessionStorage.setItem("diapredict_assessment_id", assessmentId);
    }
    this.updateSessionIndicator();
  }

  static clearActiveAssessment() {
    sessionStorage.removeItem("diapredict_inputs");
    sessionStorage.removeItem("diapredict_prediction");
    sessionStorage.removeItem("diapredict_assessment_id");
    sessionStorage.removeItem("diapredict_simulation");
    this.updateSessionIndicator();
  }

  static getActiveSimulation() {
    const raw = sessionStorage.getItem("diapredict_simulation");
    if (raw) {
      try { return JSON.parse(raw); } catch (e) { /* ignore */ }
    }
    return null;
  }

  static setActiveSimulation(simResult) {
    sessionStorage.setItem("diapredict_simulation", JSON.stringify(simResult));
  }

  // --- CDC Lifestyle Session State Persistence (System B) ---
  static getCDCActiveInputs() {
    const raw = sessionStorage.getItem("diapredict_cdc_inputs");
    if (raw) {
      try { return JSON.parse(raw); } catch (e) { /* ignore */ }
    }
    return DEFAULT_CDC_CASE;
  }

  static hasCDCUserSubmitted() {
    return sessionStorage.getItem("diapredict_cdc_prediction") !== null;
  }

  static getCDCActivePrediction() {
    const raw = sessionStorage.getItem("diapredict_cdc_prediction");
    if (raw) {
      try { return JSON.parse(raw); } catch (e) { /* ignore */ }
    }
    return null;
  }

  static getCDCActiveAssessmentId() {
    return sessionStorage.getItem("diapredict_cdc_assessment_id") || null;
  }

  static setCDCActiveAssessment(inputs, prediction, assessmentId = null) {
    sessionStorage.setItem("diapredict_cdc_inputs", JSON.stringify(inputs));
    sessionStorage.setItem("diapredict_cdc_prediction", JSON.stringify(prediction));
    if (assessmentId) {
      sessionStorage.setItem("diapredict_cdc_assessment_id", assessmentId);
    }
    this.updateSessionIndicator();
  }

  static clearCDCActiveAssessment() {
    sessionStorage.removeItem("diapredict_cdc_inputs");
    sessionStorage.removeItem("diapredict_cdc_prediction");
    sessionStorage.removeItem("diapredict_cdc_assessment_id");
    sessionStorage.removeItem("diapredict_cdc_simulation");
    this.updateSessionIndicator();
  }

  static getCDCActiveSimulation() {
    const raw = sessionStorage.getItem("diapredict_cdc_simulation");
    if (raw) {
      try { return JSON.parse(raw); } catch (e) { /* ignore */ }
    }
    return null;
  }

  static setCDCActiveSimulation(simResult) {
    sessionStorage.setItem("diapredict_cdc_simulation", JSON.stringify(simResult));
  }

  // Sidebar & Navigation
  static setupSidebar() {
    const currentPath = window.location.pathname.toLowerCase().replace(/\/$/, "");
    const navItems = document.querySelectorAll(".nav-item");

    navItems.forEach(item => {
      const href = item.getAttribute("href");
      if (!href) return;
      const normalizedHref = href.toLowerCase().replace(/\/$/, "").replace(".html", "");

      // Exact match for root or specific routes
      const isRoot = (currentPath === "" || currentPath === "/index" || currentPath === "/index.html") &&
                     (normalizedHref === "" || normalizedHref === "/index");

      const isPathMatch = normalizedHref !== "" && (
        currentPath === normalizedHref ||
        currentPath.endsWith(normalizedHref) ||
        (normalizedHref.startsWith("/cdc/") && currentPath.includes(normalizedHref))
      );

      if (isRoot || isPathMatch) {
        item.classList.add("active");
      } else {
        item.classList.remove("active");
      }
    });
  }

  static setupMobileMenu() {
    const toggleBtn = document.querySelector(".menu-toggle");
    const sidebar = document.querySelector(".app-sidebar");
    const overlay = document.querySelector(".sidebar-overlay");

    if (toggleBtn && sidebar && overlay) {
      toggleBtn.addEventListener("click", () => {
        sidebar.classList.toggle("open");
        overlay.classList.toggle("active");
      });

      overlay.addEventListener("click", () => {
        sidebar.classList.remove("open");
        overlay.classList.remove("active");
      });
    }
  }

  static updateSessionIndicator() {
    const indicator = document.querySelector(".session-indicator");
    if (!indicator) return;

    const isCDC = window.location.pathname.toLowerCase().includes("/cdc");

    if (isCDC) {
      const id = this.getCDCActiveAssessmentId();
      const pred = this.getCDCActivePrediction();
      if (id && pred) {
        indicator.innerHTML = `
          <span class="dot"></span>
          <span>CDC Profile: <strong>${id}</strong> (${pred.prediction_label} ${pred.probability_pct || (pred.probability * 100).toFixed(1)}%)</span>
        `;
        indicator.title = "CDC Assessment active in local session state";
      } else {
        indicator.innerHTML = `
          <span class="dot inactive"></span>
          <span>CDC Baseline: Sample Profile (BMI 34, Pre-HTN)</span>
        `;
        indicator.title = "No CDC questionnaire submitted yet. Displaying baseline case.";
      }
    } else {
      const id = this.getActiveAssessmentId();
      const pred = this.getActivePrediction();
      if (id && pred) {
        indicator.innerHTML = `
          <span class="dot"></span>
          <span>Symptom Profile: <strong>${id}</strong> (${pred.prediction_label} ${pred.probability_pct || (pred.probability * 100).toFixed(1)}%)</span>
        `;
        indicator.title = "Symptom Assessment active in local session state";
      } else {
        indicator.innerHTML = `
          <span class="dot inactive"></span>
          <span>Symptom Baseline: Sample Profile (Age 48, F)</span>
        `;
        indicator.title = "No symptom questionnaire submitted yet. Displaying baseline case.";
      }
    }
  }

  static initIcons() {
    if (window.lucide && typeof window.lucide.createIcons === "function") {
      window.lucide.createIcons();
    }
  }

  // Toast System
  static showToast(message, type = "info") {
    let container = document.querySelector(".toast-container");
    if (!container) {
      container = document.createElement("div");
      container.className = "toast-container";
      document.body.appendChild(container);
    }

    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    
    let iconName = "info";
    if (type === "success") iconName = "check-circle";
    if (type === "warning") iconName = "alert-triangle";
    if (type === "danger") iconName = "alert-octagon";

    toast.innerHTML = `
      <i data-lucide="${iconName}"></i>
      <div>${message}</div>
    `;

    container.appendChild(toast);
    this.initIcons();

    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transform = "translateX(100%)";
      toast.style.transition = "all 0.3s ease-out";
      setTimeout(() => toast.remove(), 300);
    }, 4000);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  DiaPredictApp.init();
});

window.DiaPredictApp = DiaPredictApp;

