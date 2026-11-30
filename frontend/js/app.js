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
    this.isolateProjectState();
    this.setupSidebar();
    this.setupMobileMenu();
    this.updateSessionIndicator();
    this.initIcons();
    this.initTooltips();
  }

  // --- Strict Project Isolation Guardrails ---
  static isolateProjectState() {
    // 1. Purge foreign localStorage / sessionStorage keys from other localhost projects (e.g. SIH26187)
    try {
      [localStorage, sessionStorage].forEach(store => {
        if (!store) return;
        const keysToRemove = [];
        for (let i = 0; i < store.length; i++) {
          const key = store.key(i);
          if (key) {
            const lower = key.toLowerCase();
            if (lower.startsWith("sih") || lower.includes("surveillance")) {
              keysToRemove.push(key);
            }
          }
        }
        keysToRemove.forEach(k => store.removeItem(k));
      });
    } catch (_) { /* ignore */ }

    // 2. Unregister any rogue Service Workers that could hijack root navigation on localhost
    try {
      if ("serviceWorker" in navigator) {
        navigator.serviceWorker.getRegistrations().then(registrations => {
          for (const registration of registrations) {
            registration.unregister().then(unregistered => {
              if (unregistered) {
                console.log("[DiaPredict-X] Unregistered foreign Service Worker:", registration.scope);
              }
            });
          }
        }).catch(() => {});
      }
    } catch (_) { /* ignore */ }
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
        (currentPath.startsWith("/cdc/") && normalizedHref.startsWith("/cdc/") && currentPath === normalizedHref)
      );

      if (isRoot || isPathMatch) {
        item.classList.add("active");
      } else {
        item.classList.remove("active");
      }
    });

    // Make brand header clickable to return home
    const brandHeader = document.querySelector(".sidebar-header");
    if (brandHeader) {
      brandHeader.style.cursor = "pointer";
      brandHeader.setAttribute("title", "Go to DiaPredict-X Home Dashboard");
      brandHeader.setAttribute("role", "button");
      brandHeader.setAttribute("tabindex", "0");
      brandHeader.addEventListener("click", (e) => {
        e.preventDefault();
        window.location.assign("/");
      });
      brandHeader.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          window.location.assign("/");
        }
      });
    }

    // Ensure Home Dashboard link navigation always routes cleanly to "/"
    const homeLinks = document.querySelectorAll('a.nav-item[href="/"], a.nav-item[href="/home"], a.nav-item[href="/dashboard"]');
    homeLinks.forEach(link => {
      link.addEventListener("click", (e) => {
        if (window.location.pathname !== "/" && window.location.pathname !== "/index.html") {
          e.preventDefault();
          window.location.assign("/");
        }
      });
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
    // Session indicator badge removed from visible UI as requested
  }

  // Clinical Information (ⓘ) Tooltip System
  static initTooltips() {
    // Prevent duplicate initializations
    if (this._tooltipsInitialized) return;
    this._tooltipsInitialized = true;

    // Create shared floating tooltip element attached to document body
    let tooltip = document.getElementById("clinicalInfoTooltip");
    if (!tooltip) {
      tooltip = document.createElement("div");
      tooltip.id = "clinicalInfoTooltip";
      tooltip.className = "clinical-tooltip";
      tooltip.setAttribute("role", "tooltip");
      tooltip.setAttribute("aria-hidden", "true");
      tooltip.innerHTML = `
        <div class="tooltip-arrow"></div>
        <div class="tooltip-text"></div>
      `;
      document.body.appendChild(tooltip);
    }

    const arrow = tooltip.querySelector(".tooltip-arrow");
    const textEl = tooltip.querySelector(".tooltip-text");
    let activeButton = null;

    const positionTooltip = (btn) => {
      if (!btn || !tooltip.classList.contains("visible")) return;
      const rect = btn.getBoundingClientRect();
      const tooltipRect = tooltip.getBoundingClientRect();
      const tooltipWidth = tooltipRect.width || 250;
      const tooltipHeight = tooltipRect.height || 60;
      const margin = 12;

      // Determine vertical placement (prefer top, flip to bottom if clamped by top viewport)
      const fitsTop = rect.top - tooltipHeight - 10 >= margin;
      let top = 0;
      if (fitsTop) {
        top = rect.top - tooltipHeight - 9;
        tooltip.classList.remove("placement-bottom");
        tooltip.classList.add("placement-top");
      } else {
        top = rect.bottom + 9;
        tooltip.classList.remove("placement-top");
        tooltip.classList.add("placement-bottom");
      }

      // Determine horizontal placement (center on icon, clamp inside viewport)
      const iconCenterX = rect.left + rect.width / 2;
      let left = iconCenterX - tooltipWidth / 2;
      left = Math.max(margin, Math.min(window.innerWidth - tooltipWidth - margin, left));

      // Align arrow with icon center
      const arrowLeft = Math.max(12, Math.min(tooltipWidth - 12, iconCenterX - left));
      if (arrow) {
        arrow.style.left = `${arrowLeft}px`;
      }

      tooltip.style.top = `${Math.round(top)}px`;
      tooltip.style.left = `${Math.round(left)}px`;
    };

    const showTooltip = (btn) => {
      const text = btn.getAttribute("data-tooltip");
      if (!text || !text.trim()) return;

      activeButton = btn;
      btn._lastOpened = Date.now();
      textEl.textContent = text.trim();
      tooltip.style.visibility = "hidden";
      tooltip.style.display = "block";
      tooltip.classList.add("visible");
      tooltip.setAttribute("aria-hidden", "false");
      btn.setAttribute("aria-expanded", "true");

      // Calculate initial layout and position
      positionTooltip(btn);
      tooltip.style.visibility = "visible";
    };

    const hideTooltip = () => {
      if (!tooltip.classList.contains("visible")) return;
      tooltip.classList.remove("visible");
      tooltip.setAttribute("aria-hidden", "true");
      if (activeButton) {
        activeButton.setAttribute("aria-expanded", "false");
        activeButton = null;
      }
    };

    // Event delegation on document
    document.addEventListener("mouseover", (e) => {
      const btn = e.target.closest(".info-btn");
      if (btn) {
        showTooltip(btn);
      }
    });

    document.addEventListener("mouseout", (e) => {
      const btn = e.target.closest(".info-btn");
      if (btn) {
        // If relatedTarget is inside the button or tooltip, don't hide immediately
        const related = e.relatedTarget;
        if (!related || (!btn.contains(related) && !tooltip.contains(related))) {
          hideTooltip();
        }
      }
    });

    document.addEventListener("focusin", (e) => {
      if (e.target.matches && e.target.matches(".info-btn")) {
        showTooltip(e.target);
      }
    });

    document.addEventListener("focusout", (e) => {
      if (e.target.matches && e.target.matches(".info-btn")) {
        hideTooltip();
      }
    });

    // Mobile tap & toggle support
    document.addEventListener("click", (e) => {
      const btn = e.target.closest(".info-btn");
      if (btn) {
        e.preventDefault();
        e.stopPropagation();
        if (tooltip.classList.contains("visible") && activeButton === btn) {
          // If the tooltip was opened within the last 350ms (e.g. mouseover fired right before click), keep it open
          if (Date.now() - (btn._lastOpened || 0) < 350) {
            return;
          }
          hideTooltip();
        } else {
          showTooltip(btn);
        }
        return;
      }

      // Click outside dismisses active tooltip
      if (tooltip.classList.contains("visible") && !tooltip.contains(e.target)) {
        hideTooltip();
      }
    });

    // Keyboard accessibility: Escape dismisses tooltip
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && tooltip.classList.contains("visible")) {
        hideTooltip();
      }
    });

    // Handle scroll and resize to keep tooltip tracking active button
    window.addEventListener("scroll", () => {
      if (activeButton && tooltip.classList.contains("visible")) {
        positionTooltip(activeButton);
      }
    }, { passive: true });

    window.addEventListener("resize", () => {
      if (activeButton && tooltip.classList.contains("visible")) {
        positionTooltip(activeButton);
      }
    }, { passive: true });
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

