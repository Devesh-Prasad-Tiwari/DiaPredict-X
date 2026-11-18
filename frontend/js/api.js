/**
* DiaPredict-X: Unified API Client Layer
* File: frontend/js/api.js
*
* Provides typed, asynchronous Fetch API communication with the FastAPI backend.
*/

const API_BASE = window.location.origin;

class DiaPredictAPI {
  /**
   * Extracts a human-readable, user-friendly error message from any API response or exception.
   * Completely avoids raw [object Object] serialization.
   */
  static formatErrorMessage(response, data, caughtError = null) {
    if (caughtError && !response) {
      if (caughtError.name === "TypeError" && (caughtError.message.includes("fetch") || caughtError.message.includes("Failed"))) {
        return "Network connection failed. Unable to reach the DiaPredict-X server. Please verify the backend is running.";
      }
      return caughtError.message || "An unexpected network or client communication error occurred.";
    }

    if (data) {
      // 1. Array of validation error objects (FastAPI / Pydantic 422 Unprocessable Entity)
      if (Array.isArray(data.detail)) {
        const fieldErrors = data.detail.map(item => {
          if (typeof item === "string") return item;
          if (item && typeof item === "object") {
            const locArr = Array.isArray(item.loc) ? item.loc : [];
            const cleanLoc = locArr
              .filter(segment => !["body", "patient_inputs", "inputs"].includes(segment))
              .join(".");
            const msg = item.msg || item.message || "Invalid input value";
            return cleanLoc ? `${cleanLoc}: ${msg}` : msg;
          }
          return String(item);
        });
        if (fieldErrors.length > 0) {
          return fieldErrors.join("; ");
        }
      }

      // 2. String detail (Standard FastAPI HTTPException)
      if (typeof data.detail === "string" && data.detail.trim().length > 0) {
        return data.detail;
      }

      // 3. Object detail containing message/msg/error
      if (typeof data.detail === "object" && data.detail !== null) {
        return data.detail.msg || data.detail.message || data.detail.error || JSON.stringify(data.detail);
      }

      // 4. Top-level message or error fields
      if (typeof data.message === "string" && data.message.trim().length > 0) {
        return data.message;
      }
      if (typeof data.error === "string" && data.error.trim().length > 0) {
        return data.error;
      }
    }

    // 5. HTTP status code fallbacks
    if (response && response.status) {
      switch (response.status) {
        case 400: return `Bad Request (400): ${response.statusText || "The request parameters are invalid."}`;
        case 401: return `Unauthorized (401): Access requires authentication.`;
        case 403: return `Forbidden (403): You do not have permission to perform this action.`;
        case 404: return `Not Found (404): The requested clinical API endpoint was not found.`;
        case 422: return `Validation Error (422): One or more submitted values are invalid or out of allowed clinical range.`;
        case 500: return `Server Error (500): The server encountered an internal error during machine learning inference.`;
        case 502:
        case 503:
        case 504: return `Service Unavailable (${response.status}): The backend inference service is temporarily unavailable.`;
        default: return `API Error (${response.status}): ${response.statusText || "Request failed."}`;
      }
    }

    return "An unexpected error occurred while communicating with the server.";
  }

  static async request(endpoint, options = {}) {
    const url = `${API_BASE}${endpoint}`;
    const defaultHeaders = {
      "Content-Type": "application/json",
      "Accept": "application/json"
    };

    const config = {
      ...options,
      headers: {
        ...defaultHeaders,
        ...(options.headers || {})
      }
    };

    let response;
    try {
      response = await fetch(url, config);
    } catch (networkErr) {
      console.error(`[API Network Error] ${endpoint}:`, networkErr);
      const friendlyMsg = this.formatErrorMessage(null, null, networkErr);
      const err = new Error(friendlyMsg);
      err.isNetworkError = true;
      throw err;
    }

    let data = null;
    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      try {
        data = await response.json();
      } catch (jsonErr) {
        data = null;
      }
    } else {
      try {
        const text = await response.text();
        if (text) {
          try {
            data = JSON.parse(text);
          } catch (_) {
            data = { message: text.substring(0, 200) };
          }
        }
      } catch (_) {
        data = null;
      }
    }

    if (!response.ok) {
      const errorMsg = this.formatErrorMessage(response, data);
      const err = new Error(errorMsg);
      err.status = response.status;
      err.data = data;
      console.error(`[API Error] ${endpoint} (${response.status}):`, errorMsg);
      throw err;
    }

    return data;
  }

  // System & Metadata
  static async getHealth() {
    return this.request("/api/health");
  }

  static async getMetadata() {
    return this.request("/api/metadata");
  }

  // Assessment & Inference
  static async getPresets() {
    return this.request("/api/assessment/presets");
  }

  static async predictAssessment(patientInputs, notes = "Web Questionnaire Submission") {
    return this.request("/api/assessment/predict", {
      method: "POST",
      body: JSON.stringify({
        patient_inputs: patientInputs,
        notes: notes
      })
    });
  }

  // Explainability
  static async getPatientSHAP(inputs) {
    return this.request("/api/explainability/shap", {
      method: "POST",
      body: JSON.stringify({ inputs: inputs })
    });
  }

  static async getGlobalSHAP() {
    return this.request("/api/explainability/global");
  }

  static async getPatientLIME(inputs, numFeatures = 8) {
    return this.request("/api/explainability/lime", {
      method: "POST",
      body: JSON.stringify({
        inputs: inputs,
        num_features: numFeatures
      })
    });
  }

  // What-If Simulation
  static async runSimulation(baselineInputs, modifiedInputs, saveToHistory = true, notes = "What-If Simulator Interactive Run") {
    return this.request("/api/simulation/run", {
      method: "POST",
      body: JSON.stringify({
        baseline_inputs: baselineInputs,
        modified_inputs: modifiedInputs,
        save_to_history: saveToHistory,
        notes: notes
      })
    });
  }

  // Recommendations
  static async getRecommendations(inputs, predictedProbability, predictionLabel) {
    return this.request("/api/recommendations/generate", {
      method: "POST",
      body: JSON.stringify({
        inputs: inputs,
        predicted_probability: predictedProbability,
        prediction_label: predictionLabel
      })
    });
  }

  // History & Storage
  static async getHistory(limit = 50, search = "") {
    let endpoint = `/api/history?limit=${limit}`;
    if (search) {
      endpoint += `&search=${encodeURIComponent(search)}`;
    }
    return this.request(endpoint);
  }

  static async getHistoryDetail(assessmentId) {
    return this.request(`/api/history/${encodeURIComponent(assessmentId)}`);
  }

  static async deleteHistory(assessmentId) {
    return this.request(`/api/history/${encodeURIComponent(assessmentId)}`, {
      method: "DELETE"
    });
  }

  // =========================================================================
  // CDC Lifestyle Assessment API Methods (System B)
  // =========================================================================

  static async getCDCPresets() {
    return this.request("/api/cdc/presets");
  }

  static async getCDCMetadata() {
    return this.request("/api/cdc/metadata");
  }

  static async predictCDCAssessment(patientInputs, notes = "CDC Web Assessment") {
    return this.request("/api/cdc/assessment/predict", {
      method: "POST",
      body: JSON.stringify({
        patient_inputs: patientInputs,
        notes: notes
      })
    });
  }

  static async getCDCSHAP(inputs) {
    return this.request("/api/cdc/explainability/shap", {
      method: "POST",
      body: JSON.stringify({ inputs: inputs })
    });
  }

  static async getCDCGlobalSHAP() {
    return this.request("/api/cdc/global-shap");
  }

  static async getCDCLIME(inputs, numFeatures = 10) {
    return this.request("/api/cdc/explainability/lime", {
      method: "POST",
      body: JSON.stringify({
        inputs: inputs,
        num_features: numFeatures
      })
    });
  }

  static async runCDCSimulation(baselineInputs, modifiedInputs, notes = "CDC What-If Simulator Interactive Run") {
    return this.request("/api/cdc/simulation/run", {
      method: "POST",
      body: JSON.stringify({
        baseline_inputs: baselineInputs,
        modified_inputs: modifiedInputs,
        notes: notes
      })
    });
  }

  static async getCDCRecommendations(inputs, predictedProbability = null) {
    return this.request("/api/cdc/recommendations/generate", {
      method: "POST",
      body: JSON.stringify({
        inputs: inputs,
        predicted_probability: predictedProbability
      })
    });
  }

  static async getCDCHistory(limit = 50) {
    return this.request(`/api/cdc/history?limit=${limit}`);
  }
}

window.DiaPredictAPI = DiaPredictAPI;

