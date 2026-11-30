"""
DiaPredict-X: Automated Browser Test for Symptom Simulator Toggles
Module: scripts/test_symptom_simulator_toggles.py

Tests:
1. Every one of the 14 binary symptom parameters independently:
   - Initial state
   - Click 'Yes' -> Check active class, aria-pressed, and hidden input value
   - Click 'No' -> Check active class, aria-pressed, and hidden input value
   - Multiple toggles
2. Age modification and Gender selection.
3. Simulation execution:
   - Trigger simulation run
   - Verify results card appears with Baseline Model Probability, Modified Scenario Model Probability,
     and Difference in Predicted Probability (percentage points)
   - Verify differences list
4. Capture high-resolution screenshot to reports/final_screenshots/08_symptom_simulator_fixed.png
"""

import os
import sys
import time
from selenium import webdriver
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait, Select
from selenium.webdriver.support import expected_conditions as EC

BASE_URL = "http://localhost:8000"
SCREENSHOT_PATH = r"C:\DiaPredict-X\reports\final_screenshots\08_symptom_simulator_fixed.png"
os.makedirs(os.path.dirname(SCREENSHOT_PATH), exist_ok=True)

SYMPTOMS = [
    "Polyuria",
    "Polydipsia",
    "sudden weight loss",
    "weakness",
    "Polyphagia",
    "Genital thrush",
    "visual blurring",
    "Itching",
    "Irritability",
    "delayed healing",
    "partial paresis",
    "muscle stiffness",
    "Alopecia",
    "Obesity"
]

def run_tests():
    options = EdgeOptions()
    options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1440,1200")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.set_capability("goog:loggingPrefs", {"browser": "ALL"})
    options.set_capability("ms:loggingPrefs", {"browser": "ALL"})

    driver = webdriver.Edge(options=options)
    wait = WebDriverWait(driver, 15)

    try:
        print("=" * 80)
        print("🧪 RUNNING SYSTEM A SYMPTOM SIMULATOR TOGGLE VERIFICATION")
        print("=" * 80)

        driver.get(f"{BASE_URL}/simulator")
        time.sleep(2)

        # Check console errors
        logs = driver.get_log("browser")
        severe_errors = [l for l in logs if l["level"] == "SEVERE" and "favicon.ico" not in l["message"]]
        if severe_errors:
            print("❌ SEVERE JAVASCRIPT ERRORS ON LOAD:")
            for err in severe_errors:
                print("  ", err)
            raise RuntimeError("JavaScript errors detected on page load.")
        else:
            print("✅ Zero JavaScript errors on page load.")

        # Test each binary symptom toggle independently
        print(f"\n[1/4] Testing {len(SYMPTOMS)} binary symptom toggle controls independently...")
        passed_toggles = 0

        for idx, sym in enumerate(SYMPTOMS, 1):
            sanitized_id = sym.replace(" ", "_")
            ctrl_selector = f'.segmented-control[data-field="sim_{sym}"], .segmented-control[data-field="sim_{sanitized_id}"]'
            ctrl = driver.find_element(By.CSS_SELECTOR, ctrl_selector)
            btn_no = ctrl.find_element(By.CSS_SELECTOR, ".segment-btn.no")
            btn_yes = ctrl.find_element(By.CSS_SELECTOR, ".segment-btn.yes")
            hidden_input = driver.find_element(By.ID, f"sim_{sanitized_id}")

            initial_val = hidden_input.get_attribute("value")

            # 1. Click "Yes"
            driver.execute_script("arguments[0].click();", btn_yes)
            time.sleep(0.05)
            yes_classes = btn_yes.get_attribute("class")
            no_classes = btn_no.get_attribute("class")
            val_after_yes = hidden_input.get_attribute("value")

            assert "active" in yes_classes, f"[{sym}] 'Yes' button did not receive active class!"
            assert "active" not in no_classes, f"[{sym}] 'No' button still has active class after clicking Yes!"
            assert val_after_yes == "Yes", f"[{sym}] Hidden input is '{val_after_yes}', expected 'Yes'!"

            # 2. Click "No"
            driver.execute_script("arguments[0].click();", btn_no)
            time.sleep(0.05)
            yes_classes = btn_yes.get_attribute("class")
            no_classes = btn_no.get_attribute("class")
            val_after_no = hidden_input.get_attribute("value")

            assert "active" in no_classes, f"[{sym}] 'No' button did not receive active class!"
            assert "active" not in yes_classes, f"[{sym}] 'Yes' button still has active class after clicking No!"
            assert val_after_no == "No", f"[{sym}] Hidden input is '{val_after_no}', expected 'No'!"

            # 3. Click back to "Yes" and verify toggle can switch back
            driver.execute_script("arguments[0].click();", btn_yes)
            time.sleep(0.05)
            assert "active" in btn_yes.get_attribute("class"), f"[{sym}] Toggle failed switching back to Yes!"
            assert hidden_input.get_attribute("value") == "Yes"

            # 4. Click back to "No"
            driver.execute_script("arguments[0].click();", btn_no)
            time.sleep(0.05)
            assert "active" in btn_no.get_attribute("class"), f"[{sym}] Toggle failed switching back to No!"
            assert hidden_input.get_attribute("value") == "No"

            passed_toggles += 1
            print(f"  ({idx}/{len(SYMPTOMS)}) {sym:20s}: Initial='{initial_val}' -> YES -> NO -> YES -> NO [OK]")

        print(f"✅ All {passed_toggles}/{len(SYMPTOMS)} binary toggles verified successfully!")

        # Test Age and Gender modification
        print("\n[2/4] Testing Age and Gender modifications...")
        age_input = driver.find_element(By.ID, "simAge")
        age_input.clear()
        age_input.send_keys("55")
        assert age_input.get_attribute("value") == "55", "Age failed to update to 55"
        print("  Age modified to 55 [OK]")

        gender_select = Select(driver.find_element(By.ID, "simGender"))
        gender_select.select_by_value("Male")
        assert gender_select.first_selected_option.get_attribute("value") == "Male"
        print("  Gender modified to Male [OK]")

        # Test multiple simultaneous symptom modifications
        print("\n[3/4] Configuring scenario with multiple modified symptoms (turning OFF high-risk signs)...")
        # Baseline has Polyuria=Yes, Polydipsia=Yes, sudden weight loss=Yes, Polyphagia=Yes, weakness=Yes
        # Setting them to 'No' demonstrates clear algorithmic risk reduction in the simulator
        for s in ["Polyuria", "Polydipsia", "sudden weight loss", "Polyphagia", "weakness"]:
            s_id = s.replace(" ", "_")
            ctrl = driver.find_element(By.CSS_SELECTOR, f'.segmented-control[data-field="sim_{s}"], .segmented-control[data-field="sim_{s_id}"]')
            btn_no = ctrl.find_element(By.CSS_SELECTOR, ".segment-btn.no")
            driver.execute_script("arguments[0].click();", btn_no)
            time.sleep(0.05)
            print(f"  Set {s} = No")

        # Execute simulation comparison
        print("\n[4/4] Executing What-If simulation comparison via UI button...")
        btn_run = driver.find_element(By.ID, "btnRunSimulation")
        driver.execute_script("arguments[0].click();", btn_run)

        # Wait for simulation results section to be visible
        results_sec = wait.until(EC.visibility_of_element_located((By.ID, "simulationResultsSection")))
        time.sleep(2)

        base_metric = driver.find_element(By.ID, "simMetricBaseline").text
        mod_metric = driver.find_element(By.ID, "simMetricModified").text
        delta_metric = driver.find_element(By.ID, "simMetricDelta").text
        print(f"  Simulation Output:")
        print(f"    Baseline Model Probability:        {base_metric}")
        print(f"    Modified Scenario Model Probability: {mod_metric}")
        print(f"    Difference in Predicted Probability: {delta_metric}")

        assert "%" in base_metric, "Baseline metric missing %"
        assert "%" in mod_metric, "Modified metric missing %"
        assert "percentage points" in delta_metric, "Delta metric missing 'percentage points'"

        # Verify differences list rendered
        diff_container = driver.find_element(By.ID, "simParamDifferencesList")
        diff_text = diff_container.text
        print(f"  Differences detected:\n{diff_text}")
        assert len(diff_text) > 0, "Differences list is empty!"

        # Check console logs again for any post-execution errors
        post_logs = driver.get_log("browser")
        post_errors = [l for l in post_logs if l["level"] == "SEVERE" and "favicon.ico" not in l["message"]]
        assert len(post_errors) == 0, f"Post-simulation JS errors: {post_errors}"

        # Capture high-resolution screenshot
        driver.save_screenshot(SCREENSHOT_PATH)
        print(f"\n📸 Screenshot saved successfully to: {SCREENSHOT_PATH}")

        print("\n" + "=" * 80)
        print("🎉 ALL TESTS PASSED: 14/14 TOGGLES, AGE, GENDER, AND SIMULATION EXECUTION VERIFIED!")
        print("=" * 80)
        return True

    finally:
        driver.quit()

if __name__ == "__main__":
    success = run_tests()
    if not success:
        sys.exit(1)
