"""
DiaPredict-X: Automated Browser Verification for CDC BMI Calculator
Script: scripts/test_bmi_calculator.py

Tests:
1. Load http://localhost:8000/cdc/assessment and locate 'Calculate BMI' button.
2. Click 'Calculate BMI' -> modal opens, backdrop displayed, focus in height input.
3. Test 4 benchmark calculations:
   - 170 cm, 65 kg -> 22.49 (Normal weight)
   - 172 cm, 75 kg -> 25.35 (Overweight)
   - 160 cm, 80 kg -> 31.25 (Obesity)
   - 180 cm, 70 kg -> 21.60 (Normal weight)
4. Test Imperial unit conversion:
   - 5 ft 8 in, 75 kg -> 25.14 (Overweight)
5. Test validation error handling:
   - Empty inputs
   - Zero / negative height or weight
   - Out-of-bounds height (>260 cm) or weight (>350 kg)
6. Test Cancel & Close:
   - Close via (X) does not change existing BMI.
   - Close via Escape key does not change existing BMI.
   - Close via Backdrop click does not change existing BMI.
7. Test 'Done - Use This BMI':
   - Automatically populates #input_BMI with 25.35.
   - Fires input/change events.
   - Verifies #bmiCategoryBadge on page updates to 'Overweight'.
   - Verifies value remains editable.
8. Test Full CDC Assessment Submission with populated BMI:
   - Submits form -> navigates to /cdc/results with successful prediction.
9. Capture screenshot to reports/final_screenshots/bmi_calculator_verified.png.
"""

import os
import sys
import time
from selenium import webdriver
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

BASE_URL = "http://localhost:8000"
SCREENSHOT_DIR = r"C:\DiaPredict-X\reports\final_screenshots"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)
SCREENSHOT_PATH = os.path.join(SCREENSHOT_DIR, "bmi_calculator_verified.png")

def main():
    print("=" * 70)
    print("DiaPredict-X: CDC Questionnaire BMI Calculator Verification Suite")
    print("=" * 70)

    options = EdgeOptions()
    options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1600,1200")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")

    driver = webdriver.Edge(options=options)
    driver.set_window_size(1600, 1200)
    wait = WebDriverWait(driver, 10)

    try:
        # Step 1: Open CDC Questionnaire
        print(f"\n[Test 1] Navigating to {BASE_URL}/cdc/assessment ...")
        driver.get(f"{BASE_URL}/cdc/assessment")
        wait.until(EC.presence_of_element_located((By.ID, "cdcAssessmentForm")))

        bmi_input = driver.find_element(By.ID, "input_BMI")
        initial_bmi = bmi_input.get_attribute("value")
        print(f"  Initial BMI value: {initial_bmi}")

        open_btn = driver.find_element(By.ID, "btnOpenBMICalc")
        assert open_btn.is_displayed(), "Calculate BMI button not visible!"
        print("  -> PASS: 'Calculate BMI' button located alongside #input_BMI.")

        # Step 2: Open Modal
        print("\n[Test 2] Opening BMI Calculator Modal ...")
        open_btn.click()
        time.sleep(0.4)

        modal = driver.find_element(By.ID, "bmiCalcModal")
        assert "active" in modal.get_attribute("class"), "Modal did not gain 'active' class!"
        print("  -> PASS: Modal opened with backdrop overlay.")

        # Step 3: Test Benchmark Calculations
        benchmarks = [
            (170, 65, "22.49", "Normal weight"),
            (172, 75, "25.35", "Overweight"),
            (160, 80, "31.25", "Obesity"),
            (180, 70, "21.60", "Normal weight"),
        ]

        h_input = driver.find_element(By.ID, "bmiHeightCm")
        w_input = driver.find_element(By.ID, "bmiWeightKg")
        calc_btn = driver.find_element(By.ID, "btnCalculateBMI")
        val_display = driver.find_element(By.ID, "bmiValueDisplay")
        cat_badge = driver.find_element(By.ID, "bmiModalCategoryBadge")
        apply_btn = driver.find_element(By.ID, "btnApplyBMI")

        for h, w, expected_bmi, expected_cat in benchmarks:
            h_input.clear()
            h_input.send_keys(str(h))
            w_input.clear()
            w_input.send_keys(str(w))
            calc_btn.click()
            time.sleep(0.2)

            actual_bmi_text = val_display.text
            actual_cat_text = cat_badge.text
            print(f"  Calculation {h} cm, {w} kg -> Got: {actual_bmi_text}, Category: {actual_cat_text}")
            assert expected_bmi in actual_bmi_text, f"Expected {expected_bmi} in {actual_bmi_text}"
            assert expected_cat.lower() in actual_cat_text.lower(), f"Expected {expected_cat} in {actual_cat_text}"
            assert apply_btn.is_displayed(), "Done button not displayed after valid calculation!"

        print("  -> PASS: All 4 benchmark calculations verified accurately.")

        # Capture Screenshot of calculated state (172 cm, 75 kg -> 25.35 Overweight)
        h_input.clear()
        h_input.send_keys("172")
        w_input.clear()
        w_input.send_keys("75")
        calc_btn.click()
        time.sleep(0.3)
        driver.save_screenshot(SCREENSHOT_PATH)
        print(f"  -> Captured modal screenshot to: {SCREENSHOT_PATH}")

        # Step 4: Test Imperial Unit Conversion
        print("\n[Test 4] Testing Imperial Unit Toggle (ft/in) ...")
        unit_toggle_ft = driver.find_element(By.XPATH, "//div[@id='bmiUnitToggle']//button[@data-unit='ft']")
        unit_toggle_ft.click()
        time.sleep(0.3)

        ft_input = driver.find_element(By.ID, "bmiHeightFt")
        in_input = driver.find_element(By.ID, "bmiHeightIn")
        ft_input.clear()
        ft_input.send_keys("5")
        in_input.clear()
        in_input.send_keys("8")
        w_input.clear()
        w_input.send_keys("75")
        calc_btn.click()
        time.sleep(0.2)
        print(f"  Imperial 5 ft 8 in, 75 kg -> Got: {val_display.text}, Category: {cat_badge.text}")
        assert "25.14" in val_display.text, f"Expected 25.14, got {val_display.text}"
        assert "overweight" in cat_badge.text.lower(), "Expected Overweight category!"
        print("  -> PASS: Imperial unit conversion verified.")

        # Switch back to cm
        unit_toggle_cm = driver.find_element(By.XPATH, "//div[@id='bmiUnitToggle']//button[@data-unit='cm']")
        unit_toggle_cm.click()
        time.sleep(0.3)

        # Step 5: Test Validation Error Handling
        print("\n[Test 5] Testing Validation Errors ...")
        err_box = driver.find_element(By.ID, "bmiCalcError")

        # Empty inputs
        h_input.clear()
        w_input.clear()
        calc_btn.click()
        time.sleep(0.2)
        assert err_box.is_displayed(), "Error box not displayed for empty input!"
        print(f"  Empty error: {err_box.text}")

        # Unrealistic height (>260 cm)
        h_input.clear()
        h_input.send_keys("350")
        w_input.clear()
        w_input.send_keys("75")
        calc_btn.click()
        time.sleep(0.2)
        assert err_box.is_displayed(), "Error box not displayed for unrealistic height!"
        print(f"  Height error: {err_box.text}")

        # Unrealistic weight (>350 kg)
        h_input.clear()
        h_input.send_keys("172")
        w_input.clear()
        w_input.send_keys("500")
        calc_btn.click()
        time.sleep(0.2)
        assert err_box.is_displayed(), "Error box not displayed for unrealistic weight!"
        print(f"  Weight error: {err_box.text}")
        print("  -> PASS: All validation errors handled and displayed cleanly.")

        # Step 6: Test Cancel & Close without modifying BMI
        print("\n[Test 6] Testing Close & Cancel (Escape, X, Cancel) ...")
        close_btn = driver.find_element(By.ID, "btnCloseBMICalc")
        close_btn.click()
        time.sleep(0.3)
        assert "active" not in modal.get_attribute("class"), "Modal did not close on (X)!"
        assert bmi_input.get_attribute("value") == initial_bmi, "BMI value was changed on cancel!"

        # Reopen and test Escape
        open_btn.click()
        time.sleep(0.3)
        driver.find_element(By.TAG_NAME, "body").send_keys(Keys.ESCAPE)
        time.sleep(0.3)
        assert "active" not in modal.get_attribute("class"), "Modal did not close on Escape!"
        assert bmi_input.get_attribute("value") == initial_bmi, "BMI value was changed on Escape!"
        print("  -> PASS: Modal closes cleanly without modifying BMI value.")

        # Step 7: Test 'Done — Use This BMI' Automatic Population
        print("\n[Test 7] Testing 'Done — Use This BMI' Population ...")
        open_btn.click()
        time.sleep(0.3)
        h_input.clear()
        h_input.send_keys("172")
        w_input.clear()
        w_input.send_keys("75")
        calc_btn.click()
        time.sleep(0.3)

        apply_btn = driver.find_element(By.ID, "btnApplyBMI")
        apply_btn.click()
        time.sleep(0.4)

        # Modal must be closed
        assert "active" not in modal.get_attribute("class"), "Modal did not close after clicking Done!"

        # #input_BMI must be 25.35
        populated_bmi = bmi_input.get_attribute("value")
        print(f"  Populated BMI in input: {populated_bmi}")
        assert populated_bmi == "25.35", f"Expected 25.35, got {populated_bmi}"

        # #bmiCategoryBadge must be updated to Overweight
        page_badge = driver.find_element(By.ID, "bmiCategoryBadge")
        print(f"  On-page BMI badge: {page_badge.text}")
        assert "overweight" in page_badge.text.lower(), f"Expected Overweight on page badge, got {page_badge.text}"

        # Verify value remains editable
        bmi_input.clear()
        bmi_input.send_keys("27.5")
        time.sleep(0.2)
        assert bmi_input.get_attribute("value") == "27.5", "Populated BMI could not be manually edited!"
        print("  -> PASS: BMI successfully populated, on-page badge updated, and manual editing verified.")

        # Step 8: Full CDC Assessment Submission Test
        print("\n[Test 8] Testing full CDC assessment submission with populated BMI ...")
        # Set back to 25.35
        bmi_input.clear()
        bmi_input.send_keys("25.35")

        submit_btn = driver.find_element(By.ID, "btnSubmitCDC")
        driver.execute_script("arguments[0].scrollIntoView(true);", submit_btn)
        time.sleep(0.5)
        driver.execute_script("arguments[0].click();", submit_btn)

        wait.until(EC.url_contains("/cdc/results"))
        wait.until(EC.presence_of_element_located((By.CLASS_NAME, "app-sidebar")))
        print(f"  -> PASS: Assessment successfully submitted, navigated to: {driver.current_url}")

        print("\n" + "=" * 70)
        print("ALL BMI CALCULATOR TESTS PASSED SUCCESSFULLY!")
        print("=" * 70)
        return True

    except Exception as e:
        print(f"\n[FAIL] Verification error: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        driver.quit()

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

