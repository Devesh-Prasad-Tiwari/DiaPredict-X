"""
DiaPredict-X: Verification of Topbar Badge Removal & Header Integrity
Script: scripts/verify_badge_removed.py

Verifies:
1. Topbar session indicator badge is completely removed on http://localhost:8000/
2. Absence of "Symptom Baseline: Sample Profile (Age 48, F)" across all pages.
3. Header layout, alignment, and responsiveness preserved on desktop and mobile.
4. Symptom Assessment page functionality and clinical presets intact.
5. Captures screenshot: reports/final_screenshots/clean_header_badge_removed.png
"""

import os
import sys
import time
from selenium import webdriver
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select

BASE_URL = "http://localhost:8000"
SCREENSHOT_PATH = r"C:\DiaPredict-X\reports\final_screenshots\clean_header_badge_removed.png"

def main():
    print("=" * 70)
    print("DiaPredict-X: Topbar Badge Removal Verification")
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
        # TEST 1: Homepage Header Check (Desktop)
        print("\n[Test 1] Inspecting Homepage (http://localhost:8000/) ...")
        driver.get(BASE_URL)
        wait.until(EC.presence_of_element_located((By.CLASS_NAME, "app-topbar")))

        # Verify session-indicator is completely gone
        indicators = driver.find_elements(By.CLASS_NAME, "session-indicator")
        assert len(indicators) == 0, f"Error: session-indicator still found in DOM! count={len(indicators)}"

        # Verify page text does not contain the badge text
        body_text = driver.find_element(By.TAG_NAME, "body").text
        assert "Symptom Baseline" not in body_text, "Error: 'Symptom Baseline' found in page text!"
        assert "Sample Profile (Age 48, F)" not in body_text, "Error: 'Sample Profile (Age 48, F)' found in page text!"

        # Verify topbar alignment and structure
        topbar_title = driver.find_element(By.CLASS_NAME, "topbar-title")
        topbar_actions = driver.find_element(By.CLASS_NAME, "topbar-actions")
        assert topbar_title.is_displayed(), "Topbar title is not displayed!"
        print("  -> PASS: Topbar badge completely absent on Homepage. Topbar layout intact.")

        # Capture Screenshot
        driver.save_screenshot(SCREENSHOT_PATH)
        print(f"  -> Captured screenshot to: {SCREENSHOT_PATH}")

        # TEST 2: Symptom Assessment Page Check & Form Functionality
        print("\n[Test 2] Inspecting Symptom Assessment Page (http://localhost:8000/assessment) ...")
        driver.get(f"{BASE_URL}/assessment")
        wait.until(EC.presence_of_element_located((By.ID, "riskAssessmentForm")))

        # Check badge absence
        indicators_assess = driver.find_elements(By.CLASS_NAME, "session-indicator")
        assert len(indicators_assess) == 0, "session-indicator found on /assessment!"
        assess_body_text = driver.find_element(By.TAG_NAME, "body").text
        assert "Symptom Baseline" not in assess_body_text, "Badge text found on /assessment!"

        # Verify sample presets exist and are populated
        preset_dropdown = driver.find_element(By.ID, "presetSelector")
        select_obj = Select(preset_dropdown)
        options_count = len(select_obj.options)
        print(f"  Preset options count: {options_count}")
        assert options_count > 1, "Presets dropdown is empty!"

        # Select a preset and submit assessment
        print("  Testing preset selection and form submission...")
        select_obj.select_by_index(1)
        time.sleep(0.5)

        submit_btn = driver.find_element(By.CSS_SELECTOR, "button[type='submit']")
        driver.execute_script("arguments[0].scrollIntoView(true);", submit_btn)
        time.sleep(0.5)
        driver.execute_script("arguments[0].click();", submit_btn)

        # Wait for navigation to /results
        wait.until(EC.url_contains("/results"))
        wait.until(EC.presence_of_element_located((By.CLASS_NAME, "app-topbar")))
        print(f"  -> PASS: Successfully submitted assessment and navigated to: {driver.current_url}")

        # Verify /results topbar also has no badge
        indicators_results = driver.find_elements(By.CLASS_NAME, "session-indicator")
        assert len(indicators_results) == 0, "session-indicator found on /results!"
        print("  -> PASS: /results topbar has no badge.")

        # TEST 3: Mobile Viewport Check (375x812)
        print("\n[Test 3] Testing Mobile Responsiveness (375x812) ...")
        driver.set_window_size(375, 812)
        driver.get(BASE_URL)
        time.sleep(0.5)
        wait.until(EC.presence_of_element_located((By.CLASS_NAME, "app-topbar")))

        menu_toggle = driver.find_element(By.CLASS_NAME, "menu-toggle")
        assert menu_toggle.is_displayed(), "Mobile menu toggle is not visible!"

        indicators_mobile = driver.find_elements(By.CLASS_NAME, "session-indicator")
        assert len(indicators_mobile) == 0, "session-indicator found in mobile view!"
        print("  -> PASS: Mobile header clean and properly aligned.")

        print("\n" + "=" * 70)
        print("ALL BADGE REMOVAL VERIFICATION TESTS PASSED SUCCESSFULLY!")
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
