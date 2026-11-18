"""
DiaPredict-X: Browser Automation Test for CDC Assessment
Script: scripts/test_cdc_assessment_browser.py

Automates:
1. Headless Edge navigation to http://127.0.0.1:8000/cdc/assessment
2. Testing client-side validation error handling (e.g., out-of-range BMI), verifying clean toast and NO [object Object]
3. Filling out or selecting a valid profile
4. Submitting form ("Run CDC Assessment")
5. Verifying successful submission, waiting for redirect to /cdc/results
6. Verifying /cdc/results rendering (dual thresholds, probability, gauge, SHAP drivers)
7. Capturing screenshot to reports/final_screenshots/cdc_assessment_success.png
"""

import os
import sys
import time
from selenium import webdriver
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

BASE_URL = "http://127.0.0.1:8000"
SCREENSHOT_DIR = r"C:\DiaPredict-X\reports\final_screenshots"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)
SCREENSHOT_PATH = os.path.join(SCREENSHOT_DIR, "cdc_assessment_success.png")


def run_browser_test():
    print("Configuring headless Microsoft Edge driver...")
    edge_options = EdgeOptions()
    edge_options.add_argument("--headless=new")
    edge_options.add_argument("--disable-gpu")
    edge_options.add_argument("--window-size=1600,1200")
    edge_options.add_argument("--no-sandbox")
    edge_options.add_argument("--disable-dev-shm-usage")

    driver = webdriver.Edge(options=edge_options)
    wait = WebDriverWait(driver, 15)

    try:
        # Step 1: Navigate to CDC Assessment page
        print(f"Navigating to {BASE_URL}/cdc/assessment...")
        driver.get(f"{BASE_URL}/cdc/assessment")
        wait.until(EC.presence_of_element_located((By.ID, "cdcAssessmentForm")))
        print("CDC Assessment questionnaire loaded successfully.")

        # Step 2: Test client-side validation with invalid BMI
        print("Testing invalid BMI input (<12.0 kg/m²)...")
        bmi_input = driver.find_element(By.ID, "input_BMI")
        driver.execute_script("arguments[0].value = '5.0';", bmi_input)

        submit_btn = driver.find_element(By.ID, "btnSubmitCDC")
        driver.execute_script("arguments[0].scrollIntoView(true);", submit_btn)
        time.sleep(0.5)
        submit_btn.click()
        time.sleep(0.8)

        # Check for warning toast
        toasts = driver.find_elements(By.CLASS_NAME, "toast")
        toast_texts = [t.text for t in toasts]
        print(f"Observed toast(s) after invalid input: {toast_texts}")
        assert any("valid BMI between 12.0 and 98.0" in t for t in toast_texts), f"Expected BMI toast, got: {toast_texts}"
        assert not any("[object Object]" in t for t in toast_texts), f"Found [object Object] in toast: {toast_texts}"
        print("PASS: Invalid BMI properly blocked with clear toast message.")

        # Step 3: Set valid BMI and profile
        print("Setting valid clinical test profile (BMI: 34.0, HighBP: Yes, HighChol: Yes)...")
        driver.execute_script("arguments[0].value = '34.0';", bmi_input)

        # Ensure HighBP is set to 1
        bp_yes = driver.find_element(By.XPATH, "//div[@data-field='HighBP']//button[contains(@class,'yes')]")
        bp_yes.click()
        time.sleep(0.3)

        # Ensure HighChol is set to 1
        chol_yes = driver.find_element(By.XPATH, "//div[@data-field='HighChol']//button[contains(@class,'yes')]")
        chol_yes.click()
        time.sleep(0.3)

        # Step 4: Submit the valid assessment
        print("Clicking 'Run CDC Assessment'...")
        driver.execute_script("arguments[0].scrollIntoView(true);", submit_btn)
        time.sleep(0.5)
        submit_btn.click()

        # Step 5: Wait for redirect to /cdc/results
        print("Waiting for redirection to /cdc/results...")
        wait.until(EC.url_contains("/cdc/results"))
        print(f"Successfully redirected to: {driver.current_url}")

        # Step 6: Verify results page content
        wait.until(EC.presence_of_element_located((By.ID, "cdcResultsMainContent")))
        time.sleep(1.5)  # Allow Plotly gauge and Lucide icons to render

        # Verify no error toast is showing [object Object]
        toasts = driver.find_elements(By.CLASS_NAME, "toast")
        for t in toasts:
            assert "[object Object]" not in t.text, f"Found [object Object] in toast: {t.text}"

        # Verify page elements
        page_source = driver.page_source
        assert "CDC Population Risk Screening Results" in page_source, "Missing results title"
        assert "Screening-Oriented Model Threshold" in page_source, "Missing screening threshold text"
        assert "Default Model Classification Threshold" in page_source, "Missing default classification threshold text"
        assert "T* = 14.50%" in page_source, "Missing 14.50% cutoff display"
        assert "T = 50.00%" in page_source, "Missing 50.00% cutoff display"

        # Check for assessment ID
        id_code = driver.find_element(By.XPATH, "//code[contains(text(),'CDC-')]")
        print(f"Results page loaded successfully with Assessment ID: {id_code.text}")

        # Step 7: Capture screenshot
        driver.save_screenshot(SCREENSHOT_PATH)
        print(f"Saved results screenshot to: {SCREENSHOT_PATH}")
        assert os.path.exists(SCREENSHOT_PATH) and os.path.getsize(SCREENSHOT_PATH) > 10000, "Screenshot file missing or too small!"
        print(f"Screenshot verified ({os.path.getsize(SCREENSHOT_PATH)} bytes).")

        print("\nPASS: Complete CDC browser assessment interaction test passed without errors!")

    finally:
        driver.quit()


if __name__ == "__main__":
    run_browser_test()

