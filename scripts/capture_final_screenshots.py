"""
DiaPredict-X: Phase 17 Final Screenshot Capture Suite
Module: scripts/capture_final_screenshots.py

Captures 10 high-resolution screenshots of the DiaPredict-X web application
using Headless Edge WebDriver:
1.  01_homepage.png
2.  02_symptom_assessment.png
3.  03_symptom_results.png
4.  04_cdc_assessment.png
5.  05_cdc_results.png
6.  06_shap_explanations.png
7.  07_lime_explanations.png
8.  08_what_if_simulator.png
9.  09_recommendations_dashboard.png
10. 10_assessment_history.png
"""

import os
import sys
import time
from selenium import webdriver
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait, Select
from selenium.webdriver.support import expected_conditions as EC

BASE_URL = "http://127.0.0.1:8000"
OUTPUT_DIR = r"C:\DiaPredict-X\reports\final_screenshots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

options = EdgeOptions()
options.add_argument("--headless=new")
options.add_argument("--disable-gpu")
options.add_argument("--window-size=1440,1100")
options.add_argument("--no-sandbox")
options.add_argument("--disable-dev-shm-usage")

driver = webdriver.Edge(options=options)
wait = WebDriverWait(driver, 15)

try:
    print("=" * 70)
    print("📸 CAPTURING FINAL AUDIT SCREENSHOTS (10 PAGES)")
    print("=" * 70)

    # 1. Homepage
    print("[1/10] Capturing 01_homepage.png...")
    driver.get(f"{BASE_URL}/")
    time.sleep(2)
    driver.save_screenshot(os.path.join(OUTPUT_DIR, "01_homepage.png"))
    print("       Saved 01_homepage.png")

    # 2. Symptom Assessment
    print("[2/10] Capturing 02_symptom_assessment.png...")
    driver.get(f"{BASE_URL}/assessment")
    time.sleep(2)
    driver.save_screenshot(os.path.join(OUTPUT_DIR, "02_symptom_assessment.png"))
    print("       Saved 02_symptom_assessment.png")

    # 3. Symptom Results
    print("[3/10] Submitting Symptom Assessment & Capturing 03_symptom_results.png...")
    # Fill high risk symptoms
    try:
        driver.execute_script("""
            const setVal = (id, val) => {
                const el = document.getElementById(id);
                if (el) { el.value = val; el.dispatchEvent(new Event('change')); }
            };
            setVal('Age', '54');
            setVal('Gender', 'Male');
            setVal('Polyuria', 'Yes');
            setVal('Polydipsia', 'Yes');
            setVal('sudden_weight_loss', 'Yes');
            setVal('weakness', 'Yes');
            setVal('visual_blurring', 'Yes');
            setVal('Obesity', 'Yes');
        """)
        time.sleep(1)
        sub_btn = driver.find_element(By.ID, "btnSubmitAssessment")
        driver.execute_script("arguments[0].scrollIntoView(true);", sub_btn)
        time.sleep(0.5)
        sub_btn.click()
        wait.until(EC.url_contains("/results"))
        time.sleep(2.5)
    except Exception as e:
        print(f"       Note on submit: {e}, loading directly...")
        driver.get(f"{BASE_URL}/results")
        time.sleep(2)
    driver.save_screenshot(os.path.join(OUTPUT_DIR, "03_symptom_results.png"))
    print("       Saved 03_symptom_results.png")

    # 4. CDC Assessment
    print("[4/10] Capturing 04_cdc_assessment.png...")
    driver.get(f"{BASE_URL}/cdc/assessment")
    time.sleep(2)
    preset_elem = wait.until(EC.presence_of_element_located((By.ID, "cdcPresetSelector")))
    select = Select(preset_elem)
    opts = [o.get_attribute("value") for o in select.options if o.get_attribute("value")]
    if opts:
        select.select_by_value(opts[0])
        time.sleep(1)
    driver.save_screenshot(os.path.join(OUTPUT_DIR, "04_cdc_assessment.png"))
    print("       Saved 04_cdc_assessment.png")

    # 5. CDC Results
    print("[5/10] Submitting CDC Assessment & Capturing 05_cdc_results.png...")
    submit_cdc = driver.find_element(By.ID, "btnSubmitCDC")
    driver.execute_script("arguments[0].scrollIntoView(true);", submit_cdc)
    time.sleep(0.5)
    submit_cdc.click()
    wait.until(EC.url_contains("/cdc/results"))
    time.sleep(3)
    driver.save_screenshot(os.path.join(OUTPUT_DIR, "05_cdc_results.png"))
    print("       Saved 05_cdc_results.png")

    # 6. SHAP Explanations
    print("[6/10] Capturing 06_shap_explanations.png...")
    driver.get(f"{BASE_URL}/cdc/explainability")
    time.sleep(3)
    driver.save_screenshot(os.path.join(OUTPUT_DIR, "06_shap_explanations.png"))
    print("       Saved 06_shap_explanations.png")

    # 7. LIME Explanations
    print("[7/10] Capturing 07_lime_explanations.png (scrolled to LIME Surrogate section)...")
    try:
        lime_elem = driver.find_element(By.ID, "limeContainer") or driver.find_element(By.ID, "limeSection")
        driver.execute_script("arguments[0].scrollIntoView(true);", lime_elem)
        time.sleep(1)
    except Exception:
        # Scroll halfway down
        driver.execute_script("window.scrollTo(0, 600);")
        time.sleep(1)
    driver.save_screenshot(os.path.join(OUTPUT_DIR, "07_lime_explanations.png"))
    print("       Saved 07_lime_explanations.png")

    # 8. What-If Simulator
    print("[8/10] Capturing 08_what_if_simulator.png...")
    driver.get(f"{BASE_URL}/cdc/simulator")
    time.sleep(2)
    sim_btn = wait.until(EC.element_to_be_clickable((By.ID, "btnRunCDCSimulation")))
    driver.execute_script("arguments[0].scrollIntoView(true);", sim_btn)
    time.sleep(0.5)
    sim_btn.click()
    time.sleep(3)
    try:
        res_sec = driver.find_element(By.ID, "cdcSimResultsSection")
        driver.execute_script("arguments[0].scrollIntoView(true);", res_sec)
        time.sleep(1)
    except Exception:
        pass
    driver.save_screenshot(os.path.join(OUTPUT_DIR, "08_what_if_simulator.png"))
    print("       Saved 08_what_if_simulator.png")

    # 9. Recommendations Dashboard
    print("[9/10] Capturing 09_recommendations_dashboard.png...")
    driver.get(f"{BASE_URL}/cdc/recommendations")
    time.sleep(2.5)
    driver.save_screenshot(os.path.join(OUTPUT_DIR, "09_recommendations_dashboard.png"))
    print("       Saved 09_recommendations_dashboard.png")

    # 10. Assessment History
    print("[10/10] Capturing 10_assessment_history.png (Tabbed View)...")
    driver.get(f"{BASE_URL}/history")
    time.sleep(2)
    tab_cdc = wait.until(EC.element_to_be_clickable((By.ID, "tabBtnCDC")))
    tab_cdc.click()
    time.sleep(2)
    driver.save_screenshot(os.path.join(OUTPUT_DIR, "10_assessment_history.png"))
    print("       Saved 10_assessment_history.png")

    print("=" * 70)
    print("🎉 ALL 10 SCREENSHOTS CAPTURED SUCCESSFULLY IN reports/final_screenshots/!")
    print("=" * 70)

finally:
    driver.quit()

