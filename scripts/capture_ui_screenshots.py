"""
DiaPredict-X: Automated UI Screenshot Capturing Script
Captures visual artifacts for Phase 16 Integration Report using Headless WebDriver.
"""

import os
import time
from selenium import webdriver
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait, Select
from selenium.webdriver.support import expected_conditions as EC

BASE_URL = "http://127.0.0.1:8000"
OUTPUT_DIR = r"C:\DiaPredict-X\reports\frontend_integration\screenshots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

options = EdgeOptions()
options.add_argument("--headless=new")
options.add_argument("--disable-gpu")
options.add_argument("--window-size=1400,1050")
options.add_argument("--no-sandbox")
options.add_argument("--disable-dev-shm-usage")

driver = webdriver.Edge(options=options)
wait = WebDriverWait(driver, 15)

try:
    print("1. Capturing Homepage (Dual Cards)...")
    driver.get(f"{BASE_URL}/")
    time.sleep(2)
    driver.save_screenshot(os.path.join(OUTPUT_DIR, "homepage_dual_cards.png"))
    print("   Saved homepage_dual_cards.png")

    print("2. Capturing CDC Assessment Form...")
    driver.get(f"{BASE_URL}/cdc/assessment")
    time.sleep(2)
    # Select preset
    preset_select_elem = wait.until(EC.presence_of_element_located((By.ID, "cdcPresetSelector")))
    select = Select(preset_select_elem)
    # Select high-risk preset if available
    options_list = [o.get_attribute("value") for o in select.options if o.get_attribute("value")]
    if options_list:
        select.select_by_value(options_list[0])
        time.sleep(1)
    driver.save_screenshot(os.path.join(OUTPUT_DIR, "cdc_assessment_form.png"))
    print("   Saved cdc_assessment_form.png")

    print("3. Submitting Assessment & Capturing CDC Results...")
    submit_btn = driver.find_element(By.ID, "btnSubmitCDC")
    driver.execute_script("arguments[0].scrollIntoView(true);", submit_btn)
    time.sleep(0.5)
    submit_btn.click()
    # Wait for results page
    wait.until(EC.url_contains("/cdc/results"))
    time.sleep(3) # Wait for Plotly gauge to render
    driver.save_screenshot(os.path.join(OUTPUT_DIR, "cdc_results_view.png"))
    print("   Saved cdc_results_view.png")

    print("4. Capturing CDC Explainability View...")
    driver.get(f"{BASE_URL}/cdc/explainability")
    time.sleep(3) # Wait for SHAP waterfall and LIME bar charts
    driver.save_screenshot(os.path.join(OUTPUT_DIR, "cdc_explainability_view.png"))
    print("   Saved cdc_explainability_view.png")

    print("5. Capturing CDC Simulator View...")
    driver.get(f"{BASE_URL}/cdc/simulator")
    time.sleep(2)
    sim_btn = wait.until(EC.element_to_be_clickable((By.ID, "btnRunCDCSimulation")))
    driver.execute_script("arguments[0].scrollIntoView(true);", sim_btn)
    time.sleep(0.5)
    sim_btn.click()
    time.sleep(3) # Wait for simulation charts
    # Scroll to results
    results_div = driver.find_element(By.ID, "cdcSimResultsSection")
    driver.execute_script("arguments[0].scrollIntoView(true);", results_div)
    time.sleep(1)
    driver.save_screenshot(os.path.join(OUTPUT_DIR, "cdc_simulator_view.png"))
    print("   Saved cdc_simulator_view.png (with simulation results)")

    print("5b. Capturing CDC Recommendations View...")
    driver.get(f"{BASE_URL}/cdc/recommendations")
    time.sleep(2.5)
    driver.save_screenshot(os.path.join(OUTPUT_DIR, "cdc_recommendations_view.png"))
    print("   Saved cdc_recommendations_view.png")

    print("6. Capturing Tabbed History View...")
    driver.get(f"{BASE_URL}/history")
    time.sleep(2)
    cdc_tab = wait.until(EC.element_to_be_clickable((By.ID, "tabBtnCDC")))
    cdc_tab.click()
    time.sleep(2) # Wait for CDC history records
    driver.save_screenshot(os.path.join(OUTPUT_DIR, "history_tabbed_view.png"))
    print("   Saved history_tabbed_view.png")

    print("\n✅ All UI verification screenshots successfully captured!")

finally:
    driver.quit()
