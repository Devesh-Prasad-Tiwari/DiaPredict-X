"""
Automated Verification Script for Questionnaire Information (ⓘ) Buttons & Tooltips
DiaPredict-X System A & System B
"""
import os
import sys
import time
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

BASE_URL = "http://localhost:8000"
SCREENSHOT_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "final_screenshots", "tooltips")
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

def create_driver(width=1280, height=800):
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument(f"--window-size={width},{height}")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    driver = webdriver.Chrome(options=opts)
    driver.set_page_load_timeout(30)
    return driver

def test_system_a_tooltips():
    print("\n--- Testing System A: Symptom-Based Risk Assessment (/assessment) ---")
    driver = create_driver(1280, 800)
    try:
        driver.get(f"{BASE_URL}/assessment")
        WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.ID, "riskAssessmentForm")))

        # 1. Count info buttons
        buttons = driver.find_elements(By.CSS_SELECTOR, ".info-btn")
        print(f"Found {len(buttons)} .info-btn elements in System A questionnaire.")
        assert len(buttons) == 16, f"Expected 16 info buttons, found {len(buttons)}"

        # 2. Check each button has data-tooltip and svg
        for i, btn in enumerate(buttons):
            tip = btn.get_attribute("data-tooltip")
            svg = btn.find_elements(By.TAG_NAME, "svg")
            assert tip and len(tip.strip()) > 10, f"Button {i} missing valid data-tooltip: {tip}"
            assert len(svg) == 1, f"Button {i} missing svg icon"
        print("All 16 buttons possess non-empty medical tooltips and SVG icons.")

        # 3. Test Hover on Age button (first button)
        actions = ActionChains(driver)
        first_btn = buttons[0]
        actions.move_to_element(first_btn).perform()
        time.sleep(0.4)

        tooltip = driver.find_element(By.ID, "clinicalInfoTooltip")
        assert "visible" in tooltip.get_attribute("class"), "Tooltip should be visible on hover"
        tooltip_text = tooltip.text
        print(f"Hovered over first icon: Tooltip text = '{tooltip_text}'")
        assert "chronological age" in tooltip_text.lower(), f"Unexpected tooltip text: {tooltip_text}"

        # Capture hover screenshot
        driver.save_screenshot(os.path.join(SCREENSHOT_DIR, "system_a_hover_desktop.png"))
        print("Saved screenshot: system_a_hover_desktop.png")

        # 4. Test Mouse Out hides tooltip
        header = driver.find_element(By.TAG_NAME, "h1")
        actions.move_to_element(header).perform()
        time.sleep(0.4)
        assert "visible" not in tooltip.get_attribute("class"), "Tooltip should hide on mouseout"
        print("Mouseout successfully hid the tooltip.")

        # 5. Test Keyboard Focus & Escape
        first_btn.send_keys(Keys.TAB)  # focus first button
        driver.execute_script("arguments[0].focus();", first_btn)
        time.sleep(0.3)
        assert "visible" in tooltip.get_attribute("class"), "Tooltip should show on focus"
        print("Keyboard focus displayed tooltip.")

        # Send Escape key
        actions.send_keys(Keys.ESCAPE).perform()
        time.sleep(0.3)
        assert "visible" not in tooltip.get_attribute("class"), "Tooltip should hide on Escape"
        print("Escape key dismissed tooltip.")

        # 6. Test Form Submission Integrity (clicking info button doesn't submit, submit button works)
        first_btn.click()
        time.sleep(0.2)
        assert driver.current_url.endswith("/assessment"), "Clicking info button should not submit form"
        
        # Test preset loading
        preset_selector = driver.find_element(By.ID, "presetSelector")
        driver.execute_script("arguments[0].value = arguments[0].options[1].value; arguments[0].dispatchEvent(new Event('change'));", preset_selector)
        time.sleep(0.3)
        print("Preset loaded cleanly with info buttons present.")

        print("System A Tooltip Tests: ALL PASSED.")
    finally:
        driver.quit()

def test_system_b_tooltips():
    print("\n--- Testing System B: CDC Lifestyle-Based Risk Assessment (/cdc/assessment) ---")
    driver = create_driver(1280, 800)
    try:
        driver.get(f"{BASE_URL}/cdc/assessment")
        WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.ID, "cdcAssessmentForm")))

        # 1. Count info buttons
        buttons = driver.find_elements(By.CSS_SELECTOR, ".info-btn")
        print(f"Found {len(buttons)} .info-btn elements in System B questionnaire.")
        assert len(buttons) == 21, f"Expected 21 info buttons, found {len(buttons)}"

        # 2. Check each button has data-tooltip and svg
        for i, btn in enumerate(buttons):
            tip = btn.get_attribute("data-tooltip")
            svg = btn.find_elements(By.TAG_NAME, "svg")
            assert tip and len(tip.strip()) > 10, f"Button {i} missing valid data-tooltip: {tip}"
            assert len(svg) == 1, f"Button {i} missing svg icon"
        print("All 21 buttons possess non-empty medical tooltips and SVG icons.")

        # 3. Test Hover on HighBP button
        actions = ActionChains(driver)
        highbp_btn = buttons[0]
        actions.move_to_element(highbp_btn).perform()
        time.sleep(0.4)

        tooltip = driver.find_element(By.ID, "clinicalInfoTooltip")
        assert "visible" in tooltip.get_attribute("class"), "Tooltip should be visible on hover"
        print(f"Hovered HighBP: Tooltip text = '{tooltip.text}'")
        assert "hypertension" in tooltip.text.lower()

        driver.save_screenshot(os.path.join(SCREENSHOT_DIR, "system_b_hover_highbp.png"))
        print("Saved screenshot: system_b_hover_highbp.png")

        # 4. Test Hover on BMI button (beside calculate BMI button)
        bmi_btn = None
        for btn in buttons:
            if "body mass index" in btn.get_attribute("data-tooltip").lower():
                bmi_btn = btn
                break
        assert bmi_btn is not None, "Could not find BMI info button"
        actions.move_to_element(bmi_btn).perform()
        time.sleep(0.4)
        assert "visible" in tooltip.get_attribute("class")
        print(f"Hovered BMI: Tooltip text = '{tooltip.text}'")
        driver.save_screenshot(os.path.join(SCREENSHOT_DIR, "system_b_hover_bmi.png"))

        # 5. Verify Calculate BMI modal still works alongside info button
        calc_btn = driver.find_element(By.ID, "btnOpenBMICalc")
        calc_btn.click()
        time.sleep(0.4)
        modal = driver.find_element(By.ID, "bmiCalcModal")
        assert modal.is_displayed(), "BMI Calculator modal should open when clicking Calculate BMI button"
        print("BMI Calculator popup opened cleanly alongside the info button.")
        
        # Close BMI calculator
        close_btn = driver.find_element(By.ID, "btnCloseBMICalc")
        close_btn.click()
        time.sleep(0.3)

        print("System B Tooltip Tests: ALL PASSED.")
    finally:
        driver.quit()

def test_mobile_responsive_tooltips():
    print("\n--- Testing Mobile Viewport (375x667) ---")
    driver = create_driver(375, 667)
    try:
        driver.get(f"{BASE_URL}/assessment")
        WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.ID, "riskAssessmentForm")))

        buttons = driver.find_elements(By.CSS_SELECTOR, ".info-btn")
        # Tap on the first info button
        first_btn = buttons[0]
        first_btn.click()
        time.sleep(0.4)

        tooltip = driver.find_element(By.ID, "clinicalInfoTooltip")
        assert "visible" in tooltip.get_attribute("class"), "Tooltip should be visible on tap"

        # Check bounds: tooltip should not be off-screen
        rect = driver.execute_script("return arguments[0].getBoundingClientRect();", tooltip)
        print(f"Mobile Tooltip Bounds: left={rect['left']}, right={rect['right']}, width={rect['width']}")
        assert rect["left"] >= 0, f"Tooltip left clipped: {rect['left']}"
        assert rect["right"] <= 375 + 5, f"Tooltip right clipped: {rect['right']}"

        driver.save_screenshot(os.path.join(SCREENSHOT_DIR, "system_a_mobile_tap.png"))
        print("Saved screenshot: system_a_mobile_tap.png")

        # Tap outside dismisses tooltip
        body = driver.find_element(By.TAG_NAME, "h1")
        body.click()
        time.sleep(0.3)
        assert "visible" not in tooltip.get_attribute("class"), "Tooltip should dismiss when tapping outside"
        print("Tapping outside dismissed tooltip on mobile.")

        print("Mobile Responsive Tests: ALL PASSED.")
    finally:
        driver.quit()

if __name__ == "__main__":
    test_system_a_tooltips()
    test_system_b_tooltips()
    test_mobile_responsive_tooltips()
    print("\n>>> ALL QUESTIONNAIRE TOOLTIP VERIFICATION TESTS PASSED SUCCESSFULLY! <<<")

