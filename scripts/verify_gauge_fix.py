"""
DiaPredict-X: Probability Gauge Indicator Comprehensive Verification Suite
Script: scripts/verify_gauge_fix.py
"""

import os
import sys
import re
import math
import time
from selenium import webdriver
from selenium.webdriver.edge.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

BASE_URL = "http://localhost:8000"
SCREENSHOT_DIR = r"C:\DiaPredict-X\reports\final_screenshots\gauge"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

def parse_svg_path_first_point(d_str):
    """Extracts (x, y) from SVG path string like 'M-75.35,-75.35A...'"""
    match = re.search(r'M\s*([-\d.e+]+)[,\s]+([-\d.e+]+)', d_str, re.IGNORECASE)
    if match:
        return float(match.group(1)), float(match.group(2))
    return None, None

def calculate_angle_degrees(x, y):
    """
    In Plotly semicircle gauge, center is (0, 0), top is -y, right is +x, left is -x.
    Angle runs from 180 deg (left, x < 0, y = 0) down to 0 deg (right, x > 0, y = 0).
    theta = atan2(-y, x) in degrees.
    """
    rad = math.atan2(-y, x)
    deg = math.degrees(rad)
    if deg < 0:
        deg += 360
    return deg

def main():
    print("=" * 75)
    print("DIAPREDICT-X: PROBABILITY GAUGE INDICATOR VERIFICATION SUITE")
    print("=" * 75)

    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--window-size=1400,1000")
    opts.add_argument("--no-sandbox")

    driver = webdriver.Edge(options=opts)
    wait = WebDriverWait(driver, 10)

    all_passed = True
    results_summary = []

    try:
        # Pre-seed session so /results doesn't redirect to empty state
        driver.get(f"{BASE_URL}/")
        time.sleep(0.5)

        test_cases = [
            {"val_pct": 0, "prob": 0.0, "label": "0% (Extreme Left)", "expected_deg": 180.0, "tol": 3.0},
            {"val_pct": 10, "prob": 0.10, "label": "10% Position", "expected_deg": 162.0, "tol": 3.0},
            {"val_pct": 25, "prob": 0.25, "label": "25% (One-Quarter)", "expected_deg": 135.0, "tol": 3.0},
            {"val_pct": 50, "prob": 0.50, "label": "50% (Midpoint)", "expected_deg": 90.0, "tol": 3.0},
            {"val_pct": 75, "prob": 0.75, "label": "75% (Three-Quarters)", "expected_deg": 45.0, "tol": 3.0},
            {"val_pct": 83, "prob": 0.83, "label": "83% (User Specified Example)", "expected_deg": 30.6, "tol": 3.0},
            {"val_pct": 90, "prob": 0.90, "label": "90% Position", "expected_deg": 18.0, "tol": 3.0},
            {"val_pct": 100, "prob": 1.00, "label": "100% (Extreme Right)", "expected_deg": 0.0, "tol": 3.0},
        ]

        print(f"\n--- PART 1: CONTROLLED BENCHMARK VALUE TESTING ({len(test_cases)} CASES) ---")

        for tc in test_cases:
            val_pct = tc["val_pct"]
            prob = tc["prob"]
            label = tc["label"]
            expected_deg = tc["expected_deg"]
            tol = tc["tol"]

            # Set session storage with active prediction
            driver.execute_script(f"""
              sessionStorage.setItem("diapredict_inputs", JSON.stringify({{
                "Age": 50, "Gender": "Female", "Polyuria": "Yes", "Polydipsia": "Yes"
              }}));
              sessionStorage.setItem("diapredict_prediction", JSON.stringify({{
                "probability": {prob},
                "probability_pct": {float(val_pct)},
                "prediction_label": "{'Positive' if val_pct >= 50 else 'Negative'}",
                "assessment_id": "TEST-GAUGE-{val_pct}PCT"
              }}));
            """)

            driver.get(f"{BASE_URL}/results")
            time.sleep(0.8)

            # 1. Verify Displayed Text
            number_el = driver.find_element(By.CSS_SELECTOR, "#gaugeChartContainer text.numbers, #gaugeChartContainer g.numbers text")
            displayed_text = number_el.text.strip()
            expected_text = f"{val_pct}%"
            text_match = displayed_text == expected_text

            # 2. Locate the Red Indicator Threshold Path
            paths = driver.find_elements(By.CSS_SELECTOR, "#gaugeChartContainer path")
            indicator_path = None
            for p in paths:
                style = p.get_attribute("style") or ""
                stroke = p.get_attribute("stroke") or ""
                if "220, 38, 38" in style or stroke.lower() == "#dc2626":
                    indicator_path = p
                    break

            assert indicator_path is not None, f"Red indicator path not found for {label}!"

            d_attr = indicator_path.get_attribute("d") or ""
            x, y = parse_svg_path_first_point(d_attr)
            assert x is not None and y is not None, f"Failed to parse path coordinates for {label}!"

            actual_deg = calculate_angle_degrees(x, y)
            deg_diff = abs(actual_deg - expected_deg)
            # Handle angle wraparound near 0/360
            if deg_diff > 180:
                deg_diff = abs(deg_diff - 360)

            angle_match = deg_diff <= tol

            # Save screenshot
            shot_file = f"gauge_{val_pct}pct.png"
            shot_path = os.path.join(SCREENSHOT_DIR, shot_file)
            driver.save_screenshot(shot_path)

            status = "PASS" if (text_match and angle_match) else "FAIL"
            if status == "FAIL":
                all_passed = False

            results_summary.append({
                "pct": val_pct,
                "displayed_text": displayed_text,
                "expected_text": expected_text,
                "x": round(x, 2),
                "y": round(y, 2),
                "actual_deg": round(actual_deg, 1),
                "expected_deg": round(expected_deg, 1),
                "deg_diff": round(deg_diff, 2),
                "status": status
            })

            print(f"[{status}] {label:30} | Text: '{displayed_text}' (Exp: '{expected_text}') | (x={x:6.2f}, y={y:6.2f}) -> Angle: {actual_deg:5.1f}° (Exp: {expected_deg:5.1f}°, Diff: {deg_diff:.2f}°)")

        # --- PART 2: REAL MODEL INFERENCE INTEGRATION TEST ---
        print("\n--- PART 2: REAL MODEL INFERENCE INTEGRATION TEST ---")
        driver.get(f"{BASE_URL}/assessment")
        wait.until(EC.presence_of_element_located((By.ID, "riskAssessmentForm")))

        # Submit typical patient profile
        driver.execute_script("""
          const setV = (id, val) => {
            const el = document.getElementById(id);
            if (el) { el.value = val; el.dispatchEvent(new Event('change')); }
          };
          setV('Age', '52');
          setV('Gender', 'Male');
          setV('Polyuria', 'Yes');
          setV('Polydipsia', 'Yes');
          setV('sudden_weight_loss', 'Yes');
          setV('weakness', 'Yes');
          setV('Polyphagia', 'Yes');
          setV('visual_blurring', 'Yes');
          setV('Obesity', 'Yes');
        """)
        time.sleep(0.5)

        submit_btn = driver.find_element(By.CSS_SELECTOR, "#riskAssessmentForm button[type='submit']")
        driver.execute_script("arguments[0].scrollIntoView(true);", submit_btn)
        time.sleep(0.2)
        submit_btn.click()

        wait.until(EC.url_contains("/results"))
        time.sleep(1.5)

        # Inspect real model gauge on /results
        number_el = driver.find_element(By.CSS_SELECTOR, "#gaugeChartContainer text.numbers, #gaugeChartContainer g.numbers text")
        real_text = number_el.text.strip()
        real_pct = float(real_text.replace("%", "").strip())

        paths = driver.find_elements(By.CSS_SELECTOR, "#gaugeChartContainer path")
        real_indicator = None
        for p in paths:
            style = p.get_attribute("style") or ""
            stroke = p.get_attribute("stroke") or ""
            if "220, 38, 38" in style or stroke.lower() == "#dc2626":
                real_indicator = p
                break

        assert real_indicator is not None, "Red indicator not found for real model prediction!"
        rx, ry = parse_svg_path_first_point(real_indicator.get_attribute("d"))
        real_actual_deg = calculate_angle_degrees(rx, ry)
        real_expected_deg = 180.0 - (real_pct / 100.0) * 180.0
        real_deg_diff = abs(real_actual_deg - real_expected_deg)
        if real_deg_diff > 180:
            real_deg_diff = abs(real_deg_diff - 360)

        real_pass = real_deg_diff <= 3.0
        print(f"[{'PASS' if real_pass else 'FAIL'}] Real Model Inference Result: Displayed {real_text} | (x={rx:6.2f}, y={ry:6.2f}) -> Angle: {real_actual_deg:5.1f}° (Exp: {real_expected_deg:5.1f}°, Diff: {real_deg_diff:.2f}°)")

        real_shot = os.path.join(SCREENSHOT_DIR, "real_model_inference_gauge.png")
        driver.save_screenshot(real_shot)
        print(f"       Saved real inference screenshot to: {real_shot}")

        print("\n" + "=" * 75)
        if all_passed and real_pass:
            print("ALL GAUGE VERIFICATION TESTS PASSED SUCCESSFULLY (100% PASS RATE)!")
        else:
            print("SOME GAUGE VERIFICATION TESTS FAILED!")
        print("=" * 75)

    finally:
        driver.quit()

if __name__ == "__main__":
    main()
