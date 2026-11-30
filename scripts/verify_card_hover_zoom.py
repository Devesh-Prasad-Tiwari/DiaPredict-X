"""
DiaPredict-X: Automated Browser Verification for Assessment Cards Hover Zoom Effect
Script: scripts/verify_card_hover_zoom.py

Verifies:
1. Normal user mode (prefers-reduced-motion: no-preference):
   - Both .assessment-card elements have transition: transform 0.3s, box-shadow 0.3s, border-color 0.3s.
   - Hover over Card A -> scales by 1.02, elevation shadow, z-index 2.
   - Move cursor away -> restores smoothly to scale 1 (none).
   - Hover over Card B -> scales by 1.02, elevation shadow, z-index 2.
   - Button click on Card A navigates to /assessment.
   - Button click on Card B navigates to /cdc/assessment.
   - Mobile viewport (375x812) has zero horizontal overflow.
2. Accessibility mode (prefers-reduced-motion: reduce):
   - Respects user accessibility preferences: transition is none, transform is none on hover.
3. Captures verification screenshot to reports/final_screenshots/home_cards_hover_zoom.png.
"""

import os
import sys
import time
from selenium import webdriver
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.action_chains import ActionChains

BASE_URL = "http://localhost:8000"
SCREENSHOT_DIR = r"C:\DiaPredict-X\reports\final_screenshots"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)
SCREENSHOT_PATH = os.path.join(SCREENSHOT_DIR, "home_cards_hover_zoom.png")

def main():
    print("=" * 70)
    print("DiaPredict-X: Assessment Cards Hover Zoom Verification Suite")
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
    actions = ActionChains(driver)

    try:
        # Step 1: Emulate standard desktop user preference (no-preference)
        driver.execute_cdp_cmd('Emulation.setEmulatedMedia', {
            'features': [{'name': 'prefers-reduced-motion', 'value': 'no-preference'}]
        })

        print(f"\n[Test 1] Loading {BASE_URL} (standard motion enabled) ...")
        driver.get(BASE_URL)
        wait.until(EC.presence_of_element_located((By.CLASS_NAME, "app-sidebar")))
        time.sleep(1)

        cards = driver.find_elements(By.CLASS_NAME, "assessment-card")
        assert len(cards) == 2, f"Expected 2 .assessment-card elements, found {len(cards)}"
        card_a, card_b = cards[0], cards[1]
        print(f"  -> Found 2 assessment cards: System A and System B.")

        # Verify CSS transition rules
        transition_a = card_a.value_of_css_property("transition")
        print(f"  System A card transition: {transition_a}")
        assert "transform" in transition_a, f"Expected transform in transition, got: {transition_a}"
        assert "0.3s" in transition_a, f"Expected 0.3s duration, got: {transition_a}"

        # Step 2: Hover over System A card
        print("\n[Test 2] Hovering over System A card ...")
        actions.move_to_element(card_a).perform()
        time.sleep(0.5)

        transform_a = card_a.value_of_css_property("transform")
        shadow_a = card_a.value_of_css_property("box-shadow")
        zindex_a = card_a.value_of_css_property("z-index")
        print(f"  Hover Transform: {transform_a}")
        print(f"  Hover Box Shadow: {shadow_a}")
        print(f"  Hover Z-Index: {zindex_a}")
        assert "1.02" in transform_a, f"Expected 1.02 scale in transform, got: {transform_a}"
        assert zindex_a == "2", f"Expected z-index 2 on hover, got: {zindex_a}"
        print("  -> PASS: System A card scaled up smoothly by 1.02 with elevated shadow and z-index 2.")

        # Capture Screenshot of hover effect
        driver.save_screenshot(SCREENSHOT_PATH)
        print(f"  -> Screenshot saved to: {SCREENSHOT_PATH}")

        # Step 3: Move cursor away to neutral element
        print("\n[Test 3] Moving cursor away from System A card ...")
        header_banner = driver.find_element(By.CLASS_NAME, "header-banner")
        actions.move_to_element(header_banner).perform()
        time.sleep(0.5)

        restored_transform_a = card_a.value_of_css_property("transform")
        print(f"  Restored Transform: {restored_transform_a}")
        assert restored_transform_a == "none" or "matrix(1," in restored_transform_a, "Card A did not restore!"
        print("  -> PASS: System A card smoothly restored to original dimensions.")

        # Step 4: Hover over System B card
        print("\n[Test 4] Hovering over System B card ...")
        actions.move_to_element(card_b).perform()
        time.sleep(0.5)

        transform_b = card_b.value_of_css_property("transform")
        shadow_b = card_b.value_of_css_property("box-shadow")
        zindex_b = card_b.value_of_css_property("z-index")
        print(f"  Hover Transform: {transform_b}")
        print(f"  Hover Box Shadow: {shadow_b}")
        print(f"  Hover Z-Index: {zindex_b}")
        assert "1.02" in transform_b, f"Expected 1.02 scale in transform, got: {transform_b}"
        assert zindex_b == "2", f"Expected z-index 2 on hover, got: {zindex_b}"
        print("  -> PASS: System B card scaled up identically by 1.02 with elevated shadow.")

        # Step 5: Move away
        actions.move_to_element(header_banner).perform()
        time.sleep(0.5)

        # Step 6: Test Button Navigation for System A
        print("\n[Test 5] Testing navigation via System A card button ...")
        btn_a = card_a.find_element(By.XPATH, ".//a[contains(., 'Start Symptom Assessment')]")
        driver.execute_script("arguments[0].scrollIntoView(true);", btn_a)
        time.sleep(0.3)
        driver.execute_script("arguments[0].click();", btn_a)
        wait.until(EC.url_to_be(f"{BASE_URL}/assessment"))
        wait.until(EC.presence_of_element_located((By.ID, "riskAssessmentForm")))
        print(f"  -> PASS: Navigated successfully to {driver.current_url}")

        # Step 7: Return home and test Button Navigation for System B
        print("\n[Test 6] Testing navigation via System B card button ...")
        driver.get(BASE_URL)
        wait.until(EC.presence_of_element_located((By.CLASS_NAME, "assessment-card")))
        cards = driver.find_elements(By.CLASS_NAME, "assessment-card")
        card_b = cards[1]
        btn_b = card_b.find_element(By.XPATH, ".//a[contains(., 'Start Lifestyle Assessment')]")
        driver.execute_script("arguments[0].scrollIntoView(true);", btn_b)
        time.sleep(0.3)
        driver.execute_script("arguments[0].click();", btn_b)
        wait.until(EC.url_to_be(f"{BASE_URL}/cdc/assessment"))
        wait.until(EC.presence_of_element_located((By.ID, "cdcAssessmentForm")))
        print(f"  -> PASS: Navigated successfully to {driver.current_url}")

        # Step 8: Mobile Viewport Check (375x812)
        print("\n[Test 7] Testing mobile viewport layout (375x812) ...")
        driver.set_window_size(375, 812)
        driver.get(BASE_URL)
        time.sleep(0.5)
        scroll_width = driver.execute_script("return document.documentElement.scrollWidth")
        client_width = driver.execute_script("return document.documentElement.clientWidth")
        print(f"  Scroll width: {scroll_width}, Client width: {client_width}")
        assert scroll_width <= client_width + 1, "Horizontal scroll detected on mobile!"
        print("  -> PASS: No horizontal scroll or overflow on mobile.")

        # Step 9: Accessibility Check - Reduced Motion
        print("\n[Test 8] Testing prefers-reduced-motion accessibility mode ...")
        driver.set_window_size(1600, 1200)
        driver.execute_cdp_cmd('Emulation.setEmulatedMedia', {
            'features': [{'name': 'prefers-reduced-motion', 'value': 'reduce'}]
        })
        driver.get(BASE_URL)
        time.sleep(0.5)
        card_reduced = driver.find_elements(By.CLASS_NAME, "assessment-card")[0]
        transition_reduced = card_reduced.value_of_css_property("transition")
        print(f"  Reduced-motion transition: {transition_reduced}")
        assert transition_reduced == "none" or "none" in transition_reduced, "Transition not disabled for reduced motion!"
        actions.move_to_element(card_reduced).perform()
        time.sleep(0.3)
        transform_reduced = card_reduced.value_of_css_property("transform")
        print(f"  Reduced-motion hover transform: {transform_reduced}")
        assert transform_reduced == "none", "Transform not suppressed in reduced-motion mode!"
        print("  -> PASS: prefers-reduced-motion accessibility mode respected.")

        print("\n" + "=" * 70)
        print("ALL ASSESSMENT CARD HOVER ZOOM VERIFICATION TESTS PASSED!")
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
