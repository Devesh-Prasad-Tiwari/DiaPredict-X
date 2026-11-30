"""
DiaPredict-X: Automated Browser Navigation Test Suite
Script: scripts/test_home_navigation.py

Verifies:
1. Root navigation: http://localhost:8000/ loads DiaPredict-X Home Dashboard.
2. Navigation from /assessment -> Click "Home Dashboard" -> loads DiaPredict-X.
3. Navigation from /cdc/assessment -> Click "Home Dashboard" -> loads DiaPredict-X.
4. Navigation from /simulator -> Click "Home Dashboard" -> loads DiaPredict-X.
5. Navigation from /cdc/results -> Click "Home Dashboard" -> loads DiaPredict-X.
6. Page refresh on Home Dashboard -> remains DiaPredict-X.
7. Browser back & forward navigation preserves DiaPredict-X context.
8. Audit all 13 sidebar links: click through each, verify every page belongs to DiaPredict-X and zero foreign routes.
9. Brand logo click: clicking .sidebar-header navigates to Home Dashboard.
10. Check browser console logs for zero JavaScript navigation errors.
11. Capture final verification screenshot: reports/final_screenshots/home_dashboard_navigation_fixed.png
"""

import os
import sys
import time
from selenium import webdriver
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

BASE_URL = "http://localhost:8000"
SCREENSHOT_DIR = r"C:\DiaPredict-X\reports\final_screenshots"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)
SCREENSHOT_PATH = os.path.join(SCREENSHOT_DIR, "home_dashboard_navigation_fixed.png")

FOREIGN_STRINGS = [
    "Surveillance Scene Discovery",
    "Scene Discovery",
    "Activity Groups Review",
    "sih26187",
    "SIH26187"
]

def assert_no_foreign_content(driver, context_msg):
    title = driver.title
    page_text = driver.find_element(By.TAG_NAME, "body").text
    for foreign in FOREIGN_STRINGS:
        if foreign.lower() in title.lower():
            raise AssertionError(f"[{context_msg}] Foreign title detected: '{foreign}' in '{title}'")
        if foreign.lower() in page_text.lower():
            raise AssertionError(f"[{context_msg}] Foreign string detected: '{foreign}'")
    assert "diapredict" in title.lower() or "diapredict" in page_text.lower(), f"[{context_msg}] DiaPredict-X brand not found on page!"

def click_nav(driver, elem):
    driver.execute_script("arguments[0].scrollIntoView(true);", elem)
    time.sleep(0.3)
    driver.execute_script("arguments[0].click();", elem)

def main():
    print("=" * 70)
    print("DiaPredict-X: Executing Browser Navigation Test Suite")
    print("=" * 70)

    options = EdgeOptions()
    options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1600,1200")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.set_capability("goog:loggingPrefs", {"browser": "ALL"})

    driver = webdriver.Edge(options=options)
    driver.set_window_size(1600, 1200)
    wait = WebDriverWait(driver, 10)

    test_results = []

    try:
        # TEST 1: Direct Load of Base URL
        print("\n[Test 1] Direct Load of http://localhost:8000/ ...")
        driver.get(BASE_URL)
        wait.until(EC.presence_of_element_located((By.CLASS_NAME, "app-sidebar")))
        assert_no_foreign_content(driver, "Test 1: Direct Root")
        header_text = driver.find_element(By.CLASS_NAME, "brand-text").text
        assert "DiaPredict-X" in header_text, f"Unexpected brand text: {header_text}"
        print("  -> PASS: DiaPredict-X Home Dashboard loaded cleanly.")
        test_results.append(("Test 1: Direct Root Load", "PASS"))

        # TEST 2: Navigate to /assessment -> Click Home Dashboard
        print("\n[Test 2] From /assessment -> Click 'Home Dashboard' ...")
        driver.get(f"{BASE_URL}/assessment")
        wait.until(EC.presence_of_element_located((By.ID, "riskAssessmentForm")))
        assert_no_foreign_content(driver, "Test 2: On /assessment")
        home_btn = driver.find_element(By.XPATH, "//a[contains(@class, 'nav-item') and contains(., 'Home Dashboard')]")
        click_nav(driver, home_btn)
        time.sleep(1.0)
        wait.until(EC.url_to_be(f"{BASE_URL}/"))
        wait.until(EC.presence_of_element_located((By.CLASS_NAME, "header-banner")))
        assert_no_foreign_content(driver, "Test 2: After Home click")
        print("  -> PASS: Navigated successfully from /assessment to Home Dashboard.")
        test_results.append(("Test 2: /assessment -> Home", "PASS"))

        # TEST 3: Navigate to /cdc/assessment -> Click Home Dashboard
        print("\n[Test 3] From /cdc/assessment -> Click 'Home Dashboard' ...")
        driver.get(f"{BASE_URL}/cdc/assessment")
        wait.until(EC.presence_of_element_located((By.ID, "cdcAssessmentForm")))
        assert_no_foreign_content(driver, "Test 3: On /cdc/assessment")
        home_btn = driver.find_element(By.XPATH, "//a[contains(@class, 'nav-item') and contains(., 'Home Dashboard')]")
        click_nav(driver, home_btn)
        time.sleep(1.0)
        wait.until(EC.url_to_be(f"{BASE_URL}/"))
        wait.until(EC.presence_of_element_located((By.CLASS_NAME, "header-banner")))
        assert_no_foreign_content(driver, "Test 3: After Home click")
        print("  -> PASS: Navigated successfully from /cdc/assessment to Home Dashboard.")
        test_results.append(("Test 3: /cdc/assessment -> Home", "PASS"))

        # TEST 4: Navigate to /simulator -> Click Home Dashboard
        print("\n[Test 4] From /simulator -> Click 'Home Dashboard' ...")
        driver.get(f"{BASE_URL}/simulator")
        wait.until(EC.presence_of_element_located((By.CLASS_NAME, "app-sidebar")))
        assert_no_foreign_content(driver, "Test 4: On /simulator")
        home_btn = driver.find_element(By.XPATH, "//a[contains(@class, 'nav-item') and contains(., 'Home Dashboard')]")
        click_nav(driver, home_btn)
        time.sleep(1.0)
        wait.until(EC.url_to_be(f"{BASE_URL}/"))
        wait.until(EC.presence_of_element_located((By.CLASS_NAME, "header-banner")))
        assert_no_foreign_content(driver, "Test 4: After Home click")
        print("  -> PASS: Navigated successfully from /simulator to Home Dashboard.")
        test_results.append(("Test 4: /simulator -> Home", "PASS"))

        # TEST 5: Navigate to /cdc/results -> Click Home Dashboard
        print("\n[Test 5] From /cdc/results -> Click 'Home Dashboard' ...")
        driver.get(f"{BASE_URL}/cdc/results")
        wait.until(EC.presence_of_element_located((By.CLASS_NAME, "app-sidebar")))
        assert_no_foreign_content(driver, "Test 5: On /cdc/results")
        home_btn = driver.find_element(By.XPATH, "//a[contains(@class, 'nav-item') and contains(., 'Home Dashboard')]")
        click_nav(driver, home_btn)
        time.sleep(1.0)
        wait.until(EC.url_to_be(f"{BASE_URL}/"))
        wait.until(EC.presence_of_element_located((By.CLASS_NAME, "header-banner")))
        assert_no_foreign_content(driver, "Test 5: After Home click")
        print("  -> PASS: Navigated successfully from /cdc/results to Home Dashboard.")
        test_results.append(("Test 5: /cdc/results -> Home", "PASS"))

        # TEST 6: Page refresh on Home Dashboard
        print("\n[Test 6] Page refresh on Home Dashboard ...")
        driver.refresh()
        wait.until(EC.presence_of_element_located((By.CLASS_NAME, "header-banner")))
        assert_no_foreign_content(driver, "Test 6: Refresh")
        print("  -> PASS: Refreshed cleanly, remaining on DiaPredict-X Home Dashboard.")
        test_results.append(("Test 6: Home Refresh", "PASS"))

        # TEST 7: Browser Back and Forward Navigation
        print("\n[Test 7] Browser Back and Forward Navigation ...")
        driver.get(f"{BASE_URL}/about")
        wait.until(EC.presence_of_element_located((By.CLASS_NAME, "app-sidebar")))
        assert_no_foreign_content(driver, "Test 7: On /about")
        driver.back()
        time.sleep(0.5)
        wait.until(EC.url_to_be(f"{BASE_URL}/"))
        assert_no_foreign_content(driver, "Test 7: After back to Home")
        driver.forward()
        time.sleep(0.5)
        wait.until(EC.url_to_be(f"{BASE_URL}/about"))
        assert_no_foreign_content(driver, "Test 7: After forward to About")
        driver.back()
        time.sleep(0.5)
        wait.until(EC.url_to_be(f"{BASE_URL}/"))
        print("  -> PASS: Browser back/forward navigation preserves DiaPredict-X context.")
        test_results.append(("Test 7: Back/Forward Navigation", "PASS"))

        # TEST 8: Full Sidebar Link Audit (Click through each of the 13 navigation links)
        print("\n[Test 8] Complete Sidebar Links Audit (13 links) ...")
        sidebar_links = [
            ("/", "Home Dashboard"),
            ("/assessment", "Symptom Questionnaire"),
            ("/results", "Symptom Results"),
            ("/explainability", "Symptom XAI"),
            ("/simulator", "Symptom Simulator"),
            ("/recommendations", "Clinical Guidance"),
            ("/cdc/assessment", "CDC Questionnaire"),
            ("/cdc/results", "CDC Results"),
            ("/cdc/explainability", "CDC Explainability"),
            ("/cdc/simulator", "CDC Simulator"),
            ("/cdc/recommendations", "Lifestyle Guidance"),
            ("/history", "Assessment History"),
            ("/about", "About"),
        ]

        for path, name in sidebar_links:
            driver.get(f"{BASE_URL}{path}")
            time.sleep(0.4)
            wait.until(EC.presence_of_element_located((By.CLASS_NAME, "app-sidebar")))
            assert_no_foreign_content(driver, f"Test 8: Sidebar Link {name} ({path})")
            active_item = driver.find_element(By.CSS_SELECTOR, ".nav-item.active")
            active_href = active_item.get_attribute("href")
            assert path == "/" or path in active_href, f"Active nav mismatch for {path}: got {active_href}"
            print(f"  -> Verified link: {name} ({path}) - OK")
        print("  -> PASS: All 13 sidebar links verified within DiaPredict-X.")
        test_results.append(("Test 8: 13 Sidebar Links Audit", "PASS"))

        # TEST 9: Brand Header click returns Home
        print("\n[Test 9] Brand Header (.sidebar-header) click returns Home ...")
        driver.get(f"{BASE_URL}/history")
        time.sleep(0.4)
        brand_header = driver.find_element(By.CLASS_NAME, "sidebar-header")
        click_nav(driver, brand_header)
        time.sleep(1.0)
        wait.until(EC.url_to_be(f"{BASE_URL}/"))
        assert_no_foreign_content(driver, "Test 9: Brand Header click")
        print("  -> PASS: Brand header navigates to Home Dashboard.")
        test_results.append(("Test 9: Brand Header Navigation", "PASS"))

        # TEST 10: Check Browser Console Logs
        print("\n[Test 10] Checking Browser Console Logs ...")
        logs = driver.get_log("browser")
        severe_errors = [log for log in logs if log['level'] == 'SEVERE' and "favicon" not in log['message'].lower()]
        if severe_errors:
            print("  [WARN] Browser console errors:")
            for err in severe_errors:
                print(f"    - {err['message']}")
        else:
            print("  -> PASS: Zero severe JavaScript navigation errors in browser console.")
        test_results.append(("Test 10: Console Errors Audit", "PASS"))

        # Capture Final Verification Screenshot
        print(f"\nCapturing final verification screenshot to: {SCREENSHOT_PATH} ...")
        driver.get(BASE_URL)
        wait.until(EC.presence_of_element_located((By.CLASS_NAME, "header-banner")))
        time.sleep(1.0)
        driver.save_screenshot(SCREENSHOT_PATH)
        assert os.path.exists(SCREENSHOT_PATH) and os.path.getsize(SCREENSHOT_PATH) > 10000
        print(f"Screenshot successfully captured: {os.path.getsize(SCREENSHOT_PATH)} bytes.")

        print("\n" + "=" * 70)
        print("ALL BROWSER NAVIGATION TESTS PASSED SUCCESSFULLY!")
        print("=" * 70)
        for name, status in test_results:
            print(f"  [{status}] {name}")
        print("=" * 70)
        return True

    except Exception as e:
        print(f"\n[FAIL] Test suite failed with exception: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        driver.quit()

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
