"""
DiaPredict-X: Verification of Canonical Localhost URLs
Script: scripts/verify_localhost_urls.py

Verifies:
1. http://localhost:8000/ opens DiaPredict-X Homepage.
2. http://localhost:8000/assessment opens Symptom Assessment.
3. http://localhost:8000/simulator opens Symptom Simulator.
4. http://localhost:8000/cdc/assessment opens CDC Questionnaire.
5. http://localhost:8000/cdc/simulator opens CDC Simulator.
6. http://localhost:8000/docs opens DiaPredict-X API Docs (Swagger UI).
"""

import sys
import time
from selenium import webdriver
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

BASE_URL = "http://localhost:8000"

URLS_TO_TEST = [
    (f"{BASE_URL}/", "DiaPredict-X | Dual-Model Diabetes Risk Assessment Platform", "card"),
    (f"{BASE_URL}/assessment", "Risk Assessment | DiaPredict-X", "card"),
    (f"{BASE_URL}/simulator", "What-If Simulator | DiaPredict-X", "card"),
    (f"{BASE_URL}/cdc/assessment", "CDC Lifestyle Assessment | DiaPredict-X", "card"),
    (f"{BASE_URL}/cdc/simulator", "CDC What-If Simulator | DiaPredict-X", "card"),
    (f"{BASE_URL}/docs", "DiaPredict-X API - Swagger UI", "swagger-ui"),
]

FOREIGN_TERMS = [
    "Surveillance Scene Discovery",
    "Scene Discovery",
    "Activity Groups Review",
    "sih26187",
]

def main():
    print("=" * 70)
    print("DiaPredict-X: Canonical Localhost URL Verification Suite")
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

    all_passed = True

    try:
        for url, expected_title, check_selector in URLS_TO_TEST:
            print(f"\nTesting URL: {url} ...")
            driver.get(url)
            time.sleep(0.5)

            # Check title
            actual_title = driver.title
            print(f"  Title: {actual_title}")
            assert expected_title.lower() in actual_title.lower(), f"Expected '{expected_title}' in '{actual_title}'"

            # Check foreign strings
            body_text = driver.find_element(By.TAG_NAME, "body").text
            for term in FOREIGN_TERMS:
                assert term.lower() not in actual_title.lower(), f"Foreign term '{term}' in title!"
                assert term.lower() not in body_text.lower(), f"Foreign term '{term}' in body!"

            # Check presence of key selector
            wait.until(EC.presence_of_element_located((By.CLASS_NAME, check_selector)))

            print(f"  -> PASS: {url} verified successfully!")

        print("\n" + "=" * 70)
        print("ALL 6 LOCALHOST CANONICAL URLS VERIFIED SUCCESSFULLY!")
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
