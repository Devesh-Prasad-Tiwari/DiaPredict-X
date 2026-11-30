import time
import os
from selenium import webdriver
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.common.by import By

options = EdgeOptions()
options.add_argument('--headless=new')
options.add_argument('--disable-gpu')
options.add_argument('--window-size=1440,1100')
driver = webdriver.Edge(options=options)
try:
    driver.get('http://localhost:8000/assessment')
    time.sleep(2)
    driver.execute_script("""
        document.querySelectorAll('.segment-btn.yes').forEach(b => b.click());
    """)
    time.sleep(0.5)
    submit_btn = driver.find_element(By.CSS_SELECTOR, "button[type='submit']")
    driver.execute_script('arguments[0].scrollIntoView(true);', submit_btn)
    time.sleep(0.5)
    submit_btn.click()
    time.sleep(3)
    driver.save_screenshot(r'C:\DiaPredict-X\reports\final_screenshots\03_symptom_results.png')
    print('Updated 03_symptom_results.png successfully!')
finally:
    driver.quit()

