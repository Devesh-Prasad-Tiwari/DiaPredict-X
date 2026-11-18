import re

with open('frontend/pages/cdc_assessment.html', encoding='utf-8') as f:
    html = f.read()

pattern = r'<div class="segmented-control" data-field="([^"]+)">(.*?)</div>'
ctrls = re.findall(pattern, html, re.DOTALL)
print(f'Total segmented controls found: {len(ctrls)}')
for field, content in ctrls:
    no_btn = re.findall(r'<button[^>]*class="[^"]*no[^"]*"[^>]*>', content)
    yes_btn = re.findall(r'<button[^>]*class="[^"]*yes[^"]*"[^>]*>', content)
    hidden = re.findall(r'<input[^>]*id="input_' + field + r'"[^>]*>', html)
    print(f'Field: {field:20s}')
    print('  No btn: ', no_btn[0] if no_btn else 'MISSING')
    print('  Yes btn:', yes_btn[0] if yes_btn else 'MISSING')
    print('  Hidden: ', hidden[0] if hidden else 'MISSING')

