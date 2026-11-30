import glob

META_BLOCK = """  <meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate">
  <meta http-equiv="Pragma" content="no-cache">
  <meta http-equiv="Expires" content="0">"""

files = glob.glob('frontend/**/*.html', recursive=True)
updated = 0
for f in files:
    with open(f, 'r', encoding='utf-8') as fp:
        content = fp.read()
    if 'http-equiv="Cache-Control"' in content:
        print(f"Already present in {f}")
        continue
    target = '<meta name="viewport" content="width=device-width, initial-scale=1.0">'
    if target in content:
        new_content = content.replace(target, target + '\n' + META_BLOCK)
        with open(f, 'w', encoding='utf-8') as fp:
            fp.write(new_content)
        print(f"Updated {f}")
        updated += 1
    else:
        print(f"Target not found in {f}")

print(f"Total updated: {updated} of {len(files)} files.")

