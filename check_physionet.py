import requests, re, os
os.makedirs('data/gaitndd', exist_ok=True)
url = 'https://physionet.org/content/gaitndd/1.0.0/'
r = requests.get(url)
print('gaitndd page status:', r.status_code)
files = re.findall(r'href="([^"]+)"', r.text)
txts = [f for f in files if f.endswith('.txt') or 'doc' in f.lower() or 'hea' in f.lower() or 'subject' in f.lower()]
print('Relevant files:', txts[:15])

# Download doc or README if available
for f in ['doc.txt', 'subjects.txt', 'RECORDS']:
    u = f'https://physionet.org/files/gaitndd/1.0.0/{f}'
    res = requests.get(u)
    if res.status_code == 200:
        with open(f'data/gaitndd/{f}', 'wb') as fp:
            fp.write(res.content)
        print(f'Downloaded {f} ({len(res.content)} bytes)')
    else:
        print(f'{f} not found: {res.status_code}')
