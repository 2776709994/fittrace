from fittrace import *
from urllib.request import urlopen, Request

UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36'
for name, expected in read(Path('sources.json')).items():
    path = Path('raw') / name
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        data = path.read_bytes()
    else:
        req = Request(BASE + name, headers={'User-Agent': UA, 'Accept': 'text/plain,*/*'})
        data = urlopen(req, timeout=45).read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('SHA-256 mismatch for ' + name)
    if not path.exists():
        path.write_bytes(data)
    print(name, 'OK')
