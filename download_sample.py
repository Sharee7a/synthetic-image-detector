from __future__ import annotations
import argparse, json, time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
ROOT = Path(__file__).resolve().parent
API = 'https://huggingface.co/api/datasets/batgre/CIFAKE/tree/main/CIFAKE/test/{label}?recursive=false&expand=false&limit={limit}'
FILE = 'https://huggingface.co/datasets/batgre/CIFAKE/resolve/main/{path}?download=true'
def get_json(url):
    with urlopen(Request(url, headers={'User-Agent':'SyntheticImageLab/1.0'}), timeout=30) as r: return json.loads(r.read())
def download_sample(count=100, out=ROOT/'data'):
    out.mkdir(parents=True,exist_ok=True)
    manifest={'dataset':'CIFAKE','source':'https://huggingface.co/datasets/batgre/CIFAKE','upstream':'https://github.com/jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images','split':'test','requested_per_class':count,'license':'MIT (as stated by dataset authors)','files':[]}
    for label,folder in [('REAL','real'),('FAKE','synthetic')]:
        dest=out/folder; dest.mkdir(parents=True,exist_ok=True)
        if list(dest.glob('cifake_*.jpg')):
            print(f'{folder}: existing CIFAKE sample found; skipping'); continue
        entries=[e for e in get_json(API.format(label=label,limit=count*3)) if e.get('type')=='file' and e.get('path','').lower().endswith(('.jpg','.jpeg','.png'))]
        if len(entries)<count: raise RuntimeError(f'Only {len(entries)} images listed for {label}, wanted {count}.')
        for i,e in enumerate(entries[:count]):
            rel=e['path']; url=FILE.format(path=quote(rel,safe='/')); target=dest/f'cifake_{folder}_{i:04d}{Path(rel).suffix.lower()}'
            req=Request(url,headers={'User-Agent':'SyntheticImageLab/1.0'})
            for attempt in range(3):
                try:
                    with urlopen(req,timeout=60) as r: payload=r.read()
                    if len(payload)<100: raise RuntimeError(f'Invalid image payload: {rel}')
                    target.write_bytes(payload); manifest['files'].append({'file':str(target.relative_to(out)),'source_path':rel,'bytes':len(payload)}); break
                except (HTTPError,URLError,TimeoutError):
                    if attempt==2: raise
                    time.sleep(attempt+1)
        print(f'{folder}: downloaded {count} images')
    (out/'sample_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Download a small CIFAKE starter sample'); p.add_argument('--count',type=int,default=100); p.add_argument('--out',type=Path,default=ROOT/'data'); a=p.parse_args()
    if a.count<8: raise SystemExit('Use at least 8 images per class.')
    download_sample(a.count,a.out)
