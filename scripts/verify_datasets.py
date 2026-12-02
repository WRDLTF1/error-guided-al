"""Check locally extracted paper datasets without loading their solution arrays."""
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/'configs/datasets.json').read_text())
missing=[];bad=[]
for relative,info in manifest.items():
    path=ROOT/relative
    if not path.is_file():missing.append(relative);continue
    if hashlib.sha256(path.read_bytes()).hexdigest()!=info['sha256']:bad.append(relative)
print(json.dumps({'verified':len(manifest)-len(missing)-len(bad),'missing':missing,'mismatched':bad},indent=2))
sys.exit(1 if bad or missing else 0)
