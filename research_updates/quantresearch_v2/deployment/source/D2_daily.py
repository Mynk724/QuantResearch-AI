from pathlib import Path
import hashlib, runpy
P=Path('/content/drive/MyDrive/QuantResearch_AI_V2_Persistent/source')
for name, expected in [('PR9_daily.py','5958080219c8464837076471aa5589a1455cdf088bac57c9418f1282d01f653b'),('D2_backend.py','9264f9ed35c30597d7c6e62ddaf9fb8766cb223de8326a7be0f08016e9c0ef3d')]:
    p=P/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==expected, name+' checksum mismatch'
    _=runpy.run_path(str(p),run_name='__main__')
