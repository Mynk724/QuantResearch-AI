from pathlib import Path
import hashlib, runpy
P=Path('/content/drive/MyDrive/QuantResearch_AI_V2_Persistent/source')
for name, expected in [('D2_daily.py','54e3340b36fb24e13d27419da9fe78bdf51d9c21905d093034a7613d1c8e5912'),('D5_stock_explorer.py','d7b6f9662cf33b3613b0a95ce9da6c5dbaca473c31c07c4a407325e00878c949')]:
    p=P/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==expected, name+' checksum mismatch'
    _=runpy.run_path(str(p),run_name='__main__')
