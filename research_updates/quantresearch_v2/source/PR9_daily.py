# Single entry point for an existing restored Colab project.
from pathlib import Path
import hashlib
import runpy
P=Path('/content/drive/MyDrive/QuantResearch_AI_V2_Persistent/source')
for name,expected in [
    ('PR8_block2.py','3ec9085cd6b89cd3646f058a5d5e329ec59eadc980f372dd471ee6cc2706ef66'),
    ('PR8_block3.py','dbd7b841adc8b205d0edecc0e5d7d2aadb8ab0b68627d8578388e5e76ee6263e')]:
    path=P/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected, name+' hash mismatch'
    _=runpy.run_path(str(path),run_name='__main__')
