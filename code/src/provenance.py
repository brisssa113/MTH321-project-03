"""Offline integrity checks and computational environment record."""
import hashlib,json,platform,sys
from pathlib import Path
import numpy as np
import scipy
import matplotlib
from output import ROOT,OUT

def run():
    provenance=json.loads((ROOT/'data/provenance.json').read_text())
    for entry in provenance['files']:
        data=(ROOT/'data'/entry['file']).read_bytes()
        actual=hashlib.sha256(data).hexdigest()
        if actual!=entry['sha256']:raise ValueError('Input checksum mismatch: '+entry['file'])
    info={'date':'2026-12-03','python':sys.version,'platform':platform.platform(),
          'numpy':np.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__,
          'seed':20261203,'base_commit':'95505d9b7fa7e36b8dc27c67fe84ee17d366a111'}
    (OUT/'data/environment.json').write_text(json.dumps(info,indent=2))
