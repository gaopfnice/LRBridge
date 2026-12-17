"""Unmodified Boltz prediction; omit downloading the unused small-molecule affinity model."""
from pathlib import Path
import sys,hashlib,json
import boltz.main as engine
def structure_assets(cache):
 cache=Path(cache);assert (cache/'boltz2_conf.ckpt').is_file() and (cache/'mols').is_dir()
 expected='090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1';h=hashlib.sha256()
 with (cache/'boltz2_conf.ckpt').open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 assert h.hexdigest()==expected
 # The requested protein-only prediction does not use boltz2_aff.ckpt. The
 # official structure model, complete molecule cache, MSA and inference options
 # remain unchanged. Never install a dummy checkpoint or change model layers.
engine.download_boltz2=structure_assets
if __name__=='__main__':engine.cli()
