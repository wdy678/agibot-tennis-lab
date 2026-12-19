"""Pack or restore only the four immutable TL11/TL13 center traces, no simulation."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT/"data"/"table_lift"
CASES = {"S": "20261218-010439Z_EXP-20261218-TL11_slew",
         "P": "20261219-012133Z_EXP-20261219-TL13_physx"}


def verify(path, expected, zipped=False):
    with (gzip.open if zipped else open)(path,"rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest() != expected:
            raise ValueError(f"Digest mismatch in {path}")


def copy_once(src,dst,digest,pack):
    if dst.exists():
        verify(dst,digest,pack)
        return
    dst.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as temp:
        tmp = Path(temp)/"trace"
        if pack:
            with src.open("rb") as f, gzip.GzipFile(str(tmp),"wb",compresslevel=5,mtime=0) as g:
                shutil.copyfileobj(f,g,1<<20)
        else:
            with gzip.open(src,"rb") as f, tmp.open("xb") as g:
                shutil.copyfileobj(f,g,1<<20)
        verify(tmp,digest,pack)
        os.link(tmp,dst)  # atomic, fails closed if a local trace already exists


def main(pack=False):
    for domain, run in CASES.items():
        folder = ROOT/"artifacts"/"table_lift"/run
        episodes = json.loads((folder/"episodes.json").read_text())
        for arm in "AB":
            key = f"{domain}_smoke_{arm}"
            row, = [r for r in episodes if r["key"] == key]
            name = f"S/ZL_smoke_{arm}.npz" if domain == "S" else f"{key}.npz"
            if row["path"] != name:
                raise ValueError("Unexpected archive layout")
            path = folder/name
            zipped = ARCHIVE/(key+".npz.gz")
            src,dst = (path,zipped) if pack else (zipped,path)
            copy_once(src,dst,row["sha256"],pack)
            print(key,"sha256 OK",dst.stat().st_size)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack",action="store_true",help="create archives from original local files")
    main(parser.parse_args().pack)
