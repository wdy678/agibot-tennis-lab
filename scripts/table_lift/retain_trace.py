"""Compact TL20 hand evidence. Verification runs with NumPy only and no simulator."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

RUN = "20261220-131511Z_EXP-20261220-TL20_retain"
DEFAULT = Path(__file__).resolve().parents[2]/"artifacts/table_lift"/RUN


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(root, name):
    return json.loads((root/name).read_text())


def pack(root):
    """Store all six force channels and ball height at the original 4 kHz, losslessly."""
    rows = load(root, "episodes.json")
    review = load(root, "review.json")
    assert review["episodes_sha"] == sha(root/"episodes.json")
    traces = {}
    for e in rows:
        path = root/e["path"]
        assert sha(path) == e["sha256"]
        with np.load(path, allow_pickle=False) as z:
            traces[e["key"]] = np.column_stack((z["force"], z["ball"][:, 2]))
    with (root/"contact_4khz.npz").open("xb") as stream:
        np.savez_compressed(stream, **traces)
    names = ["episodes.json", "review.json", "force_review.json", "manifest.json",
             "frozen/config.json", "metrics.json", "run.log", "contact_4khz.npz"]
    with (root/"trace_hashes.json").open("x") as stream:
        json.dump({name: sha(root/name) for name in names}, stream, indent=2)
        stream.write("\n")


def timing(forces, domain, command):
    """Compare the four packets that fired the trigger with all intervening frames."""
    ticks = np.arange(command-240, command+1, 80) - int(domain == "S")
    tripod = forces[:, [0, 1, 3]]
    assert np.min(tripod[ticks]) >= .02
    gap = tripod[ticks[0]:ticks[-1]+1]
    contact = (tripod.min(axis=1) >= .02).astype(int)
    # 2.4 s approach prefix, then 2 s to closure. Evaluate permission every 2 ms.
    count = np.cumsum(np.r_[0, contact])
    qualifying = np.flatnonzero(count[200:]-count[:-200] == 200) + 199
    first = qualifying[(qualifying >= 17600) & (qualifying % 8 == 0)][0]
    return int(first), gap.min(axis=0), (gap < .02).sum(axis=0)


def check(root):
    if not __debug__:
        raise RuntimeError("Run without -O. Checks require assertions.")
    for name, digest in load(root, "trace_hashes.json").items():
        assert sha(root/name) == digest, name
    rows = load(root, "episodes.json")
    score = load(root, "metrics.json")
    review = load(root, "review.json")
    force = load(root, "force_review.json")
    manifest = load(root, "manifest.json")
    assert review["episodes_sha"] == force["episodes_sha"] == sha(root/"episodes.json")
    assert manifest["config_sha"] == sha(root/"frozen/config.json")
    cfg = manifest["config"]
    assert cfg["period"] == 80 and cfg["step_s"] == .00025
    assert len(rows) == score["launched"] == score["planned"] == 18 and not score["missing"]
    good = {e["key"] for e in rows[:10] if e["safe_pass"]}
    assert all(j["key"] in good for j in cfg["batches"][0])
    selected = next(mode for mode in ("p17", "r03", "r06", "r09")
                    if all(f"{g}_raw-{mode}_ideal_smoke_B" in good for g in "SP"))
    assert selected == score["selected"]
    jobs = sum(cfg["batches"] + cfg["checks"]["conditional"][selected], [])
    assert [j["key"] for j in jobs] == [e["key"] for e in rows]
    passed = {"S": [], "P": []}
    with np.load(root/"contact_4khz.npz", allow_pickle=False) as data:
        assert len(data.files) == len(rows) and set(data.files) == set(review["episodes"])
        for e in rows:
            key, domain = e["key"], e["domain"]
            raw = data[key]
            assert raw.shape == (e["frames"], 7) and np.isfinite(raw).all()
            assert review["episodes"][key]["safe_pass"] == e["safe_pass"]
            assert abs((raw[-1, 6]-.78)*1000 - e["final_lift_mm"]) < 1e-8
            if e["arm"] == "A":
                assert not raw[:, :6].any()
                continue
            trial = force["trials"][key]
            f = raw[:, [0, 1, 3]]
            np.testing.assert_array_equal(f.max(0), trial["peak_N"])
            if e["hold_s"] == 2:
                np.testing.assert_allclose(f[-8000:].mean(0), trial["hold_mean_N"])
                np.testing.assert_allclose(np.quantile(f[-8000:], .95, axis=0), trial["hold_p95_N"])
            samples = f[np.maximum(0, np.arange(0, len(f), 80)-int(domain == "S"))]
            assert len(samples) == trial["samples"]
            assert (samples > force["range_N"]).sum(axis=0).tolist() == trial["over_range"]
            first, minima, dips = timing(raw, domain, e["controller_lift"])
            assert first == e["lift_start"]
            early = (first-e["controller_lift"])*.25
            losses = int((raw[e["off"]:, :6].sum(axis=1) <= 0).sum())
            assert losses == e["post_off_loss_frames"]
            assert (losses > 0) == ("H_lost" in e["failures"])
            assert (early > 0) == ("G_sample_early" in e["failures"])
            assert e["safe_pass"] == (not e["failures"] and not e["position_exceed"]
                                       and not e["speed_exceed"])
            if early > 0:
                print(key, f"early {early:g} ms, minima (N)", minima.round(5), "dips (frames)", dips)
            if e["profile"] == "raw-"+selected and e["safe_pass"]:
                passed[domain].append(e["bucket"])
    same = [k for k in passed["S"] if k in passed["P"]]
    assert passed == score["passed"] and same == score["matched"]
    assert score["branch"] == ("S" if len(same) == 5 else "M")
    print("Contact subset checked", len(rows), selected, passed, "matched", same)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--pack", action="store_true", help="requires original local raw frames")
    args = parser.parse_args()
    if args.pack:
        pack(args.root)
    check(args.root)
