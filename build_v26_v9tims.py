import ast
import base64
import copy
import json
import zlib
from pathlib import Path

ROOT = Path(r"C:\Users\alexe\Desktop\Enveda CASMI 2026 - Molecule ID From Mass Spectra")
SCRATCH = Path(r"C:\Users\alexe\.gemini\antigravity-cli\brain\b1e1098e-dc43-4566-b789-9d4e97034da1\scratch")

V25B_NB = ROOT / "69_casmi26_v25b_v24b_dreamsv2_2seed.ipynb"
V25B_META = SCRATCH / "kaggle_push_v25b_v24b_dreamsv2_2seed" / "kernel-metadata.json"

nb = copy.deepcopy(json.load(open(V25B_NB, encoding="utf-8")))

# Decode Cell 37
c37 = "".join(nb["cells"][37]["source"])
part = c37.split("_V19_CELL37_Z = ")[1].splitlines()[0].strip().strip("'").strip('"')
dec = zlib.decompress(base64.b64decode(part)).decode("utf-8")

# 1. Resolve vanilla + timsTOF/NP V9 checkpoints with basename deduplication
old_v10_audit = "        _audit['n_v11_seeds'] = len(_v11_ckpts)\n"
new_v9_setup = (
    "        _audit['n_v11_seeds'] = len(_v11_ckpts)\n"
    "        _v9_cv_hits = sorted(_ig_glob.glob('/kaggle/input/**/best_validation_v9_fwdfrag.pt', recursive=True))\n"
    "        _v9_tims_raw = sorted(_ig_glob.glob('/kaggle/input/**/best_v9_tims_*.pt', recursive=True), key=len)\n"
    "        _v9_tims_seen = set()\n"
    "        _v9_tims_hits = [p for p in _v9_tims_raw if not (p.replace('\\\\', '/').rsplit('/', 1)[-1] in _v9_tims_seen or _v9_tims_seen.add(p.replace('\\\\', '/').rsplit('/', 1)[-1]))]\n"
    "        assert len(_v9_tims_hits) >= 2, f'Expected 2 timsTOF/NP V9 ckpts (4-seed), got {_v9_tims_hits}'\n"
    "        _v9_base = [_v9_hits[0]] + ([_v9_cv_hits[0]] if _v9_cv_hits else [])\n"
    "        _v9_ckpts = [(_p, 0.50 / len(_v9_base)) for _p in _v9_base] + [(_p, 0.50 / len(_v9_tims_hits)) for _p in _v9_tims_hits]\n"
    "        _audit['n_v9_seeds'] = len(_v9_ckpts)\n"
    "        _audit['v9_tims_ckpts'] = [_ig_Path(_p).name for _p in _v9_tims_hits]\n"
)
assert old_v10_audit in dec, "old_v10_audit anchor not found"
dec = dec.replace(old_v10_audit, new_v9_setup, 1)

# 2. Wrap Section 3B V9 scoring loop over all _v9_ckpts (0.50 vanilla + 0.50 timsTOF/NP)
lines = dec.splitlines()
i0 = next(i for i, l in enumerate(lines) if "_v9ck = _ig_torch.load(_v9_hits[0]" in l)
i1 = next(i for i, l in enumerate(lines) if i > i0 and "del _v9net, _v9ck" in l)
end_idx = i1 + 2 if (i1 + 1 < len(lines) and "empty_cache" in lines[i1 + 1]) else i1 + 1

base_indent = lines[i0][: len(lines[i0]) - len(lines[i0].lstrip())]
block = lines[i0:end_idx]

old_assign = "_v9_out[_mid] = {_s: (float(_sc9_tot[_i] / _nsp9) if _vg[_i] else None) for _i, _s in enumerate(_cs)}"
assert any(old_assign in bl for bl in block), "old_assign not found in V9 block"

new_block = [
    f"{base_indent}_v9_accum = {{}}",
    f"{base_indent}for _v9_p, _v9_w in _v9_ckpts:",
]
for bl in block:
    bl2 = bl.replace("_v9_hits[0]", "_v9_p")
    if old_assign in bl2:
        ind = bl2[: len(bl2) - len(bl2.lstrip())]
        bl2 = (
            f"{ind}_acc9 = _v9_accum.setdefault(_mid, {{}})\n"
            f"{ind}for _i, _s in enumerate(_cs):\n"
            f"{ind}    if _vg[_i]:\n"
            f"{ind}        _acc9[_s] = _acc9.get(_s, 0.0) + _v9_w * float(_sc9_tot[_i] / _nsp9)\n"
            f"{ind}    elif _s not in _acc9:\n"
            f"{ind}        _acc9[_s] = None"
        )
    new_block.append("    " + bl2)
new_block.append(f"{base_indent}_v9_out = _v9_accum")

lines[i0:end_idx] = new_block
dec = "\n".join(lines) + "\n"
assert "_TAG = 'v25b_v24b_dreamsv2_2seed'" in dec
dec = dec.replace("_TAG = 'v25b_v24b_dreamsv2_2seed'", "_TAG = 'v26_v25b_v9tims_4seed'", 1)
ast.parse(dec)

b64_v26 = base64.b64encode(zlib.compress(dec.encode("utf-8"), 9)).decode("ascii")
nb["cells"][37]["source"] = (
    "# Cell 37: CASMI26 V26 V25B + 4-Seed V9-FwdFrag (0.50 vanilla + 0.50 timsTOF/NP)\n"
    "import base64 as _v19_b64, zlib as _v19_z\n"
    f"_V19_CELL37_Z = '{b64_v26}'\n"
    "exec(compile(_v19_z.decompress(_v19_b64.b64decode(_V19_CELL37_Z)), '<v26>', 'exec'), globals())\n"
).splitlines(keepends=True)

c41 = "".join(nb["cells"][41]["source"])
assert "C2_MODE = 'v25b_v24b_dreamsv2_2seed'" in c41
c41 = c41.replace("C2_MODE = 'v25b_v24b_dreamsv2_2seed'", "C2_MODE = 'v26_v25b_v9tims_4seed'", 1)
ast.parse(c41)
nb["cells"][41]["source"] = c41.splitlines(keepends=True)

(SCRATCH / "v26_cell37_dec.py").write_text(dec, encoding="utf-8")

out_nb = ROOT / "71_casmi26_v26_v25b_v9tims_4seed.ipynb"
out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
assert out_nb.stat().st_size < 980_000, f"V26 too large: {out_nb.stat().st_size}"

pdir = SCRATCH / "kaggle_push_v26_v25b_v9tims_4seed"
pdir.mkdir(parents=True, exist_ok=True)
(pdir / out_nb.name).write_bytes(out_nb.read_bytes())

meta = json.loads(V25B_META.read_text(encoding="utf-8"))
meta.pop("id_no", None)
ds = list(meta.get("dataset_sources", []))
for slug in ("rohanalexbimal/casmi26-dreams-v2", "rohanalexbimal/casmi26-v9-tims-v1"):
    if slug not in ds:
        ds.append(slug)
meta["dataset_sources"] = ds
meta["id"] = "rohanalexbimal/casmi26-v26-v25b-v9tims-4seed"
meta["title"] = "CASMI26 V26 V25B V9Tims 4Seed"
meta["code_file"] = out_nb.name
(pdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

print("[OK]", out_nb.name, round(out_nb.stat().st_size / 1024, 1), "KB")
print("Dataset sources:", [s for s in ds if "rohanalexbimal" in s])
print(f'Push command: kaggle kernels push -p "{pdir}"')
