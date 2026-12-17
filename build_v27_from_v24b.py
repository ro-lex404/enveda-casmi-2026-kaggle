import ast
import base64
import copy
import json
import zlib
from pathlib import Path

ROOT = Path(r"C:\Users\alexe\Desktop\Enveda CASMI 2026 - Molecule ID From Mass Spectra")
SCRATCH = Path(r"C:\Users\alexe\.gemini\antigravity-cli\brain\b1e1098e-dc43-4566-b789-9d4e97034da1\scratch")

V24B_NB = ROOT / "67_casmi26_v24b_v20a_union_v10_4seed_neon17.ipynb"
V24B_META = SCRATCH / "kaggle_push_v24b_v20a_union_v10_4seed_neon17" / "kernel-metadata.json"

nb = copy.deepcopy(json.load(open(V24B_NB, encoding="utf-8")))

# Decode Cell 37 from V24-B (0.541 anchor)
c37 = "".join(nb["cells"][37]["source"])
part = c37.split("_V19_CELL37_Z = ")[1].splitlines()[0].strip().strip("'").strip('"')
dec = zlib.decompress(base64.b64decode(part)).decode("utf-8")

# Upgrade V11-IsomerCross to 4 seeds (0.50 vanilla [0.30 CV + 0.20 final] + 0.50 timsTOF/NP [0.25 CV + 0.25 full_refit])
old_v11_line = "        _v11_ckpts = [(_v11_cv_hits[0], 0.60), (_v11_fn_hits[0], 0.40)] if _v11_fn_hits else [(_v11_cv_hits[0], 1.0)]\n"
new_v11_block = (
    "        _v11_tims_raw = sorted(_ig_glob.glob('/kaggle/input/**/best_v11_tims_*.pt', recursive=True), key=len)\n"
    "        _v11_tims_seen = set()\n"
    "        _v11_tims_hits = [p for p in _v11_tims_raw if not (p.replace('\\\\', '/').rsplit('/', 1)[-1] in _v11_tims_seen or _v11_tims_seen.add(p.replace('\\\\', '/').rsplit('/', 1)[-1]))]\n"
    "        assert len(_v11_tims_hits) >= 2, f'Expected 2 timsTOF/NP V11 ckpts (4-seed), got {_v11_tims_hits}'\n"
    "        _v11_base = [(_v11_cv_hits[0], 0.30), (_v11_fn_hits[0], 0.20)] if _v11_fn_hits else [(_v11_cv_hits[0], 0.50)]\n"
    "        _v11_ckpts = _v11_base + [(_p, 0.50 / len(_v11_tims_hits)) for _p in _v11_tims_hits]\n"
    "        _audit['v11_tims_ckpts'] = [_ig_Path(_p).name for _p in _v11_tims_hits]\n"
)
assert old_v11_line in dec, "old_v11_line anchor not found"
dec = dec.replace(old_v11_line, new_v11_block, 1)

old_tag = "v24b_v20a_union_v10_4seed_neon17"
new_tag = "v27_v24b_v11tims_4seed"
assert f"_TAG = '{old_tag}'" in dec
dec = dec.replace(f"_TAG = '{old_tag}'", f"_TAG = '{new_tag}'", 1)
ast.parse(dec)

b64_v27 = base64.b64encode(zlib.compress(dec.encode("utf-8"), 9)).decode("ascii")
nb["cells"][37]["source"] = (
    "# Cell 37: CASMI26 V27 V24B (0.541) + 4-Seed V11-IsomerCross (0.50 vanilla + 0.50 timsTOF/NP)\n"
    "import base64 as _v19_b64, zlib as _v19_z\n"
    f"_V19_CELL37_Z = '{b64_v27}'\n"
    "exec(compile(_v19_z.decompress(_v19_b64.b64decode(_V19_CELL37_Z)), '<v27>', 'exec'), globals())\n"
).splitlines(keepends=True)

c41 = "".join(nb["cells"][41]["source"])
assert f"C2_MODE = '{old_tag}'" in c41
c41 = c41.replace(f"C2_MODE = '{old_tag}'", f"C2_MODE = '{new_tag}'", 1)
ast.parse(c41)
nb["cells"][41]["source"] = c41.splitlines(keepends=True)

out_nb = ROOT / "72_casmi26_v27_v24b_v11tims_4seed.ipynb"
out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
assert out_nb.stat().st_size < 980_000, f"V27 too large: {out_nb.stat().st_size}"

pdir = SCRATCH / f"kaggle_push_{new_tag}"
pdir.mkdir(parents=True, exist_ok=True)
(pdir / out_nb.name).write_bytes(out_nb.read_bytes())

meta = json.loads(V24B_META.read_text(encoding="utf-8"))
meta.pop("id_no", None)
ds = list(meta.get("dataset_sources", []))
if "rohanalexbimal/casmi26-v11-tims-v1" not in ds:
    ds.append("rohanalexbimal/casmi26-v11-tims-v1")
meta["dataset_sources"] = ds
meta["id"] = "rohanalexbimal/casmi26-v27-v24b-v11tims-4seed"
meta["title"] = "CASMI26 V27 V24B V11Tims 4Seed"
meta["code_file"] = out_nb.name
(pdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

print("[OK]", out_nb.name, round(out_nb.stat().st_size / 1024, 1), "KB")
print("Dataset sources:", [s for s in ds if "rohanalexbimal" in s])
print(f'Push command: kaggle kernels push -p "{pdir}"')