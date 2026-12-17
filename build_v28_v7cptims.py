import argparse
import ast
import base64
import copy
import json
import zlib
from pathlib import Path

ROOT = Path(r"C:\Users\alexe\Desktop\Enveda CASMI 2026 - Molecule ID From Mass Spectra")
SCRATCH = Path(r"C:\Users\alexe\.gemini\antigravity-cli\brain\b1e1098e-dc43-4566-b789-9d4e97034da1\scratch")

BASES = {
    "v27_v26": (
        ROOT / "72_casmi26_v27_v26_v11tims_4seed.ipynb",
        SCRATCH / "kaggle_push_v27_v26_v11tims_4seed" / "kernel-metadata.json",
        "v27_v26_v11tims_4seed",
        "v28_v27_v7cptims_4seed",
        "73_casmi26_v28_v27_v7cptims_4seed.ipynb",
        "rohanalexbimal/casmi26-v28-v27-v7cptims-4seed",
        "CASMI26 V28 V27 V7CPTims 4Seed",
    ),
    "v27_v25b": (
        ROOT / "72_casmi26_v27_v25b_v11tims_4seed.ipynb",
        SCRATCH / "kaggle_push_v27_v25b_v11tims_4seed" / "kernel-metadata.json",
        "v27_v25b_v11tims_4seed",
        "v28_v27_v7cptims_4seed",
        "73_casmi26_v28_v27_v7cptims_4seed.ipynb",
        "rohanalexbimal/casmi26-v28-v27-v7cptims-4seed",
        "CASMI26 V28 V27 V7CPTims 4Seed",
    ),
    "v26": (
        ROOT / "71_casmi26_v26_v25b_v9tims_4seed.ipynb",
        SCRATCH / "kaggle_push_v26_v25b_v9tims_4seed" / "kernel-metadata.json",
        "v26_v25b_v9tims_4seed",
        "v28_v26_v7cptims_4seed",
        "73_casmi26_v28_v26_v7cptims_4seed.ipynb",
        "rohanalexbimal/casmi26-v28-v26-v7cptims-4seed",
        "CASMI26 V28 V26 V7CPTims 4Seed",
    ),
    "v25b": (
        ROOT / "69_casmi26_v25b_v24b_dreamsv2_2seed.ipynb",
        SCRATCH / "kaggle_push_v25b_v24b_dreamsv2_2seed" / "kernel-metadata.json",
        "v25b_v24b_dreamsv2_2seed",
        "v28_v25b_v7cptims_4seed",
        "73_casmi26_v28_v25b_v7cptims_4seed.ipynb",
        "rohanalexbimal/casmi26-v28-v25b-v7cptims-4seed",
        "CASMI26 V28 V25B V7CPTims 4Seed",
    ),
}

parser = argparse.ArgumentParser()
parser.add_argument("--base", choices=list(BASES.keys()), default="v27_v26", help="Parent notebook branch")
args = parser.parse_args()

base_nb, base_meta, old_tag, new_tag, out_name, slug_id, title = BASES[args.base]
nb = copy.deepcopy(json.load(open(base_nb, encoding="utf-8")))

# Decode Cell 37
c37 = "".join(nb["cells"][37]["source"])
part = c37.split("_V19_CELL37_Z = ")[1].splitlines()[0].strip().strip("'").strip('"')
dec = zlib.decompress(base64.b64decode(part)).decode("utf-8")

# 1. Resolve vanilla + timsTOF/NP V7-CrossPhys checkpoints with basename deduplication
old_cp_glob = "        _cp_hits = sorted(_ig_glob.glob('/kaggle/input/**/final_crossphys.pt', recursive=True))\n"
new_cp_glob = (
    "        _cp_hits = sorted(_ig_glob.glob('/kaggle/input/**/final_crossphys.pt', recursive=True))\n"
    "        _cp_cv_hits = sorted(_ig_glob.glob('/kaggle/input/**/best_validation_crossphys.pt', recursive=True))\n"
    "        _cp_tims_raw = sorted(_ig_glob.glob('/kaggle/input/**/best_v7_cp_tims_*.pt', recursive=True), key=len)\n"
    "        _cp_tims_seen = set()\n"
    "        _cp_tims_hits = [p for p in _cp_tims_raw if not (p.replace('\\\\', '/').rsplit('/', 1)[-1] in _cp_tims_seen or _cp_tims_seen.add(p.replace('\\\\', '/').rsplit('/', 1)[-1]))]\n"
    "        assert len(_cp_tims_hits) >= 2, f'Expected 2 timsTOF/NP V7-CrossPhys ckpts, got {_cp_tims_hits}'\n"
    "        _cp_base = [_cp_hits[0]] + ([_cp_cv_hits[0]] if _cp_cv_hits else [])\n"
    "        _cp_ckpts = [(_p, 0.50 / len(_cp_base)) for _p in _cp_base] + [(_p, 0.50 / len(_cp_tims_hits)) for _p in _cp_tims_hits]\n"
)
assert old_cp_glob in dec, "old_cp_glob anchor not found"
dec = dec.replace(old_cp_glob, new_cp_glob, 1)

old_v10_audit = "        _audit['n_v10_seeds'] = len(_v10_ckpts)\n"
new_cp_audit = (
    "        _audit['n_v10_seeds'] = len(_v10_ckpts)\n"
    "        _audit['n_cp_seeds'] = len(_cp_ckpts)\n"
    "        _audit['cp_tims_ckpts'] = [_ig_Path(_p).name for _p in _cp_tims_hits]\n"
)
assert old_v10_audit in dec, "old_v10_audit anchor not found"
dec = dec.replace(old_v10_audit, new_cp_audit, 1)

# 2. Load all _cp_heads once and average weighted scores inside Section 3C
old_cp_load = (
    "        _cpck = _ig_torch.load(_cp_hits[0], map_location=_dev, weights_only=False)\n"
    "        _cphead = _v7c.V7CrossPhysHead(**_cpck['cfg']).to(_dev); _cphead.load_state_dict(_cpck['state_dict'], strict=True); _cphead.eval()\n"
)
new_cp_load = (
    "        _cp_heads = []\n"
    "        for _cp_p, _cp_w in _cp_ckpts:\n"
    "            _cpck_i = _ig_torch.load(_cp_p, map_location=_dev, weights_only=False)\n"
    "            _cphd_i = _v7c.V7CrossPhysHead(**_cpck_i['cfg']).to(_dev)\n"
    "            _cphd_i.load_state_dict(_cpck_i['state_dict'], strict=True); _cphd_i.eval()\n"
    "            _cp_heads.append((_cphd_i, float(_cp_w)))\n"
)
assert old_cp_load in dec, "old_cp_load anchor not found"
dec = dec.replace(old_cp_load, new_cp_load, 1)

old_cp_call = (
    "                    with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):\n"
    "                        _scc, _ = _cphead(_hp_r, _pv_r, _ha_f, _av, _ig_torch.from_numpy(_pf_np).to(_dev), _ig_torch.from_numpy(_pp_np).to(_dev), _cphys, _ms_t[:, 0])\n"
    "                    _sccp += float(_wq4[_bi]) * _scc.float().cpu().numpy()\n"
)
new_cp_call = (
    "                    _pf_t = _ig_torch.from_numpy(_pf_np).to(_dev)\n"
    "                    _pp_t = _ig_torch.from_numpy(_pp_np).to(_dev)\n"
    "                    with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):\n"
    "                        for _cphd_i, _cp_w in _cp_heads:\n"
    "                            _scc, _ = _cphd_i(_hp_r, _pv_r, _ha_f, _av, _pf_t, _pp_t, _cphys, _ms_t[:, 0])\n"
    "                            _sccp += _cp_w * float(_wq4[_bi]) * _scc.float().cpu().numpy()\n"
)
assert old_cp_call in dec, "old_cp_call anchor not found"
dec = dec.replace(old_cp_call, new_cp_call, 1)

old_cp_del = "        del _gnet, _gck, _cphead, _cpck\n"
new_cp_del = "        del _gnet, _gck, _cp_heads\n"
assert old_cp_del in dec, "old_cp_del anchor not found"
dec = dec.replace(old_cp_del, new_cp_del, 1)

assert f"_TAG = '{old_tag}'" in dec
dec = dec.replace(f"_TAG = '{old_tag}'", f"_TAG = '{new_tag}'", 1)
ast.parse(dec)

b64_v28 = base64.b64encode(zlib.compress(dec.encode("utf-8"), 9)).decode("ascii")
nb["cells"][37]["source"] = (
    f"# Cell 37: CASMI26 {title} (0.50 vanilla + 0.50 timsTOF/NP)\n"
    "import base64 as _v19_b64, zlib as _v19_z\n"
    f"_V19_CELL37_Z = '{b64_v28}'\n"
    "exec(compile(_v19_z.decompress(_v19_b64.b64decode(_V19_CELL37_Z)), '<v28>', 'exec'), globals())\n"
).splitlines(keepends=True)

c41 = "".join(nb["cells"][41]["source"])
assert f"C2_MODE = '{old_tag}'" in c41
c41 = c41.replace(f"C2_MODE = '{old_tag}'", f"C2_MODE = '{new_tag}'", 1)
ast.parse(c41)
nb["cells"][41]["source"] = c41.splitlines(keepends=True)

out_nb = ROOT / out_name
out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
assert out_nb.stat().st_size < 980_000, f"V28 too large: {out_nb.stat().st_size}"

pdir = SCRATCH / f"kaggle_push_{new_tag}"
pdir.mkdir(parents=True, exist_ok=True)
(pdir / out_nb.name).write_bytes(out_nb.read_bytes())

meta = json.loads(base_meta.read_text(encoding="utf-8"))
meta.pop("id_no", None)
ds = list(meta.get("dataset_sources", []))
if "rohanalexbimal/casmi26-v7-crossphys-tims-v1" not in ds:
    ds.append("rohanalexbimal/casmi26-v7-crossphys-tims-v1")
meta["dataset_sources"] = ds
meta["id"] = slug_id
meta["title"] = title
meta["code_file"] = out_nb.name
(pdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

print("[OK]", out_nb.name, round(out_nb.stat().st_size / 1024, 1), "KB")
print("Dataset sources:", [s for s in ds if "rohanalexbimal" in s])
print(f'Push command: kaggle kernels push -p "{pdir}"')