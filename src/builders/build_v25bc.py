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

nb_b = copy.deepcopy(json.load(open(V24B_NB, encoding="utf-8")))

# Decode Cell 37
c37 = "".join(nb_b["cells"][37]["source"])
part = c37.split("_V19_CELL37_Z = ")[1].splitlines()[0].strip().strip("'").strip('"')
dec = zlib.decompress(base64.b64decode(part)).decode("utf-8")

# 1. Glob both balanced DreaMS v2 seeds and deduplicate by basename (avoids dual /kaggle/input mount duplicates)
old_dm2_hit = "            _dm2_hits = sorted(_ig_glob.glob('/kaggle/input/**/best_dreams_v2_balanced_np_cv.pt', recursive=True), key=len)\n"
new_dm2_hit = (
    "            _dm2_raw = sorted(_ig_glob.glob('/kaggle/input/**/best_dreams_v2_balanced_np*.pt', recursive=True), key=len)\n"
    "            _dm2_seen = set()\n"
    "            _dm2_hits = [p for p in _dm2_raw if not (p.replace('\\\\', '/').rsplit('/', 1)[-1] in _dm2_seen or _dm2_seen.add(p.replace('\\\\', '/').rsplit('/', 1)[-1]))]\n"
)
assert old_dm2_hit in dec, "old_dm2_hit not found"
dec = dec.replace(old_dm2_hit, new_dm2_hit, 1)

# 2. Wrap the DreaMS v2 checkpoint load + scoring loop over all deduplicated seeds
lines = dec.splitlines()
i0 = next(i for i, l in enumerate(lines) if "_dmod2, _ = _dm2.load_dreams_v2_checkpoint(_dm2_hits[0]" in l)
i1 = next(i for i, l in enumerate(lines) if i > i0 and "del _dmod2" in l)
end_idx = i1 + 2 if (i1 + 1 < len(lines) and ("empty_cache" in lines[i1 + 1] or "gc.collect" in lines[i1 + 1])) else i1 + 1

base_indent = lines[i0][: len(lines[i0]) - len(lines[i0].lstrip())]
block = lines[i0:end_idx]

new_block = [
    f"{base_indent}assert len(_dm2_hits) >= 2, f'Expected 2 balanced DreaMS v2 seeds, got {{_dm2_hits}}'",
    f"{base_indent}_g_gate_v2_list = []",
    f"{base_indent}for _dm2_p in _dm2_hits:",
]
for bl in block:
    bl2 = bl.replace("_dm2_hits[0]", "_dm2_p")
    if "_g_gate_v2 =" in bl2 and "round(" in bl2:
        ind = bl2[: len(bl2) - len(bl2.lstrip())]
        rhs = bl2.split("=", 1)[1].strip()
        bl2 = f"{ind}_g_gate_v2_list.append({rhs})"
    bl2 = bl2.replace(
        "_dm2_sum[_mf2] = {s: float(v) for s, v in zip(_csf2, _sc2)}",
        "_a2 = _dm2_sum.setdefault(_mf2, {}); [(_a2.__setitem__(s, _a2.get(s, 0.0) + float(v) / len(_dm2_hits))) for s, v in zip(_csf2, _sc2)]",
    )
    new_block.append("    " + bl2)
new_block.append(f"{base_indent}_g_gate_v2 = round(float(_ig_np.mean(_g_gate_v2_list)), 4)")

print("--- Patched DreaMS v2 loop ---")
print("\n".join(new_block))
print("-------------------------------")

lines[i0:end_idx] = new_block
dec = "\n".join(lines) + "\n"
dec = dec.replace("_TAG = 'v24b_v20a_union_v10_4seed_neon17'", "_TAG = 'v25b_v24b_dreamsv2_2seed'", 1)
dec = dec.replace("_dm2_tel = dict(", "_dm2_tel = dict(n_seeds=len(_dm2_hits), ", 1)
ast.parse(dec)

b64_b = base64.b64encode(zlib.compress(dec.encode("utf-8"), 9)).decode("ascii")
nb_b["cells"][37]["source"] = (
    "# Cell 37: CASMI26 V25B V24B + 2-Seed DreaMS v2 (cv + full_refit)\n"
    "import base64 as _v19_b64, zlib as _v19_z\n"
    f"_V19_CELL37_Z = '{b64_b}'\n"
    "exec(compile(_v19_z.decompress(_v19_b64.b64decode(_V19_CELL37_Z)), '<v25b>', 'exec'), globals())\n"
).splitlines(keepends=True)

c41_b = "".join(nb_b["cells"][41]["source"])
assert "C2_MODE = 'v24b_v20a_union_v10_4seed_neon17'" in c41_b
c41_b = c41_b.replace("C2_MODE = 'v24b_v20a_union_v10_4seed_neon17'", "C2_MODE = 'v25b_v24b_dreamsv2_2seed'", 1)
ast.parse(c41_b)
nb_b["cells"][41]["source"] = c41_b.splitlines(keepends=True)

# Save decoded cells locally for easy inspection/tuning for V26
(SCRATCH / "v25b_cell37_dec.py").write_text(dec, encoding="utf-8")
(SCRATCH / "v25b_cell41.py").write_text(c41_b, encoding="utf-8")

out_b = ROOT / "69_casmi26_v25b_v24b_dreamsv2_2seed.ipynb"
out_b.write_text(json.dumps(nb_b, indent=1), encoding="utf-8")
assert out_b.stat().st_size < 980_000, f"V25B too large: {out_b.stat().st_size}"

pdir_b = SCRATCH / "kaggle_push_v25b_v24b_dreamsv2_2seed"
pdir_b.mkdir(parents=True, exist_ok=True)
(pdir_b / out_b.name).write_bytes(out_b.read_bytes())

meta_b = json.loads(V24B_META.read_text(encoding="utf-8"))
assert any("casmi26-dreams-v2" in s for s in meta_b.get("dataset_sources", [])), "Missing casmi26-dreams-v2 in dataset_sources"
meta_b.pop("id_no", None)
meta_b["id"] = "rohanalexbimal/casmi26-v25b-v24b-dreamsv2-2seed"
meta_b["title"] = "CASMI26 V25B V24B DreaMSv2 2Seed"
meta_b["code_file"] = out_b.name
(pdir_b / "kernel-metadata.json").write_text(json.dumps(meta_b, indent=2), encoding="utf-8")
print("[OK]", out_b.name, round(out_b.stat().st_size / 1024, 1), "KB")

# ── V25-C: V25-B + Stricter Precision Arm 'b' (vf>=0.85, tau=0.95/1.15) ──
nb_c = copy.deepcopy(nb_b)
c41_c = "".join(nb_c["cells"][41]["source"])
for old, new in [
    ("C2_MODE = 'v25b_v24b_dreamsv2_2seed'", "C2_MODE = 'v25c_v25b_strict_armb'"),
    ("C2_B_MIN_VFRAC = 0.80", "C2_B_MIN_VFRAC = 0.85"),
    ("C2_B_TAU_SAMEFM = 0.85", "C2_B_TAU_SAMEFM = 0.95"),
    ("C2_B_TAU_CROSSFM = 1.00", "C2_B_TAU_CROSSFM = 1.15"),
]:
    assert old in c41_c, f"Missing: {old}"
    c41_c = c41_c.replace(old, new, 1)
ast.parse(c41_c)
nb_c["cells"][41]["source"] = c41_c.splitlines(keepends=True)

out_c = ROOT / "70_casmi26_v25c_v25b_strict_armb.ipynb"
out_c.write_text(json.dumps(nb_c, indent=1), encoding="utf-8")
assert out_c.stat().st_size < 980_000, f"V25C too large: {out_c.stat().st_size}"

pdir_c = SCRATCH / "kaggle_push_v25c_v25b_strict_armb"
pdir_c.mkdir(parents=True, exist_ok=True)
(pdir_c / out_c.name).write_bytes(out_c.read_bytes())

meta_c = copy.deepcopy(meta_b)
meta_c["id"] = "rohanalexbimal/casmi26-v25c-v25b-strict-armb"
meta_c["title"] = "CASMI26 V25C V25B Strict ArmB"
meta_c["code_file"] = out_c.name
(pdir_c / "kernel-metadata.json").write_text(json.dumps(meta_c, indent=2), encoding="utf-8")
print("[OK]", out_c.name, round(out_c.stat().st_size / 1024, 1), "KB")