# casmi26-fr3to25-clean - source and licence record

fr_model.pt: FRNet fragment re-ranker weights trained by OUR OWN training code (fr_train_clean_v1.py, included here,
version 1.0.0, sha256 ea363ad5143d49beb49d5622c8f85d6bb8c18a9a88c1e296e1f2dc98928d4f3c) on the Enveda CASMI 2026 competition train set.
Checkpoint format {state, args, ep}; args d 128, layers 5, bq 64, lr 0.0005, wd 0.0001, epochs 12,
seed 20261113; best epoch 9, 767942 parameters; best validation group MRR 0.8892
(validation = 4% of the train structures, held out by a hash of the metric InChIKey-14). GPU training time 3182 s.

Training data: one query per train structure (metric InChIKey-14) with k spectra of one ingest_lib (usable adducts only);
candidate group = the true structure + up to 16 same-formula negatives (8 most Tanimoto-similar + random) + up to 4
near-mass (+-0.02 Da) other-formula negatives, drawn from the train structures, the free structure databases of
data/derived/structdb_v1 (COCONUT, LOTUS, PubChemLite, ChEBI/LIPID MAPS, NPAtlas, KNApSAcK, NPASS, CMAUP, CMNPD and other
public natural-product and metabolite lists) and the engine-1 candidate pool chemistry. The training script reads only the
fixed input whitelist listed (with sha256) in train_provenance.json; it has no other data input.

fragfeat.py and model.py: unchanged byte copies of the public FR code of agentili/casmi26-fr-reranker-blend (architecture
and feature code only; its weights are NOT used). fr_config.json: inference constants of the rerank cell (ranks 1-2 kept,
ranks 3-25 re-ordered with W 3.0).
train_provenance.json / train_result.json / train_log.jsonl: input sha256s, arguments, library versions and the training curve.
