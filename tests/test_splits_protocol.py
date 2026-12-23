"""Unit tests for deterministic speaker-disjoint splits and neutral-ref eval protocol."""

from fsvc.data.splits import make_speaker_splits
from fsvc.eval.protocol import generate_pairs


def _mock_manifests():
    manifests = {}
    for ds, n_per_gender, cats in [
        ("vctk", 6, ["neutral"]),
        ("esd", 4, ["neutral", "happy", "angry"]),
        ("ears", 5, ["neutral", "whisper", "laugh"]),
    ]:
        rows = []
        for g in ("M", "F"):
            for i in range(n_per_gender):
                spk = f"{ds}_{g}{i}"
                for c in cats:
                    for u in range(2):
                        rows.append(
                            {
                                "utt_id": f"{spk}_{c}_{u}",
                                "dataset": ds,
                                "speaker": spk,
                                "gender": g,
                                "path": f"/fake/{spk}_{c}_{u}.wav",
                                "duration": "3.0",
                                "text": "hello world",
                                "category": c,
                                "emotion": c,
                                "style": c,
                            }
                        )
        manifests[ds] = rows
    return manifests


def test_splits_deterministic_disjoint_balanced():
    m = _mock_manifests()
    counts = {
        "vctk": {"test_per_gender": 2, "val_per_gender": 1},
        "esd": {"test_per_gender": 1, "val_per_gender": 1},
        "ears": {"test_per_gender": 2, "val_per_gender": 1},
    }
    s1 = make_speaker_splits(m, seed=1234, counts=counts)
    s2 = make_speaker_splits(m, seed=1234, counts=counts)
    assert s1 == s2

    for ds, sp in s1["datasets"].items():
        tr, va, te = set(sp["train"]), set(sp["val"]), set(sp["test"])
        assert not (tr & va)
        assert not (tr & te)
        assert not (va & te)
        te_genders = [s1["speaker_gender"][x] for x in te]
        assert te_genders.count("M") == counts[ds]["test_per_gender"]
        assert te_genders.count("F") == counts[ds]["test_per_gender"]


def test_protocol_uses_only_neutral_target_refs():
    m = _mock_manifests()
    counts = {
        "vctk": {"test_per_gender": 2, "val_per_gender": 1},
        "esd": {"test_per_gender": 1, "val_per_gender": 1},
        "ears": {"test_per_gender": 2, "val_per_gender": 1},
    }
    splits = make_speaker_splits(m, seed=1234, counts=counts)
    proto_cfg = {
        "protocol": {
            "seed": 1234,
            "n_utts_per_category": 4,
            "ref_lengths_s": [3, 6],
            "categories": {"esd": ["happy", "angry"], "ears": ["whisper", "laugh"]},
            "ref_categories": ["neutral"],
        }
    }
    pairs = generate_pairs(m, splits, proto_cfg)
    assert len(pairs) > 0

    path_to_cat = {r["path"]: r["category"] for rows in m.values() for r in rows}
    test_speakers = {s for ds_info in splits["datasets"].values() for s in ds_info["test"]}
    for p in pairs:
        assert p["src_speaker"] in test_speakers
        assert p["tgt_speaker"] in test_speakers
        assert p["src_speaker"] != p["tgt_speaker"]
        for rp in p["ref_paths"].split("|"):
            assert path_to_cat[rp] == "neutral"
