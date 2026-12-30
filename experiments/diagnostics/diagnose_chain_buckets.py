"""Frozen-prediction Zero-Leakage Error Taxonomy by Chain Length (`K=3`, `K=4`, `K>=5`, `K>=4`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from videntra.evaluation.multievent_evaluator import (
    _check_candidate_full_chain,
    _extract_gt_strict_order_pairs,
    compute_tiou,
)


def _bucket_detailed(k: int) -> str:
    if k == 3:
        return "K=3"
    if k == 4:
        return "K=4"
    if k >= 5:
        return "K>=5"
    return f"K={k}"


from videntra.evaluation.chain_diagnostics import diagnose_predictions_by_bucket


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds-json", type=Path, default=Path("work/experiments/vpg_v4_error_diagnosis_20261202/v4_e2e_preds.json"))
    parser.add_argument("--manifest", type=Path, default=Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json"))
    parser.add_argument("--out", type=Path, default=Path("work/experiments/vpg_chain_upgrade_20261203/baseline_diagnosis.json"))
    args = parser.parse_args()

    payload = json.loads(args.preds_json.read_text(encoding="utf-8"))
    post = payload["post_preds"]
    pre = payload.get("pre_preds")
    ref_meta = payload.get("refinement_meta")
    man = json.loads(args.manifest.read_text(encoding="utf-8"))
    recs = sorted([r for r in man["activitynet"]["records"] if str(r.get("query_id")) in post], key=lambda r: str(r["query_id"]))

    res = {
        "tune_200q_v4_e2e_post": diagnose_predictions_by_bucket(recs, post, refinement_meta=ref_meta, pre_preds=pre),
        "tune_200q_v4_e2e_pre_vlm": diagnose_predictions_by_bucket(recs, pre) if pre else None,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res["tune_200q_v4_e2e_post"]["vlm_gate_audit"], indent=2))
    print(f"[SAVED] {args.out}")


if __name__ == "__main__":
    main()
