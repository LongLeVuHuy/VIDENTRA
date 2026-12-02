"""Clean-split trainer & zero-leakage inference runner for X7J92/DMR-JRG (RTX 3060 6GB)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from scripts.audit_dmr_jrg_comparison_data import canon_vid, sha256_file
from videntra.evaluation.dmr_jrg_adapter import (
    MAX_DMR_JRG_SENTENCES,
    CleanVocabEncoder,
    average_c3d_to_fixed_length,
    build_dmr_jrg_prediction_entry,
    chunk_clauses_for_dmr_jrg,
    extract_top1_span_seconds,
    load_patched_dmr_jrg_tan,
    rank_gallery_by_similarity,
)


def _lookup_h5_key(hf: h5py.File, raw_vid: str) -> str | None:
    c = canon_vid(raw_vid)
    for cand in (f"v_{c}", c, str(raw_vid)):
        if cand in hf:
            return cand
    return None


def load_pooled_c3d_for_videos(
    h5_path: Path, video_ids: Sequence[str], *, num_sample_clips: int = 256
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Read & L2-normalize C3D `(T, 500)` -> `(256, 500)` float16 in CPU RAM for given video IDs."""
    feats: dict[str, np.ndarray] = {}
    missing: list[str] = []
    seen: set[str] = set()
    with h5py.File(h5_path, "r") as hf:
        for raw in video_ids:
            cv = canon_vid(raw)
            if cv in seen:
                continue
            seen.add(cv)
            hk = _lookup_h5_key(hf, cv)
            if hk is None:
                missing.append(cv)
                continue
            arr = hf[hk]["c3d_features"][:].astype(np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-12)
            arr = arr / norms
            pooled = average_c3d_to_fixed_length(arr, num_sample_clips=num_sample_clips)
            feats[cv] = pooled.astype(np.float16)
    return feats, missing


def _compute_iou_grid_32(timestamps: Sequence[tuple[float, float]], duration: float, num_clips: int = 32) -> torch.Tensor:
    s_idx = torch.arange(0, num_clips, dtype=torch.float32) * float(duration) / float(num_clips)
    e_idx = torch.arange(1, num_clips + 1, dtype=torch.float32) * float(duration) / float(num_clips)
    gs = s_idx[:, None].expand(num_clips, num_clips)
    ge = e_idx[None, :].expand(num_clips, num_clips)
    valid = (gs < ge).to(torch.float32)

    out = []
    for ts_s, ts_e in timestamps:
        inter = torch.clamp(torch.minimum(ge, torch.tensor(float(ts_e))) - torch.maximum(gs, torch.tensor(float(ts_s))), min=0.0)
        union = torch.clamp((ge - gs) + (float(ts_e) - float(ts_s)) - inter, min=1e-6)
        out.append((inter / union) * valid)
    return torch.stack(out, dim=0)


def _preencode_sample(
    rec: Mapping[str, Any],
    vocab_enc: CleanVocabEncoder,
) -> dict[str, Any]:
    vid = canon_vid(rec["video_id"])
    dur = max(1.0, float(rec["duration_sec"]))
    evs = [ev for ev in rec["events"] if float(ev["end_sec"]) > float(ev["start_sec"])]
    if len(evs) > MAX_DMR_JRG_SENTENCES:
        evs = evs[:MAX_DMR_JRG_SENTENCES]
    if not evs:
        evs = [{"text": "", "start_sec": 0.0, "end_sec": min(1.0, dur)}]
    sents = [str(ev["text"]) for ev in evs]
    tss = [(float(ev["start_sec"]), float(ev["end_sec"])) for ev in evs]
    wv, tm, wt, ids = vocab_enc.encode_sentences(sents)
    ov = _compute_iou_grid_32(tss, dur, num_clips=32)
    return {
        "vid": vid,
        "dur": dur,
        "ns": len(evs),
        "wv": wv,
        "tm": tm,
        "wt": wt,
        "ids": ids,
        "ov": ov,
    }


def _collate_train_batch(
    samples: Sequence[Mapping[str, Any]],
    c3d_cache: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    bsz = len(samples)
    max_s = MAX_DMR_JRG_SENTENCES
    max_seq = max(int(s["wv"].shape[1]) for s in samples)

    vis_list = [torch.from_numpy(c3d_cache[s["vid"]].astype(np.float32)) for s in samples]
    durations = [float(s["dur"]) for s in samples]
    b_wv = torch.zeros((bsz, max_s, max_seq, 300), dtype=torch.float32)
    b_tm = torch.zeros((bsz, max_s, max_seq, 1), dtype=torch.float32)
    b_wt = torch.zeros((bsz, max_s, max_seq, 1), dtype=torch.float32)
    b_id = torch.zeros((bsz, max_s, max_seq, 1), dtype=torch.long)
    b_map = torch.zeros((bsz, max_s, 1, 32, 32), dtype=torch.float32)
    b_sm = torch.zeros((bsz, max_s, 1), dtype=torch.float32)

    for i, s in enumerate(samples):
        ns = int(s["ns"])
        seq_i = int(s["wv"].shape[1])
        id_seq = int(s["ids"].shape[1])
        b_wv[i, :ns, :seq_i] = s["wv"]
        b_tm[i, :ns, :seq_i] = s["tm"]
        b_wt[i, :ns, :id_seq] = s["wt"]
        b_id[i, :ns, :id_seq] = s["ids"]
        b_map[i, :ns, 0] = s["ov"]
        b_sm[i, :ns, 0] = 1.0

    return {
        "vis": torch.stack(vis_list, dim=0),
        "wv": b_wv,
        "tm": b_tm,
        "wt": b_wt,
        "ids": b_id,
        "map_gt": b_map,
        "sm": b_sm,
        "durations": durations,
    }


@torch.no_grad()
def encode_video_retrieval_vecs(
    model: nn.Module,
    video_ids: Sequence[str],
    c3d_cache: Mapping[str, np.ndarray],
    *,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[torch.Tensor, list[bool]]:
    """Offline gallery encoder (`VPCMR` video branch, independent of queries)."""
    model.eval()
    vecs: list[torch.Tensor] = []
    valid_mask: list[bool] = []
    dim_out = 512

    buf_vis: list[torch.Tensor] = []
    buf_idx: list[int] = []
    out_mat = torch.zeros((len(video_ids), dim_out), dtype=torch.float32)

    def _flush() -> None:
        if not buf_vis:
            return
        v_t = torch.stack(buf_vis, dim=0).to(device)
        vis_h, _ = model.frame_layer(v_t.transpose(1, 2))
        visual_output_g = vis_h.permute(2, 0, 1)  # (32, B, 512)
        bsz = v_t.size(0)
        video_mask = torch.full((bsz, 32), False, device=device)
        tgt_src = model.reg_token3.weight.unsqueeze(1).repeat(1, bsz, 1)
        tgt_mask = torch.zeros((bsz, 1), dtype=torch.bool, device=device)
        vl_pos = model.vl_pos_embed3.weight.unsqueeze(1).repeat(1, bsz, 1)
        vl_src = torch.cat([tgt_src, visual_output_g], dim=0)
        vl_mask = torch.cat([tgt_mask, video_mask], dim=1)
        vg = model.vl_transformer1(vl_src, vl_mask, vl_pos)[0]
        vg = F.normalize(vg, dim=-1).cpu()
        for j, g_idx in enumerate(buf_idx):
            out_mat[g_idx] = vg[j]
        buf_vis.clear()
        buf_idx.clear()

    for idx, raw in enumerate(video_ids):
        cv = canon_vid(raw)
        if cv in c3d_cache:
            valid_mask.append(True)
            buf_vis.append(torch.from_numpy(c3d_cache[cv].astype(np.float32)))
            buf_idx.append(idx)
            if len(buf_vis) >= batch_size:
                _flush()
        else:
            valid_mask.append(False)
    _flush()
    return out_mat, valid_mask


@torch.no_grad()
def encode_paragraph_chunk_vecs_and_maps(
    model: nn.Module,
    chunk_clauses: Sequence[Mapping[str, Any]],
    vocab_enc: CleanVocabEncoder,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Online query paragraph vector `vg_hs_t` (`VPCMR` text branch)."""
    sents = [str(c["text"]) for c in chunk_clauses]
    wv, tm, _, _ = vocab_enc.encode_sentences(sents)
    n_s = wv.shape[0]
    seq = wv.shape[1]
    b_wv = torch.zeros((1, MAX_DMR_JRG_SENTENCES, seq, 300), dtype=torch.float32, device=device)
    b_tm = torch.zeros((1, MAX_DMR_JRG_SENTENCES, seq, 1), dtype=torch.float32, device=device)
    b_wv[0, :n_s] = wv.to(device)
    b_tm[0, :n_s] = tm.to(device)

    fe = model.fusion_layer
    fe.textual_encoder.flatten_parameters()
    t_in = b_wv.view(MAX_DMR_JRG_SENTENCES, seq, 300)
    txt_h = fe.textual_encoder(t_in)[0].view(1, MAX_DMR_JRG_SENTENCES, seq, 512)
    txt_h = (txt_h * b_tm).view(MAX_DMR_JRG_SENTENCES, seq, 512)
    tm_flat = b_tm.view(MAX_DMR_JRG_SENTENCES, seq, 1)
    txt_h_ = torch.zeros((MAX_DMR_JRG_SENTENCES, 512), dtype=torch.float32, device=device)
    for i, mask in enumerate(tm_flat):
        cur_seq = int(torch.sum(mask).item())
        if cur_seq > 0:
            txt_h_[i] = txt_h[i][cur_seq - 1]
    txt_proj = fe.tex_linear(txt_h_).view(MAX_DMR_JRG_SENTENCES, 1, 512)

    mask_t_g = torch.ones((1, MAX_DMR_JRG_SENTENCES), dtype=torch.bool, device=device)
    mask_t_g[0, :n_s] = False
    tgt_src_t = model.reg_token2.weight.unsqueeze(1)
    tgt_mask_t = torch.zeros((1, 1), dtype=torch.bool, device=device)
    vl_pos_t = model.vl_pos_embed2.weight.unsqueeze(1)
    vl_src_t = torch.cat([tgt_src_t, txt_proj], dim=0)
    vl_mask_t = torch.cat([tgt_mask_t, mask_t_g], dim=1)
    vg_t = model.vl_transformer1(vl_src_t, vl_mask_t, vl_pos_t)[0]
    return F.normalize(vg_t, dim=-1).squeeze(0)


@torch.no_grad()
def ground_clauses_on_video(
    model: nn.Module,
    clauses: Sequence[Mapping[str, Any]],
    c3d_feat: np.ndarray,
    duration_sec: float,
    vocab_enc: CleanVocabEncoder,
    *,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Run DMR-JRG `VTC-LD` grounding (`pred_layer1`) chunked up to 8 sentences, preserving `clause_id`."""
    vis_t = torch.from_numpy(c3d_feat.astype(np.float32)).unsqueeze(0).to(device)
    vis_h, _ = model.frame_layer(vis_t.transpose(1, 2))
    _, base_map_mask = model.prop_layer(vis_h)
    base_map_h = model.bmn_layer(vis_h)
    conv_map_h = model.fusion_layer.vis_conv(base_map_h).unsqueeze(1).repeat(1, MAX_DMR_JRG_SENTENCES, 1, 1, 1)
    base_map_mask_exp = base_map_mask.unsqueeze(1).repeat(1, MAX_DMR_JRG_SENTENCES, 1, 1, 1)

    spans_out: list[dict[str, Any]] = []
    for chunk in chunk_clauses_for_dmr_jrg(clauses, max_sentences=MAX_DMR_JRG_SENTENCES):
        n_s = len(chunk)
        sents = [str(c["text"]) for c in chunk]
        wv, tm, _, _ = vocab_enc.encode_sentences(sents)
        seq = wv.shape[1]
        b_wv = torch.zeros((1, MAX_DMR_JRG_SENTENCES, seq, 300), dtype=torch.float32, device=device)
        b_tm = torch.zeros((1, MAX_DMR_JRG_SENTENCES, seq, 1), dtype=torch.float32, device=device)
        b_wv[0, :n_s] = wv.to(device)
        b_tm[0, :n_s] = tm.to(device)

        fe = model.fusion_layer
        fe.textual_encoder.flatten_parameters()
        txt_h = fe.textual_encoder(b_wv.view(MAX_DMR_JRG_SENTENCES, seq, 300))[0].view(1, MAX_DMR_JRG_SENTENCES, seq, 512)
        txt_h = (txt_h * b_tm).view(MAX_DMR_JRG_SENTENCES, seq, 512)
        tm_flat = b_tm.view(MAX_DMR_JRG_SENTENCES, seq, 1)
        txt_h_ = torch.zeros((MAX_DMR_JRG_SENTENCES, 512), dtype=torch.float32, device=device)
        for i, mask in enumerate(tm_flat):
            cur_seq = int(torch.sum(mask).item())
            if cur_seq > 0:
                txt_h_[i] = txt_h[i][cur_seq - 1]
        txt_proj = fe.tex_linear(txt_h_).view(1, MAX_DMR_JRG_SENTENCES, 512, 1, 1)

        fused_h = F.normalize(txt_proj * conv_map_h, dim=2) * base_map_mask_exp
        smask = torch.zeros((MAX_DMR_JRG_SENTENCES, 1, 1, 1), dtype=torch.float32, device=device)
        smask[:n_s] = 1.0
        mmask = base_map_mask_exp.view(MAX_DMR_JRG_SENTENCES, 1, 32, 32) * smask
        mmask = mmask.view(1, MAX_DMR_JRG_SENTENCES, 1, 32, 32).permute(0, 2, 1, 3, 4)

        fh = fused_h.permute(0, 2, 1, 3, 4)
        fh = torch.cat((model.pos_feat.repeat(1, 1, 1, 1, 1).to(device), fh), dim=1)
        fh = model.map_layer(fh, mmask)
        fh = fh.permute(0, 2, 1, 3, 4).contiguous().view(MAX_DMR_JRG_SENTENCES, 512, 32, 32)
        mmask_out = mmask.permute(0, 2, 1, 3, 4).contiguous().view(MAX_DMR_JRG_SENTENCES, 1, 32, 32)

        pred = model.pred_layer1(fh) * mmask_out
        jprob = (torch.sigmoid(pred) * mmask_out).squeeze(1).cpu().numpy()
        mm_np = mmask_out.squeeze(1).cpu().numpy()
        for k_i, cl in enumerate(chunk):
            s_sec, e_sec, sc = extract_top1_span_seconds(
                jprob[k_i], mm_np[k_i], duration_sec=duration_sec
            )
            spans_out.append({
                "clause_id": str(cl["clause_id"]),
                "start_sec": s_sec,
                "end_sec": e_sec,
                "score": round(float(sc), 6),
                "status": "supported",
            })
    return spans_out


def cmd_train(args: argparse.Namespace) -> None:
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    np.random.seed(0)
    random.seed(0)

    dmr_root = Path("COMPARISON/DMR-JRG")
    cfg_path = dmr_root / "experiments/dense_activitynet/acnet.yaml"
    emb_dir = Path("data/processed/DMR-JRG embedding")
    splits_dir = Path("work/activitynet_videocomp_20261124/splits")
    ckpt_out = Path(args.ckpt_out)
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)

    tr_manifest = json.loads((splits_dir / "train_clean_manifest.json").read_text(encoding="utf-8"))
    tr_ext_manifest = json.loads((splits_dir / "train_clean_ext_manifest.json").read_text(encoding="utf-8"))
    from scripts.run_activitynet_grounder_upgrade import DEFAULT_UPGRADE_SEED, _split_train_clean_internal

    tr_sub_m, va_sub_m = _split_train_clean_internal(tr_manifest, val_count=300, seed=DEFAULT_UPGRADE_SEED)
    train_recs = [r for r in tr_sub_m["activitynet"]["records"] if r.get("task_kind") == "captions"]
    train_recs += [r for r in tr_ext_manifest["activitynet"]["records"] if r.get("task_kind") == "captions"]
    val_recs = [r for r in va_sub_m["activitynet"]["records"] if r.get("task_kind") == "captions"]

    all_vids = [r["video_id"] for r in train_recs + val_recs]
    t_h5 = time.perf_counter()
    c3d_cache, missing = load_pooled_c3d_for_videos(emb_dir / "sub_activitynet_v1-3.c3d.hdf5", all_vids)
    train_recs = [r for r in train_recs if canon_vid(r["video_id"]) in c3d_cache]
    val_recs = [r for r in val_recs if canon_vid(r["video_id"]) in c3d_cache]
    print(f"[c3d] loaded={len(c3d_cache)}/{len(set(canon_vid(v) for v in all_vids))} missing={len(missing)} in {time.perf_counter()-t_h5:.1f}s", flush=True)

    vocab_enc = CleanVocabEncoder(emb_dir / "dmr_jrg_vocab_clean9207.pkl", emb_dir / "nltk_data")
    t_enc = time.perf_counter()
    train_encoded = [_preencode_sample(r, vocab_enc) for r in train_recs]
    print(f"[pre-encode] train={len(train_encoded)} in {time.perf_counter()-t_enc:.1f}s", flush=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, cfg = load_patched_dmr_jrg_tan(dmr_root, cfg_path, device=device)

    sys.path.insert(0, str(dmr_root.resolve()))
    from lib.models import loss as dmr_loss
    from lib.models.loss_t import calculate_mse_loss, get_frame_trip_loss
    from lib.models.loss_w import weakly_supervised_loss

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.8)
    rewards_t = torch.tensor([0.0, 0.5, 1.0], device=device)

    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)

    best_score = -1.0
    no_improve = 0
    history: list[dict[str, Any]] = []

    for ep in range(1, args.epochs + 1):
        t_ep0 = time.perf_counter()
        model.train()
        bucketed = sorted(
            train_encoded,
            key=lambda s: float(s["wv"].shape[1]) + random.uniform(-2.0, 2.0),
        )
        batches = [
            bucketed[start_i : start_i + args.batch_size]
            for start_i in range(0, len(bucketed), args.batch_size)
            if len(bucketed[start_i : start_i + args.batch_size]) >= 2
        ]
        random.shuffle(batches)
        ep_losses: list[float] = []

        for batch_recs in batches:
            b = _collate_train_batch(batch_recs, c3d_cache)
            wv = b["wv"].to(device)
            tm = b["tm"].to(device)
            sm = b["sm"].to(device)
            vis = b["vis"].to(device)
            wt = b["wt"].to(device)
            ids = b["ids"].squeeze(-1).int().to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                prediction, map_mask, sims, ls, sims2, ls2, sims3, ls3, jj, w3, words_logit, ids_o, _, w_mask1, ov_z, pz, ov_f, pf, _, _, _ = model(
                    wv, tm, sm, vis, b["durations"], wt, ids
                )
                l1 = dmr_loss.bce_rescale_loss(prediction, map_mask, sm, ov_z.unsqueeze(2), cfg.LOSS.PARAMS)
                l2 = dmr_loss.bce_rescale_loss(prediction, map_mask, sm, ov_f.unsqueeze(2), cfg.LOSS.PARAMS)
                lw = weakly_supervised_loss(w3, words_logit, ids_o, w_mask1, rewards_t, sm)
                lc1 = dmr_loss.clip_loss(sims, ls)
                lc2 = dmr_loss.clip_loss(sims2, ls2)
                lc3 = dmr_loss.clip_loss(sims3, ls3)
                lmse = calculate_mse_loss(sims2, sims.detach())
                lt1 = get_frame_trip_loss(sims)
                lt2 = get_frame_trip_loss(sims2)
                lt3 = get_frame_trip_loss(sims3)
                loss = l1 + l2 + lw + lc1 + lc2 + lt1 + lt2 + lmse + lc3 + lt3

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite DMR-JRG loss at epoch {ep}: {loss.item()}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            ep_losses.append(float(loss.detach().item()))

        scheduler.step()
        ep_sec = time.perf_counter() - t_ep0
        mean_loss = float(np.mean(ep_losses)) if ep_losses else 0.0

        do_eval = (ep == 1) or (ep % max(1, int(args.eval_every)) == 0) or (ep == args.epochs)
        if not do_eval:
            row = {"epoch": ep, "train_loss": round(mean_loss, 4), "sec": round(ep_sec, 2)}
            history.append(row)
            print(f"[dmr-jrg ep={ep}/{args.epochs}] loss={mean_loss:.4f} ({ep_sec:.1f}s)", flush=True)
            continue

        # Internal validation on 300 disjoint train_clean videos
        val_vids = [canon_vid(r["video_id"]) for r in val_recs]
        v_mat, _ = encode_video_retrieval_vecs(model, val_vids, c3d_cache, device=device, batch_size=32)
        q_vecs = []
        ev_hits, ev_tot, ch_hits = 0, 0, 0
        for r in val_recs:
            cl_list = [{"clause_id": ev["clause_id"], "text": ev["text"]} for ev in r["events"]]
            chunks = chunk_clauses_for_dmr_jrg(cl_list, max_sentences=MAX_DMR_JRG_SENTENCES)
            c_vs = [encode_paragraph_chunk_vecs_and_maps(model, ch, vocab_enc, device=device).cpu() for ch in chunks]
            qv = F.normalize(torch.stack(c_vs, dim=0).mean(dim=0, keepdim=True), dim=-1).squeeze(0)
            q_vecs.append(qv)

            spans = ground_clauses_on_video(
                model, cl_list, c3d_cache[canon_vid(r["video_id"])], float(r["duration_sec"]), vocab_enc, device=device
            )
            all_ok = True
            for sp, gev in zip(spans, r["events"]):
                inter = max(0.0, min(sp["end_sec"], float(gev["end_sec"])) - max(sp["start_sec"], float(gev["start_sec"])))
                union = max(sp["end_sec"], float(gev["end_sec"])) - min(sp["start_sec"], float(gev["start_sec"]))
                tiou = inter / max(1e-6, union)
                ev_tot += 1
                if tiou >= 0.5:
                    ev_hits += 1
                else:
                    all_ok = False
            if all_ok and len(spans) == len(r["events"]):
                ch_hits += 1

        q_mat = torch.stack(q_vecs, dim=0)
        sim_m = (q_mat @ v_mat.T).numpy()
        val_r1 = float(np.mean([1 if int(np.argmax(sim_m[i])) == i else 0 for i in range(len(val_recs))]))
        val_pe = float(ev_hits / max(1, ev_tot))
        val_gv_fc = float(ch_hits / max(1, len(val_recs)))
        sel = val_r1 + 0.5 * val_gv_fc + 0.25 * val_pe

        row = {
            "epoch": ep,
            "train_loss": round(mean_loss, 4),
            "sec": round(ep_sec, 2),
            "val_r1": round(val_r1, 4),
            "val_pe": round(val_pe, 4),
            "val_gv_fc": round(val_gv_fc, 4),
            "score": round(sel, 4),
        }
        history.append(row)
        print(f"[dmr-jrg ep={ep}/{args.epochs}] loss={mean_loss:.4f} val_r1={val_r1:.4f} val_pe={val_pe:.4f} val_gv_fc={val_gv_fc:.4f} ({ep_sec:.1f}s)", flush=True)

        if sel > best_score:
            best_score = sel
            no_improve = 0
            torch.save({"epoch": ep, "state_dict": model.state_dict(), "val": row}, ckpt_out)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"[early-stop] no improvement for {args.patience} evals at ep={ep}", flush=True)
                break

    peak_alloc = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    log_out = ckpt_out.with_suffix(".train_log.json")
    log_out.write_text(
        json.dumps(
            {
                "ckpt_path": str(ckpt_out),
                "ckpt_sha256": sha256_file(ckpt_out),
                "train_videos": len(train_recs),
                "internal_val_videos": len(val_recs),
                "peak_vram_allocated_mib": peak_alloc,
                "peak_vram_reserved_mib": peak_res,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[SAVED] {ckpt_out} sha256={sha256_file(ckpt_out)} VRAM={peak_alloc}/{peak_res} MiB")


def _stats_ms(vals: Sequence[float], warmup: int = 5) -> dict[str, Any]:
    arr = np.asarray(list(vals[warmup:]) if len(vals) > warmup else list(vals), dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "warmup_excluded": warmup, "median_ms": 0.0, "mean_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    return {
        "count": int(arr.size),
        "warmup_excluded": int(min(warmup, len(vals))),
        "median_ms": round(float(np.median(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
    }


@torch.no_grad()
def cmd_eval(args: argparse.Namespace) -> None:
    dmr_root = Path("COMPARISON/DMR-JRG")
    cfg_path = dmr_root / "experiments/dense_activitynet/acnet.yaml"
    emb_dir = Path("data/processed/DMR-JRG embedding")
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    gt_source = json.loads(Path(args.gt_manifest).read_text(encoding="utf-8"))
    gt_by_qid = {str(r["query_id"]): r for r in gt_source["activitynet"]["records"]}

    gallery = list(manifest["gallery"])
    gal_raw_ids = [str(g["video_id"]) for g in gallery]
    gal_canon_ids = [canon_vid(g["video_id"]) for g in gallery]
    dur_by_vid = {str(g["video_id"]): float(g["duration_sec"]) for g in gallery}

    t_h5 = time.perf_counter()
    c3d_cache, missing_vids = load_pooled_c3d_for_videos(emb_dir / "sub_activitynet_v1-3.c3d.hdf5", gal_raw_ids)
    h5_load_sec = round(time.perf_counter() - t_h5, 3)

    vocab_enc = CleanVocabEncoder(emb_dir / "dmr_jrg_vocab_clean9207.pkl", emb_dir / "nltk_data")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, _ = load_patched_dmr_jrg_tan(dmr_root, cfg_path, device=device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.set_device(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

    # 1. Offline gallery encoding (`VPCMR` video branch)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_off = time.perf_counter()
    gal_vecs, valid_list = encode_video_retrieval_vecs(model, gal_raw_ids, c3d_cache, device=device, batch_size=32)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    offline_encode_sec = round(time.perf_counter() - t_off, 3)
    gal_vecs_gpu = gal_vecs.to(device)
    valid_np = np.asarray(valid_list, dtype=bool)

    # 2. Online E2E (`VPCMR` retrieval + `VTC-LD` grounding on top-1 retrieved video; plus optional top-k spans)
    e2e_preds: dict[str, Any] = {}
    e2e_lat_top1_ms: list[float] = []
    e2e_lat_ret_ms: list[float] = []

    for q in manifest["queries"]:
        qid = str(q["query_id"])
        clauses = list(q["clauses"])

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        chunks = chunk_clauses_for_dmr_jrg(clauses, max_sentences=MAX_DMR_JRG_SENTENCES)
        c_vs = [encode_paragraph_chunk_vecs_and_maps(model, ch, vocab_enc, device=device) for ch in chunks]
        q_vec = F.normalize(torch.stack(c_vs, dim=0).mean(dim=0, keepdim=True), dim=-1)
        sims = (q_vec @ gal_vecs_gpu.T).squeeze(0).cpu().numpy()
        ranked = rank_gallery_by_similarity(sims, gal_raw_ids, valid_mask=valid_np, top_k=20)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_ret_done = time.perf_counter()

        spans_by_vid: dict[str, list[dict[str, Any]]] = {}
        if ranked:
            top1_vid = ranked[0][0]
            top1_feat = c3d_cache[canon_vid(top1_vid)]
            spans_by_vid[top1_vid] = ground_clauses_on_video(
                model, clauses, top1_feat, dur_by_vid[top1_vid], vocab_enc, device=device
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_top1_done = time.perf_counter()

        e2e_lat_ret_ms.append((t_ret_done - t0) * 1000.0)
        e2e_lat_top1_ms.append((t_top1_done - t0) * 1000.0)

        for rank_vid, _ in ranked[1 : int(args.ground_top_k)]:
            rf = c3d_cache.get(canon_vid(rank_vid))
            if rf is not None:
                spans_by_vid[rank_vid] = ground_clauses_on_video(
                    model, clauses, rf, dur_by_vid[rank_vid], vocab_enc, device=device
                )

        e2e_preds[qid] = build_dmr_jrg_prediction_entry(ranked_videos=ranked, spans_by_video=spans_by_vid)

    # 3. Given-Video on ALL queries (evaluator supplies reference video_id, NO GT timestamps)
    gv_preds: dict[str, Any] = {}
    gv_lat_ms: list[float] = []
    gv_covered = 0
    for q in manifest["queries"]:
        qid = str(q["query_id"])
        ref_vid = str(gt_by_qid[qid]["video_id"])
        feat = c3d_cache.get(canon_vid(ref_vid))
        if feat is None:
            gv_preds[qid] = {"ranked_video_ids": [ref_vid], "top_k_results": [{"video_id": ref_vid, "event_spans": []}]}
            continue
        gv_covered += 1
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tg0 = time.perf_counter()
        spans = ground_clauses_on_video(
            model, list(q["clauses"]), feat, dur_by_vid.get(ref_vid, float(gt_by_qid[qid]["duration_sec"])), vocab_enc, device=device
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        gv_lat_ms.append((time.perf_counter() - tg0) * 1000.0)
        gv_preds[qid] = {"ranked_video_ids": [ref_vid], "top_k_results": [{"video_id": ref_vid, "event_spans": spans}]}

    peak_alloc = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0

    payload = {
        "system": "DMR-JRG (X7J92 clean-9207)",
        "manifest_name": manifest["name"],
        "manifest_sha256": manifest["manifest_sha256"],
        "ckpt_path": str(args.ckpt),
        "ckpt_sha256": sha256_file(Path(args.ckpt)),
        "c3d_coverage": {
            "gallery_total": len(gallery),
            "gallery_covered": int(sum(valid_list)),
            "gallery_missing": missing_vids,
            "given_video_queries_covered": gv_covered,
            "queries_total": len(manifest["queries"]),
        },
        "timing": {
            "h5_read_cache_sec": h5_load_sec,
            "offline_gallery_encode_sec": offline_encode_sec,
            "online_retrieval_latency": _stats_ms(e2e_lat_ret_ms, warmup=5),
            "online_e2e_top1_latency": _stats_ms(e2e_lat_top1_ms, warmup=5),
            "given_video_latency": _stats_ms(gv_lat_ms, warmup=5),
        },
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
        "e2e_preds": e2e_preds,
        "gv_preds": gv_preds,
    }
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"[DMR-JRG eval {manifest['name']}] cov={sum(valid_list)}/{len(gallery)} | E2E_med={payload['timing']['online_e2e_top1_latency']['median_ms']}ms p99={payload['timing']['online_e2e_top1_latency']['p99_ms']}ms | VRAM={peak_alloc}/{peak_res} MiB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("train", "eval"), required=True)
    parser.add_argument("--ckpt-out", default="COMPARISON/checkpoints/dmr_jrg_clean9207_best.pt")
    parser.add_argument("--ckpt", default="COMPARISON/checkpoints/dmr_jrg_clean9207_best.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--manifest", default="")
    parser.add_argument("--gt-manifest", default="")
    parser.add_argument("--ground-top-k", type=int, default=5)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    if args.mode == "train":
        cmd_train(args)
    else:
        cmd_eval(args)


if __name__ == "__main__":
    main()
