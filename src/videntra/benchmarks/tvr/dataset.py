"""RAM-preloaded LMDB dataset & batch samplers for VIDENTRA-TVR.

Migrated from `work/external_benchmarks/tvr_videntra/{dataset,train_vcmr_stage2_v2}.py`
with deterministic `batches_sha256` and mid-epoch `start_batch_idx` support on
`LengthBucketBatchSampler`. Zero imports from `work.*` or `videntra.evaluation`.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import random
from time import perf_counter
from typing import Any, Iterator, Mapping, Sequence

import lmdb
import msgpack_numpy
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_TVR_FEATURE_ROOT = REPO_ROOT / "data/datasets/tvr/features/tvr_feature_release"
DEFAULT_TVR_DEV_DIR = REPO_ROOT / "work/external_benchmarks/tvr_dev"


def _l2_normalize_fp16(arr: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.size == 0:
        return a.astype(np.float16)
    norms = np.linalg.norm(a, axis=-1, keepdims=True) + eps
    return (a / norms).astype(np.float16)


class TVRFeatureBank:
    """In-memory float16 store for TVR train_sub + dev (never loads tvr_val_release)."""

    def __init__(
        self,
        *,
        feature_root: Path = DEFAULT_TVR_FEATURE_ROOT,
        video_names: Sequence[str],
        desc_ids: Sequence[int],
        max_ctx_len: int = 100,
        max_desc_len: int = 30,
    ) -> None:
        t0 = perf_counter()
        self.max_ctx_len = int(max_ctx_len)
        self.max_desc_len = int(max_desc_len)
        self.vis_feats: dict[str, np.ndarray] = {}
        self.sub_feats: dict[str, np.ndarray] = {}
        self.query_feats: dict[int, np.ndarray] = {}

        vid_path = feature_root / "video_feature/resnet_slowfast_1.5"
        sub_path = feature_root / "sub_query_feature/tvr_sub_pretrained_w_sub_query_max_cl-1.5"
        qry_path = feature_root / "sub_query_feature/tvr_query_pretrained_w_sub_query"

        unique_vids = sorted(set(video_names))
        unique_qids = sorted(set(int(d) for d in desc_ids))

        v_env = lmdb.open(str(vid_path), readonly=True, create=False, lock=False, readahead=False)
        with v_env.begin(buffers=True) as txn:
            for vn in unique_vids:
                raw = txn.get(vn.encode("utf-8"))
                if raw is None:
                    raise KeyError(f"Missing visual LMDB key: {vn}")
                arr = msgpack_numpy.loads(bytes(raw), raw=False)["features"][: self.max_ctx_len]
                self.vis_feats[vn] = _l2_normalize_fp16(arr)
        v_env.close()

        s_env = lmdb.open(str(sub_path), readonly=True, create=False, lock=False, readahead=False)
        with s_env.begin(buffers=True) as txn:
            for vn in unique_vids:
                raw = txn.get(vn.encode("utf-8"))
                if raw is None:
                    self.sub_feats[vn] = np.zeros((0, 768), dtype=np.float16)
                    continue
                with io.BytesIO(bytes(raw)) as r:
                    arr = np.load(r, allow_pickle=True)["features"][: self.max_ctx_len]
                self.sub_feats[vn] = _l2_normalize_fp16(arr)
        s_env.close()

        q_env = lmdb.open(str(qry_path), readonly=True, create=False, lock=False, readahead=False)
        with q_env.begin(buffers=True) as txn:
            for did in unique_qids:
                raw = txn.get(str(did).encode("utf-8"))
                if raw is None:
                    raise KeyError(f"Missing query LMDB key: {did}")
                with io.BytesIO(bytes(raw)) as r:
                    arr = np.load(r, allow_pickle=True)["features"][: self.max_desc_len]
                self.query_feats[did] = _l2_normalize_fp16(arr)
        q_env.close()

        vis_mb = sum(a.nbytes for a in self.vis_feats.values()) / (1024.0 * 1024.0)
        sub_mb = sum(a.nbytes for a in self.sub_feats.values()) / (1024.0 * 1024.0)
        qry_mb = sum(a.nbytes for a in self.query_feats.values()) / (1024.0 * 1024.0)
        self.load_sec = round(perf_counter() - t0, 2)
        self.ram_mb = round(vis_mb + sub_mb + qry_mb, 1)
        print(
            f"[TVRFeatureBank] loaded {len(unique_vids)} videos + {len(unique_qids)} queries "
            f"in {self.load_sec:.1f}s (vis={vis_mb:.0f}MB, sub={sub_mb:.0f}MB, qry={qry_mb:.0f}MB, total={self.ram_mb:.0f}MB)",
            flush=True,
        )


def _pad_seq_fp16(arr: np.ndarray, max_len: int, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    n = min(int(arr.shape[0]), max_len) if arr.ndim == 2 else 0
    out = torch.zeros((max_len, dim), dtype=torch.float16)
    mask = torch.zeros((max_len,), dtype=torch.bool)
    if n > 0:
        out[:n] = torch.from_numpy(arr[:n])
        mask[:n] = True
    return out, mask


class TVRRetrievalTrainDataset(Dataset):
    """Query-video pair dataset for Stage-1 InfoNCE training on tvr_train_sub."""

    def __init__(self, rows: Sequence[Mapping[str, Any]], bank: TVRFeatureBank) -> None:
        self.rows = list(rows)
        self.bank = bank

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        r = self.rows[index]
        did = int(r["desc_id"])
        vn = str(r["vid_name"])
        q_arr = self.bank.query_feats[did]
        v_arr = self.bank.vis_feats[vn]
        s_arr = self.bank.sub_feats[vn]
        return {
            "desc_id": did,
            "vid_name": vn,
            "q_arr": q_arr,
            "v_arr": v_arr,
            "s_arr": s_arr,
        }


def collate_tvr_train_batch(
    batch: Sequence[Mapping[str, Any]],
    max_q_len: int = 30,
    max_v_len: int = 100,
) -> dict[str, Any]:
    bs = len(batch)
    q_max = min(max_q_len, max(1, max(int(x["q_arr"].shape[0]) for x in batch)))
    v_max = min(max_v_len, max(1, max(int(x["v_arr"].shape[0]) for x in batch)))
    s_max = min(max_v_len, max(1, max(int(x["s_arr"].shape[0]) for x in batch)))

    q_feat = torch.zeros((bs, q_max, 768), dtype=torch.float16)
    q_mask = torch.zeros((bs, q_max), dtype=torch.bool)
    v_feat = torch.zeros((bs, v_max, 4352), dtype=torch.float16)
    v_mask = torch.zeros((bs, v_max), dtype=torch.bool)
    s_feat = torch.zeros((bs, s_max, 768), dtype=torch.float16)
    s_mask = torch.zeros((bs, s_max), dtype=torch.bool)

    for i, item in enumerate(batch):
        qa = item["q_arr"]
        nq = min(int(qa.shape[0]), q_max)
        if nq > 0:
            q_feat[i, :nq] = torch.from_numpy(qa[:nq])
            q_mask[i, :nq] = True

        va = item["v_arr"]
        nv = min(int(va.shape[0]), v_max)
        if nv > 0:
            v_feat[i, :nv] = torch.from_numpy(va[:nv])
            v_mask[i, :nv] = True

        sa = item["s_arr"]
        ns = min(int(sa.shape[0]), s_max)
        if ns > 0:
            s_feat[i, :ns] = torch.from_numpy(sa[:ns])
            s_mask[i, :ns] = True

    return {
        "q_feat": q_feat,
        "q_mask": q_mask,
        "v_feat": v_feat,
        "v_mask": v_mask,
        "s_feat": s_feat,
        "s_mask": s_mask,
    }


def extract_show_name(vid_name: str) -> str:
    """Extract TV show prefix from TVR vid_name (e.g., 'friends_s09...' -> 'friends', 's04e04...' -> 'bbt')."""
    vn = str(vid_name)
    if vn.startswith("s") and len(vn) >= 3 and vn[1:3].isdigit():
        return "bbt"
    return vn.split("_", 1)[0]


class UniqueVideoBatchSampler(Sampler[list[int]]):
    """Yields unique-vid_name batches mixing 50% same-show hard-negative batches and 50% global batches."""

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        batch_size: int,
        seed: int = 20261214,
        same_show_prob: float = 0.5,
    ) -> None:
        self.vid_names = [str(r["vid_name"]) for r in rows]
        self.shows = [extract_show_name(v) for v in self.vid_names]
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.same_show_prob = float(same_show_prob)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _pop_unique_batch(
        self,
        indices: list[int],
        rng: random.Random,
        target_size: int,
    ) -> tuple[list[int], list[int]]:
        rng.shuffle(indices)
        batch: list[int] = []
        seen: set[str] = set()
        rem: list[int] = []
        for idx in indices:
            vn = self.vid_names[idx]
            if vn not in seen and len(batch) < target_size:
                batch.append(idx)
                seen.add(vn)
            else:
                rem.append(idx)
        return batch, rem

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        by_show: dict[str, list[int]] = {}
        for idx, sh in enumerate(self.shows):
            by_show.setdefault(sh, []).append(idx)

        show_batches: list[list[int]] = []
        leftover: list[int] = []
        for sh, idxs in by_show.items():
            rng.shuffle(idxs)
            split_k = int(len(idxs) * self.same_show_prob)
            pool_sh = idxs[:split_k]
            leftover.extend(idxs[split_k:])
            while len(pool_sh) >= max(32, self.batch_size // 2):
                b, rem = self._pop_unique_batch(pool_sh, rng, self.batch_size)
                if len(b) >= max(32, self.batch_size // 2):
                    show_batches.append(b)
                    pool_sh = rem
                else:
                    leftover.extend(b)
                    leftover.extend(rem)
                    pool_sh = []
                    break
            leftover.extend(pool_sh)

        rng.shuffle(leftover)
        global_batches: list[list[int]] = []
        cur_batch: list[int] = []
        seen_vids: set[str] = set()
        deferred: list[int] = []

        for idx in leftover:
            vn = self.vid_names[idx]
            if vn in seen_vids:
                deferred.append(idx)
                continue
            cur_batch.append(idx)
            seen_vids.add(vn)
            if len(cur_batch) == self.batch_size:
                global_batches.append(cur_batch)
                cur_batch = []
                seen_vids.clear()
                still_deferred: list[int] = []
                for d_idx in deferred:
                    d_vn = self.vid_names[d_idx]
                    if d_vn not in seen_vids and len(cur_batch) < self.batch_size:
                        cur_batch.append(d_idx)
                        seen_vids.add(d_vn)
                    else:
                        still_deferred.append(d_idx)
                deferred = still_deferred

        pool = deferred
        if len(cur_batch) >= 16:
            global_batches.append(cur_batch)
        while pool:
            b, nxt = self._pop_unique_batch(pool, rng, self.batch_size)
            if len(b) >= 16:
                global_batches.append(b)
            if len(nxt) == len(pool):
                break
            pool = nxt

        all_batches = show_batches + global_batches
        rng.shuffle(all_batches)
        for b in all_batches:
            yield b

    def __len__(self) -> int:
        return max(1, len(self.vid_names) // self.batch_size)


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Adaptive jittered length-bucketed sampler with deterministic digest and mid-epoch resume."""

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        bank: TVRFeatureBank,
        batch_size: int = 24,
        *,
        long_batch_size: int = 12,
        long_thr: int = 72,
        max_v_len: int = 100,
        jitter: float = 8.0,
        seed: int = 20261214,
        start_batch_idx: int = 0,
    ) -> None:
        self.batch_size = int(batch_size)
        self.long_batch_size = int(long_batch_size)
        self.long_thr = int(long_thr)
        self.jitter = float(jitter)
        self.seed = int(seed)
        self.epoch = 0
        self.lengths = [min(max_v_len, max(1, int(bank.vis_feats[str(r["vid_name"])].shape[0]))) for r in rows]
        self._batches: list[list[int]] = []
        self.total_batches: int = 0
        self.batches_sha256: str = ""
        self._start_batch_idx: int = 0
        self.set_epoch(0, start_batch_idx=start_batch_idx)

    @property
    def start_batch_idx(self) -> int:
        return self._start_batch_idx

    @start_batch_idx.setter
    def start_batch_idx(self, value: int) -> None:
        idx = int(value)
        if isinstance(value, bool) or idx < 0 or idx > self.total_batches:
            raise ValueError(
                f"Invalid start_batch_idx={value!r}; expected integer in [0, {self.total_batches}]"
            )
        self._start_batch_idx = idx

    def set_epoch(self, ep: int, *, start_batch_idx: int = 0) -> None:
        self.epoch = int(ep)
        rng = random.Random(self.seed + self.epoch * 1009)
        order = sorted(
            range(len(self.lengths)),
            key=lambda i: self.lengths[i] + rng.uniform(-self.jitter, self.jitter),
        )
        short_idx = [i for i in order if self.lengths[i] <= self.long_thr]
        long_idx = [i for i in order if self.lengths[i] > self.long_thr]
        batches = [short_idx[i : i + self.batch_size] for i in range(0, len(short_idx), self.batch_size)]
        batches.extend(long_idx[i : i + self.long_batch_size] for i in range(0, len(long_idx), self.long_batch_size))
        rng.shuffle(batches)
        self._batches = batches
        self.total_batches = len(batches)
        self.batches_sha256 = hashlib.sha256(
            json.dumps(self._batches, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.start_batch_idx = start_batch_idx

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._batches[self._start_batch_idx :]

    def __len__(self) -> int:
        return max(0, self.total_batches - self._start_batch_idx)
