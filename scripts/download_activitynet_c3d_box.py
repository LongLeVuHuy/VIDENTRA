"""Resumable multi-threaded downloader for `sub_activitynet_v1-3.c3d.hdf5` from Rochester Box mirror."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request
import zipfile

SHARED_NAME = "8znalh6y5e82oml2lr7to8s6ntab6mav"
PARTS: list[tuple[str, str, int]] = [
    ("activitynet_v1-3.part-00", "811314868950", 5368709120),
    ("activitynet_v1-3.part-01", "811314635594", 5368709120),
    ("activitynet_v1-3.part-02", "811315745950", 5368709120),
    ("activitynet_v1-3.part-03", "811319917005", 5368709120),
    ("activitynet_v1-3.part-04", "811328696131", 5368709120),
    ("activitynet_v1-3.part-05", "811332257727", 4726529740),
]
CHUNK_BYTES = 16 * 1024 * 1024
MAX_WORKERS = 12


def _download_chunk(url: str, start: int, end: int, out_path: Path, retries: int = 6) -> int:
    expected = end - start + 1
    if out_path.exists() and out_path.stat().st_size == expected:
        return expected
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end}"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) == expected:
                tmp = out_path.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(out_path)
                return expected
        except Exception as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"Chunk {start}-{end} failed: {exc}") from exc
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"Chunk {start}-{end} size mismatch")


def download_part(name: str, file_id: str, total_size: int, part_dir: Path) -> Path:
    final_part = part_dir / name
    if final_part.exists() and final_part.stat().st_size == total_size:
        print(f"[SKIP] {name} already complete ({total_size} bytes)", flush=True)
        return final_part

    url = f"https://rochester.app.box.com/index.php?rm=box_download_shared_file&shared_name={SHARED_NAME}&file_id=f_{file_id}"
    chunk_dir = part_dir / f"{name}_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    ranges: list[tuple[int, int, Path]] = []
    pos = 0
    idx = 0
    while pos < total_size:
        end = min(total_size - 1, pos + CHUNK_BYTES - 1)
        ranges.append((pos, end, chunk_dir / f"c_{idx:05d}"))
        pos = end + 1
        idx += 1

    t0 = time.perf_counter()
    done_bytes = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futs = [pool.submit(_download_chunk, url, s, e, p) for s, e, p in ranges]
        for fut in as_completed(futs):
            done_bytes += fut.result()

    tmp_final = final_part.with_suffix(".assembling")
    with open(tmp_final, "wb") as out:
        for _, _, p in ranges:
            with open(p, "rb") as src:
                shutil.copyfileobj(src, out, length=8 * 1024 * 1024)
    tmp_final.replace(final_part)
    shutil.rmtree(chunk_dir, ignore_errors=True)
    dt = time.perf_counter() - t0
    print(f"[DONE] {name}: {total_size/(1024**3):.2f} GB in {dt:.1f}s ({(total_size/(1024**2))/max(0.1,dt):.2f} MB/s)", flush=True)
    return final_part


def main() -> None:
    emb_dir = Path("data/processed/DMR-JRG embedding")
    emb_dir.mkdir(parents=True, exist_ok=True)
    target_h5 = emb_dir / "sub_activitynet_v1-3.c3d.hdf5"
    receipt_path = emb_dir / "c3d_download_receipt.json"

    if not target_h5.exists():
        tmp_dir = emb_dir / "_tmp_c3d_parts"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        part_paths: list[Path] = []
        for name, fid, sz in PARTS:
            part_paths.append(download_part(name, fid, sz, tmp_dir))

        temp_zip = tmp_dir / "temp.zip"
        expected_zip_size = sum(sz for _, _, sz in PARTS)
        if not (temp_zip.exists() and temp_zip.stat().st_size == expected_zip_size):
            print("[MERGE] Concatenating 6 parts into temp.zip ...", flush=True)
            with open(temp_zip, "wb") as out:
                for p in part_paths:
                    with open(p, "rb") as src:
                        shutil.copyfileobj(src, out, length=16 * 1024 * 1024)
                    p.unlink(missing_ok=True)

        print("[EXTRACT] Extracting sub_activitynet_v1-3.c3d.hdf5 ...", flush=True)
        with zipfile.ZipFile(temp_zip, "r") as zf:
            names = zf.namelist()
            h5_member = next((n for n in names if n.endswith("sub_activitynet_v1-3.c3d.hdf5")), None)
            if h5_member is None:
                raise RuntimeError(f"sub_activitynet_v1-3.c3d.hdf5 not found in archive: {names}")
            tmp_h5 = emb_dir / "_tmp_sub_activitynet_v1-3.c3d.hdf5"
            with zf.open(h5_member) as src, open(tmp_h5, "wb") as dst:
                shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
            tmp_h5.replace(target_h5)

        shutil.rmtree(tmp_dir, ignore_errors=True)

    import h5py

    h = hashlib.sha256()
    with open(target_h5, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    sha = h.hexdigest()
    with h5py.File(target_h5, "r") as hf:
        keys = list(hf.keys())
        sample_key = keys[0]
        sample_shape = list(hf[sample_key]["c3d_features"].shape)
    info = {
        "path": str(target_h5),
        "size_bytes": target_h5.stat().st_size,
        "sha256": sha,
        "num_videos": len(keys),
        "sample_key": sample_key,
        "sample_shape": sample_shape,
    }
    receipt_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("[VERIFIED]", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
