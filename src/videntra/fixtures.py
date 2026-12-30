"""Small FFmpeg-generated test media with independently specified rational times."""
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess

from .registry.store import sha256_file


def _build_fixtures_pyav(destination: Path, include_extended: bool = False) -> dict:
    """Pure-PyAV fallback fixture generator when external ffmpeg/ffprobe binaries are absent."""
    import av  # type: ignore
    import numpy as np  # type: ignore
    from .ingestion.probe import probe_media

    def _mux_video_audio(
        out_path: Path,
        pts_fractions: list[Fraction],
        *,
        codec_name: str = "ffv1",
        rate: int = 5,
        audio_start_sec: float | None = None,
        audio_dur_sec: float = 0.0,
        b_frames: bool = False,
    ) -> tuple[list[Fraction], Fraction | None]:
        tb = Fraction(1, 1000)
        with av.open(str(out_path), mode="w") as container:
            v_stream = container.add_stream(codec_name, rate=rate)
            v_stream.codec_context.width = 64
            v_stream.codec_context.height = 48
            v_stream.codec_context.pix_fmt = "yuv420p"
            v_stream.time_base = tb
            if b_frames and codec_name == "libx264":
                v_stream.codec_context.max_b_frames = 2
                v_stream.codec_context.gop_size = 5
            a_stream = None
            if audio_start_sec is not None and audio_dur_sec > 0.0:
                a_stream = container.add_stream("pcm_s16le", rate=16000)
                a_stream.time_base = tb

            for idx, pt_frac in enumerate(pts_fractions):
                arr = np.full((48, 64, 3), 24, dtype=np.uint8)
                # High-contrast synthetic stripes/boxes mimicking testsrc2 patterns for edge-based detectors
                x_off = (idx * 6) % 24
                arr[8:22, 6 + x_off : 34 + x_off] = [235, 235, 235]
                arr[12:18, 10 + x_off : 14 + x_off] = [20, 20, 20]
                arr[12:18, 18 + x_off : 22 + x_off] = [20, 20, 20]
                arr[12:18, 26 + x_off : 30 + x_off] = [20, 20, 20]
                arr[28:40, 12:52] = [210, 160, 40]
                arr[32:36, 16:48] = [15, 15, 15]
                vf = av.VideoFrame.from_ndarray(arr, format="rgb24").reformat(format="yuv420p")
                vf.pts = int(round(float(pt_frac) * 1000.0))
                vf.time_base = tb
                for pkt in v_stream.encode(vf):
                    container.mux(pkt)
            for pkt in v_stream.encode():
                container.mux(pkt)

            if a_stream is not None and audio_start_sec is not None:
                n_samples = max(1, int(round(audio_dur_sec * 16000)))
                t_a = np.arange(n_samples, dtype=np.float32) / 16000.0
                pcm = (np.sin(2.0 * np.pi * 440.0 * t_a) * 12000.0).astype(np.int16).reshape(1, -1)
                af = av.AudioFrame.from_ndarray(pcm, format="s16", layout="mono")
                af.sample_rate = 16000
                af.pts = int(round(audio_start_sec * 1000.0))
                af.time_base = tb
                for pkt in a_stream.encode(af):
                    container.mux(pkt)
                for pkt in a_stream.encode(None):
                    container.mux(pkt)

        with av.open(str(out_path), mode="r") as reader:
            v_s = reader.streams.video[0]
            obs_v = [Fraction(f.pts) * v_s.time_base for f in reader.decode(video=0) if f.pts is not None]
            obs_delay = None
            if reader.streams.audio:
                a_s = reader.streams.audio[0]
                a_frames = [f for f in reader.decode(audio=0) if f.pts is not None]
                if a_frames and obs_v:
                    obs_delay = Fraction(a_frames[0].pts) * a_s.time_base - obs_v[0]
                elif audio_start_sec is not None and obs_v:
                    obs_delay = Fraction(round(audio_start_sec * 1000), 1000) - obs_v[0]
            return obs_v, obs_delay

    specs = {
        "cfr": ([Fraction(i, 5) for i in range(5)], False),
        "vfr": ([Fraction(i, 5) for i in (0, 1, 3, 4, 6)], False),
        "nonzero_pts": ([Fraction(2) + Fraction(i, 5) for i in range(5)], False),
        "audio_delay": ([Fraction(i, 5) for i in range(5)], True),
    }

    reports = []
    for name, (expected, audio) in specs.items():
        path = destination / f"{name}.mkv"
        actual, delay = _mux_video_audio(
            path,
            expected,
            audio_start_sec=0.35 if audio else None,
            audio_dur_sec=0.4 if audio else 0.0,
        )
        reports.append({
            "name": name,
            "file": path.name,
            "sha256": sha256_file(path),
            "expected_video_times": [str(t) for t in expected],
            "observed_video_times": [str(t) for t in actual],
            "origin": str(expected[0]),
            "expected_audio_delay": "7/20" if audio else None,
            "observed_audio_delay": str(delay) if delay is not None else None,
            "command": ["pyav"],
        })

    if include_extended:
        bf_path = destination / "b_frames.mkv"
        _mux_video_audio(
            bf_path,
            [Fraction(i, 10) for i in range(10)],
            codec_name="libx264",
            rate=10,
            b_frames=True,
        )
        reports.append({"name": "b_frames", "file": bf_path.name, "sha256": sha256_file(bf_path), "has_b_frames": True})

        preroll_path = destination / "audio_preroll.mkv"
        _mux_video_audio(
            preroll_path,
            [Fraction(i, 5) for i in range(5)],
            audio_start_sec=-0.2,
            audio_dur_sec=1.2,
        )
        reports.append({"name": "audio_preroll", "file": preroll_path.name, "sha256": sha256_file(preroll_path), "negative_audio_start": True})

        no_audio_path = destination / "no_audio.mkv"
        _mux_video_audio(no_audio_path, [Fraction(i, 5) for i in range(3)])
        reports.append({"name": "no_audio", "file": no_audio_path.name, "sha256": sha256_file(no_audio_path), "has_audio": False})

        corrupt_path = destination / "corrupt_tail.mkv"
        cfr_bytes = (destination / "cfr.mkv").read_bytes()
        corrupt_path.write_bytes(cfr_bytes[: int(len(cfr_bytes) * 0.6)])
        reports.append({"name": "corrupt_tail", "file": corrupt_path.name, "sha256": sha256_file(corrupt_path), "truncated": True})

        rep_path = destination / "repeated_pts.mkv"
        _mux_video_audio(rep_path, [Fraction(0), Fraction(0), Fraction(2, 5), Fraction(3, 5), Fraction(4, 5)])
        reports.append({"name": "repeated_pts", "file": rep_path.name, "sha256": sha256_file(rep_path), "repeated_pts": True})

    receipt = {
        "synthetic": True,
        "ffmpeg": f"pyav-{av.__version__}",
        "fixtures": reports,
    }
    with (destination / "receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
    return receipt


def run(command):
    return subprocess.run(command, check=True, capture_output=True, text=True, timeout=120).stdout


def probe(path: Path, *, frames=True):
    args = ["ffprobe", "-v", "error", "-show_streams", "-of", "json"]
    if frames:
        args += ["-show_frames"]
    return json.loads(run(args + [str(path)]))


def build_fixtures(destination: Path, include_extended: bool = False):
    """Build canonical and extended test fixtures."""
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise FileExistsError("Fixture destination must be empty; existing artifacts are preserved")

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        return _build_fixtures_pyav(destination, include_extended=include_extended)

    specs = {
        "cfr": ("N/(5*TB)", [Fraction(i, 5) for i in range(5)], False),
        "vfr": ("(N+floor(N/2))/(5*TB)", [Fraction(i, 5) for i in [0, 1, 3, 4, 6]], False),
        "nonzero_pts": ("N/(5*TB)+2/TB", [Fraction(2) + Fraction(i, 5) for i in range(5)], False),
        "audio_delay": ("N/(5*TB)", [Fraction(i, 5) for i in range(5)], True),
    }

    reports = []
    for name, (expression, expected, audio) in specs.items():
        path = destination / (name + ".mkv")
        command = [
            "ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "lavfi",
            "-i", "testsrc2=size=64x48:rate=5:duration=1",
        ]
        if audio:
            command += [
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=0.4",
                "-filter_complex", "[0:v]setpts=" + expression + "[v];[1:a]asetpts=PTS+0.35/TB[a]",
                "-map", "[v]", "-map", "[a]", "-c:a", "pcm_s16le",
            ]
        else:
            command += ["-vf", "setpts=" + expression, "-an"]
        command += ["-c:v", "ffv1", "-fps_mode", "passthrough", "-avoid_negative_ts", "disabled", str(path)]
        run(command)
        observed = probe(path)
        streams = {s["index"]: s for s in observed["streams"]}
        video = [f for f in observed["frames"] if f["media_type"] == "video"]
        actual = [int(f["pts"]) * Fraction(streams[f["stream_index"]]["time_base"]) for f in video]
        if actual != expected:
            raise ValueError(f"Fixture {name} changed timestamps: {actual} != {expected}")
        audio_frames = [f for f in observed["frames"] if f["media_type"] == "audio"]
        delay = None
        if audio:
            first = audio_frames[0]
            delay = int(first["pts"]) * Fraction(streams[first["stream_index"]]["time_base"]) - expected[0]
            if delay != Fraction(35, 100):
                raise ValueError("Audio delay was normalized away")
        reports.append({
            "name": name,
            "file": path.name,
            "sha256": sha256_file(path),
            "expected_video_times": [str(t) for t in expected],
            "observed_video_times": [str(t) for t in actual],
            "origin": str(expected[0]),
            "expected_audio_delay": "7/20" if audio else None,
            "observed_audio_delay": str(delay) if delay is not None else None,
            "command": command,
        })

    if include_extended:
        # 1. B-frames fixture with H.264
        bf_path = destination / "b_frames.mkv"
        bf_cmd = [
            "ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "lavfi",
            "-i", "testsrc2=size=64x48:rate=10:duration=1",
            "-c:v", "libx264", "-bf", "2", "-g", "5",
            str(bf_path),
        ]
        run(bf_cmd)
        reports.append({
            "name": "b_frames",
            "file": bf_path.name,
            "sha256": sha256_file(bf_path),
            "command": bf_cmd,
            "has_b_frames": True,
        })

        # 2. Audio preroll (negative start timestamp)
        preroll_path = destination / "audio_preroll.mkv"
        preroll_cmd = [
            "ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "lavfi",
            "-i", "testsrc2=size=64x48:rate=5:duration=1",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=1.2",
            "-filter_complex", "[0:v]setpts=PTS[v];[1:a]asetpts=PTS-0.2/TB[a]",
            "-map", "[v]", "-map", "[a]", "-c:v", "ffv1", "-c:a", "pcm_s16le",
            "-avoid_negative_ts", "disabled", str(preroll_path),
        ]
        run(preroll_cmd)
        reports.append({
            "name": "audio_preroll",
            "file": preroll_path.name,
            "sha256": sha256_file(preroll_path),
            "command": preroll_cmd,
            "negative_audio_start": True,
        })

        # 3. No audio fixture
        no_audio_path = destination / "no_audio.mkv"
        no_audio_cmd = [
            "ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "lavfi",
            "-i", "testsrc2=size=64x48:rate=5:duration=0.6",
            "-c:v", "ffv1", "-an", str(no_audio_path),
        ]
        run(no_audio_cmd)
        reports.append({
            "name": "no_audio",
            "file": no_audio_path.name,
            "sha256": sha256_file(no_audio_path),
            "command": no_audio_cmd,
            "has_audio": False,
        })

        # 4. Truncated / corrupt tail file
        corrupt_path = destination / "corrupt_tail.mkv"
        cfr_bytes = (destination / "cfr.mkv").read_bytes()
        # Truncate at 60% of file size
        corrupt_path.write_bytes(cfr_bytes[: int(len(cfr_bytes) * 0.6)])
        reports.append({
            "name": "corrupt_tail",
            "file": corrupt_path.name,
            "sha256": sha256_file(corrupt_path),
            "truncated": True,
        })

        # 5. Repeated PTS fixture
        rep_path = destination / "repeated_pts.mkv"
        rep_cmd = [
            "ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "lavfi",
            "-i", "testsrc2=size=64x48:rate=5:duration=1",
            "-vf", "setpts=if(eq(N\\,1)\\,0\\,N)/(5*TB)",
            "-c:v", "ffv1", "-fps_mode", "passthrough", "-avoid_negative_ts", "disabled",
            "-an", str(rep_path),
        ]
        run(rep_cmd)
        reports.append({
            "name": "repeated_pts",
            "file": rep_path.name,
            "sha256": sha256_file(rep_path),
            "command": rep_cmd,
            "repeated_pts": True,
        })

    receipt = {
        "synthetic": True,
        "ffmpeg": run(["ffmpeg", "-version"]).splitlines()[0],
        "fixtures": reports,
    }
    with (destination / "receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
    return receipt
