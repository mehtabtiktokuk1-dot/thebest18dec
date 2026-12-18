import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_single_file_edition_unpacks_and_runs(tmp_path):
    sys.path.insert(0, str(ROOT / "tools"))
    import make_bundle
    out, _ = make_bundle.build(tmp_path / "clipper.py")
    assert out.stat().st_size < 3_000_000
    r = subprocess.run([sys.executable, str(out), "--version"], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0 and r.stdout.startswith("Stream Clipper 3.")
    rt = tmp_path / ".clipper_runtime"
    assert (rt / "streamclip" / "cli.py").exists() and (rt / "models" / "yunet.onnx").exists()
    assert (rt / "assets" / "fonts" / "Anton-Regular.ttf").exists()
    stamp = (rt / ".digest").read_text()
    subprocess.run([sys.executable, str(out), "--version"], capture_output=True, cwd=tmp_path)   # second run: no re-unpack
    assert (rt / ".digest").read_text() == stamp
