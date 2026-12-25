"""Download the SGDSNet release checkpoint and verify its SHA-256."""
from pathlib import Path
import hashlib
import json
import urllib.request


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "weights/manifest.json").read_text(encoding="utf-8"))
    target = root / "weights/sgdsnet.pth"
    if target.is_file():
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == manifest["sha256"]:
                print("Weights already downloaded and verified.")
                return
    partial = target.with_suffix(".pth.part")
    request = urllib.request.Request(manifest["download_url"], headers={"User-Agent": "SGDSNet"})
    digest = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
        while block := response.read(1024 * 1024):
            output.write(block)
            digest.update(block)
    if partial.stat().st_size != manifest["bytes"] or digest.hexdigest() != manifest["sha256"]:
        partial.unlink()
        raise RuntimeError("Downloaded checkpoint failed size or checksum verification")
    partial.replace(target)
    print("Downloaded and verified weights/sgdsnet.pth")


if __name__ == "__main__":
    main()
