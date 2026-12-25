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
    digest = hashlib.sha256()
    parts = manifest.get("parts", [{"url": manifest.get("download_url")}])
    with partial.open("wb") as output:
        for i, part in enumerate(parts, 1):
            print(f"Downloading part {i}/{len(parts)}", flush=True)
            request = urllib.request.Request(part["url"], headers={"User-Agent": "SGDSNet"})
            part_digest = hashlib.sha256()
            count = 0
            with urllib.request.urlopen(request, timeout=90) as response:
                while block := response.read(1024 * 1024):
                    output.write(block)
                    digest.update(block)
                    part_digest.update(block)
                    count += len(block)
            if "sha256" in part and (count != part["bytes"] or part_digest.hexdigest() != part["sha256"]):
                raise RuntimeError(f"Part {i} failed size or checksum verification")
    if partial.stat().st_size != manifest["bytes"] or digest.hexdigest() != manifest["sha256"]:
        partial.unlink()
        raise RuntimeError("Downloaded checkpoint failed size or checksum verification")
    partial.replace(target)
    print("Downloaded and verified weights/sgdsnet.pth")


if __name__ == "__main__":
    main()
