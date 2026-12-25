"""Predict one aligned multisequence MRI slice and its clinical variables."""
import argparse
import json
from pathlib import Path
import torch
from sgdsnet import Predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="RGB PNG: R=T1, G=T2, B=T2-FS")
    parser.add_argument("--t1", type=Path)
    parser.add_argument("--t2", type=Path)
    parser.add_argument("--t2fs", type=Path)
    parser.add_argument("--clinical", required=True, type=Path, help="JSON with the 16 raw clinical variables")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda:0")
    parser.add_argument("--output", type=Path, help="Optional output JSON")
    args = parser.parse_args()
    if args.image is not None and any(v is not None for v in (args.t1, args.t2, args.t2fs)):
        parser.error("Choose --image or the three sequence inputs")
    if args.image is None and not all(v is not None for v in (args.t1, args.t2, args.t2fs)):
        parser.error("Supply --image or all three sequence inputs")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    clinical = json.loads(args.clinical.read_text(encoding="utf-8-sig"))
    predictor = Predictor(weights=args.weights, device=args.device)
    result = predictor.predict(clinical, image=args.image, t1=args.t1, t2=args.t2, t2fs=args.t2fs)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
