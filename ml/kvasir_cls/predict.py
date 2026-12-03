"""Inference on arbitrary images or a short video.

Images:
    .venv/bin/python ml/kvasir_cls/predict.py photo1.jpg photo2.jpg ...
Video (samples one frame per second via OpenCV, no ffmpeg needed):
    .venv/bin/python ml/kvasir_cls/predict.py --video clip.mp4 --fps 2

Prints the predicted class with softmax confidence and the top-3 alternatives.
"""
import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

from dataset import (CLASSES, build_model, device, get_transforms, russian_names)


def load_model(weights="models/kvasir_cls/best.pt"):
    ckpt = torch.load(weights, map_location="cpu")
    arch = ckpt.get("arch", "resnet50")
    size = ckpt.get("size", 224)
    model = build_model(arch)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device())
    model.eval()
    return model, size


@torch.no_grad()
def predict_image(model, transform, image, dev):
    x = transform(image).unsqueeze(0).to(dev)
    probs = model(x).softmax(1)[0].cpu().numpy()
    order = probs.argsort()[::-1]
    return order, probs


def fmt(order, probs, names_ru, k=3):
    lines = []
    for idx in order[:k]:
        lines.append(f"  {probs[idx]*100:5.1f}%  {CLASSES[idx]} ({names_ru.get(CLASSES[idx], CLASSES[idx])})")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--weights", default="models/kvasir_cls/best.pt")
    ap.add_argument("--video", default=None)
    ap.add_argument("--fps", type=float, default=2.0)
    args = ap.parse_args()

    model, size = load_model(args.weights)
    dev = device()
    names_ru = russian_names()
    tf = get_transforms(False, size)

    if args.video:
        import cv2
        cap = cv2.VideoCapture(args.video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        stride = max(1, int(round(fps / args.fps)))
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % stride == 0:
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                order, probs = predict_image(model, tf, img, dev)
                t = i / fps
                print(f"t={t:6.2f}s  -> {CLASSES[order[0]]} ({probs[order[0]]*100:.1f}%)")
            i += 1
        cap.release()
        return

    for p in args.paths:
        img = Image.open(p).convert("RGB")
        order, probs = predict_image(model, tf, img, dev)
        print(f"{p}:")
        for line in fmt(order, probs, names_ru):
            print(line)
        print()


if __name__ == "__main__":
    main()
