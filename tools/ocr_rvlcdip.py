#!/usr/bin/env python
# coding=utf-8
"""
OCR every RVL-CDIP image with Tesseract and write one JSON per image:
    {"width": W, "height": H, "words": [{"text": str, "box": [x0,y0,x1,y1], "line": int}, ...]}

The LiLT paper used the commercial TextIn API for RVL-CDIP; Tesseract is the free substitute here.
If you have another OCR (TextIn, Azure Read, Google Vision, PaddleOCR...), just write the same JSON format
and the training code will use it unchanged; better OCR usually means higher accuracy.

Example:
    python tools/ocr_rvlcdip.py --data_dir /data/rvl-cdip --ocr_dir /data/rvl-cdip-ocr --num_workers 32
Runs are resumable: images whose JSON already exists are skipped.
"""
import argparse
import json
import os
from multiprocessing import Pool

os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # one tesseract thread per worker process

import pytesseract
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

ARGS = None


def ocr_one(rel):
    out_path = os.path.join(ARGS.ocr_dir, os.path.splitext(rel)[0] + ".json")
    if os.path.exists(out_path):
        return rel, "skip"
    try:
        img = Image.open(os.path.join(ARGS.data_dir, "images", rel)).convert("L")
        w, h = img.size
        d = pytesseract.image_to_data(
            img, lang=ARGS.lang, config=ARGS.tesseract_config, output_type=pytesseract.Output.DICT
        )
        line_ids, words = {}, []
        for i, text in enumerate(d["text"]):
            text = text.strip()
            if not text or float(d["conf"][i]) < ARGS.min_conf:
                continue
            key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
            line = line_ids.setdefault(key, len(line_ids))
            x0, y0 = d["left"][i], d["top"][i]
            words.append({"text": text, "box": [x0, y0, x0 + d["width"][i], y0 + d["height"][i]], "line": line})
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf8") as f:
            json.dump({"width": w, "height": h, "words": words}, f, ensure_ascii=False)
        os.replace(tmp, out_path)
        return rel, "ok"
    except Exception as e:  # corrupted tif etc.
        return rel, f"error: {e}"


def init_worker(args):
    global ARGS
    ARGS = args


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True, help="RVL-CDIP root containing images/ and labels/")
    p.add_argument("--ocr_dir", required=True)
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--num_workers", type=int, default=os.cpu_count())
    p.add_argument("--lang", default="eng")
    p.add_argument("--tesseract_config", default="--oem 1 --psm 3")
    p.add_argument("--min_conf", type=float, default=0.0, help="drop words with Tesseract confidence below this")
    p.add_argument("--limit", type=int, default=None, help="only OCR the first N images per split (for testing)")
    args = p.parse_args()

    rels = []
    for split in args.splits:
        with open(os.path.join(args.data_dir, "labels", f"{split}.txt")) as f:
            split_rels = [l.strip().rsplit(" ", 1)[0] for l in f if l.strip()]
        rels.extend(split_rels[: args.limit] if args.limit else split_rels)
    print(f"{len(rels)} images to process")

    n_ok = n_skip = n_err = 0
    with Pool(args.num_workers, initializer=init_worker, initargs=(args,)) as pool:
        for i, (rel, status) in enumerate(pool.imap_unordered(ocr_one, rels, chunksize=16), 1):
            if status == "ok":
                n_ok += 1
            elif status == "skip":
                n_skip += 1
            else:
                n_err += 1
                print(rel, status, flush=True)
            if i % 5000 == 0:
                print(f"{i}/{len(rels)} ok={n_ok} skip={n_skip} err={n_err}", flush=True)
    print(f"done: ok={n_ok} skip={n_skip} err={n_err}")


if __name__ == "__main__":
    main()
