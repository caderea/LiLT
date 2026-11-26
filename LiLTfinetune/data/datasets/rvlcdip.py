# coding=utf-8
"""
RVL-CDIP dataset for LiLT document classification.

Expected layout (official RVL-CDIP release):
    <data_dir>/images/imagesa/a/a/a/aaa06d00/aaa06d00.tif
    <data_dir>/labels/train.txt   # "imagesq/q/o/c/qoc54c00/0060000331.tif 11"
    <data_dir>/labels/val.txt
    <data_dir>/labels/test.txt
OCR results (produced by tools/ocr_rvlcdip.py, or any OCR converted to the same JSON format):
    <ocr_dir>/imagesq/q/o/c/qoc54c00/0060000331.json
    {"width": W, "height": H,
     "words": [{"text": "...", "box": [x0, y0, x1, y1], "line": 3}, ...]}   # pixel coords, line = line id

Images and OCR are read on the fly (pre-rendering 400k images into Arrow would need ~60 GB).
"""
import json
import logging
import os

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

logger = logging.getLogger(__name__)

RVLCDIP_LABELS = [
    "letter",
    "form",
    "email",
    "handwritten",
    "advertisement",
    "scientific report",
    "scientific publication",
    "specification",
    "file folder",
    "news article",
    "budget",
    "invoice",
    "presentation",
    "questionnaire",
    "resume",
    "memo",
]


def normalize_bbox(box, width, height):
    x0, y0, x1, y1 = box
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    clip = lambda v: max(0, min(1000, int(v)))
    return [clip(1000 * x0 / width), clip(1000 * y0 / height), clip(1000 * x1 / width), clip(1000 * y1 / height)]


def merge_boxes(boxes):
    x0, y0, x1, y1 = zip(*boxes)
    return [min(x0), min(y0), max(x1), max(y1)]


def load_ocr(json_path, box_level="line"):
    """Return (words, normalized boxes). box_level='line' gives every word the box of its text line
    (segment-level boxes, as LiLT uses on FUNSD); 'word' keeps the word box."""
    with open(json_path, "r", encoding="utf8") as f:
        ocr = json.load(f)
    w, h = ocr["width"], ocr["height"]
    items = [it for it in ocr["words"] if it["text"].strip()]
    words = [it["text"] for it in items]
    if box_level == "line":
        line_boxes = {}
        for it in items:
            line_boxes.setdefault(it.get("line", id(it)), []).append(it["box"])
        line_boxes = {k: merge_boxes(v) for k, v in line_boxes.items()}
        boxes = [line_boxes[it.get("line", id(it))] for it in items]
    else:
        boxes = [it["box"] for it in items]
    return words, [normalize_bbox(b, w, h) for b in boxes]


def load_image(path, size=224):
    """RVL-CDIP tif -> uint8 tensor (3, size, size), BGR (detectron2 / LayoutLMv2 convention)."""
    img = Image.open(path)
    img = img.convert("RGB").resize((size, size), resample=Image.BILINEAR)
    arr = np.asarray(img)[:, :, ::-1].copy()  # RGB -> BGR
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class RvlCdipDataset(Dataset):
    def __init__(
        self,
        data_dir,
        ocr_dir,
        split,
        tokenizer,
        max_seq_length=512,
        image_size=224,
        box_level="line",
        use_image=True,
        max_samples=None,
    ):
        self.image_dir = os.path.join(data_dir, "images")
        self.ocr_dir = ocr_dir
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.image_size = image_size
        self.box_level = box_level
        self.use_image = use_image

        label_file = os.path.join(data_dir, "labels", f"{split}.txt")
        self.samples = []
        with open(label_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rel, label = line.rsplit(" ", 1)
                self.samples.append((rel, int(label)))
        if max_samples is not None:
            self.samples = self.samples[:max_samples]
        logger.info("RVL-CDIP %s: %d samples", split, len(self.samples))

    def __len__(self):
        return len(self.samples)

    def _encode(self, words, boxes):
        if len(words) == 0:  # blank page / OCR found nothing
            words, boxes = [self.tokenizer.unk_token], [[0, 0, 0, 0]]
        enc = self.tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_seq_length,
            padding=False,
        )
        bbox = []
        for wid in enc.word_ids():
            if wid is None:  # <s>, </s>: same as run_funsd.py
                bbox.append([0, 0, 0, 0])
            else:
                bbox.append(boxes[wid])
        return enc["input_ids"], enc["attention_mask"], bbox

    def __getitem__(self, idx):
        rel, label = self.samples[idx]
        ocr_path = os.path.join(self.ocr_dir, os.path.splitext(rel)[0] + ".json")
        try:
            words, boxes = load_ocr(ocr_path, self.box_level)
        except (OSError, ValueError, KeyError) as e:
            logger.warning("OCR missing/broken for %s (%s); using empty text", rel, e)
            words, boxes = [], []
        input_ids, attention_mask, bbox = self._encode(words, boxes)
        item = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "bbox": bbox,
            "labels": label,
        }
        if self.use_image:
            try:
                item["image"] = load_image(os.path.join(self.image_dir, rel), self.image_size)
            except Exception as e:  # RVL-CDIP has a few unreadable tifs
                logger.warning("Cannot read image %s (%s); using a blank page", rel, e)
                item["image"] = torch.full((3, self.image_size, self.image_size), 255, dtype=torch.uint8)
        return item


class DataCollatorForDocumentClassification:
    def __init__(self, pad_token_id, pad_to_multiple_of=None):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of:
            m = self.pad_to_multiple_of
            max_len = (max_len + m - 1) // m * m
        input_ids, attention_mask, bbox = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            attention_mask.append(f["attention_mask"] + [0] * pad)
            bbox.append(f["bbox"] + [[0, 0, 0, 0]] * pad)
        batch = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "bbox": torch.tensor(bbox, dtype=torch.long),
            "labels": torch.tensor([f["labels"] for f in features], dtype=torch.long),
        }
        if "image" in features[0]:
            batch["image"] = torch.stack([f["image"] for f in features])
        return batch
