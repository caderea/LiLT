#!/usr/bin/env python
# coding=utf-8
"""
Extract the ResNeXt101-FPN visual backbone weights from a LayoutLMv2 checkpoint, so LiLT's
document-classification head can start from the same visual backbone as LayoutLMv2
(LiLT paper, Appendix B: "following LayoutLMv2").

    mkdir layoutlmv2-base-uncased
    wget https://huggingface.co/microsoft/layoutlmv2-base-uncased/resolve/main/pytorch_model.bin \
         -O layoutlmv2-base-uncased/pytorch_model.bin
    python tools/extract_visual_backbone.py \
         --layoutlmv2 layoutlmv2-base-uncased/pytorch_model.bin --out visual_backbone_layoutlmv2.pt

Note: LayoutLMv2 weights are released under CC BY-NC-SA 4.0 (non-commercial).
"""
import argparse

import torch

PREFIXES = ("layoutlmv2.visual.", "layoutxlm.visual.", "visual.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layoutlmv2", required=True, help="path to LayoutLMv2/LayoutXLM pytorch_model.bin")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    state = torch.load(args.layoutlmv2, map_location="cpu")
    out = {}
    for k, v in state.items():
        for pre in PREFIXES:
            if k.startswith(pre):
                out[k[len(pre):]] = v
                break
    n_bb = len([k for k in out if k.startswith("backbone.")])
    if n_bb == 0:
        raise SystemExit(
            "No visual backbone keys found. First keys in checkpoint: " + ", ".join(list(state.keys())[:10])
        )
    torch.save(out, args.out)
    print(f"saved {n_bb} backbone tensors (+{len(out) - n_bb} others: {[k for k in out if not k.startswith('backbone.')]}) to {args.out}")


if __name__ == "__main__":
    main()
