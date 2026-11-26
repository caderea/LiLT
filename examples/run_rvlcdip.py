#!/usr/bin/env python
# coding=utf-8
"""
Fine-tune LiLT on RVL-CDIP document classification (LiLT paper, Table 5 / Appendix B).

    python -m torch.distributed.launch --nproc_per_node=8 examples/run_rvlcdip.py \
        --model_name_or_path lilt-roberta-en-base --tokenizer_name roberta-base \
        --data_dir /data/rvl-cdip --ocr_dir /data/rvl-cdip-ocr \
        --visual_backbone_path visual_backbone_layoutlmv2.pt \
        --output_dir dc_rvlcdip_lilt-roberta-en-base --do_train --do_eval --do_predict ...
See RVLCDIP.md for the full recipe.
"""
import os
import sys

# The repo's config/tokenizer modules read tag.txt at import time (see examples/run_funsd.py).
_TAG = os.environ.get("LILT_TAG") or (
    "multilingual" if any("xlm" in a.lower() for a in sys.argv[1:]) else "monolingual"
)
with open("tag.txt", "w") as tagf:
    tagf.write(_TAG)

import json
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import LiLTfinetune  # noqa: F401  (registers the liltrobertalike config/tokenizer with transformers)
import transformers
from LiLTfinetune.data.datasets.rvlcdip import RVLCDIP_LABELS, DataCollatorForDocumentClassification, RvlCdipDataset
from LiLTfinetune.models.LiLTRobertaLike.modeling_LiLTRobertaLike_dc import LiLTRobertaLikeForDocumentClassification
from LiLTfinetune.models.model_args import ModelArguments
from transformers import AutoConfig, AutoTokenizer, HfArgumentParser, Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint, is_main_process

logger = logging.getLogger(__name__)


@dataclass
class DocClsArguments:
    data_dir: str = field(metadata={"help": "RVL-CDIP root with images/ and labels/{train,val,test}.txt"})
    ocr_dir: str = field(metadata={"help": "Directory of per-image OCR JSON (tools/ocr_rvlcdip.py)"})
    visual_backbone_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Initial ResNeXt101-FPN weights: output of tools/extract_visual_backbone.py (LayoutLMv2), "
            "or a detectron2 model-zoo X101-FPN .pkl. Ignored when resuming from a fine-tuned checkpoint."
        },
    )
    use_visual_backbone: bool = field(default=True, metadata={"help": "False = text+layout only ablation"})
    max_seq_length: int = field(default=512)
    image_size: int = field(default=224, metadata={"help": "LayoutLMv2 uses 224x224"})
    box_level: str = field(default="line", metadata={"help": "'line' (segment-level, default) or 'word'"})
    max_train_samples: Optional[int] = field(default=None)
    max_val_samples: Optional[int] = field(default=None)
    max_test_samples: Optional[int] = field(default=None)


def main():
    parser = HfArgumentParser((ModelArguments, DocClsArguments, TrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    last_checkpoint = None
    if os.path.isdir(training_args.output_dir) and training_args.do_train and not training_args.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 0:
            raise ValueError(
                f"Output directory ({training_args.output_dir}) already exists and is not empty. "
                "Use --overwrite_output_dir to overcome."
            )
        elif last_checkpoint is not None:
            logger.info(f"Checkpoint detected, resuming training at {last_checkpoint}.")

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logger.setLevel(logging.INFO if is_main_process(training_args.local_rank) else logging.WARN)
    if is_main_process(training_args.local_rank):
        transformers.utils.logging.set_verbosity_info()
        transformers.utils.logging.enable_default_handler()
        transformers.utils.logging.enable_explicit_format()
    logger.info(f"tag.txt = {_TAG}")
    logger.info(f"Training/evaluation parameters {training_args}")
    set_seed(training_args.seed)

    num_labels = len(RVLCDIP_LABELS)
    config = AutoConfig.from_pretrained(
        model_args.config_name if model_args.config_name else model_args.model_name_or_path,
        num_labels=num_labels,
        id2label={i: l for i, l in enumerate(RVLCDIP_LABELS)},
        label2id={l: i for i, l in enumerate(RVLCDIP_LABELS)},
        finetuning_task="rvlcdip",
        cache_dir=model_args.cache_dir,
    )
    config.use_visual_backbone = data_args.use_visual_backbone
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
        use_fast=True,
        add_prefix_space=True,  # required for is_split_into_words with RoBERTa BPE
    )
    model = LiLTRobertaLikeForDocumentClassification.from_pretrained(
        model_args.model_name_or_path, config=config, cache_dir=model_args.cache_dir
    )
    # Only initialise the visual backbone when starting from a pre-trained (not yet fine-tuned) LiLT checkpoint.
    already_finetuned = os.path.exists(os.path.join(model_args.model_name_or_path, "config.json")) and getattr(
        AutoConfig.from_pretrained(model_args.model_name_or_path), "finetuning_task", None
    ) == "rvlcdip"
    if data_args.use_visual_backbone and not already_finetuned:
        if data_args.visual_backbone_path:
            model.load_visual_backbone(data_args.visual_backbone_path)
        else:
            logger.warning(
                "No --visual_backbone_path given: the ResNeXt101-FPN backbone starts from RANDOM weights. "
                "Expect clearly lower accuracy than the paper."
            )

    def build(split, max_samples):
        return RvlCdipDataset(
            data_args.data_dir,
            data_args.ocr_dir,
            split,
            tokenizer,
            max_seq_length=data_args.max_seq_length,
            image_size=data_args.image_size,
            box_level=data_args.box_level,
            use_image=data_args.use_visual_backbone,
            max_samples=max_samples,
        )

    train_dataset = build("train", data_args.max_train_samples) if training_args.do_train else None
    eval_dataset = build("val", data_args.max_val_samples) if training_args.do_eval else None
    test_dataset = build("test", data_args.max_test_samples) if training_args.do_predict else None

    data_collator = DataCollatorForDocumentClassification(
        pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8 if training_args.fp16 else None
    )

    def compute_metrics(p):
        preds = np.argmax(p.predictions, axis=-1)
        return {"accuracy": float((preds == p.label_ids).mean())}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    if training_args.do_train:
        checkpoint = last_checkpoint
        train_result = trainer.train(resume_from_checkpoint=checkpoint)
        trainer.save_model()
        metrics = train_result.metrics
        metrics["train_samples"] = len(train_dataset)
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()

    if training_args.do_eval:
        logger.info("*** Evaluate on val ***")
        metrics = trainer.evaluate()
        metrics["eval_samples"] = len(eval_dataset)
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    if training_args.do_predict:
        logger.info("*** Predict on test ***")
        predictions, labels, metrics = trainer.predict(test_dataset)
        preds = np.argmax(predictions, axis=-1)
        metrics["test_samples"] = len(test_dataset)
        per_class = {
            RVLCDIP_LABELS[c]: float((preds[labels == c] == c).mean()) for c in range(num_labels) if (labels == c).any()
        }
        trainer.log_metrics("test", metrics)
        trainer.save_metrics("test", metrics)
        if trainer.is_world_process_zero():
            with open(os.path.join(training_args.output_dir, "test_per_class_accuracy.json"), "w") as f:
                json.dump(per_class, f, indent=2)
            with open(os.path.join(training_args.output_dir, "test_predictions.txt"), "w") as f:
                for (rel, gold), p in zip(test_dataset.samples, preds):
                    f.write(f"{rel} {gold} {int(p)}\n")


def _mp_fn(index):
    main()


if __name__ == "__main__":
    main()
