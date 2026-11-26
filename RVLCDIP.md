# LiLT 在 RVL-CDIP 上的文档分类微调（复现论文 Table 5）

论文结果：LiLT[EN-R]BASE 95.68%，LiLT[InfoXLM]BASE 95.62%（RVL-CDIP 测试集准确率）。

## 方法（对应论文附录 B）

```
OCR 文本 + 框 ──► LiLT（文本流 + 版面流, BiACM）──► 文本 [CLS] (768) ┐
                                               └─► 版面 [CLS] (192) ├─ concat ─► dropout ─► Linear(16)
文档图像 224×224 ──► ResNeXt101-FPN (p2) ──► 全局平均池化 (256) ─► LayerNorm ┘
```

- LiLT 本身没有视觉分支。按论文，视觉特征**只在微调阶段**加入：用 ResNeXt101-FPN backbone 提取特征、池化成全局向量，和 [CLS] 拼接后送入分类层。backbone 的 detectron2 配置与 LayoutLMv2 完全一致。
- [CLS] 特征用"文本流输出 + 版面流输出"拼接，和仓库里 SER/RE 两个 head 的做法一致。
- 端到端微调所有参数（backbone 的 stem 和 res2 按 detectron2/LayoutLMv2 默认冻结，BN 是 FrozenBN）。
- 视觉向量上的 LayerNorm 是我加的，论文没写。作用是让未归一化的 FPN 特征和 Transformer 输出处在相近的尺度。

## 新增文件

| 文件 | 作用 |
| --- | --- |
| `tools/ocr_rvlcdip.py` | 用 Tesseract 对 40 万张图做 OCR，每张图输出一个 JSON（可断点续跑） |
| `tools/extract_visual_backbone.py` | 从 LayoutLMv2 checkpoint 中抽出 ResNeXt101-FPN 视觉权重 |
| `LiLTfinetune/modules/visual_backbone.py` | ResNeXt101-FPN backbone（同 LayoutLMv2 配置）+ 全局池化 |
| `LiLTfinetune/models/LiLTRobertaLike/modeling_LiLTRobertaLike_dc.py` | `LiLTRobertaLikeForDocumentClassification` |
| `LiLTfinetune/data/datasets/rvlcdip.py` | RVL-CDIP Dataset（运行时读图和 OCR）+ collator |
| `examples/run_rvlcdip.py` | 训练 / 验证 / 测试脚本（HF Trainer，风格同 `run_funsd.py`） |

原仓库文件没有任何改动。

## 0. 环境

需要 Linux + NVIDIA GPU，Mac 上跑不了（detectron2 + 40 万张图）。沿用仓库 README 的环境：

```bash
conda create -n liltfinetune python=3.7 && conda activate liltfinetune
conda install pytorch==1.7.1 torchvision==0.8.2 cudatoolkit=11.0 -c pytorch
python -m pip install detectron2==0.5 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu110/torch1.7/index.html
cd LiLT && pip install -r requirements.txt && pip install -e .
pip install pytesseract && sudo apt-get install -y tesseract-ocr   # OCR 用
pip install "Pillow<10"   # detectron2 0.5/0.6 用到了 Pillow 10 删掉的 Image.LINEAR
```

A100 可以用 cu110。H100 等新卡需要更新的 CUDA，这时要装新版 torch，并从源码编译 detectron2；`transformers==4.5.1` 一般仍能用。

## 1. 数据

下载 RVL-CDIP 官方版本（https://adamharley.com/rvl-cdip/ ），解压成：

```
/data/rvl-cdip/images/imagesa/...
/data/rvl-cdip/labels/{train,val,test}.txt
```

## 2. OCR

论文用的是商业 TextIn API，这里用 Tesseract 代替：

```bash
python tools/ocr_rvlcdip.py --data_dir /data/rvl-cdip --ocr_dir /data/rvl-cdip-ocr --num_workers 32
# 先小规模试跑：加 --limit 100
```

40 万张图大约要 100+ 个 CPU 核·小时，32 核约 3～5 小时。少数损坏的 tif 会打印 error；训练时这些样本会退化为空文本或白图，不会中断训练。

如果你能用更好的 OCR（TextIn、Azure Read、Google Vision、PaddleOCR 等），按下面格式写 JSON 即可，训练代码不用改。OCR 质量是影响最终准确率最大的因素之一：

```json
{"width": 754, "height": 1000,
 "words": [{"text": "INVOICE", "box": [63, 86, 174, 106], "line": 0}, ...]}
```

`box` 是原图像素坐标，`line` 是行号。默认 `--box_level line` 会让同一行的词共用该行的框（segment-level，同仓库 FUNSD 的做法）；`--box_level word` 则用词级框。

## 3. 预训练权重

**LiLT**（任选其一，见仓库 README）：

- `lilt-roberta-en-base`：直接下载 OneDrive 上的版本，或用 `gen_weight_roberta_like.py` 把 `lilt-only-base` 和 `roberta-base` 合并生成。
- `lilt-infoxlm-base`：对应 Table 5 的 LiLT[InfoXLM]。

**视觉 backbone**（推荐用 LayoutLMv2 的，与"following LayoutLMv2"一致）：

```bash
mkdir -p layoutlmv2-base-uncased
wget https://huggingface.co/microsoft/layoutlmv2-base-uncased/resolve/main/pytorch_model.bin \
     -O layoutlmv2-base-uncased/pytorch_model.bin
python tools/extract_visual_backbone.py \
     --layoutlmv2 layoutlmv2-base-uncased/pytorch_model.bin --out visual_backbone_layoutlmv2.pt
```

注意 LayoutLMv2 权重是 CC BY-NC-SA 4.0（非商用）。也可以改用 detectron2 model zoo 的 COCO `mask_rcnn_X_101_32x8d_FPN_3x` 的 `model_final_*.pkl`，直接传给 `--visual_backbone_path`。论文没说 LiLT 用的是哪份视觉初始化。

## 4. 微调

8 卡，全局 batch 64：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --nproc_per_node=8 examples/run_rvlcdip.py \
    --model_name_or_path lilt-roberta-en-base \
    --tokenizer_name roberta-base \
    --data_dir /data/rvl-cdip \
    --ocr_dir /data/rvl-cdip-ocr \
    --visual_backbone_path visual_backbone_layoutlmv2.pt \
    --output_dir dc_rvlcdip_lilt-roberta-en-base \
    --do_train --do_eval --do_predict \
    --max_steps 20000 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 32 \
    --learning_rate 2e-5 \
    --weight_decay 0.01 \
    --warmup_ratio 0.1 \
    --evaluation_strategy steps --eval_steps 5000 \
    --save_steps 5000 --save_total_limit 3 \
    --load_best_model_at_end --metric_for_best_model accuracy \
    --dataloader_num_workers 8 \
    --fp16
```

- 卡数不同时，调整 `--per_device_train_batch_size` 或加 `--gradient_accumulation_steps`，让全局 batch 保持 64。
- LiLT 论文没有给出 RVL-CDIP 的微调超参。上面的超参是我按同类模型（LayoutLM 系列 base 模型）在 RVL-CDIP 上的常见设置选的：20000 步约 4 个 epoch。如果验证集还在涨，可以加到 40000 步。
- 最优模型按**验证集**选，最终报告的是**测试集**结果（`test_results.json`），不要拿测试集调参。
- **InfoXLM 版本**：改成 `--model_name_or_path lilt-infoxlm-base --tokenizer_name xlm-roberta-base`。脚本看到参数里有 `xlm` 时会自动把 `tag.txt` 设为 multilingual，也可以用环境变量 `LILT_TAG=multilingual` 强制指定。
- **只用文本 + 版面的消融**：加 `--use_visual_backbone False`，不需要图像。注意仍需安装 detectron2：仓库原有的 `LiLTfinetune/data/data_collator.py` 在 import 时就会加载它。
- **快速冒烟测试**：加 `--max_train_samples 256 --max_val_samples 128 --max_test_samples 128 --max_steps 20`。
- 中断后用同样的命令重跑会自动从最近的 checkpoint 续训。

## 5. 输出

在 `--output_dir` 下：

- `test_results.json`：`test_accuracy` 就是对应 Table 5 的数字
- `test_per_class_accuracy.json`：16 个类别各自的准确率
- `test_predictions.txt`：每行 `图片路径 真实标签 预测标签`

## 和论文结果可能有差距的地方

1. **OCR**：论文用 TextIn，这里默认用 Tesseract。Tesseract 在 RVL-CDIP 这种低分辨率扫描件上错误较多，这通常是差距的主要来源。
2. **视觉 backbone 初始化**：论文没写。LayoutLMv2 的视觉权重经过文档预训练，比 COCO 权重更适合这个任务。
3. **微调超参和训练步数**：论文没写，需要自己调。
4. **头部细节**：池化方式（这里是 p2 全局平均池化）、视觉 LayerNorm、[CLS] 是否包含版面流，都是按论文描述做的合理实现，原作者没有公开这部分代码。
