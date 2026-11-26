# coding=utf-8
"""
LiLT for document classification (RVL-CDIP), following LiLT paper Appendix B:
pool the ResNeXt101-FPN visual feature into a global feature, concatenate it with the [CLS]
output feature and feed them into the final classification layer.

As in the repo's token-classification / RE heads, the [CLS] output feature is the concatenation of
the text-flow output and the layout-flow output (hidden_size + hidden_size // channel_shrink_ratio).
"""
import torch
from torch import nn
from torch.nn import CrossEntropyLoss
from transformers.modeling_outputs import SequenceClassifierOutput

from .modeling_LiLTRobertaLike import LiLTRobertaLikeModel, LiLTRobertaLikePreTrainedModel


class LiLTRobertaLikeForDocumentClassification(LiLTRobertaLikePreTrainedModel):
    _keys_to_ignore_on_load_unexpected = [r"pooler"]
    _keys_to_ignore_on_load_missing = [r"position_ids", r"visual", r"classifier"]

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.use_visual = getattr(config, "use_visual_backbone", True)

        self.lilt = LiLTRobertaLikeModel(config, add_pooling_layer=False)

        visual_dim = 0
        if self.use_visual:
            # imported lazily so a text+layout-only run does not need detectron2
            from ...modules.visual_backbone import VisualBackbone

            self.visual = VisualBackbone()
            visual_dim = self.visual.out_channels
            # FPN features are not normalized while transformer outputs are LayerNorm-ed;
            # a LayerNorm on the pooled visual vector keeps the three parts on a similar scale.
            self.visual_norm = nn.LayerNorm(visual_dim, eps=config.layer_norm_eps)

        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        cls_dim = config.hidden_size + config.hidden_size // config.channel_shrink_ratio + visual_dim
        self.classifier = nn.Linear(cls_dim, config.num_labels)

        self.init_weights()  # only touches Linear/Embedding/LayerNorm, never the conv backbone

    def load_visual_backbone(self, path):
        if not self.use_visual:
            return
        self.visual.load_pretrained(path)

    def forward(
        self,
        input_ids=None,
        bbox=None,
        image=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs, layout_outputs = self.lilt(
            input_ids,
            bbox=bbox,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        text_cls = outputs[0][:, 0]  # (B, hidden)
        layout_cls = layout_outputs[:, 0]  # (B, hidden / channel_shrink_ratio)
        feats = [text_cls, layout_cls]
        if self.use_visual:
            if image is None:
                raise ValueError("`image` is required when use_visual_backbone=True")
            visual = self.visual_norm(self.visual(image).to(text_cls.dtype))
            feats.append(visual)

        pooled = self.dropout(torch.cat(feats, dim=-1))
        logits = self.classifier(pooled)

        loss = None
        if labels is not None:
            loss = CrossEntropyLoss()(logits.view(-1, self.num_labels), labels.view(-1))

        if not return_dict:
            output = (logits,) + tuple(outputs[2:])
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
