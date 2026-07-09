import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalGuidedAttentionPooling(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.local_proj = nn.Linear(hidden_size, hidden_size)
        self.global_proj = nn.Linear(hidden_size, hidden_size)
        self.score_proj = nn.Linear(hidden_size, 1)

    def forward(self, local_states, global_state, mask):
        global_query = self.global_proj(global_state).unsqueeze(1)
        scores = self.score_proj(
            torch.tanh(self.local_proj(local_states) + global_query)
        ).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.bmm(weights.unsqueeze(1), local_states).squeeze(1)
        return pooled, weights


class GatedFusion(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, h_global, h_local):
        gate = torch.sigmoid(self.gate_proj(torch.cat([h_global, h_local], dim=-1)))
        fused = gate * h_global + (1.0 - gate) * h_local
        return fused, gate


class HierarchicalMHStigmaClassifier(nn.Module):
    def __init__(self, encoder, hidden_size, num_labels, fusion_mode="gated"):
        super().__init__()
        self.encoder = encoder
        self.hidden_size = hidden_size
        self.num_labels = num_labels
        self.fusion_mode = str(fusion_mode or "gated").strip().lower()
        self.local_pooling = GlobalGuidedAttentionPooling(hidden_size=hidden_size)
        self.fusion = GatedFusion(hidden_size=hidden_size)
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, num_labels),
        )

    def _encode_cls(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state[:, 0, :]

    def forward(
        self,
        global_input_ids,
        global_attention_mask,
        local_input_ids,
        local_attention_mask,
        local_turn_mask,
        labels=None,
    ):
        h_global = self._encode_cls(global_input_ids, global_attention_mask)
        batch_size, num_turns, seq_len = local_input_ids.shape

        if self.fusion_mode == "global_only":
            h_local = torch.zeros_like(h_global)
            attention_weights = h_global.new_zeros((batch_size, num_turns))
            gate = torch.ones_like(h_global)
            h_fused = h_global
            logits = self.classifier(h_fused)
            output = {
                "logits": logits,
                "h_global": h_global,
                "h_local": h_local,
                "h_fused": h_fused,
                "attention_weights": attention_weights,
                "gate": gate,
            }
            if labels is not None:
                output["loss"] = F.cross_entropy(logits, labels)
            return output

        flat_local_input_ids = local_input_ids.reshape(batch_size * num_turns, seq_len)
        flat_local_attention_mask = local_attention_mask.reshape(batch_size * num_turns, seq_len)
        h_local_all = self._encode_cls(
            flat_local_input_ids,
            flat_local_attention_mask,
        ).reshape(batch_size, num_turns, self.hidden_size)

        h_local, attention_weights = self.local_pooling(
            h_local_all,
            h_global,
            local_turn_mask,
        )
        h_fused, gate = self.fusion(h_global, h_local)
        logits = self.classifier(h_fused)

        output = {
            "logits": logits,
            "h_global": h_global,
            "h_local": h_local,
            "h_fused": h_fused,
            "attention_weights": attention_weights,
            "gate": gate,
        }
        if labels is not None:
            output["loss"] = F.cross_entropy(logits, labels)
        return output
