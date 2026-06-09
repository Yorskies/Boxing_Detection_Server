"""
Boxing Punch Classifier - Arsitektur Model PyTorch
===================================================
Bidirectional LSTM + Attention Mechanism untuk klasifikasi 4 jenis pukulan tinju:
Hook, Jab, Straight, Uppercut.

Skenario 1 (Baseline): input_size=144, hidden_size=64, num_layers=1, num_classes=4
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, hidden_size):
        super(Attention, self).__init__()
        self.attention = nn.Linear(hidden_size * 2, 1, bias=False)

    def forward(self, lstm_outputs):
        # lstm_outputs shape: (batch_size, seq_length, hidden_size * 2)
        attn_scores = self.attention(lstm_outputs)        # (batch, seq, 1)
        attn_scores = torch.squeeze(attn_scores, -1)     # (batch, seq)
        attn_weights = F.softmax(attn_scores, dim=1)     # (batch, seq)
        attn_weights_expanded = attn_weights.unsqueeze(-1)  # (batch, seq, 1)
        context_vector = torch.sum(lstm_outputs * attn_weights_expanded, dim=1)
        return context_vector, attn_weights


class AttentionBiLSTM(nn.Module):
    def __init__(self, input_size=144, hidden_size=64, num_layers=1,
                 num_classes=4, dropout_rate=0.3):
        super(AttentionBiLSTM, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        lstm_dropout = dropout_rate if num_layers > 1 else 0.0

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout
        )

        self.attention = Attention(hidden_size)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        context_vector, _ = self.attention(lstm_out)
        out = self.dropout(context_vector)
        out = self.fc(out)
        return out
