#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Alternative Neural Network Architectures for RNG Evaluation

This script implements various neural network architectures for evaluating
the predictability of random number generators:
- Recurrent Neural Networks (LSTMs, GRUs, Bidirectional RNNs)
- Convolutional Neural Networks (1D CNNs, Dilated Convolutions)
- Hybrid models (CNN-LSTM, Attention-augmented RNNs)
- Advanced models (Temporal Convolutional Networks, Memory-augmented Networks)
- Transformer models (from consolidated_rng_evaluator.py)

These models can be used as alternatives to the transformer architecture in
consolidated_rng_evaluator.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


class LSTMModel(nn.Module):
    """LSTM-based model for sequence prediction"""
    def __init__(self, input_dim=1, hidden_dim=256, num_layers=2, output_dim=256, dropout=0.2):
        super(LSTMModel, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Input embedding
        self.embedding = nn.Linear(input_dim, hidden_dim)
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize parameters
        self._init_weights()
        
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
            elif 'weight' in name:
                nn.init.xavier_uniform_(param.data)
        
    def forward(self, x):
        # x shape: [batch_size, sequence_length]
        # Reshape to [batch, sequence_length, 1] for embedding
        x = x.unsqueeze(-1)
        
        # Pass through embedding
        x = self.embedding(x)
        
        # Pass through LSTM
        lstm_out, _ = self.lstm(x)
        
        # Use the final timestep for prediction
        x = lstm_out[:, -1, :]
        x = self.dropout(x)
        
        # Output layer
        x = self.fc(x)
        
        return x


class BiDirectionalLSTMModel(nn.Module):
    """Bidirectional LSTM-based model for sequence prediction"""
    def __init__(self, input_dim=1, hidden_dim=256, num_layers=2, output_dim=256, dropout=0.2):
        super(BiDirectionalLSTMModel, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Input embedding
        self.embedding = nn.Linear(input_dim, hidden_dim)
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,  # Divide by 2 since we'll have 2 directions
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize parameters
        self._init_weights()
        
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
            elif 'weight' in name:
                nn.init.xavier_uniform_(param.data)
        
    def forward(self, x):
        # x shape: [batch_size, sequence_length]
        # Reshape to [batch, sequence_length, 1] for embedding
        x = x.unsqueeze(-1)
        
        # Pass through embedding
        x = self.embedding(x)
        
        # Pass through Bidirectional LSTM
        lstm_out, _ = self.lstm(x)
        
        # Use the final timestep for prediction
        x = lstm_out[:, -1, :]
        x = self.dropout(x)
        
        # Output layer
        x = self.fc(x)
        
        return x


class GRUModel(nn.Module):
    """GRU-based model for sequence prediction"""
    def __init__(self, input_dim=1, hidden_dim=256, num_layers=2, output_dim=256, dropout=0.2):
        super(GRUModel, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Input embedding
        self.embedding = nn.Linear(input_dim, hidden_dim)
        
        # GRU layers
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize parameters
        self._init_weights()
        
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
            elif 'weight' in name:
                nn.init.xavier_uniform_(param.data)
        
    def forward(self, x):
        # x shape: [batch_size, sequence_length]
        # Reshape to [batch, sequence_length, 1] for embedding
        x = x.unsqueeze(-1)
        
        # Pass through embedding
        x = self.embedding(x)
        
        # Pass through GRU
        gru_out, _ = self.gru(x)
        
        # Use the final timestep for prediction
        x = gru_out[:, -1, :]
        x = self.dropout(x)
        
        # Output layer
        x = self.fc(x)
        
        return x


class Conv1DModel(nn.Module):
    """1D Convolutional model for sequence prediction"""
    def __init__(self, input_dim=1, hidden_dim=256, num_layers=2, output_dim=256, dropout=0.2, 
                 channels=None, kernel_sizes=None):
        super(Conv1DModel, self).__init__()
        
        # Set default parameters
        if channels is None:
            channels = [hidden_dim // 4, hidden_dim // 2, hidden_dim]
        if kernel_sizes is None:
            kernel_sizes = [3, 5, 7]
            
        # Ensure we have the right number of layers
        if len(channels) < num_layers - 1:
            # Extend channels if needed
            channels.extend([hidden_dim] * (num_layers - 1 - len(channels)))
        if len(kernel_sizes) < num_layers - 1:
            # Repeat kernel sizes if needed
            kernel_sizes = kernel_sizes * ((num_layers - 1) // len(kernel_sizes) + 1)
            kernel_sizes = kernel_sizes[:num_layers - 1]
        
        # Input embedding
        self.embedding = nn.Linear(input_dim, channels[0])
        
        # Create convolutional layers with increasing channels and different kernel sizes
        conv_layers = []
        in_channels = channels[0]
        
        for i in range(num_layers - 1):
            out_channels = channels[min(i+1, len(channels)-1)]
            kernel_size = kernel_sizes[i]
            conv_layers.append(nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2))
            conv_layers.append(nn.ReLU())
            conv_layers.append(nn.BatchNorm1d(out_channels))
            if dropout > 0:
                conv_layers.append(nn.Dropout(dropout))
            in_channels = out_channels
        
        self.conv_layers = nn.Sequential(*conv_layers)
        
        # Global average pooling
        self.gap = nn.AdaptiveAvgPool1d(1)
        
        # Output layer
        self.fc = nn.Linear(in_channels, output_dim)
        
        # Initialize parameters
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
    def forward(self, x):
        # x shape: [batch_size, sequence_length]
        # Reshape to [batch, sequence_length, 1] for embedding
        x = x.unsqueeze(-1)
        
        # Pass through embedding
        x = self.embedding(x)
        
        # Transpose for 1D convolution: [batch, channels, seq_len]
        x = x.transpose(1, 2)
        
        # Pass through convolutional layers
        x = self.conv_layers(x)
        
        # Global average pooling
        x = self.gap(x).squeeze(-1)
        
        # Output layer
        x = self.fc(x)
        
        return x


class DilatedConvModel(nn.Module):
    """Dilated convolutional model for sequence prediction"""
    def __init__(self, input_dim=1, hidden_dim=256, num_layers=5, output_dim=256, dropout=0.2,
                 channels=None, kernel_size=3):
        super(DilatedConvModel, self).__init__()
        
        # Set default channels
        if channels is None:
            channels = hidden_dim
        
        # Input embedding
        self.embedding = nn.Linear(input_dim, channels)
        
        # Create dilated convolutional layers
        conv_layers = []
        for i in range(num_layers):
            dilation = 2 ** i  # Exponentially increasing dilation
            padding = (kernel_size - 1) * dilation // 2  # Maintain sequence length
            
            conv_layers.append(
                nn.Conv1d(
                    channels, 
                    channels, 
                    kernel_size=kernel_size, 
                    padding=padding, 
                    dilation=dilation
                )
            )
            conv_layers.append(nn.ReLU())
            conv_layers.append(nn.BatchNorm1d(channels))
            if dropout > 0:
                conv_layers.append(nn.Dropout(dropout))
        
        self.conv_layers = nn.Sequential(*conv_layers)
        
        # Global average pooling
        self.gap = nn.AdaptiveAvgPool1d(1)
        
        # Output layer
        self.fc = nn.Linear(channels, output_dim)
        
        # Initialize parameters
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
    def forward(self, x):
        # x shape: [batch_size, sequence_length]
        # Reshape to [batch, sequence_length, 1] for embedding
        x = x.unsqueeze(-1)
        
        # Pass through embedding
        x = self.embedding(x)
        
        # Transpose for 1D convolution: [batch, channels, seq_len]
        x = x.transpose(1, 2)
        
        # Pass through convolutional layers
        x = self.conv_layers(x)
        
        # Global average pooling
        x = self.gap(x).squeeze(-1)
        
        # Output layer
        x = self.fc(x)
        
        return x


class ResNetBlock(nn.Module):
    """Residual block for 1D sequence data"""
    def __init__(self, channels, kernel_size=3, dropout=0.2):
        super(ResNetBlock, self).__init__()
        
        padding = kernel_size // 2
        
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        residual = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += residual
        out = F.relu(out)
        
        return out


class ResNetModel(nn.Module):
    """ResNet-style architecture for sequence prediction"""
    def __init__(self, input_dim=1, hidden_dim=256, num_layers=4, output_dim=256, dropout=0.2,
                 channels=None):
        super(ResNetModel, self).__init__()
        
        # Set default channels
        if channels is None:
            channels = hidden_dim
        
        # Input embedding
        self.embedding = nn.Linear(input_dim, channels)
        
        # Initial convolution layer
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(channels)
        
        # Residual blocks (adjust number based on num_layers)
        # We use num_layers - 2 for ResNet blocks (accounting for initial conv and final fc)
        num_blocks = max(1, num_layers - 2)
        
        self.res_blocks = nn.Sequential(*[
            ResNetBlock(channels, dropout=dropout) for _ in range(num_blocks)
        ])
        
        # Global average pooling
        self.gap = nn.AdaptiveAvgPool1d(1)
        
        # Output layer
        self.fc = nn.Linear(channels, output_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize parameters
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
    def forward(self, x):
        # x shape: [batch_size, sequence_length]
        # Reshape to [batch, sequence_length, 1] for embedding
        x = x.unsqueeze(-1)
        
        # Pass through embedding
        x = self.embedding(x)
        
        # Transpose for 1D convolution: [batch, channels, seq_len]
        x = x.transpose(1, 2)
        
        # Initial convolution
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        
        # Pass through residual blocks
        x = self.res_blocks(x)
        
        # Global average pooling
        x = self.gap(x).squeeze(-1)
        x = self.dropout(x)
        
        # Output layer
        x = self.fc(x)
        
        return x


class CNNLSTMModel(nn.Module):
    """CNN-LSTM hybrid model for sequence prediction"""
    def __init__(self, input_dim=1, hidden_dim=256, num_layers=2, output_dim=256, dropout=0.2,
                 cnn_channels=None, kernel_sizes=None, lstm_hidden=None):
        super(CNNLSTMModel, self).__init__()
        
        # Set default parameters
        if cnn_channels is None:
            cnn_channels = hidden_dim // 2
        if kernel_sizes is None:
            kernel_sizes = [3, 5, 7]
        if lstm_hidden is None:
            lstm_hidden = hidden_dim
        
        self.lstm_hidden = lstm_hidden
        self.num_lstm_layers = max(1, num_layers // 2)  # Divide layers between CNN and LSTM
        
        # Input embedding
        self.embedding = nn.Linear(input_dim, cnn_channels)
        
        # CNN feature extractor (multiscale)
        self.convs = nn.ModuleList([
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=k, padding=k//2)
            for k in kernel_sizes
        ])
        
        # Batch normalization after convolution
        self.bn = nn.BatchNorm1d(cnn_channels * len(kernel_sizes))
        
        # LSTM for sequential feature processing
        self.lstm = nn.LSTM(
            input_size=cnn_channels * len(kernel_sizes),
            hidden_size=lstm_hidden,
            num_layers=self.num_lstm_layers,
            batch_first=True,
            dropout=dropout if self.num_lstm_layers > 1 else 0,
            bidirectional=False
        )
        
        # Output layers
        self.fc = nn.Linear(lstm_hidden, output_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize parameters
        self._init_weights()
        
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
            elif 'weight' in name:
                if len(param.shape) > 1:
                    nn.init.xavier_uniform_(param.data)
        
    def forward(self, x):
        # x shape: [batch_size, sequence_length]
        # Reshape to [batch, sequence_length, 1] for embedding
        x = x.unsqueeze(-1)
        
        # Pass through embedding
        x = self.embedding(x)
        
        # Transpose for 1D convolution: [batch, channels, seq_len]
        x = x.transpose(1, 2)
        
        # Apply multiscale convolutions and concatenate features
        conv_outputs = []
        for conv in self.convs:
            conv_outputs.append(F.relu(conv(x)))
        
        # Concatenate along channel dimension
        x = torch.cat(conv_outputs, dim=1)
        
        # Apply batch normalization
        x = self.bn(x)
        
        # Transpose back for LSTM: [batch, seq_len, channels]
        x = x.transpose(1, 2)
        
        # Pass through LSTM
        lstm_out, _ = self.lstm(x)
        
        # Use the final timestep for prediction
        x = lstm_out[:, -1, :]
        x = self.dropout(x)
        
        # Output layer
        x = self.fc(x)
        
        return x


class AttentionLayer(nn.Module):
    """Attention mechanism for RNN models"""
    def __init__(self, hidden_size):
        super(AttentionLayer, self).__init__()
        self.hidden_size = hidden_size
        self.attention = nn.Linear(hidden_size, 1)
        
    def forward(self, rnn_output):
        # rnn_output shape: [batch, seq_len, hidden_size]
        
        # Calculate attention weights
        attention_weights = self.attention(rnn_output)  # [batch, seq_len, 1]
        attention_weights = F.softmax(attention_weights, dim=1)  # [batch, seq_len, 1]
        
        # Apply attention weights to RNN output
        context = torch.sum(attention_weights * rnn_output, dim=1)  # [batch, hidden_size]
        
        return context, attention_weights


class AttentionRNNModel(nn.Module):
    """Attention-augmented RNN model for sequence prediction"""
    def __init__(self, input_dim=1, hidden_dim=256, num_layers=2, output_dim=256, dropout=0.2):
        super(AttentionRNNModel, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Input embedding
        self.embedding = nn.Linear(input_dim, hidden_dim)
        
        # RNN layers (can be LSTM or GRU)
        self.rnn = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        # Attention mechanism
        self.attention = AttentionLayer(hidden_dim)
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize parameters
        self._init_weights()
        
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
            elif 'weight' in name:
                nn.init.xavier_uniform_(param.data)
        
    def forward(self, x):
        # x shape: [batch_size, sequence_length]
        # Reshape to [batch, sequence_length, 1] for embedding
        x = x.unsqueeze(-1)
        
        # Pass through embedding
        x = self.embedding(x)
        
        # Pass through RNN
        rnn_output, _ = self.rnn(x)
        
        # Apply attention mechanism
        context, attention_weights = self.attention(rnn_output)
        
        # Apply dropout
        context = self.dropout(context)
        
        # Output layer
        x = self.fc(context)
        
        return x


class TCNBlock(nn.Module):
    """Temporal Convolutional Network block with residual connection"""
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout=0.2):
        super(TCNBlock, self).__init__()
        
        # Calculate padding to maintain sequence length
        # For causal convolution: (kernel_size - 1) * dilation
        self.padding = (kernel_size - 1) * dilation
        
        # First dilated convolution
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=0, dilation=dilation
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.dropout1 = nn.Dropout(dropout)
        
        # Second dilated convolution
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size,
            padding=0, dilation=dilation
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout2 = nn.Dropout(dropout)
        
        # Residual connection
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        
    def forward(self, x):
        # Store original for residual connection
        res_x = x
        
        # Apply padding manually to ensure same sizes
        x = F.pad(x, (self.padding, 0))
        
        # First convolutional block
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout1(x)
        
        # Apply padding again for second conv
        x = F.pad(x, (self.padding, 0))
        
        # Second convolutional block
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout2(x)
        
        # Process residual connection
        residual = self.residual(res_x)
        
        # Add residual connection - ensure sizes match
        x = x[:, :, -residual.size(2):]  # Trim output to match residual size
        x = x + residual
        x = F.relu(x)
        
        return x


class TCNModel(nn.Module):
    """Temporal Convolutional Network model for sequence prediction"""
    def __init__(self, input_dim=1, hidden_dim=256, num_layers=4, output_dim=256, dropout=0.2,
                 num_channels=None, kernel_size=3):
        super(TCNModel, self).__init__()
        
        # Set default parameters
        if num_channels is None:
            # Create increasing channel sizes based on hidden_dim and num_layers
            base_channels = hidden_dim // 2
            num_channels = [base_channels * (2**i) for i in range(min(num_layers, 4))]
            # If we need more layers than we have channels, repeat the last channel size
            if len(num_channels) < num_layers:
                num_channels.extend([num_channels[-1]] * (num_layers - len(num_channels)))
            # Truncate if we have more channels than layers
            num_channels = num_channels[:num_layers]
        
        layers = []
        
        # Input embedding
        self.embedding = nn.Linear(input_dim, num_channels[0])
        
        # TCN blocks with increasing dilation
        for i in range(len(num_channels)):
            dilation = 2 ** i
            in_channels = num_channels[i-1] if i > 0 else num_channels[0]
            out_channels = num_channels[i]
            
            layers.append(
                TCNBlock(in_channels, out_channels, kernel_size, dilation, dropout)
            )
        
        self.tcn_blocks = nn.Sequential(*layers)
        
        # Global average pooling
        self.gap = nn.AdaptiveAvgPool1d(1)
        
        # Output layer
        self.fc = nn.Linear(num_channels[-1], output_dim)
        
        # Initialize parameters
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
    def forward(self, x):
        # x shape: [batch_size, sequence_length]
        # Reshape to [batch, sequence_length, 1] for embedding
        x = x.unsqueeze(-1)
        
        # Pass through embedding
        x = self.embedding(x)
        
        # Transpose for 1D convolution: [batch, channels, seq_len]
        x = x.transpose(1, 2)
        
        # Pass through TCN blocks
        x = self.tcn_blocks(x)
        
        # Global average pooling
        x = self.gap(x).squeeze(-1)
        
        # Output layer
        x = self.fc(x)
        
        return x


class EncoderCNNTransformer(nn.Module):
    """Encoder-Only Transformer with CNN Pre-processing"""
    def __init__(self, input_dim=1, hidden_dim=256, num_layers=4, output_dim=256, dropout=0.2,
                 cnn_channels=None, kernel_sizes=None, num_heads=8):
        super(EncoderCNNTransformer, self).__init__()
        
        # Set default parameters
        if cnn_channels is None:
            cnn_channels = hidden_dim // 2
        if kernel_sizes is None:
            kernel_sizes = [3, 5, 7]
        
        # Input embedding
        self.embedding = nn.Linear(input_dim, cnn_channels)
        
        # CNN feature extractor (multiscale)
        self.convs = nn.ModuleList([
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=k, padding=k//2)
            for k in kernel_sizes
        ])
        
        # Batch normalization after convolution
        self.bn = nn.BatchNorm1d(cnn_channels * len(kernel_sizes))
        
        # Projection layer to hidden dimension
        self.projection = nn.Linear(cnn_channels * len(kernel_sizes), hidden_dim)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(hidden_dim, dropout)
        
        # Transformer encoder (use half of the total layers for transformer)
        transformer_layers = max(1, num_layers // 2)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim*4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, output_dim)
        
        # Initialize parameters
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
    def forward(self, x):
        # x shape: [batch_size, sequence_length]
        # Reshape to [batch, sequence_length, 1] for embedding
        x = x.unsqueeze(-1)
        
        # Pass through embedding
        x = self.embedding(x)
        
        # Transpose for 1D convolution: [batch, channels, seq_len]
        x = x.transpose(1, 2)
        
        # Apply multiscale convolutions and concatenate features
        conv_outputs = []
        for conv in self.convs:
            conv_outputs.append(F.relu(conv(x)))
        
        # Concatenate along channel dimension
        x = torch.cat(conv_outputs, dim=1)
        
        # Apply batch normalization
        x = self.bn(x)
        
        # Transpose back: [batch, seq_len, channels]
        x = x.transpose(1, 2)
        
        # Project to hidden dimension
        x = self.projection(x)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Pass through transformer encoder
        x = self.transformer_encoder(x)
        
        # Use the final timestep for prediction
        x = x[:, -1, :]
        
        # Output layer
        x = self.fc(x)
        
        return x


# Reuse the PositionalEncoding class from consolidated_rng_evaluator.py
class PositionalEncoding(nn.Module):
    """Positional encoding for the transformer model"""
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        # x shape: [batch_size, seq_len, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class MemoryAugmentedRNN(nn.Module):
    """Memory-Augmented Neural Network for sequence prediction"""
    def __init__(self, input_dim=1, hidden_dim=256, num_layers=2, output_dim=256, dropout=0.2,
                 memory_size=None, memory_vector_dim=None):
        super(MemoryAugmentedRNN, self).__init__()
        
        # Set default parameters
        if memory_size is None:
            memory_size = 128
        if memory_vector_dim is None:
            memory_vector_dim = hidden_dim // 4
        
        self.hidden_dim = hidden_dim
        self.memory_size = memory_size
        self.memory_vector_dim = memory_vector_dim
        self.num_layers = num_layers
        
        # Input embedding
        self.embedding = nn.Linear(input_dim, hidden_dim)
        
        # RNN for encoding
        self.rnn = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Memory components
        self.memory_query = nn.Linear(hidden_dim, memory_vector_dim)
        self.memory_key = nn.Parameter(torch.randn(memory_size, memory_vector_dim))
        self.memory_value = nn.Parameter(torch.randn(memory_size, memory_vector_dim))
        
        # Output components
        self.output_projection = nn.Linear(hidden_dim + memory_vector_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize parameters
        self._init_weights()
        
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
            elif 'weight' in name:
                nn.init.xavier_uniform_(param.data)
        
    def forward(self, x):
        # x shape: [batch_size, sequence_length]
        # Reshape to [batch, sequence_length, 1] for embedding
        x = x.unsqueeze(-1)
        batch_size = x.size(0)
        
        # Pass through embedding
        x = self.embedding(x)
        
        # Pass through RNN
        rnn_output, _ = self.rnn(x)
        
        # Use the final hidden state for memory lookup
        last_hidden = rnn_output[:, -1, :]  # [batch, hidden_dim]
        
        # Create query vectors
        query = self.memory_query(last_hidden)  # [batch, memory_vector_dim]
        
        # Calculate attention over memory
        query = query.unsqueeze(1)  # [batch, 1, memory_vector_dim]
        memory_key = self.memory_key.unsqueeze(0).expand(batch_size, -1, -1)  # [batch, memory_size, memory_vector_dim]
        
        # Cosine similarity between query and keys
        attention = F.softmax(torch.bmm(query, memory_key.transpose(1, 2)).squeeze(1), dim=1)  # [batch, memory_size]
        
        # Retrieve from memory
        memory_value = self.memory_value.unsqueeze(0).expand(batch_size, -1, -1)  # [batch, memory_size, memory_vector_dim]
        read_memory = torch.bmm(attention.unsqueeze(1), memory_value).squeeze(1)  # [batch, memory_vector_dim]
        
        # Combine RNN output and memory
        combined = torch.cat([last_hidden, read_memory], dim=1)  # [batch, hidden_dim + memory_vector_dim]
        
        # Final processing
        x = self.output_projection(combined)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc(x)
        
        return x


class TransformerModel(nn.Module):
    """Transformer-based model for sequence prediction"""
    def __init__(self, input_dim=1, hidden_dim=256, num_heads=8, num_layers=6, output_dim=256, dropout=0.1):
        super(TransformerModel, self).__init__()
        
        # Embedding layer to transform integer inputs to hidden_dim
        self.embedding = nn.Linear(input_dim, hidden_dim)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(hidden_dim, dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim*4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output layers
        self.fc = nn.Linear(hidden_dim, output_dim)
        
        # Initialize parameters
        self._init_weights()
        
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
                
    def forward(self, x):
        # x shape: [batch_size, sequence_length]
        # Reshape to [batch, sequence_length, 1] for embedding
        x = x.unsqueeze(-1)
        
        # Pass through embedding
        x = self.embedding(x)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Pass through transformer encoder
        x = self.transformer_encoder(x)
        
        # Use the final timestep for prediction
        x = x[:, -1, :]
        
        # Output layer
        x = self.fc(x)
        
        return x


class EnhancedTransformerModel(nn.Module):
    """Enhanced Transformer model optimized for random number prediction"""
    def __init__(self, input_dim=1, hidden_dim=256, num_heads=8, num_layers=6, output_dim=256, 
                 dropout=0.1, use_gelu=True, layer_norm_eps=1e-5, attention_dropout=0.1):
        super(EnhancedTransformerModel, self).__init__()
        
        # Embedding layer with learnable scale
        self.embedding = nn.Linear(input_dim, hidden_dim)
        self.embedding_scale = nn.Parameter(torch.ones(1))
        
        # Positional encoding with learnable weights
        self.pos_encoder = LearnablePositionalEncoding(hidden_dim, dropout)
        
        # Enhanced transformer encoder with GELU and Layer Normalization improvements
        encoder_layers = []
        for _ in range(num_layers):
            encoder_layer = EnhancedTransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim*4,
                dropout=dropout,
                attention_dropout=attention_dropout,
                use_gelu=use_gelu,
                layer_norm_eps=layer_norm_eps,
                batch_first=True
            )
            encoder_layers.append(encoder_layer)
        
        self.transformer_layers = nn.ModuleList(encoder_layers)
        
        # Layer normalization before output
        self.norm = nn.LayerNorm(hidden_dim, eps=layer_norm_eps)
        
        # Output layers with residual connections
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        
        # Initialize parameters with special attention to weight distributions
        self._init_weights()
        
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                # Careful initialization for better gradient flow
                nn.init.xavier_uniform_(p, gain=1.0)
        
    def forward(self, x):
        # x shape: [batch_size, sequence_length]
        # Reshape to [batch, sequence_length, 1] for embedding
        x = x.unsqueeze(-1)
        
        # Pass through embedding with learnable scale
        x = self.embedding(x) * self.embedding_scale
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Pass through transformer layers with residual connections
        for layer in self.transformer_layers:
            x = layer(x)
        
        # Apply final normalization
        x = self.norm(x)
        
        # Use the final timestep for prediction
        x = x[:, -1, :]
        
        # Output through additional MLP for better feature extraction
        residual = x
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = x + residual  # Residual connection
        x = self.fc2(x)
        
        return x

class EnhancedTransformerEncoderLayer(nn.Module):
    """Enhanced transformer encoder layer with optimizations for pattern detection"""
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1, 
                 attention_dropout=0.1, use_gelu=True, layer_norm_eps=1e-5, batch_first=True):
        super(EnhancedTransformerEncoderLayer, self).__init__()
        
        # Multi-head attention with specific dropout for attention weights
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=attention_dropout,
            batch_first=batch_first
        )
        
        # Implementation of Feedforward model with GELU
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        # Layer normalization with configurable epsilon
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        
        # Dropout layers
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
        # Activation function selection
        self.activation = F.gelu if use_gelu else F.relu
        
    def forward(self, src):
        # Multi-head attention with pre-norm architecture
        src2 = self.norm1(src)
        src2, _ = self.self_attn(src2, src2, src2)
        src = src + self.dropout1(src2)
        
        # Feedforward with pre-norm architecture
        src2 = self.norm2(src)
        src2 = self.linear1(src2)
        src2 = self.activation(src2)
        src2 = self.dropout(src2)
        src2 = self.linear2(src2)
        src = src + self.dropout2(src2)
        
        return src

class LearnablePositionalEncoding(nn.Module):
    """Learnable positional encoding for better pattern detection"""
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(LearnablePositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create learnable positional embeddings
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_len, d_model))
        
        # Initialize with sinusoidal encoding for better starting point
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        
        self.pos_embedding.data[0, :, 0::2] = torch.sin(position * div_term)
        self.pos_embedding.data[0, :, 1::2] = torch.cos(position * div_term)
        
    def forward(self, x):
        # x shape: [batch_size, seq_len, d_model]
        x = x + self.pos_embedding[:, :x.size(1), :]
        return self.dropout(x)

class BinaryPatternCNN(nn.Module):
    """CNN specifically designed to detect binary patterns in random sequences"""
    def __init__(self, input_dim=1, hidden_dim=256, num_layers=4, output_dim=256, dropout=0.2,
                 binary_filters=True):
        super(BinaryPatternCNN, self).__init__()
        
        # Input embedding with specialized normalization
        self.embedding = nn.Linear(input_dim, hidden_dim)
        self.batch_norm_input = nn.BatchNorm1d(hidden_dim)
        
        # Generate exponentially increasing dilations for wide receptive field
        dilations = [2**i for i in range(num_layers)]
        
        # Custom binary pattern filters if enabled
        if binary_filters:
            # Create fixed binary pattern filters and make them learnable
            pattern_size = 3
            num_patterns = 8
            # Changed from (num_patterns, 1, pattern_size) to include channel dimension
            binary_patterns = torch.randn(num_patterns, hidden_dim, pattern_size)
            binary_patterns = (binary_patterns > 0).float() * 2 - 1  # Convert to -1 and 1
            self.binary_pattern_filters = nn.Parameter(binary_patterns, requires_grad=True)
            
            # Add a projection layer to map pattern results back to hidden_dim channels
            self.pattern_projection = nn.Conv1d(num_patterns, hidden_dim, kernel_size=1)
        
        # Convolutional layers with various kernel sizes to detect different patterns
        self.conv_layers = nn.ModuleList()
        for i, dilation in enumerate(dilations):
            kernel_size = 3
            padding = (kernel_size - 1) * dilation // 2
            
            layer = nn.Sequential(
                nn.Conv1d(
                    hidden_dim if i > 0 else hidden_dim,
                    hidden_dim,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    padding=padding
                ),
                nn.BatchNorm1d(hidden_dim),
                nn.PReLU(),
                nn.Dropout(dropout)
            )
            self.conv_layers.append(layer)
        
        # Add special bit correlation layer
        self.bit_correlation = BitCorrelationLayer(hidden_dim)
        
        # Global pooling options to capture sequence-wide patterns
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.gmp = nn.AdaptiveMaxPool1d(1)
        
        # Output layers
        self.fc = nn.Linear(hidden_dim * 2, output_dim)  # x2 for concatenated avg and max pooling
        
        # Initialize parameters
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def binary_pattern_extraction(self, x):
        # Apply binary pattern filters
        batch_size, channels, seq_len = x.shape
        
        # Apply pattern matching via convolution
        # No need to reshape binary filters, they already have the correct shape
        patterns = F.conv1d(
            x, 
            self.binary_pattern_filters,
            padding=self.binary_pattern_filters.shape[2]//2
        )
        
        # Apply nonlinearity to accentuate matches
        patterns = torch.tanh(patterns)
        
        # Project pattern features back to hidden_dim channels
        patterns = self.pattern_projection(patterns)
        
        return patterns
        
    def forward(self, x):
        # x shape: [batch_size, sequence_length]
        # Reshape to [batch, sequence_length, 1] for embedding
        x = x.unsqueeze(-1)
        
        # Pass through embedding
        x = self.embedding(x)
        
        # Transpose for 1D convolution: [batch, channels, seq_len]
        x = x.transpose(1, 2)
        
        # Apply batch norm to input
        x = self.batch_norm_input(x)
        
        # Apply binary pattern extraction if enabled
        if hasattr(self, 'binary_pattern_filters'):
            pattern_features = self.binary_pattern_extraction(x)
            x = x + pattern_features  # Add as residual
        
        # Pass through convolutional layers with residual connections
        residual = x
        for i, conv_layer in enumerate(self.conv_layers):
            x = conv_layer(x)
            # Add residual every 2 layers
            if i % 2 == 1:
                x = x + residual
                residual = x
        
        # Apply bit correlation
        x = self.bit_correlation(x)
        
        # Apply global pooling - both average and max to capture different statistics
        avg_pool = self.gap(x).squeeze(-1)
        max_pool = self.gmp(x).squeeze(-1)
        
        # Concatenate pooling results
        x = torch.cat([avg_pool, max_pool], dim=1)
        
        # Output layer
        x = self.fc(x)
        
        return x

class BitCorrelationLayer(nn.Module):
    """Custom layer for detecting correlations between bits"""
    def __init__(self, channels):
        super(BitCorrelationLayer, self).__init__()
        
        # Learnable correlation patterns
        self.correlation_pattern = nn.Parameter(torch.randn(channels, channels))
        
        # Instance normalization to normalize across sequence dimension
        self.norm = nn.InstanceNorm1d(channels)
        
    def forward(self, x):
        # x shape: [batch, channels, seq_len]
        batch_size, channels, seq_len = x.shape
        
        # Calculate bit correlations along sequence dimension
        # Reshape for batch matrix multiplication
        x_reshaped = x.permute(0, 2, 1)  # [batch, seq_len, channels]
        
        # Apply learnable correlation pattern
        corr = torch.matmul(x_reshaped, self.correlation_pattern)  # [batch, seq_len, channels]
        
        # Reshape back and add as residual
        corr = corr.permute(0, 2, 1)  # [batch, channels, seq_len]
        x = x + self.norm(corr)
        
        return x

class WaveletTransformLayer(nn.Module):
    """Wavelet transform layer for multi-scale frequency analysis of bit patterns"""
    def __init__(self, channels, levels=3):
        super(WaveletTransformLayer, self).__init__()
        self.levels = levels
        
        # Create learnable wavelet filters
        self.low_pass = nn.Parameter(torch.ones(channels, 1, 4) / 4)  # Initialize as average filter
        self.high_pass = nn.Parameter(torch.zeros(channels, 1, 4))
        
        # Initialize high pass filter with a simple difference pattern
        with torch.no_grad():
            self.high_pass.data[:, :, 0] = 1.0
            self.high_pass.data[:, :, 1] = -1.0
            self.high_pass.data[:, :, 2] = -1.0
            self.high_pass.data[:, :, 3] = 1.0
        
    def forward(self, x):
        # x shape: [batch, channels, seq_len]
        batch_size, channels, seq_len = x.shape
        
        coeffs = []
        approx = x
        seq_lengths = []
        
        # Apply wavelet decomposition
        for level in range(self.levels):
            # Apply low pass filter (approximation coefficients)
            low = F.conv1d(
                F.pad(approx, (2, 1)), 
                self.low_pass, 
                groups=channels, 
                stride=2
            )
            
            # Apply high pass filter (detail coefficients)
            high = F.conv1d(
                F.pad(approx, (2, 1)), 
                self.high_pass, 
                groups=channels, 
                stride=2
            )
            
            # Store current sequence length
            seq_lengths.append(high.size(2))
            
            # Store detail coefficients
            coeffs.append(high)
            
            # Next level operates on approximation
            approx = low
        
        # Store approximation's sequence length
        seq_lengths.append(approx.size(2))
        
        # Add approximation as final coefficient
        coeffs.append(approx)
        
        # Ensure all tensors have the same sequence length before concatenation
        # We'll use the smallest sequence length as our target size
        min_seq_len = min(seq_lengths)
        
        # Resize all coefficient tensors to match the minimum sequence length
        resized_coeffs = []
        for coeff in coeffs:
            if coeff.size(2) > min_seq_len:
                # Use adaptive pooling to resize
                resized_coeff = F.adaptive_max_pool1d(coeff, min_seq_len)
                resized_coeffs.append(resized_coeff)
            else:
                resized_coeffs.append(coeff)
        
        # Concatenate all coefficients along channel dimension
        all_coeffs = torch.cat(resized_coeffs, dim=1)
        
        # Resize to original sequence length
        result = F.adaptive_max_pool1d(all_coeffs, seq_len)
        
        return result

class HybridRNGPredictor(nn.Module):
    """Hybrid model that combines multiple approaches for random number prediction"""
    def __init__(self, input_dim=1, hidden_dim=256, num_layers=4, output_dim=256, dropout=0.2):
        super(HybridRNGPredictor, self).__init__()
        
        # 1. Input embedding with noise regularization
        self.embedding = nn.Linear(input_dim, hidden_dim)
        self.noise_std = 0.01  # Small noise for regularization
        
        # 2. Convolutional feature extraction branch
        self.conv_branch = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout)
        )
        
        # 3. Wavelet transform branch for frequency domain analysis
        self.wavelet_branch = WaveletTransformLayer(hidden_dim)
        # Linear projection layer to ensure consistent dimensions for wavelet output
        self.wavelet_projection = nn.Linear(hidden_dim * 4, hidden_dim)  # Multiply by 4 for the wavelet levels
        
        # 4. Attention-based pattern detection
        self.attention = nn.MultiheadAttention(hidden_dim, 8, dropout=dropout, batch_first=True)
        
        # 5. GRU for sequential pattern learning
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 6. Bit pattern statistics layer - captures XOR and other binary relationships
        self.bit_stats = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        
        # 7. Output layer with ensemble of predictions
        self.fc_wavelet = nn.Linear(hidden_dim, output_dim)
        self.fc_conv = nn.Linear(hidden_dim, output_dim)
        self.fc_attention = nn.Linear(hidden_dim, output_dim)
        self.fc_gru = nn.Linear(hidden_dim, output_dim)
        self.fc_bit_stats = nn.Linear(hidden_dim, output_dim)
        
        # 8. Ensemble weights (learnable)
        self.ensemble_weights = nn.Parameter(torch.ones(5) / 5.0)
        
        # Initialize parameters
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d) or isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GRU):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
        
    def forward(self, x):
        # x shape: [batch_size, sequence_length]
        # Reshape to [batch, sequence_length, 1] for embedding
        x = x.unsqueeze(-1)
        batch_size = x.size(0)
        
        # Add small noise for regularization during training
        if self.training:
            noise = torch.randn_like(x) * self.noise_std
            x = x + noise
        
        # 1. Pass through embedding
        x_embedded = self.embedding(x)  # [batch, seq_len, hidden_dim]
        
        # 2. Convolutional feature extraction branch
        x_conv = x_embedded.transpose(1, 2)  # [batch, hidden_dim, seq_len]
        x_conv = self.conv_branch(x_conv)
        x_conv = F.adaptive_avg_pool1d(x_conv, 1).squeeze(-1)  # [batch, hidden_dim]
        
        # 3. Wavelet transform branch
        x_wavelet = self.wavelet_branch(x_embedded.transpose(1, 2))
        x_wavelet = F.adaptive_avg_pool1d(x_wavelet, 1).squeeze(-1)  # [batch, hidden_dim*4]
        # Project down to hidden_dim to ensure consistent dimensions
        x_wavelet = self.wavelet_projection(x_wavelet)
        
        # 4. Attention-based pattern detection
        x_attn = x_embedded
        x_attn, _ = self.attention(x_attn, x_attn, x_attn)
        x_attn = x_attn[:, -1, :]  # Use last token's representation
        
        # 5. GRU for sequential pattern learning
        x_gru, _ = self.gru(x_embedded)
        x_gru = x_gru[:, -1, :]  # Use last hidden state
        
        # 6. Bit pattern statistics
        x_bits = x_embedded.mean(dim=1)  # Average over sequence
        x_bits = self.bit_stats(x_bits)
        
        # 7. Ensemble predictions from different branches
        pred_wavelet = self.fc_wavelet(x_wavelet)
        pred_conv = self.fc_conv(x_conv)
        pred_attention = self.fc_attention(x_attn)
        pred_gru = self.fc_gru(x_gru)
        pred_bits = self.fc_bit_stats(x_bits)
        
        # 8. Weighted ensemble with softmax normalization
        weights = F.softmax(self.ensemble_weights, dim=0)
        
        # Combine predictions
        ensemble_pred = (
            weights[0] * pred_wavelet +
            weights[1] * pred_conv +
            weights[2] * pred_attention +
            weights[3] * pred_gru +
            weights[4] * pred_bits
        )
        
        return ensemble_pred

# Update the factory function to include the new models
def get_model_by_name(model_name, **kwargs):
    """
    Returns a model instance by name
    
    Args:
        model_name (str): Name of the model
        **kwargs: Arguments to pass to the model constructor
        
    Returns:
        nn.Module: The requested model instance
    """
    models = {
        'lstm': LSTMModel,
        'bilstm': BiDirectionalLSTMModel,
        'gru': GRUModel,
        'conv1d': Conv1DModel,
        'dilated_conv': DilatedConvModel,
        'resnet': ResNetModel,
        'cnn_lstm': CNNLSTMModel,
        'attention_rnn': AttentionRNNModel,
        'tcn': TCNModel,
        'cnn_transformer': EncoderCNNTransformer,
        'memory_rnn': MemoryAugmentedRNN,
        'transformer': TransformerModel,
        # Add new optimized models for random number prediction
        'enhanced_transformer': EnhancedTransformerModel,
        'binary_pattern_cnn': BinaryPatternCNN,
        'hybrid_rng_predictor': HybridRNGPredictor,
    }
    
    if model_name not in models:
        raise ValueError(f"Unknown model name: {model_name}. Available models: {list(models.keys())}")
    
    return models[model_name](**kwargs)

if __name__ == "__main__":
    # Example: Create an instance of each model and check their structure
    import math
    
    input_dim = 1
    output_dim = 256
    batch_size = 4
    seq_len = 24
    
    # Random input data tensor
    x = torch.randn(batch_size, seq_len)
    
    # Test all models
    for model_name in ['lstm', 'bilstm', 'gru', 'conv1d', 'dilated_conv', 'resnet', 
                      'cnn_lstm', 'attention_rnn', 'tcn', 'cnn_transformer', 
                      'memory_rnn', 'transformer', 'enhanced_transformer',
                      'binary_pattern_cnn', 'hybrid_rng_predictor']:
        print(f"\nTesting {model_name}...")
        model = get_model_by_name(model_name, input_dim=input_dim, output_dim=output_dim)
        print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
        
        # Test forward pass
        with torch.no_grad():
            output = model(x)
        print(f"Output shape: {output.shape}")