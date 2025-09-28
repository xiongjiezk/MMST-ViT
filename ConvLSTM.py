import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, DistributedSampler
import numpy as np
import json
import os
import time
import pandas as pd
from datetime import datetime
from tqdm import tqdm
import math
import sys
from pathlib import Path
import argparse
import util.misc as misc
from util.misc import NativeScalerWithGradNormCount as NativeScaler
from dataset.hrrr_loader import HRRR_Dataset
from dataset.usda_loader import USDA_Dataset

class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size, bias=True):
        super(ConvLSTMCell, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.padding = kernel_size[0] // 2, kernel_size[1] // 2
        self.bias = bias

        self.conv = nn.Conv2d(in_channels=self.input_dim + self.hidden_dim,
                              out_channels=4 * self.hidden_dim,
                              kernel_size=self.kernel_size,
                              padding=self.padding,
                              bias=self.bias)

    def forward(self, input_tensor, cur_state):
        h_cur, c_cur = cur_state
        combined = torch.cat([input_tensor, h_cur], dim=1)  # (B, C_in+C_hid, H, W)
        combined_conv = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

    def init_hidden(self, batch_size, image_size):
        height, width = image_size
        device = self.conv.weight.device
        return (torch.zeros(batch_size, self.hidden_dim, height, width, device=device),
                torch.zeros(batch_size, self.hidden_dim, height, width, device=device))


class ConvLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size, num_layers, batch_first=False, bias=True,
                 return_all_layers=False):
        super(ConvLSTM, self).__init__()
        self._check_kernel_size_consistency(kernel_size)
        kernel_size = self._extend_for_multilayer(kernel_size, num_layers)
        hidden_dim = self._extend_for_multilayer(hidden_dim, num_layers)
        if not len(kernel_size) == len(hidden_dim) == num_layers:
            raise ValueError('Inconsistent list length for kernel_size/hidden_dim/num_layers')

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.num_layers = num_layers
        self.batch_first = batch_first
        self.bias = bias
        self.return_all_layers = return_all_layers

        cell_list = []
        for i in range(num_layers):
            cur_input_dim = self.input_dim if i == 0 else self.hidden_dim[i - 1]
            cell_list.append(ConvLSTMCell(input_dim=cur_input_dim,
                                          hidden_dim=self.hidden_dim[i],
                                          kernel_size=self.kernel_size[i],
                                          bias=self.bias))
        self.cell_list = nn.ModuleList(cell_list)

    def forward(self, input_tensor, hidden_state=None):
        if not self.batch_first:
            input_tensor = input_tensor.permute(1, 0, 2, 3, 4)  # (T,B,C,H,W) → (B,T,C,H,W)
        print_tensor_info(input_tensor, "ConvLSTM Input", level="debug")

        b, t, c, h, w = input_tensor.size()
        if hidden_state is not None:
            raise NotImplementedError("Stateful ConvLSTM not supported yet")
        else:
            hidden_state = self._init_hidden(batch_size=b, image_size=(h, w))

        layer_output_list = []
        last_state_list = []
        cur_layer_input = input_tensor

        for layer_idx in range(self.num_layers):
            h, c = hidden_state[layer_idx]
            output_inner = []
            for t_step in range(t):
                h, c = self.cell_list[layer_idx](input_tensor=cur_layer_input[:, t_step, :, :, :],
                                                 cur_state=[h, c])
                output_inner.append(h)
            layer_output = torch.stack(output_inner, dim=1)  # (B, T, C_hid, H, W)
            cur_layer_input = layer_output
            layer_output_list.append(layer_output)
            last_state_list.append([h, c])

        if not self.return_all_layers:
            layer_output_list = layer_output_list[-1:]
            last_state_list = last_state_list[-1:]
        return layer_output_list, last_state_list

    def _init_hidden(self, batch_size, image_size):
        init_states = []
        for i in range(self.num_layers):
            init_states.append(self.cell_list[i].init_hidden(batch_size, image_size))
        return init_states

    @staticmethod
    def _check_kernel_size_consistency(kernel_size):
        if not (isinstance(kernel_size, tuple) or
                (isinstance(kernel_size, list) and all(isinstance(elem, tuple) for elem in kernel_size))):
            raise ValueError('`kernel_size` must be tuple or list of tuples')

    @staticmethod
    def _extend_for_multilayer(param, num_layers):
        return param if isinstance(param, list) else [param] * num_layers


class HistoricalUSDAProcessor(nn.Module):
    """处理历史USDA数据的模块"""

    def __init__(self, input_dim=2, hidden_dim=32, num_years=4):
        super(HistoricalUSDAProcessor, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_years = num_years

        # 使用LSTM处理时间序列历史数据
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=False
        )

        # 注意力机制，关注不同年份的重要性
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softmax(dim=1)
        )

        # 输出层
        self.output_fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

    def forward(self, x_historical):
        batch_size, num_years, input_dim = x_historical.shape
        lstm_out, (h_n, c_n) = self.lstm(x_historical)  # lstm_out: (B, num_years, hidden_dim)
        attn_weights = self.attention(lstm_out)  # (B, num_years, 1)
        weighted = torch.sum(lstm_out * attn_weights, dim=1)  # (B, hidden_dim)
        output = self.output_fc(weighted)  # (B, hidden_dim)

        return output


class SoybeanYieldPredictor(nn.Module):
    def __init__(self, short_term_features=9, long_term_features=9, historical_features=2, hidden_dim=64, num_heads=4):
        super(SoybeanYieldPredictor, self).__init__()
        self.reshape_features = nn.Linear(short_term_features, 16)  # (9→16)

        self.conv_lstm = ConvLSTM(
            input_dim=16,
            hidden_dim=[32],
            kernel_size=[(3, 3)],
            num_layers=1,
            batch_first=True,
            bias=True,
            return_all_layers=False
        )

        self.spatial_pool = nn.AdaptiveAvgPool2d(1)
        self.short_term_fc = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.long_term_fc = nn.Sequential(
            nn.Linear(long_term_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU()
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=16, nhead=num_heads, dim_feedforward=hidden_dim, batch_first=True
        )
        self.long_term_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        self.historical_processor = HistoricalUSDAProcessor(
            input_dim=historical_features,
            hidden_dim=32,
            num_years=4
        )

        self.fusion_fc = nn.Sequential(
            nn.Linear(64 + 16 * 12 + 32, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.yield_output = nn.Linear(128, 2)  # 预测产量+单产

    def forward(self, x_short, x_long, x_historical, short_lengths):

        batch_size, seq_len_short, _ = x_short.shape
        batch_size_long, years, months, _ = x_long.shape
        batch_size_historical, historical_years, historical_features = x_historical.shape

        assert batch_size == batch_size_long == batch_size_historical, f"Batch size mismatch: x_short={batch_size}, x_long={batch_size_long}, x_historical={batch_size_historical}"

        x_short = self.reshape_features(x_short)  # (B, T_short, 16)
        x_short = x_short.unsqueeze(-1).unsqueeze(-1)
        print_tensor_info(x_short, "x_short (after reshape)", level="debug")

        conv_lstm_out_list, last_state_list = self.conv_lstm(x_short)
        conv_lstm_out = last_state_list[0][0]  # (B, 32, 1, 1)
        print_tensor_info(conv_lstm_out, "conv_lstm_out", level="debug")

        spatial_features = self.spatial_pool(conv_lstm_out).squeeze(-1).squeeze(-1)  # (B, 32)
        short_term_features = self.short_term_fc(spatial_features)  # (B, 64)
        print_tensor_info(short_term_features, "short_term_features", level="debug")

        x_long = x_long.view(batch_size * years, months, -1)  # (B*4, 12, 9)
        x_long = self.long_term_fc(x_long)  # (B*4, 12, 16)
        x_long = self.long_term_transformer(x_long)  # (B*4, 12, 16)
        x_long = x_long.view(batch_size, years, months, -1)  # (B, 4, 12, 16)
        x_long = torch.mean(x_long, dim=1)  # 按年份平均 (B, 12, 16)
        x_long = x_long.flatten(1)  # 展平 (B, 12*16=192)
        print_tensor_info(x_long, "x_long (after flatten)", level="debug")

        historical_features = self.historical_processor(x_historical)  # (B, 32)
        print_tensor_info(historical_features, "historical_features", level="debug")

        fused = torch.cat([short_term_features, x_long, historical_features], dim=1)  # (B, 64+192+32=288)
        fused = self.fusion_fc(fused)  # (B, 128)
        yield_pred = self.yield_output(fused)  # (B, 2)
        print_tensor_info(yield_pred, "yield_pred", level="debug")

        return yield_pred

class MultiModalDataset(Dataset):
    def __init__(self, hrrr_dataset, usda_dataset, valid_y_size=2, historical_years=4):
        self.hrrr_dataset = hrrr_dataset
        self.usda_dataset = usda_dataset
        self.valid_y_size = valid_y_size
        self.historical_years = historical_years
        self.usda_map = self._build_usda_map()
        self.valid_indices = self._filter_valid_samples()

    def _build_usda_map(self):
        usda_map = {}
        for i in tqdm(range(len(self.usda_dataset)), desc="Building USDA Mapping", unit="sample"):
            try:
                y, fips, year = self.usda_dataset[i]
                if not (isinstance(y, torch.Tensor) and y.size() == (self.valid_y_size,)):
                    tqdm.write(
                        f"Skip USDA sample {i}: invalid y shape {y.size() if isinstance(y, torch.Tensor) else 'non-tensor'}")
                    continue
                key = (int(fips), int(year))
                usda_map[key] = y
            except Exception as e:
                tqdm.write(f"Error processing USDA sample {i}: {str(e)}")
        return usda_map

    def _get_historical_yield_data(self, fips, target_year):
        historical_data = []

        for year_offset in range(1, self.historical_years + 1):
            historical_year = target_year - year_offset
            key = (int(fips), historical_year)

            if key in self.usda_map:
                historical_data.append(self.usda_map[key])
            else:
                historical_data.append(torch.zeros(self.valid_y_size))

        # 转换为张量并返回
        return torch.stack(historical_data) if historical_data else torch.zeros(self.historical_years,
                                                                                self.valid_y_size)

    def _filter_valid_samples(self):
        valid_indices = []
        for i in tqdm(range(len(self.hrrr_dataset)), desc="Matching HRRR and USDA Data", unit="sample"):
            try:
                x_short, x_long, fips, year = self.hrrr_dataset[i]
                expected_x_long_shape = (4, 12, 9)
                if not (isinstance(x_short, torch.Tensor) and x_short.ndim >= 2):
                    tqdm.write(
                        f"Skip HRRR sample {i}: x_short invalid: {x_short.shape if isinstance(x_short, torch.Tensor) else type(x_short)}")
                    continue
                if not (isinstance(x_long, torch.Tensor) and x_long.shape == expected_x_long_shape):
                    tqdm.write(
                        f"Skip HRRR sample {i}: x_long invalid: {x_long.shape}, expected: {expected_x_long_shape}")
                    continue

                key = (int(fips), int(year))
                if key not in self.usda_map:
                    tqdm.write(f"Skip HRRR sample {i}: no USDA data for (FIPS={fips}, Year={year})")
                    continue

                # 检查是否有足够的历史数据
                historical_data = self._get_historical_yield_data(fips, year)
                if historical_data is None:
                    tqdm.write(f"Skip HRRR sample {i}: insufficient historical data for (FIPS={fips}, Year={year})")
                    continue

                valid_indices.append(i)
            except Exception as e:
                tqdm.write(f"Error processing HRRR sample {i}: {str(e)}")
        return valid_indices

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, index):
        original_idx = self.valid_indices[index]
        x_short, x_long, fips, year = self.hrrr_dataset[original_idx]
        key = (int(fips), int(year))
        y = self.usda_map[key]

        x_historical = self._get_historical_yield_data(fips, year)

        # 确保短期数据为 (T, 9) 格式（T为序列长度）
        x_short = x_short.view(-1, x_short.size(-1))  # 展平为序列格式
        fips_tensor = torch.tensor(int(fips), dtype=torch.long)
        year_tensor = torch.tensor(year, dtype=torch.long)

        return x_short, x_long, x_historical, y, fips_tensor, year_tensor, x_short.size(0)  # 最后返回序列长度


def collate_fn(batch):
    x_short_batch, x_long_batch, x_historical_batch, y_batch, fips_batch, year_batch, lengths_batch = zip(*batch)

    assert len(x_short_batch) == len(x_long_batch) == len(x_historical_batch) == len(y_batch), "Batch elements mismatch"

    # 按序列长度排序（从长到短）
    sorted_indices = np.argsort(lengths_batch)[::-1]
    sorted_x_short = [x_short_batch[i] for i in sorted_indices]
    sorted_x_long = [x_long_batch[i] for i in sorted_indices]
    sorted_x_historical = [x_historical_batch[i] for i in sorted_indices]
    sorted_y = [y_batch[i] for i in sorted_indices]
    sorted_fips = [fips_batch[i] for i in sorted_indices]
    sorted_year = [year_batch[i] for i in sorted_indices]
    sorted_lengths = [lengths_batch[i] for i in sorted_indices]

    # 填充短期数据（避免空序列）
    try:
        padded_x_short = nn.utils.rnn.pad_sequence(sorted_x_short, batch_first=True, padding_value=0.0)
    except Exception as e:
        print(f"Error in pad_sequence: {e}")
        print(f"Sample lengths: {sorted_lengths}")
        raise e

    # 堆叠其他张量
    stacked_x_long = torch.stack(sorted_x_long)
    stacked_x_historical = torch.stack(sorted_x_historical)
    stacked_y = torch.stack(sorted_y)
    stacked_fips = torch.stack(sorted_fips)
    stacked_year = torch.stack(sorted_year)

    return padded_x_short, stacked_x_long, stacked_x_historical, stacked_y, stacked_fips, stacked_year, sorted_lengths

def print_tensor_info(tensor, name, level="debug"):
    """打印张量信息"""
    if level == "debug":
        print(
            f"[{name}] Shape: {tensor.shape}, Dtype: {tensor.dtype}, Device: {tensor.device if hasattr(tensor, 'device') else 'N/A'}")


def check_gpu_memory(pre_msg=""):
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / (1024 ** 3)  # GB
        cached = torch.cuda.memory_reserved() / (1024 ** 3)
        print(f"{pre_msg}GPU Memory - Allocated: {allocated:.2f}GB, Cached: {cached:.2f}GB")
    else:
        print(f"{pre_msg}Using CPU, no GPU memory to check")



from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr

def calculate_metrics(y_true, y_pred):
    # 确保输入是二维数组
    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)

    if y_true.shape[1] > 1:
        y_true_yield = y_true[:, 1]
        y_pred_yield = y_pred[:, 1]
    else:
        y_true_yield = y_true.flatten()
        y_pred_yield = y_pred.flatten()

    rmse = np.sqrt(mean_squared_error(y_true_yield, y_pred_yield))
    r2 = r2_score(y_true_yield, y_pred_yield)
    corr, _ = pearsonr(y_true_yield.flatten(), y_pred_yield.flatten())
    return rmse, r2, corr



class OriginalDataMSELoss(nn.Module):
    def __init__(self):
        super(OriginalDataMSELoss, self).__init__()
        self.mse = nn.MSELoss()

    def forward(self, outputs, targets):
        outputs_original = torch.exp(outputs)
        targets_original = torch.exp(targets)

        return self.mse(outputs_original, targets_original)


def train_model(args):
    device = torch.device(args.device)
    print(f"Training on device: {device}")
    check_gpu_memory("Initial ")


    try:
        dataset_hrrr_train = HRRR_Dataset(args.root_dir, args.data_file_train)
        dataset_usda_train = USDA_Dataset(args.root_dir, args.data_file_train)
        dataset_hrrr_val = HRRR_Dataset(args.root_dir, args.data_file_val)
        dataset_usda_val = USDA_Dataset(args.root_dir, args.data_file_val)

        multimodal_train = MultiModalDataset(dataset_hrrr_train, dataset_usda_train)
        multimodal_val = MultiModalDataset(dataset_hrrr_val, dataset_usda_val)

        if len(multimodal_train) == 0:
            raise ValueError("No valid training samples! Check dataset compatibility.")
        if len(multimodal_val) == 0:
            raise ValueError("No valid validation samples! Check dataset compatibility.")

    except Exception as e:
        print(f"Dataset loading failed: {str(e)}")
        return

    if args.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()

        # 创建分布式采样器
        sampler_train = torch.utils.data.DistributedSampler(
            multimodal_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        sampler_val = torch.utils.data.DistributedSampler(
            multimodal_val, num_replicas=num_tasks, rank=global_rank, shuffle=False
        )
        print(f"Using DistributedSampler with {num_tasks} tasks and rank {global_rank}")
    else:
        sampler_train = torch.utils.data.RandomSampler(multimodal_train)
        sampler_val = torch.utils.data.SequentialSampler(multimodal_val)

    # 训练数据加载器
    train_loader = DataLoader(
        multimodal_train,
        batch_size=args.batch_size,
        sampler=sampler_train,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=args.pin_mem,
        drop_last=True
    )

    # 验证数据加载器
    val_loader = DataLoader(
        multimodal_val,
        batch_size=args.batch_size,
        sampler=sampler_val,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    try:
        first_batch = next(iter(train_loader))
        x_short, x_long, x_historical, y, fips, year, lengths = first_batch
        print(
            f"First batch - x_short shape: {x_short.shape}, x_long shape: {x_long.shape}, x_historical shape: {x_historical.shape}, y shape: {y.shape}")
        check_gpu_memory("After first batch load ")
    except Exception as e:
        print(f"DataLoader test failed (critical error): {str(e)}")
        return


    model = SoybeanYieldPredictor()
    model.to(device)
    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module
    check_gpu_memory("After model init ")

    criterion = OriginalDataMSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_val_loss = float('inf')
    for epoch in range(args.epochs):
        if args.distributed:
            train_loader.sampler.set_epoch(epoch)

        model.train()
        train_loss = 0.0
        all_train_preds = []
        all_train_targets = []

        # 训练进度条
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs} [Train]", unit="batch", leave=False)
        try:
            for batch_idx, (x_short, x_long, x_historical, y, fips, year, lengths) in enumerate(train_pbar):
                x_short, x_long, x_historical, y = x_short.to(device), x_long.to(device), x_historical.to(device), y.to(
                    device)
                check_gpu_memory(f"Batch {batch_idx} (before forward) ")

                # 前向传播
                optimizer.zero_grad()
                outputs = model(x_short, x_long, x_historical, lengths)
                loss = criterion(outputs, y)

                # 反向传播
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                # 记录损失与预测
                train_loss += loss.item()

                outputs_original = torch.exp(outputs.detach())
                y_original = torch.exp(y.detach())

                all_train_preds.append(outputs_original)
                all_train_targets.append(y_original)

                # 更新进度条
                train_pbar.set_postfix({"Batch Loss": f"{loss.item():.4f}"})
                if batch_idx % args.log_interval == 0:
                    tqdm.write(f"Epoch: {epoch + 1} | Batch: {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")

        except Exception as e:
            print(f"Training batch {batch_idx} failed: {str(e)}")
            train_pbar.close()
            return
        train_pbar.close()

        # 计算训练指标
        train_preds = torch.cat(all_train_preds, dim=0)
        train_targets = torch.cat(all_train_targets, dim=0)
        train_rmse, train_r2, train_corr = calculate_metrics(train_targets.cpu().numpy(), train_preds.cpu().numpy())

        # 验证阶段
        model.eval()
        val_loss = 0.0
        all_val_preds = []
        all_val_targets = []
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{args.epochs} [Val]", unit="batch", leave=False)

        try:
            with torch.no_grad():
                for x_short, x_long, x_historical, y, fips, year, lengths in val_pbar:
                    x_short, x_long, x_historical, y = x_short.to(device), x_long.to(device), x_historical.to(
                        device), y.to(device)
                    outputs = model(x_short, x_long, x_historical, lengths)
                    loss = criterion(outputs, y)
                    val_loss += loss.item()

                    outputs_original = torch.exp(outputs)
                    y_original = torch.exp(y)

                    all_val_preds.append(outputs_original)
                    all_val_targets.append(y_original)
                    val_pbar.set_postfix({"Batch Loss": f"{loss.item():.4f}"})
        except Exception as e:
            print(f"Validation failed: {str(e)}")
            val_pbar.close()
            return
        val_pbar.close()

        # 计算验证指标
        val_preds = torch.cat(all_val_preds, dim=0)
        val_targets = torch.cat(all_val_targets, dim=0)
        val_rmse, val_r2, val_corr = calculate_metrics(val_targets.cpu().numpy(), val_preds.cpu().numpy())

        # 输出指标
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        tqdm.write(f"\nEpoch: {epoch + 1}/{args.epochs}")
        tqdm.write(
            f"Train - Loss: {avg_train_loss:.4f} | RMSE: {train_rmse:.4f} | R²: {train_r2:.4f} | Corr: {train_corr:.4f}")
        tqdm.write(f"Val   - Loss: {avg_val_loss:.4f} | RMSE: {val_rmse:.4f} | R²: {val_r2:.4f} | Corr: {val_corr:.4f}")
        tqdm.write("-" * 80)

        # 学习率调整与模型保存
        scheduler.step(avg_val_loss)
        if avg_val_loss < best_val_loss and (not args.distributed or misc.is_main_process()):
            best_val_loss = avg_val_loss
            torch.save(model_without_ddp.state_dict(), os.path.join(args.output_dir, "best_model.pth"))
            tqdm.write(f"Saved best model with validation loss: {best_val_loss:.4f}\n")

    tqdm.write(f"Training completed. Best validation loss: {best_val_loss:.4f}")


def predict_yield(model, data_loader, device):
    model.eval()
    predictions = []
    actuals = []
    fips_codes = []
    years = []

    with torch.no_grad(), tqdm(data_loader, desc="Running Yield Predictions", unit="batch") as pbar:
        for x_short, x_long, x_historical, y, fips, year, lengths in pbar:
            x_short, x_long, x_historical, y = x_short.to(device), x_long.to(device), x_historical.to(device), y.to(
                device)

            try:
                outputs = model(x_short, x_long, x_historical, lengths)
                # 对输出取指数，得到实际值
                outputs = torch.exp(outputs)
                # 对真实标签取指数
                y = torch.exp(y)
            except Exception as e:
                print(f"Prediction batch failed: {str(e)}")
                continue

            # 确保数据是二维的
            outputs_np = outputs.cpu().numpy()
            y_np = y.cpu().numpy()

            if outputs_np.ndim == 1:
                outputs_np = outputs_np.reshape(1, -1)
            if y_np.ndim == 1:
                y_np = y_np.reshape(1, -1)

            predictions.extend(outputs_np)
            actuals.extend(y_np)
            fips_codes.extend(fips.cpu().numpy())
            years.extend(year.cpu().numpy())

            processed = len(predictions)
            total = len(data_loader.dataset)
            pbar.set_postfix({"Processed Samples": f"{processed}/{total}"})

    return predictions, actuals, fips_codes, years


def main():
    parser = argparse.ArgumentParser(description='Soybean Yield Prediction')
    parser.add_argument('--root_dir', type=str, default="/mnt/data/common_data/multi_modal/Tiny-CropNet/")
    parser.add_argument('--data_file_train', type=str, default="./data/soybean_train.json")
    parser.add_argument('--data_file_val', type=str, default="./data/soybean_val.json")
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--log_interval', type=int, default=5)
    parser.add_argument('--output_dir', type=str, default='./output_debug_fixed')
    parser.add_argument('--pin_mem', action='store_true')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # 分布式训练参数
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://')
    parser.add_argument('--eval', action='store_true')

    args = parser.parse_args()

    # 初始化分布式模式
    misc.init_distributed_mode(args)

    # 准备输出目录
    if misc.is_main_process():
        os.makedirs(args.output_dir, exist_ok=True)
        print(f"Output directory: {args.output_dir}")

    # 启动训练
    try:
        if not args.eval:
            train_model(args)
        else:
            print("\n=== Starting Evaluation ===")
    except Exception as e:
        print(f"Training failed completely: {str(e)}")
        return

    # 预测
    if misc.is_main_process():
        try:
            model = SoybeanYieldPredictor()
            model_path = os.path.join(args.output_dir, "best_model.pth")
            if not os.path.exists(model_path):
                print(f"Best model not found at {model_path}, skip prediction")
                return

            model.load_state_dict(torch.load(model_path, map_location=args.device))
            model.to(args.device)

            # 构建预测数据集
            dataset_hrrr_val = HRRR_Dataset(args.root_dir, args.data_file_val)
            dataset_usda_val = USDA_Dataset(args.root_dir, args.data_file_val)
            multimodal_val = MultiModalDataset(dataset_hrrr_val, dataset_usda_val)

            # 创建数据加载器
            if args.distributed:
                sampler_val = torch.utils.data.DistributedSampler(
                    multimodal_val, num_replicas=misc.get_world_size(),
                    rank=misc.get_rank(), shuffle=False
                )
            else:
                sampler_val = torch.utils.data.SequentialSampler(multimodal_val)

            val_loader = DataLoader(
                multimodal_val,
                batch_size=args.batch_size,
                sampler=sampler_val,
                num_workers=args.num_workers,
                collate_fn=collate_fn,
                pin_memory=args.pin_mem
            )

            # 执行预测
            predictions, actuals, fips_codes, years = predict_yield(model, val_loader, args.device)


            if len(actuals) > 0 and len(predictions) > 0:
                actual_yield = np.array([a[1] if len(a) > 1 else a[0] for a in actuals])  # 实际单产值
                predicted_yield = np.array([p[1] if len(p) > 1 else p[0] for p in predictions])  # 预测单产值
                rmse, r2, corr = calculate_metrics(actual_yield, predicted_yield)

                print(f"\nPrediction Metrics:")
                print(f"RMSE: {rmse:.4f}, R²: {r2:.4f}, Corr: {corr:.4f}")

                with open(os.path.join(args.output_dir, "evaluation.txt"), "w") as f:
                    f.write(f"RMSE: {rmse:.4f}\nR²: {r2:.4f}\nCorr: {corr:.4f}\n")
            else:
                print("No predictions to evaluate.")

        except Exception as e:
            print(f"Prediction failed: {str(e)}")


if __name__ == "__main__":
    main()