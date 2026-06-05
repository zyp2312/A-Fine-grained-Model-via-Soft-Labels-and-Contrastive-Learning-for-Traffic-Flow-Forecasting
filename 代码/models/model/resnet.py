import torch
import torch.nn as nn

from models.blocks.resnet_block import ResNetBlock


class ResNetBaseline(nn.Module):
    def __init__(
        self,
        in_channels=1,
        mid_channels=128,
        num_pred_classes=8,
        num_layers=5,
        dropout_rate=0.1,
        num_datasets=4,
        dataset_embed_dim=32,
        text_embed_dim=128,
        pool_size=16,
    ):
        super().__init__()

        self.input_args = {
            'in_channels': in_channels,
            'num_pred_classes': num_pred_classes
        }

        self.pool_size = pool_size

        # 逐特征归一化：解决统计特征与PCA特征量级差异达12个数量级的问题
        self.input_norm = nn.BatchNorm1d(536)

        # 数据集嵌入：让模型感知不同城市的数据分布差异
        self.dataset_embedding = nn.Embedding(num_datasets, dataset_embed_dim)

        # 可学习降维：Conv1d 压缩 + 自适应池化到 512
        # stride=2 保留 ~268 个有效位置（原来 stride=20 仅 ~27 个），避免信息丢失导致塌陷
        self.input_proj = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(8),
            nn.ReLU(),
            nn.Conv1d(8, 1, kernel_size=3, stride=1, padding=1),
            nn.AdaptiveAvgPool1d(512),
        )

        self.layers = []
        self.curr_out_channels = mid_channels

        self.layers.append(ResNetBlock(
            in_channels=in_channels,
            out_channels=mid_channels
        ))
        self.layers.append(nn.Dropout(dropout_rate))

        for i in range(1, num_layers):
            if i % 3 == 2:
                self.layers.append(ResNetBlock(
                    in_channels=self.curr_out_channels,
                    out_channels=self.curr_out_channels
                ))
            else:
                self.layers.append(ResNetBlock(
                    in_channels=self.curr_out_channels,
                    out_channels=self.curr_out_channels * 2
                ))
                self.curr_out_channels *= 2
            self.layers.append(nn.Dropout(dropout_rate))

        self.layers = nn.Sequential(*self.layers)
        self.pool = nn.AdaptiveAvgPool1d(pool_size)

        ts_flat_dim = self.curr_out_channels * pool_size
        self.ts_processor = nn.Sequential(
            nn.Linear(ts_flat_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 536),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

        final_input_dim = 536 + text_embed_dim + dataset_embed_dim
        self.final = nn.Sequential(
            nn.Linear(final_input_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_pred_classes, bias=False)  # 移除bias防止学到默认类偏置导致塌陷
        )

    def forward(self, x, dataset_ids=None, text_features=None, return_ts_features=False):
        # 逐特征归一化 [batch, 1, 536] → squeeze → BN → unsqueeze
        x = self.input_norm(x.squeeze(1)).unsqueeze(1)
        x = self.input_proj(x)                   # [batch, 1, N] → [batch, 1, 512]
        ts_features = self.layers(x)             # [batch, C, 512]
        ts_features = self.pool(ts_features)      # [batch, C, 16]
        ts_features = ts_features.flatten(1)      # [batch, C*16]
        ts_features = self.ts_processor(ts_features)  # [batch, 536]

        if text_features is None:
            raise ValueError("text_features cannot be None")

        # 数据集嵌入，帮助模型感知不同城市的数据分布差异
        if dataset_ids is not None:
            # 确保dataset_ids在正确的设备上（评估脚本可能不自动移动）
            if dataset_ids.device != x.device:
                dataset_ids = dataset_ids.to(x.device)
            dataset_emb = self.dataset_embedding(dataset_ids)
        else:
            dataset_emb = torch.zeros(x.shape[0], self.dataset_embedding.embedding_dim, device=x.device)
        combined_features = torch.cat([ts_features, text_features, dataset_emb], dim=1)
        output = self.final(combined_features)

        if return_ts_features:
            return output, ts_features
        return output
