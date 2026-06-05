import torch
import torch.nn as nn

from models.blocks.resnet_block import ResNetBlock


class ResNetLegacy(nn.Module):
    """适配旧权重文件的ResNet模型"""
    def __init__(
        self, 
        in_channels=1, 
        mid_channels=64,
        num_pred_classes=5,
        num_layers=5,
        dropout_rate=0.3,
        num_datasets=4,
        dataset_embed_dim=32,
        text_embed_dim=64,
    ):
        super().__init__()

        self.input_args = {
            'in_channels': in_channels,
            'num_pred_classes': num_pred_classes
        }

        # 时间序列特征提取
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

        self.text_embed_dim = text_embed_dim
        
        # 文本特征处理
        self.text_processor = nn.Sequential(
            nn.Linear(text_embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # 时间序列特征处理 - 适配旧权重: 输入是128维
        self.ts_processor = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128)
        )
        
        # 最终分类器 - 只使用时间序列和文本特征
        # 时间序列: 128维, 文本: 128维 = 256维
        final_input_dim = 128 + 128
        self.final = nn.Sequential(
            nn.Linear(final_input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_pred_classes)
        )
        

    def forward(self, x, dataset_ids=None, text_features=None):
        # 提取时间序列特征
        ts_features = self.layers(x)
        ts_features = ts_features.mean(dim=-1)
        
        # 适配旧权重: 直接使用128维特征，不经过ts_processor
        # 因为权重文件中的ts_processor期望输入是128维
        ts_features = ts_features  # [batch, 128]
        
        # 处理文本特征
        if text_features is not None:
            text_features = self.text_processor(text_features)  # [batch, 128]
        else:
            text_features = torch.zeros(x.shape[0], 128, device=x.device)
        
        # 融合时间序列和文本特征
        combined_features = torch.cat([ts_features, text_features], dim=1)
        
        return self.final(combined_features)
