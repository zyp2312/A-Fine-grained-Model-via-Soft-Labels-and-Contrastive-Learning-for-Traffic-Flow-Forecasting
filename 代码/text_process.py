import torch
from transformers import BertTokenizer, BertModel
import torch.nn as nn
import os

# 尝试加载本地BERT模型，如果失败则使用随机特征
# 使用本地路径，避免从Hugging Face下载
import os
script_dir = os.path.dirname(os.path.abspath(__file__))
local_bert_path = os.path.join(script_dir, 'models', 'blocks', 'bert-base-uncased')

# 如果本地路径不存在，尝试使用相对路径
if not os.path.exists(local_bert_path):
    local_bert_path = os.path.join('models', 'blocks', 'bert-base-uncased')

try:
    tokenizer = BertTokenizer.from_pretrained(local_bert_path)
except Exception as e:
    print(f"无法加载BERT模型: {e}")
    tokenizer = None

class TextMLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(TextMLP, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim)
        )

    def forward(self, x):
        return self.layers(x)


def process_text(texts, device, output_dim, bert_model, mlp_text, LLM_mode):
    # 如果无法加载BERT模型，返回随机特征
    if tokenizer is None or bert_model is None:
        batch_size = len(texts)
        # 生成随机特征
        text_features = torch.randn(batch_size, 768, device=device)
        mlp_text.to(device)
        text_features = mlp_text(text_features)
        return text_features

    # 正常处理文本
    encoded_inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt", max_length=512)
    encoded_inputs = {key: val.to(device) for key, val in encoded_inputs.items()}

    if LLM_mode == 'eval':
        with torch.no_grad():
            bert_model.to(device)
            outputs = bert_model(**encoded_inputs)
    else:
        bert_model.to(device)
        outputs = bert_model(**encoded_inputs)

    mlp_text.to(device)
    text_features = outputs.last_hidden_state[:, 0, :]
    text_features = mlp_text(text_features)

    return text_features


