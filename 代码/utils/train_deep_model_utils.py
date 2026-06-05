


import os
from pathlib import Path
import pandas as pd
import copy
import argparse
import json

from InfoBatch.infobatch.infobatch import InfoBatch, IBSampler

import torch
import torch.nn as nn
from torch.autograd import Variable
from torch.utils.tensorboard import SummaryWriter
from text_process import process_text, TextMLP
from transformers import BertTokenizer, BertModel

import numpy as np
from tqdm import tqdm
from models.blocks import mlp
import matplotlib.pyplot as plt
from time import perf_counter, process_time
from datetime import datetime
from models.blocks import mlp
from InfoBatch.infobatch import InfoBatch
from models.blocks import bert
class ModelExecutioner:
    def __init__(
        self,
        model,
        model_name,
        output_dim,
        batch_size,
        device='cuda',
        criterion=nn.CrossEntropyLoss(reduction='none'),
        use_scheduler=False,
        alpha=None,
        n_warmup_steps=4000,
        d_model=256,
        learning_rate=0.000001,
        runs_dir='runs',
        weights_dir='weights',
        lambda_CL=0.5,
        temperature=0.5,
        LLM_mode='eval',
        scheduler_type='cosine',
        cl_shared=True,
        lambda_div=0.0,
        tau_rank=0.5,
        # T=0.1
    ):
        self.model = model
        self.LLM_mode = LLM_mode
        self.output_dim = output_dim
        self.device = device
        # choose the mode of bert_model
        import os
        script_dir = os.path.dirname(os.path.abspath(__file__))
        local_bert_path = os.path.join(script_dir, '..', 'models', 'blocks', 'bert-base-uncased')
        try:
            if self.LLM_mode == 'eval':
                self.bert_model = BertModel.from_pretrained(local_bert_path).to(device).eval()
            else:
                self.bert_model = BertModel.from_pretrained(local_bert_path).to(device).train()
        except Exception as e:
            print(f"无法加载本地BERT模型: {e}")
            self.bert_model = None
        self.cl_shared = cl_shared
        self.mlp_text = TextMLP(768, output_dim).to(self.device)
        if not self.cl_shared:
            self.mlp_ts = mlp.MLP(input_dim=536, output_dim=self.output_dim).to(self.device)
        else:
            # 共享模式下添加投影头，防止CL梯度直接污染分类特征（SimCLR标准做法）
            # 输出维度与text_features保持一致，确保einsum维度匹配
            self.cl_projection = nn.Sequential(
                nn.Linear(536, 256),
                nn.ReLU(),
                nn.Linear(256, output_dim),
            ).to(self.device)
        self.batch_size = batch_size
        self.runs_dir = runs_dir
        self.weights_dir = weights_dir
        self.model_name = model_name
        self.criterion = criterion.to(self.device)
        self.use_scheduler = use_scheduler
        if self.LLM_mode == 'eval':
            opt_params = [
                {'params': self.model.parameters()},
                {'params': self.mlp_text.parameters()}
            ]
        else:
            opt_params = [
                {'params': self.model.parameters()},
                {'params': self.bert_model.parameters()},
                {'params': self.mlp_text.parameters()}
            ]
        if not self.cl_shared:
            opt_params.append({'params': self.mlp_ts.parameters()})
        else:
            opt_params.append({'params': self.cl_projection.parameters()})
        self.optimizer = torch.optim.Adam(
            opt_params,
            lr=learning_rate,
            betas=(0.9, 0.98),
            eps=1e-9,
            weight_decay=1e-4
        )
        self.n_warmup_steps = n_warmup_steps
        self.d_model = d_model
        self.training_time_epoch = 0
        self.epoch_best = 0
        self.learning_rate = learning_rate
        self.alpha = alpha
        self.lambda_CL = lambda_CL
        self.temperature = temperature
        self.scheduler_type = scheduler_type
        self.lambda_div = lambda_div
        self.tau_rank = tau_rank
        # self.T = T

    # def train_one_epoch(self, epoch_index, tb_writer, training_loader):
    def train_one_epoch(self, epoch_index, tb_writer, train_data, train_loader):

        tic = perf_counter()
        # assert isinstance(train_data, InfoBatch), "train_data should be an instance of InfoBatch"
        # train_loader = torch.utils.data.DataLoader(train_data, batch_size=self.batch_size, sampler=train_data.sampler)
        toc = perf_counter()
        single_prune_time = toc - tic
        print(f"--------------+++++++++++++{single_prune_time}+++++++++++++++++++--------------------")
        all_loss = []
        all_acc = []

        loop = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc="Epoch [{}/{}]".format(epoch_index, self.n_epochs),
            leave=False,
            unit="batch",
            disable=not self.verbose
        )

        if not self.cl_shared:
            mlp_ts = self.mlp_ts.to(self.device)
        mlp_text = self.mlp_text.to(self.device)
        for i, batch in loop:
            if isinstance(batch, tuple) and len(batch) == 2:
                idx, data = batch
                if len(data) == 5:
                    inputs, labels, soft_labels, texts, dataset_ids = data
                elif len(data) == 4:
                    inputs, labels, soft_labels, texts = data
                    dataset_ids = None
                elif len(data) == 3:
                    inputs, labels, soft_labels = data
                    texts = None
                    dataset_ids = None
                else:
                    inputs, labels = data
                    soft_labels = None
                    texts = None
                    dataset_ids = None
            else:
                if len(batch) == 5:
                    inputs, labels, soft_labels, texts, dataset_ids = batch
                elif len(batch) == 4:
                    inputs, labels, soft_labels, texts = batch
                    dataset_ids = None
                elif len(batch) == 3:
                    inputs, labels, soft_labels = batch
                    texts = None
                    dataset_ids = None
                else:
                    inputs, labels = batch
                    soft_labels = None
                    texts = None
                    dataset_ids = None
            # 只有当bert_model存在时才设置参数
            if self.bert_model is not None:
                for param in self.bert_model.parameters():
                    param.requires_grad = True
            inputs = inputs.to(self.device, dtype=torch.float32)
            labels = labels.to(self.device, dtype=torch.float32)
            if soft_labels is not None:
                soft_labels = soft_labels.to(self.device, dtype=torch.float32)
            if dataset_ids is not None:
                dataset_ids = dataset_ids.to(self.device, dtype=torch.long)

            text_features = process_text(texts, self.device, output_dim=self.output_dim, bert_model=self.bert_model, mlp_text=mlp_text, LLM_mode=self.LLM_mode)

            if self.cl_shared:
                # 共享模式：用 ResNet 输出的 TS 特征 + 投影头做对比学习
                outputs, raw_ts = self.model(inputs.float(), dataset_ids, text_features, return_ts_features=True)
                outputs = outputs.to(self.device)
                ts_features = self.cl_projection(raw_ts)
            else:
                # 独立模式：用独立的 mlp_ts 做对比学习
                inputs_ts = inputs.squeeze(1).to(self.device, dtype=torch.float32)
                ts_features = mlp_ts(inputs_ts)
                outputs = self.model(inputs.float(), dataset_ids, text_features).to(self.device)

            q = nn.functional.normalize(ts_features, dim=1)
            k = nn.functional.normalize(text_features, dim=1)

            logits_qk = torch.einsum('nc,ck->nk', [q, k.t()]) / self.temperature
            logits_kq = torch.einsum('nc,ck->nk', [k, q.t()]) / self.temperature
            labels_CL = torch.arange(q.shape[0], dtype=torch.long).to(self.device)

            loss_CL = 0.5 * (
                nn.CrossEntropyLoss(reduction='none')(logits_qk, labels_CL) +
                nn.CrossEntropyLoss(reduction='none')(logits_kq, labels_CL)
            )

            # soft_labels从CSV加载时已经是概率分布（和为1，最优模型值最高）
            # 当soft labels接近均匀时（MAE差异小），转为rank-based标签
            # 排名第0的专家权重最高，提供有意义的梯度信号
            num_classes = soft_labels.shape[-1]
            soft_label_entropy = -torch.sum(soft_labels * torch.log(soft_labels + 1e-8), dim=-1).mean()
            max_entropy = torch.log(torch.tensor(num_classes, dtype=torch.float32, device=soft_labels.device))
            if soft_label_entropy > 0.85 * max_entropy:
                # 接近均匀分布：转为rank-based soft label
                ranks = torch.argsort(torch.argsort(soft_labels, dim=-1, descending=True), dim=-1).float()
                soft_labels = torch.softmax(-ranks / self.tau_rank, dim=-1)
            elif self.temperature != 1.0:
                # 已有区分度的分布：正常温度缩放
                soft_labels = soft_labels ** (1.0 / self.temperature)
                soft_labels = soft_labels / soft_labels.sum(dim=-1, keepdim=True)
            loss_CE_hardlabel = self.criterion(outputs.float(), labels.long())
            # loss_CE_hardlabel_InfoBatch = self.criterion(outputs.float(), labels.long())
            # Compute the loss and the gradients
            # loss_CE_hardlabel = nn.NLLLoss()(torch.log(outputs), labels.long())
            # 手动计算软标签交叉熵损失（PyTorch的CrossEntropyLoss不支持软标签）
            loss_CE_softlabel = -torch.sum(soft_labels * torch.log_softmax(outputs, dim=-1), dim=-1)

            # Total loss
            # 根据 alpha 和 lambda_CL 的值选择损失函数组合
            # alpha: 软标签权重 (0=只用硬标签, 1=只用软标签)
            # lambda_CL: 对比学习权重 (0=不用对比学习, 1=只用对比学习)
            
            if self.lambda_CL == 0.0:
                # 不用对比学习
                if self.alpha == 0.0:
                    # 只用硬标签
                    loss = loss_CE_hardlabel
                elif self.alpha == 1.0:
                    # 只用软标签
                    loss = loss_CE_softlabel
                else:
                    # 硬标签 + 软标签
                    loss = (1 - self.alpha) * loss_CE_hardlabel + self.alpha * loss_CE_softlabel
            else:
                # 使用对比学习
                if self.alpha == 0.0:
                    # 硬标签 + 对比学习
                    loss = (1 - self.lambda_CL) * loss_CE_hardlabel + self.lambda_CL * loss_CL
                elif self.alpha == 1.0:
                    # 软标签 + 对比学习
                    loss = (1 - self.lambda_CL) * loss_CE_softlabel + self.lambda_CL * loss_CL
                else:
                    # 三者都用：硬标签 + 软标签 + 对比学习
                    # 非对比学习部分按 alpha 分配，然后整体按 lambda_CL 分配
                    loss_non_CL = (1 - self.alpha) * loss_CE_hardlabel + self.alpha * loss_CE_softlabel
                    loss = (1 - self.lambda_CL) * loss_non_CL + self.lambda_CL * loss_CL

            # 多样性损失：惩罚预测分布偏离目标分布，防止塌陷到单一模型
            if self.lambda_div > 0.0 and soft_labels is not None:
                probs = torch.softmax(outputs, dim=-1)
                probs_mean = probs.mean(dim=0)
                soft_labels_mean = soft_labels.mean(dim=0)
                # KL(probs_mean || soft_labels_mean)，加上小的epsilon防止log(0)
                loss_div = torch.sum(probs_mean * (torch.log(probs_mean + 1e-8) - torch.log(soft_labels_mean + 1e-8)))
                loss = loss + self.lambda_div * loss_div

            # print(f"Loss type: {type(loss)}")

            # train_data.update(loss_InfoBtach)
            train_data.update(loss)

            loss = loss.mean()

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(self.mlp_text.parameters(), max_norm=1.0)
            if hasattr(self, 'cl_projection') and self.cl_shared:
                torch.nn.utils.clip_grad_norm_(self.cl_projection.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # 更新学习率（transformer scheduler 每batch更新，cosine 每epoch更新）
            if self.use_scheduler and self.scheduler_type != 'cosine':
                self.scheduler.step_and_update_lr()

            # Compute the accuracy
            _, predictions = torch.max(outputs, 1)
            correct = (predictions == labels).sum().item()
            accuracy = correct / labels.size(0)

            all_loss.append(loss.item())
            all_acc.append(accuracy)

            if i % 10 == 9:
                loop.set_postfix(acc=np.mean(all_acc), loss=np.mean(all_loss))

        return np.mean(all_loss), np.mean(all_acc), single_prune_time

    def evaluate(self, dataloader):
        all_loss = []
        all_acc = []
        all_acc_top_k = []

        # Switch model to eval mode
        self.model.eval()

        # The loop through batches
        with torch.no_grad():
            loop = tqdm(
                enumerate(dataloader),
                total=len(dataloader),
                desc="  validation: ",
                unit="batch",
                leave=False,
                disable=not self.verbose,
            )
            for i, batch in loop:
                if len(batch) == 5:
                    inputs, labels, soft_labels, texts, dataset_ids = batch
                elif len(batch) == 4:
                    inputs, labels, soft_labels, texts = batch
                    dataset_ids = None
                elif len(batch) == 3:
                    inputs, labels, texts = batch
                    dataset_ids = None
                else:
                    inputs, labels = batch
                    dataset_ids = None

                inputs = inputs.to(self.device, dtype=torch.float32)
                labels = labels.to(self.device, dtype=torch.float32)
                if dataset_ids is not None:
                    dataset_ids = dataset_ids.to(self.device, dtype=torch.long)

                # 处理文本特征
                text_features = process_text(texts, self.device, output_dim=self.output_dim, bert_model=self.bert_model, mlp_text=self.mlp_text, LLM_mode=self.LLM_mode)

                outputs = self.model(inputs.float(), dataset_ids, text_features).to(self.device)

                # Compute the loss
                loss = self.criterion(outputs.float(), labels.long())

                # Compute top k accuracy
                acc_top_k = self.compute_topk_acc(outputs, labels, k=4)

                all_loss.append(loss.mean().item())
                all_acc.append(acc_top_k[1])
                all_acc_top_k.append(acc_top_k)

                # Report on progress bar
                if i % 10 == 9:
                    loop.set_postfix(
                        val_loss=np.mean(all_loss),
                        val_acc=np.mean(all_acc),
                    )

        return np.mean(all_loss), np.mean(all_acc), all_acc_top_k

    # def train(self, n_epochs, training_loader, validation_loader, verbose=True):
    def train(self, n_epochs, train_data, validation_loader, verbose=True):

        train_loader = torch.utils.data.DataLoader(train_data, batch_size=self.batch_size, shuffle=True)
        timestamp = datetime.now().strftime('%d%m%Y_%H%M%S')
        writer = SummaryWriter(self.runs_dir + '/{}_{}'.format(self.model_name, timestamp))
        self.n_epochs = n_epochs
        self.verbose = verbose
        best_val_loss = np.inf
        best_val_acc = 0
        best_model = None
        prune_time = 0
        # Set up early stop (disabled)
        # early_stopper = EarlyStopper(patience=5, min_delta=0.01)  # 从10改为5，更早停止

        # Set up scheduler
        if self.use_scheduler:
            if self.scheduler_type == 'cosine':
                self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=n_epochs,
                    eta_min=1e-6,
                )
            else:
                self.scheduler = ScheduledOptim(
                    self.optimizer,
                    lr_mul=.75,
                    d_model=self.d_model,
                    n_warmup_steps=self.n_warmup_steps,
                )

        # Check if saving dirs exist (if not create them)
        model_path = os.path.join(
            self.weights_dir,
            self.model_name,
            'model_{}'.format(timestamp)
        )
        Path(os.path.join(self.weights_dir, self.model_name))\
           .mkdir(parents=True, exist_ok=True)

        tic = perf_counter()
        for epoch in range(n_epochs):
            # Make sure gradient tracking is on and do a pass
            self.model.train(True)
            # avg_loss, avg_acc = self.train_one_epoch(epoch, writer, training_loader)
            avg_loss, avg_acc, single_prune_time = self.train_one_epoch(epoch, writer, train_data, train_loader)
            prune_time += single_prune_time
            # We don't need gradients on to do reporting
            self.model.train(False)

            # Run model on validation data to evaluate
            avg_val_loss, avg_val_acc, val_topk_acc = self.evaluate(validation_loader)

            avg_val_top1 = np.mean([x[1] for x in val_topk_acc])
            avg_val_top2 = np.mean([x[2] for x in val_topk_acc])
            avg_val_top3 = np.mean([x[3] for x in val_topk_acc])
            avg_val_top4 = np.mean([x[4] for x in val_topk_acc])

            # Epoch reporting
            print(
                "Epoch [{}/{}] {:.2f}secs : acc: {:.3f}, val_acc: {:.3f}, loss: {:.3f}, val_loss: {:.3f}, top k val_acc: k=1: {:.3f} k=2: {:.3f} k=3: {:.3f} k=4: {:.3f}"\
                .format(epoch, n_epochs, perf_counter()-tic, avg_acc, avg_val_acc, avg_loss, avg_val_loss, avg_val_top1, avg_val_top2, avg_val_top3, avg_val_top4)
            )

            # Log the running loss averaged per batch
            writer.add_scalars('Training vs. Validation Accuracy',
                {'Training': avg_acc, 'Validation': avg_val_acc},
                epoch + 1
            )
            writer.add_scalars('Training vs. Validation Loss',
                {'Training': avg_loss, 'Validation': avg_val_loss},
                epoch + 1
            )
            writer.flush()


            # train_data.update(avg_loss)

            # Cosine scheduler 每epoch步进一次
            if self.use_scheduler and self.scheduler_type == 'cosine':
                self.scheduler.step()

            # Track best performance
            if avg_val_acc > best_val_acc:
                best_val_acc = avg_val_acc
                best_model = copy.deepcopy(self.model)
                print(f"当前最佳验证准确率: {best_val_acc:.4f}")

            # 每个epoch都保存权重，命名包含epoch编号
            epoch_model_path = model_path + f'_epoch_{epoch}'
            save_dict = {
                'model': self.model.state_dict(),
                'mlp_text': self.mlp_text.state_dict(),
            }
            if not self.cl_shared:
                save_dict['mlp_ts'] = self.mlp_ts.state_dict()
            else:
                save_dict['cl_projection'] = self.cl_projection.state_dict()
            torch.save(save_dict, epoch_model_path)
            print(f"模型已保存: {epoch_model_path} (epoch {epoch}, val_acc={avg_val_acc:.4f})")

            # Early stopping (disabled)
            # if (epoch > 5 and early_stopper.early_stop_acc(avg_val_acc)) or ((perf_counter()-tic) > 70000):
            #     break

        # Collect the results
        results = {
            'n_epochs': epoch + 1,
            'training_time': perf_counter()-tic,
            'acc': avg_acc,
            'val_acc': avg_val_acc,
            'loss': avg_loss,
            'val_loss': avg_val_loss,
            'top_2_val_acc': avg_val_top2,
            'top_3_val_acc': avg_val_top3,
            'top_4_val_acc': avg_val_top4,
        }

        return best_model, results, model_path, timestamp, prune_time


    def compute_topk_acc(self, outputs, labels, k=4):
            '''Compute top k accuracy'''
            mean_acc_top_k = {k:[] for k in range(1, k+1)}

            _, y_pred = outputs.topk(k=k, dim=1)  # _, [B, n_classes] -> [B, maxk]
            y_pred = y_pred.t()
            target_reshaped = labels.view(1, -1).expand_as(y_pred)
            correct = (y_pred == target_reshaped)

            for k in range(1, k+1):
                ind_which_topk_matched_truth = correct[:k]  # [maxk, B] -> [k, B]
                flattened_indicator_which_topk_matched_truth = ind_which_topk_matched_truth.reshape(-1).float()  # [k, B] -> [kB]
                tot_correct_topk = flattened_indicator_which_topk_matched_truth.float().sum(dim=0, keepdim=True)  # [kB] -> [1]
                topk_acc = tot_correct_topk / labels.size(0)  # topk accuracy for entire batch
                mean_acc_top_k[k].append(topk_acc.item())

            return mean_acc_top_k


    def torch_devices_info(self):
            print("----------------------------------------------------------------")
            print("Is there a GPU available: {}".format(torch.cuda.is_available()))
            print("Number of allocated devices: {}".format(torch.cuda.device_count()))
            curr_device_id = torch.cuda.current_device()
            print("Index of current device: {}".format(curr_device_id))
            print("Name of current divice: '{}'".format(torch.cuda.get_device_name(curr_device_id)))
            print("Memory allocated:", round(torch.cuda.memory_allocated(curr_device_id)/1024**3, 3), 'GB')
            print("Memory cached:   ", round(torch.cuda.memory_reserved(curr_device_id)/1024**3, 3), 'GB')
            print("----------------------------------------------------------------")

class EarlyStopper:
    def __init__(self, patience=5, min_delta=0.0001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_val_loss = np.inf
        self.max_val_acc = 0

    def early_stop(self, val_loss):
        if val_loss < self.min_val_loss:
            self.min_val_loss = val_loss
            self.counter = 0
        elif val_loss > (self.min_val_loss - self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False

    def early_stop_acc(self, val_acc):
        if val_acc > self.max_val_acc:
            self.max_val_acc = val_acc
            self.counter = 0
        elif val_acc < (self.max_val_acc - self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


class ScheduledOptim():
    '''A simple wrapper class for learning rate scheduling
                    https://github.com/jadore801120/attention-is-all-you-need-pytorch/blob/132907dd272e2cc92e3c10e6c4e783a87ff8893d/transformer/Optim.py#L4
    '''

    def __init__(self, optimizer, lr_mul, d_model, n_warmup_steps):
        self._optimizer = optimizer
        self.lr_mul = lr_mul
        self.d_model = d_model
        self.n_warmup_steps = n_warmup_steps
        self.n_steps = 0


    def step_and_update_lr(self):
        "Step with the inner optimizer"
        self._update_learning_rate()
        self._optimizer.step()


    def zero_grad(self):
        "Zero out the gradients with the inner optimizer"
        self._optimizer.zero_grad()


    def _get_lr_scale(self):
        d_model = self.d_model
        n_steps, n_warmup_steps = self.n_steps, self.n_warmup_steps
        return (d_model ** -0.5) * min(n_steps ** (-0.5), n_steps * n_warmup_steps ** (-1.5))


    def _update_learning_rate(self):
        ''' Learning rate scheduling per step '''

        self.n_steps += 1
        lr = self.lr_mul * self._get_lr_scale()

        for param_group in self._optimizer.param_groups:
            param_group['lr'] = lr

        return lr

    def plot_lr(self, steps=400000):
        lr = []
        tmp_n_steps = self.n_steps
        self.n_steps = 0

        for i in range(steps):
            lr.append(self._update_learning_rate())

        plt.figure(figsize=(10, 8))
        plt.grid(True)
        plt.title('Scheduler d_model = {}'.format(self.d_model))
        plt.plot(lr)
        plt.ylabel('Learning Rate')
        plt.xlabel('Train Step')
        plt.tight_layout()
        plt.show()

        self.n_steps = tmp_n_steps


def json_file(x):
    if not os.path.isfile(x):
        raise argparse.ArgumentTypeError("{} is not a file".format(x))

    try:
        with open(x) as f:
               variables = json.load(f)
    except Exception as e:
        raise argparse.ArgumentTypeError("{} is not a json file".format(x))

    return variables