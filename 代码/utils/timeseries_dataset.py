
import os
from tqdm import tqdm

from utils.config import *

import pandas as pd
import numpy as np
import math
from collections import Counter
from sklearn.utils.class_weight import compute_class_weight

import torch
from torch.utils.data import Dataset



def create_splits(data_path, split_per=0.7, seed=None, read_from_file=None):
    """Creates the splits of a single dataset to train, val, test subsets.
    This is done either randomly, or with a seed, or read the split from a
    file. Please see such files (the ones we used for our experiments) in
    the directory "experiments/supervised_splits" or
    "experiments/unsupervised_splits".

    Note: The test set will be created only when reading the splits
        from a file, otherwise only the train, val set are generated.
        The train, val subsets share the same datasets/domains.
        The test sets that we used in the unsupervised experiments
        do not (thus the supervised, unsupervised notation).

    :param data_path: path to the initial dataset to be split
    :param split_per: the percentage in which to create the splits
        (skipped when read_from_file)
    :param seed: the seed to use to create the 'random' splits
        (we strongly advise you to use small numbers)
    :param read_from_file: file to read fixed splits from

    :return train_set: list of strings of time series file names
    :return val_set: list of strings of time series file names
    :return test_set: list of strings of time series file names
    """
    train_set = []
    val_set = []
    test_set = []
    # dir_path = os.path.split(data_path)[0]
    dir_path = data_path

    # Set seed if provided
    if seed:
        np.random.seed(seed)

    # Read splits from file if provided
    if read_from_file is not None:
        df = pd.read_csv(read_from_file, index_col=0)
        subsets = list(df.index)

        if 'train_set' in subsets and 'val_set' in subsets:
            train_set = [x for x in df.loc['train_set'].tolist() if not isinstance(x, float) or not math.isnan(x)]
            val_set = [x for x in df.loc['val_set'].tolist() if not isinstance(x, float) or not math.isnan(x)]

            return train_set, val_set, test_set
        elif 'train_set' in subsets and 'test_set' in subsets:
            train_val_set = [x for x in df.loc['train_set'].tolist() if not isinstance(x, float) or not math.isnan(x)]
            test_set = [x for x in df.loc['test_set'].tolist() if not isinstance(x, float) or not math.isnan(x)]

            datasets = list(set([x.split('/')[0] for x in train_val_set]))
            datasets.sort()
        else:
            raise ValueError('Did not expect this type of file.')
    else:
        # 检查是否是单个数据集目录（直接包含CSV文件）
        csv_files = [x for x in os.listdir(dir_path) if x.endswith('.csv')]
        
        if csv_files:
            # 单个数据集目录，直接处理CSV文件
            dataset = os.path.basename(dir_path)
            datasets = [dataset]
        else:
            # 多个数据集目录，查找子目录
            datasets = [x for x in os.listdir(dir_path) if os.path.isdir(os.path.join(dir_path, x))]
            datasets.sort()

    # Random split of train & val sets
    for dataset in datasets:
        # 判断是否是单个数据集目录
        if len(datasets) == 1 and os.path.basename(dir_path) == dataset:
            # 单个数据集目录，直接使用dir_path
            dataset_path = dir_path
            dataset_prefix = ""  # 单个数据集目录不需要前缀
        else:
            # 多个数据集目录，使用子目录
            dataset_path = os.path.join(dir_path, dataset)
            dataset_prefix = dataset
        
        # Read file names
        fnames = os.listdir(dataset_path)

        # Decide on the size of each subset
        n_timeseries = len(fnames)
        train_split = math.ceil(n_timeseries * split_per)
        val_split = n_timeseries - train_split

        # Select random files for each subset
        if n_timeseries > 1:
            train_idx = np.random.choice(
                np.arange(n_timeseries),
                size=train_split,
                replace=False
            )
            val_idx = np.asarray([x for x in range(n_timeseries) if x not in train_idx])

            # Replace indexes with file names
            train_set.extend([os.path.join(dataset_prefix, fnames[x]) for x in train_idx])
            val_set.extend([os.path.join(dataset_prefix, fnames[x]) for x in val_idx])
        else:
            # If there's only one file, use it for both train and val
            # This ensures val_set is not empty
            train_set.extend([os.path.join(dataset_prefix, fnames[0])])
            val_set.extend([os.path.join(dataset_prefix, fnames[0])])

    return train_set, val_set, test_set


def read_files(data_path):
    """Returns a list of names of the csv files in the
    directory given.

    :param data_path: path to the directory/-ies with csv time series files
    :return fnames: list of strings
    """

    # Load everything you can find
    fnames = [x for x in os.listdir(data_path) if ".csv" in x and "tsfresh" not in x.lower()]

    if len(fnames) > 0:
        pass
        # dataset = data_path.split('/')[-1]
        # dataset = dataset if len(dataset) > 0 else data_path.split('/')[-2]
        # fnames = [os.path.join(dataset, x) for x in fnames]
    else:
        datasets = [x for x in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, x))]
        for dataset in datasets:

            # Read file names
            curr_fnames = os.listdir(os.path.join(data_path, dataset))
            curr_fnames = [os.path.join(dataset, x) for x in curr_fnames]
            fnames.extend(curr_fnames)

    return fnames


class TimeseriesDataset(Dataset):
    def __init__(self, data_path, fnames, text_data_path=None, verbose=True):
        self.data_path = data_path
        self.fnames = fnames
        self.labels = []
        self.samples = []
        self.text_data = []
        self.soft_labels = []
        self.indexes = []
        self.dataset_ids = []

        if len(self.fnames) == 0:
            return

        # 根据数据路径自动选择文本描述文件夹
        # 从data_path推导出data目录路径
        # 确保MSAD_Text目录在data目录下
        data_dir = data_path
        # 向上查找直到找到data目录
        while os.path.basename(data_dir) != 'data' and os.path.dirname(data_dir) != data_dir:
            data_dir = os.path.dirname(data_dir)
        
        if 'TSB_512_train' in data_path:
            text_data_path = os.path.join(data_dir, 'MSAD_Text', 'description', 'TSB_128')
        elif 'TSB_512_test' in data_path:
            text_data_path = os.path.join(data_dir, 'MSAD_Text', 'description', 'TSB_128')
        elif 'TSB_128_train' in data_path:
            text_data_path = os.path.join(data_dir, 'MSAD_Text', 'description', 'TSB_128_train')
        elif 'TSB_128_test' in data_path:
            text_data_path = os.path.join(data_dir, 'MSAD_Text', 'description', 'TSB_128_test')
        elif 'TSB_128_merged' in data_path:
            if 'test' in data_path.lower():
                text_data_path = os.path.join(data_dir, 'MSAD_Text', 'description', 'TSB_128_test')
            else:
                text_data_path = os.path.join(data_dir, 'MSAD_Text', 'description', 'TSB_128_train')
        elif 'TSB_128_random_split' in data_path:
            if 'test' in data_path.lower():
                text_data_path = os.path.join(data_dir, 'MSAD_Text', 'description', 'TSB_128')
                # 对于随机分割的测试集，使用特定的测试文本描述文件夹
                dataset_name = os.path.basename(os.path.dirname(data_path))
                text_data_path = os.path.join(text_data_path, f'{dataset_name.lower()}_test')
            else:
                text_data_path = os.path.join(data_dir, 'MSAD_Text', 'description', 'TSB_128')
                # 对于随机分割的训练集，使用特定的训练文本描述文件夹
                dataset_name = os.path.basename(os.path.dirname(data_path))
                text_data_path = os.path.join(text_data_path, f'{dataset_name.lower()}_train')
        else:
            text_data_path = os.path.join(data_dir, 'MSAD_Text', 'description', 'TSB_128')
        
        print(f"计算得到的text_data_path: {text_data_path}")

        dataset_name_to_id = {'pems03': 0, 'pems04': 1, 'pems07': 2, 'pems08': 3}

        # Read datasets
        for fname in tqdm(self.fnames, disable=not verbose, desc="Loading dataset"):
            # 处理文件路径
            if '/' in fname:
                # 多个数据集目录的情况，fname可能有嵌套路径，统一从文件名提取数据集
                file_path = os.path.join(self.data_path, fname)
                filename = os.path.basename(fname)
                if filename.startswith('PEMS03'):
                    dataset = 'pems03'
                elif filename.startswith('PEMS04'):
                    dataset = 'pems04'
                elif filename.startswith('PEMS07'):
                    dataset = 'pems07'
                elif filename.startswith('PEMS08'):
                    dataset = 'pems08'
                else:
                    dataset = fname.split('/')[0]
            else:
                # 单个数据集目录的情况，fname格式为 "filename.csv"
                file_path = os.path.join(self.data_path, fname)
                # 从文件名中提取数据集名称
                filename = os.path.basename(fname)
                if filename.startswith('PEMS03'):
                    dataset = 'pems03'
                elif filename.startswith('PEMS04'):
                    dataset = 'pems04'
                elif filename.startswith('PEMS07'):
                    dataset = 'pems07'
                elif filename.startswith('PEMS08'):
                    dataset = 'pems08'
                else:
                    dataset = os.path.basename(self.data_path)
            
            data = pd.read_csv(file_path)
            
            dataset_lower = dataset.lower()
            # 使用file_name作为索引
            curr_idxs = data['file_name'].tolist()
            curr_idxs = [os.path.join(dataset, x) for x in curr_idxs]

            self.indexes.extend(curr_idxs)
            self.labels.extend(data['label'].tolist())
            # 从第11列开始取特征（feature_0到feature_535，共512+24维）
            self.samples.append(data.iloc[:, 11:].values)
            # soft labels在列3-10（8个模型）
            self.soft_labels.append(data.iloc[:, 3:11].values)

            dataset_id = dataset_name_to_id.get(dataset_lower, -1)
            self.dataset_ids.extend([dataset_id] * len(curr_idxs))
            # Load text data if text_data_path is provided
            if text_data_path:
                print(f"使用数据集名称: {dataset_lower}")
                # 构建文本描述文件路径
                text_dir = os.path.join(text_data_path, dataset_lower)
                if os.path.exists(text_dir):
                        # 直接使用带有文件名的原始文本文件
                        text_file = os.path.join(text_dir, f'{dataset_lower}_weather_5min_descriptions_en_with_filenames.txt')
                        print(f"加载文本描述文件: {text_file}")
                        # 读取txt文件内容，解析文件名、时间戳和描述
                        text_descriptions = {}
                        with open(text_file, 'r', encoding='utf-8') as f:
                            for line in f:
                                line = line.strip()
                                if line:
                                    # 处理格式：文件名, [时间戳] 描述
                                    if ',' in line:
                                        # 分割文件名和描述部分
                                        parts = line.split(',', 1)
                                        if len(parts) == 2:
                                            filename = parts[0].strip()
                                            desc_part = parts[1].strip()
                                            # 提取时间戳和描述
                                            if desc_part.startswith('['):
                                                timestamp_end = desc_part.find(']')
                                                if timestamp_end != -1:
                                                    timestamp = desc_part[1:timestamp_end]
                                                    description = desc_part[timestamp_end+2:].strip() if timestamp_end+2 < len(desc_part) else ''
                                                    # 直接使用简化后的文本描述
                                                    text_descriptions[filename] = description
                        print(f"文本描述文件加载完成，共 {len(text_descriptions)} 条记录")
                        # 为每个样本匹配对应的文本描述
                        texts = []
                        match_count = 0
                        # 遍历每个样本的文件名
                        for idx in curr_idxs[:5]:  # 只处理前5个样本用于调试
                            # 提取文件名（去掉路径）
                            filename = os.path.basename(idx)
                            print(f"原始文件名: {filename}")
                            # 处理文件名格式差异：移除多余的前缀（如PEMS07_）
                            # 只移除一个前缀，保留核心文件名格式
                            if filename.startswith('PEMS07_PEMS07_'):
                                filename = filename[7:]  # 移除第一个'PEMS07_'前缀
                                print(f"处理后文件名: {filename}")
                            elif filename.startswith('PEMS03_PEMS03_'):
                                filename = filename[7:]  # 移除第一个'PEMS03_'前缀
                            elif filename.startswith('PEMS04_PEMS04_'):
                                filename = filename[7:]  # 移除第一个'PEMS04_'前缀
                            elif filename.startswith('PEMS08_PEMS08_'):
                                filename = filename[7:]  # 移除第一个'PEMS08_'前缀
                            
                            # 尝试根据文件名匹配文本描述
                            if filename in text_descriptions:
                                texts.append(text_descriptions[filename])
                                match_count += 1
                                print(f"匹配成功: {text_descriptions[filename]}")
                            else:
                                # 如果没有找到对应的文本描述，直接报错
                                raise ValueError(f"找不到文件 {filename} 对应的文本描述")
                        # 处理剩余样本
                        for idx in curr_idxs[5:]:
                            # 提取文件名（去掉路径）
                            filename = os.path.basename(idx)
                            # 处理文件名格式差异：移除多余的前缀（如PEMS07_）
                            if filename.startswith('PEMS07_PEMS07_'):
                                filename = filename[7:]  # 移除第一个'PEMS07_'前缀
                            elif filename.startswith('PEMS03_PEMS03_'):
                                filename = filename[7:]  # 移除第一个'PEMS03_'前缀
                            elif filename.startswith('PEMS04_PEMS04_'):
                                filename = filename[7:]  # 移除第一个'PEMS04_'前缀
                            elif filename.startswith('PEMS08_PEMS08_'):
                                filename = filename[7:]  # 移除第一个'PEMS08_'前缀
                            
                            # 尝试根据文件名匹配文本描述
                            if filename in text_descriptions:
                                texts.append(text_descriptions[filename])
                                match_count += 1
                            else:
                                # 如果没有找到对应的文本描述，直接报错
                                raise ValueError(f"找不到文件 {filename} 对应的文本描述")
                        # 打印匹配情况
                        if len(curr_idxs) > 0:
                            print(f"数据集 {dataset}: 找到 {match_count}/{len(curr_idxs)} 个匹配的文本描述")
                            self.text_data.extend(texts)
                else:
                    # 如果没有找到文本文件，使用空字符串
                    self.text_data.extend([''] * len(curr_idxs))
            else:
                # 如果没有文本数据路径，使用空字符串
                self.text_data.extend([''] * len(curr_idxs))


        # Load text data if text_data_path is provided
            # if text_data_path:
                # text_file = os.path.join(text_data_path, fname)
                # with open(text_file, 'r') as file:
                    # lines = [line.strip() for line in file.readlines()]
                # self.text_data.extend(lines)
                # print(f"Loaded text for {fname}: {lines}")

        # Concatenate samples and labels
        self.labels = np.asarray(self.labels)
        self.samples = np.concatenate(self.samples, axis=0)
        self.soft_labels = np.concatenate(self.soft_labels, axis=0)
        self.dataset_ids = np.asarray(self.dataset_ids)

        # Add channels dimension
        self.samples = self.samples[:, np.newaxis, :]

    def __len__(self):
        if isinstance(self.labels, np.ndarray):
            return self.labels.size
        else:
            return len(self.labels)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        label = self.labels[idx]
        soft_label = self.soft_labels[idx]
        dataset_id = self.dataset_ids[idx]
        if self.text_data:
            text = self.text_data[idx]
            return sample, label, soft_label, text, dataset_id
        return sample, label, soft_label, None, dataset_id
    def __getallsamples__(self):
        return self.samples

    def __getalllabels__(self):
        return self.labels

    def getallindex(self):
        return self.indexes

    def __getlabel__(self, idx):
        return self.labels[idx]

    def get_weights_subset(self, device):
        '''Compute and return the class weights for the dataset'''

        # Count labels within those indices
        labels = np.fromiter(map(self.__getlabel__, range(self.__len__())), dtype=np.int16)

        # Compute weights
        labels_exist = np.unique(labels)
        labels_not_exist = [x for x in np.arange(len(detector_names)) if x not in labels_exist]
        sklearn_class_weights = list(compute_class_weight(class_weight='balanced', classes=np.unique(labels), y=labels))
        for i in labels_not_exist:
            sklearn_class_weights.insert(i, 1)

        # Test
        # print('------------------------------------------')
        # counter = Counter(labels)
        # for detector, weight in zip(detector_names, sklearn_class_weights):
        # 	print(f'{detector} : {counter[detector_names.index(detector)]}, {weight:.3f}')

        return torch.Tensor(sklearn_class_weights).to(device)
