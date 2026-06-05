import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from collections import defaultdict

# 8个候选模型列表（新数据）
detector_names = [
    'AGCRN',
    'D2STGNN',
    'DCRNN',
    'GWNetRAFTFusion',
    'GraphWaveNet',
    'STMetaRAFTFusion',
    'STMetaRAFTFusionReliabilityV3',
    'STMetaRAFTFusionResidualV2'
]

# 数据集列表
datasets = ['PEMS03', 'PEMS04', 'PEMS07', 'PEMS08']

# 主数据目录
base_data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'pems')

# 输出目录 (PCA特征版本，622时间顺序划分)
base_output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
output_train_dir = os.path.join(base_output_dir, 'pems_512_pca_train')
output_val_dir = os.path.join(base_output_dir, 'pems_512_pca_val')
output_test_dir = os.path.join(base_output_dir, 'pems_512_pca_test')

# 数据片段参数
SAMPLES_PER_HOUR = 12  # 每小时12个样本（每5分钟一个）
SAMPLES_PER_DAY = SAMPLES_PER_HOUR * 24  # 每天288个样本
SAMPLES_PER_WEEK = SAMPLES_PER_DAY * 7  # 每周2016个样本
OVERLAP = 10  # 相邻片段重叠10个样本
STEP_SIZE = 1  # 每个片段新增1个样本


def find_segment_file(dataset_name, segment_index):
    """根据片段索引找到对应的文件路径"""
    segments_dir = os.path.join(base_data_dir, dataset_name, 'segments_new')
    
    folder_start = (segment_index // 100) * 100
    folder_end = folder_start + 99
    folder_name = f"folder_{folder_start:03d}_{folder_end:03d}"
    
    file_name = f"{dataset_name}_hour_{segment_index:05d}.csv"
    folder_path = os.path.join(segments_dir, folder_name)
    file_path = os.path.join(folder_path, file_name)
    
    if os.path.exists(file_path):
        return file_path
    
    return None


def load_segment_data(dataset_name, segment_index):
    """加载单个数据片段"""
    file_path = find_segment_file(dataset_name, segment_index)
    if file_path:
        df = pd.read_csv(file_path)
        return df.values.flatten().tolist()
    return None


def calculate_statistics(data, prefix=''):
    """计算统计特征"""
    if not data or len(data) == 0:
        return {
            f'{prefix}mean': 0.0,
            f'{prefix}std': 0.0,
            f'{prefix}max': 0.0,
            f'{prefix}min': 0.0,
            f'{prefix}median': 0.0,
            f'{prefix}q25': 0.0,
            f'{prefix}q75': 0.0,
            f'{prefix}skewness': 0.0
        }
    
    data_array = np.array(data)
    
    # 基础统计特征
    mean_val = np.mean(data_array)
    std_val = np.std(data_array)
    max_val = np.max(data_array)
    min_val = np.min(data_array)
    
    # 分布特征
    median_val = np.median(data_array)
    q25_val = np.percentile(data_array, 25)
    q75_val = np.percentile(data_array, 75)
    
    # 形状特征
    skewness_val = 0
    if std_val > 0:
        skewness_val = np.mean(((data_array - mean_val) / std_val) ** 3)
    
    return {
        f'{prefix}mean': mean_val,
        f'{prefix}std': std_val,
        f'{prefix}max': max_val,
        f'{prefix}min': min_val,
        f'{prefix}median': median_val,
        f'{prefix}q25': q25_val,
        f'{prefix}q75': q75_val,
        f'{prefix}skewness': skewness_val
    }


def load_features(dataset_name):
    """加载特征数据，从第一列读取名称，确保每个样本名称只处理一次"""
    features_dir = os.path.join(base_data_dir, dataset_name, 'features_512')
    feature_files = sorted([f for f in os.listdir(features_dir) if f.endswith('.csv')])
    
    # 使用字典来存储每个样本名称对应的特征值，确保去重
    features_dict = {}
    
    for file in feature_files:
        file_path = os.path.join(features_dir, file)
        df = pd.read_csv(file_path)
        
        # 第一列是 sample_name
        for _, row in df.iterrows():
            sample_name = row['sample_name']
            # 只保留第一个出现的样本名称及其特征值
            if sample_name not in features_dict:
                feature_values = row.drop('sample_name').values.tolist()
                features_dict[sample_name] = feature_values
    
    # 将字典转换为列表
    feature_names = list(features_dict.keys())
    all_features = list(features_dict.values())
    
    return all_features, feature_names


def load_performance_new(dataset_name):
    """加载新格式的性能数据（8个模型，合并在一个CSV中）"""
    score_dir = os.path.join(base_data_dir, dataset_name, f'{dataset_name.lower()}_score_8model')
    score_file = os.path.join(score_dir, f'{dataset_name}_all_models_results.csv')
    
    if not os.path.exists(score_file):
        print(f"警告: 找不到新格式性能数据文件: {score_file}")
        return {}
    
    # 读取合并的CSV文件
    df = pd.read_csv(score_file)
    
    # 按file_name分组，忽略segment_index，固定为0以匹配特征文件格式
    performance_dict = {}
    grouped = df.groupby('file_name')
    
    for file_name, group in grouped:
        # 生成与特征文件中的sample_name格式完全匹配的key
        # 例如: PEMS03_hour_00000.csv -> PEMS03_PEMS03_hour_00000.csv@0
        key = f"{dataset_name}_{file_name}@0"
        perf = {}
        for _, row in group.iterrows():
            perf[row['model_name']] = row['average_score']
        performance_dict[key] = perf
    
    return performance_dict


def get_segment_index_from_filename(file_name):
    """从文件名中提取片段索引"""
    # PEMS03_hour_00000.csv -> 0
    index_str = file_name.split('_')[-1].replace('.csv', '')
    return int(index_str)


def get_sample_index_from_segment(segment_index):
    """根据片段索引获取样本索引（去重后的时间序列位置）"""
    # 每个片段贡献1个新样本（因为有10个重叠）
    return segment_index


def get_day_of_sample(sample_index):
    """根据样本索引获取是第几天"""
    return sample_index // SAMPLES_PER_DAY


def get_week_of_sample(sample_index):
    """根据样本索引获取是第几周"""
    return sample_index // SAMPLES_PER_WEEK


def get_samples_for_day(dataset_name, day_index, max_segment_index):
    """获取某一天的所有样本数据（去重）"""
    start_sample = day_index * SAMPLES_PER_DAY
    end_sample = start_sample + SAMPLES_PER_DAY
    
    day_data = []
    for sample_idx in range(start_sample, end_sample):
        # 样本索引对应片段索引（因为每个片段贡献1个新样本）
        segment_idx = sample_idx
        if segment_idx <= max_segment_index:
            segment_data = load_segment_data(dataset_name, segment_idx)
            if segment_data:
                # 只取最后一个值作为新样本（去重）
                day_data.append(segment_data[-1])
    
    return day_data


def get_samples_for_week(dataset_name, week_index, max_segment_index):
    """获取某一周的所有样本数据（去重）"""
    start_sample = week_index * SAMPLES_PER_WEEK
    end_sample = start_sample + SAMPLES_PER_WEEK
    
    week_data = []
    for sample_idx in range(start_sample, end_sample):
        segment_idx = sample_idx
        if segment_idx <= max_segment_index:
            segment_data = load_segment_data(dataset_name, segment_idx)
            if segment_data:
                # 只取最后一个值作为新样本（去重）
                week_data.append(segment_data[-1])
    
    return week_data


def split_622(matched_data):
    """按时间顺序（segment_index）划分为 6:2:2 训练/验证/测试集"""
    matched_data_sorted = sorted(matched_data, key=lambda x: x['segment_index'])
    n = len(matched_data_sorted)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)
    return (matched_data_sorted[:train_end],
            matched_data_sorted[train_end:val_end],
            matched_data_sorted[val_end:])


def process_dataset(dataset, data_split, matched_data, output_dir):
    """处理单个数据集的所有数据"""
    print(f"\n{'='*60}")
    print(f"处理数据集: {dataset}")
    print(f"{'='*60}")
    
    if len(matched_data) == 0:
        print(f"警告: 没有匹配的数据，跳过此数据集")
        return
    
    print(f"数据量: {len(matched_data)}")
    
    # 创建输出目录
    dataset_output_dir = os.path.join(output_dir, dataset)
    os.makedirs(dataset_output_dir, exist_ok=True)
    print(f"输出目录: {dataset_output_dir}")
    
    # 处理所有数据
    print("处理数据...")
    all_data = []
    
    # 使用进度条处理每条数据
    for i in tqdm(range(len(matched_data)), desc="处理数据", unit="条"):
        data_item = matched_data[i]
        feature = data_item['feature']
        feature_name = data_item['feature_name']
        file_name = data_item['file_name']
        segment_index = data_item['segment_index']
        perf = data_item['performance']
        
        # 计算软标签（使用性能分数的倒数作为概率，因为分数越低越好）
        scores = [perf.get(detector, float('inf')) for detector in detector_names]
        min_score = min(scores)
        if min_score == 0:
            min_score = 1e-9
        soft_labels = [min_score / max(score, 1e-9) for score in scores]
        soft_labels = [sl / sum(soft_labels) for sl in soft_labels]
        
        # 确定硬标签（性能最好的检测器）
        best_detector_idx = np.argmin(scores)
        label_index = best_detector_idx
        
        # 构建数据行
        row = {
            'file_name': file_name,
            'label': label_index,
            'performance_score': min_score  # 最佳性能分数
        }
        
        # 添加软标签（8个模型）
        for j, sl in enumerate(soft_labels):
            row[f'soft_label_{j}'] = sl
        
        # 添加特征值（512+24维）
        for j, val in enumerate(feature):
            row[f'feature_{j}'] = val
        
        all_data.append(row)
    
    # 保存为一个CSV文件
    if all_data:
        all_df = pd.DataFrame(all_data)
        output_file = os.path.join(dataset_output_dir, f"{dataset}_{data_split}.out.csv")
        all_df.to_csv(output_file, index=False)
        print(f"数据保存到: {output_file} ({len(all_data)} 条数据)")
    
    print(f"\n数据集 {dataset} 处理完成！")


def create_training_data():
    """创建训练数据（PCA特征 + 8模型性能 + 622时间划分）"""
    # 创建输出目录
    for out_dir in [output_train_dir, output_val_dir, output_test_dir]:
        os.makedirs(out_dir, exist_ok=True)

    for dataset in datasets:
        print(f"\n{'='*80}")
        print(f"处理数据集: {dataset}")
        print(f"{'='*80}")

        # 加载特征数据和对应的名称
        print(f"[1/4] 加载PCA特征数据...")
        features, feature_names = load_features(dataset)
        print(f"      加载了 {len(features)} 个特征样本")

        # 加载性能数据（新格式）
        print(f"[2/4] 加载性能数据...")
        performance_dict = load_performance_new(dataset)
        print(f"      加载了 {len(performance_dict)} 个性能记录")

        if len(performance_dict) == 0:
            print(f"警告: 无法加载性能数据，跳过此数据集")
            continue

        # 筛选出特征和性能都存在的数据（仅保留有性能分数的片段）
        print(f"[3/4] 匹配特征和性能数据...")
        matched_data = []
        for i, (feature, feature_name) in enumerate(zip(features, feature_names)):
            if feature_name in performance_dict:
                parts = feature_name.split('@')
                file_name = parts[0]
                segment_index = get_segment_index_from_filename(file_name)

                matched_data.append({
                    'feature': feature,
                    'feature_name': feature_name,
                    'file_name': file_name,
                    'segment_index': segment_index,
                    'performance': performance_dict[feature_name]
                })

        print(f"      匹配的数据量: {len(matched_data)}（仅有性能分数的片段）")

        if len(matched_data) == 0:
            print(f"      警告: 没有匹配的数据，跳过此数据集")
            continue

        # 按时间顺序 6:2:2 划分
        print(f"[4/4] 按时间顺序6:2:2划分并保存...")
        train_data, val_data, test_data = split_622(matched_data)
        print(f"      训练集: {len(train_data)}, 验证集: {len(val_data)}, 测试集: {len(test_data)}")

        if len(train_data) > 0:
            process_dataset(dataset, 'train', train_data, output_train_dir)
        if len(val_data) > 0:
            process_dataset(dataset, 'val', val_data, output_val_dir)
        if len(test_data) > 0:
            process_dataset(dataset, 'test', test_data, output_test_dir)

        print(f"\n数据集 {dataset} 全部处理完成！")


if __name__ == "__main__":
    create_training_data()
