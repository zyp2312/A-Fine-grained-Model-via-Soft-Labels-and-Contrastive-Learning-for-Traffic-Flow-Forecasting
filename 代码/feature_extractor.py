import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler
from scipy.linalg import eig

def load_adj_matrix(data_dir, dataset_name):
    """加载邻接矩阵"""
    adj_path = os.path.join(data_dir, dataset_name, f"{dataset_name}.csv")
    df = pd.read_csv(adj_path)
    
    # 获取所有节点ID
    nodes = sorted(list(set(df['from'].tolist() + df['to'].tolist())))
    node_id_map = {node: i for i, node in enumerate(nodes)}
    num_nodes = len(nodes)
    
    # 构建邻接矩阵
    adj_matrix = np.zeros((num_nodes, num_nodes))
    for _, row in df.iterrows():
        from_idx = node_id_map[row['from']]
        to_idx = node_id_map[row['to']]
        if 'distance' in df.columns:
            adj_matrix[from_idx][to_idx] = row['distance']
            adj_matrix[to_idx][from_idx] = row['distance']
        elif 'cost' in df.columns:
            adj_matrix[from_idx][to_idx] = row['cost']
            adj_matrix[to_idx][from_idx] = row['cost']
    
    return adj_matrix, node_id_map

def extract_temporal_features(hour_data):
    """提取时间特征"""
    features = []
    
    # 每个节点的统计特征
    for node_idx in range(hour_data.shape[1]):
        node_data = hour_data[:, node_idx]
        features.extend([
            np.mean(node_data),
            np.std(node_data),
            np.max(node_data),
            np.min(node_data),
            np.median(node_data),
            np.percentile(node_data, 25),
            np.percentile(node_data, 75),
            np.sum(node_data)
        ])
    
    return features

def extract_spatial_features(adj_matrix, node_data):
    """提取空间特征"""
    features = []
    num_nodes = node_data.shape[1]
    
    # 图的拉普拉斯矩阵特征值
    try:
        degree_matrix = np.diag(np.sum(adj_matrix, axis=1))
        laplacian = degree_matrix - adj_matrix
        eigenvalues, _ = eig(laplacian)
        eigenvalues = np.real(eigenvalues)
        eigenvalues.sort()
        # 取前10个最小的特征值
        features.extend(eigenvalues[:10].tolist())
    except:
        features.extend([0]*10)
    
    # 空间聚合特征
    # 确保只访问adj_matrix中有效的索引
    max_nodes = min(num_nodes, adj_matrix.shape[0])
    for i in range(max_nodes):
        try:
            neighbors = np.where(adj_matrix[i] > 0)[0]
            # 确保neighbors中的索引在node_data的范围内
            valid_neighbors = [n for n in neighbors if n < num_nodes]
            if len(valid_neighbors) > 0:
                neighbor_avg = np.mean(node_data[:, valid_neighbors], axis=(0, 1))
                features.append(neighbor_avg)
            else:
                features.append(0)
        except:
            features.append(0)
    # 如果节点数量少于邻接矩阵大小，补零
    if max_nodes < num_nodes:
        features.extend([0] * (num_nodes - max_nodes))
    
    return features

def normalize_features(features):
    """特征标准化"""
    scaler = StandardScaler()
    features = np.array(features).reshape(-1, 1)
    normalized_features = scaler.fit_transform(features).flatten()
    return normalized_features

def project_to_512d(features):
    """将特征投影到512维"""
    features = np.array(features)
    
    # 如果特征维度不足512，补零
    if len(features) < 512:
        padded_features = np.zeros(512)
        padded_features[:len(features)] = features
        return padded_features
    # 如果特征维度超过512，使用简单方法降维
    else:
        # 直接取前512个特征
        return features[:512]

def extract_statistical_features(hour_data):
    """提取24维统计特征"""
    features = []
    
    # 全局统计特征
    global_data = hour_data.flatten()
    features.extend([
        np.mean(global_data),
        np.std(global_data),
        np.max(global_data),
        np.min(global_data),
        np.median(global_data),
        np.percentile(global_data, 25),
        np.percentile(global_data, 75),
        np.sum(global_data),
        np.var(global_data),
        np.ptp(global_data)  # 峰峰值
    ])
    
    # 时间维度统计特征
    time_mean = np.mean(hour_data, axis=1)
    features.extend([
        np.mean(time_mean),
        np.std(time_mean),
        np.max(time_mean),
        np.min(time_mean)
    ])
    
    # 空间维度统计特征
    node_mean = np.mean(hour_data, axis=0)
    features.extend([
        np.mean(node_mean),
        np.std(node_mean),
        np.max(node_mean),
        np.min(node_mean)
    ])
    
    # 额外的统计特征
    features.extend([
        np.mean(np.diff(hour_data, axis=0)),  # 时间差分均值
        np.mean(np.diff(hour_data, axis=1))   # 空间差分均值
    ])
    
    # 确保特征维度为24
    if len(features) < 24:
        features.extend([0] * (24 - len(features)))
    elif len(features) > 24:
        features = features[:24]
    
    return features

def extract_time_period_features(hour_data):
    """提取12维度的时间段当天和12维度的时间段当周的统计数据"""
    features = []
    
    # 12维度的时间段当天统计数据
    # 假设每小时12个时间步，计算每个时间步的统计特征
    for i in range(min(12, hour_data.shape[0])):
        time_step_data = hour_data[i, :]
        features.extend([
            np.mean(time_step_data),
            np.std(time_step_data),
            np.max(time_step_data),
            np.min(time_step_data)
        ])
    
    # 确保当天时间段特征为12维
    if len(features) < 12:
        features.extend([0] * (12 - len(features)))
    elif len(features) > 12:
        features = features[:12]
    
    # 12维度的时间段当周统计数据（模拟，实际需要历史数据）
    # 这里使用当天数据的统计特征作为当周的近似
    weekly_features = []
    weekly_data = hour_data.flatten()
    for i in range(12):
        weekly_features.append(np.mean(weekly_data) if len(weekly_data) > 0 else 0)
    
    features.extend(weekly_features)
    
    return features

def process_hour_file(file_path, adj_matrix):
    """处理单个小时文件"""
    # 加载小时数据
    hour_data = pd.read_csv(file_path).values
    
    # 提取时间特征
    temporal_features = extract_temporal_features(hour_data)
    
    # 提取空间特征
    spatial_features = extract_spatial_features(adj_matrix, hour_data)
    
    # 提取时间周期特征
    time_period_features = extract_time_period_features(hour_data)
    
    # 合并特征
    all_features = temporal_features + spatial_features + time_period_features
    
    # 标准化
    normalized_features = normalize_features(all_features)
    
    # 投影到512维
    feature_512d = project_to_512d(normalized_features)
    
    # 提取统计特征
    statistical_features = extract_statistical_features(hour_data)
    
    # 合并512维时间空间特征和24维统计特征
    combined_features = list(feature_512d) + statistical_features
    
    return combined_features

def extract_features_for_dataset(data_dir, dataset_name):
    """为整个数据集提取特征"""
    print(f"处理数据集: {dataset_name}")
    
    # 加载邻接矩阵
    adj_matrix, _ = load_adj_matrix(data_dir, dataset_name)
    
    # 使用segments_new目录作为原始数据
    segments_dir = os.path.join(data_dir, dataset_name, "segments_new")
    
    # 收集所有小时文件
    hour_files = []
    for root, dirs, files in os.walk(segments_dir):
        for file_name in sorted(files):
            if file_name.endswith('.csv'):
                hour_files.append(os.path.join(root, file_name))
    
    print(f"找到 {len(hour_files)} 个小时文件")
    
    # 提取所有特征
    all_features = []
    sample_names = []
    
    for i, file_path in enumerate(hour_files):
        try:
            print(f"处理第 {i+1}/{len(hour_files)} 个文件: {os.path.basename(file_path)}")
            # 提取样本名称
            file_name = os.path.basename(file_path)
            sample_name = f"{dataset_name}_{file_name}@0"
            sample_names.append(sample_name)
            
            # 提取特征
            feature = process_hour_file(file_path, adj_matrix)
            all_features.append(feature)
            print(f"处理完成: {os.path.basename(file_path)}")
        except Exception as e:
            print(f"处理文件 {file_path} 时出错: {e}")
            # 使用零向量作为替代
            all_features.append([0] * 536)  # 512 + 24 = 536
            file_name = os.path.basename(file_path)
            sample_name = f"{dataset_name}_{file_name}@0"
            sample_names.append(sample_name)
    
    # 创建新的特征输出目录
    features_output_dir = os.path.join(data_dir, dataset_name, "features_combined")
    os.makedirs(features_output_dir, exist_ok=True)
    
    # 构建数据框
    columns = ['sample_name'] + [f'feature_{i}' for i in range(512)] + [f'stat_feature_{i}' for i in range(24)]
    df = pd.DataFrame(all_features, columns=columns[1:])
    df.insert(0, 'sample_name', sample_names)
    
    # 保存为单个CSV文件
    output_file = os.path.join(features_output_dir, f"{dataset_name}_features_combined.csv")
    df.to_csv(output_file, index=False)
    print(f"特征保存到: {output_file}")
    
    print(f"数据集 {dataset_name} 特征提取完成！")

if __name__ == "__main__":
    data_dir = "data/pems"
    datasets = ["PEMS03", "PEMS04", "PEMS07", "PEMS08"]
    
    for dataset in datasets:
        try:
            print(f"\n=== 开始处理数据集 {dataset} ===")
            extract_features_for_dataset(data_dir, dataset)
            print(f"=== 数据集 {dataset} 处理完成 ===")
        except Exception as e:
            print(f"处理数据集 {dataset} 时出错: {e}")
