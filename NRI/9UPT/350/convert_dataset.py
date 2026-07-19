import time
import numpy as np
import argparse
import os
from copy import deepcopy
from scipy import interpolate

parser = argparse.ArgumentParser('Preprocessing: Generate training/validation/testing features from pdb')
parser.add_argument('--MDfolder', type=str, default="data/pdb/",
                    help='folder of pdb MD')
parser.add_argument('--pdb-start', type=int, default=1,
                    help='select pdb file window from start')
parser.add_argument('--pdb-end', type=int, default=96,
                    help='select pdb file window to end')
parser.add_argument('--num-residues', type=int, default=447,
                    help='Number of residues of the MD pdb')
parser.add_argument('--feature-size', type=int, default=6,
                    help='The number of features used in study( position (X,Y,Z) + velocity (X,Y,Z) ).')
parser.add_argument('--train-interval', type=int, default=96,
                    help='intervals in trajectory in training')
parser.add_argument('--validate-interval', type=int, default=98,
                    help='intervals in trajectory in validate')
parser.add_argument('--test-interval', type=int, default=100,
                    help='intervals in trajectory in test')
args = parser.parse_args()


# ==========================================
# [极速缓存引擎] 一次性加载轨迹，告别重复 I/O
# ==========================================
def parse_pdb_trajectory(filename, num_residues, aa_start, aa_end):
    print(f"Loading trajectory from {filename} into memory. This happens ONLY ONCE...")
    models = []
    current_model = None
    
    with open(filename, 'r') as f:
        for line in f:
            if line.startswith("MODEL"):
                current_model = np.zeros((aa_end - aa_start + 1, 3))
            elif line.startswith("ATOM"):
                words = line.split()
                if len(words) >= 8 and words[2] == "CA":
                    res_seq = int(words[4])
                    if aa_start <= res_seq <= aa_end and current_model is not None:
                        idx = res_seq - aa_start
                        current_model[idx, 0] = float(words[5])
                        current_model[idx, 1] = float(words[6])
                        current_model[idx, 2] = float(words[7])
            elif line.startswith("ENDMDL"):
                if current_model is not None:
                    models.append(current_model)
                    current_model = None
                    
    print(f"Successfully loaded {len(models)} frames into memory.")
    return np.array(models)


# ==========================================
# [核心切片逻辑] 严格锁定 50 步时间窗口
# ==========================================
def generate_features_from_cache(coords, feature_size, num_residues, interval, window_choose, timestep_size=50):
    # 严格按照作者的设定，生成固定长度 (50, 6, num_residues) 的特征张量
    feature = np.zeros((timestep_size, feature_size, num_residues))
    total_models = coords.shape[0]
    
    # 循环严格执行 50 次，收集满 50 步就立刻停止，绝不越界
    for numStep in range(timestep_size):
        # 还原原版数学逻辑：位置特征对应 window_choose，速度特征对应 window_choose + 1
        modelNum_pos = numStep * interval + window_choose
        modelNum_vel = numStep * interval + window_choose + 1
        
        # 转换为 0-index 的数组索引
        idx_pos = modelNum_pos - 1
        idx_vel = modelNum_vel - 1
        
        if idx_pos < total_models and idx_vel < total_models:
            # 提取坐标 (X, Y, Z)
            feature[numStep, 0, :] = coords[idx_pos, :, 0]
            feature[numStep, 1, :] = coords[idx_pos, :, 1]
            feature[numStep, 2, :] = coords[idx_pos, :, 2]
            
            # 提取速度 (dX, dY, dZ)
            feature[numStep, 3, :] = coords[idx_vel, :, 0] - coords[idx_pos, :, 0]
            feature[numStep, 4, :] = coords[idx_vel, :, 1] - coords[idx_pos, :, 1]
            feature[numStep, 5, :] = coords[idx_vel, :, 2] - coords[idx_pos, :, 2]
        else:
            # 轨迹穷尽时安全退出，确保张量结构依然完美维持在 50
            break
            
    return feature


def convert_dataset_md_single(MDfolder, startIndex, experiment_size, timestep_size, feature_size, num_residues, interval, pdb_start, pdb_end, aa_start, aa_end):
    features = list()
    edges = list()

    for i in range(startIndex, experiment_size+1):
        filepath = os.path.join(MDfolder, f"ca_{i}.pdb")
        if not os.path.exists(filepath):
            print(f"Error: Trajectory file {filepath} not found.")
            continue
            
        print(f"Start processing PDB {i}...")
        coords = parse_pdb_trajectory(filepath, num_residues, aa_start, aa_end)
        
        for j in range(pdb_start, pdb_end+1):
            # 将硬编码的 timestep_size (50) 严格传入切片器
            feat = generate_features_from_cache(coords, feature_size, num_residues, interval, j, timestep_size)
            features.append(feat)
            edges.append(np.zeros((num_residues, num_residues)))
            
    print(f"*** Generated {len(features)} samples. ***")
    features = np.stack(features, axis=0)
    edges = np.stack(edges, axis=0)

    return features, edges


# ==========================================
# 兼容性保留区域
# ==========================================
def read_feature_file(filename, feature_size=1, gene_size=10, timestep_size=21):
    feature = np.zeros((timestep_size, feature_size, gene_size))
    time_count = -1
    with open(filename) as f:
        lines = f.readlines()
        for line in lines:
            line = line.strip()
            if(time_count >= 0 and time_count < timestep_size):
                words = line.split()
                data_count = 0
                for word in words:
                    feature[time_count, 0, data_count] = word
                    data_count += 1
            time_count += 1
    feature = timepoint_sim(feature, 4)
    return feature

def timepoint_sim(feature, fold):
    step = 1/fold
    timestep = feature.shape[0]
    genes = feature.shape[2]
    x = np.arange(timestep)
    xnew = np.arange(0, (timestep-1)+step, step)
    feature_out = np.zeros((xnew.shape[0], 1, genes))
    for gene in range(genes):
        y = feature[:, 0, gene]
        tck = interpolate.splrep(x, y, s=0)
        ynew = interpolate.splev(xnew, tck, der=0)
        feature_out[:, 0, gene] = ynew
    return feature_out


# ==========================================
# 执行逻辑主入口
# ==========================================
MDfolder = args.MDfolder
feature_size = args.feature_size
num_residues = args.num_residues
pdb_start = args.pdb_start
pdb_end = args.pdb_end
train_interval = args.train_interval
validate_interval = args.validate_interval
test_interval = args.test_interval

os.makedirs('data', exist_ok=True)

# 严格锁定 timestep_size=50，遵照原论文设定
print("---------- Generate Train ----------")
features, edges = convert_dataset_md_single(MDfolder, startIndex=1, experiment_size=3, timestep_size=50,
                                            feature_size=feature_size, num_residues=num_residues, interval=train_interval, pdb_start=pdb_start, pdb_end=pdb_end, aa_start=1, aa_end=num_residues)
np.save('data/features.npy', features)
np.save('data/edges.npy', edges)

print("---------- Generate Valid ----------")
features_valid, edges_valid = convert_dataset_md_single(MDfolder, startIndex=1, experiment_size=3, timestep_size=50,
                                                        feature_size=feature_size, num_residues=num_residues, interval=validate_interval, pdb_start=pdb_start, pdb_end=pdb_end, aa_start=1, aa_end=num_residues)
np.save('data/features_valid.npy', features_valid)
np.save('data/edges_valid.npy', edges_valid)

print("---------- Generate Test ----------")
features_test, edges_test = convert_dataset_md_single(MDfolder, startIndex=1, experiment_size=3, timestep_size=50,
                                                      feature_size=feature_size, num_residues=num_residues, interval=test_interval, pdb_start=pdb_start, pdb_end=pdb_end, aa_start=1, aa_end=num_residues)
np.save('data/features_test.npy', features_test)
np.save('data/edges_test.npy', edges_test)

print("All datasets successfully generated!")
