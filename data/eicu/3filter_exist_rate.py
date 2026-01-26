"""
特征存在率过滤脚本
根据特征存在率(>=5%)过滤eICU数据，实现降维
"""

import pickle
import numpy as np
from collections import defaultdict
from tqdm import tqdm
import os
import sys

# eICUData类定义（用于unpickle）
class eICUData:
    def __init__(self, icu_id, admission_id, patient_id, icu_duration, hospital_id,
                 mortality, readmission, age, gender, ethnicity):
        self.icu_id = icu_id
        self.admission_id = admission_id
        self.patient_id = patient_id
        self.icu_duration = icu_duration
        self.hospital_id = hospital_id
        self.mortality = mortality
        self.readmission = readmission
        self.age = age
        self.gender = gender
        self.ethnicity = ethnicity
        self.diagnosis = []
        self.treatment = []
        self.medication = []
        self.trajectory = []
        self.lab = []
        self.labvectors = None
        self.apacheapsvar = None


class CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == '__main__' and name == 'eICUData':
            return eICUData
        return super().find_class(module, name)


def load_pickle(filepath):
    """加载pickle文件"""
    with open(filepath, 'rb') as f:
        return CustomUnpickler(f).load()


def calculate_feature_existence(icu_stay_dict):
    """计算各模态特征存在率"""
    print("="*80)
    print("统计特征存在率...")
    print("="*80)
    
    total_samples = len(icu_stay_dict)
    
    # 统计labvectors特征存在率
    print("\n统计labvectors模态...")
    labvectors_feature_count = None
    labvectors_existence = None
    
    for icu_id, icu_stay in tqdm(icu_stay_dict.items(), desc="labvectors"):
        if icu_stay.labvectors is not None:
            if labvectors_feature_count is None:
                labvectors_feature_count = np.zeros(icu_stay.labvectors.shape[1])
            # 统计每个特征在任意时间步有值的样本数
            labvectors_existence = (icu_stay.labvectors != 0).any(axis=0).astype(float)
            labvectors_feature_count += labvectors_existence
    
    labvectors_rates = labvectors_feature_count / total_samples if labvectors_feature_count is not None else np.array([])
    
    # 构建diagnosis, treatment, medication的vocabulary并统计存在率
    print("\n构建vocabularies并统计存在率...")
    diagnosis_vocab = {}
    treatment_vocab = {}
    medication_vocab = {}
    
    diagnosis_count = defaultdict(int)
    treatment_count = defaultdict(int)
    medication_count = defaultdict(int)
    
    for icu_id, icu_stay in tqdm(icu_stay_dict.items(), desc="vocabularies"):
        if icu_stay.trajectory:
            types, codes = icu_stay.trajectory
            
            # 记录每个样本中出现的唯一codes
            sample_diagnosis = set()
            sample_treatment = set()
            sample_medication = set()
            
            for t, c in zip(types, codes):
                if t == 'diagnosis':
                    if c not in diagnosis_vocab:
                        diagnosis_vocab[c] = len(diagnosis_vocab)  # multi-hot编码，从0开始
                    sample_diagnosis.add(c)
                elif t == 'treatment':
                    if c not in treatment_vocab:
                        treatment_vocab[c] = len(treatment_vocab)  # 从0开始
                    sample_treatment.add(c)
                elif t == 'medication':
                    if c not in medication_vocab:
                        medication_vocab[c] = len(medication_vocab)  # 从0开始
                    sample_medication.add(c)
            
            # 增加该样本的计数
            for code in sample_diagnosis:
                diagnosis_count[code] += 1
            for code in sample_treatment:
                treatment_count[code] += 1
            for code in sample_medication:
                medication_count[code] += 1
    
    # 计算存在率（multi-hot编码，vocabulary不包含PAD）
    diagnosis_rates = {code: diagnosis_count[code] / total_samples for code in diagnosis_vocab}
    treatment_rates = {code: treatment_count[code] / total_samples for code in treatment_vocab}
    medication_rates = {code: medication_count[code] / total_samples for code in medication_vocab}
    
    return {
        'labvectors': labvectors_rates,
        'diagnosis_vocab': diagnosis_vocab,
        'treatment_vocab': treatment_vocab,
        'medication_vocab': medication_vocab,
        'diagnosis_rates': diagnosis_rates,
        'treatment_rates': treatment_rates,
        'medication_rates': medication_rates,
    }


def filter_features(existence_stats, threshold=0.01):
    """过滤存在率低于阈值的特征"""
    print(f"\n{'='*80}")
    print(f"过滤存在率低于 {threshold*100}% 的特征")
    print(f"{'='*80}")
    
    filtered_features = {}
    
    # Labvectors: 保留存在率 >= threshold 的特征索引
    labvectors_rates = existence_stats['labvectors']
    labvectors_keep_indices = np.where(labvectors_rates >= threshold)[0]
    filtered_features['labvectors_keep_indices'] = labvectors_keep_indices
    filtered_features['labvectors_original_to_new'] = {old_idx: new_idx for new_idx, old_idx in enumerate(labvectors_keep_indices)}
    
    print(f"\nLabvectors:")
    print(f"  原始特征数: {len(labvectors_rates)}")
    print(f"  保留特征数: {len(labvectors_keep_indices)} ({len(labvectors_keep_indices)/len(labvectors_rates)*100:.1f}%)")
    
    # Diagnosis: 过滤vocabulary (multi-hot编码，不需要PAD)
    diagnosis_rates = existence_stats['diagnosis_rates']
    diagnosis_vocab = existence_stats['diagnosis_vocab']
    diagnosis_keep_codes = [code for code, rate in diagnosis_rates.items() if rate >= threshold]
    diagnosis_filtered_vocab = {}
    for new_idx, code in enumerate(sorted(diagnosis_keep_codes), start=0):  # 从0开始
        diagnosis_filtered_vocab[code] = new_idx
    filtered_features['diagnosis_vocab'] = diagnosis_filtered_vocab
    filtered_features['diagnosis_original_vocab'] = diagnosis_vocab
    
    print(f"\nDiagnosis:")
    print(f"  原始codes数: {len(diagnosis_vocab)}")
    print(f"  保留codes数: {len(diagnosis_filtered_vocab)} ({len(diagnosis_filtered_vocab)/len(diagnosis_vocab)*100:.1f}%)")
    
    # Treatment (multi-hot编码，不需要PAD)
    treatment_rates = existence_stats['treatment_rates']
    treatment_vocab = existence_stats['treatment_vocab']
    treatment_keep_codes = [code for code, rate in treatment_rates.items() if rate >= threshold]
    treatment_filtered_vocab = {}
    for new_idx, code in enumerate(sorted(treatment_keep_codes), start=0):  # 从0开始
        treatment_filtered_vocab[code] = new_idx
    filtered_features['treatment_vocab'] = treatment_filtered_vocab
    filtered_features['treatment_original_vocab'] = treatment_vocab
    
    print(f"\nTreatment:")
    print(f"  原始codes数: {len(treatment_vocab)}")
    print(f"  保留codes数: {len(treatment_filtered_vocab)} ({len(treatment_filtered_vocab)/len(treatment_vocab)*100:.1f}%)")
    
    # Medication (multi-hot编码，不需要PAD)
    medication_rates = existence_stats['medication_rates']
    medication_vocab = existence_stats['medication_vocab']
    medication_keep_codes = [code for code, rate in medication_rates.items() if rate >= threshold]
    medication_filtered_vocab = {}
    for new_idx, code in enumerate(sorted(medication_keep_codes), start=0):  # 从0开始
        medication_filtered_vocab[code] = new_idx
    filtered_features['medication_vocab'] = medication_filtered_vocab
    filtered_features['medication_original_vocab'] = medication_vocab
    
    print(f"\nMedication:")
    print(f"  原始codes数: {len(medication_vocab)}")
    print(f"  保留codes数: {len(medication_filtered_vocab)} ({len(medication_filtered_vocab)/len(medication_vocab)*100:.1f}%)")
    
    return filtered_features


def apply_filtering(icu_stay_dict, filtered_features):
    """应用特征过滤到数据"""
    print(f"\n{'='*80}")
    print("应用特征过滤到所有样本...")
    print(f"{'='*80}")
    
    labvectors_keep_indices = filtered_features['labvectors_keep_indices']
    diagnosis_vocab = filtered_features['diagnosis_vocab']
    treatment_vocab = filtered_features['treatment_vocab']
    medication_vocab = filtered_features['medication_vocab']
    
    filtered_dict = {}
    
    for icu_id, icu_stay in tqdm(icu_stay_dict.items(), desc="过滤数据"):
        # 创建新的eICUData对象
        filtered_stay = eICUData(
            icu_stay.icu_id, icu_stay.admission_id, icu_stay.patient_id,
            icu_stay.icu_duration, icu_stay.hospital_id,
            icu_stay.mortality, icu_stay.readmission,
            icu_stay.age, icu_stay.gender, icu_stay.ethnicity
        )
        
        # 过滤labvectors
        if icu_stay.labvectors is not None:
            filtered_stay.labvectors = icu_stay.labvectors[:, labvectors_keep_indices]
        else:
            filtered_stay.labvectors = None
        
        # apacheapsvar不过滤（特征数少，且都有意义）
        filtered_stay.apacheapsvar = icu_stay.apacheapsvar
        
        # 过滤diagnosis
        filtered_diagnosis = []
        if icu_stay.diagnosis:
            for timestamp, offset, code in icu_stay.diagnosis:
                if code in diagnosis_vocab:
                    filtered_diagnosis.append((timestamp, offset, code))
        filtered_stay.diagnosis = filtered_diagnosis
        
        # 过滤treatment
        filtered_treatment = []
        if icu_stay.treatment:
            for timestamp, offset, code in icu_stay.treatment:
                if code in treatment_vocab:
                    filtered_treatment.append((timestamp, offset, code))
        filtered_stay.treatment = filtered_treatment
        
        # 过滤medication
        filtered_medication = []
        if icu_stay.medication:
            for timestamp, offset, code in icu_stay.medication:
                if code in medication_vocab:
                    filtered_medication.append((timestamp, offset, code))
        filtered_stay.medication = filtered_medication
        
        # 保留原始的lab和trajectory用于重建
        filtered_stay.lab = icu_stay.lab
        filtered_stay.trajectory = icu_stay.trajectory
        
        filtered_dict[icu_id] = filtered_stay
    
    return filtered_dict


def main(threshold=0.05, output_suffix="5percent"):
    """
    主函数
    
    参数:
        threshold (float): 特征存在率阈值
        output_suffix (str): 输出目录后缀
    """
    print("="*80)
    print("eICU数据特征过滤脚本")
    print(f"目标：保留存在率 >= {threshold*100}% 的特征，实现降维")
    print("="*80)
    
    # 数据路径
    base_dir = "/data/zch/mimic_iv_exp/1project/data/eicu/processed_data"
    input_dir = os.path.join(base_dir, "eicu")
    output_dir = os.path.join(base_dir, f"eicu_{output_suffix}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    input_file = os.path.join(input_dir, "icu_stay_dict.pkl")
    output_file = os.path.join(output_dir, "icu_stay_dict_filtered.pkl")
    features_file = os.path.join(output_dir, "filtered_features_info.pkl")
    
    # 1. 加载原始数据
    print(f"\n加载原始数据: {input_file}")
    icu_stay_dict = load_pickle(input_file)
    print(f"✓ 加载完成，总样本数: {len(icu_stay_dict)}")
    
    # 2. 计算特征存在率
    existence_stats = calculate_feature_existence(icu_stay_dict)
    
    # 3. 过滤特征
    filtered_features = filter_features(existence_stats, threshold=threshold)
    
    # 4. 应用过滤
    filtered_dict = apply_filtering(icu_stay_dict, filtered_features)
    
    # 5. 保存过滤后的数据
    print(f"\n{'='*80}")
    print("保存过滤后的数据...")
    print(f"{'='*80}")
    
    print(f"保存数据到: {output_file}")
    with open(output_file, 'wb') as f:
        pickle.dump(filtered_dict, f)
    print("✓ 数据保存完成")
    
    print(f"\n保存特征信息到: {features_file}")
    with open(features_file, 'wb') as f:
        pickle.dump(filtered_features, f)
    print("✓ 特征信息保存完成")
    
    # 复制其他必要文件到新目录
    print(f"\n复制其他必要文件到输出目录...")
    import shutil
    necessary_files = ['lab_feature_names.pkl', 'scalers.pkl', 'split_indices.pkl']
    for filename in necessary_files:
        src = os.path.join(input_dir, filename)
        dst = os.path.join(output_dir, filename)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"  ✓ 复制 {filename}")
        else:
            print(f"  ⚠ {filename} 不存在，跳过")
    
    # 6. 验证并输出统计
    print(f"\n{'='*80}")
    print("过滤结果验证")
    print(f"{'='*80}")
    
    # 随机抽取一个样本查看
    sample_id = list(filtered_dict.keys())[0]
    sample = filtered_dict[sample_id]
    
    print(f"\n示例样本 (icu_id={sample_id}):")
    if sample.labvectors is not None:
        print(f"  Labvectors形状: {sample.labvectors.shape} (原始: 158 -> 过滤后: {sample.labvectors.shape[1]})")
    if sample.apacheapsvar is not None:
        print(f"  Apacheapsvar形状: {sample.apacheapsvar.shape} (未过滤)")
    print(f"  Diagnosis数量: {len(sample.diagnosis)} (过滤前: {len(icu_stay_dict[sample_id].diagnosis)})")
    print(f"  Treatment数量: {len(sample.treatment)} (过滤前: {len(icu_stay_dict[sample_id].treatment)})")
    print(f"  Medication数量: {len(sample.medication)} (过滤前: {len(icu_stay_dict[sample_id].medication)})")
    
    print(f"\n{'='*80}")
    print("总结")
    print(f"{'='*80}")
    print(f"✓ 过滤完成！")
    print(f"✓ 数据已保存到: {output_dir}")
    print(f"  - icu_stay_dict_filtered.pkl")
    print(f"  - filtered_features_info.pkl")
    print(f"\n下一步：在 MultimodalEICUDataset_label.py 中指定 data_dir 为: {output_dir}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    # 生成两个版本：1%和5%阈值
    import argparse
    
    parser = argparse.ArgumentParser(description='过滤eICU数据特征')
    parser.add_argument('--threshold', type=float, default=None, 
                        help='特征存在率阈值 (0.01=1%%, 0.05=5%%)')
    parser.add_argument('--suffix', type=str, default=None,
                        help='输出目录后缀')
    parser.add_argument('--all', action='store_true',
                        help='生成所有版本（1%%和5%%）')
    
    args = parser.parse_args()
    
    if args.all:
        # 生成两个版本
        print("\n" + "🔥"*40)
        print("生成两个版本：1%阈值 和 5%阈值")
        print("🔥"*40 + "\n")
        
        print("\n" + "="*80)
        print("【版本1】1%阈值")
        print("="*80)
        main(threshold=0.01, output_suffix="1percent")
        
        print("\n\n" + "="*80)
        print("【版本2】5%阈值")
        print("="*80)
        main(threshold=0.05, output_suffix="5percent")
        
        print("\n" + "🎉"*40)
        print("所有版本生成完成！")
        print("🎉"*40)
    elif args.threshold is not None:
        # 使用指定的阈值
        suffix = args.suffix if args.suffix else f"{int(args.threshold*100)}percent"
        main(threshold=args.threshold, output_suffix=suffix)
    else:
        # 默认生成5%版本
        main(threshold=0.05, output_suffix="5percent")
