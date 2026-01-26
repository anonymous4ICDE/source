import os
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from collections import defaultdict
import logging
import sys

# 获取logger实例
logger = logging.getLogger()

# eICUData类定义（用于unpickle，必须匹配预处理脚本中的结构）
class eICUData:
    def __init__(
            self,
            icu_id,
            admission_id,
            patient_id,
            icu_duration,
            hospital_id,
            mortality,
            readmission,
            age,
            gender,
            ethnicity,
    ):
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

        # 原始数据（用于兼容旧代码，实际不再使用）
        self.diagnosis = []
        self.treatment = []
        self.medication = []
        self.trajectory = []
        self.lab = []
        
        # ========== Demographic 模态 (静态) ==========
        self.demographic_data = None         # numpy array, shape: (3,) [age, gender, ethnicity]
        self.demographic_mask = None         # numpy array, shape: (3,)
        self.demographic_feature_names = None  # list of str
        
        # ========== Diagnosis 模态 (时序) ==========
        self.diagnosis_data = None           # numpy array, shape: (time_steps, num_codes), multi-hot
        self.diagnosis_mask = None           # numpy array, shape: (time_steps, num_codes)
        self.diagnosis_feature_names = None  # list of str
        self.diagnosis_length = None         # int, 实际时间步数
        self.diagnosis_delta_time = None     # numpy array, shape: (time_steps,), 单位：小时
        
        # ========== Treatment 模态 (时序) ==========
        self.treatment_data = None           # numpy array, shape: (time_steps, num_codes), multi-hot
        self.treatment_mask = None           # numpy array, shape: (time_steps, num_codes)
        self.treatment_feature_names = None  # list of str
        self.treatment_length = None         # int
        self.treatment_delta_time = None     # numpy array, shape: (time_steps,), 单位：小时
        
        # ========== Medication 模态 (时序) ==========
        self.medication_data = None          # numpy array, shape: (time_steps, num_codes), multi-hot
        self.medication_mask = None          # numpy array, shape: (time_steps, num_codes)
        self.medication_feature_names = None # list of str
        self.medication_length = None        # int
        self.medication_delta_time = None    # numpy array, shape: (time_steps,), 单位：小时
        
        # ========== Lab 模态 (时序) ==========
        self.labvectors_data = None          # numpy array, shape: (time_steps, num_lab_items)
        self.labvectors_mask = None          # numpy array, shape: (time_steps, num_lab_items)
        self.labvectors_feature_names = None # list of str
        self.labvectors_length = None        # int
        self.labvectors_delta_time = None    # numpy array, shape: (time_steps,), 单位：小时
        
        # ========== Apacheapsvar 模态 (静态) ==========
        self.apacheapsvar = None             # 原始apache数据（兼容旧代码）
        self.apacheapsvar_data = None        # numpy array, shape: (num_features,)
        self.apacheapsvar_mask = None        # numpy array, shape: (num_features,)
        self.apacheapsvar_feature_names = None  # list of str

class MultimodalEICUDataset_label(Dataset):
    # 类级别缓存：所有实例共享同一个数据字典，避免重复加载
    _shared_icu_stay_dict = None
    _shared_data_dir = None
    
    def __init__(self, data_dir, split='train', normalize=False, use_mask=True,
                 data_amount_percentage=1.0, data_feature_missing_percentage=0.0,
                 data_modality_missing_percentage=0.0, seed=42):
        """
        多模态eICU数据集加载器（适配新的预处理数据格式）
        
        参数:
            data_dir (str): 数据目录路径
            split (str): 数据集分割，可选 'train', 'val', 'test', 'no_label', 'all'
            normalize (bool): 是否对数据进行归一化（注意：数据已在预处理时归一化，此参数主要用于兼容）
            use_mask (bool): 是否包含数据缺失掩码
            data_amount_percentage (float): 数据量使用比例，1.0表示使用全部数据
            data_feature_missing_percentage (float): 特征缺失比例
            data_modality_missing_percentage (float): 模态缺失比例
            seed (int): 随机种子（统一使用run.seed）
        """
        self.data_dir = data_dir
        self.split = split
        self.normalize = normalize
        self.use_mask = use_mask
        
        # 模拟实验参数
        self.data_amount_percentage = data_amount_percentage
        self.data_feature_missing_percentage = data_feature_missing_percentage
        self.data_modality_missing_percentage = data_modality_missing_percentage
        self.seed = seed
        
        # 验证参数有效性
        if not (0.0 < data_amount_percentage <= 1.0):
            raise ValueError(f"data_amount_percentage必须在(0, 1]范围内，当前值: {data_amount_percentage}")
        if not (0.0 <= data_feature_missing_percentage < 1.0):
            raise ValueError(f"data_feature_missing_percentage必须在[0, 1)范围内，当前值: {data_feature_missing_percentage}")
        if not (0.0 <= data_modality_missing_percentage < 1.0):
            raise ValueError(f"data_modality_missing_percentage必须在[0, 1)范围内，当前值: {data_modality_missing_percentage}")
        
        # 记录模拟参数
        if data_amount_percentage < 1.0 or data_feature_missing_percentage > 0.0 or data_modality_missing_percentage > 0.0:
            logger.info(f"启用数据模拟实验:")
            logger.info(f"  - 数据量比例: {data_amount_percentage} (仅影响训练集)")
            logger.info(f"  - 特征缺失比例: {data_feature_missing_percentage}")
            logger.info(f"  - 模态缺失比例: {data_modality_missing_percentage}")
            logger.info(f"  - 随机种子: {seed}")
        
        # 初始化模态列表
        self.modality_names = ['demographic', 'labvectors', 'apacheapsvar', 'diagnosis', 'treatment', 'medication']
        
        # 使用共享数据字典（避免train/val/test各加载一次，节省2/3内存）
        if MultimodalEICUDataset_label._shared_icu_stay_dict is None or \
           MultimodalEICUDataset_label._shared_data_dir != data_dir:
            logger.info(f"首次加载预处理数据到共享缓存...")
            MultimodalEICUDataset_label._shared_icu_stay_dict = self._load_pickle('icu_stay_dict.pkl')
            MultimodalEICUDataset_label._shared_data_dir = data_dir
            logger.info(f"数据已缓存，后续数据集将复用此缓存")
        else:
            logger.info(f"复用已缓存的预处理数据（节省内存）")
        
        self.icu_stay_dict = MultimodalEICUDataset_label._shared_icu_stay_dict
        
        # 获取所有icu_ids
        all_icu_ids = list(self.icu_stay_dict.keys())
        
        # 检查是否存在已保存的数据集划分
        split_indices_file = os.path.join(data_dir, 'split_indices.pkl')
        
        if os.path.exists(split_indices_file): # change here###
        # if False: #
            # 加载已保存的划分
            split_indices = self._load_pickle('split_indices.pkl')
            if split == 'no_label':
                self.icu_ids = [all_icu_ids[i] for i in split_indices['no_label']]
            elif split == 'train':
                self.icu_ids = [all_icu_ids[i] for i in split_indices['train']]
            elif split == 'val':
                self.icu_ids = [all_icu_ids[i] for i in split_indices['val']]
            elif split == 'test':
                self.icu_ids = [all_icu_ids[i] for i in split_indices['test']]
            elif split == 'all':
                self.icu_ids = all_icu_ids
            else:
                raise ValueError(f"Unknown split: {split}")
        else:
            # 创建新的划分
            patient_to_icus = defaultdict(list)
            for icu_id in all_icu_ids:
                patient_id = self.icu_stay_dict[icu_id].patient_id
                patient_to_icus[patient_id].append(icu_id)
            
            unique_patient_ids = list(patient_to_icus.keys())
            
            # 获取每个患者的标签用于分层抽样
            # 如果一个患者有多个ICU stays，取最"严重"的标签（有死亡就标记为死亡）
            patient_labels = []
            for patient_id in unique_patient_ids:
                icu_ids_for_patient = patient_to_icus[patient_id]
                # 聚合该患者所有ICU stays的标签
                mortality = max(self.icu_stay_dict[icu_id].mortality for icu_id in icu_ids_for_patient)
                readmission = max(self.icu_stay_dict[icu_id].readmission for icu_id in icu_ids_for_patient)
                # 创建联合标签用于分层（考虑两个标签的组合）
                combined_label = int(mortality)* 2 + int(readmission)   # 0, 1, 2, 3 四类
                patient_labels.append(combined_label)
            
            patient_labels = np.array(patient_labels)
            unique_patient_ids = np.array(unique_patient_ids)
            
            # 使用分层抽样划分数据
            # 第一步：划分出50% no_label 和 50% labeled（分层）
         
            no_label_patients, labeled_patients, _, labeled_labels = train_test_split(
                unique_patient_ids, patient_labels,
                test_size=0.5,  # 50% 用于有标签集
                stratify=patient_labels,
                random_state=self.seed
            )
 
            
            # 第二步：将labeled部分按0.7:0.15:0.15分层划分为train/val/test
            # 先划分出train(70%)和剩余(30%)
            
            train_patients, temp_patients, train_labels, temp_labels = train_test_split(
                labeled_patients, labeled_labels,
                test_size=0.3,  # 30% 用于 val+test
                stratify=labeled_labels,
                random_state=self.seed
            )
            # 再将剩余的30%划分为val(50%)和test(50%)，即各占总labeled的15%
            # val_patients, test_patients, _, _ = train_test_split(
            test_patients, val_patients, _, _ = train_test_split(
                temp_patients, temp_labels,
                test_size=0.5,  # 50% of 30% = 15%
                stratify=temp_labels,
                random_state=self.seed
            )
           
            
            no_label_icu_ids = [icu_id for patient_id in no_label_patients for icu_id in patient_to_icus[patient_id]]
            train_icu_ids = [icu_id for patient_id in train_patients for icu_id in patient_to_icus[patient_id]]
            val_icu_ids = [icu_id for patient_id in val_patients for icu_id in patient_to_icus[patient_id]]
            test_icu_ids = [icu_id for patient_id in test_patients for icu_id in patient_to_icus[patient_id]]
            
            if split == 'no_label':
                self.icu_ids = no_label_icu_ids
            elif split == 'train':
                self.icu_ids = train_icu_ids
            elif split == 'val':
                self.icu_ids = val_icu_ids
            elif split == 'test':
                self.icu_ids = test_icu_ids
            elif split == 'all':
                self.icu_ids = all_icu_ids
            else:
                raise ValueError(f"Unknown split: {split}")
            
            # 保存划分索引
            no_label_indices = [all_icu_ids.index(icu_id) for icu_id in no_label_icu_ids]
            train_indices = [all_icu_ids.index(icu_id) for icu_id in train_icu_ids]
            val_indices = [all_icu_ids.index(icu_id) for icu_id in val_icu_ids]
            test_indices = [all_icu_ids.index(icu_id) for icu_id in test_icu_ids]
            
            split_indices = {
                'no_label': no_label_indices,
                'train': train_indices,
                'val': val_indices,
                'test': test_indices
            }
            
            with open(split_indices_file, 'wb') as f:
                pickle.dump(split_indices, f)
            
            logger.info(f"\n数据集划分统计:")
            logger.info(f"  - 总样本数: {len(all_icu_ids)}")
            logger.info(f"  - No Label集: {len(no_label_icu_ids)} ({len(no_label_icu_ids)/len(all_icu_ids)*100:.1f}%)")
            logger.info(f"  - 训练集: {len(train_icu_ids)} ({len(train_icu_ids)/len(all_icu_ids)*100:.1f}%)")
            logger.info(f"  - 验证集: {len(val_icu_ids)} ({len(val_icu_ids)/len(all_icu_ids)*100:.1f}%)")
            logger.info(f"  - 测试集: {len(test_icu_ids)} ({len(test_icu_ids)/len(all_icu_ids)*100:.1f}%)")
            
            # 打印各划分集的标签分布，验证分层效果
            def calc_label_dist(icu_ids_list):
                if len(icu_ids_list) == 0:
                    return 0.0, 0.0
                mort = sum(self.icu_stay_dict[icu_id].mortality for icu_id in icu_ids_list) / len(icu_ids_list)
                readm = sum(self.icu_stay_dict[icu_id].readmission for icu_id in icu_ids_list) / len(icu_ids_list)
                return mort, readm
            
            logger.info(f"\n分层抽样后的标签分布验证:")
            logger.info(f"  {'集合':<12} {'Mortality率':<15} {'Readmission率':<15}")
            logger.info(f"  {'-'*42}")
            
            all_mort, all_readm = calc_label_dist(all_icu_ids)
            logger.info(f"  {'全部数据':<12} {all_mort*100:>10.2f}%    {all_readm*100:>10.2f}%")
            
            nolabel_mort, nolabel_readm = calc_label_dist(no_label_icu_ids)
            logger.info(f"  {'No Label':<12} {nolabel_mort*100:>10.2f}%    {nolabel_readm*100:>10.2f}%")
            
            train_mort, train_readm = calc_label_dist(train_icu_ids)
            logger.info(f"  {'Train':<12} {train_mort*100:>10.2f}%    {train_readm*100:>10.2f}%")
            
            val_mort, val_readm = calc_label_dist(val_icu_ids)
            logger.info(f"  {'Val':<12} {val_mort*100:>10.2f}%    {val_readm*100:>10.2f}%")
            
            test_mort, test_readm = calc_label_dist(test_icu_ids)
            logger.info(f"  {'Test':<12} {test_mort*100:>10.2f}%    {test_readm*100:>10.2f}%")
        
        # 应用数据量缩减（仅对训练集）
        if self.data_amount_percentage < 1.0 and self.split == 'train':
            self._apply_data_amount_reduction()
        
        self._print_max_sequence_lengths()
        
        logger.info(f"\n数据集加载完成: {split} - {len(self.icu_ids)} 样本")
    
    def _load_pickle(self, filename):
        """加载pickle文件，处理类路径映射"""
        filepath = os.path.join(self.data_dir, filename)
        
        class CustomUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == '__main__' and name == 'eICUData':
                    return eICUData
                return super().find_class(module, name)
        
        with open(filepath, 'rb') as f:
            return CustomUnpickler(f).load()
    
    def _apply_data_amount_reduction(self):
        """应用数据量缩减"""
        original_count = len(self.icu_ids)
        target_count = int(original_count * self.data_amount_percentage)
        
        if target_count == 0:
            raise ValueError(f"数据量缩减后样本数为0")
        
        rng = np.random.RandomState(self.seed)
        selected_indices = rng.choice(original_count, size=target_count, replace=False)
        selected_indices = sorted(selected_indices)
        
        self.icu_ids = [self.icu_ids[i] for i in selected_indices]
        
        logger.info(f"训练集数据量缩减: {original_count} -> {len(self.icu_ids)} (比例: {self.data_amount_percentage})")
    
    def _simulate_feature_missing(self, data, mask, modality_name, icu_id):
        """模拟特征缺失"""
        if self.data_feature_missing_percentage == 0.0:
            return data, mask
        
        feature_seed = hash(f"{icu_id}_{modality_name}_feature_{self.seed}") % (2**32)
        rng = np.random.RandomState(feature_seed)
        
        sim_data = data.clone() if isinstance(data, torch.Tensor) else data.copy()
        sim_mask = mask.clone() if isinstance(mask, torch.Tensor) else mask.copy()
        
        # 时序数据 (time_steps, features)
        if sim_data.ndim == 2:
            time_steps, num_features = sim_data.shape
            missing_features = rng.random(num_features) < self.data_feature_missing_percentage
            
            for feat_idx in range(num_features):
                if missing_features[feat_idx]:
                    sim_data[:, feat_idx] = 0.0
                    if self.use_mask:
                        sim_mask[:, feat_idx] = 0.0
        
        # 静态数据 (features,)
        elif sim_data.ndim == 1:
            num_features = sim_data.shape[0]
            missing_features = rng.random(num_features) < self.data_feature_missing_percentage
            
            for feat_idx in range(num_features):
                if missing_features[feat_idx]:
                    sim_data[feat_idx] = 0.0
                    if self.use_mask:
                        sim_mask[feat_idx] = 0.0
        
        return sim_data, sim_mask
    
    def _simulate_modality_missing(self, icu_id):
        """为指定样本确定哪些模态应该被设为缺失"""
        if self.data_modality_missing_percentage == 0.0:
            return {}
        
        modality_seed = hash(f"{icu_id}_modality_{self.seed}") % (2**32)
        rng = np.random.RandomState(modality_seed)
        
        missing_modalities = {}
        for modality_name in self.modality_names:
            missing_modalities[modality_name] = rng.random() < self.data_modality_missing_percentage
        
        return missing_modalities
    
    def _get_item_helper(self, icu_id):
        """获取单个病例的所有模态数据"""
        result = {}
        
        icu_stay = self.icu_stay_dict[icu_id]
        result['icu_id'] = icu_id
        result['patient_id'] = icu_stay.patient_id
        
        # 标签
        result['label_mortality'] = torch.tensor(float(icu_stay.mortality), dtype=torch.float32)
        result['label_readmission'] = torch.tensor(float(icu_stay.readmission), dtype=torch.float32)
        
        # 确定哪些模态应该被设为完全缺失
        missing_modalities = self._simulate_modality_missing(icu_id)
        
        # ========== Demographic 模态（静态）==========
        if icu_stay.demographic_data is not None and not missing_modalities.get('demographic', False):
            demo_data = torch.tensor(icu_stay.demographic_data, dtype=torch.float32)
            demo_mask = torch.tensor(icu_stay.demographic_mask, dtype=torch.float32)
            
            # 应用特征缺失模拟
            if self.data_feature_missing_percentage > 0.0:
                demo_data, demo_mask = self._simulate_feature_missing(demo_data, demo_mask, 'demographic', icu_id)
            
            result['demographic_data'] = demo_data
            if self.use_mask:
                result['demographic_mask'] = demo_mask
            result['demographic_feature_names'] = icu_stay.demographic_feature_names
        else:
            result['demographic_data'] = torch.zeros(3, dtype=torch.float32)
            if self.use_mask:
                result['demographic_mask'] = torch.zeros(3, dtype=torch.float32)
            result['demographic_feature_names'] = ['age', 'Unknown', 'Unknown']
        
        # ========== Diagnosis 模态（时序，multi-hot）==========
        if icu_stay.diagnosis_data is not None and icu_stay.diagnosis_length > 0 and not missing_modalities.get('diagnosis', False):
            diag_data = torch.tensor(icu_stay.diagnosis_data, dtype=torch.float32)
            diag_mask = torch.tensor(icu_stay.diagnosis_mask, dtype=torch.float32)
            diag_delta_time = torch.tensor(icu_stay.diagnosis_delta_time, dtype=torch.float32)
            
            # 应用特征缺失模拟
            if self.data_feature_missing_percentage > 0.0:
                diag_data, diag_mask = self._simulate_feature_missing(diag_data, diag_mask, 'diagnosis', icu_id)
            
            result['diagnosis_data'] = diag_data
            result['diagnosis_delta_time'] = diag_delta_time
            if self.use_mask:
                result['diagnosis_mask'] = diag_mask
            result['diagnosis_feature_names'] = icu_stay.diagnosis_feature_names
        else:
            # 空占位符：从任一有效样本获取vocab_size
            sample_stay = next((s for s in self.icu_stay_dict.values() if s.diagnosis_feature_names is not None), None)
            vocab_size = len(sample_stay.diagnosis_feature_names) if sample_stay else 1
            
            result['diagnosis_data'] = torch.zeros((1, vocab_size), dtype=torch.float32)
            result['diagnosis_delta_time'] = torch.zeros(1, dtype=torch.float32)
            if self.use_mask:
                result['diagnosis_mask'] = torch.zeros((1, vocab_size), dtype=torch.float32)
            result['diagnosis_feature_names'] = sample_stay.diagnosis_feature_names if sample_stay else []
        
        # ========== Treatment 模态（时序，multi-hot）==========
        if icu_stay.treatment_data is not None and icu_stay.treatment_length > 0 and not missing_modalities.get('treatment', False):
            treat_data = torch.tensor(icu_stay.treatment_data, dtype=torch.float32)
            treat_mask = torch.tensor(icu_stay.treatment_mask, dtype=torch.float32)
            treat_delta_time = torch.tensor(icu_stay.treatment_delta_time, dtype=torch.float32)
            
            if self.data_feature_missing_percentage > 0.0:
                treat_data, treat_mask = self._simulate_feature_missing(treat_data, treat_mask, 'treatment', icu_id)
            
            result['treatment_data'] = treat_data
            result['treatment_delta_time'] = treat_delta_time
            if self.use_mask:
                result['treatment_mask'] = treat_mask
            result['treatment_feature_names'] = icu_stay.treatment_feature_names
        else:
            sample_stay = next((s for s in self.icu_stay_dict.values() if s.treatment_feature_names is not None), None)
            vocab_size = len(sample_stay.treatment_feature_names) if sample_stay else 1
            
            result['treatment_data'] = torch.zeros((1, vocab_size), dtype=torch.float32)
            result['treatment_delta_time'] = torch.zeros(1, dtype=torch.float32)
            if self.use_mask:
                result['treatment_mask'] = torch.zeros((1, vocab_size), dtype=torch.float32)
            result['treatment_feature_names'] = sample_stay.treatment_feature_names if sample_stay else []
        
        # ========== Medication 模态（时序，multi-hot）==========
        if icu_stay.medication_data is not None and icu_stay.medication_length > 0 and not missing_modalities.get('medication', False):
            med_data = torch.tensor(icu_stay.medication_data, dtype=torch.float32)
            med_mask = torch.tensor(icu_stay.medication_mask, dtype=torch.float32)
            med_delta_time = torch.tensor(icu_stay.medication_delta_time, dtype=torch.float32)
            
            if self.data_feature_missing_percentage > 0.0:
                med_data, med_mask = self._simulate_feature_missing(med_data, med_mask, 'medication', icu_id)
            
            result['medication_data'] = med_data
            result['medication_delta_time'] = med_delta_time
            if self.use_mask:
                result['medication_mask'] = med_mask
            result['medication_feature_names'] = icu_stay.medication_feature_names
        else:
            sample_stay = next((s for s in self.icu_stay_dict.values() if s.medication_feature_names is not None), None)
            vocab_size = len(sample_stay.medication_feature_names) if sample_stay else 1
            
            result['medication_data'] = torch.zeros((1, vocab_size), dtype=torch.float32)
            result['medication_delta_time'] = torch.zeros(1, dtype=torch.float32)
            if self.use_mask:
                result['medication_mask'] = torch.zeros((1, vocab_size), dtype=torch.float32)
            result['medication_feature_names'] = sample_stay.medication_feature_names if sample_stay else []
        
        # ========== Labvectors 模态（时序）==========
        if icu_stay.labvectors_data is not None and icu_stay.labvectors_length > 0 and not missing_modalities.get('labvectors', False):
            lab_data = torch.tensor(icu_stay.labvectors_data, dtype=torch.float32)
            lab_mask = torch.tensor(icu_stay.labvectors_mask, dtype=torch.float32)
            lab_delta_time = torch.tensor(icu_stay.labvectors_delta_time, dtype=torch.float32)
            
            if self.data_feature_missing_percentage > 0.0:
                lab_data, lab_mask = self._simulate_feature_missing(lab_data, lab_mask, 'labvectors', icu_id)
            
            result['labvectors_data'] = lab_data
            result['labvectors_delta_time'] = lab_delta_time
            if self.use_mask:
                result['labvectors_mask'] = lab_mask
            result['labvectors_feature_names'] = icu_stay.labvectors_feature_names
        else:
            sample_stay = next((s for s in self.icu_stay_dict.values() if s.labvectors_feature_names is not None), None)
            num_labs = len(sample_stay.labvectors_feature_names) if sample_stay else 1
            
            result['labvectors_data'] = torch.zeros((1, num_labs), dtype=torch.float32)
            result['labvectors_delta_time'] = torch.zeros(1, dtype=torch.float32)
            if self.use_mask:
                result['labvectors_mask'] = torch.zeros((1, num_labs), dtype=torch.float32)
            result['labvectors_feature_names'] = sample_stay.labvectors_feature_names if sample_stay else []
        
        # ========== Apacheapsvar 模态（静态）==========
        if icu_stay.apacheapsvar_data is not None and not missing_modalities.get('apacheapsvar', False):
            apache_data = torch.tensor(icu_stay.apacheapsvar_data, dtype=torch.float32)
            apache_mask = torch.tensor(icu_stay.apacheapsvar_mask, dtype=torch.float32)
            
            if self.data_feature_missing_percentage > 0.0:
                apache_data, apache_mask = self._simulate_feature_missing(apache_data, apache_mask, 'apacheapsvar', icu_id)
            
            result['apacheapsvar_data'] = apache_data
            if self.use_mask:
                result['apacheapsvar_mask'] = apache_mask
            result['apacheapsvar_feature_names'] = icu_stay.apacheapsvar_feature_names
        else:
            # 默认40维（更新后的维度）
            result['apacheapsvar_data'] = torch.zeros(40, dtype=torch.float32)
            if self.use_mask:
                result['apacheapsvar_mask'] = torch.zeros(40, dtype=torch.float32)
            result['apacheapsvar_feature_names'] = ['unknown'] * 40
        
        return result
    
    def __getitem__(self, idx):
        """获取单个样本"""
        icu_id = self.icu_ids[idx]
        return self._get_item_helper(icu_id)
    
    def __len__(self):
        """返回数据集样本数量"""
        return len(self.icu_ids)
    
    def get_feature_dims(self):
        """获取各模态特征维度"""
        feature_dims = {}
        
        # 获取示例特征维度
        sample = self[0]
        
        feature_dims['demographic'] = sample['demographic_data'].shape[-1]
        feature_dims['labvectors'] = sample['labvectors_data'].shape[-1]
        feature_dims['apacheapsvar'] = sample['apacheapsvar_data'].shape[-1]
        feature_dims['diagnosis'] = sample['diagnosis_data'].shape[-1]
        feature_dims['treatment'] = sample['treatment_data'].shape[-1]
        feature_dims['medication'] = sample['medication_data'].shape[-1]
        
        return feature_dims
    
    def collate_fn(self, batch):
        """自定义批处理函数，处理不同长度的序列"""
        batch_data = {}
        
        # 收集所有ID
        batch_data['icu_ids'] = [item['icu_id'] for item in batch]
        batch_data['patient_ids'] = [item['patient_id'] for item in batch]
        
        # 收集标签
        batch_data['label_mortality'] = torch.stack([item['label_mortality'] for item in batch])
        batch_data['label_readmission'] = torch.stack([item['label_readmission'] for item in batch])
        
        # 处理人口统计学数据（固定长度）
        batch_data['demographic_data'] = torch.stack([item['demographic_data'] for item in batch])
        if self.use_mask:
            batch_data['demographic_mask'] = torch.stack([item['demographic_mask'] for item in batch])
        
        # 辅助函数：padding时序数据
        def pad_temporal_data(data_list, delta_time_list, mask_list=None):
            lengths = [len(data) for data in data_list]
            max_len = max(lengths)
            
            padded_data = []
            padded_delta_time = []
            padded_mask = [] if mask_list is not None else None
            
            for i in range(len(data_list)):
                if len(data_list[i]) < max_len:
                    pad_len = max_len - len(data_list[i])
                    
                    # Pad data
                    padded = torch.cat([
                        data_list[i],
                        torch.zeros((pad_len, data_list[i].shape[1]), dtype=torch.float32)
                    ], dim=0)
                    padded_data.append(padded)
                    
                    # Pad delta_time
                    padded_dt = torch.cat([
                        delta_time_list[i],
                        torch.zeros(pad_len, dtype=torch.float32)
                    ], dim=0)
                    padded_delta_time.append(padded_dt)
                    
                    # Pad mask
                    if mask_list is not None:
                        padded_m = torch.cat([
                            mask_list[i],
                            torch.zeros((pad_len, mask_list[i].shape[1]), dtype=torch.float32)
                        ], dim=0)
                        padded_mask.append(padded_m)
                else:
                    padded_data.append(data_list[i])
                    padded_delta_time.append(delta_time_list[i])
                    if mask_list is not None:
                        padded_mask.append(mask_list[i])
            
            return (torch.stack(padded_data), torch.stack(padded_delta_time), 
                    torch.tensor(lengths, dtype=torch.long),
                    torch.stack(padded_mask) if padded_mask is not None else None)
        
        # Diagnosis数据
        diagnosis_data = [item['diagnosis_data'] for item in batch]
        diagnosis_delta_time = [item['diagnosis_delta_time'] for item in batch]
        diagnosis_mask = [item['diagnosis_mask'] for item in batch] if self.use_mask else None
        
        batch_data['diagnosis_data'], batch_data['diagnosis_delta_time'], batch_data['diagnosis_lengths'], diag_mask = \
            pad_temporal_data(diagnosis_data, diagnosis_delta_time, diagnosis_mask)
        if self.use_mask:
            batch_data['diagnosis_mask'] = diag_mask
        batch_data['diagnosis_feature_names'] = batch[0]['diagnosis_feature_names']
        
        # Treatment数据
        treatment_data = [item['treatment_data'] for item in batch]
        treatment_delta_time = [item['treatment_delta_time'] for item in batch]
        treatment_mask = [item['treatment_mask'] for item in batch] if self.use_mask else None
        
        batch_data['treatment_data'], batch_data['treatment_delta_time'], batch_data['treatment_lengths'], treat_mask = \
            pad_temporal_data(treatment_data, treatment_delta_time, treatment_mask)
        if self.use_mask:
            batch_data['treatment_mask'] = treat_mask
        batch_data['treatment_feature_names'] = batch[0]['treatment_feature_names']
        
        # Medication数据
        medication_data = [item['medication_data'] for item in batch]
        medication_delta_time = [item['medication_delta_time'] for item in batch]
        medication_mask = [item['medication_mask'] for item in batch] if self.use_mask else None
        
        batch_data['medication_data'], batch_data['medication_delta_time'], batch_data['medication_lengths'], med_mask = \
            pad_temporal_data(medication_data, medication_delta_time, medication_mask)
        if self.use_mask:
            batch_data['medication_mask'] = med_mask
        batch_data['medication_feature_names'] = batch[0]['medication_feature_names']
        
        # Labvectors数据
        labvectors_data = [item['labvectors_data'] for item in batch]
        labvectors_delta_time = [item['labvectors_delta_time'] for item in batch]
        labvectors_mask = [item['labvectors_mask'] for item in batch] if self.use_mask else None
        
        batch_data['labvectors_data'], batch_data['labvectors_delta_time'], batch_data['labvectors_lengths'], lab_mask = \
            pad_temporal_data(labvectors_data, labvectors_delta_time, labvectors_mask)
        if self.use_mask:
            batch_data['labvectors_mask'] = lab_mask
        
        # Apacheapsvar数据（固定长度）
        batch_data['apacheapsvar_data'] = torch.stack([item['apacheapsvar_data'] for item in batch])
        if self.use_mask:
            batch_data['apacheapsvar_mask'] = torch.stack([item['apacheapsvar_mask'] for item in batch])
        
        return batch_data
    
    def _print_max_sequence_lengths(self):
        """打印各个模态时序数据的最大长度"""
        diagnosis_lengths = []
        treatment_lengths = []
        medication_lengths = []
        labvectors_lengths = []
        
        for icu_id in self.icu_ids:
            icu_stay = self.icu_stay_dict[icu_id]
            
            if icu_stay.diagnosis_length is not None and icu_stay.diagnosis_length > 0:
                diagnosis_lengths.append(icu_stay.diagnosis_length)
            
            if icu_stay.treatment_length is not None and icu_stay.treatment_length > 0:
                treatment_lengths.append(icu_stay.treatment_length)
            
            if icu_stay.medication_length is not None and icu_stay.medication_length > 0:
                medication_lengths.append(icu_stay.medication_length)
            
            if icu_stay.labvectors_length is not None and icu_stay.labvectors_length > 0:
                labvectors_lengths.append(icu_stay.labvectors_length)
        
        logger.info(f"\n{'-'*50}")
        logger.info(f"数据集 '{self.split}' 时序长度统计:")
        logger.info(f"Diagnosis  - 最大: {max(diagnosis_lengths) if diagnosis_lengths else 0}, "
                   f"平均: {np.mean(diagnosis_lengths) if diagnosis_lengths else 0:.2f}, "
                   f"有数据: {len(diagnosis_lengths)}")
        logger.info(f"Treatment  - 最大: {max(treatment_lengths) if treatment_lengths else 0}, "
                   f"平均: {np.mean(treatment_lengths) if treatment_lengths else 0:.2f}, "
                   f"有数据: {len(treatment_lengths)}")
        logger.info(f"Medication - 最大: {max(medication_lengths) if medication_lengths else 0}, "
                   f"平均: {np.mean(medication_lengths) if medication_lengths else 0:.2f}, "
                   f"有数据: {len(medication_lengths)}")
        logger.info(f"Labvectors - 最大: {max(labvectors_lengths) if labvectors_lengths else 0}, "
                   f"平均: {np.mean(labvectors_lengths) if labvectors_lengths else 0:.2f}, "
                   f"有数据: {len(labvectors_lengths)}")
        logger.info(f"{'-'*50}\n")


# 测试代码
if __name__ == "__main__":
    from torch.utils.data import DataLoader
    import time
    
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler()
        ]
    )
    
    # 数据目录路径（根据实际情况修改）
    data_dir = "/data/zch/mimic_iv_exp/1project/data/eicu/processed_data/eicu"
    
    print("\n" + "="*80)
    print("测试 MultimodalEICUDataset_label (新版本 - 适配预处理数据)")
    print("="*80 + "\n")
    
    # 创建训练数据集
    print("【步骤1】加载训练集...")
    train_dataset = MultimodalEICUDataset_label(
        data_dir=data_dir,
        split='train',
        normalize=False,  # 数据已在预处理时归一化
        use_mask=True
    )
    
    print(f"\n训练集大小: {len(train_dataset)} 样本")
    
    # 获取特征维度
    print("\n【步骤2】获取特征维度...")
    feature_dims = train_dataset.get_feature_dims()
    print("\n各模态特征维度:")
    for modality, dim in feature_dims.items():
        print(f"  - {modality}: {dim}")
    
    # 创建DataLoader
    batch_size = 8
    print(f"\n【步骤3】创建DataLoader (batch_size={batch_size})...")
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=train_dataset.collate_fn,
        num_workers=0
    )
    
    # 获取一个batch
    print("\n【步骤4】获取并分析一个batch...")
    for batch_idx, batch in enumerate(train_loader):
        print("\n" + "="*80)
        print(f"BATCH {batch_idx + 1} - 数据结构分析")
        print("="*80 + "\n")
        
        # 基本信息
        print(f"📊 批次大小: {len(batch['icu_ids'])}")
        print(f"   ICU IDs 示例: {batch['icu_ids'][:3]}")
        print(f"   Patient IDs 示例: {batch['patient_ids'][:3]}")
        
        # 标签
        print(f"\n🏷️  标签:")
        print(f"   Mortality: shape={batch['label_mortality'].shape}, "
              f"dtype={batch['label_mortality'].dtype}")
        print(f"   示例值: {batch['label_mortality'][:5].tolist()}")
        print(f"   正样本率: {batch['label_mortality'].mean().item():.2%}")
        print(f"   Readmission: shape={batch['label_readmission'].shape}")
        print(f"   示例值: {batch['label_readmission'][:5].tolist()}")
        print(f"   正样本率: {batch['label_readmission'].mean().item():.2%}")
        
        # Demographic模态
        print(f"\n📋 1. Demographic (静态):")
        print(f"   Data shape: {batch['demographic_data'].shape}")
        if 'demographic_mask' in batch:
            print(f"   Mask shape: {batch['demographic_mask'].shape}")
            print(f"   缺失率: {1 - batch['demographic_mask'].mean().item():.2%}")
        print(f"   第一个样本:")
        print(f"     Data: {batch['demographic_data'][0].tolist()}")
        if 'demographic_mask' in batch:
            print(f"     Mask: {batch['demographic_mask'][0].tolist()}")
        
        # Diagnosis模态
        print(f"\n🩺 2. Diagnosis (时序, multi-hot):")
        print(f"   Data shape: {batch['diagnosis_data'].shape}  # [batch, time_steps, vocab_size]")
        print(f"   Delta_time shape: {batch['diagnosis_delta_time'].shape}")
        print(f"   Lengths: {batch['diagnosis_lengths'].tolist()}")
        print(f"   Vocab size: {len(batch['diagnosis_feature_names'])}")
        if 'diagnosis_mask' in batch:
            print(f"   Mask shape: {batch['diagnosis_mask'].shape}")
        
        # 第一个样本的激活分析
        sample_0_diag = batch['diagnosis_data'][0]  # [time_steps, vocab_size]
        sample_0_diag_times = batch['diagnosis_delta_time'][0]
        real_timesteps = batch['diagnosis_lengths'][0].item()
        print(f"   第一个样本 (实际{real_timesteps}个时间步):")
        for t in range(min(3, real_timesteps)):
            activated = (sample_0_diag[t] > 0).sum().item()
            timestamp = sample_0_diag_times[t].item()
            print(f"     时间步{t} (t={timestamp:.1f}h): {activated} 个诊断被激活")
            if activated > 0:
                activated_indices = (sample_0_diag[t] > 0).nonzero(as_tuple=True)[0]
                print(f"       示例: {[batch['diagnosis_feature_names'][idx] for idx in activated_indices[:2]]}")
        
        # Treatment模态
        print(f"\n💉 3. Treatment (时序, multi-hot):")
        print(f"   Data shape: {batch['treatment_data'].shape}")
        print(f"   Delta_time shape: {batch['treatment_delta_time'].shape}")
        print(f"   Lengths: {batch['treatment_lengths'].tolist()}")
        print(f"   Vocab size: {len(batch['treatment_feature_names'])}")
        
        sample_0_treat = batch['treatment_data'][0]
        sample_0_treat_times = batch['treatment_delta_time'][0]
        real_timesteps_treat = batch['treatment_lengths'][0].item()
        print(f"   第一个样本 (实际{real_timesteps_treat}个时间步):")
        for t in range(min(3, real_timesteps_treat)):
            activated = (sample_0_treat[t] > 0).sum().item()
            timestamp = sample_0_treat_times[t].item()
            print(f"     时间步{t} (t={timestamp:.1f}h): {activated} 个治疗被激活")
        
        # Medication模态
        print(f"\n💊 4. Medication (时序, multi-hot):")
        print(f"   Data shape: {batch['medication_data'].shape}")
        print(f"   Delta_time shape: {batch['medication_delta_time'].shape}")
        print(f"   Lengths: {batch['medication_lengths'].tolist()}")
        print(f"   Vocab size: {len(batch['medication_feature_names'])}")
        
        sample_0_med = batch['medication_data'][0]
        sample_0_med_times = batch['medication_delta_time'][0]
        real_timesteps_med = batch['medication_lengths'][0].item()
        print(f"   第一个样本 (实际{real_timesteps_med}个时间步):")
        for t in range(min(3, real_timesteps_med)):
            activated = (sample_0_med[t] > 0).sum().item()
            timestamp = sample_0_med_times[t].item()
            print(f"     时间步{t} (t={timestamp:.1f}h): {activated} 个药物被激活")
            if activated > 0:
                activated_indices = (sample_0_med[t] > 0).nonzero(as_tuple=True)[0]
                med_names = [batch['medication_feature_names'][idx] for idx in activated_indices[:2]]
                print(f"       示例: {[name if name else '<empty>' for name in med_names]}")
        
        # Labvectors模态
        print(f"\n🧪 5. Labvectors (时序, 数值):")
        print(f"   Data shape: {batch['labvectors_data'].shape}")
        print(f"   Delta_time shape: {batch['labvectors_delta_time'].shape}")
        print(f"   Lengths: {batch['labvectors_lengths'].tolist()}")
        if 'labvectors_mask' in batch:
            print(f"   Mask shape: {batch['labvectors_mask'].shape}")
            print(f"   缺失率: {1 - batch['labvectors_mask'].mean().item():.2%}")
        
        sample_0_lab = batch['labvectors_data'][0]
        sample_0_lab_times = batch['labvectors_delta_time'][0]
        real_timesteps_lab = batch['labvectors_lengths'][0].item()
        print(f"   第一个样本 (实际{real_timesteps_lab}个时间步):")
        for t in range(min(2, real_timesteps_lab)):
            if 'labvectors_mask' in batch:
                measured = batch['labvectors_mask'][0][t].sum().item()
            else:
                measured = (sample_0_lab[t] != 0).sum().item()
            timestamp = sample_0_lab_times[t].item()
            print(f"     时间步{t} (t={timestamp:.1f}h): {int(measured)} 个实验室项目被测量")
        
        # Apacheapsvar模态
        print(f"\n🏥 6. Apacheapsvar (静态):")
        print(f"   Data shape: {batch['apacheapsvar_data'].shape}")
        if 'apacheapsvar_mask' in batch:
            print(f"   Mask shape: {batch['apacheapsvar_mask'].shape}")
            print(f"   缺失率: {1 - batch['apacheapsvar_mask'].mean().item():.2%}")
        print(f"   第一个样本:")
        print(f"     Data (前10维): {batch['apacheapsvar_data'][0][:10].tolist()}")
        if 'apacheapsvar_mask' in batch:
            print(f"     Mask (前10维): {batch['apacheapsvar_mask'][0][:10].tolist()}")
        
        # 数据健康检查
        print(f"\n🔍 数据健康检查:")
        
        def check_tensor_health(tensor, name):
            has_nan = torch.isnan(tensor).any().item()
            has_inf = torch.isinf(tensor).any().item()
            min_val = tensor.min().item()
            max_val = tensor.max().item()
            mean_val = tensor.mean().item()
            
            status = "✅" if not (has_nan or has_inf) else "❌"
            print(f"   {status} {name}:")
            print(f"      NaN: {has_nan}, Inf: {has_inf}, "
                  f"Min: {min_val:.4f}, Max: {max_val:.4f}, Mean: {mean_val:.4f}")
        
        check_tensor_health(batch['demographic_data'], "Demographic")
        check_tensor_health(batch['diagnosis_data'], "Diagnosis")
        check_tensor_health(batch['treatment_data'], "Treatment")
        check_tensor_health(batch['medication_data'], "Medication")
        check_tensor_health(batch['labvectors_data'], "Labvectors")
        check_tensor_health(batch['apacheapsvar_data'], "Apacheapsvar")
        
        # 多hot激活率统计
        print(f"\n📈 Multi-hot稀疏度统计:")
        diag_sparsity = batch['diagnosis_data'].mean().item()
        treat_sparsity = batch['treatment_data'].mean().item()
        med_sparsity = batch['medication_data'].mean().item()
        print(f"   Diagnosis激活率: {diag_sparsity:.4f} ({diag_sparsity*100:.2f}%)")
        print(f"   Treatment激活率: {treat_sparsity:.4f} ({treat_sparsity*100:.2f}%)")
        print(f"   Medication激活率: {med_sparsity:.4f} ({med_sparsity*100:.2f}%)")
        
        # 只测试第一个batch
        break
    
    # 测试加载速度
    print("\n" + "="*80)
    print("【步骤5】测试数据加载速度")
    print("="*80 + "\n")
    
    num_batches = 5
    print(f"测试 {num_batches} 个batch的加载时间...")
    
    start_time = time.time()
    for i, batch in enumerate(train_loader):
        if i >= num_batches:
            break
        print(f"  Batch {i+1}/{num_batches} 加载完成")
    
    total_time = time.time() - start_time
    avg_time = total_time / num_batches
    
    print(f"\n总时间: {total_time:.2f}秒")
    print(f"平均每batch: {avg_time:.4f}秒")
    print(f"平均每样本: {avg_time/batch_size:.4f}秒")
    
    print("\n" + "="*80)
    print("✅ 测试完成！")
    print("="*80 + "\n")
