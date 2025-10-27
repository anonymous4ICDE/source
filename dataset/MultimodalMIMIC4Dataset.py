import os
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset
import pandas as pd
from sklearn.preprocessing import StandardScaler
from collections import defaultdict
import time
import logging

# 获取logger实例
logger = logging.getLogger()

class MultimodalMIMIC4Dataset(Dataset):
    def __init__(self, data_dir, split='train', normalize=True, use_mask=True):
        """
        多模态MIMIC-IV数据集加载器
        
        参数:
            data_dir (str): 数据目录路径
            split (str): 数据集分割，可选 'train', 'val', 'test'
            normalize (bool): 是否对数据进行归一化
            use_mask (bool): 是否包含数据缺失掩码
        """
        self.data_dir = data_dir
        self.split = split
        self.normalize = normalize
        self.use_mask = use_mask
        
        # 加载所有数据
        self.all_adm_disch_dict = self._load_pickle('all_adm_disch_dict.pkl')
        self.demographic_dict = self._load_pickle('demographic_dict.pkl')
        self.chartevents_dict = self._load_pickle('chartevents_dict.pkl')
        self.labevents_dict = self._load_pickle('labevents_dict.pkl')
        self.procedureevents_dict = self._load_pickle('procedureevents_dict.pkl')
        self.radiology_notes_dict = self._load_pickle('radiology_notes_dict.pkl')
        
        # 获取所有admission_ids
        all_admission_ids = list(self.all_adm_disch_dict.keys())
        
        # id_0 = all_admission_ids[0]
        # print(f"self.all_adm_disch_dict[id_0]: {self.all_adm_disch_dict[id_0]}")
        # print(f"self.demographic_dict[id_0]: {self.demographic_dict[id_0]}")
        # print(f"self.chartevents_dict[id_0]: {self.chartevents_dict[id_0]}")
        # print(f"self.labevents_dict[id_0]: {self.labevents_dict[id_0]}")
        # print(f"self.procedureevents_dict[id_0]: {self.procedureevents_dict[id_0]}")
        # print(f"self.radiology_notes_dict[id_0]: {self.radiology_notes_dict[id_0]}")
        # exit()
        
        # 检查是否存在已保存的数据集划分
        split_indices_file = os.path.join(data_dir, 'split_indices.pkl')
        
        if os.path.exists(split_indices_file):
            # 如果存在预先保存的划分，直接加载
            split_indices = self._load_pickle('split_indices.pkl')
            if split == 'train':
                self.admission_ids = [all_admission_ids[i] for i in split_indices['train']]
            elif split == 'val':
                self.admission_ids = [all_admission_ids[i] for i in split_indices['val']]
            elif split == 'test':
                self.admission_ids = [all_admission_ids[i] for i in split_indices['test']]
            elif split == 'all':
                self.admission_ids = all_admission_ids
            else:
                raise ValueError(f"Unknown split: {split}")
        else:
            # 根据subject_id对admission_ids进行分组
            subject_to_admissions = defaultdict(list)
            for adm_id in all_admission_ids:
                subject_id = self.all_adm_disch_dict[adm_id]['subject_id']
                subject_to_admissions[subject_id].append(adm_id)
            
            # 获取所有unique的subject_ids
            unique_subject_ids = list(subject_to_admissions.keys())
            
            # 固定随机种子以确保可复现性
            np.random.seed(42)  
            np.random.shuffle(unique_subject_ids)
            
            # 按照患者ID进行划分
            train_subjects = unique_subject_ids[:int(0.7 * len(unique_subject_ids))]
            val_subjects = unique_subject_ids[int(0.7 * len(unique_subject_ids)):int(0.85 * len(unique_subject_ids))]
            test_subjects = unique_subject_ids[int(0.85 * len(unique_subject_ids)):]
            
            # 将subject_ids对应的admission_ids分配到相应集合
            train_adm_ids = [adm_id for subject_id in train_subjects for adm_id in subject_to_admissions[subject_id]]
            val_adm_ids = [adm_id for subject_id in val_subjects for adm_id in subject_to_admissions[subject_id]]
            test_adm_ids = [adm_id for subject_id in test_subjects for adm_id in subject_to_admissions[subject_id]]
            
            # 根据split参数选择对应的admission_ids
            if split == 'train':
                self.admission_ids = train_adm_ids
            elif split == 'val':
                self.admission_ids = val_adm_ids
            elif split == 'test':
                self.admission_ids = test_adm_ids
            elif split == 'all':
                self.admission_ids = all_admission_ids
            else:
                raise ValueError(f"Unknown split: {split}")
            
            # 将索引保存到文件，方便下次直接加载
            train_indices = [all_admission_ids.index(adm_id) for adm_id in train_adm_ids]
            val_indices = [all_admission_ids.index(adm_id) for adm_id in val_adm_ids]
            test_indices = [all_admission_ids.index(adm_id) for adm_id in test_adm_ids]
            
            
            
            split_indices = {
                'train': train_indices,
                'val': val_indices,
                'test': test_indices
            }
            
            # 保存划分索引
            with open(split_indices_file, 'wb') as f:
                pickle.dump(split_indices, f)
        


        self._print_max_sequence_lengths()
        
        # 数据归一化
        if normalize:
            self._normalize_data()
    
    def _load_pickle(self, filename):
        """加载pickle文件"""
        filepath = os.path.join(self.data_dir, filename)
        with open(filepath, 'rb') as f:
            return pickle.load(f)
        
    
    def _normalize_data(self):
        """对各个模态的数据进行归一化处理"""
        # 检查是否存在已保存的归一化参数
        scaler_file = os.path.join(self.data_dir, 'scalers.pkl')
        
        if os.path.exists(scaler_file) and self.split != 'train':
            # 如果不是训练集，加载已有的归一化参数
            scalers = self._load_pickle('scalers.pkl')
            self.demo_scaler = scalers.get('demo_scaler')
            self.chart_scalers = scalers.get('chart_scalers')
            self.lab_scaler = scalers.get('lab_scaler')
        else:
            # 如果是训练集，或者没有归一化参数，计算新的归一化参数
            # 人口统计学数据，只归一化年龄特征
            demo_data = np.array([self.demographic_dict[adm_id]['data'] 
                                for adm_id in self.admission_ids if adm_id in self.demographic_dict])
            self.demo_scaler = StandardScaler()
            # 假设第一个特征是年龄 (anchor_age)
            if demo_data.size > 0:
                self.demo_scaler.fit(demo_data[:, 0].reshape(-1, 1))
            
            # 处理chartevents数据，只归一化连续型特征
            chart_data_list = []
            chart_adm_ids = []
            for adm_id in self.admission_ids:
                if adm_id in self.chartevents_dict:
                    chart_data_list.append(self.chartevents_dict[adm_id]['data'])
                    chart_adm_ids.append(adm_id)
            
            if chart_data_list:
                # 获取一个样本以确定特征的类型
                sample_chart = chart_data_list[0]
                self.chart_scalers = {}
                
                # 连续特征索引 - 前6个特征是连续型
                continuous_indices = list(range(6))  # 'Heart Rate', 'BP systolic', 'BP diastolic', 'BP mean', 'Respiratory Rate', 'O2 saturation'
                
                for idx in continuous_indices:
                    # 收集所有样本的这一特征的数据
                    feature_data = []
                    for chart_data in chart_data_list:
                        feature_data.extend(chart_data[:, idx].flatten())
                    
                    feature_data = np.array(feature_data).reshape(-1, 1)
                    # 创建特征专用的归一化器
                    scaler = StandardScaler()
                    if feature_data.size > 0:
                        scaler.fit(feature_data)
                        self.chart_scalers[idx] = scaler
            
            # 处理labevents数据，全部是连续型特征
            lab_data_list = []
            lab_adm_ids = []
            for adm_id in self.admission_ids:
                if adm_id in self.labevents_dict:
                    lab_data_list.append(self.labevents_dict[adm_id]['data'])
                    lab_adm_ids.append(adm_id)
            
            if lab_data_list:
                # 将所有病例的labevents数据连接起来做归一化
                lab_data_flat = np.vstack([data.reshape(-1, data.shape[-1]) for data in lab_data_list])
                self.lab_scaler = StandardScaler()
                self.lab_scaler.fit(lab_data_flat)
     
            
            # 如果是训练集，保存归一化参数，以便验证集和测试集使用
            if self.split == 'train':
                scalers = {
                    'demo_scaler': self.demo_scaler,
                    'chart_scalers': self.chart_scalers,
                    'lab_scaler': self.lab_scaler
                }
                with open(scaler_file, 'wb') as f:
                    pickle.dump(scalers, f)
        
        # 应用归一化参数
        
        # 人口统计学数据
        for adm_id in self.admission_ids:
            if adm_id in self.demographic_dict:
                demo_data = self.demographic_dict[adm_id]['data'].copy()
                # 只归一化年龄特征
                if self.demo_scaler is not None:
                    demo_data[0] = self.demo_scaler.transform([[demo_data[0]]])[0, 0]
                self.demographic_dict[adm_id]['normalized_data'] = demo_data
        
        # chart数据
        for adm_id in self.admission_ids:
            if adm_id in self.chartevents_dict:
                chart_data = self.chartevents_dict[adm_id]['data'].copy()
                
                if hasattr(self, 'chart_scalers') and self.chart_scalers:
                    # 对每个连续特征分别归一化
                    for idx, scaler in self.chart_scalers.items():
                        if scaler is not None:
                            chart_data[:, idx] = scaler.transform(chart_data[:, idx].reshape(-1, 1)).flatten()
                
                self.chartevents_dict[adm_id]['normalized_data'] = chart_data
        
        # lab数据
        for adm_id in self.admission_ids:
            if adm_id in self.labevents_dict and self.lab_scaler is not None:
                lab_data = self.labevents_dict[adm_id]['data'].copy()
                
                # 对整个数据进行归一化
                lab_data = self.lab_scaler.transform(lab_data)
                
                self.labevents_dict[adm_id]['normalized_data'] = lab_data
        
        # procedure数据是二元特征，不需要归一化
    
    def _pad_sequence(self, sequence, max_len):
        """对序列进行填充"""
        if len(sequence) >= max_len:
            return sequence[:max_len]
        else:
            pad_length = max_len - len(sequence)
            if isinstance(sequence, np.ndarray):
                if sequence.ndim == 1:
                    return np.pad(sequence, (0, pad_length), 'constant')
                else:
                    return np.pad(sequence, ((0, pad_length), (0, 0)), 'constant')
            else:
                return sequence + [0] * pad_length
    
    def _get_item_helper(self, adm_id):
        """获取单个病例的所有模态数据"""
        result = {}
        
        # 基本信息
        adm_info = self.all_adm_disch_dict.get(adm_id, {})
        result['admission_id'] = adm_id
        result['subject_id'] = adm_info.get('subject_id', 0)
        
        # 标签
        result['label_mortality'] = torch.tensor(adm_info.get('label_mortality', 0), dtype=torch.float32)
        result['label_longstay'] = torch.tensor(adm_info.get('label_longstay', 0), dtype=torch.float32)
        result['label_readmission'] = torch.tensor(adm_info.get('label_readmission', 0), dtype=torch.float32)
        
        # 查找任意存在的人口统计学数据以获取特征名称和维度
        demo_feature_names = None
        demo_feature_dim = 0
        for key in self.demographic_dict:
            if 'feature_names' in self.demographic_dict[key]:
                demo_feature_names = self.demographic_dict[key]['feature_names']
                demo_feature_dim = len(demo_feature_names)
                break
        
        # 人口统计学数据
        if adm_id in self.demographic_dict:
            demo_data = self.demographic_dict[adm_id]
            if self.normalize and 'normalized_data' in demo_data:
                result['demographic_data'] = torch.tensor(demo_data['normalized_data'], dtype=torch.float32)
            else:
                result['demographic_data'] = torch.tensor(demo_data['data'], dtype=torch.float32)
            
            if self.use_mask:
                result['demographic_mask'] = torch.tensor(demo_data['mask'], dtype=torch.float32)
            
            result['demographic_feature_names'] = demo_data['feature_names']
        else:
            # 如果没有人口统计学数据，创建与特征维度相同的零向量
            result['demographic_data'] = torch.zeros(demo_feature_dim, dtype=torch.float32)
            if self.use_mask:
                result['demographic_mask'] = torch.zeros(demo_feature_dim, dtype=torch.float32)
            result['demographic_feature_names'] = demo_feature_names if demo_feature_names else []
        
        # 查找任意存在的图表数据以获取特征名称和维度
        chart_feature_names = None
        chart_feature_dim = 0
        for key in self.chartevents_dict:
            if 'feature_names' in self.chartevents_dict[key]:
                chart_feature_names = self.chartevents_dict[key]['feature_names']
                chart_feature_dim = len(chart_feature_names)
                break
        
        # 图表数据
        if adm_id in self.chartevents_dict:
            chart_data = self.chartevents_dict[adm_id]
            if self.normalize and 'normalized_data' in chart_data:
                result['chart_data'] = torch.tensor(chart_data['normalized_data'], dtype=torch.float32)
            else:
                result['chart_data'] = torch.tensor(chart_data['data'], dtype=torch.float32)
            
            result['chart_delta_time'] = torch.tensor(chart_data['delta_time'], dtype=torch.float32)
            
            if self.use_mask:
                result['chart_mask'] = torch.tensor(chart_data['mask'], dtype=torch.float32)
            
            result['chart_feature_names'] = chart_data['feature_names']
        else:
            # 如果没有图表数据，创建一个时间步长为1、特征维度相同的零张量
            result['chart_data'] = torch.zeros((1, chart_feature_dim), dtype=torch.float32)
            result['chart_delta_time'] = torch.zeros(1, dtype=torch.float32)
            if self.use_mask:
                result['chart_mask'] = torch.zeros((1, chart_feature_dim), dtype=torch.float32)
            result['chart_feature_names'] = chart_feature_names if chart_feature_names else []
        
        # 查找任意存在的实验室数据以获取特征名称和维度
        lab_feature_names = None
        lab_feature_dim = 0
        for key in self.labevents_dict:
            if 'feature_names' in self.labevents_dict[key]:
                lab_feature_names = self.labevents_dict[key]['feature_names']
                lab_feature_dim = len(lab_feature_names)
                break
        
        # 实验室数据
        if adm_id in self.labevents_dict:
            lab_data = self.labevents_dict[adm_id]
            if self.normalize and 'normalized_data' in lab_data:
                result['lab_data'] = torch.tensor(lab_data['normalized_data'], dtype=torch.float32)
            else:
                result['lab_data'] = torch.tensor(lab_data['data'], dtype=torch.float32)
            
            result['lab_delta_time'] = torch.tensor(lab_data['delta_time'], dtype=torch.float32)
            
            if self.use_mask:
                result['lab_mask'] = torch.tensor(lab_data['mask'], dtype=torch.float32)
            
            result['lab_feature_names'] = lab_data['feature_names']
        else:
            # 如果没有实验室数据，创建一个时间步长为1、特征维度相同的零张量
            result['lab_data'] = torch.zeros((1, lab_feature_dim), dtype=torch.float32)
            result['lab_delta_time'] = torch.zeros(1, dtype=torch.float32)
            if self.use_mask:
                result['lab_mask'] = torch.zeros((1, lab_feature_dim), dtype=torch.float32)
            result['lab_feature_names'] = lab_feature_names if lab_feature_names else []
        
        # 查找任意存在的处置数据以获取特征名称和维度
        proc_feature_names = None
        proc_feature_dim = 0
        for key in self.procedureevents_dict:
            if 'feature_names' in self.procedureevents_dict[key]:
                proc_feature_names = self.procedureevents_dict[key]['feature_names']
                proc_feature_dim = len(proc_feature_names)
                break
        
        # 处置数据
        if adm_id in self.procedureevents_dict:
            proc_data = self.procedureevents_dict[adm_id]
            # 处置数据通常是二元的，不需要归一化
            result['procedure_data'] = torch.tensor(proc_data['data'], dtype=torch.float32)
            result['procedure_delta_time'] = torch.tensor(proc_data['delta_time'], dtype=torch.float32)
            
            if self.use_mask:
                result['procedure_mask'] = torch.tensor(proc_data['mask'], dtype=torch.float32)
            
            result['procedure_feature_names'] = proc_data['feature_names']
        else:
            # 如果没有处置数据，创建一个时间步长为1、特征维度相同的零张量
            result['procedure_data'] = torch.zeros((1, proc_feature_dim), dtype=torch.float32)
            result['procedure_delta_time'] = torch.zeros(1, dtype=torch.float32)
            if self.use_mask:
                result['procedure_mask'] = torch.zeros((1, proc_feature_dim), dtype=torch.float32)
            result['procedure_feature_names'] = proc_feature_names if proc_feature_names else []
        
        # 放射学报告数据
        if adm_id in self.radiology_notes_dict:
            rad_data = self.radiology_notes_dict[adm_id]
            result['radiology_text'] = rad_data['text'].tolist()
            result['radiology_delta_time'] = torch.tensor(rad_data['delta_time'], dtype=torch.float32)
        else:
            # 如果没有放射学报告，创建一个包含"Null"的数组和时间步长为1的零张量
            result['radiology_text'] = np.array(["Null"])
            result['radiology_delta_time'] = torch.zeros(1, dtype=torch.float32)
        
        return result
    
    def __getitem__(self, idx):
        """获取单个样本"""
        adm_id = self.admission_ids[idx]
        return self._get_item_helper(adm_id)
    
    def __len__(self):
        """返回数据集样本数量"""
        return len(self.admission_ids)
    
    def get_feature_dims(self):
        """获取各模态特征维度"""
        feature_dims = {}
        
        # 获取示例特征维度
        sample = self[0]
        
        feature_dims['demographic'] = sample['demographic_data'].shape[-1] if sample['demographic_data'].numel() > 0 else 0
        feature_dims['chart'] = sample['chart_data'].shape[-1] if sample['chart_data'].numel() > 0 else 0
        feature_dims['lab'] = sample['lab_data'].shape[-1] if sample['lab_data'].numel() > 0 else 0
        feature_dims['procedure'] = sample['procedure_data'].shape[-1] if sample['procedure_data'].numel() > 0 else 0
        
        return feature_dims

    def collate_fn(self, batch):
        """
        自定义批处理函数，处理不同长度的序列
        """
        batch_data = {}
        
        # 收集所有ID
        batch_data['admission_ids'] = [item['admission_id'] for item in batch]
        batch_data['subject_ids'] = [item['subject_id'] for item in batch]
        
        # 收集标签
        batch_data['label_mortality'] = torch.stack([item['label_mortality'] for item in batch])
        batch_data['label_longstay'] = torch.stack([item['label_longstay'] for item in batch])
        batch_data['label_readmission'] = torch.stack([item['label_readmission'] for item in batch])
        
        # 处理人口统计学数据（固定长度）
        batch_data['demographic_data'] = torch.stack([item['demographic_data'] for item in batch])
        if self.use_mask:
            batch_data['demographic_mask'] = torch.stack([item['demographic_mask'] for item in batch])
        
        # 处理时间序列数据（变长序列）
        # 图表数据
        chart_data = [item['chart_data'] for item in batch]
        chart_delta_time = [item['chart_delta_time'] for item in batch]
        chart_lengths = [len(data) for data in chart_data]
        max_chart_len = max(chart_lengths) 
        
        # 填充序列
        padded_chart_data = []
        padded_chart_delta_time = []
        padded_chart_mask = []
        
        for i in range(len(batch)):
            # 数据填充
            if len(chart_data[i]) < max_chart_len:
                pad_len = max_chart_len - len(chart_data[i])
                padded_data = torch.cat([
                    chart_data[i], 
                    torch.zeros((pad_len, chart_data[i].shape[1]), dtype=torch.float32)
                ], dim=0)
                padded_chart_data.append(padded_data)
                
                # 时间填充
                padded_time = torch.cat([
                    chart_delta_time[i],
                    torch.zeros(pad_len, dtype=torch.float32)
                ], dim=0)
                padded_chart_delta_time.append(padded_time)
                
                # 掩码填充
                if self.use_mask:
                    padded_mask = torch.cat([
                        batch[i]['chart_mask'],
                        torch.zeros((pad_len, batch[i]['chart_mask'].shape[1]), dtype=torch.float32)
                    ], dim=0)
                    padded_chart_mask.append(padded_mask)
            else:
                padded_chart_data.append(chart_data[i])
                padded_chart_delta_time.append(chart_delta_time[i])
                if self.use_mask:
                    padded_chart_mask.append(batch[i]['chart_mask'])
        
        batch_data['chart_data'] = torch.stack(padded_chart_data)
        batch_data['chart_delta_time'] = torch.stack(padded_chart_delta_time)
        batch_data['chart_lengths'] = torch.tensor(chart_lengths, dtype=torch.long)
        if self.use_mask:
            batch_data['chart_mask'] = torch.stack(padded_chart_mask)
        
        # 实验室数据
        lab_data = [item['lab_data'] for item in batch]
        lab_delta_time = [item['lab_delta_time'] for item in batch]
        lab_lengths = [len(data) for data in lab_data]
        max_lab_len = max(lab_lengths) 
        
        # 填充序列
        padded_lab_data = []
        padded_lab_delta_time = []
        padded_lab_mask = []
        
        for i in range(len(batch)):
            # 数据填充
            if len(lab_data[i]) < max_lab_len:
                pad_len = max_lab_len - len(lab_data[i])
                padded_data = torch.cat([
                    lab_data[i], 
                    torch.zeros((pad_len, lab_data[i].shape[1]), dtype=torch.float32)
                ], dim=0)
                padded_lab_data.append(padded_data)
                
                # 时间填充
                padded_time = torch.cat([
                    lab_delta_time[i],
                    torch.zeros(pad_len, dtype=torch.float32)
                ], dim=0)
                padded_lab_delta_time.append(padded_time)
                
                # 掩码填充
                if self.use_mask:
                    padded_mask = torch.cat([
                        batch[i]['lab_mask'],
                        torch.zeros((pad_len, batch[i]['lab_mask'].shape[1]), dtype=torch.float32)
                    ], dim=0)
                    padded_lab_mask.append(padded_mask)
            else:
                padded_lab_data.append(lab_data[i])
                padded_lab_delta_time.append(lab_delta_time[i])
                if self.use_mask:
                    padded_lab_mask.append(batch[i]['lab_mask'])
        
        batch_data['lab_data'] = torch.stack(padded_lab_data)
        batch_data['lab_delta_time'] = torch.stack(padded_lab_delta_time)
        batch_data['lab_lengths'] = torch.tensor(lab_lengths, dtype=torch.long)
        if self.use_mask:
            batch_data['lab_mask'] = torch.stack(padded_lab_mask)
        
        # 处置数据
        proc_data = [item['procedure_data'] for item in batch]
        proc_delta_time = [item['procedure_delta_time'] for item in batch]
        proc_lengths = [len(data) for data in proc_data]
        max_proc_len = max(proc_lengths) 
        
        # 填充序列
        padded_proc_data = []
        padded_proc_delta_time = []
        padded_proc_mask = []
        
        for i in range(len(batch)):
            # 数据填充
            if len(proc_data[i]) < max_proc_len:
                pad_len = max_proc_len - len(proc_data[i])
                padded_data = torch.cat([
                    proc_data[i], 
                    torch.zeros((pad_len, proc_data[i].shape[1]), dtype=torch.float32)
                ], dim=0)
                padded_proc_data.append(padded_data)
                
                # 时间填充
                padded_time = torch.cat([
                    proc_delta_time[i],
                    torch.zeros(pad_len, dtype=torch.float32)
                ], dim=0)
                padded_proc_delta_time.append(padded_time)
                
                # 掩码填充
                if self.use_mask:
                    padded_mask = torch.cat([
                        batch[i]['procedure_mask'],
                        torch.zeros((pad_len, batch[i]['procedure_mask'].shape[1]), dtype=torch.float32)
                    ], dim=0)
                    padded_proc_mask.append(padded_mask)
            else:
                padded_proc_data.append(proc_data[i])
                padded_proc_delta_time.append(proc_delta_time[i])
                if self.use_mask:
                    padded_proc_mask.append(batch[i]['procedure_mask'])
        
        batch_data['procedure_data'] = torch.stack(padded_proc_data)
        batch_data['procedure_delta_time'] = torch.stack(padded_proc_delta_time)
        batch_data['procedure_lengths'] = torch.tensor(proc_lengths, dtype=torch.long)
        if self.use_mask:
            batch_data['procedure_mask'] = torch.stack(padded_proc_mask)
        
        # 放射学报告
        # 文本数据直接返回，不需要填充处理
        batch_data['radiology_texts'] = [item['radiology_text'] for item in batch]
        
        # 时间信息直接返回，模型处理时再根据需要处理变长序列
        rad_delta_time = [item['radiology_delta_time'] for item in batch]
        batch_data['radiology_delta_time'] = rad_delta_time
        batch_data['radiology_lengths'] = torch.tensor([len(times) for times in rad_delta_time], dtype=torch.long)
        
        return batch_data

    def _print_max_sequence_lengths(self):
        """打印各个模态时序数据的最大长度"""
        # 图表数据
        chart_lengths = []
        for adm_id in self.admission_ids:
            if adm_id in self.chartevents_dict:
                chart_lengths.append(len(self.chartevents_dict[adm_id]['delta_time']))
        
        # 实验室数据
        lab_lengths = []
        for adm_id in self.admission_ids:
            if adm_id in self.labevents_dict:
                lab_lengths.append(len(self.labevents_dict[adm_id]['delta_time']))
        
        # 处置数据
        procedure_lengths = []
        for adm_id in self.admission_ids:
            if adm_id in self.procedureevents_dict:
                procedure_lengths.append(len(self.procedureevents_dict[adm_id]['delta_time']))
        
        # 放射学报告
        radiology_lengths = []
        for adm_id in self.admission_ids:
            if adm_id in self.radiology_notes_dict:
                radiology_lengths.append(len(self.radiology_notes_dict[adm_id]['delta_time']))
        
        logger.info(f"\n{'-'*50}")
        logger.info(f"数据集 '{self.split}' 时序长度统计:")
        logger.info(f"Chart Events - 最大长度: {max(chart_lengths) if chart_lengths else 0}, 平均长度: {np.mean(chart_lengths) if chart_lengths else 0:.2f}")
        logger.info(f"Lab Events - 最大长度: {max(lab_lengths) if lab_lengths else 0}, 平均长度: {np.mean(lab_lengths) if lab_lengths else 0:.2f}")
        logger.info(f"Procedure Events - 最大长度: {max(procedure_lengths) if procedure_lengths else 0}, 平均长度: {np.mean(procedure_lengths) if procedure_lengths else 0:.2f}")
        logger.info(f"Radiology Reports - 最大长度: {max(radiology_lengths) if radiology_lengths else 0}, 平均长度: {np.mean(radiology_lengths) if radiology_lengths else 0:.2f}")
        logger.info(f"{'-'*50}\n")

# 在文件末尾添加测试代码
if __name__ == "__main__":
    import torch
    from torch.utils.data import DataLoader
    import logging
    
    # 配置基本的日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(message)s',
        handlers=[
            logging.FileHandler("dataset_test.log"),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger()
    
    # 数据目录路径
    data_dir = "/ssd/zch/mimic_iv_exp/1project/data/mimic4/processed_mimic4_data_hour"  # 请修改为实际的数据路径
    
    logger.info("=========== 开始测试MultimodalMIMIC4Dataset ===========")
    
    # 创建训练数据集
    logger.info("\n加载训练集...")
    train_dataset = MultimodalMIMIC4Dataset(data_dir, split='train', normalize=True, use_mask=True)
    
    # 创建数据加载器
    batch_size = 16
    logger.info(f"\n创建DataLoader (batch_size={batch_size})...")
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=train_dataset.collate_fn,
        num_workers=0
    )
    
    # 显示数据集基本信息
    logger.info(f"\n训练集大小: {len(train_dataset)}")
    
    # 获取特征维度
    feature_dims = train_dataset.get_feature_dims()
    logger.info("\n特征维度:")
    for key, dim in feature_dims.items():
        logger.info(f"  - {key}: {dim}")
    
    # 获取一个批次的数据并检查
    logger.info("\n获取一个批次数据...")
    for batch in train_loader:
        logger.info("\n========== 批处理数据检查 ==========")
        
        # 检查批次大小
        logger.info(f"批次大小: {len(batch['admission_ids'])}")
        
        # 检查各模态数据形状
        logger.info("\n各模态数据形状:")
        logger.info(f"人口统计学数据: {batch['demographic_data'].shape}")
        if 'demographic_mask' in batch:
            logger.info(f"人口统计学掩码: {batch['demographic_mask'].shape}")
        
        logger.info(f"图表数据: {batch['chart_data'].shape}")
        logger.info(f"图表时间: {batch['chart_delta_time'].shape}")
        
        logger.info(f"实验室数据: {batch['lab_data'].shape}")
        logger.info(f"实验室时间: {batch['lab_delta_time'].shape}")
        
        logger.info(f"处置数据: {batch['procedure_data'].shape}")
        logger.info(f"处置时间: {batch['procedure_delta_time'].shape}")
        
        # 放射学数据
        logger.info(f"放射学文本数量: {len(batch['radiology_texts'])}")
        logger.info(f"放射学时间数量: {len(batch['radiology_delta_time'])}")
        
        # 查看第一个样本的放射学文本
        if len(batch['radiology_texts']) > 0:
            first_sample_text = batch['radiology_texts'][0]
            if len(first_sample_text) > 0:
                logger.info("\n放射学文本示例 (前100字符):")
                logger.info(first_sample_text[0][:100] + "..." if len(first_sample_text[0]) > 100 else first_sample_text[0])
        
        # 查看缺失率
        if 'demographic_mask' in batch:
            demo_missing = 1 - batch['demographic_mask'].float().mean().item()
            logger.info(f"\n人口统计学数据缺失率: {demo_missing:.2f}")
        
        if 'chart_mask' in batch:
            chart_missing = 1 - batch['chart_mask'].float().mean().item()
            logger.info(f"图表数据缺失率: {chart_missing:.2f}")
        
        if 'lab_mask' in batch:
            lab_missing = 1 - batch['lab_mask'].float().mean().item()
            logger.info(f"实验室数据缺失率: {lab_missing:.2f}")
        
        if 'procedure_mask' in batch:
            proc_missing = 1 - batch['procedure_mask'].float().mean().item()
            logger.info(f"处置数据缺失率: {proc_missing:.2f}")
        
        # 只查看第一个批次
        break
    
    # 测试批处理时间
    logger.info("\n========== 测试批处理时间 ==========")
    num_batches = 10  # 测试10个批次的平均时间
    total_time = 0
    
    logger.info(f"测试{num_batches}个批次的平均加载时间...")
    
    for i, _ in enumerate(train_loader):
        if i >= num_batches:
            break
            
        start_time = time.time()
        batch = next(iter(train_loader))
        batch_time = time.time() - start_time
        
        total_time += batch_time
        logger.info(f"批次 {i+1}/{num_batches} 加载时间: {batch_time:.4f}秒")
    
    avg_time = total_time / num_batches
    logger.info(f"\n平均批次加载时间: {avg_time:.4f}秒")
    logger.info(f"每个样本平均加载时间: {avg_time/batch_size:.4f}秒")
    
    logger.info("\n=========== MultimodalMIMIC4Dataset测试完成 ===========")
