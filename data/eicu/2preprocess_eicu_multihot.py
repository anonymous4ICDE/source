
import csv
import os
import sys
import gzip

import math
import numpy as np


from utils import create_directory, dump_pickle, raw_data_path, processed_data_path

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
        self.icu_id = icu_id  # str
        self.admission_id = admission_id  # str
        self.patient_id = patient_id  # str
        self.icu_duration = icu_duration  # int
        self.hospital_id = hospital_id  # int
        self.mortality = mortality  # bool, end of icu stay mortality
        self.readmission = readmission  # bool, 15-day icu readmission
        self.age = age  # int
        self.gender = gender  # str
        self.ethnicity = ethnicity  # str

        # list of tuples (timestamp in min (int), type (str), list of codes (str))
        self.diagnosis = []
        self.treatment = []
        self.medication = []

        # (list of types (str), list of codes (str))
        self.trajectory = []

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
        self.lab = []  # (timestamp in min (int), list of (item_id, value))
        self.labvectors_data = None          # numpy array, shape: (time_steps, num_lab_items)
        self.labvectors_mask = None          # numpy array, shape: (time_steps, num_lab_items)
        self.labvectors_feature_names = None # list of str
        self.labvectors_length = None        # int
        self.labvectors_delta_time = None    # numpy array, shape: (time_steps,), 单位：小时
        
        # ========== Apacheapsvar 模态 (静态) ==========
        self.apacheapsvar = None             # 原始apache数据（process_apacheapsvar设置）
        self.apacheapsvar_data = None        # numpy array, shape: (num_features,)
        self.apacheapsvar_mask = None        # numpy array, shape: (num_features,)
        self.apacheapsvar_feature_names = None  # list of str

    def __repr__(self):
        return f"ICU ID-{self.icu_id} ({self.icu_duration} min): " \
               f"mortality-{self.mortality}, " \
               f"readmission-{self.readmission}"

APACHEAPSVAR = [
    "intubated",
    "vent",
    "dialysis",
    "eyes",
    "motor",
    "verbal",
    "meds",
    "urine",
    "wbc",
    "temperature",
    "respiratoryrate",
    "sodium",
    "heartrate",
    "meanbp",
    "ph",
    "hematocrit",
    "creatinine",
    "albumin",
    "pao2",
    "pco2",
    "bun",
    "glucose",
    "bilirubin",
    "fio2",
]

APACHEAPSVAR_NCAT = {
    "intubated": 2,  # 二分类: 0=No, 1=Yes
    "vent": 2,       # 二分类: 0=No, 1=Yes
    "dialysis": 2,   # 二分类: 0=No, 1=Yes
    "eyes": 4,       # GCS评分: 1-4
    "motor": 6,      # GCS评分: 1-6
    "verbal": 5,     # GCS评分: 1-5
    "meds": 2,       # 二分类: 0=No, 1=Yes
}

APACHEAPSVAR_CATEGORY = [
    "intubated",
    "vent",
    "dialysis",
    "eyes",
    "motor",
    "verbal",
    "meds",
]


def process_patient(infile, icu_stay_dict):
    inff = gzip.open(infile, "rt")
    count = 0
    admission_dict = {}
    for line in csv.DictReader(inff):
        if count % 10000 == 0:
            sys.stdout.write("%d\r" % count)
            sys.stdout.flush()

        icu_id = line["patientunitstayid"]
        icu_timestamp = -int(line["hospitaladmitoffset"])  # w.r.t. hospital admission
        admission_id = line["patienthealthsystemstayid"]

        if admission_id not in admission_dict:
            admission_dict[admission_id] = []
        admission_dict[admission_id].append((icu_timestamp, icu_id)) # 一次admission里面有多个ICU stay可能

    inff.close()
    print("")

    admission_dict_sorted = {}
    for admission_id, time_icu_tuples in admission_dict.items():
        admission_dict_sorted[admission_id] = sorted(time_icu_tuples) # 对多个admission排序

    icu_readmission_dict = {}
    next_icu_id_dict = {}
    for admission_id, time_icu_tuples in admission_dict_sorted.items():
        for idx, time_icu_tuple in enumerate(time_icu_tuples[:-1]):
            curr_icu_timestamp = time_icu_tuple[0]
            curr_icu_id = time_icu_tuple[1]
            next_icu_timestamp = time_icu_tuples[idx + 1][0]
            next_icu_id = time_icu_tuples[idx + 1][1]
            if next_icu_timestamp - curr_icu_timestamp <= 30 * 24 * 60: # 30天
                # re-admitted to ICU within 15 days
                icu_readmission_dict[curr_icu_id] = True
                next_icu_id_dict[curr_icu_id] = next_icu_id
            else:
                icu_readmission_dict[curr_icu_id] = False
                next_icu_id_dict[curr_icu_id] = ""
        last_icu_id = time_icu_tuples[-1][1]
        icu_readmission_dict[last_icu_id] = False
        next_icu_id_dict[last_icu_id] = ""

    excluded_icu_duration = 0
    excluded_age = 0

    inff = gzip.open(infile, "rt")
    count = 0
    for line in csv.DictReader(inff):
        if count % 10000 == 0:
            sys.stdout.write("%d\r" % count)
            sys.stdout.flush()

        icu_id = line["patientunitstayid"]
        admission_id = line["patienthealthsystemstayid"]
        patient_id = line["uniquepid"]
        icu_duration = int(line["unitdischargeoffset"])
        # exclude: icu duration > 10 days or < 12 hours
        if (icu_duration > 10 * 24 * 60) or (icu_duration < 12 * 60):
            excluded_icu_duration += 1
            continue
        hospital_id = line["hospitalid"]
        age = line["age"]
        try:
            age = int(age)
        # exclude: cohort age < 18, > 89, or unknown
        except ValueError:
            assert age in ["> 89", ""]
            excluded_age += 1
            continue
        if age < 18:
            excluded_age += 1
            continue
        discharge_status = line["unitdischargestatus"]
        mortality = True if discharge_status == "Expired" else False
        readmission = icu_readmission_dict[icu_id]
        gender = line["gender"]
        ethnicity = line["ethnicity"]

        icu_stay = eICUData(
            icu_id=icu_id,
            admission_id=admission_id,
            patient_id=patient_id,
            icu_duration=icu_duration,
            hospital_id=hospital_id,
            mortality=mortality,
            readmission=readmission,
            age=age,
            gender=gender,
            ethnicity=ethnicity
        )

        if icu_stay in icu_stay_dict:
            print("Duplicate ICU ID!")
            sys.exit(0)
        icu_stay_dict[icu_id] = icu_stay

        count += 1
    inff.close()
    print("")
    print("ICU stays excluded due to icu duration: %d" % excluded_icu_duration)
    print("ICU stays excluded due to age: %d" % excluded_age)
    print("ICU stays included: %d" % len(icu_stay_dict))
    
    # 统计mortality和readmission的正样本率
    mortality_count = sum(1 for stay in icu_stay_dict.values() if stay.mortality)
    readmission_count = sum(1 for stay in icu_stay_dict.values() if stay.readmission)
    total_count = len(icu_stay_dict)
    
    if total_count > 0:
        mortality_rate = mortality_count / total_count * 100
        readmission_rate = readmission_count / total_count * 100
        print("Mortality positive rate: %d/%d (%.2f%%)" % (mortality_count, total_count, mortality_rate))
        print("Readmission positive rate: %d/%d (%.2f%%)" % (readmission_count, total_count, readmission_rate))

    return icu_stay_dict


def post_process_demographic(icu_stay_dict):
    """
    处理人口统计学数据，构造向量、mask和feature_names
    """
    print("\n" + "="*60)
    print("Processing demographic data")
    print("="*60)
    
    # Gender和ethnicity的编码映射
    gender_map = {'Female': 0, 'Male': 1, 'Other': 2, 'Unknown': 3, '': 3}
    ethnicity_map = {
        'African American': 0,
        'Asian': 1,
        'Caucasian': 2,
        'Hispanic': 3,
        'Native American': 4,
        'Other/Unknown': 5,
        '': 5
    }
    
    # 统计age范围用于归一化（可选）
    ages = [stay.age for stay in icu_stay_dict.values()]
    age_mean = np.mean(ages)
    age_std = np.std(ages)
    print(f"Age statistics: mean={age_mean:.2f}, std={age_std:.2f}, min={min(ages)}, max={max(ages)}")
    
    # 统计gender和ethnicity分布
    gender_counts = {}
    ethnicity_counts = {}
    
    for icu_id, icu_stay in icu_stay_dict.items():
        # 归一化age（z-score标准化）
        age_normalized = (float(icu_stay.age) - age_mean) / (age_std + 1e-8)
        
        # 编码gender
        gender_encoded = gender_map.get(icu_stay.gender, 3)
        gender_name = icu_stay.gender if icu_stay.gender else 'Unknown'
        gender_counts[gender_name] = gender_counts.get(gender_name, 0) + 1
        # gender mask: Unknown(3)标记为缺失
        gender_mask = 0.0 if gender_encoded == 3 else 1.0
        
        # 编码ethnicity
        ethnicity_encoded = ethnicity_map.get(icu_stay.ethnicity, 5)
        ethnicity_name = icu_stay.ethnicity if icu_stay.ethnicity else 'Other/Unknown'
        ethnicity_counts[ethnicity_name] = ethnicity_counts.get(ethnicity_name, 0) + 1
        # ethnicity mask: Other/Unknown(5)标记为缺失
        ethnicity_mask = 0.0 if ethnicity_encoded == 5 else 1.0
        
        # 构造data向量 [age_normalized, gender, ethnicity]
        icu_stay.demographic_data = np.array([
            age_normalized, 
            float(gender_encoded), 
            float(ethnicity_encoded)
        ], dtype=np.float32)
        
        # 构造mask（age总是存在，gender/ethnicity根据是否unknown决定）
        icu_stay.demographic_mask = np.array([
            1.0,  # age总是存在
            gender_mask,
            ethnicity_mask
        ], dtype=np.float32)
        
        # 构造feature_names
        icu_stay.demographic_feature_names = ['age', gender_name, ethnicity_name]
    
    print(f"\nGender distribution:")
    for gender, count in sorted(gender_counts.items(), key=lambda x: -x[1]):
        print(f"  {gender}: {count} ({count/len(icu_stay_dict)*100:.2f}%)")
    
    print(f"\nEthnicity distribution:")
    for ethnicity, count in sorted(ethnicity_counts.items(), key=lambda x: -x[1]):
        print(f"  {ethnicity}: {count} ({count/len(icu_stay_dict)*100:.2f}%)")
    
    print(f"\nDemographic processing completed!")
    print("="*60 + "\n")
    
    return icu_stay_dict


def process_diagnosis(infile, icu_stay_dict):
    inff = gzip.open(infile, "rt")
    count = 0
    missing_icu_id = 0
    out_of_icu_stay = 0
    for line in csv.DictReader(inff):
        if count % 10000 == 0:
            sys.stdout.write("%d\r" % count)
            sys.stdout.flush()

        icu_id = line["patientunitstayid"]
        timestamp = int(line["diagnosisoffset"])
        id = line["diagnosisstring"].lower().strip()

        if icu_id not in icu_stay_dict:
            missing_icu_id += 1
            continue

        if timestamp > icu_stay_dict[icu_id].icu_duration:
            out_of_icu_stay += 1
            continue
        
        # 跳过空字符串
        if not id:
            continue

        icu_stay_dict[icu_id].diagnosis.append((timestamp, "diagnosis", id))
        count += 1
    inff.close()

    print("")
    print("diagnosis without ICU ID: %d" % missing_icu_id)
    print("diagnosis out of ICU stay: %d" % out_of_icu_stay)

    return icu_stay_dict


def post_process_diagnosis(icu_stay_dict):
    for icu_id, icu_stay in icu_stay_dict.items():
        icu_stay.diagnosis = sorted(icu_stay.diagnosis)
    return icu_stay_dict


def process_treatment(infile, icu_stay_dict):
    inff = gzip.open(infile, "rt")
    count = 0
    missing_icu_id = 0
    out_of_icu_stay = 0
    for line in csv.DictReader(inff):
        if count % 10000 == 0:
            sys.stdout.write("%d\r" % count)
            sys.stdout.flush()

        icu_id = line["patientunitstayid"]
        timestamp = int(line["treatmentoffset"])
        id = line["treatmentstring"].lower().strip()

        if icu_id not in icu_stay_dict:
            missing_icu_id += 1
            continue

        if timestamp > icu_stay_dict[icu_id].icu_duration:
            out_of_icu_stay += 1
            continue
        
        # 跳过空字符串
        if not id:
            continue

        icu_stay_dict[icu_id].treatment.append((timestamp, "treatment", id))
        count += 1
    inff.close()

    print("")
    print("treatment without ICU ID: %d" % missing_icu_id)
    print("treatment out of ICU stay: %d" % out_of_icu_stay)

    return icu_stay_dict


def post_process_treatment(icu_stay_dict):
    for icu_id, icu_stay in icu_stay_dict.items():
        icu_stay.treatment = sorted(icu_stay.treatment)
    return icu_stay_dict


def process_medication(infile, icu_stay_dict):
    inff = gzip.open(infile, "rt")
    count = 0
    missing_icu_id = 0
    out_of_icu_stay = 0
    for line in csv.DictReader(inff):
        if count % 10000 == 0:
            sys.stdout.write("%d\r" % count)
            sys.stdout.flush()

        icu_id = line["patientunitstayid"]
        timestamp = int(line["drugstartoffset"])
        id = line["drugname"].lower().strip()

        if icu_id not in icu_stay_dict:
            missing_icu_id += 1
            continue

        if timestamp > icu_stay_dict[icu_id].icu_duration:
            out_of_icu_stay += 1
            continue
        
        # 跳过空字符串
        if not id:
            continue

        icu_stay_dict[icu_id].medication.append((timestamp, "medication", id))
        count += 1
    inff.close()

    print("")
    print("medication without ICU ID: %d" % missing_icu_id)
    print("medication out of ICU stay: %d" % out_of_icu_stay)

    return icu_stay_dict


def post_process_medication(icu_stay_dict):
    for icu_id, icu_stay in icu_stay_dict.items():
        icu_stay.medication = sorted(icu_stay.medication)
    return icu_stay_dict


def post_process_codes(icu_stay_dict, max_len=50):
    max_cut = 0
    ret_icu_stay_dict = {}
    for icu_id, icu_stay in icu_stay_dict.items():
        # merge codes
        merged = sorted(
            icu_stay.diagnosis +
            icu_stay.treatment +
            icu_stay.medication
        )
        timestamps = [math.ceil((item[0] + 1e-6) / 60) for item in merged]  # min -> hour
        timestamps = [t if t > 0 else 1 for t in timestamps]  # resolve negative timestamp
        types = [item[1] for item in merged]
        codes = [item[2] for item in merged]

        # make prediction at 12 hours
        num_valid_codes = sum([1 for t in timestamps if t <= 24]) # 24h内的数据预测
        types = types[:num_valid_codes]
        codes = codes[:num_valid_codes]
        if num_valid_codes > max_len:
            max_cut += 1
            types = types[-max_len:]
            codes = codes[-max_len:]

        icu_stay.trajectory = (types, codes)

        ret_icu_stay_dict[icu_id] = icu_stay

    print("ICU stays with max cut: %d" % max_cut)

    return ret_icu_stay_dict


def post_process_codes_multihot(icu_stay_dict, min_occurrence_rate=0.01, max_len=50):
    """
    将diagnosis、treatment和medication转换为multi-hot编码的时间序列
    
    Args:
        icu_stay_dict: ICU记录字典
        min_occurrence_rate: 最小出现率阈值（0-1之间），例如0.01表示至少1%的患者有该特征
        max_len: 最大时间步长度
    
    Returns:
        icu_stay_dict: 更新后的ICU记录字典
        code_mappings: 包含三个模态的code_to_index映射的字典
    """
    print(f"\n{'='*60}")
    print(f"Processing codes as multi-hot time series")
    print(f"Min occurrence rate: {min_occurrence_rate*100:.1f}%")
    print(f"{'='*60}\n")
    
    modalities = ['diagnosis', 'treatment', 'medication']
    code_mappings = {}
    
    # 对每个模态分别处理
    for modality in modalities:
        print(f"\n--- Processing {modality} ---")
        
        # Step 1: 统计每个code在多少患者中出现（患者级别）
        code_patient_count = {}
        for icu_id, icu_stay in icu_stay_dict.items():
            modality_data = getattr(icu_stay, modality)
            # 获取该患者该模态的所有唯一codes
            patient_codes = set([item[2] for item in modality_data])
            for code in patient_codes:
                code_patient_count[code] = code_patient_count.get(code, 0) + 1
        
        total_patients = len(icu_stay_dict)
        print(f"Total unique {modality} codes: {len(code_patient_count)}")
        
        # Step 2: 根据出现率过滤codes
        min_patient_count = int(total_patients * min_occurrence_rate)
        filtered_codes = {code: count for code, count in code_patient_count.items() 
                         if count >= min_patient_count}
        
        print(f"Codes after filtering (>={min_occurrence_rate*100:.1f}%): {len(filtered_codes)}")
        print(f"Filtered out: {len(code_patient_count) - len(filtered_codes)} codes")
        
        # Step 3: 构建code_to_index映射
        code_to_index = {code: idx for idx, code in enumerate(sorted(filtered_codes.keys()))}
        code_mappings[modality] = code_to_index
        
        # Step 4: 按时间步分组并转换为multi-hot向量
        max_cut = 0
        for icu_id, icu_stay in icu_stay_dict.items():
            modality_data = sorted(getattr(icu_stay, modality))
            
            # 按时间戳（小时）分组
            grouped = []
            for timestamp, mod_type, code in modality_data:
                timestamp_hour = math.ceil((timestamp + 1e-6) / 60)  # min -> hour
                
                # 处理负值时间戳：clip到1小时
                if timestamp_hour <= 0:
                    timestamp_hour = 1
                
                # 过滤24小时之外的数据
                if timestamp_hour > 24:
                    continue
                
                # 只保留过滤后的codes
                if code not in code_to_index:
                    continue
                
                # 按小时级别的时间戳分组
                if len(grouped) == 0:
                    grouped.append((timestamp_hour, [code]))
                elif grouped[-1][0] == timestamp_hour:
                    grouped[-1][1].append(code)
                else:
                    grouped.append((timestamp_hour, [code]))
            
            # 转换为multi-hot向量序列
            vectors = []
            delta_times = []
            for timestamp_hour, codes in grouped:
                vector = np.zeros(len(code_to_index), dtype=np.float32)
                for code in codes:
                    if code in code_to_index:  # 双重检查
                        vector[code_to_index[code]] = 1.0
                vectors.append(vector)
                delta_times.append(timestamp_hour)
            
            # 限制最大长度（保持时间戳和向量对应）
            if len(vectors) > max_len:
                vectors = vectors[-max_len:]
                delta_times = delta_times[-max_len:]
                max_cut += 1
            
            # 保存完整信息：data, mask, delta_time, length
            if len(vectors) > 0:
                data = np.array(vectors, dtype=np.float32)
                # mask与data相同（multi-hot中1表示该code存在）
                mask = data.copy()
                delta_time = np.array(delta_times, dtype=np.float32)
                length = len(vectors)
                
                # 保存到icu_stay
                setattr(icu_stay, f"{modality}_data", data)
                setattr(icu_stay, f"{modality}_mask", mask)
                setattr(icu_stay, f"{modality}_delta_time", delta_time)
                setattr(icu_stay, f"{modality}_length", length)
            else:
                # 如果没有有效数据，创建空占位符
                setattr(icu_stay, f"{modality}_data", np.zeros((0, len(code_to_index)), dtype=np.float32))
                setattr(icu_stay, f"{modality}_mask", np.zeros((0, len(code_to_index)), dtype=np.float32))
                setattr(icu_stay, f"{modality}_delta_time", np.zeros(0, dtype=np.float32))
                setattr(icu_stay, f"{modality}_length", 0)
        
        print(f"{modality.capitalize()} with max cut: {max_cut}")
        
        # 为所有患者设置feature_names（统一的codes列表）
        # 创建index到code的反向映射
        index_to_code = {idx: code for code, idx in code_to_index.items()}
        feature_names = [index_to_code[i] for i in range(len(code_to_index))]
        for icu_stay in icu_stay_dict.values():
            setattr(icu_stay, f"{modality}_feature_names", feature_names)
        
        # 统计向量序列长度分布
        lengths = []
        for icu_stay in icu_stay_dict.values():
            length = getattr(icu_stay, f"{modality}_length")
            lengths.append(length)
        
        print(f"Time steps statistics:")
        print(f"  Mean: {np.mean(lengths):.2f}")
        print(f"  Median: {np.median(lengths):.2f}")
        print(f"  Min: {np.min(lengths)}")
        print(f"  Max: {np.max(lengths)}")
        print(f"  Empty sequences: {sum(1 for l in lengths if l == 0)}")
    
    print(f"\n{'='*60}")
    print(f"Multi-hot encoding completed!")
    print(f"{'='*60}\n")
    
    return icu_stay_dict, code_mappings


def process_lab(infile, icu_stay_dict):
    inff = open(infile, "r")
    count = 0
    missing_icu_id = 0
    out_of_icu_stay = 0
    for line in csv.DictReader(inff):
        if count % 10000 == 0:
            sys.stdout.write("%d\r" % count)
            sys.stdout.flush()

        icu_id = line["patientunitstayid"]
        timestamp = int(line["labresultoffset"])
        id = line["labname"]
        value = float(line["normalized_labresult"])

        if icu_id not in icu_stay_dict:
            missing_icu_id += 1
            continue

        if timestamp > icu_stay_dict[icu_id].icu_duration:
            out_of_icu_stay += 1
            continue

        icu_stay_dict[icu_id].lab.append((timestamp, "lab", (id, value)))
        count += 1

    inff.close()

    print("")
    print("lab without ICU ID: %d" % missing_icu_id)
    print("lab out of ICU stay: %d" % out_of_icu_stay)

    return icu_stay_dict


def post_process_lab(icu_stay_dict, max_len=50):
    # sort
    for icu_id, icu_stay in icu_stay_dict.items():
        icu_stay.lab = sorted(icu_stay.lab)

    itemid_to_index = {}
    for icu_id, icu_stay in icu_stay_dict.items():
        for timestamp, _, (itemid, valuenum) in icu_stay.lab:
            if itemid not in itemid_to_index:
                itemid_to_index[itemid] = len(itemid_to_index)

    # group by timestamp
    for icu_id, icu_stay in icu_stay_dict.items():
        # (timestamp, list of (item_id, value))
        grouped_lab = []
        for timestamp, _, (itemid, valuenum) in icu_stay.lab:
            # 转换为小时级别（与post_process_codes保持一致）
            timestamp_hour = math.ceil((timestamp + 1e-6) / 60)  # min -> hour
            
            # 处理负值时间戳：clip到1小时
            if timestamp_hour <= 0:
                timestamp_hour = 1
            
            # 过滤24小时之外的数据
            if timestamp_hour > 24:
                continue
            
            # 按小时级别的时间戳分组
            if len(grouped_lab) == 0:
                grouped_lab.append((timestamp_hour, [(itemid, valuenum)]))
            elif grouped_lab[-1][0] == timestamp_hour:
                grouped_lab[-1][1].append((itemid, valuenum))
            else:
                grouped_lab.append((timestamp_hour, [(itemid, valuenum)]))
        icu_stay.lab = grouped_lab

    # convert to numpy array with full information
    max_cut = 0
    # 创建index到itemid的反向映射（feature_names）
    index_to_itemid = {idx: itemid for itemid, idx in itemid_to_index.items()}
    feature_names = [index_to_itemid[i] for i in range(len(itemid_to_index))]
    
    for icu_id, icu_stay in icu_stay_dict.items():
        vectors = []
        delta_times = []
        vector = np.zeros(len(itemid_to_index), dtype=np.float32)
        
        for timestamp_hour, labevents in icu_stay.lab:
            for itemid, valuenum in labevents:
                vector[itemid_to_index[itemid]] = valuenum
            vectors.append(vector.copy())
            delta_times.append(timestamp_hour)
        
        if len(vectors) > max_len:
            vectors = vectors[-max_len:]
            delta_times = delta_times[-max_len:]
            max_cut += 1

        if len(vectors) > 0:
            data = np.array(vectors, dtype=np.float32)
            # mask：0表示缺失，非0表示存在
            mask = (data != 0).astype(np.float32)
            delta_time = np.array(delta_times, dtype=np.float32)
            length = len(vectors)
            
            # 保存完整信息
            icu_stay.labvectors_data = data
            icu_stay.labvectors_mask = mask
            icu_stay.labvectors_delta_time = delta_time
            icu_stay.labvectors_length = length
            icu_stay.labvectors_feature_names = feature_names
        else:
            # 空占位符
            icu_stay.labvectors_data = np.zeros((0, len(itemid_to_index)), dtype=np.float32)
            icu_stay.labvectors_mask = np.zeros((0, len(itemid_to_index)), dtype=np.float32)
            icu_stay.labvectors_delta_time = np.zeros(0, dtype=np.float32)
            icu_stay.labvectors_length = 0
            icu_stay.labvectors_feature_names = feature_names

    print("hosp_adm with max cut: %d" % max_cut)

    return icu_stay_dict, itemid_to_index


def process_apacheapsvar(infile, icu_stay_dict):
    inff = open(infile, "r")
    count = 0
    missing_icu_id = 0
    for line in csv.DictReader(inff):
        if count % 10000 == 0:
            sys.stdout.write("%d\r" % count)
            sys.stdout.flush()

        icu_id = line["patientunitstayid"]
        apacheapsvar = []
        for var in APACHEAPSVAR:
            value = float(line[var])
            if var in APACHEAPSVAR_NCAT:
                ncat = APACHEAPSVAR_NCAT[var]
                cat = int(value) - 1
                vec = [0.0] * ncat
                vec[cat] = 1.0
                apacheapsvar.extend(vec)
            else:
                apacheapsvar.append(value)
        apacheapsvar = np.array(apacheapsvar)

        if icu_id not in icu_stay_dict:
            missing_icu_id += 1
            continue

        icu_stay_dict[icu_id].apacheapsvar = apacheapsvar
        count += 1
    inff.close()

    print("")
    print("apacheapsvar without ICU ID: %d" % missing_icu_id)

    return icu_stay_dict


def post_process_apacheapsvar(icu_stay_dict):
    """
    处理apacheapsvar数据，构造data、mask和feature_names
    """
    print("\n" + "="*60)
    print("Processing apacheapsvar data")
    print("="*60)
    
    # apacheapsvar特征名（根据process_apacheapsvar中的处理逻辑）
    # 40维：包括one-hot编码的类别特征和数值特征
    feature_names = [
        'intubated_0', 'intubated_1',  # intubated (2维one-hot)
        'vent_0', 'vent_1',  # vent (2维one-hot)
        'dialysis_0', 'dialysis_1',  # dialysis (2维one-hot)
        'eyes_1', 'eyes_2', 'eyes_3', 'eyes_4',  # eyes (4维one-hot)
        'motor_1', 'motor_2', 'motor_3', 'motor_4', 'motor_5', 'motor_6',  # motor (6维one-hot)
        'verbal_1', 'verbal_2', 'verbal_3', 'verbal_4', 'verbal_5',  # verbal (5维one-hot)
        'meds_0', 'meds_1',  # meds (2维one-hot)
        'urine',  # 数值特征
        'wbc',  # 数值特征
        'temperature',  # 数值特征
        'respiratoryrate',  # 数值特征
        'sodium',  # 数值特征
        'heartrate',  # 数值特征
        'meanbp',  # 数值特征
        'ph',  # 数值特征
        'hematocrit',  # 数值特征
        'creatinine',  # 数值特征
        'albumin',  # 数值特征
        'pao2',  # 数值特征
        'pco2',  # 数值特征
        'bun',  # 数值特征
        'glucose',  # 数值特征
        'bilirubin',  # 数值特征
        'fio2'  # 数值特征
    ]
    
    for icu_id, icu_stay in icu_stay_dict.items():
        if icu_stay.apacheapsvar is not None:
            data = icu_stay.apacheapsvar.astype(np.float32)
            
            # mask：对于one-hot编码部分，检查是否全0；对于数值部分，检查是否为0
            # One-hot部分：intubated(0-1), vent(2-3), dialysis(4-5), eyes(6-9), motor(10-15), verbal(16-20), meds(21-22)
            # 数值部分：23-39 (17个特征)
            mask = np.zeros_like(data, dtype=np.float32)
            
            # Intubated (2维one-hot, 0-1)
            if data[0:2].sum() > 0:
                mask[0:2] = 1.0
            
            # Vent (2维one-hot, 2-3)
            if data[2:4].sum() > 0:
                mask[2:4] = 1.0
            
            # Dialysis (2维one-hot, 4-5)
            if data[4:6].sum() > 0:
                mask[4:6] = 1.0
            
            # Eyes (4维one-hot, 6-9)
            if data[6:10].sum() > 0:
                mask[6:10] = 1.0
            
            # Motor (6维one-hot, 10-15)
            if data[10:16].sum() > 0:
                mask[10:16] = 1.0
            
            # Verbal (5维one-hot, 16-20)
            if data[16:21].sum() > 0:
                mask[16:21] = 1.0
            
            # Meds (2维one-hot, 21-22)
            if data[21:23].sum() > 0:
                mask[21:23] = 1.0
            
            # 数值特征 (23-39)：非0表示存在
            mask[23:] = (data[23:] != 0).astype(np.float32)
            
            # 保存完整信息
            icu_stay.apacheapsvar_data = data
            icu_stay.apacheapsvar_mask = mask
            icu_stay.apacheapsvar_feature_names = feature_names
        else:
            # 创建空占位符（40维）
            icu_stay.apacheapsvar_data = np.zeros(40, dtype=np.float32)
            icu_stay.apacheapsvar_mask = np.zeros(40, dtype=np.float32)
            icu_stay.apacheapsvar_feature_names = feature_names
    
    # 统计有多少患者有apacheapsvar数据（mask求和>0表示至少有一个特征存在）
    count_with_data = sum(1 for stay in icu_stay_dict.values() if stay.apacheapsvar_mask.sum() > 0)
    print(f"Patients with apacheapsvar data: {count_with_data}/{len(icu_stay_dict)} ({count_with_data/len(icu_stay_dict)*100:.2f}%)")
    print(f"\nApacheapsvar processing completed!")
    print("="*60 + "\n")
    
    return icu_stay_dict


def main():
    # input_path = os.path.join(raw_data_path, "physionet.org/files/eicu-crd/2.0")
    # output_path = os.path.join(processed_data_path, "eicu")
    
    raw_data_path = "eICU" # "/data/zch/mimic_iv_exp/eicu-crd"
    processed_data_path = "processed_data"
    input_path = os.path.join(raw_data_path, "eicu-crd/2.0")
    output_path = os.path.join(processed_data_path, "eicu")
    

    create_directory(output_path)

    patient_file = input_path + "/patient.csv.gz"
    diagnosis_file = input_path + "/diagnosis.csv.gz"
    treatment_file = input_path + "/treatment.csv.gz"
    medication_file = input_path + "/medication.csv.gz"
    
    lab_file = output_path + "/lab_tmp.csv"
    apacheapsvar_file = output_path + "/apacheapsvar_tmp.csv"

    icu_stay_dict = {}
    print("Processing patient.csv")
    icu_stay_dict = process_patient(patient_file, icu_stay_dict)
    
    # 处理demographic数据
    icu_stay_dict = post_process_demographic(icu_stay_dict)

    print("Processing diagnosis.csv")
    icu_stay_dict = process_diagnosis(diagnosis_file, icu_stay_dict)
    print("Post-processing diagnosis")
    icu_stay_dict = post_process_diagnosis(icu_stay_dict)
    print("Processing treatment.csv")
    icu_stay_dict = process_treatment(treatment_file, icu_stay_dict)
    print("Post-processing treatment")
    icu_stay_dict = post_process_treatment(icu_stay_dict)
    print("Processing medication.csv")
    icu_stay_dict = process_medication(medication_file, icu_stay_dict)
    print("Post-processing medication")
    icu_stay_dict = post_process_medication(icu_stay_dict)
    # icu_stay_dict = post_process_codes(icu_stay_dict)
    
    # 新增：将diagnosis、treatment、medication转换为multi-hot时间序列
    print("\nPost-processing codes as multi-hot time series")
    # 可以通过参数调整最小出现率阈值，例如0.01 (1%), 0.05 (5%), 0.001 (0.1%)
    icu_stay_dict, code_mappings = post_process_codes_multihot(
        icu_stay_dict, 
        min_occurrence_rate=0.01,  # 1%阈值
        max_len=50
    )
    
    print("Processing lab.csv")
    icu_stay_dict = process_lab(lab_file, icu_stay_dict)
    print("Post-processing lab")
    icu_stay_dict, itemid_to_index = post_process_lab(icu_stay_dict)
    print("Processing apacheapsvar.csv")
    icu_stay_dict = process_apacheapsvar(apacheapsvar_file, icu_stay_dict)
    
    # 后处理apacheapsvar数据
    icu_stay_dict = post_process_apacheapsvar(icu_stay_dict)
    
    

    dump_pickle(icu_stay_dict, os.path.join(output_path, "icu_stay_dict.pkl"))
    
    # 保存lab特征名映射
    # 创建index到itemid的反向映射
    index_to_itemid = {idx: itemid for itemid, idx in itemid_to_index.items()}
    dump_pickle(index_to_itemid, os.path.join(output_path, "lab_feature_names.pkl"))
    print(f"Saved lab feature names mapping: {len(index_to_itemid)} lab items")
    
    # 保存diagnosis、treatment、medication的code映射
    for modality, code_to_index in code_mappings.items():
        # 创建index到code的反向映射
        index_to_code = {idx: code for code, idx in code_to_index.items()}
        dump_pickle(index_to_code, os.path.join(output_path, f"{modality}_feature_names.pkl"))
        print(f"Saved {modality} feature names mapping: {len(index_to_code)} codes")
    
    # 随机选择一个患者，打印详细信息
    print_random_patient_info(icu_stay_dict)


def print_random_patient_info(icu_stay_dict):
    """
    随机选择一个患者，打印其完整的预处理数据信息
    """
    import random
    
    print("\n" + "="*80)
    print("RANDOM PATIENT DATA INSPECTION")
    print("="*80 + "\n")
    
    # 随机选择一个患者
    icu_ids = list(icu_stay_dict.keys())
    # random_icu_id = random.choice(icu_ids)
    for i in [10,11]:
        random_icu_id = icu_ids[i]
        icu_stay = icu_stay_dict[random_icu_id]
        
        print(f"📋 Basic Information:")
        print(f"  ICU ID: {icu_stay.icu_id}")
        print(f"  Admission ID: {icu_stay.admission_id}")
        print(f"  Patient ID: {icu_stay.patient_id}")
        print(f"  ICU Duration: {icu_stay.icu_duration} minutes ({icu_stay.icu_duration/60:.1f} hours)")
        print(f"  Hospital ID: {icu_stay.hospital_id}")
        print(f"  Mortality: {icu_stay.mortality}")
        print(f"  Readmission: {icu_stay.readmission}")
        print(f"  Age: {icu_stay.age}")
        print(f"  Gender: {icu_stay.gender}")
        print(f"  Ethnicity: {icu_stay.ethnicity}")
        
        print(f"\n{'='*80}")
        print("1️⃣  DEMOGRAPHIC (Static)")
        print("="*80)
        if icu_stay.demographic_data is not None:
            print(f"  Shape: {icu_stay.demographic_data.shape}")
            print(f"  Data: {icu_stay.demographic_data}")
            print(f"  Mask: {icu_stay.demographic_mask}")
            print(f"  Feature Names: {icu_stay.demographic_feature_names}")
            print(f"  Missing Features: {3 - icu_stay.demographic_mask.sum():.0f}/3")
        else:
            print("  No data")
        
        print(f"\n{'='*80}")
        print("2️⃣  DIAGNOSIS (Temporal, Multi-hot)")
        print("="*80)
        if icu_stay.diagnosis_data is not None and icu_stay.diagnosis_length > 0:
            print(f"  Shape: {icu_stay.diagnosis_data.shape}")
            print(f"  Length: {icu_stay.diagnosis_length} time steps")
            print(f"  Delta Time Range: {icu_stay.diagnosis_delta_time[0]:.1f}h - {icu_stay.diagnosis_delta_time[-1]:.1f}h")
            print(f"  Total Feature Dims: {len(icu_stay.diagnosis_feature_names)}")
            
            # 第一个时间步
            print(f"\n  First Time Step (t={icu_stay.diagnosis_delta_time[0]:.1f}h):")
            first_step = icu_stay.diagnosis_data[0]
            active_indices = np.where(first_step > 0)[0]
            print(f"    Active codes: {len(active_indices)}")
            if len(active_indices) > 0:
                print(f"    Active code indices: {active_indices[:10].tolist()}{'...' if len(active_indices) > 10 else ''}")
                print(f"    Active code names:")
                for idx in active_indices[:5]:
                    code_name = icu_stay.diagnosis_feature_names[idx]
                    if code_name == '' or code_name is None:
                        print(f"      [{idx}] <EMPTY_STRING>")
                    else:
                        print(f"      [{idx}] '{code_name}'")
                if len(active_indices) > 5:
                    print(f"      ... and {len(active_indices)-5} more")
            
            # Mask统计（按时间步求和）
            mask_per_timestep = icu_stay.diagnosis_mask.sum(axis=1)  # 每个时间步有多少个active codes
            print(f"\n  Mask Statistics (codes per timestep):")
            print(f"    Mean: {mask_per_timestep.mean():.2f}")
            print(f"    Min: {mask_per_timestep.min():.0f}, Max: {mask_per_timestep.max():.0f}")
            print(f"    Per timestep: {mask_per_timestep.tolist()}")
        else:
            print("  No data (empty sequence)")
        
        print(f"\n{'='*80}")
        print("3️⃣  TREATMENT (Temporal, Multi-hot)")
        print("="*80)
        if icu_stay.treatment_data is not None and icu_stay.treatment_length > 0:
            print(f"  Shape: {icu_stay.treatment_data.shape}")
            print(f"  Length: {icu_stay.treatment_length} time steps")
            print(f"  Delta Time Range: {icu_stay.treatment_delta_time[0]:.1f}h - {icu_stay.treatment_delta_time[-1]:.1f}h")
            print(f"  Total Feature Dims: {len(icu_stay.treatment_feature_names)}")
            
            # 第一个时间步
            print(f"\n  First Time Step (t={icu_stay.treatment_delta_time[0]:.1f}h):")
            first_step = icu_stay.treatment_data[0]
            active_indices = np.where(first_step > 0)[0]
            print(f"    Active codes: {len(active_indices)}")
            if len(active_indices) > 0:
                print(f"    Active code names:")
                for idx in active_indices[:5]:
                    code_name = icu_stay.treatment_feature_names[idx]
                    if code_name == '' or code_name is None:
                        print(f"      [{idx}] <EMPTY_STRING>")
                    else:
                        print(f"      [{idx}] '{code_name}'")
                if len(active_indices) > 5:
                    print(f"      ... and {len(active_indices)-5} more")
            
            # Mask统计
            mask_per_timestep = icu_stay.treatment_mask.sum(axis=1)
            print(f"\n  Mask Statistics (codes per timestep):")
            print(f"    Mean: {mask_per_timestep.mean():.2f}")
            print(f"    Per timestep: {mask_per_timestep.tolist()}")
        else:
            print("  No data (empty sequence)")
        
        print(f"\n{'='*80}")
        print("4️⃣  MEDICATION (Temporal, Multi-hot)")
        print("="*80)
        if icu_stay.medication_data is not None and icu_stay.medication_length > 0:
            print(f"  Shape: {icu_stay.medication_data.shape}")
            print(f"  Length: {icu_stay.medication_length} time steps")
            print(f"  Delta Time Range: {icu_stay.medication_delta_time[0]:.1f}h - {icu_stay.medication_delta_time[-1]:.1f}h")
            print(f"  Total Feature Dims: {len(icu_stay.medication_feature_names)}")
            
            # 第一个时间步
            print(f"\n  First Time Step (t={icu_stay.medication_delta_time[0]:.1f}h):")
            first_step = icu_stay.medication_data[0]
            active_indices = np.where(first_step > 0)[0]
            print(f"    Active codes: {len(active_indices)}")
            if len(active_indices) > 0:
                print(f"    Active code names:")
                for idx in active_indices[:5]:
                    code_name = icu_stay.medication_feature_names[idx]
                    if code_name == '' or code_name is None:
                        print(f"      [{idx}] <EMPTY_STRING>")
                    else:
                        print(f"      [{idx}] '{code_name}'")
                if len(active_indices) > 5:
                    print(f"      ... and {len(active_indices)-5} more")
            
            # Mask统计
            mask_per_timestep = icu_stay.medication_mask.sum(axis=1)
            print(f"\n  Mask Statistics (codes per timestep):")
            print(f"    Mean: {mask_per_timestep.mean():.2f}")
            print(f"    Per timestep: {mask_per_timestep.tolist()}")
        else:
            print("  No data (empty sequence)")
        
        print(f"\n{'='*80}")
        print("5️⃣  LAB (Temporal, Numerical)")
        print("="*80)
        if icu_stay.labvectors_data is not None and icu_stay.labvectors_length > 0:
            print(f"  Shape: {icu_stay.labvectors_data.shape}")
            print(f"  Length: {icu_stay.labvectors_length} time steps")
            print(f"  Delta Time Range: {icu_stay.labvectors_delta_time[0]:.1f}h - {icu_stay.labvectors_delta_time[-1]:.1f}h")
            print(f"  Total Lab Items: {len(icu_stay.labvectors_feature_names)}")
            
            # 第一个时间步
            print(f"\n  First Time Step (t={icu_stay.labvectors_delta_time[0]:.1f}h):")
            first_step = icu_stay.labvectors_data[0]
            first_mask = icu_stay.labvectors_mask[0]
            measured_indices = np.where(first_mask > 0)[0]
            print(f"    Measured items: {len(measured_indices)}/{len(icu_stay.labvectors_feature_names)}")
            if len(measured_indices) > 0:
                print(f"    Sample measurements:")
                for idx in measured_indices[:5]:
                    print(f"      {icu_stay.labvectors_feature_names[idx]}: {first_step[idx]:.2f}")
                if len(measured_indices) > 5:
                    print(f"      ... and {len(measured_indices)-5} more")
            
            # Mask统计（按时间步求和）
            mask_per_timestep = icu_stay.labvectors_mask.sum(axis=1)
            print(f"\n  Mask Statistics (measured items per timestep):")
            print(f"    Mean: {mask_per_timestep.mean():.2f}")
            print(f"    Min: {mask_per_timestep.min():.0f}, Max: {mask_per_timestep.max():.0f}")
            print(f"    Per timestep: {mask_per_timestep.tolist()}")
        else:
            print("  No data (empty sequence)")
        
        print(f"\n{'='*80}")
        print("6️⃣  APACHEAPSVAR (Static)")
        print("="*80)
        if icu_stay.apacheapsvar_data is not None:
            print(f"  Shape: {icu_stay.apacheapsvar_data.shape}")
            print(f"  Total Features: {len(icu_stay.apacheapsvar_feature_names)}")
            
            # One-hot部分（更新后的40维结构）
            print(f"\n  One-hot Features:")
            print(f"    Intubated (0-1): {icu_stay.apacheapsvar_data[0:2]} | Mask: {icu_stay.apacheapsvar_mask[0:2]}")
            print(f"    Vent (2-3): {icu_stay.apacheapsvar_data[2:4]} | Mask: {icu_stay.apacheapsvar_mask[2:4]}")
            print(f"    Dialysis (4-5): {icu_stay.apacheapsvar_data[4:6]} | Mask: {icu_stay.apacheapsvar_mask[4:6]}")
            print(f"    Eyes (6-9): {icu_stay.apacheapsvar_data[6:10]} | Mask: {icu_stay.apacheapsvar_mask[6:10]}")
            print(f"    Motor (10-15): {icu_stay.apacheapsvar_data[10:16]} | Mask: {icu_stay.apacheapsvar_mask[10:16]}")
            print(f"    Verbal (16-20): {icu_stay.apacheapsvar_data[16:21]} | Mask: {icu_stay.apacheapsvar_mask[16:21]}")
            print(f"    Meds (21-22): {icu_stay.apacheapsvar_data[21:23]} | Mask: {icu_stay.apacheapsvar_mask[21:23]}")
            
            # 数值特征
            print(f"\n  Numerical Features (23-39):")
            numerical_mask = icu_stay.apacheapsvar_mask[23:]
            measured_indices = np.where(numerical_mask > 0)[0] + 23
            print(f"    Measured: {len(measured_indices)}/17")
            if len(measured_indices) > 0:
                print(f"    Sample values:")
                for idx in measured_indices[:5]:
                    print(f"      {icu_stay.apacheapsvar_feature_names[idx]}: {icu_stay.apacheapsvar_data[idx]:.2f}")
                if len(measured_indices) > 5:
                    print(f"      ... and {len(measured_indices)-5} more")
            
            # Mask总和
            total_mask_sum = icu_stay.apacheapsvar_mask.sum()
            print(f"\n  Total Mask Sum: {total_mask_sum:.0f}/{len(icu_stay.apacheapsvar_mask)}")
        else:
            print("  No data")
        
        print(f"\n{'='*80}")
        print("DATA INSPECTION COMPLETED")
        print("="*80 + "\n")


if __name__ == "__main__":
    main()
