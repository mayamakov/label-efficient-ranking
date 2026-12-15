import os, sys, math, json, csv, copy, random, pickle, shutil, concurrent.futures
from collections import defaultdict, Counter
from itertools import combinations
from typing import List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import lightgbm as lgb
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, pairwise_distances
from sklearn.tree import DecisionTreeRegressor, export_graphviz
from sklearn.decomposition import PCA
from scipy.stats import kendalltau
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib import cm
import seaborn as sns
import graphviz
from openpyxl import load_workbook
from openpyxl.styles import PatternFill
from openpyxl.formatting.rule import ColorScaleRule
from utils import FEATURE_COLS, align_feature_columns
import random
# internal imports
import doctor_heuristics
# from doctor_heuristics import (
#     doctor_decision_tree_1, doctor_decision_tree_2, doctor_decision_tree_3, doctor_decision_tree_4, doctor_decision_tree_5,
#     doctor_decision_tree_6, doctor_decision_tree_7, doctor_decision_tree_8, doctor_decision_tree_9, doctor_decision_tree_10
# )
from utils import get_patient_dict

FEATURE_COLS = [
    'age','risk',
    'rec1','rec2','rec3','rec4','rec5','rec6','rec7','rec8','rec9',
    'rec10','rec11','rec12','rec13','rec14','rec15','rec16','rec17','rec18',
    'rec19','rec20','rec21'
]

def align_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0.0
    if 'patient_num' not in df.columns:
        raise ValueError("DataFrame must contain 'patient_num'")
    return df[['patient_num'] + FEATURE_COLS].copy()

def rank_all_doctors_for_pairs(pairs, patient_df,PAIRS_ONLY):
    """
    Processes patient pairs using either Decision Trees or LLM.
    """

    # טעינה מפורשת של פונקציות ההחלטה
    doctor_decision_funcs = {}

    if PAIRS_ONLY:
        import patient_ranking_llm as _llm
        _llm.activate_as_doctor_heuristics()
        print("[Info] Activated Gemma-based heuristics.")
        # טעינה מהמודול שהוחלף
        import doctor_heuristics
        doctor_decision_funcs = {
            f'doctor{i}': getattr(doctor_heuristics, f'doctor_decision_tree_{i}')
            for i in range(1, 11)
        }
    else:
        print("[Info] Using original Decision Tree heuristics.")
        from doctor_heuristics import (
            doctor_decision_tree_1, doctor_decision_tree_2, doctor_decision_tree_3, 
            doctor_decision_tree_4, doctor_decision_tree_5, 
        doctor_decision_tree_6, 
            doctor_decision_tree_7, doctor_decision_tree_8, doctor_decision_tree_9, 
            doctor_decision_tree_10
        )
        doctor_decision_funcs = {
            'doctor1': doctor_decision_tree_1,
            'doctor2': doctor_decision_tree_2,
            'doctor3': doctor_decision_tree_3,
            'doctor4': doctor_decision_tree_4,
            'doctor5': doctor_decision_tree_5,
            'doctor6': doctor_decision_tree_6,
            'doctor7': doctor_decision_tree_7,
            'doctor8': doctor_decision_tree_8,
            'doctor9': doctor_decision_tree_9,
            'doctor10': doctor_decision_tree_10,
        }

    doctor_confidences = {f'doctor{i}_confidences': [] for i in range(1, 11)}


    # Helper function to determine preferred pair given a decision and the input pair

    def determine_preferred_pair(decision, numA, numB):
        if decision == "Patient 1":
            return (numA, numB)
        elif decision == "Patient 2":
            return (numB, numA)
        else:
            return (numA, numB)
    
    for (numA, numB) in pairs:

        numA, numB = int(numA), int(numB)

        try:
            p1 = get_patient_dict(numA, patient_df)
            p2 = get_patient_dict(numB, patient_df)
        except IndexError:
            print(f"Patient pair ({numA}, {numB}) not found in the DataFrame.")
            continue
    
        for idx in range(1, 11):
            doc_key = f'doctor{idx}'
            decision_func = doctor_decision_funcs[doc_key]
            decision, confidence = decision_func(p1, p2)
            if doctor_heuristics.is_tie(decision):
                confidence = 0   # revision: tie
            preferred_pair = determine_preferred_pair(decision, numA, numB)
            doctor_confidences[f'{doc_key}_confidences'].append((preferred_pair, confidence))
    
    return doctor_confidences

        # # DOC1
        # dec1, conf1 = doctor_decision_tree_1(p1, p2)
        # preferred_pair = determine_preferred_pair(dec1, numA, numB)
        # doctor_confidences['doctor1_confidences'].append((preferred_pair, conf1))

        # # DOC2
        # dec2, conf2 = doctor_decision_tree_2(p1, p2)
        # preferred_pair = determine_preferred_pair(dec2, numA, numB)
        # doctor_confidences['doctor2_confidences'].append((preferred_pair, conf2))

        # # DOC3
        # dec3, conf3 = doctor_decision_tree_3(p1, p2)
        # preferred_pair = determine_preferred_pair(dec3, numA, numB)
        # doctor_confidences['doctor3_confidences'].append((preferred_pair, conf3))

        # # DOC4
        # dec4, conf4 = doctor_decision_tree_4(p1, p2)
        # preferred_pair = determine_preferred_pair(dec4, numA, numB)
        # doctor_confidences['doctor4_confidences'].append((preferred_pair, conf4))

        # # DOC5
        # dec5, conf5 = doctor_decision_tree_5(p1, p2)
        # preferred_pair = determine_preferred_pair(dec5, numA, numB)
        # doctor_confidences['doctor5_confidences'].append((preferred_pair, conf5))

        # # DOC6
        # dec6, conf6 = doctor_decision_tree_6(p1, p2)
        # preferred_pair = determine_preferred_pair(dec6, numA, numB)
        # doctor_confidences['doctor6_confidences'].append((preferred_pair, conf6))

        # # DOC7
        # dec7, conf7 = doctor_decision_tree_7(p1, p2)
        # preferred_pair = determine_preferred_pair(dec7, numA, numB)
        # doctor_confidences['doctor7_confidences'].append((preferred_pair, conf7))

        # # DOC8
        # dec8, conf8 = doctor_decision_tree_8(p1, p2)
        # preferred_pair = determine_preferred_pair(dec8, numA, numB)
        # doctor_confidences['doctor8_confidences'].append((preferred_pair, conf8))

        # # DOC9
        # dec9, conf9 = doctor_decision_tree_9(p1, p2)
        # preferred_pair = determine_preferred_pair(dec9, numA, numB)
        # doctor_confidences['doctor9_confidences'].append((preferred_pair, conf9))

        # # DOC10
        # dec10, conf10 = doctor_decision_tree_10(p1, p2)
        # preferred_pair = determine_preferred_pair(dec10, numA, numB)
        # doctor_confidences['doctor10_confidences'].append((preferred_pair, conf10))


def rank_single_doctor_for_pairs(pairs, patient_df, doctor_name):
    """
    Runs a single doctor's decision tree for a list of patient pairs.
    Returns the pair ranked higher by the doctor, and the confidence.
    """
    from doctor_heuristics import (
        doctor_decision_tree_1, doctor_decision_tree_2, doctor_decision_tree_3, doctor_decision_tree_4, doctor_decision_tree_5, doctor_decision_tree_6, doctor_decision_tree_7, doctor_decision_tree_8, doctor_decision_tree_9, doctor_decision_tree_10)
    pairs = [(int(a), int(b)) for (a, b) in pairs]

    print('rank_single_doctor_for_pairs', doctor_name, len(pairs), sorted(pairs))
    results = []

    # New: simpler map without global lists
    doctor_map = {
        'doctor1': doctor_decision_tree_1,
        'doctor2': doctor_decision_tree_2,
        'doctor3': doctor_decision_tree_3,
        'doctor4': doctor_decision_tree_4,
        'doctor5': doctor_decision_tree_5,
        'doctor6': doctor_decision_tree_6,
        'doctor7': doctor_decision_tree_7,
        'doctor8': doctor_decision_tree_8,
        'doctor9': doctor_decision_tree_9,
        'doctor10': doctor_decision_tree_10,
    }

    if doctor_name not in doctor_map:
        print(f"Doctor {doctor_name} not found.")
        return results

    decision_func = doctor_map[doctor_name]

    for (numA, numB) in pairs:
        numA, numB = int(numA), int(numB)

        try:
            p1 = get_patient_dict(numA, patient_df)
            p2 = get_patient_dict(numB, patient_df)
        except IndexError:
            print(f"Patient pair ({numA}, {numB}) not found in the DataFrame.")
            continue

        decision, confidence = decision_func(p1, p2)

        if not isinstance(confidence, (int, float)):
            print(f"Invalid confidence type for pair ({numA}, {numB}): {confidence}")
            confidence = 0

        if decision == "Patient 1":
            preferred_pair = (numA, numB)
        elif decision == "Patient 2":
            preferred_pair = (numB, numA)
        else:
            preferred_pair = (numA, numB)
            confidence = 0   # revision: tie

        # Only keep pairs with meaningful confidence
        results.append((preferred_pair, confidence))

    return results

def _patient_dicts(patient_df):
    return {int(p): get_patient_dict(p, patient_df) for p in patient_df['patient_num'].unique()}


def _reference_ranking(doc_name, patients, P, pair_decisions):
    """
    Reference ranking over `patients` (revision, CMPBUP-D-26-00287).
      * Formula-based simulators (doctor6-10): sort by the patient-level
        utility that defines the pairwise rule (doctor_heuristics.utility_doctor).
      * Rule-based simulators (doctor1-5): Copeland score over all pairs inside
        `patients` (win = 1, tie = 0.5 to each).
    Remaining ties are broken by patient_num (ascending), so the ranking is
    deterministic and independent of processing order.
    Returns a list of (patient_num, score) sorted from highest priority down.
    """
    k = int(doc_name.replace("doctor", ""))
    patients = sorted(int(p) for p in patients)
    if k >= 6:
        keyed = [(p, doctor_heuristics.utility_doctor(k, P[p])) for p in patients]
        keyed.sort(key=lambda x: (tuple(-v for v in x[1]), x[0]))
        n = len(keyed)
        return [(p, float(n - i)) for i, (p, _) in enumerate(keyed)]
    pset = set(patients)
    score = {p: 0.0 for p in patients}
    for (w, l), conf in pair_decisions:
        if w in pset and l in pset:
            if conf == 0:            # tie
                score[w] += 0.5; score[l] += 0.5
            else:
                score[w] += 1.0
    return sorted(score.items(), key=lambda x: (-x[1], x[0]))


def compute_pairs_and_ranking_for_all_doctors(patient_df):
    """
    For each simulator, evaluate every unordered pair once.
    Revision: simulators are deterministic and order-consistent (checked by
    tests/check_simulators.py); ties are kept with confidence 0 and are
    excluded from training/evaluation pairs by split_pairs_train_test.
    Returns (overall_rankings, overall_pairs) where overall_pairs[doc] is a
    list of ((winner, loser), confidence); for ties the order is (lower id, higher id).
    """
    P = _patient_dicts(patient_df)
    all_patients = sorted(P)
    doctor_heuristics.calibrate_risk_scale([P[p]["risk"] for p in all_patients])
    overall_rankings, overall_pairs = {}, {}
    for k in range(1, 11):
        doc_name = f"doctor{k}"
        f = getattr(doctor_heuristics, f"doctor_decision_tree_{k}")
        print(f"[{doc_name}] Computing pairwise decisions ...")
        decisions = []
        for i, a in enumerate(all_patients):
            pa = P[a]
            for b in all_patients[i + 1:]:
                d, conf = f(pa, P[b])
                if d == "Patient 1":
                    decisions.append(((a, b), conf))
                elif d == "Patient 2":
                    decisions.append(((b, a), conf))
                else:
                    decisions.append(((a, b), 0))
        overall_pairs[doc_name] = decisions
        overall_rankings[doc_name] = _reference_ranking(doc_name, all_patients, P, decisions)
    return overall_rankings, overall_pairs


def split_pairs_train_test(overall_pairs, df_train, df_test):
    """
    Splits decided pairs into train/test (both patients in the same split).
    Revision: tied pairs (confidence 0) are excluded.
    """
    train_patients = set(int(x) for x in df_train['patient_num'].unique())
    test_patients = set(int(x) for x in df_test['patient_num'].unique())
    train_pairs, test_pairs = {}, {}
    for doc_name, pairs_list in overall_pairs.items():
        tr, te = [], []
        for (w, l), conf in pairs_list:
            if conf == 0:
                continue
            if w in train_patients and l in train_patients:
                tr.append(((w, l), conf))
            elif w in test_patients and l in test_patients:
                te.append(((w, l), conf))
        tr.sort(key=lambda x: x[1], reverse=True)
        te.sort(key=lambda x: x[1], reverse=True)
        train_pairs[doc_name], test_pairs[doc_name] = tr, te
    return train_pairs, test_pairs


def compute_train_test_rankings(overall_pairs, df_train, df_test, patient_df=None):
    """Reference rankings restricted to the train and test patients (see _reference_ranking)."""
    if patient_df is None:
        patient_df = pd.concat([df_train, df_test])
    P = _patient_dicts(patient_df)
    train_patients = [int(x) for x in df_train['patient_num'].unique()]
    test_patients = [int(x) for x in df_test['patient_num'].unique()]
    train_rankings, test_rankings = {}, {}
    for doc_name, pairs_list in overall_pairs.items():
        train_rankings[doc_name] = _reference_ranking(doc_name, train_patients, P, pairs_list)
        test_rankings[doc_name] = _reference_ranking(doc_name, test_patients, P, pairs_list)
    return train_rankings, test_rankings

def run_full_pipeline(patient_df, df_train, df_test):
    """
    Runs the entire pipeline and returns all outputs:
      overall_rankings, overall_pairs,
      all_train_pairs, all_test_pairs,
      train_rankings, test_rankings
    """
    print("[Pipeline] Computing overall rankings/pairs...")
    overall_rankings, overall_pairs = compute_pairs_and_ranking_for_all_doctors(patient_df)

    print("[Pipeline] Splitting pairs into train/test...")
    all_train_pairs, all_test_pairs = split_pairs_train_test(overall_pairs, df_train, df_test)

    print("[Pipeline] Computing train/test rankings separately...")
    train_rankings, test_rankings = compute_train_test_rankings(overall_pairs, df_train, df_test, patient_df)

    return overall_rankings, overall_pairs, all_train_pairs, all_test_pairs, train_rankings, test_rankings

## MAYA D - added a check here that the train-test split loaded here matches the df_train, df_test split in parameters
def create_ranking_if_doesnt_exist(rankings_file, patient_df, df_train, df_test):

    if os.path.exists(rankings_file):
        print(f"'{rankings_file}' found. Loading existing results...")
        with open(rankings_file, "rb") as f:
            saved_data = pickle.load(f)

        overall_rankings = saved_data["overall_rankings"]
        overall_pairs = saved_data["overall_pairs"]
        all_train_pairs = saved_data["all_train_pairs"]
        all_test_pairs = saved_data["all_test_pairs"]
        train_rankings = saved_data["train_rankings"]
        test_rankings = saved_data["test_rankings"]
# Check if patient IDs in saved train/test rankings match the provided ones function parameters
        doctor_check = 'doctor1' if train_rankings.get('doctor1') else 'doctor11'
        saved_train_patients = set([int(p[0]) for p in train_rankings[doctor_check]])
        saved_test_patients = set([int(p[0]) for p in test_rankings[doctor_check]])
        current_train_patients = set(df_train['patient_num'])
        current_test_patients = set(df_test['patient_num'])

        if saved_train_patients != current_train_patients or saved_test_patients != current_test_patients:
            raise ValueError("Mismatch between saved train/test splits and the ones provided.")
        return overall_rankings, overall_pairs, all_train_pairs, all_test_pairs, train_rankings, test_rankings
    else:
        print(f"'{rankings_file}' not found. Running the pipeline (this might be slow)...")
        # Run once
        (overall_rankings, overall_pairs,
        all_train_pairs, all_test_pairs,
        train_rankings, test_rankings) = run_full_pipeline(patient_df, df_train, df_test)

        # Save all objects in a dictionary
        saved_data = {
            "overall_rankings": overall_rankings,
            "overall_pairs": overall_pairs,
            "all_train_pairs": all_train_pairs,
            "all_test_pairs": all_test_pairs,
            "train_rankings": train_rankings,
            "test_rankings": test_rankings
        }

        with open(rankings_file, "wb") as f:
            pickle.dump(saved_data, f)

        print(f"Pipeline results saved to '{rankings_file}'.")
    return overall_rankings, overall_pairs, all_train_pairs, all_test_pairs, train_rankings, test_rankings

