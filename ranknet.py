from collections import defaultdict
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, Subset
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from utils import filter_patients_with_recs
from metrics import (
    pairwise_accuracy,
    calc_auc,
    evaluate_ranking_metrics_for_doctor, pairwise_accuracy_weighted, calc_auc_weighted

    
)
from config import batch_size


FEATURE_COLS = [
    'age',
    'risk',
    'rec1', 'rec2', 'rec3', 'rec4', 'rec5', 'rec6', 'rec7', 'rec8', 'rec9',
    'rec10','rec11','rec12','rec13','rec14','rec15','rec16','rec17','rec18',
    'rec19','rec20','rec21'
]


# PairwiseDataset that includes confidence
class PairwiseDatasetWithConfidence(Dataset):
    def __init__(self, ranked_pairs, patient_df):
        """
        ranked_pairs is a list of tuples:
           [((patient_i, patient_j), confidence), ...],
        storing i as the 'winner' (ranking=1) and j as 'loser' (ranking=2)
        """
        self.ranked_pairs = ranked_pairs
        self.patient_df = align_feature_columns(patient_df.copy())

    def __len__(self):
        return len(self.ranked_pairs)

    def __getitem__(self, idx):
        (patient_i, patient_j), confidence = self.ranked_pairs[idx]
        # 2) select only the columns in FEATURE_COLS
        feats_i = self.patient_df.loc[
            self.patient_df['patient_num'] == patient_i,
            FEATURE_COLS
        ].values.flatten()
        feats_j = self.patient_df.loc[
            self.patient_df['patient_num'] == patient_j,
            FEATURE_COLS
        ].values.flatten()

        # 3) convert to tensors
        xi = torch.tensor(feats_i, dtype=torch.float32)
        xj = torch.tensor(feats_j, dtype=torch.float32)
        conf_t = torch.tensor(confidence, dtype=torch.float32)
        label = torch.tensor(1.0, dtype=torch.float32)

        return (xi, xj, conf_t), label


import math
import torch
import torch.nn as nn

class RankNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, dropout=0.10, use_layernorm=True, residual=True):
        """
        Deeper MLP for RankNet scoring:
        in -> hid -> hid (residual) -> hid//2 -> hid//4 -> 1
        """
        super().__init__()
        self.input_dim = input_dim
        self.act = nn.GELU()
        self.dp = nn.Dropout(dropout)

        h1 = hidden_dim
        h2 = hidden_dim
        h3 = max(32, hidden_dim // 2)
        h4 = max(16, hidden_dim // 4)

        self.fc_in  = nn.Linear(input_dim, h1)
        self.fc_h1  = nn.Linear(h1, h2)     # same width → residual connection possible
        self.fc_h2  = nn.Linear(h2, h3)
        self.fc_h3  = nn.Linear(h3, h4)
        self.fc_out = nn.Linear(h4, 1)

        self.use_layernorm = use_layernorm
        self.residual = residual

        self.n1 = nn.LayerNorm(h1) if use_layernorm else nn.Identity()
        self.n2 = nn.LayerNorm(h2) if use_layernorm else nn.Identity()
        self.n3 = nn.LayerNorm(h3) if use_layernorm else nn.Identity()
        self.n4 = nn.LayerNorm(h4) if use_layernorm else nn.Identity()

        # initial weight stabilization
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _pad_trunc(self, x):
        cur = x.size(1)
        if cur < self.input_dim:
            pad = torch.zeros(x.size(0), self.input_dim - cur, device=x.device, dtype=x.dtype)
            x = torch.cat([x, pad], dim=1)
        elif cur > self.input_dim:
            x = x[:, :self.input_dim]
        return x

    def forward(self, x):
        x = self._pad_trunc(x)

        x = self.fc_in(x);  x = self.act(x); x = self.dp(x); x = self.n1(x)

        y = self.fc_h1(x);  y = self.act(y); y = self.dp(y); y = self.n2(y)
        if self.residual and y.shape == x.shape:
            x = x + y
        else:
            x = y

        x = self.fc_h2(x);  x = self.act(x); x = self.dp(x); x = self.n3(x)
        x = self.fc_h3(x);  x = self.act(x); x = self.dp(x); x = self.n4(x)
        out = self.fc_out(x)
        return out

# class RankNet(nn.Module):
#     def __init__(self, input_dim, hidden_dim=128, dropout=0.1): # try 0.01 dropout , optimizer - try others , batch size = 
#         super(RankNet, self).__init__()
#         self.input_dim = input_dim
#         self.fc1 = nn.Linear(input_dim, hidden_dim)
#         self.dropout = nn.Dropout(dropout)
#         self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
#         self.fc3 = nn.Linear(hidden_dim // 2, 1)

#     def forward(self, x):
#         # if x is too short, pad with zeros; if too long, drop the extra dimensions
#         cur_dim = x.size(1)
#         if cur_dim < self.input_dim:
#             pad = torch.zeros(x.size(0), self.input_dim - cur_dim, device=x.device, dtype=x.dtype)
#             x = torch.cat([x, pad], dim=1)
#         elif cur_dim > self.input_dim:
#             x = x[:, :self.input_dim]

#         x = torch.relu(self.fc1(x))
#         x = self.dropout(x)
#         x = torch.relu(self.fc2(x))
#         return self.fc3(x)

def build_ranknet_dataset(pair_list, patient_df):
    return PairwiseDatasetWithConfidence(pair_list, patient_df)

def align_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Make sure df has exactly the columns ['patient_num'] + FEATURE_COLS.
    If any of FEATURE_COLS are missing, fill them with zeros.
    Drop any extra columns.
    """
    # Add missing feature cols with zeros
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0.0
    # Ensure patient_num exists
    if 'patient_num' not in df.columns:
        raise ValueError("DataFrame must contain 'patient_num'")
    # Return only patient_num + FEATURE_COLS, in that order
    return df[['patient_num'] + FEATURE_COLS].copy()

def train_model(
    model,
    dataloader,
    criterion,
    optimizer,
    num_epochs,
    patience,
    min_delta,
    print_flag=False,
    pairwise_data=None,
    track_influence=False,          # kept for backward compatibility (optional)
    weight_by_confidence=True,
    influence_mode="none",          # "none" | "loss" | "grad"
):
    dataset = dataloader.dataset
    bs = dataloader.batch_size or 1

    # train/val split on dataset indices
    idx_all = list(range(len(dataset)))
    train_indices, val_indices = train_test_split(idx_all, test_size=0.2, random_state=42)
    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=bs, shuffle=True)
    val_loader   = DataLoader(Subset(dataset, val_indices),   batch_size=bs, shuffle=False)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )

    best_val, no_imp, stop = float('inf'), 0, False
    for epoch in range(num_epochs):
        if stop:
            if print_flag: print(f"Early stopping at epoch {epoch+1}")
            break

        # ===== TRAIN =====
        model.train()
        train_loss_sum, n_train = 0.0, 0
        for (pi_feats, pj_feats, confidences), labels in train_loader:
            si = model(pi_feats).squeeze(1)   # [B]
            sj = model(pj_feats).squeeze(1)   # [B]
            diff = si - sj                    # [B]

            loss_vec = criterion(diff, labels.view(-1))   # reduction='none'
            if weight_by_confidence:
                w = confidences.view(-1).detach()
                loss = (loss_vec * w).mean()
            else:
                loss = loss_vec.mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * labels.size(0)
            n_train += labels.size(0)

        avg_train = train_loss_sum / max(1, n_train)

        # ===== VAL =====
        model.eval()
        val_loss_sum, n_val = 0.0, 0
        with torch.no_grad():
            for (pi_feats, pj_feats, _), labels in val_loader:
                si = model(pi_feats).squeeze(1)
                sj = model(pj_feats).squeeze(1)
                diff = si - sj
                loss_vec = criterion(diff, labels.view(-1))
                val_loss_sum += loss_vec.mean().item() * labels.size(0)
                n_val += labels.size(0)
        avg_val = val_loss_sum / max(1, n_val)
        scheduler.step(avg_val)

        if print_flag:
            lr = optimizer.param_groups[0]['lr']
            print(f"Epoch [{epoch+1}/{num_epochs}] | Train {avg_train:.4f} | Val {avg_val:.4f} | LR {lr:.6f}")

        if best_val - avg_val > min_delta:
            best_val, no_imp = avg_val, 0
        else:
            no_imp += 1
            if no_imp >= patience:
                if print_flag: print("Early stopping triggered.")
                stop = True

    # ===== Influence (optional) =====
    # default: returns []. Format: [(i, j, score), ...]
    if influence_mode == "none":
        return []

    influential_pairs = []
    # use the train indices to map back to the original pairs
    if influence_mode == "loss":
        model.eval()
        with torch.no_grad():
            step = 1024
            for start in range(0, len(train_indices), step):
                idxs = train_indices[start:start+step]
                batch = [dataset[i] for i in idxs]
                pi = torch.stack([b[0][0] for b in batch])
                pj = torch.stack([b[0][1] for b in batch])
                y  = torch.stack([b[1]    for b in batch]).view(-1)
                s_i = model(pi).squeeze(1); s_j = model(pj).squeeze(1)
                diff = s_i - s_j
                loss_vec = criterion(diff, y).cpu().numpy()
                for k, ds_idx in enumerate(idxs):
                    (a, b), _conf = dataset.ranked_pairs[ds_idx]
                    influential_pairs.append((int(a), int(b), float(loss_vec[k])))
        return influential_pairs

    if influence_mode == "grad":
        # slow - computes per-pair gradient norm
        model.eval()
        for ds_idx in train_indices:
            (a_b_feats, label) = dataset[ds_idx]
            xi, xj, _conf = a_b_feats
            xi = xi.unsqueeze(0); xj = xj.unsqueeze(0)
            label = label.view(1)

            optimizer.zero_grad(set_to_none=True)
            s_i = model(xi); s_j = model(xj)
            diff = (s_i - s_j).view(-1)
            loss = criterion(diff, label)
            loss.backward()

            # accumulated gradient norm
            gn = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    g = p.grad.detach()
                    gn += float((g*g).sum())
            gn = gn ** 0.5
            (pi, pj), _ = dataset.ranked_pairs[ds_idx]
            influential_pairs.append((int(pi), int(pj), float(gn)))
        return influential_pairs




# def train_model(
#     model,
#     dataloader,
#     criterion,
#     optimizer,
#     num_epochs,
#     patience,
#     min_delta,
#     print_flag=False,
#     pairwise_data=None,
#     track_influence=False
# ):
#     """
#     Train RankNet with early stopping, validation split, and influence scoring.
#     Uses dynamic learning rate scheduling and avoids shape mismatch issues.
#     """
    
#     sample_vec = dataloader.dataset.patient_df.iloc[0][FEATURE_COLS].values
#     dataset = dataloader.dataset
#     batch_size = dataloader.batch_size or 1

#     # Split dataset into train and validation indices
#     indices = list(range(len(dataset)))
#     train_indices, val_indices = train_test_split(indices, test_size=0.2, random_state=42)
#     train_loader = DataLoader(Subset(dataset, train_indices), batch_size=batch_size, shuffle=True)
#     val_loader   = DataLoader(Subset(dataset, val_indices), batch_size=batch_size, shuffle=False)

#     scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
#         optimizer,
#         mode='min',           # since the loss is minimized
#         factor=0.5,           # each time the learning rate is reduced, it is multiplied by 0.5
#         patience=2,           # waits 2 iterations without improvement before reducing

#     )

#     best_val_loss = float('inf')
#     epochs_no_improve = 0
#     early_stop = False
#     influence_accumulator = defaultdict(list)

#     index_to_pair = {i: dataset.ranked_pairs[i][0] for i in range(len(dataset))}

#     for epoch in range(num_epochs):
#         if early_stop:
#             if print_flag:
#                 print(f"Early stopping at epoch {epoch+1}")
#             break

#         model.train()
#         total_train_loss = 0.0

#         for (pi_feats, pj_feats, confidences), labels in train_loader:
#             batch_size = labels.size(0)

#             for b in range(batch_size):
#                 pi = pi_feats[b].unsqueeze(0)  # shape: [1, features]
#                 pj = pj_feats[b].unsqueeze(0)
#                 label = labels[b].unsqueeze(0)  # shape: [1]
#                 conf = confidences[b].item()

#                 pred_i = model(pi)  # shape: [1, 1]
#                 pred_j = model(pj)
#                 diff = pred_i - pred_j  # shape: [1, 1]

#                 # Flatten to [1] so it matches label
#                 loss = criterion(diff.view(-1), label.view(-1))
#                 weighted_loss = loss

#                 optimizer.zero_grad()
#                 weighted_loss.backward(retain_graph=True)
#                 if track_influence:
#                     grad_norm = sum(
#                         (param.grad.detach().norm(2).item() ** 2)
#                         for param in model.parameters() if param.grad is not None
#                     ) ** 0.5

#                     global_index = train_indices[b]
#                     pair = index_to_pair.get(global_index, (None, None))
#                     influence_accumulator[pair].append(grad_norm)

#             optimizer.step()
#             total_train_loss += weighted_loss.item()

#         # --- Validation ---
#         model.eval()
#         total_val_loss = 0.0
#         with torch.no_grad():
#             for (pi_feats, pj_feats, _), labels in val_loader:
#                 pred_i = model(pi_feats)  # shape: [batch_size, 1]
#                 pred_j = model(pj_feats)
#                 diff = pred_i - pred_j  # shape: [batch_size, 1]

#                 # Flatten to match labels: both should be [batch_size]
#                 loss = criterion(diff.view(-1), labels.view(-1))
#                 total_val_loss += loss.sum().item()

#         avg_val_loss = total_val_loss / len(val_loader)

#         if print_flag:
#             current_lr = optimizer.param_groups[0]['lr']
#             print(f"Epoch [{epoch+1}/{num_epochs}] | Val Loss: {avg_val_loss:.4f} | LR: {current_lr:.6f}")

#         if best_val_loss - avg_val_loss > min_delta:
#             best_val_loss = avg_val_loss
#             epochs_no_improve = 0
#         else:
#             epochs_no_improve += 1
#             if epochs_no_improve >= patience:
#                 if print_flag:
#                     print("Early stopping triggered.")
#                 early_stop = True

#         # scheduler.step()
#         scheduler.step(avg_val_loss)

#     if not track_influence:
#         return []
#     # --- Influence aggregation ---
#     influential_pairs = [
#         (i, j, sum(infs) / len(infs)) for (i, j), infs in influence_accumulator.items()
#     ]

#     if print_flag:
#         print("\nTop 10 most influential pairs (by avg gradient norm):")
#         for i, j, score in sorted(influential_pairs, key=lambda x: x[2], reverse=True)[:10]:
#             print(f"({i}, {j}) → {score:.4f}")

#     return influential_pairs

def score_patients_ranknet(model, patient_df, recs_only=False):
    if recs_only:
        patient_df = filter_patients_with_recs(patient_df)
    model.eval()
    patient_ids = patient_df['patient_num'].values
    X = torch.tensor(patient_df[FEATURE_COLS].values, dtype=torch.float32)
    with torch.no_grad():
        scores = model(X).squeeze().numpy()
    return list(zip(patient_ids, scores))

def train_ranknet(
        model,
        dataset, 
        batch_size, 
        lr, 
        num_epochs, 
        print_flag=False,
        track_influence=False

):
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4) 
    criterion = nn.BCEWithLogitsLoss(reduction='none')  # Matches RankNet pairwise loss

    influential_pairs = train_model(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        optimizer=optimizer,
        num_epochs=num_epochs,
        patience=5,
        min_delta=0.00001,  
        print_flag=print_flag,
        track_influence=track_influence,
    )

    return model, influential_pairs

def run_single_ranknet_experiment(
    doctor_key,
    chosen_train_pairs,
    all_train_pairs,
    all_test_pairs,
    df_train_scaled,
    df_test_scaled,
    train_rankings,
    test_rankings,
    seed,
    hidden_dim=128,
    lr=1e-3,
    num_epochs=500,
    print_flag=False,
    recs_only=False,
    llm=False,
    track_influence=False,   
    weighted_metics=False
):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    dataset = build_ranknet_dataset(chosen_train_pairs, df_train_scaled)
    input_dim = len(FEATURE_COLS)
    model = RankNet(input_dim=input_dim, hidden_dim=hidden_dim)

    model, influential_pairs = train_ranknet(
        model,
        dataset,
        batch_size=batch_size,
        lr=lr,
        num_epochs=num_epochs,
        print_flag=print_flag,
        track_influence=track_influence
    )

    # Evaluation
    train_scores = score_patients_ranknet(model, df_train_scaled, recs_only=recs_only)
    test_scores = score_patients_ranknet(model, df_test_scaled, recs_only=recs_only)

    train_score_dict = {pid: score for pid, score in train_scores}
    test_score_dict = {pid: score for pid, score in test_scores}

    train_acc = pairwise_accuracy(train_score_dict, all_train_pairs[doctor_key])
    test_acc = pairwise_accuracy(test_score_dict, all_test_pairs[doctor_key])
    train_auc = calc_auc(train_score_dict, all_train_pairs[doctor_key])
    test_auc = calc_auc(test_score_dict, all_test_pairs[doctor_key])

    if not weighted_metics:
        if llm:
            return model, {
            'doctor': doctor_key,
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'train_auc': train_auc,
            'test_auc': test_auc
            }
    
        train_rank_metrics = evaluate_ranking_metrics_for_doctor(train_scores, train_rankings[doctor_key])
        test_rank_metrics = evaluate_ranking_metrics_for_doctor(test_scores, test_rankings[doctor_key])
    
        return model, {
            'doctor': doctor_key,
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'train_auc': train_auc,
            'test_auc': test_auc,
            **{f'train_{k}': v for k, v in train_rank_metrics.items()},
            **{f'test_{k}': v for k, v in test_rank_metrics.items()}
        }
    if weighted_metics:
        weighted_train_acc = pairwise_accuracy_weighted(train_score_dict, all_train_pairs[doctor_key], scheme="pow", alpha=2.0, min_w=0.0)
        weighted_test_acc = pairwise_accuracy_weighted(test_score_dict, all_test_pairs[doctor_key], scheme="pow", alpha=2.0, min_w=0.0)
        weighted_train_auc = calc_auc_weighted(train_score_dict, all_train_pairs[doctor_key], scheme="pow", alpha=2.0, min_w=0.0)
        weighted_test_auc = calc_auc_weighted(test_score_dict, all_test_pairs[doctor_key], scheme="pow", alpha=2.0, min_w=0.0)
        return model, {
            'doctor': doctor_key,
            'train_accuracy': round(train_acc, 5),
            'test_accuracy': round(test_acc, 5),
            'train_auc': round(train_auc, 5),
            'test_auc': round(test_auc, 5),
            "weighted_train_accuracy": round(weighted_train_acc, 5),
            "weighted_test_accuracy": round(weighted_test_acc, 5),
            "weighted_train_auc": round(weighted_train_auc, 5),
            "weighted_test_auc": round(weighted_test_auc, 5),
            }
