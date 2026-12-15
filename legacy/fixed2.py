from concurrent import futures
import random 

from utils import get_alpha_name_from_row, filter_pairs_by_doctor_truth
from pairs_selection import identify_candidate_pairs_for_stable_set
from logistic_regression import run_single_logistic_experiment
from xgb import run_single_xgb_experiment
from ranknet import run_single_ranknet_experiment
from pairs_selection import identify_candidate_pairs_for_stable_set

#one doctor, one alpha=(one method, one num pairs), one model type
def single_doctor_experiment(  
    doctor_key,
    pairs_chosen_by_method, # per method of this alpha
    train_aut_pairs, 
    train_rec_prior,
    df_train_scaled,
    df_test_scaled,
    all_train_pairs,
    all_test_pairs,
    train_rankings,
    test_rankings,
    alpha_name,
    model_type,
    xgb_params,
    num_boost_round,
    conf=True,     
    recs_only=True,
    llm=False,
    pairs_are_filtered: bool = False,
    add_auto_pairs=True,
    weighted_metics=False

):
    # If the pairs were already mapped to the doctor's truth (with confidences), use them as-is.
    if pairs_are_filtered:
        # Expect list of ((i,j), conf)
        chosen_train_pairs = list(pairs_chosen_by_method)
    else:
        # Backward-compatible path: pairs_chosen_by_method is list[(i,j)]
        chosen_train_pairs = filter_pairs_by_doctor_truth(pairs_chosen_by_method, all_train_pairs, doctor_key)
   
    # ── build training set (extend with automatic & rec-priority pairs) ──────
    if add_auto_pairs: 
        chosen_train_pairs = (
            chosen_train_pairs + train_aut_pairs + train_rec_prior
        )

    if model_type == 'logistic_regression':
        model, results = run_single_logistic_experiment(
            doctor_key,
            chosen_train_pairs,
            all_train_pairs,
            all_test_pairs,
            df_train_scaled,
            df_test_scaled,
            train_rankings,
            test_rankings,
            conf=conf,     
            recs_only=recs_only,
            llm=llm
        )

    elif model_type == 'lambdamart' or model_type=='xgb':
        model, results = run_single_xgb_experiment(
            doctor_key,
            chosen_train_pairs,
            all_train_pairs,
            all_test_pairs,
            df_train_scaled,
            df_test_scaled,
            train_rankings,
            test_rankings,
            xgb_params,  # parameters for XGBoost
            num_boost_round, # number of boosting rounds
            conf=conf,     
            recs_only=recs_only,
            llm=llm
        )

    elif model_type == 'ranknet':
        model, results = run_single_ranknet_experiment(
            doctor_key,
            chosen_train_pairs,
            all_train_pairs,
            all_test_pairs,
            df_train_scaled,
            df_test_scaled,
            train_rankings,
            test_rankings,
            seed=42,
            hidden_dim=128,
            lr=1e-3,
            num_epochs=500,
            print_flag=False,
            recs_only=recs_only,
            llm=llm, 
            track_influence=False,   # to track influential pairs
            weighted_metics=weighted_metics
        )    
    
    return doctor_key, results, model

# 10 doctors, one alpha=(one method, one num pairs), one model type
def single_alpha_experiment(
        idx,
        alpha_set,
        train_graph,
        test_graph,
        exclude_pairs,
        train_aut_pairs,
        train_rec_prior,
        df_train,
        df_train_scaled,
        df_test,
        df_test_scaled,
        patient_df,
        all_train_pairs,
        all_test_pairs,
        train_rankings,
        test_rankings,
        model_type,
        docs_range=None,
        xgb_params=None,
        num_boost_round=None,
        llm=False,

):
    alpha_name = get_alpha_name_from_row(alpha_set)
    print(f"\nAlphaSet {idx}: {alpha_set}")
    random.seed(42)
    if docs_range is None:
        docs_range=range(1, 11)

    # ── build candidate pair lists for this alpha-set ────────────────────────
    raw_train_pairs = identify_candidate_pairs_for_stable_set(
        graph               = train_graph,
        patient_df_scaled   = df_train_scaled,
        patient_df          = df_train,
        common_pairs_dict   = {},
        num_pairs           = alpha_set[0],
        alpha_kmeans_d      = alpha_set[1],
        alpha_outlier       = alpha_set[2],
        alpha_conflict      = alpha_set[3],
        alpha_pat           = alpha_set[4],
        alpha_child         = alpha_set[5],
        alpha_chain         = alpha_set[6],
        alpha_random        = alpha_set[7],
        alpha_sys           = alpha_set[8],
        alpha_inf           = alpha_set[9],
        alpha_llm           = alpha_set[10],
        exclude_pairs       = exclude_pairs,
        random_state        = 42
    )

    per_doctor_local = {f'doctor{i}': {
        'alpha_set'                    : [],
        'train_accuracy'               : [],
        'test_accuracy'                : [],
        'train_auc'                    : [],
        'test_auc'                     : [], 
        'train_ndcg'                   : [],
        'test_ndcg'                    : [],
        'train_tau'                    : [],
        'test_tau'                     : [],
        'train_map'                 : [],
        'test_map'                  : [],
        'train_rbo'                    : [],
        'test_rbo'                     : []
    } for i in docs_range}

    totals = {
        'train_accuracy': 0.0, 'test_accuracy': 0.0,
        'train_auc':0.0, 'test_auc':0.0,
        'train_ndcg': 0.0, 'test_ndcg': 0.0,
        'train_tau': 0.0, 'test_tau': 0.0,
        'train_map': 0.0, 'test_map': 0.0,
        'train_rbo': 0.0, 'test_rbo': 0.0
    }

    def run_for_doctor(i):
        doctor_key = f'doctor{i}'
        doctor_key, results, _ = single_doctor_experiment(
            doctor_key,
            raw_train_pairs,
            train_aut_pairs,
            train_rec_prior,
            df_train_scaled,
            df_test_scaled,
            all_train_pairs,
            all_test_pairs,
            train_rankings,
            test_rankings,
            alpha_name,
            model_type,
            xgb_params,
            num_boost_round,
            conf=True,
            recs_only=True,
            llm=llm
        )
        return doctor_key, results

    # define once, right before the loop over futures
    allowed_metric_keys = set(totals.keys())  # exactly the metrics you average
    
    with futures.ThreadPoolExecutor(max_workers=10) as executor:
        futs = [executor.submit(run_for_doctor, i) for i in docs_range]
        for fut in futures.as_completed(futs):
            doctor_key, metrics = fut.result()
            # keep a record of the alpha-set used (always available)
            per_doctor_local[doctor_key]['alpha_set'].append(alpha_name)
            # merge only known numeric metrics into per_doctor_local and totals
            for k, v in metrics.items():
                if k in allowed_metric_keys:
                    per_doctor_local[doctor_key][k].append(v)
                    totals[k] += float(v)  # ensure numeric


    # ── compute alpha-level averages ─────────────────────
    alpha_result = {'alpha_set': alpha_name}
    for k in totals:
        alpha_result[k] = totals[k] / 10

    return idx, alpha_result, per_doctor_local

