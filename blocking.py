#GiG

import numpy as np
import pandas as pd
import os
import json
import logging
from datetime import datetime
from pathlib import Path

from deep_blocker import GenRWBlockerNgramSqt
import blocking_utils

def do_blocking(folder_root, attribute_weights, k=5, walk_len=5, rev=False, homo=False):
    folder_root = Path(folder_root)
    logging.info(folder_root)
    if rev:
        left_path = [f for f in folder_root.iterdir() if 'right.' in f.name.lower()][0]
        right_path = [f for f in folder_root.iterdir() if 'left.' in f.name.lower()][0]
        left_weights = attribute_weights['right']
        right_weights = attribute_weights['left']
    else:
        left_path = [f for f in folder_root.iterdir() if 'left.' in f.name.lower()][0]
        right_path = [f for f in folder_root.iterdir() if 'right.' in f.name.lower()][0]
        left_weights = attribute_weights['left']
        right_weights = attribute_weights['right']

    problematic_attributes = attribute_weights.get('problematic_attributes') or None
    # raise KeyError(problematic_attributes)
    # db = DeepBlocker(tuple_embedding_model, vector_pairing_model)
    # candidate_set_df = db.block_datasets(left_df, right_df, cols_to_block)
    # db = WeightedTfIdfRwBlocker(k, num_rw)
    db = GenRWBlockerNgramSqt(k=k, walk_len=walk_len, folder_root=folder_root)
    # db = GenBlockerTransformer(k=k, walk_len=walk_len)
    logging.info(f'left_weights={left_weights} right_weights={right_weights}')
    start_time = datetime.now()
    candidate_set_df, left_file, right_file = db.block_datasets(left_path, right_path, left_weights=left_weights, right_weights=right_weights, homo=homo, problematic_attributes=problematic_attributes)
    end_time = datetime.now()
    elapsed_time = end_time - start_time
    logging.info(f"Elapsed time: {elapsed_time.total_seconds():.2f} seconds")

    golden_df = pd.read_csv(Path(folder_root) /  "matches.csv")
    if rev:
        golden_df = golden_df.rename(columns={'ltable_id': 'temp_id', 
                                             'rtable_id': 'ltable_id'})
        golden_df = golden_df.rename(columns={'temp_id': 'rtable_id'})
    statistics_dict = blocking_utils.compute_blocking_statistics(candidate_set_df, golden_df, left_file['data'], right_file['data'])
    return statistics_dict


if __name__ == "__main__":
    topk = 1
    walk_len = 1
    # rev = True
    # homo = False

    folder_prefix = "./data"
    datasets = ['rel-heter', 'rel-text', 'semi-heter', 'semi-homo', 'semi-rel', 'semi-text-c', 'semi-text-w']
    
    attribute_weights = {'rel-text': {'rev': True, 'homo': False, 'left': None, 'right': {'title': {'weight': 0.4, 'independence': True}, 'authors': {'weight': 0.3, 'independence': False}, 'venue': {'weight': 0.2, 'independence': False}, 'year': {'weight': 0.1, 'independence': True}}},
                        'rel-heter': {'rev': False, 'homo': False, 'left': {'title': {'weight': 0.35, 'independence': True}, 'address': {'weight': 0.25, 'independence': False}, 'phone': {'weight': 0.25, 'independence': True}, 'category': {'weight': 0.15, 'independence': True}}, 'right': None},
                        # 'semi-heter': {'rev': False, 'homo': False, 'left': None, 'right': None, 'problematic_attributes': {'isbn13': {'min_frequency_threshold': 0.01, 'min_records_threshold': 5}}}, 
                        'semi-heter': {'rev': False, 'homo': False, 'left': {'title': {'weight': 0.3, 'independence': True}, 'authors': {'weight': 0.2, 'independence': False}, 'pubyear': {'weight': 0.1, 'independence': True}, 'pubmonth': {'weight': 0.05, 'independence': True}, 'pubday': {'weight': 0.05, 'independence': True}, 'edition': {'weight': 0.05, 'independence': True}, 'publisher': {'weight': 0.1, 'independence': True}, 'isbn13': {'weight': 0.15, 'independence': True}, 'language': {'weight': 0.05, 'independence': True}, 'pages': {'weight': 0.05, 'independence': True}, 'series': {'weight': 0.05, 'independence': True}}, 'right': None, 'problematic_attributes': {'isbn13': {'min_frequency_threshold': 0.01, 'min_records_threshold': 5}}}, 
                        #  'semi-homo': {'rev': False, 'homo': True, 'left': {'title': {'weight': 0.4, 'num': False, 'long': True}, 'authors': {'weight': 0.2, 'num': False, 'long': False}, 'venue': {'weight': 0.1, 'num': False, 'long': True}, 'year': {'weight': 0, 'num': True, 'long': False}}, 'right': None}, 
                        'semi-homo': {'rev': False, 'homo': False, 'left': {'title': {'weight': 0.4, 'independence': True}, 'authors': {'weight': 0.3, 'independence': False}, 'venue': {'weight': 0.2, 'independence': True}, 'year': {'weight': 0.1, 'independence': True}}, 'right': None}, 
                        # 'semi-rel': {'rev': False, 'homo': False, 'left': {'title': {'weight': 0.4}, 'director': {'weight': 0.2}, 'actors': {'weight': 0.1}, 'year': {'weight': 0.1}, 'rating': {'weight': 0.05}, 'information': {'weight': 0.15}}}, 
                        'semi-rel': {'rev': False, 'homo': False, 'left': {'title': {'weight': 0.25, 'independence': True}, 'director': {'weight': 0.15, 'independence': True}, 'actors': {'weight': 0.1, 'independence': False}, 'year': {'weight': 0.2, 'independence': True}, 'rating': {'weight': 0.05, 'independence': True}, 'information': {'weight': 0.25, 'independence': False}}, 'right': None}, 
                        #'semi-text-c': {'rev': False, 'homo': False, 'left': {'category_left': {'weight': 0.1, 'independence': True}, 'identifiers_left': {'weight': 0.4, 'independence': True}, 'brand_left': {'weight': 0.2, 'independence': True}, 'keyValuePairs_left': {'weight': 0.2, 'independence': False}, 'price_left': {'weight': 0.1, 'independence': True}}, 'right': None},
                        'semi-text-c': {'rev': False, 'homo': False, 'left': {'id_left': {'weight': 0.05, 'independence': True}, 'category_left': {'weight': 0.05, 'independence': True}, 'cluster_id_left': {'weight': 0.05, 'independence': True}, 'identifiers_left': {'weight': 0.25, 'independence': False}, 'pair_id': {'weight': 0.05, 'independence': True}, 'brand_left': {'weight': 0.15, 'independence': True}, 'keyValuePairs_left': {'weight': 0.3, 'independence': False}, 'price_left': {'weight': 0.1, 'independence': True}}, 'right': None},
                        #'semi-text-w': {'rev': False, 'homo': False, 'left': {'category_left': {'weight': 0.1, 'independence': True}, 'identifiers_left': {'weight': 0.4, 'independence': True}, 'brand_left': {'weight': 0.2, 'independence': True}, 'keyValuePairs_left': {'weight': 0.2, 'independence': False}, 'price_left': {'weight': 0.1, 'independence': True}}, 'right': None}}
                        'semi-text-w': {'rev': False, 'homo': False, 'left': {'id_left': {'weight': 0.1, 'independence': True}, 'category_left': {'weight': 0.05, 'independence': True}, 'cluster_id_left': {'weight': 0.05, 'independence': True}, 'identifiers_left': {'weight': 0.4, 'independence': True}, 'brand_left': {'weight': 0.2, 'independence': True}, 'keyValuePairs_left': {'weight': 0.15, 'independence': False}, 'price_left': {'weight': 0.05, 'independence': True}}, 'right': None}}
    for folder in ['semi-rel']: #['rel-text']:   #datasets: #['semi-text-w']:#['semi-heter']: # ['dblp-googlescholar']: # ['amazon-google', 'walmart-amazon', 'dblp-googlescholar']: #['amazon-google', 'walmart-amazon', 'dblp-googlescholar']: # ['amazon-google']
        logging.basicConfig(
                filename=os.path.join('result', f"{datetime.now().strftime('%m%d%H%M')}{folder}BlockerTransformerMaxN3.log"),  # Log file name
                level=logging.INFO,      # Minimum logging level
                format='%(message)s'  # Log format
            )
        for topk in [1, 2, 5, 10, 20, 50, 100]:            
            logging.info(f'topk is {topk}')
            folder_root = os.path.join(folder_prefix, folder)
            rev = attribute_weights[folder]['rev']
            homo = attribute_weights[folder]['homo']

            logging.info(f"dataset is {folder} rev is {rev} homo is {homo}v3")

        # logging.info("using AutoEncoder embedding")
        # tuple_embedding_model = AutoEncoderTupleEmbedding()
        # topK_vector_pairing_model = ExactTopKVectorPairing(K=topk)
        # start_time = datetime.now()
        # statistics_dict = do_blocking(folder_root, left_table_fname, right_table_fname, cols_to_block, tuple_embedding_model, topK_vector_pairing_model)
        # end_time = datetime.now()
        # elapsed_time = end_time - start_time
        # logging.info(f"Elapsed time: {elapsed_time.total_seconds():.2f} seconds")
        # logging.info(statistics_dict)

        # logging.info("using CTT embedding")
        # tuple_embedding_model = CTTTupleEmbedding()
        # topK_vector_pairing_model = ExactTopKVectorPairing(K=topk)
        # start_time = datetime.now()
        # statistics_dict = do_blocking(folder_root, left_table_fname, right_table_fname, cols_to_block, tuple_embedding_model, topK_vector_pairing_model)
        # end_time = datetime.now()
        # elapsed_time = end_time - start_time
        # logging.info(f"Elapsed time: {elapsed_time.total_seconds():.2f} seconds")
        # logging.info(statistics_dict)

            logging.info("using TfIdfRw")
            # logging.info(f'{attribute_weights[folder]}')
            statistics_dict = do_blocking(folder_root, attribute_weights[folder], k=topk, walk_len=walk_len, rev=rev, homo=homo)
            logging.info(statistics_dict)


    # print("using Hybrid embedding")
    # tuple_embedding_model = HybridTupleEmbedding()
    # topK_vector_pairing_model = ExactTopKVectorPairing(K=50)
    # statistics_dict = do_blocking(folder_root, left_table_fname, right_table_fname, cols_to_block, tuple_embedding_model, topK_vector_pairing_model)
    # print(statistics_dict)
