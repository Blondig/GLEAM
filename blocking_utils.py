import pandas as pd
import logging
from collections import defaultdict

def topK_neighbors_to_candidate_set(topK_neighbors):
    #We create a data frame corresponding to topK neighbors.
    # We are given a 2D matrix of the form 1: [a1, a2, a3], 2: [b1, b2, b3]
    # where a1, a2, a3 are the top-3 neighbors for tuple 1 and so on.
    # We will now create a two column DF fo the form (1, a1), (1, a2), (1, a3), (2, b1), (2, b2), (2, b3)
    topK_df = pd.DataFrame(topK_neighbors)
    topK_df["ltable_id"] = topK_df.index
    melted_df = pd.melt(topK_df, id_vars=["ltable_id"])
    melted_df["rtable_id"] = melted_df["value"]
    candidate_set_df = melted_df[["ltable_id", "rtable_id"]]
    return candidate_set_df


#This accepts four inputs:
# data frames for candidate set and ground truth matches
# left and right data frames
def compute_blocking_statistics(candidate_set_df_dict, golden_df, left_df, right_df):
    #Now we have two data frames with two columns ltable_id and rtable_id
    # If we do an equi-join of these two data frames, we will get the matches that were in the top-K
    log_dict = defaultdict()
    for index, candidate_set_df in candidate_set_df_dict.items():

        merged_df = pd.merge(candidate_set_df, golden_df, on=['ltable_id', 'rtable_id'])

        left_num_tuples = len(left_df)
        right_num_tuples = len(right_df)
        statistics_dict = {
            "left_num_tuples": left_num_tuples,
            "right_num_tuples": right_num_tuples,
            "recall": len(merged_df) / len(golden_df),
            "cssr": len(candidate_set_df) / (left_num_tuples * right_num_tuples)
            }
        
        unmatched_candidates = pd.merge(
            candidate_set_df, golden_df, on=['ltable_id', 'rtable_id'], how='left', indicator=True
        )
        unmatched_candidates = unmatched_candidates[unmatched_candidates['_merge'] == 'left_only']

        # Identify golden pairs not in candidate_set_df
        unmatched_golden = pd.merge(
            golden_df, candidate_set_df, on=['ltable_id', 'rtable_id'], how='left', indicator=True
        )
        unmatched_golden = unmatched_golden[unmatched_golden['_merge'] == 'left_only']

        logging.info(f'Number of matched pairs: {len(merged_df)}')
        # Log unmatched pairs
        logging.info(f'Unmatched candidate pairs: {len(unmatched_candidates)}')
        # logging.info('\n%s', unmatched_candidates[['ltable_id', 'rtable_id']].to_string(index=False))

        logging.info(f'Unmatched golden pairs: {len(unmatched_golden)}')
        logging.info('\n%s', unmatched_golden[['ltable_id', 'rtable_id']].to_string(index=False))

        # Find unique ltable_id in unmatched candidates
        unmatched_candidates_ids = set(unmatched_candidates['ltable_id'])

        # Find unique ltable_id in unmatched golden pairs
        unmatched_golden_ids = set(unmatched_golden['ltable_id'])

        # Find intersection of the two sets
        intersection_ids = unmatched_candidates_ids.intersection(unmatched_golden_ids)

        # Count occurrences in unmatched candidates
        candidate_counts = unmatched_candidates[unmatched_candidates['ltable_id'].isin(intersection_ids)] \
            .groupby('ltable_id').size()

        # Count occurrences in unmatched golden pairs
        golden_counts = unmatched_golden[unmatched_golden['ltable_id'].isin(intersection_ids)] \
            .groupby('ltable_id').size()

        # Combine the counts into a DataFrame for easier reading
        intersection_counts = pd.DataFrame({
            'ltable_id': list(intersection_ids),
            'candidate_count': [candidate_counts.get(id, 0) for id in intersection_ids],
            'golden_count': [golden_counts.get(id, 0) for id in intersection_ids]
        }).sort_values(by=['candidate_count', 'golden_count'], ascending=False)

        # Print the results
        # logging.info("Intersection of ltable_id and their appearance counts:")
        # logging.info(intersection_counts.to_string())
        log_dict[index] = statistics_dict

    return log_dict


#This function is useful when you download the preprocessed data from DeepMatcher dataset
# and want to convert to matches format.
#It loads the train/valid/test files, filters the duplicates,
# and saves them to a new file called matches.csv
def process_files(folder_root):
    df1 = pd.read_csv(folder_root + "/train.csv")
    df2 = pd.read_csv(folder_root + "/valid.csv")
    df3 = pd.read_csv(folder_root + "/test.csv")

    df1 = df1[df1["label"] == 1]
    df2 = df2[df2["label"] == 1]
    df3 = df3[df3["label"] == 1]

    df = pd.concat([df1, df2, df3], ignore_index=True)

    df[["ltable_id","rtable_id"]].to_csv(folder_root + "/matches.csv", header=True, index=False)
