import logging
from openai import OpenAI, OpenAIError
from datetime import datetime
from pathlib import Path
import sys

from utils import OpenAIClientManager, process_multiple_rows_parallel, read_topk_neighbors, extract_json_dict, evaluate_label_pair, save_debug_results_final, process_sample_files, load_file_exclude_attributes

OPENAI_API_KEY = 'xxx'

def main():
    # Create timestamped filename
    dataset = 'rel-text'
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"../logs/{dataset}{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        filename=log_filename,         # Save logs here
        filemode='w',                # 'w' = overwrite each run, use 'a' to append
        force=True
    )

    # Load the dataset
    num_sample_records = 5
    left_file_path = f'./data/{dataset}/left.json'
    anchor_records = process_sample_files(file_path=left_file_path, num_sample_records=num_sample_records)
    right_file_path = f'./data/{dataset}/right.txt'
    candidate_records = process_sample_files(file_path=right_file_path, num_sample_records=num_sample_records)

    left_file = load_file_exclude_attributes(file_path=left_file_path, excluded_attributes_dict=None)
    right_file = load_file_exclude_attributes(file_path=right_file_path, excluded_attributes_dict=None)
    file_path = f"./data/{dataset}/top100_neighbors.txt"
    num_nodes, num_neighbors, neighbor_ids, neighbor_scores = read_topk_neighbors(file_path)

    client = OpenAI(api_key=OPENAI_API_KEY)

    conversation = [
        {
            "role": "system",
            "content": "You are an expert at analyzing data to identify important attributes for generalized entity resolution."
        },
        {
            "role": "user",
            "content": f"""
            You are given sample data for entity resolution.

            - Anchor records (sampled from the main table): {anchor_records}
            - Candidate records (sampled from a comparison table): {candidate_records}

            Based on these examples, return a JSON object describing:
            1. **domain** of the data (e.g., academic publications, business listings, product catalogs).
            2. **primary attributes**: Choose one or more attributes from the main table that most directly determine entity identity.
            3. **secondary attributes**: These are helpful supporting fields used when the primary attribute is ambiguous or incomplete.
            4. **problematic_attributes**: Fields with dummy values, poor quality, or low discriminative value
                    
            Return only the JSON in this format:

            ```json
            {{
            "domain": "<brief domain name>",
            "primary_attributes": ["<attribute_1>", ...],
            "secondary_attributes": ["<attribute_2>", ...],
            "problematic_attributes": [
                    {{"attribute": "<field_name>", "issue": "<problem_description>", "common_value": "<repeated_value>"}}
                ]
            }}
            """
        }
    ]

    try:
        response = client.chat.completions.create(
            model='gpt-4o',
            messages=conversation,
            temperature=0.0,
            top_p=1.0,
            seed=42,
            logprobs=True,
            top_logprobs=1,
            max_tokens=1000,
        )
        json_string = response.choices[0].message.content.strip()

    except OpenAIError as e:
        logging.info(f"API Error: {e}")
    parsed_dict = extract_json_dict(json_string)

    logging.info(anchor_records)
    logging.info(candidate_records)
    logging.info(parsed_dict)

    # problematic_attributes = parsed_dict['problematic_attributes'

    client_manager = OpenAIClientManager(api_key=OPENAI_API_KEY)

    config = {
        'client_manager': client_manager,
        'domain': parsed_dict['domain'],  # Replace with your domain
        'primary_attributes': parsed_dict['primary_attributes'],  # Replace with your attributes
        'secondary_attributes': parsed_dict['secondary_attributes'],  # Replace with your attributes
        'model_name': 'gpt-4o'
    }

    # thread_local = threading.local()

    # results = {}
    # debug_results = {}
    # confidence_data = {}
    # comment_data = {}

    # import inspect
    # print(inspect.signature(BayesianGMMUpdater.__init__))

    # Usage - replace your current loop with:
    left_ids = range(num_nodes)
    # left_ids = [0]
    # left_ids = [1124]
    results, debug_results = process_multiple_rows_parallel(
        left_ids=left_ids,
        neighbor_ids=neighbor_ids,
        neighbor_scores=neighbor_scores,
        left_file=left_file,
        right_file=right_file,
        max_workers=10,  # Adjust based on OpenAI rate limits
        config=config
    )

    save_debug_results_final(
        debug_results, 
        f'./data/{dataset}/{timestamp}_debug.json'
    )
    save_debug_results_final(
        results, 
        f'./data/{dataset}/{timestamp}_match.json'
    )

    # Fix path issues in the example code
    ground_truth_file = f'./data/{dataset}/ground_truth.csv'
    # prefix = './data/semi-heter/06042001_title_authors_excluded_attributes'
    out_path = f'./data/{dataset}/{timestamp}'

    # Load match results and confidence scores
    try:
        # with open(f"{prefix}_match", 'r') as f:
        #     match = json.load(f)
        
        # # # Create properly formatted results dictionary
        # tmp_results = {}
        # for left_id, cand_dict in match.items():
        #     tmp_results[left_id] = {}
        #     for cand_id, is_match in cand_dict.items():
        #         tmp_results[left_id][cand_id] = is_match
        
        # Run evaluation
        # print(tmp_results['821'])
        metrics = evaluate_label_pair(
            results, 
            ground_truth_file, 
            print_examples=True,
            max_examples=10,
            out_path=out_path
        )
        
        # metrics = comER_truncated5_0513_metrics

        logging.info("\nEvaluation complete. Summary:")
        logging.info(f"  F1 Score: {metrics['f1']:.4f}")
        logging.info(f"  False Positives: {metrics['false_positives']}")
        logging.info(f"  False Negatives: {metrics['false_negatives']}")
        
        # Save metrics to a simple text file for quick reference
        with open(f"{out_path}_metrics.txt", 'w') as f:
            f.write(f"Precision: {metrics['precision']:.4f}\n")
            f.write(f"Recall: {metrics['recall']:.4f}\n")
            f.write(f"F1 Score: {metrics['f1']:.4f}\n")
            f.write(f"True Positives: {metrics['true_positives']}\n")
            f.write(f"False Positives: {metrics['false_positives']}\n")
            f.write(f"False Negatives: {metrics['false_negatives']}\n")
            f.write(f"Ground Truth Count: {metrics['ground_truth_count']}\n")
            f.write(f"Predicted Count: {metrics['predicted_count']}\n")
            
        
    except Exception as e:
        logging.info(f"Error in evaluation: {e}")

if __name__ == "__main__":
    main()