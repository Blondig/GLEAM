import json
import re
import time
import ast
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Set, Tuple, DefaultDict, Union, Optional
from collections import defaultdict, Counter
from functools import partial, wraps
from sklearn.mixture import GaussianMixture
from scipy.stats import norm
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from openai import OpenAI, OpenAIError
from jinja2 import Template
import threading
import tiktoken

def load_file_exclude_attributes(file_path: Union[str, Path], excluded_attributes_dict=None) -> Dict:
    """
    Process different file types (JSON, CSV, TXT) and return their data.
    
    Args:
        file_path: Path to the file
        
    Returns:
        Dict with 'data' and 'suffix' keys
    """
    file_path = Path(file_path)
    suffix = file_path.suffix.lower() 

    if excluded_attributes_dict is None:
        excluded_attributes_dict = {}
    
    excluded_attributes_set = set()
    excluded_attributes_set.add('id')  # Always exclude 'id'

    problematic_attribute_values = {excluded_attribute: [value for value in common_values.keys()] for excluded_attribute, common_values in excluded_attributes_dict.items()}

    if suffix == '.json':
        with open(file_path, 'r') as f:
            data = json.load(f)
            # Convert all values to strings for consistent processing
            def convert_to_str(d):
                if isinstance(d, dict):
                    filtered_dict = {}
                    for k, v in d.items():
                        # Skip excluded attributes
                        lower_k = k.lower()
                        if lower_k in excluded_attributes_set:
                            continue
                        
                        converted_value = convert_to_str(v)
                        
                        # Skip problematic values
                        if k in problematic_attribute_values:
                            if str(converted_value) in problematic_attribute_values[lower_k]:
                                continue
                        
                        filtered_dict[k] = converted_value
                    return filtered_dict
                    
                elif isinstance(d, list):
                    return [convert_to_str(item) for item in d]
                else:
                    return str(d)
            data = convert_to_str(data)
            
    elif suffix == '.csv':
        data = pd.read_csv(file_path)
        # print(data[:10])
        actual_excluded = excluded_attributes_set.intersection(data.columns)
        # print(actual_excluded)
        data.drop(columns=actual_excluded, errors='ignore',inplace=True)
        data = data.astype(str).agg(','.join, axis=1)
        
    elif suffix == '.txt':
        with open(file_path, 'r') as f:
            data = f.readlines()
            
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
        
    return {'data': data, 'suffix': suffix}

def process_sample_files(file_path: Union[str, Path], num_sample_records) -> List[str]:
    """
    Process different file types (JSON, CSV, TXT) and return their data.
    
    Args:
        file_path: Path to the file
        
    Returns:
        Dict with 'data' and 'suffix' keys
    """
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()
    
    def convert_to_str(d):
        if isinstance(d, dict):
            return {k: convert_to_str(v) for k, v in d.items() if k != 'id'}
        elif isinstance(d, list):
            return [convert_to_str(item) for item in d]
        else:
            return str(d)
    
    if suffix == '.json':
        with open(file_path, 'r') as f:
            data = json.load(f)
            # Convert all values to strings for consistent processing
        data = [convert_to_str(rec) for rec in data]
        sample_records = [json.dumps(rec, indent=2) for rec in data[:num_sample_records]]
            
    elif suffix == '.csv':
        data = pd.read_csv(file_path)
        data = data.drop('id', axis=1)
        sample_data = data[:num_sample_records]

        # Get header and data as strings
        header = ','.join(sample_data.columns)
        data_rows = sample_data.astype(str).agg(','.join, axis=1).tolist()

        # Combine
        sample_records = [header] + data_rows
        
    elif suffix == '.txt':
        with open(file_path, 'r') as f:
            data = f.readlines()
        sample_records = data[:num_sample_records]
            
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
        
    return sample_records

def read_topk_neighbors(file_path, k=None):
    neighbors = {}
    values = {}
    
    with open(file_path, 'r') as f:
        # Read the header line
        first_line = f.readline().strip().split()
        num_nodes = int(first_line[0])
        num_neighbors = int(first_line[1])
        
        # Read each node's neighbors and values
        for id, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
                
            # Parse the tuples in the line
            node_neighbors = []
            node_values = []
            
            # Extract all (neighbor, value) pairs
            pairs = line.split(')')
            pairs = pairs[:-1]
            assert len(pairs) == num_neighbors, f'id={id} num_pairs={len(pairs)} num_neighbors={num_neighbors}'

            if k:
                pairs = pairs[:k]

            for pair in pairs:
                if '(' in pair:
                    # Extract the neighbor and value between the parentheses
                    pair = pair.strip()
                    if pair.endswith(','):
                        pair = pair[:-1]  # Remove trailing comma if present
                    
                    # Extract content between parentheses
                    content = pair[pair.find('(')+1:].strip()
                    if content:
                        parts = content.split(',')
                        if len(parts) == 2:
                            neighbor = int(parts[0])
                            value = float(parts[1])
                            node_neighbors.append(neighbor)
                            node_values.append(value)
                else:
                    raise KeyError(f'error in pair {pair}')
            
            if node_neighbors:  # Only add if we found neighbors
                neighbors[id] = node_neighbors
                values[id] = node_values
    
    return num_nodes, num_neighbors, neighbors, values

def extract_json_from_response(response_text: str) -> Optional[List[Dict]]:
    """
    Extract and parse JSON from LLM response text.
    
    Args:
        response_text (str): Raw response text from LLM
        
    Returns:
        Optional[List[Dict]]: Parsed JSON data or None if extraction fails
    """
    if not response_text or not isinstance(response_text, str):
        logging.warning("Empty or invalid response text")
        return None
    
    # Clean the response text
    cleaned_text = response_text.strip()
    
    # Method 1: Try to find JSON array pattern
    json_patterns = [
        # Standard JSON array
        r'\[\s*\{.*?\}\s*\]',
        # JSON array with nested objects
        r'\[[\s\S]*?\]',
        # JSON array that might span multiple lines
        r'\[\s*(?:\{[\s\S]*?\}\s*,?\s*)*\]',
    ]
    
    extracted_json = None
    
    for pattern in json_patterns:
        try:
            match = re.search(pattern, cleaned_text, re.DOTALL | re.MULTILINE)
            if match:
                json_str = match.group()
                # Try to parse the matched JSON
                extracted_json = json.loads(json_str)
                logging.info(f"Successfully extracted JSON using pattern: {pattern}")
                break
        except (json.JSONDecodeError, AttributeError) as e:
            logging.debug(f"Pattern {pattern} failed: {e}")
            continue
    
    # print(f'ssss {extracted_json}')
    # Validate the extracted JSON structure
    if extracted_json is not None:
        if not isinstance(extracted_json, list):
            logging.warning(f"Expected list but got {type(extracted_json)}")
            return None
        
                # Validate each item in the list
        for i, item in enumerate(extracted_json):
            if not isinstance(item, dict):
                logging.warning(f"Item {i} is not a dictionary: {item}")
                return None
            
            # Check required fields
            required_fields = ['candidate_id', 'is_match', 'confidence', "primary_specific", "primary_match"]
            missing_fields = [field for field in required_fields if field not in item]
            if missing_fields:
                logging.warning(f"Item {i} missing required fields: {missing_fields}")
                return None
        
    extracted_json = {json_file['candidate_id']: json_file for json_file in extracted_json}

    
    return extracted_json

def extract_json_from_response_reason(response_text: str) -> Optional[List[Dict]]:
    """
    Extract and parse JSON from LLM response text.
    
    Args:
        response_text (str): Raw response text from LLM
        
    Returns:
        Optional[List[Dict]]: Parsed JSON data or None if extraction fails
    """
    if not response_text or not isinstance(response_text, str):
        logging.warning("Empty or invalid response text")
        return None
    
    # Clean the response text
    cleaned_text = response_text.strip()
    
    # Method 1: Try to find JSON array pattern
    json_patterns = [
        # Standard JSON array
        r'\[\s*\{.*?\}\s*\]',
        # JSON array with nested objects
        r'\[[\s\S]*?\]',
        # JSON array that might span multiple lines
        r'\[\s*(?:\{[\s\S]*?\}\s*,?\s*)*\]',
    ]
    
    extracted_json = None
    
    for pattern in json_patterns:
        try:
            match = re.search(pattern, cleaned_text, re.DOTALL | re.MULTILINE)
            if match:
                json_str = match.group()
                # Try to parse the matched JSON
                extracted_json = json.loads(json_str)
                logging.info(f"Successfully extracted JSON using pattern: {pattern}")
                break
        except (json.JSONDecodeError, AttributeError) as e:
            logging.debug(f"Pattern {pattern} failed: {e}")
            continue
    
    # print(f'ssss {extracted_json}')
    # Validate the extracted JSON structure
    if extracted_json is not None:
        if not isinstance(extracted_json, list):
            logging.warning(f"Expected list but got {type(extracted_json)}")
            return None
        
                # Validate each item in the list
        for i, item in enumerate(extracted_json):
            if not isinstance(item, dict):
                logging.warning(f"Item {i} is not a dictionary: {item}")
                return None
            
            # Check required fields
            required_fields = ['candidate_id', 'is_match', 'reason', 'confidence', "primary_specific", "primary_match"]
            missing_fields = [field for field in required_fields if field not in item]
            if missing_fields:
                logging.warning(f"Item {i} missing required fields: {missing_fields}")
                return None
        
    extracted_json = {json_file['candidate_id']: json_file for json_file in extracted_json}
    
    return extracted_json

def evaluate_label_pair(resolved_mappings, ground_truth, print_examples=True, max_examples=5, out_path=None):
    """
    Evaluate entity resolution results by comparing with ground truth data.
    
    Parameters:
    resolved_mappings (dict): Dictionary with left_id as keys and dictionaries of right_id:True/False as values
    ground_truth_csv (str): String containing ground truth CSV data
    
    Returns:
    dict: Dictionary containing precision, recall, and F1 score
    """
    # Parse ground truth CSV
    if isinstance(ground_truth, str):
        ground_truth_pairs = read_label_pair(ground_truth)
    else:
        ground_truth_pairs = ground_truth
    

    resolved_keys = {int(k) for k in resolved_mappings.keys()}
    
    # Extract predicted pairs efficiently
    predicted_pairs = set()
    predicted_pairs = {
        (int(left_id), int(right_id))
        for left_id, right_mappings in resolved_mappings.items()
        for right_id, is_match in right_mappings.items()
        if is_match
    }
    
    try:
        # Filter ground truth pairs efficiently
        filtered_ground_truth_pairs = {'match': set(), 'unmatch': set()}
        filtered_ground_truth_pairs['match'] = {
            pair for _, pair in enumerate(ground_truth_pairs['match']) 
            if pair[0] in resolved_keys
        }
        filtered_ground_truth_pairs['unmatch'] = {
            pair for _, pair in enumerate(ground_truth_pairs['unmatch']) 
            if pair[0] in resolved_keys
        }
    except Exception as e:
        logging.info(f'@@@{e}')
        filtered_ground_truth_pairs = ground_truth_pairs

    ground_truth_pairs = filtered_ground_truth_pairs

    true_positives_set = ground_truth_pairs['match'].intersection(predicted_pairs)
    false_positives_set = ground_truth_pairs['unmatch'].intersection(predicted_pairs)
    # false_positives_set = predicted_pairs - ground_truth_pairs
    false_negatives_set = ground_truth_pairs['match'] - predicted_pairs
    
    # Convert to lists for easier handling
    true_positives_list = list(true_positives_set)
    false_positives_list = list(false_positives_set)
    false_negatives_list = list(false_negatives_set)
    
    # Calculate precision, recall, and F1
    precision = len(true_positives_list) / max(1, len(true_positives_list) + len(false_positives_list))
    recall = len(true_positives_list) / max(1, len(true_positives_list) + len(false_negatives_list))
    f1 = 2 * precision * recall / max(0.0001, precision + recall)
    
    # Detailed information about false negatives
    false_negative_details = []
    for pair in false_negatives_list:
        if not isinstance(pair, tuple) or len(pair) != 2:
            continue
            
        left_id, right_id = pair
        
        # Check if this left_id was processed at all
        left_id_str = str(left_id)
        right_id_str = str(right_id)
        
        reason = "Not processed"
        confidence = "N/A"
        
        if left_id_str in resolved_mappings:
            if right_id_str in resolved_mappings[left_id_str]:
                # Check if we also have confidence scores
                if hasattr(resolved_mappings[left_id_str], 'get') and isinstance(resolved_mappings[left_id_str], dict):
                    confidence_dict = resolved_mappings.get('confidence_scores', {}).get(left_id_str, {})
                    if right_id_str in confidence_dict:
                        confidence = confidence_dict[right_id_str]
                
                reason = f"Incorrectly classified as non-match"
            else:
                reason = "Right ID was not among candidates"
        
        false_negative_details.append({
            "left_id": left_id,
            "right_id": right_id,
            "reason": reason,
        })
    
    # logging.info('ffff', false_negative_details[:5])
    # Detailed information about false positives
    false_positive_details = []
    for pair in false_positives_list:
        if not isinstance(pair, tuple) or len(pair) != 2:
            continue
            
        left_id, right_id = pair
        left_id_str = str(left_id)
        right_id_str = str(right_id)
        
        # Get confidence if available
        confidence = "N/A"
        if hasattr(resolved_mappings.get(left_id_str, {}), 'get'):
            confidence_dict = resolved_mappings.get('confidence_scores', {}).get(left_id_str, {})
            if right_id_str in confidence_dict:
                confidence = confidence_dict[right_id_str]
        
        false_positive_details.append({
            "left_id": left_id,
            "right_id": right_id,
            "confidence": confidence
        })
    
    # logging.info examples if requested
    if print_examples and false_negatives_list:
        logging.info("\nExamples of False Negatives (missed matches):")
        for i, detail in enumerate(false_negative_details[:max_examples]):
            logging.info(f"  {i+1}. Left ID: {detail['left_id']}, Right ID: {detail['right_id']} - {detail['reason']}")
        
        if len(false_negatives_list) > max_examples:
            logging.info(f"  ... and {len(false_negatives_list) - max_examples} more false negatives")
    
    if print_examples and false_positives_list:
        logging.info("\nExamples of False Positives (incorrect matches):")
        for i, detail in enumerate(false_positive_details[:max_examples]):
            logging.info(f"  {i+1}. Left ID: {detail['left_id']}, Right ID: {detail['right_id']} (confidence: {detail['confidence']})")
        
        if len(false_positives_list) > max_examples:
            logging.info(f"  ... and {len(false_positives_list) - max_examples} more false positives")
    
    # Write full lists to files if paths provided
    if out_path:
        try:
            with open(out_path + '_fp', 'w') as f:
                f.write("left_id,right_id,confidence\n")
                for detail in false_positive_details:
                    f.write(f"{detail['left_id']},{detail['right_id']},{detail['confidence']}\n")
            logging.info(f"Wrote {len(false_positive_details)} false positives to {out_path + '_fp'}")
        except Exception as e:
            logging.info(f"Error writing false positives to file: {e}")

        try:
            with open(out_path + '_fn', 'w') as f:
                f.write("left_id,right_id,reason,confidence\n")
                # f.write(f'len {len(false_negative_details)}')
                for i, detail in enumerate(false_negative_details):
                    # Escape any commas in the reason field
                    # reason = detail['reason'].replace(',', ';')
                    f.write(f"{detail['left_id']},{detail['right_id']},{detail['reason']}\n")
            logging.info(f"Wrote {len(false_negative_details)} false negatives to {out_path + '_fn'}")
        except Exception as e:
            logging.info(f"Error writing false negatives to file: {e}")

    # Return metrics and additional information
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": len(true_positives_list),
        "false_positives": len(false_positives_list),
        "false_negatives": len(false_negatives_list),
        "ground_truth_count": len(ground_truth_pairs),
        "predicted_count": len(predicted_pairs),
        "false_positives_list": false_positives_list,
        "false_negatives_list": false_negatives_list
    }

def read_ground_truth(csv_source, delimiter=','):
    ground_truth_pairs = set()

    df = pd.read_csv(csv_source, delimiter=delimiter)
    
    # Ensure the required columns exist
    required_cols = ['ltable_id', 'rtable_id', 'label']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        raise ValueError(f"Missing required columns in CSV: {missing_cols}")
    
    # Extract positive matches
    matches = df[df['label'] == 1]
    
    # Convert to set of tuples
    for _, row in matches.iterrows():
        ground_truth_pairs.add((int(row['ltable_id']), int(row['rtable_id'])))
    
    return ground_truth_pairs

def read_label_pair(csv_source, delimiter=','):
    required_cols = ['ltable_id', 'rtable_id', 'label']
    
    df = pd.read_csv(csv_source, delimiter=delimiter)
    
    # Validate column presence
    if not set(required_cols).issubset(df.columns):
        missing = list(set(required_cols) - set(df.columns))
        raise ValueError(f"Missing required columns in CSV: {missing}")
    
    # Ensure correct types
    df = df[required_cols].astype({'ltable_id': int, 'rtable_id': int, 'label': int})

    # Group by label
    matches = set(df[df['label'] == 1][['ltable_id', 'rtable_id']].itertuples(index=False, name=None))
    unmatches = set(df[df['label'] == 0][['ltable_id', 'rtable_id']].itertuples(index=False, name=None))
    
    return {'match': matches, 'unmatch': unmatches}

class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles NumPy types."""
    
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super(NumpyEncoder, self).default(obj)
    
def save_debug_results_final(debug_results, filepath):
    """Final solution for your specific use case."""
    
    # Method 1: Try custom encoder (fastest and most reliable)
    try:
        with open(filepath, 'w') as convert_file:
            convert_file.write(json.dumps(debug_results, cls=NumpyEncoder, indent=2))
        logging.info(f"✓ Debug results saved successfully to {filepath}")
        return
    except Exception as e:
        logging.info(f"Custom encoder failed: {e}")

def extract_json_dict(text):
    """
    Extract the first JSON dictionary (object) from a string using regex.
    """
    # This regex matches balanced curly braces for a JSON object
    methods = [
        # Method 1: JSON in code blocks
        lambda t: re.search(r'```(?:json)?\s*(\{.*?\})\s*```', t, re.DOTALL),
        # Method 2: Balanced braces
        # Method 3: Simple pattern
        lambda t: re.search(r'\{(?:[^{}]|{[^{}]*})*\}', t, re.DOTALL)
    ]
    
    for method in methods:
        try:
            result = method(text)
            if result:
                if hasattr(result, 'group'):  # regex match object
                    json_str = result.group(1) if result.groups() else result.group()
                else:  # already parsed JSON
                    return result
                return json.loads(json_str)
        except (json.JSONDecodeError, AttributeError):
            continue
    return None

class OpenAIClientManager:
    """Thread-safe OpenAI client manager"""
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.thread_local = threading.local()
    
    def get_client(self):
        """Get or create an OpenAI client for the current thread"""
        if not hasattr(self.thread_local, 'client'):
            self.thread_local.client = OpenAI(api_key=self.api_key)
        return self.thread_local.client

class GeneralizedSelecting:
    # """Select a record from the following candidates that refers to the same real-world entity as the given record. Answer with the corresponding record number surrounded by "[]" or "[0]" if there is none.
    # """Select one or more records from the following candidates that refer to the same real-world entity as the given record. 
    # Answer with the corresponding record numbers enclosed in square brackets (e.g., [1] or [2,4]) or use [0] if none are valid matches. 
    template = Template(
        """Select one or more records from the following candidates that refer to the same real-world entity as the given record. Return JSON only.

Given entity record:
{{ anchor }}

Candidate records:{% for candidate in candidates %}
[{{ loop.index }}] {{ candidate }}{% endfor %}

JSON format:
[{"candidate_id": N, "reason": "brief", "is_match": boolean}]

**FIELD DESCRIPTIONS:**
- `candidate_id`: Candidate number (1, 2, 3...)
- `reason`: Brief explanation (max 100 characters)
- `is_match`: true if same entity, false if different

"""
    )

    def __init__(
        self,
        client_manager: OpenAIClientManager,
        model_name: str = "gpt-4o",
        template: Template = template,
        max_retries: int = 3,
        timeout: int = 30,
        domain: str = 'general',
        primary_attributes: List[str] = None,
        secondary_attributes: List[str] = None
    ):
        self.client_manager = client_manager
        self.model = model_name
        self.template = template
        self.max_retries = max_retries
        self.timeout = timeout
        self.domain = domain
        self.primary_attributes = primary_attributes
        self.secondary_attributes = secondary_attributes

    def __call__(self, instance) -> tuple[list[bool], dict]:
        client = self.client_manager.get_client()
        for attempt in range(self.max_retries):
            try:
                content = (
                    f"You are a {self.domain} entity resolution model. Your task is to identify whether any candidate entries "
                    "refer to the same intellectual work as a given reference entry.\n\n"
                    "## Matching Guidelines\n"
                    f"1. The **{', '.join(self.primary_attributes)}** is/are the most important signal(s). If specific and descriptive, match only when these are highly similar.\n"
                    f"2. If the primary attribute(s) are vague or incomplete, rely on **secondary signals** such as {', '.join(self.secondary_attributes)}. Strong agreement across secondary signals can justify a match.\n"
                    f"3. Do not match if both the primary and secondary information are insufficient to establish a clear connection.\n"
                )

                response = client.chat.completions.create(
                    messages=[
                        {
                            "role": "system",
                            "content": content
                        },
                        {
                            "role": "user",
                            "content": self.template.render(
                                anchor=instance["anchor"],
                                candidates=instance["candidates"],
                            ),
                        }
                    ],
                    model=self.model,
                    seed=42,
                    temperature=0.0,
                    logprobs=self.model.startswith("gpt"),
                    top_logprobs=3 if self.model.startswith("gpt") else None,
                    max_tokens=10000,
                )
        
                llm_response = response.choices[0].message.content.strip()
                extract_json = extract_json_from_response(llm_response)
                preds = [False] * len(instance["candidates"])

                if extract_json:
                    for candidate_idx, candidate_result in extract_json.items():
                        if 1 <= candidate_idx <= len(instance["candidates"]):
                            preds[candidate_idx - 1] = candidate_result['is_match']

                return preds, extract_json
            
            except (OpenAIError, TimeoutError) as e:
                if attempt == self.max_retries - 1:
                    print(f"Final API Error after {self.max_retries} attempts: {e}")
                    return [False] * len(instance["candidates"]), {}
                time.sleep(2 ** attempt)

def process_row_left(left_id=0, neighbor_ids=None, neighbor_scores=None, left_file=None, right_file=None, config=None):
    # generalized_selector = GeneralizedSelecting()
    # Initialize with default values
    if neighbor_ids is None or left_file is None or right_file is None:
        logging.error("Missing required parameters")
        return {}
    
    # Check if left_id exists in neighbors
    if left_id not in neighbor_ids:
        logging.error(f"left_id {left_id} not found in neighbors dictionary")
        return {}

    # Initialize the result dictionary and unique mapping set
    resolved_mapping = {}

    left_data = left_file['data']
    right_data = right_file['data']

    # Safely create the candidate_right_rows list
    candidate_right_rows = []
    neighbor_ids = neighbor_ids[left_id]
    neighbor_scores = neighbor_scores[left_id]

    for id in neighbor_ids:
        candidate_right_rows.append((id, right_data[id]))
    
    # If no candidates were found, return empty mapping
    if not candidate_right_rows:
        logging.warning(f"No valid candidates found for left_id {left_id}")
        return {}
    # Build candidate entities string more safely

    candidate_strings = []
    for cand_id, cand_data in candidate_right_rows:
        try:
            json_data = json.dumps(cand_data, indent=2)
            candidate_strings.append(f"{json_data}")
        except Exception as json_error:
            logging.warning(f"Error serializing candidate {cand_id}: {json_error}")
            candidate_strings.append(f"[Error: Could not serialize data]")

    # Build the conversation for AI-based resolution
    try:
        source_entity_str = json.dumps(left_data[left_id], indent=2)
    except Exception as e:
        logging.error(f"Error serializing source entity: {e}")
        source_entity_str = "[Error: Could not serialize source data]"

    left_record = source_entity_str
    neighbor_records = candidate_strings


    updater = HybridThresholdSelector(oracle=GeneralizedSelecting(client_manager=config['client_manager'], domain=config['domain'], primary_attributes=config['primary_attributes'], secondary_attributes=config['secondary_attributes']), left_record=left_record, neighbor_ids=neighbor_ids, neighbor_scores=neighbor_scores, neighbor_records=neighbor_records)

    result_df, result_debug = updater.run_sequential_labeling()
    result_preds = result_df['True_Label']

    resolved_mapping = {cand_id: result_preds[idx] for idx, (cand_id, _) in enumerate(candidate_right_rows)}
    debug_mapping = {cand_id: result_debug[idx] for idx, (cand_id, _) in enumerate(candidate_right_rows) if idx < len(result_debug)}

    return resolved_mapping, debug_mapping

def process_multiple_rows_parallel(left_ids, neighbor_ids, neighbor_scores, left_file, right_file, max_workers=5, config: Optional[Dict]=None):
    """
    Process multiple left_ids in parallel
    
    Args:
        left_ids: List of left_ids to process
        max_workers: Number of parallel threads (adjust based on rate limits)
    """
    # setup_file_logger(level=logging.INFO)
    results = {}
    debug_results = {}
    
    # Create partial function with fixed arguments
    process_func = partial(
        process_row_left,
        neighbor_ids=neighbor_ids,
        neighbor_scores=neighbor_scores,
        left_file=left_file,
        right_file=right_file,
        config=config
    )
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_id = {
            executor.submit(process_func, left_id=left_id): left_id 
            for left_id in left_ids
        }
        
        # Collect results as they complete
        for future in as_completed(future_to_id):
            left_id = future_to_id[future]
            try:
                matches, result_debug = future.result()
                results[left_id] = matches
                debug_results[left_id] = result_debug
                logging.info(f"Completed processing for left_id: {left_id}")
            except Exception as e:
                logging.error(f"Error processing left_id {left_id}: {e}")
                results[left_id] = {}
                debug_results[left_id] = {}
    
    return results, debug_results

class BayesianGMMUpdaterDebug2:
    def __init__(self, oracle, left_record, neighbor_ids, neighbor_scores, neighbor_records, stop_prob_threshold: float=0.01):
        """Initialize with unlabeled scores data and stopping criterion."""
        self.oracle = oracle
        self.scores = neighbor_scores
        self.left_record = left_record
        self.neighbor_records = neighbor_records
        self.stop_prob_threshold = stop_prob_threshold
        self.neighbor_ids = neighbor_ids
        self.true_label = []

        self.df = pd.DataFrame({
            'Score': self.scores,
            'True_Label': [False] * len(self.scores),
            'Current_Class': [False] * len(self.scores)
        })
        self.oracle_calls = 0
        self.X = np.array(self.scores).reshape(-1, 1)
        # Initial GMM fit
        self.initialize_gmm()
        
        # Initial threshold from Equal Posterior Probability
        self.update_decision_boundary()

        predicted_matches = (self.df['P_Match'] > 0.5).sum()
        predicted_nonmatches = (self.df['P_Match'] <= 0.5).sum()
        
        self.match_eff_N = predicted_matches
        self.nonmatch_eff_N = predicted_nonmatches

        self.debug_log = []

        logging.info(f"Initial parameters:")
        logging.info(f"  Match: μ={self.means[0]:.4f}, σ={self.stds[0]:.4f}, π={self.weights[0]:.4f}")
        logging.info(f"  Non-match: μ={self.means[1]:.4f}, σ={self.stds[1]:.4f}, π={self.weights[1]:.4f}")
        logging.info(f"Decision boundary: {self.threshold:.4f} (index: {self.threshold_idx})")
        
        # History tracking
        self.threshold_history = [self.threshold]
        self.match_params_history = [(self.means[0], self.stds[0], self.weights[0])]
        self.nonmatch_params_history = [(self.means[1], self.stds[1], self.weights[1])]
    
    def initialize_gmm(self):
        """Initialize GMM with 2 components"""
        gmm = GaussianMixture(n_components=2, random_state=42)
        gmm.fit(self.X)
        
        # Extract parameters
        self.means = gmm.means_.flatten()
        self.variances = gmm.covariances_.flatten()
        self.stds = np.sqrt(self.variances)
        self.weights = gmm.weights_
        
        # Ensure component 0 is for matches (higher scores)
        if self.means[0] < self.means[1]:
            self.means = self.means[::-1]
            self.variances = self.variances[::-1]
            self.stds = self.stds[::-1]
            self.weights = self.weights[::-1]
        
        self.update_posteriors()
        
    def update_posteriors(self):
        """Update posterior probabilities for all points"""
        # Calculate posterior probabilities
        prob_match = self.weights[0] * norm.pdf(self.df['Score'], self.means[0], self.stds[0])
        prob_nonmatch = self.weights[1] * norm.pdf(self.df['Score'], self.means[1], self.stds[1])
        total_prob = prob_match + prob_nonmatch
        
        self.df['P_Match'] = prob_match / total_prob
        self.df['P_NonMatch'] = prob_nonmatch / total_prob
        self.df['Current_Class'] = self.df['P_Match'] > 0.5
    
    def update_decision_boundary(self):
        """Find threshold using Equal Posterior Probability Method"""
        self.df['Distance_to_Equal'] = abs(self.df['P_Match'] - 0.5)
        equal_prob_idx = self.df['Distance_to_Equal'].argmin()
        self.threshold = self.df.iloc[equal_prob_idx]['Score']
        self.threshold_idx = equal_prob_idx
    
    def bayesian_update_component(self, component_idx, observations, accumulated_N):
        """
        Update a single component of the GMM in a Bayesian way
        
        Parameters:
        - component_idx: 0 for match, 1 for non-match
        - observations: array of new labeled observations
        - effective_N: effective sample size of the component (if None, use weight)
        """
        if len(observations) == 0:
            return  # No update if no observations\
        
        # Current parameters
        old_mean = self.means[component_idx]
        old_var = self.variances[component_idx]
        
        # New observations statistics
        n = len(observations)
        obs_mean = np.mean(observations)
        if n == 1:
            obs_var = 0.0  # Single observation has no variance
        else:
            obs_var = np.var(observations, ddof=1)  # Sample variance
        
        # Use the provided accumulated_N parameter
        effective_N = accumulated_N
        
        # Bayesian update for mean
        new_mean = (effective_N * old_mean + n * obs_mean) / (effective_N + n)
        # raise KeyError(effective_N, old_mean, obs_mean, n)
        
        # Bayesian update for variance (accounting for uncertainty between old and new means)
        mean_diff_term = (effective_N * n / (effective_N + n)) * (old_mean - obs_mean)**2
        new_var = (effective_N * old_var + (n-1) * obs_var + mean_diff_term) / (effective_N + n)
        
        # Update parameters
        self.means[component_idx] = new_mean
        self.variances[component_idx] = new_var
        self.stds[component_idx] = np.sqrt(new_var)

    def get_oracle_feedback(self, start_idx, end_idx):
        """
        Get oracle feedback for a batch of points
        
        This method calls the LLM oracle with the anchor and candidates
        """
        # In a real scenario, you'd prepare your anchor and candidates here
        # For this demonstration, we'll pick a document with a high score as the anchor
        # and send batch_size candidates to the LLM
        
        # Convert scores to 1-5 range for better readability 
        # (assuming your actual data would have meaningful text)
        
        # Prepare instance for the oracle
        instance = {
            "anchor": self.left_record,
            "candidates": self.neighbor_records[start_idx: end_idx],
        }

        # print(instance)
        
        # Call oracle
        self.oracle_calls += 1
        matches, extract_json = self.oracle(instance)
        # self.df['True_Label'].extend(matches)
        
        # Process results
        match_observations = []
        nonmatch_observations = []

        # batch_indices = list(range(start_idx, min(end_idx + 1, len(self.df))))
        for batch_id, neighbor in extract_json.items():
            idx = start_idx + batch_id - 1
            self.debug_log.append((idx, neighbor))
        # matches = [value[1] for value in oracle[start_idx: end_idx]]

        for i, is_match in enumerate(matches):
            idx =  start_idx + i
            score = self.df.iloc[idx]['Score']
            # print(f'i is {i}')
            # print(extract_json)

            # self.debug_log.append((idx, extract_json[i + 1]))
            
            # Record the oracle's decision
            self.df.at[idx, 'True_Label'] = is_match
            # self.true_label.append(is_match)
            
            if is_match:
                match_observations.append(score)
            else:
                nonmatch_observations.append(score)
        
        return match_observations, nonmatch_observations
    
    def process_batch(self, start_idx, end_idx, max_oracle_batch_size=20):
        """Process a batch of points from start_idx to end_idx (inclusive)"""

        current_match_observations = []
        current_nonmatch_observations = []
        
        current_start = start_idx
        
        # Break the full batch into smaller oracle calls
        while current_start < end_idx:
            # Calculate the end of this oracle sub-batch
            current_end = min(current_start + max_oracle_batch_size, end_idx)
            
            logging.info(f"    Oracle sub-batch: {current_start} to {current_end-1} (size: {current_end - current_start})")
            
            # Get oracle feedback for this sub-batch
            sub_match_observations, sub_nonmatch_observations = self.get_oracle_feedback(current_start, current_end)
            
            # Collect the results
            current_match_observations.extend(sub_match_observations)
            current_nonmatch_observations.extend(sub_nonmatch_observations)
            
            logging.info(f"    Sub-batch results: {len(sub_match_observations)} matches, {len(sub_nonmatch_observations)} non-matches")
            
            # Move to next sub-batch
            current_start = current_end
        
        # current_match_observations, current_nonmatch_observations = self.get_oracle_feedback(start_idx, end_idx)
        
        n_match = len(current_match_observations)
        n_nonmatch = len(current_nonmatch_observations)

        batch_predicted_matches = (self.df.iloc[start_idx:end_idx]['P_Match'] > 0.5).sum()
        batch_predicted_nonmatches = (end_idx - start_idx) - batch_predicted_matches

        self.match_eff_N = self.match_eff_N - batch_predicted_matches + n_match
        self.nonmatch_eff_N = self.nonmatch_eff_N - batch_predicted_nonmatches + n_nonmatch

        # Update model with new observations
        self.bayesian_update_component(0, current_match_observations, self.match_eff_N)  # Update match component
        self.bayesian_update_component(1, current_nonmatch_observations, self.nonmatch_eff_N)  # Update non-match component
        # Update effective sample sizes for next iteration
        
        # Update mixing coefficients
        total_N = self.match_eff_N + self.nonmatch_eff_N
        self.weights[0] = self.match_eff_N / total_N if total_N > 0 else 0.5
        self.weights[1] = self.nonmatch_eff_N / total_N if total_N > 0 else 0.5
        
        # Recalculate posteriors and threshold
        self.update_posteriors()
        self.update_decision_boundary()
        
        # Track history
        self.threshold_history.append(end_idx)
        self.match_params_history.append((self.means[0], self.stds[0], self.weights[0]))
        self.nonmatch_params_history.append((self.means[1], self.stds[1], self.weights[1]))
        
        # Return stats
        return len(current_match_observations), len(current_nonmatch_observations)
    
    def run_sequential_labeling(self):
        """
        Run the sequential labeling process
        
        Parameters:
        - batch_size: number of points to label in each iteration
        
        Returns:
        - DataFrame with all results
        """
        logging.info("Starting sequential labeling process...")
        logging.info(f"Initial threshold: {self.threshold:.4f}")
        logging.info(f"Initial idx: {self.threshold_idx}")
        logging.info(f"Updated parameters:")
        logging.info(f"  Match: μ={self.means[0]:.4f}, σ={self.stds[0]:.4f}, π={self.weights[0]:.4f}")
        logging.info(f"  Non-match: μ={self.means[1]:.4f}, σ={self.stds[1]:.4f}, π={self.weights[1]:.4f}")
        
        iteration = 0       
        start_idx = 0

        while start_idx < len(self.df):
            logging.info(f"\nIteration {iteration}:")
            
            end_idx = min(self.threshold_idx + 1, len(self.df))

            if start_idx >= end_idx:
                logging.info(f"Already processed to or beyond tail threshold (start_idx {start_idx} >= end_idx {end_idx})")
                logging.info("Stopping early.")
                break

            # Process the batch
            logging.info(f"Processing points {start_idx} to {end_idx-1}")
            logging.info(f"Score range: {self.df.iloc[start_idx]['Score']:.4f} to {self.df.iloc[end_idx-1]['Score']:.4f}")
            logging.info(f"Current decision boundary: {self.threshold:.4f}")
            logging.info(f"Current decision index: {self.threshold_idx} end_idx {end_idx}")

            
            n_match, n_nonmatch = self.process_batch(start_idx, end_idx)

            logging.info(f"Oracle results: {n_match} matches, {n_nonmatch} non-matches")
            logging.info(f"Updated parameters:")
            logging.info(f"  Match: μ={self.means[0]:.4f}, σ={self.stds[0]:.4f}, π={self.weights[0]:.4f}")
            logging.info(f"  Non-match: μ={self.means[1]:.4f}, σ={self.stds[1]:.4f}, π={self.weights[1]:.4f}")
            logging.info(f"Updated decision boundary: {self.threshold:.4f}")
            logging.info(f"Updated decision index: {self.threshold_idx}")            

            # self.calculate_tail_threshold()
            # Show how decision boundary changed
            # old_threshold = self.threshold_history[-2] if len(self.threshold_history) > 1 else "N/A"
            # print(f"Decision boundary moved from {old_threshold} to {self.threshold:.4f}")
            
            # Calculate probability below threshold
            # prob_below = norm.cdf(self.threshold, self.means[0], self.stds[0])
            # print(f"Probability of match below threshold: {prob_below:.6f} (target: {self.stop_prob_threshold})")
            
            # Move to next batch - start from where we left off
            start_idx = end_idx
            
            # If the threshold moved further down, we need to process more points
            # If it moved up, we'll check in the next iteration if we've already processed enough
            
            iteration += 1
            # raise KeyError
        # self.complete_true_labels()
        
        logging.info("\nSequential labeling complete.")
        logging.info(f"Total oracle calls: {self.oracle_calls}")
        logging.info(f"Final tail threshold: {self.threshold:.4f}")
        logging.info(f"Final threshold index: {self.threshold_idx}")

        return self.df, self.debug_log
    
class DiscreteThresholdSelector:
    def __init__(self, oracle, left_record, neighbor_ids, neighbor_scores, neighbor_records, stop_prob_threshold: float=0.01):
        self.oracle = oracle
        self.scores = neighbor_scores
        self.left_record = left_record
        self.neighbor_records = neighbor_records
        self.stop_prob_threshold = stop_prob_threshold
        self.neighbor_ids = neighbor_ids
        self.oracle_calls = 0
        
        # Initialize dataframe
        self.df = pd.DataFrame({
            'Score': neighbor_scores,
            'True_Label': [False] * len(neighbor_scores),
            'Current_Class': [False] * len(neighbor_scores)
        })
        self.debug_log = []

        self.score_counts = Counter(self.scores)
        self.unique_scores = sorted(self.score_counts.keys(), reverse=True)
        
        # Set threshold and build retrieval plan
        self._set_threshold()
        self._build_retrieval_plan()
    
    def _set_threshold(self):
        
        # Find largest gap
        gaps = [(self.unique_scores[i-1] - self.unique_scores[i], self.unique_scores[i-1]) 
                for i in range(1, len(self.unique_scores))]
        
        if gaps:
            _, self.threshold = max(gaps)
        else:
            self.threshold = np.median(self.unique_scores)
        
        logging.info(f"Threshold: {self.threshold:.4f}")
    
    def _build_retrieval_plan(self):
        """Build cumulative retrieval indices for adaptive expansion"""
        self.retrieve_indices = []
        cumulative = 0
        
        for score in self.unique_scores:
            count = self.score_counts[score]
            cumulative += count
            # logging.info(f"Score: {score:.4f}, cumulative: {cumulative}")
            if score <= self.threshold:
                self.retrieve_indices.append((cumulative, score))
                logging.info(f"Score: {score:.4f}, cumulative: {cumulative}")
        
        logging.info(f"Will retrieve {len(self.retrieve_indices)} score groups, final cumulative: {cumulative}")
        # logging.info(f"Retrieve indices: {self.retrieve_indices}")
    

    def get_oracle_feedback(self, start_idx, end_idx):
        """
        Get oracle feedback for a batch of points
        
        This method calls the LLM oracle with the anchor and candidates
        """
        # In a real scenario, you'd prepare your anchor and candidates here
        # For this demonstration, we'll pick a document with a high score as the anchor
        # and send batch_size candidates to the LLM
        
        # Convert scores to 1-5 range for better readability 
        # (assuming your actual data would have meaningful text)
        
        # Prepare instance for the oracle
        instance = {
            "anchor": self.left_record,
            "candidates": self.neighbor_records[start_idx: end_idx],
        }

        # print(instance)
        
        # Call oracle
        self.oracle_calls += 1
        matches, extract_json = self.oracle(instance)
        # self.df['True_Label'].extend(matches)
        
        # Process results
        match_observations = []
        nonmatch_observations = []

        # batch_indices = list(range(start_idx, min(end_idx + 1, len(self.df))))
        for batch_id, neighbor in extract_json.items():
            idx = start_idx + batch_id - 1
            self.debug_log.append((idx, neighbor))
        # matches = [value[1] for value in oracle[start_idx: end_idx]]

        for i, is_match in enumerate(matches):
            idx =  start_idx + i
            score = self.df.iloc[idx]['Score']
            # print(f'i is {i}')
            # print(extract_json)

            # self.debug_log.append((idx, extract_json[i + 1]))
            
            # Record the oracle's decision
            self.df.at[idx, 'True_Label'] = is_match
            # self.true_label.append(is_match)
            
            if is_match:
                match_observations.append(score)
            else:
                nonmatch_observations.append(score)
        
        return match_observations, nonmatch_observations
    
    def process_batch(self, start_idx, end_idx, max_oracle_batch_size=20):
        """Process a batch of points from start_idx to end_idx (inclusive)"""

        current_match_observations = []
        current_nonmatch_observations = []
        
        current_start = start_idx
        
        # Break the full batch into smaller oracle calls
        while current_start < end_idx:
            # Calculate the end of this oracle sub-batch
            current_end = min(current_start + max_oracle_batch_size, end_idx)
            
            logging.info(f"    Oracle sub-batch: {current_start} to {current_end-1} (size: {current_end - current_start})")
            
            # Get oracle feedback for this sub-batch
            sub_match_observations, sub_nonmatch_observations = self.get_oracle_feedback(current_start, current_end)
            
            # Collect the results
            current_match_observations.extend(sub_match_observations)
            current_nonmatch_observations.extend(sub_nonmatch_observations)
            
            logging.info(f"    Sub-batch results: {len(sub_match_observations)} matches, {len(sub_nonmatch_observations)} non-matches")
            
            # Move to next sub-batch
            current_start = current_end
        
        # current_match_observations, current_nonmatch_observations = self.get_oracle_feedback(start_idx, end_idx)
        
        # Return stats
        return len(current_match_observations), len(current_nonmatch_observations)
    
    def run_sequential_labeling(self):
        """
        Run the sequential labeling process
        """
        logging.info("Starting sequential labeling process...")
        logging.info(f"Initial threshold: {self.threshold:.4f}")

        total_matches = total_nonmatches = start_idx = 0
        
        for iteration, (end_idx, score) in enumerate(self.retrieve_indices):
            logging.info(f"\nIteration {iteration}: indices {start_idx}-{end_idx-1}, score {score:.4f}")
            
            n_match, n_nonmatch = self.process_batch(start_idx, end_idx)
            total_matches += n_match
            total_nonmatches += n_nonmatch
            
            logging.info(f"Results: {n_match} matches, {n_nonmatch} non-matches")
            
            # Early stopping if no matches in first batch
            if n_match == 0:
                logging.info("No matches found, stopping early.")
                break
                
            start_idx = end_idx
                
        logging.info(f"\nComplete: {self.oracle_calls} oracle calls, {total_matches} matches, {total_nonmatches} non-matches")
        return self.df, self.debug_log
    
class HybridThresholdSelector:
    def __init__(self, oracle, left_record, neighbor_ids, neighbor_scores, neighbor_records, stop_prob_threshold: float=0.01):
        self.oracle = oracle
        self.scores = neighbor_scores
        self.left_record = left_record
        self.neighbor_records = neighbor_records
        self.stop_prob_threshold = stop_prob_threshold
        self.neighbor_ids = neighbor_ids
        self.score_counts = Counter(neighbor_scores)
        self.unique_scores = sorted(self.score_counts.keys(), reverse=True)
        
        # Calculate compression ratio to decide which method to use
        self.compression_ratio = len(self.unique_scores) / len(self.scores)
        
        logging.info(f"=== HYBRID THRESHOLD SELECTOR ===")
        logging.info(f"Total scores: {len(self.scores)}")
        logging.info(f"Unique scores: {len(self.unique_scores)}")
        logging.info(f"Compression ratio: {self.compression_ratio:.3f}")
        
        # Decide which method to use based on compression ratio
        if self.compression_ratio < 0.4:
            logging.info(f"Using DISCRETE method (compression < 0.4)")
            self.method = "discrete"
            self.selector = DiscreteThresholdSelector(oracle, left_record, neighbor_ids, neighbor_scores, neighbor_records)
        else:
            logging.info(f"Using GMM method (compression >= 0.4)")
            self.method = "gmm"
            self.selector = BayesianGMMUpdaterDebug2(oracle, left_record, neighbor_ids, neighbor_scores, neighbor_records)
    
    def run_sequential_labeling(self):
        """Run sequential labeling using the appropriate method"""
        logging.info(f"\n=== RUNNING {self.method.upper()} METHOD ===")
        
        if self.method == "discrete":
            # Discrete method doesn't use max_batch_size
            return self.selector.run_sequential_labeling()
        else:
            # GMM method uses max_batch_size
            return self.selector.run_sequential_labeling()

    
def parse_stringified_fields(records):
    def try_parse(val):
        if isinstance(val, str):
            val = val.strip()
            if val.lower() == "none":
                return None
            try:
                parsed = ast.literal_eval(val)
                return parsed
            except (ValueError, SyntaxError):
                return val.strip('"')  # Remove extra quotes like '"HP Enterprise"'
        return val

    cleaned_records = []
    for record in records:
        cleaned = {k: try_parse(v) for k, v in record.items()}
        cleaned_records.append(cleaned)
    return cleaned_records

def count_input_tokens(messages, model="gpt-4o"):
    # Load encoding corresponding to the model
    enc = tiktoken.encoding_for_model(model)
    
    num_tokens = 0
    for message in messages:
        # Tokenize role and content
        num_tokens += 4  # each message has some fixed overhead
        for key, value in message.items():
            num_tokens += len(enc.encode(value))
    num_tokens += 2  # every reply is primed with <im_start>assistant
    return num_tokens