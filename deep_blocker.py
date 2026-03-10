#GiG
import re
import math
import json
import ast
import numpy as np
import pandas as pd
import scipy.sparse as sp
import blocking_utils
import unicodedata
# from pygtrie import Trie
from pathlib import Path
from torchtext.data import get_tokenizer
from collections import Counter
import multiprocessing as mp
from multiprocessing import shared_memory
from scipy import sparse 
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pandas.api.types import is_numeric_dtype, is_float_dtype
from sklearn.preprocessing import KBinsDiscretizer
from nltk.corpus import stopwords
from nltk.corpus import wordnet
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import PorterStemmer
from typing import Dict, List, Set, Tuple, DefaultDict, Union, Optional
import nltk
from nltk.stem import WordNetLemmatizer
import logging
import wordninja
import unicodedata
# from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from nltk import pos_tag

nltk.download('stopwords')
nltk.download('punkt_tab')
nltk.download('wordnet')
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')

class GenRWBlockerNgramSqt:
    def __init__(self, 
                k: int, 
                walk_len: int = 5, 
                min_seq_len: int = 1,
                alpha: float = 0.15,
                folder_root: str = None):
        """
        Random Walk Blocker to block datasets based on token embeddings and edge weights.

        Args:
            k (int): Number of top neighbors to consider.
            sif_weighting_param (float): Parameter for Smooth Inverse Frequency (SIF) weighting.
            min_freq (int): Minimum frequency threshold for tokens to be considered.
        """
        self.k = k
        self.walk_len = walk_len
        self.alpha = alpha
        self.min_seq_len = min_seq_len

        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()

        # Punctuation pattern for splitting text
        self.punct_pattern = re.compile(r'[,.!?;:]')

        # Caches and mappings
        self.tokens_mapping = {}      # token → token_id mapping
        self.tokens_mapping_rev = {}  # token_id → token mapping
        self.token_cache = {}         # cache for preprocessed tokens
        self.sequence_cache = {}      # cache for extracted sequences
        self.token_weight = {}

        # self.nlp = English()  # Load minimal tokenizer only
        # self.nlp.add_pipe("lemmatizer")  # Add only lemmatization
        # self.nlp.initialize() 
        # self.nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])

        self.pos_map = {
            'ADJ': wordnet.ADJ,
            'VERB': wordnet.VERB, 
            'NOUN': wordnet.NOUN,
            'ADV': wordnet.ADV
        }

        # Debug info
        # self.l = [5794]
        self.l = [0, 126]
        # self.r = [8589, 12955, 17887, 19748, 11112, 12910, 4428, 11195, 5318, 12413, 17366, 5794]
        # self.r = [70, 12113, 18435, 13643, 14554, 20271, 20209, 16465]
        self.r = [126]

        self.merge_terms = set()
        self.long_token_threshold = 15
        self.hyphen_pattern = re.compile(r"[^\w\s\-]")
        self.hyphen_normalize_mapping = defaultdict(list)
        self.folder_root = folder_root
        
    def process_obj(self, obj: str):
        """Preprocess entity by converting to lowercase, removing punctuation, and stopwords."""
        # stemmer = PorterStemmer()
        # cache_key = f"combined_{obj}"

        cache_key = hash(obj)

        if cache_key in self.token_cache:
            return cache_key, self.token_cache[cache_key]
        
        # self.logger.warning("Unexpected call mode in process_obj")
        clean_text = self._normalize_text(obj)
        clean_text = re.sub(r'[^\w\s-]', ' ', clean_text)
        
        # tokens = clean_text.split()
        # for token in tokens:
        #     if '-' in token:
        #         processed_tokens.append(token.replace('-', ''))
        #     else:
        #         processed_tokens.append(token)
        # clean_text = ' '.join(processed_tokens)
        # tokens = self.process_tokens(clean_text)
        tokens = []
        for token in clean_text.split():
            token = token.replace('-', '')
            if len(token) > 10:
                tokens.extend(wordninja.split(token))
            else:
                tokens.append(token)
        tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        tokens = word_tokenize(' '.join(tokens))
        ngrams = self._generate_all_ngrams(tokens)
        self.token_cache[cache_key] = ngrams

        # if obj == '9457092#12466405':
        #     print('####')
        #     print(ngrams)

        return cache_key, ngrams


    @staticmethod
    def process_tokens(entity, length_threshold=10):
        tokens = []
        for token in entity.split():
            if len(token) > length_threshold:
                # Split long tokens
                split_tokens = wordninja.split(token)
                tokens.extend(split_tokens)
            else:
                # Keep short tokens as is
                tokens.append(token)
            # if token in ['textdatabases', 'asurveyoftext']:
            #     print(f'token {token}: {tokens}')
        return tokens
    
    
    def _generate_ngrams(self, tokens: List[str], n: int = 1) -> Set[str]:
        """
        Generate n-grams from a list of tokens.
        
        Args:
            tokens: List of tokens
            n: Size of n-gram (default: 3)
            
        Returns:
            Set of n-gram strings
        """
        if len(tokens) < n - 1:
            # If not enough tokens for an n-gram, return smaller n-grams or tokens
            if len(tokens) > 0:
                return self._generate_ngrams(tokens, len(tokens))
            return set(tokens)
        
        ngrams = set()
        for i in range(len(tokens) - n + 1):
            ngram = " ".join(tokens[i:i+n])
            ngrams.add(ngram)
        for i in range(len(tokens) - n + 2):
            ngram = " ".join(tokens[i:i+n - 1])
            ngrams.add(ngram)
                
        return ngrams
    
    # def _generate_all_ngrams(self, tokens: List[str], max_n: int = 3, min_n: int = 1) -> Dict:
    def _generate_all_ngrams(self, tokens: List[str], max_n: int = 2, min_n: int = 1) -> set:
        if not tokens:
            return set()
            
        # Adjust max_n if there aren't enough tokens
        max_n = min(max_n, len(tokens))
        
        # Ensure min_n is valid
        min_n = max(1, min(min_n, max_n))
        
        all_ngrams = set()
        
        # Generate n-grams of each size from min_n to max_n
        # for n in range(min_n, max_n + 1):
        #     for i in range(len(tokens) - n + 1):
        #         ngram = " ".join(tokens[i:i+n])
        #         # all_ngrams[ngram] = all_ngrams.get(ngram, 0.0) + n / len(tokens) 
        #         all_ngrams.add(ngram)
        for n in range(min_n, max_n + 1):
            for i in range(len(tokens) - n + 1):
                ngram = ''.join(tokens[i:i+n])
                # all_ngrams[ngram] = all_ngrams.get(ngram, 0.0) + n / len(tokens) 
                all_ngrams.add(ngram)
        return all_ngrams
            
    def _normalize_text(self, text: str) -> str:
        """Normalize text while preserving punctuation for segmentation."""
        text = str(text).lower()
        text = text.replace('nan', '').replace('na', '')
        text = re.sub(r'\s+-+\s+', ' ', text)  # Remove separated hyphens
        try:
            # Convert Unicode escape sequences to actual characters
            decoded_text = text.encode('utf-8').decode('unicode_escape')
        
            # Normalize Unicode characters
            normalized_text = unicodedata.normalize('NFKD', decoded_text)
        
            # Convert to ASCII, ignoring non-ASCII characters
            text = normalized_text.encode('ascii', 'ignore').decode('ascii')

            # text = re.sub(r'[^\x00-\x7F]', '', text)
        except UnicodeError:
        # Fall back to simple ASCII filtering if Unicode processing fails
            text = re.sub(r'[^\x00-\x7F]', '', text)
    
        # Remove HTML entities
        text = re.sub(r'&\w+;', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        words = text.split()
        text = ' '.join([word for word in words if len(word) > 1 or word.isalnum()])
        return text

    
    def _process_json_single_pass(self, json_data: List[Dict], is_left: bool=True) -> Tuple[Set[str], List[List[str]]]:
        """Process JSON data in a single efficient pass."""
        ngrams = set()
        
        def traverse(i, obj):
            if isinstance(obj, dict):
                obj = {k: v for k, v in obj.items() if k.lower() != 'id'}
                for key, value in obj.items():
                    key_lower = key.lower()
                    # if key_lower in self.problematic_attributes_count:
                    #     raise KeyError(obj)
                    if self.problematic_attributes_count and key_lower in self.problematic_attributes_count and is_left:
                        self.problematic_attributes_count[key_lower][str(value)] += 1
                        # raise KeyError(self.problematic_attributes_count)
                    if self.verify_numeric_attributes and key in self.verify_numeric_attributes:
                        if is_left:
                            # if i in self.l:
                            #     logging.info(f'i: {i} key: {key} value: {float(value)}')
                            self.verify_numeric_attributes[key]['left'][i] = float(value)
                        else:
                            self.verify_numeric_attributes[key]['right'][i] = float(value)     
                            # if i in self.r:
                            #     logging.info(f'i: {i} key: {key} value: {float(value)}')               
                    else:
                        traverse(i, value)
            elif isinstance(obj, list):
                for item in obj:
                    traverse(i, item)
            elif obj is not None and obj != "":
                try:
                    str_value = str(obj)
                    # Process text once to get both tokens and sequences
                    # extracted_ngrams = self.process_text(str_value).keys()
                    _, extracted_ngrams = self.process_obj(str_value)
                    ngrams.update(extracted_ngrams)
                except Exception as e:
                    self.logger.error(f"Error processing JSON value: {e}")
        
        for i, record in enumerate(json_data):
            traverse(i, record)
            
        return ngrams


    def _process_csv_single_pass(self, df: pd.DataFrame) -> Set[str]:
        """Process CSV data in a single efficient pass, extracting n-grams."""
        ngrams = set()
        
        for _, row in df.iterrows():
            for col in df.columns:
                if col.lower() == 'id':
                    continue
                    
                value = row[col]
                if pd.isna(value) or value == '' or value == 'nan':
                    continue
                    
                str_value = str(value)
                _, extracted_ngrams = self.process_obj(str_value)
                ngrams.update(extracted_ngrams)
                    
        return ngrams

    def _process_txt_single_pass(self, lines: List[str]) -> Set[str]:
        """Process text data in a single efficient pass, extracting n-grams."""
        ngrams = set()
        
        for i, line in enumerate(lines):
            if not line.strip():
                continue
                
            str_value = line.strip()
            # if i in self.r:
            #     extracted_ngrams = self.process_text(str_value, idx=True).keys()
            # else:
            #     extracted_ngrams = self.process_text(str_value).keys()
            _, extracted_ngrams = self.process_obj(str_value)
            ngrams.update(extracted_ngrams)
            
        return ngrams
    
    # ===== DATASET PROCESSING METHODS =====

    def process_files(self, file_path: Union[str, Path]) -> Dict:
        """
        Process different file types (JSON, CSV, TXT) and return their data.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Dict with 'data' and 'suffix' keys
        """
        file_path = Path(file_path)
        suffix = file_path.suffix.lower() 
        
        if suffix == '.json':
            with open(file_path, 'r') as f:
                data = json.load(f)
                data = self.parse_stringified_fields(data)
                # logging.info(f'len of data {len(data)}')
                # Convert all values to strings for consistent processing
                def convert_to_str(d):
                    if isinstance(d, dict):
                        return {k: convert_to_str(v) for k, v in d.items()}
                    elif isinstance(d, list):
                        return [convert_to_str(item) for item in d]
                    else:
                        return str(d)
                data = convert_to_str(data)
                
        elif suffix == '.csv':
            data = pd.read_csv(file_path)
            data = data.astype(str)
            
        elif suffix == '.txt':
            with open(file_path, 'r') as f:
                data = f.readlines()
                
        else:
            raise ValueError(f"Unsupported file type: {suffix}")
            
        return {'data': data, 'suffix': suffix}
    
    def preprocess_datasets(self) -> None:
        """
        Process both datasets in a single pass to:
        1. Extract tokens for mapping
        2. Extract token sequences 
        3. Build the token-token graph
        """
        logging.info("Loading datasets from files...")
        # raise KeyError(f'left {self.left_path} right {self.right_path}')
        self.left_file = self.process_files(self.left_path)
        self.right_file = self.process_files(self.right_path)

        if self.homo:
            self.main_attr = max(self.left_weights, key=lambda k: self.left_weights[k]['weight'])
            verify_attr = [key for key in self.left_weights if key != self.main_attr]
            self.verify_numeric_attributes = {key: {'left': defaultdict(float), 'right': defaultdict(float)} for key in verify_attr if self.left_weights[key]['num']}
            # self.verify_short_attrbutes = [key for key in verify_attr if self.left_weights[key]['num'] == False and self.left_weights[key]['long'] == False]
            # self.source_short_weights = defaultdict(lambda: defaultdict(float))
            # raise KeyboardInterrupt(f'{verify_attr} {self.verify_num_attributes}')
        else:
            self.verify_numeric_attributes = None
        self.left_len = len(self.left_file['data'])
        self.right_len = len(self.right_file['data'])

        # raise KeyError(self.left_len)

        # Initialize collections for token analysis
        self.hyphen_tokens = Counter()
        self.normal_tokens = set()

        # PASS 1: Initial processing to identify all tokens
        # self.logger.info("Initial pass - processing left dataset...")
        # _, left_tokens = self._process_dataset(self.left_file, initial=True)
        
        # self.logger.info("Initial pass - processing right dataset...")
        # _, right_tokens = self._process_dataset(self.right_file, initial=True)

        # Build hyphen and merged form mappings
        logging.info(f"Found {len(self.hyphen_tokens)} hyphenated tokens")
        logging.info("Building hyphen and merged form mappings...")

        left_ngrams = self._process_dataset(self.left_file, is_left=True)
        
        # self.logger.info("Refinement pass - processing right dataset...")
        right_ngrams = self._process_dataset(self.right_file, is_left=False)

        # for i in self.r:
        #     value = id_value['right'][i]
        #     self.logger.info(f'right i: {i} key: {key} value: {value}')
        # Store final processed tokens
        self.left_file['tokens'] = left_ngrams
        self.right_file['tokens'] = right_ngrams
        
        # Find common tokens between datasets
        self.used_tokens = right_ngrams.intersection(left_ngrams)
        logging.info(f"Found {len(self.used_tokens)} common tokens between datasets")
        
        self.tokens_mapping = {token: i for i, token in enumerate(self.used_tokens)}
        self.tokens_mapping_rev = {i: token for i, token in enumerate(self.used_tokens)}
        
        logging.info(f"Found {len(self.used_tokens)} common tokens between datasets")
        
        # Now that we have token mappings, build token-token edges from all sequences
        # self.logger.info("Building token-token edges from sequences...")
        # self.token_token_edges = defaultdict(lambda: defaultdict(float))
        
        # # Process all sequences to build token-token edges
        # for sequence in left_sequences + right_sequences:
        #     self.build_token_edges(sequence)
            
        # # Normalize token-token edges
        # self.normalize_token_token_edges()
        # num_edges = sum(len(edges) for edges in self.token_token_edges.values())
        # self.logger.info(f"Built token-token graph with {num_edges} edges")
    
    def _process_dataset(self, file_info: Dict, is_left: bool=False) -> Tuple[Set[str], List[List[str]]]:
        """Process a dataset based on its file type."""
        data, suffix = file_info['data'], file_info['suffix']
        
        if suffix == '.json':
            return self._process_json_single_pass(data, is_left=is_left)
        elif suffix == '.csv':
            return self._process_csv_single_pass(data)
        elif suffix == '.txt':
            return self._process_txt_single_pass(data)
        else:
            self.logger.error(f"Unsupported file type: {suffix}")
            return set(), []
    
    def traverse_json_weights(self, json_obj: List[Dict], attribute_weights=None) -> DefaultDict:
        """Calculate token weights for JSON records."""
        leaf_weights = defaultdict(dict)
        
        for i, record in enumerate(json_obj):    
            # if i in self.l:
            #     print(f"Record {i}")
            #     print(record)    
            def traverse(i, obj, path="", cum_weight=1.0, is_short: bool=False):
                if isinstance(obj, dict):
                    # Get degree (number of branches) at this level
                    filtered_obj = {}
                    for k, v in obj.items():
                        if k.lower() != 'id' and not (isinstance(v, str) and v.lower() == "none"):
                            filtered_obj[k] = v
                    
                    if not filtered_obj:
                        return
                    
                    if not path and attribute_weights:
                        for key, value in filtered_obj.items():
                            # if self.homo and key in self.verify_short_attrbutes:
                            #     attr_weight = 1.0
                            # else:
                            if key.lower() in attribute_weights:
                                attr_weight = attribute_weights[key.lower()].get('weight', cum_weight / len(filtered_obj))
                                is_short = attribute_weights[key.lower()].get('independence')
                            else: 
                                attr_weight = 1.0 / len(attribute_weights)
                                is_short = False
                            # traverse(i, value, key, attr_weight, True if self.homo and key in self.verify_short_attrbutes else False)
                            traverse(i, value, key, attr_weight, is_short)
                    else:
                        # branch_weight = cum_weight / len(filtered_obj)
                        if is_short:
                            branch_weight = cum_weight
                        else:
                            branch_weight = cum_weight / len(filtered_obj)
                        # Traverse each branch with updated weight
                        for key, value in filtered_obj.items():
                            new_path = key if not path else f"{path}.{key}"
                            traverse(i, value, new_path, branch_weight, False)
                        
                elif isinstance(obj, list):
                    # For lists, degree is the length of list
                    filtered_items = [item for item in obj if not (isinstance(item, str) and item.lower() == "none")]
                    degree = len(filtered_items)
                    if degree == 0:
                        return
                    if is_short:
                        branch_weight = cum_weight
                    else:
                        branch_weight = cum_weight / degree
                    # branch_weight = cum_weight / degree
                    for j, item in enumerate(filtered_items):
                        new_path = f"{path}[{j}]"
                        traverse(i, item, new_path, branch_weight, False)
                        
                elif obj is not None and obj != "":
                    # Leaf node found - extract tokens and assign weights
                    str_value = str(obj)
                    # if i in self.l:
                    #     logging.info(f"Record {i} str_value: {str_value}")
                    # tokens = self.process_text(str_value).keys()
                    _, tokens = self.process_obj(str_value)
                    if not tokens:
                        return
                    token_weight = cum_weight / len(tokens)
                    # if i in self.l:
                    #     logging.info(f"Record {i} tokens: {tokens} weight {token_weight}")
                    
                    # if is_short:
                    #     for token in tokens:
                    #         if token in self.tokens_mapping:
                    #             token_id = self.tokens_mapping[token]
                    #             self.source_short_weights[i][token_id] = self.source_short_weights[i].get(token_id, 0.0) + token_weight
                    # else:
                    for token in tokens:
                        if token in self.tokens_mapping:
                            token_id = self.tokens_mapping[token]
                            leaf_weights[i][token_id] = leaf_weights[i].get(token_id, 0.0) + token_weight
            
            traverse(i, record)
            # if i in self.l:
            # # Print formatted JSON for debugging
            #     formatted_json = json.dumps(record, indent=4, sort_keys=True)
            #     logging.info(f"Record {i} JSON structure:")
            #     logging.info(formatted_json)
            #     logging.info({self.tokens_mapping_rev[id]: value for id, value in leaf_weights[i].items()})
                # self.logger.info({self.tokens_mapping_rev[id]: value for id, value in self.source_short_weights[i].items()})
        return leaf_weights

    def traverse_csv_weights(self, df: pd.DataFrame, attribute_weights=None) -> Dict:
        """Calculate token weights for CSV records."""
        token_weights = {}
        valid_columns = [col for col in df.columns if col.lower() != 'id']
        
        # Default column weights if not provided
        if attribute_weights is None:
            num_columns = len(valid_columns)
            col_weights = {col: 1.0 / num_columns for col in valid_columns} if num_columns > 0 else {}
        else:
            col_weights = attribute_weights
            
        for i, row in df.iterrows():
            token_weights[i] = {}
            
            for col in valid_columns:
                value = row[col]
                if pd.isna(value) or value == '' or value == 'nan':
                    continue
                    
                _, tokens = self.process_obj(str(value))
                # if i in self.l:
                #     logging.info(f'i={i} col={col} value={value} tokens={tokens}')
                if not tokens:
                    continue
                    
                # Get column weight
                col_weight = col_weights[col].get('weight', 1.0)
                is_independence = col_weights[col].get('independence')
                if is_independence:
                    weight_per_token = col_weight
                else:
                    weight_per_token = col_weight / len(tokens)
                # weight_per_token = col_weight / len(tokens)
                
                # Add token weights
                for token in tokens:
                    if token in self.tokens_mapping:
                        token_id = self.tokens_mapping[token]
                        token_weights[i][token_id] = token_weights[i].get(token_id, 0.0) + weight_per_token
        
        return token_weights

    def traverse_txt_weights(self, txt: List[str]) -> DefaultDict:
        """Calculate token weights for text records."""
        token_weights = defaultdict(dict)
        
        for i, line in enumerate(txt):
            _, tokens = self.process_obj(line.strip())
            if not tokens:
                continue
                
            weight = 1.0 / len(tokens)
            
            for token in tokens:
                if token in self.tokens_mapping:
                    token_id = self.tokens_mapping[token]
                    token_weights[i][token_id] = token_weights[i].get(token_id, 0.0) + weight
                    
        return token_weights
    
    def count_token_targets(self, right_file: Dict) -> DefaultDict:
        """
        Count token occurrence in the target dataset and calculate edge weights.
        
        Args:
            right_file: Processed right dataset
            
        Returns:
            Dict mapping token_id to dict of target_id to weight
        """
        token_target_edges = defaultdict(dict)
        data, suffix = right_file['data'], right_file['suffix']
        
        # Process based on file type
        # token_target_obj = defaultdict(dict)
        target_token_edges = defaultdict(defaultdict)
        if suffix == '.json':
            if self.homo:
                self._process_targets_json(data, token_target_edges, target_token_edges=target_token_edges)
            else:
                self._process_targets_json(data, token_target_edges, target_token_edges=target_token_edges)
        elif suffix == '.csv':
            self._process_targets_csv(data, token_target_edges)
        elif suffix == '.txt':
            self._process_targets_txt(data, token_target_edges)
        
        right_len = len(data)
        # token_target_obj = defaultdict(dict)
        # Normalize edge weights
        for token_id, target_edges in token_target_edges.items():
            num_edges = len(target_edges)
            if num_edges > 0:
                # Calculate IDF factor once per token
                idf_factor = math.log10((right_len - num_edges + 0.5) / (num_edges + 0.5) + 1.0)
                self.token_weight[token_id] = idf_factor
                # Regular weights (used when homo=False)
                token_target_edges[token_id] = {target: idf_factor for target in target_edges}
                    # Store specialized weights for homo=True case
        # target_token_edges = defaultdict(dict)

        # homo v1
        # if self.homo:
        #     for target_idx, token_sets in target_token_sets.items():
        #         for set_idx, token_set in token_sets.items():
        #             target_token_set_values[target_idx][set_idx] = sum([self.token_weight[token_id] for _, token_id in enumerate(token_set)])
        #         if target_idx in self.r:
        #             self.logger.info(f'target{target_idx}_token_set_values={target_token_set_values[target_idx]}')
        #             target_set_dict = target_token_sets[target_idx]
        #             for target_set_id, token_set in target_set_dict.items():
        #                 token_rev = [self.tokens_mapping_rev[token_id] for _, token_id in enumerate(token_set)]
        #                 self.logger.info(f'set_id{target_set_id}={token_rev}')
        return token_target_edges, target_token_edges
    
    def _process_targets_json(self, data: List[Dict], token_target_edges: DefaultDict, target_token_edges: DefaultDict) -> None:
        """Process JSON data for token-target edges."""
               
        def traverse_json_targets(target_id, obj, token_target_edges, target_token_edges, target_token_label: bool=False, cum_weight: float=1.0):
            if isinstance(obj, dict):
                filtered_obj = {}
                for k, v in obj.items():
                    if k != 'id' and not (isinstance(v, str) and v.lower() == "none"):
                        filtered_obj[k] = v
                
                if not filtered_obj:
                    return
                for key, value in obj.items():
                    if self.homo and key in self.main_attr:
                        attr_weight = self.right_weights[key].get('weight', cum_weight / len(filtered_obj))
                        traverse_json_targets(target_id, value, token_target_edges, target_token_edges, target_token_label=True, cum_weight=attr_weight)
                    else: 
                        branch_weight = cum_weight / len(filtered_obj)
                        traverse_json_targets(target_id, value, token_target_edges, target_token_edges, target_token_label=target_token_label, cum_weight=branch_weight)
            elif isinstance(obj, list):
                filtered_items = [item for item in obj if not (isinstance(item, str) and item.lower() == "none")]
                degree = len(filtered_items)
                if degree == 0:
                    return
                branch_weight = cum_weight / degree
                for item in filtered_items:
                    traverse_json_targets(target_id, item, token_target_edges, target_token_edges, target_token_label=target_token_label, cum_weight=branch_weight)
            elif obj is not None and obj != "":
                str_value = str(obj)
                if self.homo and target_token_label:
                    obj_key, tokens = self.process_obj(str_value)
                    # target_sets[target_idx][obj_key] = set()
                    tokens = [token for token in tokens if token in self.tokens_mapping]
                    if len(tokens) > 0:
                        # weight = 1.0 / len(tokens)
                    
                        for token in tokens:
                            # if token in self.tokens_mapping:
                            token_id = self.tokens_mapping[token]
                            token_target_edges[token_id][target_id] = 0.0  # Will normalize later
                            target_token_edges[target_id][token_id] = target_token_edges[target_id].get(token_id, 0.0) + cum_weight
                            # token_target_sets_edges[token_id][target_idx][obj_key] = True
                            # target_sets[target_idx][obj_key].add(token_id)
                            # token_target_sets_edges[token_id][target_idx] = obj_key
                else:
                    # tokens = self.process_text(str_value).keys()   
                    _, tokens = self.process_obj(str_value)
                    #
                    
                    for token in tokens:
                        if token in self.tokens_mapping:
                            token_id = self.tokens_mapping[token]
                            token_target_edges[token_id][target_id] = 0.0  # Will normalize later

        for target_id, obj in enumerate(data):
            traverse_json_targets(target_id=target_id, obj=obj, token_target_edges=token_target_edges, target_token_edges=target_token_edges)
                    
    
    def _process_targets_csv(self, data: pd.DataFrame, token_target_edges: DefaultDict) -> None:
        """Process CSV data for token-target edges."""
        for i, row in data.iterrows():
            for col in data.columns:
                value = row[col]
                if pd.notna(value) and value != '':
                    _, tokens = self.process_obj(str(value))
                    
                    for token in tokens:
                        if token in self.tokens_mapping:
                            token_id = self.tokens_mapping[token]
                            token_target_edges[token_id][i] = 0.0  # Will normalize later
    
    def _process_targets_txt(self, data: List[str], token_target_edges: DefaultDict) -> None:
        """Process text data for token-target edges."""
        for i, line in enumerate(data):
            if not line.strip():
                continue
                
            _, tokens = self.process_obj(line.strip())
            # if i in self.r:
            #     logging.info(f'{i} line={line} tokens={tokens}')
            
            for token in tokens:
                if token in self.tokens_mapping:
                    token_id = self.tokens_mapping[token]
                    token_target_edges[token_id][i] = 0.0  # Will normalize later
    
    # ===== MATRIX OPERATIONS =====
    @staticmethod
    def create_sparse_vector(token_weight, vector_size):
        """
        Create a sparse vector from a token weight dictionary.
        
        Args:
            token_weight: Dictionary mapping token_id to weight
            vector_size: Size of the vector (max token_id + 1)
            
        Returns:
            scipy.sparse.csr_matrix: Sparse vector
        """
        # Extract indices and data
        indices = list(token_weight.keys())
        data = list(token_weight.values())
        
        # Create sparse vector
        vector = sparse.csr_matrix(
            (data, (np.zeros(len(indices)), indices)), 
            shape=(1, vector_size)
        )
        
        return vector

    @staticmethod
    def create_sparse_matrix(edges: Dict[int, Dict[int, float]], 
                            num_rows: Optional[int] = None, 
                            num_cols: Optional[int] = None) -> sparse.csr_matrix:
        """
        Convert edge dictionary to a sparse matrix.
        
        Args:
            edges: Dict mapping row indices to dict mapping column indices to weights
            num_rows: Number of rows in matrix (default: max row index + 1)
            num_cols: Number of columns in matrix (default: max column index + 1)
            
        Returns:
            CSR sparse matrix with the edge weights
        """
        if not edges:
            return sparse.csr_matrix((0, 0))
            
        rows, cols, data = zip(*[
            (row, col, weight) 
            for row, connections in edges.items() 
            for col, weight in connections.items()
        ])
        
        if num_rows is None:
            num_rows = max(rows) + 1 if rows else 0
        if num_cols is None:
            num_cols = max(cols) + 1 if cols else 0
            
        return sparse.csr_matrix((data, (rows, cols)), shape=(num_rows, num_cols))
    
    # ===== MAIN METHODS =====
    
    def block_datasets(self, left_path, right_path, left_weights=None, right_weights=None, homo=False, problematic_attributes=None):
        """
        Main function to block datasets using token sequences and random walk.
        
        Args:
            left_path: Path to left dataset
            right_path: Path to right dataset
            left_weights: Optional weights for left attributes
            right_weights: Optional weights for right attributes
            
        Returns:
            candidate_set_df: DataFrame with candidate matches
            left_file: Processed left file
            right_file: Processed right file
        """
        logging.info(f"Starting blocking with k={self.k}, walk_len={self.walk_len}")
        self.left_path = left_path
        self.right_path = right_path
        self.left_weights = left_weights
        # self.right_weights = right_weights
        self.homo = homo
        if self.homo:
            self.right_weights = self.left_weights
        else:
            self.right_weights = right_weights

        self.problematic_attributes_count = {attr: Counter() for attr in problematic_attributes.keys()} if problematic_attributes else None
        self.problematic_attributes_threshold = {attr: value for attr, value in problematic_attributes.items()} if problematic_attributes else None
        # raise KeyError(self.problematic_attributes_count)
        # self.logger.info(f'left_weights={self.left_weights} right_weights={self.right_weights}')

        # ===== PHASE 1: PREPROCESSING =====
        # Extract tokens, build token mappings, and construct token-token graph
        self.preprocess_datasets()
        num_nodes = len(self.used_tokens)
        
        # ===== PHASE 2: BUILD ENTITY-TOKEN EDGES =====
        logging.info("Building entity-token relationships...")
        edges = {"source_token": defaultdict(dict), "token_target": defaultdict(dict)}
        
        # Source-token edges (left dataset to tokens)
        if self.left_file['suffix'] == '.json':
            edges['source_token'] = self.traverse_json_weights(
                self.left_file['data'], attribute_weights=self.left_weights)
        elif self.left_file['suffix'] == '.csv':
            edges['source_token'] = self.traverse_csv_weights(
                self.left_file['data'], attribute_weights=self.left_weights)
        elif self.left_file['suffix'] == '.txt':
            edges['source_token'] = self.traverse_txt_weights(self.left_file['data'])

        # Token-target edges (tokens to right dataset)
        target_token_edges = defaultdict(dict)
        
        edges['token_target'], target_token_edges = self.count_token_targets(right_file=self.right_file)

        if self.homo:
            # homo v1
            # token_to_sets_rows = []
            # token_to_sets_cols = []
            # token_to_sets_data = []
            # set_id_counter = 0
            # target_set_mapping = {}  # Maps (row_B, set_id) to a global set index
            # target_set_mapping_rev = {}
            # set_values = []  # Stores the value of each set

            # for target_id, token_set_dict in target_token_set_values.items():
            #     for local_set_id, token_value in token_set_dict.items():
            #         global_set_id = set_id_counter
            #         target_set_mapping[(target_id, local_set_id)] = global_set_id
            #         target_set_mapping_rev[global_set_id] = (target_id, local_set_id)
            #         # Calculate set value
            #         set_values.append(token_value)
            #         set_id_counter += 1

            # for token_id, target_set_dict in token_target_obj.items():
            #     for target_id, local_set_id in target_set_dict.items():
            #         global_set_id = target_set_mapping[(target_id, local_set_id)]
            #         token_to_sets_rows.append(token_id)
            #         token_to_sets_cols.append(global_set_id)
            #         token_to_sets_data.append(1)  # Binary connection

            # num_sets = set_id_counter
            # token_to_set_matrix = csr_matrix(
            #     (token_to_sets_data, (token_to_sets_rows, token_to_sets_cols)), 
            #     shape=(num_nodes, num_sets)
            # )
            # self.logger.info(f"Matrix token_to_set_matrix shape: {token_to_set_matrix.shape}, nnz: {token_to_set_matrix.nnz}")
            # set_to_target_rows = []
            # set_to_target_cols = []
            # set_to_target_data = []
            
            # for (target_id, local_set_id), global_set_id in target_set_mapping.items():
            #     set_to_target_rows.append(global_set_id)
            #     set_to_target_cols.append(target_id)
            #     set_to_target_data.append(1)



            # set_to_target_matrix = csr_matrix(
            #     (set_to_target_data, (set_to_target_rows, set_to_target_cols)), 
            #     shape=(num_sets, self.right_len)
            # )

            # set_values_diag = diags(set_values)

            # homo v2
            # homo_edges = {"target_token": defaultdict(dict), "token_source": defaultdict(dict)}
            # if self.right_file['suffix'] == '.json':
            #     homo_edges['target_token'] = self.traverse_json_weights(
            #     self.right_file['data'], attribute_weights=self.left_weights)
            # elif self.right_file['suffix'] == '.csv':
            #     homo_edges['target_token'] = self.traverse_csv_weights(
            #         self.right_file['data'], attribute_weights=self.left_weights)
            # elif self.right_file['suffix'] == '.txt':
            #     homo_edges['target_token'] = self.traverse_txt_weights(self.right_file['data'])

            # homo_edges['token_source'], _, _ = self.count_token_targets(right_file=self.left_file)

            # homo v3
            # homo_edges = {"source_short": self.source_short_weights}
            # expected_keys = set(range(self.left_len))
            # actual_keys = set(self.source_short_weights.keys())
            # missing_keys = expected_keys - actual_keys
            # raise KeyError(f'missing_keys {missing_keys}')
            # homo v4
            homo_edges = {"target_token": target_token_edges}

        # ===== PHASE 3: CONVERT TO MATRICES =====
        logging.info("Converting to sparse matrices...")
        matrices = {
            'source_token': self.create_sparse_matrix(edges['source_token'], num_cols=num_nodes),
            'token_target': self.create_sparse_matrix(edges['token_target'], num_rows=num_nodes),
        }

        # col_sum = np.array(matrices['token_target'].sum(axis=0)).ravel()  # Shape: (n_cols,)

        # # Step 2: Compute inverse square root
        # inv_sqrt = np.where(col_sum > 0, 1.0 / col_sum, 0.0)  # Avoid division by zero

        # # Step 3: Create a diagonal matrix of scaling factors
        # D = sparse.diags(inv_sqrt)  # Sparse diagonal matrix

        # # Step 4: Normalize: A * D (column-wise normalization)
        # matrices['token_target'] = matrices['token_target'] @ D

        if self.homo:
            # homo_matrices = {
            # 'target_token': self.create_sparse_matrix(homo_edges['target_token'], num_cols=num_nodes),
            # 'token_source': self.create_sparse_matrix(homo_edges['token_source'], num_rows=num_nodes),
            # homo_matrices = {
            # 'source_short': self.create_sparse_matrix(homo_edges['source_short'], num_rows=self.left_len, num_cols=num_nodes)
            homo_matrices = {
            'target_token': self.create_sparse_matrix(homo_edges['target_token'], num_rows=self.right_len, num_cols=num_nodes)
        }
        token_weight_vec = self.create_sparse_vector(self.token_weight, vector_size=num_nodes)
        # Log matrix shapes
        for name, matrix in matrices.items():
            logging.info(f"Matrix '{name}' shape: {matrix.shape}, nnz: {matrix.nnz}")

        # ===== PHASE 4: PERSONALIZED RANDOM WALKS =====
        # Perform random walks on token-token graph

        
        # ===== PHASE 5: COMPUTE ENTITY SIMILARITIES =====
        logging.info("Computing entity similarities...")
        P_source_target = matrices['source_token'] @ matrices['token_target']
        # for i in self.l:
        #     for j in self.r:
        #         logging.info(f'source_target from row {i} to {j}: {P_source_target[i, j]}')
        # homo v1
        # if self.homo:
        #     weighted_source_set = matrices['source_token'] @ token_to_set_matrix
        #     for i in self.l:
        #         for (target_id, set_id), global_set_id in target_set_mapping.items():
        #             if target_id in self.r:
        #                 self.logger.info(f'weighted of row {i} to target {target_id} set {set_id}: {weighted_source_set[i, global_set_id]}')
        #     self.logger.info(f"Matrix weighted_source_set shape: {weighted_source_set.shape}, nnz: {weighted_source_set.nnz}")

        #     binary_source_set = matrices['source_token'].sign() @ token_to_set_matrix
        #     for i in self.l:
        #         for (target_id, set_id), global_set_id in target_set_mapping.items():
        #             if target_id in self.r:
        #                 self.logger.info(f'binary of row {i} to target {target_id} set {set_id}: {binary_source_set[i, global_set_id]}')

        #     inv_binary_source_set = binary_source_set.copy()
        #     inv_binary_source_set.data = 1.0 / inv_binary_source_set.data
        #     normalized_weighted_source_set = weighted_source_set.multiply(inv_binary_source_set)
        #     self.logger.info(f"Matrix normalized_weighted_source_set shape: {normalized_weighted_source_set.shape}, nnz: {normalized_weighted_source_set.nnz}")
        #     for i in self.l:
        #         for (target_id, set_id), global_set_id in target_set_mapping.items():
        #             if target_id in self.r:
        #                 self.logger.info(f'normalized of row {i} to target {target_id} set {set_id}: {normalized_weighted_source_set[i, global_set_id]}')
        #     source_set_values = normalized_weighted_source_set @ set_values_diag

            
        #     self.logger.info(f"Matrix set_to_target_matrix shape: {set_to_target_matrix.shape}, nnz: {set_to_target_matrix.nnz}")
        #     source_target_set = source_set_values @ set_to_target_matrix



        #     self.logger.info(f"Matrix source_target_set shape: {source_target_set.shape}, nnz: {source_target_set.nnz}")

        #     source_sums = matrices['source_token'] @ token_weight_vec.transpose()
        #     for i in self.l:
        #         self.logger.info(f'source_sum of row {i}: {source_sums[i, 0]}')
        #     # Calculate denormalized similarity matrix (5×3 sparse matrix)
        #     # P_source_target_denormalize = matrices['source_token'] @ matrices['token_target_denormalize']
        #     for i in self.l:
        #         for j in self.r:
        #             self.logger.info(f'source_target_denormalize from row {i} to {j}: {source_target_set[i, j]}')
        #     # Convert source_sums to a diagonal matrix for broadcasting
        #     source_sums_diag = diags(source_sums.toarray().flatten())
        #     self.logger.info(f"Matrix source_sums_diag shape: {source_sums_diag.shape}, nnz: {source_sums_diag.nnz}")
        #     # Create a matrix of ones with the shape of P_source_target
        #     ones_matrix = csr_matrix(np.ones(P_source_target.shape))
            
        #     # Broadcast source_sums to match P_source_target dimensions
        #     broadcasted_source_sums = source_sums_diag @ ones_matrix
            
        #     self.logger.info(f"Matrix broadcasted_source_sums shape: {broadcasted_source_sums.shape}, nnz: {broadcasted_source_sums.nnz}")

        #     # Calculate union matrix (keeping everything sparse)
        #     union_mat = broadcasted_source_sums + source_target_set - P_source_target

        #     # Convert to arrays only at the end for element-wise division
        #     P = P_source_target / union_mat  # Small epsilon to avoid division by zero
        #     P = np.asarray(P)
        # homo v2
        # if self.homo:
        #     k=40
        #     P = P_source_target.toarray()
        #     self.logger.info('Source target.')
        #     topK_neighbors = np.argsort(-P, axis=1)[:, :k]
        #     for i in self.l:
        #         self.logger.info(f"Row {i}: {topK_neighbors[i]}")
        #         self.logger.info(f"Corresponding values: {P[i][topK_neighbors[i]]}")

        #     P_target_source = homo_matrices['target_token'] @ homo_matrices['token_source']
        #     P_target_source_T = P_target_source.transpose()
        #     P = P_target_source_T.toarray()
        #     self.logger.info('Target source.')
        #     topK_neighbors = np.argsort(-P, axis=1)[:, :k]
        #     for i in self.l:
        #         self.logger.info(f"Row {i}: {topK_neighbors[i]}")
        #         self.logger.info(f"Corresponding values: {P[i][topK_neighbors[i]]}")

        #     topK_neighbors = self.find_k_indices(P_source_target, P_target_source_T, self.k)
        # else:
        #     P = P_source_target.toarray()
        #     self.logger.info(f"Finding top-{self.k} neighbors for each entity...")
        #     topK_neighbors = np.argsort(-P, axis=1)[:, :self.k]
        #     self.logger.info(f"P type: {type(P)}")
        #     self.logger.info(f'P shape: {P.shape}')
        #     self.logger.info(f"Type of topK_neighbors: {type(topK_neighbors)}")
        #     self.logger.info(f"Shape of topK_neighbors: {topK_neighbors.shape}")
        # homo v3
        if self.homo:
            # for i in self.r:
            #     value = target_token_edges[i]
            #     # logging.info(f'row {i}')
            #     for token_id, weight in value.items():
            #         logging.info(f'token: {self.tokens_mapping_rev[token_id]} weight: {weight}')
            target_sum = homo_matrices['target_token'] @ token_weight_vec.transpose()
            filter_matrix = self.filter_sparse_by_row_median(P_source_target)
            row_indices, col_indices = filter_matrix.nonzero()
            for key, id_value in self.verify_numeric_attributes.items():
                numeric_values = np.fromiter(id_value['left'].values(), dtype=float)
                min_value = numeric_values.min()
                max_value = numeric_values.max()
                median_value = np.median(numeric_values)
                std_value = numeric_values.std()
                iqr = np.percentile(numeric_values, 75) - np.percentile(numeric_values, 25)
                lambda_exp = math.log(2) / iqr if iqr > 0 else 1.0
                max_diff = 2 * iqr if iqr > 0 else (max_value - min_value)

                # Log summary
                logging.info(f"Year Distribution Summary for {key}:")
                logging.info(f"  Min: {min_value}, Max: {max_value}, Median: {median_value}, Std: {std_value:.2f}, IQR: {iqr}")
                logging.info(f"Recommended Params — λ (Exp): {lambda_exp:.4f}, max_diff (Linear): {max_diff}")
                
                left_values = np.array([id_value['left'][r] for r in row_indices])
                for i in self.l:
                    value = id_value['left'][i]
                    # logging.info(f'left i: {i} key: {key} value: {value}')
                right_values = np.array([id_value['right'][c] for c in col_indices])
                for i in self.r:
                    value = id_value['right'][i]
                    # logging.info(f'right i: {i} key: {key} value: {value}')

                # ignore_id = np.argmax(P_source_target, axis=1)

                new_values = self.exponential_similarity_vectorized(left_values, right_values, filter_matrix, lambda_exp, max_diff=iqr)

                filter = filter_matrix.copy()
                filter.data = new_values

                row_indices, col_indices = filter.nonzero()
                for idx in range(len(row_indices)):
                    i, j = row_indices[idx], col_indices[idx]
                    if i in self.l and j in self.r:
                        val_filter = filter[i, j]
                        val_filtered_matrix = filter_matrix[i, j]
                        # logging.info(f"[{i}, {j}] -> filter: {val_filter:.4f}, filter_matrix: {val_filtered_matrix:.4f}")


                filter_matrix = filter_matrix.multiply(filter)

            normalized_mask = filter_matrix.copy()
            normalized_mask.data = np.ones_like(normalized_mask.data)

            indptr = filter_matrix.indptr
            data = filter_matrix.data

            for i in range(filter_matrix.shape[0]):
                start, end = indptr[i], indptr[i+1]
                if end > start:
                    row_data = data[start:end]
                    row_cols = filter_matrix.indices[start:end]
                    
                    # Find max value and its positions
                    max_val = row_data.max()
                    max_indices = np.where(row_data == max_val)[0]
                    col_ids = row_cols[max_indices]
                    
                    # Log for debug rows
                    # if i in self.l:
                    #     logging.info(f'Row {i} — top 1 value: {max_val:.4f}, at columns: {col_ids.tolist()}')
                    
                    # If we have more ties than k, apply normalization
                    if len(max_indices) > self.k:
                        # Get target sum values for the tied columns
                        target_sum_vals = np.zeros(len(col_ids))
                        
                        # Extract values from the sparse matrix properly
                        for j, col_id in enumerate(col_ids):
                            if col_id < target_sum.shape[0]:
                                # Get the value - handle both CSR and other sparse formats
                                    # Efficient access for CSR
                                row_start = target_sum.indptr[col_id]
                                row_end = target_sum.indptr[col_id + 1]
                                if row_end > row_start:  # If any non-zero elements
                                    target_sum_vals[j] = target_sum.data[row_start]
                                    # if i in self.l:
                                    #     logging.info(f'col_id {col_id} target_sum {target_sum_vals[j]}')
                        
                        # Handle case where target_sum_vals might contain zeros
                        nonzero_mask = target_sum_vals > 0
                        if np.any(nonzero_mask):
                            # Find maximum non-zero value
                            max_nonzero = np.max(target_sum_vals[nonzero_mask])
                            # if i in self.l:
                            #     logging.info(f'max_nonzero {max_nonzero}')
                            # Calculate normalized weights
                            norm_weights = np.ones_like(target_sum_vals)
                            norm_weights[nonzero_mask] = max_nonzero / target_sum_vals[nonzero_mask]
                            
                            # Apply to normalized mask
                            for j, (idx, weight) in enumerate(zip(max_indices, norm_weights)):
                                normalized_mask.data[start + idx] = weight
                                # if i in self.l:
                                #     logging.info(f'idx: {row_cols[idx]} weight: {weight}')
                
            filter_matrix = filter_matrix.multiply(normalized_mask)


            # self.logger.info(f"source_short matrix shape: {homo_matrices['source_short'].shape}, nnz: {homo_matrices['source_short'].nnz}")
            # short_filter = homo_matrices['source_short'] @ matrices['token_target']
            # short_sum = homo_matrices['source_short'] @ token_weight_vec.transpose()
            # # short_sum = short_sum.multiply(0.5)
            
            # # Get dimensions
            # short_sum = short_sum.toarray().flatten()  # Convert to 1D array for efficient access

            # # Create a copy to avoid modifying the original
            # filtered_matrix = sparse.lil_matrix(short_filter.shape)

            # for i in range(short_filter.shape[0]):
            #     # Get threshold for this row
            #     threshold = short_sum[i]

            #     if abs(threshold) < 1e-10:  # Use small epsilon for floating-point comparison
            #         for j in range(filter_matrix.indptr[i], filter_matrix.indptr[i+1]):
            #             col = filter_matrix.indices[j]
            #             filtered_matrix[i, col] = 1.0

            #     else:        
            #         for j in range(short_filter.indptr[i], short_filter.indptr[i+1]):
            #             col = short_filter.indices[j]
            #             if short_filter.data[j] > 0:
            #                 filtered_matrix[i, col] = 1.0

            # # Create new filtered sparse matrix
            # # Eliminate zeros to maintain sparsity
            # filtered_matrix = filtered_matrix.tocsr()

            # for i in self.l:
            #     for j in self.r:
            #         value = filtered_matrix[i, j]
            #         self.logger.info(f'short_filter from row {i} to {j}: {value}')

            logging.info(f"filter matrix shape: {filter_matrix.shape}, nnz: {filter_matrix.nnz}")
            # self.logger.info(f"filtered matrix shape: {filtered_matrix.shape}, nnz: {filtered_matrix.nnz}")
            # filter_matrix = filter_matrix.multiply(filtered_matrix)
            P = filter_matrix.toarray()
            # self.logger.info(f"Finding top-{self.k} neighbors for each entity...")
            # topK_neighbors = np.argsort(-P, axis=1)[:, :self.k]
            # self.logger.info(f"P type: {type(P)}")
            # self.logger.info(f'P shape: {P.shape}')
            # self.logger.info(f"Type of topK_neighbors: {type(topK_neighbors)}")
            # self.logger.info(f"Shape of topK_neighbors: {topK_neighbors.shape}")

            # topK_neighbors = self.find_k_indices(P_source_target, P_target_source_T, self.k)
        else:
            P = P_source_target.toarray()
        
        logging.info(f"Finding top-{self.k} neighbors for each entity...")
        topK_neighbors = np.argsort(-P, axis=1)[:, :self.k]
        logging.info(f"P type: {type(P)}")
        logging.info(f'P shape: {P.shape}')
        logging.info(f"Type of topK_neighbors: {type(topK_neighbors)}")
        logging.info(f"Shape of topK_neighbors: {topK_neighbors.shape}")    
    
        # ===== PHASE 6: FIND TOP-K NEIGHBORS =====
        
        # def find_topk_with_tolerance(P, k, tolerance=0.000001):
        #     # Get sorted indices in descending order
        #     sorted_indices = np.argsort(-P, axis=1)
            
        #     # Initialize result list
        #     result = []
            
        #     # Process each row
        #     for i in range(P.shape[0]):
        #         # Get the top k indices for this row
        #         topk_indices = sorted_indices[i, :k]
                
        #         # Get the value of the kth element
        #         if k <= P.shape[1]:
        #             kth_value = P[i, topk_indices[-1]]
                    
        #             # Find additional indices with values close to the kth value
        #             additional_indices = []
        #             for j in range(k, P.shape[1]):
        #                 idx = sorted_indices[i, j]
        #                 if abs(P[i, idx] - kth_value) <= tolerance:
        #                     additional_indices.append(idx)
        #                 else:
        #                     # We can break early since indices are sorted
        #                     break
                    
        #             # Combine top-k and additional indices
        #             row_indices = np.concatenate([topk_indices, np.array(additional_indices)])
        #         else:
        #             # If k is larger than the number of columns, just return all columns
        #             row_indices = sorted_indices[i, :P.shape[1]]
                
        #         result.append(row_indices)
    
        #     return result
        # topK_neighbors = find_topk_with_tolerance(P, self.k, tolerance=0.000001)
        # Log direct connections for debugging
        # if self.l and self.r:
        #     logging.info("\n=== Direct N-gram Connections (Source → N-gram → Target) ===")
            
            # for i in self.l:
            #     for token_id, src_weight in edges['source_token'].get(i, {}).items():
            #         if token_id not in self.tokens_mapping_rev:
            #             continue
                        
            #         ngram = self.tokens_mapping_rev[token_id]
                    
            #         # Get direct n-gram-target connections
            #         for target, tgt_weight in edges['token_target'].get(token_id, {}).items():
            #             if target in self.r:
            #                 tgt_weight_norm = matrices['token_target'][token_id, target]
            #                 path_prob = src_weight * tgt_weight_norm
            #                 logging.info(f"Direct Path: {i} → '{ngram}' → {target} | Prob: {path_prob:.6f} | Weights: ({src_weight:.4f}, {tgt_weight_norm:.4f})")
        
        # Log debug info with n-gram analysis
        if self.homo:
            self._log_debug_info(P, topK_neighbors)
        else:
            self._log_debug_info(P, topK_neighbors)

        # topK_neighbors = np.argsort(-P, axis=1)[:, :self.k]
        # ===== PHASE 7: CREATE CANDIDATE PAIRS =====
        topk_values = [1,2,5,10,20,50,100]

        logging.info("Creating candidate pairs...")
        # for i in topk_list:
        #     if i <= self.k:
        #         tmp_candidate_set_df = blocking_utils.topK_neighbors_to_candidate_set(topK_neighbors[:, :i])
        #         self.candidate_set_df[i] = tmp_candidate_set_df
        self.candidate_set_df = {
            k_val: blocking_utils.topK_neighbors_to_candidate_set(topK_neighbors[:, :k_val])
            for k_val in topk_values if k_val <= self.k
        }

        # self.candidate_set_df = blocking_utils.topK_neighbors_to_candidate_set(topK_neighbors)
        filtered_data = {}
        if self.problematic_attributes_count:
            for attr, counter in self.problematic_attributes_count.items():
                if not counter:
                    continue
                    
                total_values = sum(counter.values())
                filtered_values = {}
                
                for value, count in counter.most_common():
                    frequency = count / total_values
                    
                    # Apply thresholds
                    if frequency >= self.problematic_attributes_threshold[attr]['min_frequency_threshold'] or count >= self.problematic_attributes_threshold[attr]['min_records_threshold']:
                        filtered_values[value] = {
                            'count': count,
                            'frequency': round(frequency, 4)
                        }
                if filtered_values:
                    filtered_data[attr] = filtered_values
        
        with open(f"{self.folder_root}/excluded_attributes.txt", 'w') as f:
            json.dump(filtered_data, f, indent=2)
        
        # print(f"Saved {len(filtered_data)} attributes to {filename}")
        # Evaluate against golden dataset if available
        # self._evaluate_candidates()
        
        return self.candidate_set_df, self.left_file, self.right_file
    

    def exponential_similarity_vectorized(self, left_array, right_array, filter_matrix, lambda_exp, max_diff):
        """Vectorized exponential similarity with cutoff for arrays."""
        # Get nonzero indices once
        row_indices, col_indices = filter_matrix.nonzero()
        data = filter_matrix.data
        
        # Compute differences at nonzero positions
        diffs = np.abs(left_array - right_array)
        
        # Initialize similarities array - we'll set values based on conditions
        similarities = np.zeros(len(diffs))
        revised_mask = np.zeros(len(similarities), dtype=bool)
        top1_mask = np.zeros(len(similarities), dtype=bool)
        exact_match_mask = np.zeros(len(similarities), dtype=bool)
        # Create top1 mask (initially all False)
        # Find top-1 elements in each row of the matrix
        indptr = filter_matrix.indptr
        for i in range(filter_matrix.shape[0]):
            start, end = indptr[i], indptr[i+1]
            if end > start:
                row_data = data[start:end]
                max_val = row_data.max()
                max_indices = np.where(row_data == max_val)[0]
                
                # if i in self.l:
                #     col_ids = col_indices[start:end][max_indices]
                #     logging.info(f'Row {i} — top 1 value: {max_val:.4f}, at columns: {col_ids.tolist()}')
                if len(max_indices) <= self.k:
                    top1_mask[start + max_indices] = True  # set mask only for unique top-1
                else:
                    for idx in max_indices:
                        local_idx = start + idx
                        if diffs[local_idx] == 0:
                            exact_match_mask[local_idx] = True
                        else:
                            revised_mask[local_idx] = True

                # if i in self.l:
                #     for local_idx in range(start, end):
                #         j = col_indices[local_idx]
                #         if j in self.r:
                #             logging.info(f"[Row {i}, Col {j}] — diff: {diffs[local_idx]:.4f}")

        # 2. Zero values get similarity 1.0
        zero_mask = (left_array == 0) | (right_array == 0)
        similarities[zero_mask] = 1.0
        similarities[top1_mask] = 1.0
        similarities[exact_match_mask] = 2.0
        # 3. Calculate exponential similarity for all remaining positions
        # remaining_mask = ~(top1_mask | zero_mask | exact_match_mask)
        # similarities[remaining_mask] = np.exp(-lambda_exp * diffs[remaining_mask])

        # revise
        revised_mask  = revised_mask & ~zero_mask
        similarities[revised_mask] = 2.0 * np.exp(-lambda_exp * diffs[revised_mask])
        remaining_mask2 = ~(zero_mask | top1_mask | exact_match_mask | revised_mask)
        similarities[remaining_mask2] = np.exp(-lambda_exp * diffs[remaining_mask2])
        # 4. Apply cutoff for large differences
        # cutoff_mask = (diffs > max_diff) & remaining_mask
        # similarities[cutoff_mask] = 0.0
        
        #revise v2
        # cutoff_mask = (diffs > max_diff) & revised_mask
        # similarities[cutoff_mask] = 1.0
        cutoff_mask = (diffs > max_diff) & revised_mask
        similarities[cutoff_mask] = 1.0
        cutoff_mask2 = (diffs > max_diff) & remaining_mask2
        similarities[cutoff_mask2] = 0.0

        
        # Log results for debugging
        logging.info('--- After applying masks ---')
        for i in range(filter_matrix.shape[0]):
            start, end = indptr[i], indptr[i+1]
            if end <= start:
                continue
            for local_idx in range(start, end):
                j = col_indices[local_idx]
                if i in self.l and j in self.r:
                    logging.info(
                        f"[After Mask] Row {i}, Col {j} — diff: {diffs[local_idx]:.4f}, similarity: {similarities[local_idx]:.4f}"
                    )
        
        return similarities


    def filter_sparse_by_row_median(self, sparse_matrix):
        """
        Keep only values greater than the row-wise median for each row in a sparse matrix.
        Values <= median are set to zero. Assumes nonnegative values.

        Args:
            sparse_matrix (csr_matrix): Input sparse matrix

        Returns:
            csr_matrix: Filtered sparse matrix
        """
        if not sparse.isspmatrix_csr(sparse_matrix):
            sparse_matrix = sparse_matrix.tocsr()

        rows, cols = sparse_matrix.shape
        data, indices, indptr = [], [], [0]

        for i in range(rows):
            row_start, row_end = sparse_matrix.indptr[i], sparse_matrix.indptr[i+1]
            row_data = sparse_matrix.data[row_start:row_end]
            row_indices = sparse_matrix.indices[row_start:row_end]

            if row_data.size == 0:
                indptr.append(indptr[-1])
                continue

            median_val = np.median(row_data)
            # if i in self.l:
                # logging.info(f'median_val is {median_val}')
            mask = row_data >= median_val

            data.extend(row_data[mask])
            indices.extend(row_indices[mask])
            indptr.append(indptr[-1] + np.sum(mask))

        filtered_matrix = sparse.csr_matrix((data, indices, indptr), shape=(rows, cols))
        return filtered_matrix


    def _log_debug_info(self, P, topK_neighbors):
        """Log debug information for specified indices, including n-gram information."""
        # output topK neighbors
        # Create an array to store the number of nodes and neighbors
        with open(f"{self.folder_root}/top{self.k}_neighbors.txt", "w") as f:
            f.write(f"{len(topK_neighbors)} {len(topK_neighbors[0])}\n")  # First line: num_nodes num_neighbors
            # raise KeyError('sss')
            # Write each node's top-k neighbors
            for i in range(len(topK_neighbors)):
                neighbors = topK_neighbors[i]
                values = P[i, neighbors]
                pairs = []
                for j in range(len(neighbors)):
                # Format as (neighbor, value) tuple
                    pairs.append(f"({neighbors[j]}, {values[j]})")
                pairs_str = " ".join(pairs)
                f.write(f"{pairs_str}\n")

        if not self.l or not self.r:
            return

        # for i in self.l:
        #     # logging.info(f"Row {i} top neighbors: {topK_neighbors[i]}")
        #     values = P[i, topK_neighbors[i]]
        #     log_pairs = [pair for pair in zip(topK_neighbors[i], values)]
        #     logging.info(f"Corresponding values: {log_pairs}")
        #     for j in self.r:
        #         if j < P.shape[1]:
        #             logging.info(f'Target node {j} final score: {P[i,j]}')
        
        # Log information about n-grams that contribute to matches
        logging.info("\n=== N-gram Analysis ===")
        for i in self.l:
            entity_ngrams = {}
            
            # Find all n-grams for this entity
            for ngram, token_id in self.tokens_mapping.items():
                # Check if this n-gram has a weight for this entity
                if hasattr(self, 'edges') and 'source_token' in self.edges and i in self.edges['source_token'] and token_id in self.edges['source_token'][i]:
                    entity_ngrams[ngram] = self.edges['source_token'][i][token_id]
            
            # Sort by weight
            sorted_ngrams = sorted(entity_ngrams.items(), key=lambda x: x[1], reverse=True)
            
            # Log top n-grams
            logging.info(f"\nTop n-grams for source entity {i}:")
            for ngram, weight in sorted_ngrams[:10]:  # Show top 10
                logging.info(f"  {ngram}: {weight:.4f}")
                
                # Find which target entities have this n-gram
                if hasattr(self, 'edges') and 'token_target' in self.edges:
                    token_id = self.tokens_mapping[ngram]
                    if token_id in self.edges['token_target']:
                        for target_id, target_weight in self.edges['token_target'][token_id].items():
                            if target_id in self.r:
                                logging.info(f"    → Target {target_id}: {target_weight:.4f}")

    def find_k_indices(self, A, B, k):
        rows = A.shape[0]
        top_limit = min(5*k, A.shape[1])
        result = []
        
        logging.info(A.shape)
        logging.info(type(A))
        logging.info(B.shape)
        logging.info(type(B))
        # Convert sparse matrices to dense format at once
        A_dense = A.toarray() if isinstance(A, sparse.csr_matrix) else A
        B_dense = B.tocsr().toarray() if isinstance(B, (sparse.csr_matrix, sparse.csc_matrix)) else B
        
        # Get top indices for all rows at once using matrix operation
        top_indices_A = np.argsort(-A_dense, axis=1)[:, :top_limit]  # Negative for descending order
        top_indices_B = np.argsort(-B_dense, axis=1)[:, :top_limit]
        
        for r in range(rows):
            row_result = []
            used_indices = set()
            p = 1
            
            # Convert to sets for faster lookup
            top_A = set(top_indices_A[r])
            top_B = set(top_indices_B[r])
            
            # Get common indices
            common_indices = list(top_A & top_B)
            if not common_indices:
                result.append(row_result)
                continue
            
            # Sort only common indices
            sorted_common = sorted(common_indices, 
                                key=lambda i: max(A_dense[r][i], B_dense[r][i]), 
                                reverse=True)
            
            while len(row_result) < k and p <= len(sorted_common):
                # Get unused index with highest value
                candidates = set(sorted_common[:p]) - used_indices
                if candidates:
                    best_idx = max(candidates, 
                                key=lambda i: max(A_dense[r][i], B_dense[r][i]))
                    row_result.append(best_idx)
                    used_indices.add(best_idx)
                p += 1
                
            result.append(row_result)
        
        return result
    
    @staticmethod
    def analyze_hyphenated_tokens(token_set):
        """
        Analyze a set of tokens for hyphenated words and count hyphens in each token.
        
        Args:
            token_set: A set or list of tokens
            
        Returns:
            dict: Dictionary mapping hyphenated tokens to their hyphen counts
        """
        hyphen_counts = {}
        
        for token in token_set:
            hyphen_count = token.count('-')
            if hyphen_count > 0:
                hyphen_counts[token] = hyphen_count
        
        return hyphen_counts

    @staticmethod
    def parse_stringified_fields(records):
        # def try_parse(val):
        #     if isinstance(val, str):
        #         val = val.strip()
        #         if val.lower() == "none":
        #             return None
        #         try:
        #             parsed = ast.literal_eval(val)
        #             return parsed
        #         except (ValueError, SyntaxError):
        #             return val.strip('"')  # Remove extra quotes like '"HP Enterprise"'
        #     return val

        # cleaned_records = []
        # for record in records:
        #     cleaned = {k: try_parse(v) for k, v in record.items()}
        #     cleaned_records.append(cleaned)
        # return cleaned_records
        import ast

        def try_parse(val):
            if isinstance(val, str):
                val = val.strip()
                if val.lower() == "none":
                    return None

                # Only attempt literal_eval if it looks like a Python/JSON literal
                if (
                    (val.startswith("{") and val.endswith("}")) or
                    (val.startswith("[") and val.endswith("]")) or
                    (val.startswith("(") and val.endswith(")")) or
                    (val.startswith('"') and val.endswith('"')) or
                    (val.startswith("'") and val.endswith("'")) or
                    val.isdigit()
                ):
                    try:
                        return ast.literal_eval(val)
                    except (ValueError, SyntaxError):
                        # Fallback: remove surrounding quotes
                        return val.strip('"').strip("'")

                # If it's just a normal string (like 9457092#12466405), return as-is
                return val.strip('"').strip("'")

            return val

        cleaned_records = []
        for record in records:
            cleaned = {k: try_parse(v) for k, v in record.items()}
            cleaned_records.append(cleaned)
        return cleaned_records