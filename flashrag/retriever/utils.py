import json
import os
import warnings
from typing import Dict, Any, Union, List, Dict
import numpy as np
import datasets
import re
import langid
from transformers import AutoTokenizer, AutoModel, AutoConfig
from flashrag.utils import get_device

_has_printed_instruction = False  # trigger instruction print once

def convert_numpy(obj: Union[Dict, list, np.ndarray, np.generic]) -> Any:
    """Recursively convert numpy objects in nested dictionaries or lists to native Python types."""
    if isinstance(obj, dict):
        return {k: convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy(i) for i in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()  # Convert numpy arrays to lists
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()  # Convert numpy scalars to native Python scalars
    elif isinstance(obj, np.float32):
        return float(obj)
    else:
        return obj  # Return the object as-is if it's neither a dict, list, nor numpy type


def judge_zh(input_str: str):
    assert isinstance(input_str, str), input_str
    if len(input_str) == 0:
        return False
    detect_result = langid.classify(input_str)
    if detect_result[0] == 'zh':
        return True
    else:
        return False
    #return bool(re.search(r'[\u4e00-\u9fff]', input_str))


# Default token pattern of bm25s: words of two or more characters.
BM25S_TOKEN_PATTERN = r"(?u)\b\w\w+\b"
# Chinese has no spaces between words, so a run of Chinese characters is split into overlapping pairs:
# "北京大学" -> "北京", "京大", "大学". A character standing alone is kept, other words are matched as above.
_HAN = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff"
BM25S_ZH_TOKEN_PATTERN = (
    rf"(?=([{_HAN}]{{2}}|(?<![{_HAN}])[{_HAN}]|(?<![^\W{_HAN}])[^\W{_HAN}]{{2,}}))"
)
BM25S_TOKEN_PATTERN_FILE = "token_pattern.json"


def save_bm25s_token_pattern(index_path: str, token_pattern: str):
    with open(os.path.join(index_path, BM25S_TOKEN_PATTERN_FILE), "w", encoding="utf-8") as f:
        json.dump({"token_pattern": token_pattern}, f)


def load_bm25s_token_pattern(index_path: str, is_zh: bool = False) -> str:
    """Load the pattern that the index was built with, so that queries are split like the documents."""
    pattern_path = os.path.join(index_path, BM25S_TOKEN_PATTERN_FILE)
    if os.path.exists(pattern_path):
        with open(pattern_path, "r", encoding="utf-8") as f:
            return json.load(f)["token_pattern"]
    if is_zh:
        warnings.warn(
            f"The bm25s index in {index_path} was built by an older version that does not split Chinese text, "
            "so most Chinese queries will find nothing. Please rebuild the index."
        )
    return BM25S_TOKEN_PATTERN


def convert_numpy(obj: Union[Dict, list, np.ndarray, np.generic]) -> Any:
    """Recursively convert numpy objects in nested dictionaries or lists to native Python types."""
    if isinstance(obj, dict):
        return {k: convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy(i) for i in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()  # Convert numpy arrays to lists
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()  # Convert numpy scalars to native Python scalars
    elif isinstance(obj, np.float32):
        return float(obj)
    else:
        return obj  # Return the object as-is if it's neither a dict, list, nor numpy type
    
def load_model(model_path: str, use_fp16: bool = False):
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
    model.eval()
    model.to(get_device())
    if use_fp16:
        model = model.half()
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)

    return model, tokenizer


def pooling(pooler_output, last_hidden_state, attention_mask=None, pooling_method="mean"):
    if last_hidden_state is None and pooling_method in ['mean', 'cls']:
        warnings.warn('last_hidden_state is None, using pooler_output instead.')
        pooling_method = 'pooler'

    if pooling_method == "mean":
        last_hidden = last_hidden_state.masked_fill(~attention_mask[..., None].bool(), 0.0)
        return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
    elif pooling_method == "cls":
        return last_hidden_state[:, 0]
    elif pooling_method == "pooler":
        return pooler_output
    else:
        raise NotImplementedError("Pooling method not implemented!")


# The retrieval task that instruction-tuned embedding models use in their model cards.
RETRIEVAL_TASK = "Given a web search query, retrieve relevant passages that answer the query"

# BGE models that do not take the BGE v1/v1.5 query instruction. BGE-M3 "no longer
# requires adding instructions to the queries"; the others use their own formats.
BGE_WITHOUT_QUERY_INSTRUCTION = ("bge-m3", "bge-multilingual", "bge-en-icl", "bge-vl")


def set_default_instruction(model_name, is_query=True, is_zh=False, model_path=None):
    # `retrieval_method` may be a short alias such as "bge" while the path names the
    # actual checkpoint, so both are checked.
    name = " ".join(part for part in (model_name, model_path) if part).lower()

    # Instruction-tuned models put a task instruction on the query side only.
    # https://huggingface.co/Qwen/Qwen3-Embedding-0.6B
    if "qwen3-embedding" in name:
        return f"Instruct: {RETRIEVAL_TASK}\nQuery:" if is_query else ""
    # https://huggingface.co/Alibaba-NLP/gte-Qwen2-7B-instruct
    if "gte-qwen2" in name and "instruct" in name:
        return f"Instruct: {RETRIEVAL_TASK}\nQuery: " if is_query else ""

    instruction = ""
    if "e5" in name:
        if is_query:
            instruction = "query: "
        else:
            instruction = "passage: "

    if "bge" in name and not any(model in name for model in BGE_WITHOUT_QUERY_INSTRUCTION):
        if is_query:
            if "zh" in name or is_zh:
                instruction = "为这个句子生成表示以用于检索相关文章："
            else:
                instruction = "Represent this sentence for searching relevant passages: "

    return instruction


def parse_query(model_name, query_list, instruction=None, is_query=True, model_path=None):
    """
    processing query for different encoders
    """
    global _has_printed_instruction

    if isinstance(query_list, str):
        query_list = [query_list]

    if instruction is not None:
        instruction = instruction.strip() + " "
    else:
        instruction = set_default_instruction(
            model_name, is_query=is_query, is_zh=judge_zh(query_list[0]), model_path=model_path
        )
    
    if not _has_printed_instruction:
        if instruction == "":
            warnings.warn('Instruction is not set')
        else:
            print(f"Use `{instruction}` as retreival instruction")
        _has_printed_instruction = True
        
    query_list = [instruction + query for query in query_list]

    return query_list


def load_corpus(corpus_path: str):
    if corpus_path.endswith(".jsonl"):
        corpus = datasets.load_dataset('json', data_files=corpus_path, split="train")
    elif corpus_path.endswith(".parquet"):
        corpus = datasets.load_dataset('parquet', data_files=corpus_path, split="train")
        corpus = corpus.cast_column('image', datasets.Image())
    else:
        raise NotImplementedError("Corpus format not supported!")
    if 'contents' not in corpus.features:
        try:
            print("No `contents` field found in corpus, using `text` instead.")
            corpus = corpus.map(lambda x: {"contents": x["text"]})
        except:
            warnings.warn("No `contents` & `text` field found in corpus.")
    return corpus

def read_jsonl(file_path):
    with open(file_path, "r") as f:
        while True:
            new_line = f.readline()
            if not new_line:
                return
            new_item = json.loads(new_line)

            yield new_item


def load_docs(corpus, doc_idxs: List[int]):
    results = [corpus[int(idx)] for idx in doc_idxs]

    return results


def parse_image(image):
    from PIL import Image

    if isinstance(image, str):
        if image.startswith("http"):
            import requests

            image = Image.open(requests.get(image, stream=True).raw)
        else:
            image = Image.open(image)
    return image


def judge_image(x):
    from PIL import Image
    if isinstance(x, str):
        if x.startswith("http"):
            return True
        if os.path.exists(x):
            return True
    elif isinstance(x, Image.Image):
        return True
    else:
        warnings.warn('image type not supported')
    return False
    