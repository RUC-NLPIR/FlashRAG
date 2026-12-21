import re
import numpy as np
import warnings
from collections import Counter
from flashrag.evaluator.utils import normalize_answer


class BaseMetric:
    """`BaseMetric` serves as the base object of all metrics. Implemented metric should
    inherit this class.
    """

    metric_name = "base"

    def __init__(self, config):
        self.config = config
        self.dataset_name = config["dataset_name"]

    def calculate_metric(self, data):
        """Get the total score of this metric and score for each sample.

        Args:
            data object: it contains basic information and generated information.

        Returns:
            (metric_score: dict, metric_score_list: list)
            metric_score: such as ``{'em': 0.53}``.
            metric_score_list: score for each sample.

        """
        return {}, []

    def get_dataset_answer(self, data):
        """Resolve answer text according to each sample's optional choices."""
        golden_answers_list = []
        for choices, golden_answers in zip(data.choices, data.golden_answers):
            if choices:
                golden_answers = [choices[idx] for idx in golden_answers]
            golden_answers_list.append(golden_answers)

        return golden_answers_list


class F1_Score(BaseMetric):
    """Token-level F1 score"""

    metric_name = "f1"

    def __init__(self, config):
        super().__init__(config)

    def token_level_scores(self, prediction: str, ground_truths: list):
        final_metric = {"f1": 0, "precision": 0, "recall": 0}
        if isinstance(ground_truths, str):
            ground_truths = [ground_truths]
        for ground_truth in ground_truths:
            normalized_prediction = normalize_answer(prediction)
            normalized_ground_truth = normalize_answer(ground_truth)

            if normalized_prediction in ["yes", "no", "noanswer"] and normalized_prediction != normalized_ground_truth:
                continue
            if (
                normalized_ground_truth in ["yes", "no", "noanswer"]
                and normalized_prediction != normalized_ground_truth
            ):
                continue
            prediction_tokens = normalized_prediction.split()
            ground_truth_tokens = normalized_ground_truth.split()
            common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
            num_same = sum(common.values())
            if num_same == 0:
                continue
            precision = 1.0 * num_same / len(prediction_tokens)
            recall = 1.0 * num_same / len(ground_truth_tokens)
            f1 = (2 * precision * recall) / (precision + recall)
            for k in ["f1", "precision", "recall"]:
                final_metric[k] = max(eval(k), final_metric[k])
        return final_metric

    def calculate_metric(self, data):
        pred_list = data.pred
        golden_answers_list = self.get_dataset_answer(data)

        metric_score_list = [
            self.token_level_scores(pred, golden_answers)["f1"]
            for pred, golden_answers in zip(pred_list, golden_answers_list)
        ]
        f1 = sum(metric_score_list) / len(metric_score_list)
        return {"f1": f1}, metric_score_list


class Recall_Score(F1_Score):
    """Token-level Recall score"""

    metric_name = "recall"

    def __init__(self, config):
        super().__init__(config)

    def calculate_metric(self, data):
        pred_list = data.pred
        golden_answers_list = self.get_dataset_answer(data)
        metric_score_list = [
            self.token_level_scores(pred, golden_answers)["recall"]
            for pred, golden_answers in zip(pred_list, golden_answers_list)
        ]
        precision = sum(metric_score_list) / len(metric_score_list)
        return {"recall": precision}, metric_score_list


class Precision_Score(F1_Score):
    """Token-level Precision score"""

    metric_name = "precision"

    def __init__(self, config):
        super().__init__(config)

    def calculate_metric(self, data):
        pred_list = data.pred
        golden_answers_list = self.get_dataset_answer(data)
        metric_score_list = [
            self.token_level_scores(pred, golden_answers)["precision"]
            for pred, golden_answers in zip(pred_list, golden_answers_list)
        ]
        precision = sum(metric_score_list) / len(metric_score_list)
        return {"precision": precision}, metric_score_list


class ExactMatch(BaseMetric):
    r"""Exact match measure whether the predicted answer is completely consistent
    with the standard answer.

    """

    metric_name = "em"

    def __init__(self, config):
        super().__init__(config)
        self.is_regex = self.dataset_name == "curatedtrec"

    def calculate_em(self, prediction: str, golden_answers: list) -> float:
        if isinstance(golden_answers, str):
            golden_answers = [golden_answers]
        normalized_prediction = (
            prediction.strip() if self.is_regex else normalize_answer(prediction)
        )
        score = 0.0
        for golden_answer in golden_answers:
            if self.is_regex:
                print("Consider answer as regex!")
                golden_answer = re.compile(golden_answer, re.IGNORECASE)
                match = re.fullmatch(golden_answer, normalized_prediction)
                if match is not None:
                    score = 1.0
                    break
            else:
                golden_answer = normalize_answer(golden_answer)
                if golden_answer == normalized_prediction:
                    score = 1.0
                    break
        return score

    def calculate_metric(self, data):
        pred_list = data.pred
        golden_answers_list = self.get_dataset_answer(data)

        metric_score_list = [
            self.calculate_em(pred, golden_answers) for pred, golden_answers in zip(pred_list, golden_answers_list)
        ]
        em_score = sum(metric_score_list) / len(metric_score_list)

        return {"em": em_score}, metric_score_list


class Sub_ExactMatch(BaseMetric):
    r"""Sub-Exact match measure whether the predicted answer contains the standard answer."""

    metric_name = "acc"

    def __init__(self, config):
        super().__init__(config)
        self.is_regex = self.dataset_name == "curatedtrec"

    def calculate_sub_em(self, prediction: str, golden_answers: list) -> float:
        if isinstance(golden_answers, str):
            golden_answers = [golden_answers]
        normalized_prediction = (
            prediction.strip() if self.is_regex else normalize_answer(prediction)
        )
        score = 0.0
        for golden_answer in golden_answers:
            if self.is_regex:
                if not golden_answer.strip():
                    if not normalized_prediction:
                        score = 1.0
                        break
                    continue
                print("Consider answer as regex!")
                golden_answer = re.compile(golden_answer, re.IGNORECASE)
                match = re.search(golden_answer, normalized_prediction)
                if match is not None:
                    score = 1.0
                    break
            else:
                golden_answer = normalize_answer(golden_answer)
                if not golden_answer:
                    if not normalized_prediction:
                        score = 1.0
                        break
                    continue
                if golden_answer in normalized_prediction:
                    score = 1.0
                    break
        return score

    def calculate_metric(self, data):
        golden_answers_list = self.get_dataset_answer(data)
        pred_list = data.pred

        metric_score_list = [
            self.calculate_sub_em(pred, golden_answers) for pred, golden_answers in zip(pred_list, golden_answers_list)
        ]
        sub_em_score = sum(metric_score_list) / len(metric_score_list)

        return {"acc": sub_em_score}, metric_score_list


class Retrieval_Recall(BaseMetric):
    r"""The recall of the top-k retreived passages, we measure if any of the passage contain the answer string."""

    metric_name = "retrieval_recall"

    def __init__(self, config):
        super().__init__(config)
        self.topk = config["metric_setting"]["retrieval_recall_topk"]

    def calculate_metric(self, data):
        golden_answers_list = self.get_dataset_answer(data)
        retrieve_docs = data.retrieval_result
        recall_score_list = []
        for doc_list, golden_answers in zip(retrieve_docs, golden_answers_list):
            if len(doc_list) < self.topk:
                warnings.warn(f"Length of retrieved docs is smaller than topk ({self.topk})")
            doc_list = [doc["contents"] for doc in doc_list[: self.topk]]
            hit_list = []
            for doc in doc_list:
                normalized_doc = normalize_answer(doc)
                for golden_answer in golden_answers:
                    normalized_golden_answer = normalize_answer(golden_answer)
                    # An empty reference is a substring of every document, so it
                    # only matches an empty document (as in Sub_ExactMatch).
                    if not normalized_golden_answer:
                        if not normalized_doc:
                            hit_list.append(True)
                            break
                        continue
                    if normalized_golden_answer in normalized_doc:
                        hit_list.append(True)
                        break
                else:
                    hit_list.append(False)
            score = 1 if any(hit_list) else 0
            recall_score_list.append(score)
        recall_score = sum(recall_score_list) / len(recall_score_list)

        return {f"retrieval_recall_top{self.topk}": recall_score}, recall_score_list


class Retrieval_Precision(BaseMetric):
    r"""The precision of the top-k retreived passages, we measure if any of the passage contain the answer string."""

    metric_name = "retrieval_precision"

    def __init__(self, config):
        super().__init__(config)
        self.topk = config["metric_setting"]["retrieval_recall_topk"]

    def calculate_metric(self, data):
        golden_answers_list = self.get_dataset_answer(data)
        retrieve_docs = data.retrieval_result
        precision_score_list = []
        for doc_list, golden_answers in zip(retrieve_docs, golden_answers_list):
            if len(doc_list) < self.topk:
                warnings.warn(f"Length of retrieved docs is smaller than topk ({self.topk})")
            doc_list = [doc["contents"] for doc in doc_list[: self.topk]]
            hit_list = []
            for doc in doc_list:
                normalized_doc = normalize_answer(doc)
                for golden_answer in golden_answers:
                    normalized_golden_answer = normalize_answer(golden_answer)
                    # An empty reference is a substring of every document, so it
                    # only matches an empty document (as in Sub_ExactMatch).
                    if not normalized_golden_answer:
                        if not normalized_doc:
                            hit_list.append(True)
                            break
                        continue
                    if normalized_golden_answer in normalized_doc:
                        hit_list.append(True)
                        break
                else:
                    hit_list.append(False)
            score = sum(hit_list) / len(hit_list) if hit_list else 0.0
            precision_score_list.append(score)
        precision_score = sum(precision_score_list) / len(precision_score_list)

        return {f"retrieval_precision_top{self.topk}": precision_score}, precision_score_list


class _DocumentLevelRetrievalMetric:
    """Shared document-ID based retrieval metric behavior."""

    def __init__(self, config):
        super().__init__(config)
        metric_setting = config["metric_setting"]
        self.topk = metric_setting["retrieval_recall_topk"]
        self.golden_document_id_field = metric_setting.get(
            "golden_document_id_field", "golden_doc_ids"
        )
        self.document_id_field = metric_setting.get("document_id_field")

        if self.topk <= 0:
            raise ValueError("retrieval_recall_topk must be greater than 0")

    @staticmethod
    def _normalize_document_id(document_id, field_name):
        if document_id is None or str(document_id) == "":
            raise ValueError(f"`{field_name}` contains an empty document ID")
        return str(document_id)

    def _get_golden_document_ids(self, item):
        try:
            raw_document_ids = getattr(item, self.golden_document_id_field)
        except (AttributeError, KeyError) as exc:
            raise ValueError(
                f"Missing `{self.golden_document_id_field}` in the evaluation sample"
            ) from exc

        if not isinstance(raw_document_ids, (list, tuple, set)):
            raise TypeError(
                f"`{self.golden_document_id_field}` must be a list, tuple, or set"
            )

        document_ids = {
            self._normalize_document_id(document_id, self.golden_document_id_field)
            for document_id in raw_document_ids
        }
        if not document_ids:
            raise ValueError(
                f"`{self.golden_document_id_field}` must contain at least one document ID"
            )
        return document_ids

    def _get_retrieved_document_ids(self, retrieved_documents):
        document_ids = []
        seen_document_ids = set()

        for document in retrieved_documents:
            if not isinstance(document, dict):
                raise TypeError("Each retrieval result must be a dictionary")

            if self.document_id_field is not None:
                id_field = self.document_id_field
            elif "doc_id" in document:
                id_field = "doc_id"
            else:
                id_field = "id"

            if id_field not in document:
                raise ValueError(
                    f"Missing document ID field `{id_field}` in a retrieval result"
                )

            document_id = self._normalize_document_id(document[id_field], id_field)
            if document_id in seen_document_ids:
                continue

            seen_document_ids.add(document_id)
            document_ids.append(document_id)
            if len(document_ids) == self.topk:
                break

        return document_ids

    def _calculate_sample_score(self, retrieved_document_ids, golden_document_ids):
        raise NotImplementedError

    def calculate_metric(self, data):
        if len(data) == 0:
            raise ValueError("Document-level retrieval metrics require at least one sample")

        metric_score_list = []
        for index, item in enumerate(data):
            try:
                golden_document_ids = self._get_golden_document_ids(item)
                retrieved_document_ids = self._get_retrieved_document_ids(
                    item.retrieval_result
                )
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise type(exc)(f"Sample {index}: {exc}") from exc

            metric_score_list.append(
                self._calculate_sample_score(
                    retrieved_document_ids, golden_document_ids
                )
            )

        score = sum(metric_score_list) / len(metric_score_list)
        return {f"{self.metric_name}_top{self.topk}": score}, metric_score_list


class DocumentRetrievalRecall(_DocumentLevelRetrievalMetric, BaseMetric):
    """Recall@K based on retrieved and ground-truth document IDs."""

    metric_name = "retrieval_doc_recall"

    def _calculate_sample_score(self, retrieved_document_ids, golden_document_ids):
        hit_count = len(set(retrieved_document_ids) & golden_document_ids)
        return hit_count / len(golden_document_ids)


class DocumentRetrievalPrecision(_DocumentLevelRetrievalMetric, BaseMetric):
    """Precision@K based on retrieved and ground-truth document IDs."""

    metric_name = "retrieval_doc_precision"

    def _calculate_sample_score(self, retrieved_document_ids, golden_document_ids):
        hit_count = len(set(retrieved_document_ids) & golden_document_ids)
        return hit_count / self.topk


class DocumentRetrievalF1(_DocumentLevelRetrievalMetric, BaseMetric):
    """F1@K based on retrieved and ground-truth document IDs."""

    metric_name = "retrieval_doc_f1"

    def _calculate_sample_score(self, retrieved_document_ids, golden_document_ids):
        hit_count = len(set(retrieved_document_ids) & golden_document_ids)
        precision = hit_count / self.topk
        recall = hit_count / len(golden_document_ids)
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)


class DocumentRetrievalMAP(_DocumentLevelRetrievalMetric, BaseMetric):
    """Average Precision@K based on ranked document IDs."""

    metric_name = "retrieval_doc_map"

    def _calculate_sample_score(self, retrieved_document_ids, golden_document_ids):
        hit_count = 0
        precision_sum = 0.0
        for rank, document_id in enumerate(retrieved_document_ids, start=1):
            if document_id in golden_document_ids:
                hit_count += 1
                precision_sum += hit_count / rank

        return precision_sum / min(len(golden_document_ids), self.topk)


class Rouge_Score(BaseMetric):
    metric_name = "rouge_score"
    cached_scores = {}
    
    def __init__(self, config):
        super().__init__(config)
        from rouge import Rouge

        self.scorer = Rouge()

    def calculate_rouge(self, pred, golden_answers):
        if (pred, tuple(golden_answers)) in self.cached_scores:
            return self.cached_scores[(pred, tuple(golden_answers))]
        output = {}
        for answer in golden_answers:
            # The rouge package raises on empty text, so score an empty prediction or answer as 0.
            if pred.strip() and answer.strip():
                scores = self.scorer.get_scores(pred, answer)
            else:
                scores = [{key: {"f": 0.0} for key in ["rouge-1", "rouge-2", "rouge-l"]}]
            for key in ["rouge-1", "rouge-2", "rouge-l"]:
                if key not in output:
                    output[key] = []
                output[key].append(scores[0][key]["f"])
        for k, v in output.items():
            output[k] = max(v)

        self.cached_scores[(pred, tuple(golden_answers))] = output
        return output




class Rouge_1(Rouge_Score):
    metric_name = "rouge-1"

    def __init__(self, config):
        super().__init__(config)

    def calculate_metric(self, data):
        golden_answers_list = self.get_dataset_answer(data)
        pred_list = data.pred

        metric_score_list = [
            self.calculate_rouge(pred, golden_answers)["rouge-1"]
            for pred, golden_answers in zip(pred_list, golden_answers_list)
        ]
        score = sum(metric_score_list) / len(metric_score_list)

        return {"rouge-1": score}, metric_score_list


class Rouge_2(Rouge_Score):
    metric_name = "rouge-2"

    def __init__(self, config):
        super().__init__(config)

    def calculate_metric(self, data):
        golden_answers_list = self.get_dataset_answer(data)
        pred_list = data.pred

        metric_score_list = [
            self.calculate_rouge(pred, golden_answers)["rouge-2"]
            for pred, golden_answers in zip(pred_list, golden_answers_list)
        ]
        score = sum(metric_score_list) / len(metric_score_list)

        return {"rouge-2": score}, metric_score_list


class Rouge_L(Rouge_Score):
    metric_name = "rouge-l"

    def __init__(self, config):
        super().__init__(config)

    def calculate_metric(self, data):
        golden_answers_list = self.get_dataset_answer(data)
        pred_list = data.pred

        metric_score_list = [
            self.calculate_rouge(pred, golden_answers)["rouge-l"]
            for pred, golden_answers in zip(pred_list, golden_answers_list)
        ]
        score = sum(metric_score_list) / len(metric_score_list)

        return {"rouge-l": score}, metric_score_list



class ZH_Rouge_Score(BaseMetric):
    metric_name = "zh_rouge_score"
    cached_scores = {}
    
    def __init__(self, config):
        super().__init__(config)
        from rouge_chinese import Rouge

        self.scorer = Rouge()

    def calculate_rouge(self, pred, golden_answers):
        import jieba
        cache_key = (pred, tuple(golden_answers))
        if cache_key in self.cached_scores:
            return self.cached_scores[cache_key]
        output = {}
        pred = ' '.join(jieba.cut(pred))
        for answer in golden_answers:
            answer = ' '.join(jieba.cut(answer))
            # The rouge package raises on empty text, so score an empty prediction or answer as 0.
            if pred.strip() and answer.strip():
                scores = self.scorer.get_scores(pred, answer)
            else:
                scores = [{key: {"f": 0.0} for key in ["rouge-1", "rouge-2", "rouge-l"]}]
            for key in ["rouge-1", "rouge-2", "rouge-l"]:
                if key not in output:
                    output[key] = []
                output[key].append(scores[0][key]["f"])
        for k, v in output.items():
            output[k] = max(v)

        self.cached_scores[cache_key] = output
        return output




class ZH_Rouge_1(ZH_Rouge_Score):
    metric_name = "zh_rouge-1"

    def __init__(self, config):
        super().__init__(config)
        

    def calculate_metric(self, data):
        golden_answers_list = self.get_dataset_answer(data)
        pred_list = data.pred

        metric_score_list = [
            self.calculate_rouge(pred, golden_answers)["rouge-1"]
            for pred, golden_answers in zip(pred_list, golden_answers_list)
        ]
        score = sum(metric_score_list) / len(metric_score_list)

        return {"zh_rouge-1": score}, metric_score_list


class ZH_Rouge_2(ZH_Rouge_Score):
    metric_name = "zh_rouge-2"

    def __init__(self, config):
        super().__init__(config)

    def calculate_metric(self, data):
        golden_answers_list = self.get_dataset_answer(data)
        pred_list = data.pred

        metric_score_list = [
            self.calculate_rouge(pred, golden_answers)["rouge-2"]
            for pred, golden_answers in zip(pred_list, golden_answers_list)
        ]
        score = sum(metric_score_list) / len(metric_score_list)

        return {"zh_rouge-2": score}, metric_score_list


class ZH_Rouge_L(ZH_Rouge_Score):
    metric_name = "zh_rouge-l"

    def __init__(self, config):
        super().__init__(config)

    def calculate_metric(self, data):
        golden_answers_list = self.get_dataset_answer(data)
        pred_list = data.pred

        metric_score_list = [
            self.calculate_rouge(pred, golden_answers)["rouge-l"]
            for pred, golden_answers in zip(pred_list, golden_answers_list)
        ]
        score = sum(metric_score_list) / len(metric_score_list)

        return {"zh_rouge-l": score}, metric_score_list




class BLEU(BaseMetric):
    metric_name = "bleu"

    def __init__(self, config):
        super().__init__(config)
        from ._bleu import Tokenizer13a

        self.tokenizer = Tokenizer13a()
        self.max_order = config["metric_setting"].get("bleu_max_order", 4)
        self.smooth = config["metric_setting"].get("bleu_smooth", False)

    def calculate_metric(self, data):
        from ._bleu import compute_bleu

        golden_answers_list = self.get_dataset_answer(data)
        pred_list = data.pred

        pred_list = [self.tokenizer(pred) for pred in pred_list]
        golden_answers_list = [
            [self.tokenizer(ans) for ans in golden_answers] for golden_answers in golden_answers_list
        ]
        score = compute_bleu(
            reference_corpus=golden_answers_list,
            translation_corpus=pred_list,
            max_order=self.max_order,
            smooth=self.smooth,
        )
        (total_bleu, precisions, bp, ratio, translation_length, reference_length) = score

        score_list = []
        for pred, golden_answers in zip(pred_list, golden_answers_list):
            pred = [pred]
            golden_answers = [golden_answers]
            score = compute_bleu(
                reference_corpus=golden_answers,
                translation_corpus=pred,
                max_order=self.max_order,
                smooth=self.smooth,
            )
            (bleu, precisions, bp, ratio, translation_length, reference_length) = score
            score_list.append(bleu)

        return {"bleu": total_bleu}, score_list


class LLMJudge(BaseMetric):
    metric_name = "llm_judge"
    JUDGE_PROMPT = """
    You will be given a user_question and system_answer couple.
    Your task is to provide a 'total rating' scoring how well the system_answer answers the user concerns expressed in the user_question.
    Give your answer as a float on a scale of 0 to 10, where 0 means that the system_answer is not helpful at all, and 10 means that the answer completely and helpfully addresses the question.

    Provide your feedback as follows:

    Feedback:::
    Total rating: (your rating, as a float between 0 and 10)

    Now here are the question and answer.

    Question: {question}
    Answer: {answer}

    Feedback:::
    Total rating: """

    def __init__(self, config):
        super().__init__(config)
        if "llm_judge_setting" in config["metric_setting"]:
            llm_setting = config["metric_setting"]["llm_judge_setting"]
        else:
            assert False, "No available LLM settings!"
        # TODO: integrate generator class
        llm_name = llm_setting["model_name"]
        if "model_path" not in llm_setting:
            model_path = config["model2path"].get(llm_name, None)
        else:
            model_path = llm_setting["model_path"]
        if model_path is None:
            assert False, "None model path "

        from transformers import pipeline

        self.llm_pipeline = pipeline("text2text-generation", model=model_path, device=0)

    @staticmethod
    def extract_judge_score(answer: str, split_str: str = "Total rating:") -> float:
        """Return the judge's 0-10 rating, or NaN when the reply has no usable rating.

        A reply without a number (a refusal, "N/A") or with a number outside the
        0-10 scale is a judge failure, not a verdict that the answer is useless.
        """
        if split_str in answer:
            rating = answer.split(split_str)[1]
        else:
            rating = answer
        match = re.search(r"-?\d+(?:\.\d+)?", rating)
        if match is None:
            return float("nan")
        value = float(match.group())
        if not 0 <= value <= 10:
            return float("nan")
        return value

    def calculate_metric(self, data):
        question_list = data.question
        pred_list = data.pred

        judge_input_prompt = [self.JUDGE_PROMPT.format(question=q, answer=a) for q, a in zip(question_list, pred_list)]
        judge_output = self.llm_pipeline(judge_input_prompt, max_new_tokens=100, batch_size=8)
        judge_output = [item["generated_text"] for item in judge_output]

        metric_score_list = [self.extract_judge_score(o) for o in judge_output]
        # rescale score
        metric_score_list = [score / 10 for score in metric_score_list]

        # Unparseable or out-of-range judge replies stay NaN per sample and are
        # left out of the mean, so a judge failure does not count as a 0 rating.
        valid_scores = [score for score in metric_score_list if not np.isnan(score)]
        n_invalid = len(metric_score_list) - len(valid_scores)
        if n_invalid:
            warnings.warn(
                f"llm_judge: {n_invalid} of {len(metric_score_list)} judge replies had no "
                "rating in 0-10 and were left out of llm_judge_score"
            )
        score = sum(valid_scores) / len(valid_scores) if valid_scores else float("nan")

        return {"llm_judge_score": score}, metric_score_list


class CountToken(BaseMetric):
    metric_name = "input_tokens"

    def __init__(self, config):
        super().__init__(config)
        tokenizer_name = config["metric_setting"].get("tokenizer_name", None)
        is_hf_tokenizer = True
        from flashrag.utils.constants import OPENAI_MODEL_DICT

        if tokenizer_name is None or tokenizer_name in OPENAI_MODEL_DICT:
            # use gpt4 tokenizer
            import tiktoken

            if tokenizer_name is None:
                tokenizer_name = "gpt-4"
            tokenizer = tiktoken.encoding_for_model(tokenizer_name)
            is_hf_tokenizer = False
        else:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

        self.tokenizer = tokenizer
        self.is_hf_tokenizer = is_hf_tokenizer

    def calculate_metric(self, data):
        input_prompts = data.prompt
        if self.is_hf_tokenizer:
            token_counts = [len(self.tokenizer.tokenize(text)) for text in input_prompts]
        else:
            token_counts = [len(self.tokenizer.encode(text)) for text in input_prompts]
        avg_tokens = sum(token_counts) / len(token_counts)

        return {"avg_input_tokens": avg_tokens}, token_counts

class GAOKAOMM_Accuracy(BaseMetric):
    metric_name = 'gaokao_acc'
    def __init__(self, config):
        super().__init__(config)
    
    def calculate_metric(self, data):
        metric_dict = {}
        acc_list = []
        for item in data:
            golden_answers = item.golden_answers
            golden_answers = [i.lower() for i in golden_answers]
            golden_answer = "".join(golden_answers)
            pred = item.pred.lower()
            subject = item.subject

            question_type = item.question_type
            if question_type == 'single_choice':
                acc = 1.0 if pred == golden_answer else 0.0
            else:
                if pred == golden_answer:
                    acc = 1.0
                elif pred and all(choice in golden_answer for choice in pred):
                    # Partial credit is for a correct subset of the answer,
                    # whose letters need not be adjacent in the answer.
                    # An empty prediction (nothing could be parsed) is a
                    # subset of every answer, but it must score 0.
                    acc = 0.5
                else:
                    acc = 0.0
            acc_list.append(acc)
            if subject not in metric_dict:
                metric_dict[subject] = []
            metric_dict[subject].append(acc)
        for key, value in metric_dict.items():
            metric_dict[key] = np.mean(value)
        
        metric_dict['avg_score'] = np.mean(acc_list)
        return metric_dict, acc_list 
                
