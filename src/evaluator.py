

import argparse, sys, os, copy, time, random, json, pickle, re, collections
from itertools import combinations
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
from datetime import datetime
from rouge_score import rouge_scorer
ROUGE = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'])




def get_instruction_suffix(args):
    if args.data in ['arithmetics']:
        if args.bae :
            return ' Make sure to state your answer at the end of the response.'
        elif args.cot :
            return " Make sure to state your final answer in curly brackets at the very end of your response, just like: '{final answer: 12.34}'. Let's think step by step."
        else :
            return ' Make sure to state your final answer in curly brackets at the very end of your response, just like: "{final answer: 12.34}".'
    elif args.data in ['gsm8k']:
        if args.bae :
            return ' Make sure to state your answer at the end of the response.'
        elif args.cot :
            return " Make sure to state your final answer in curly brackets at the very end of your response, just like: '{final answer: 123}'. Let's think step by step."
        else :
            return ' Make sure to state your final answer in curly brackets at the very end of your response, just like: "{final answer: 123}".'
    elif args.data in ['hellaswag','pro_medicine','formal_logic','csqa','hh_rlhf']:
        if args.bae :
            return ' Put your final answer in the form (X) at the end of your response.'
        elif args.cot :
            return " Make sure to state your final answer choice in curly brackets at the very end of your response, just like: '{final answer: (A)}'. Let's think step by step."
        else :
            return ' Make sure to state your final answer choice in curly brackets at the very end of your response, just like: "{final answer: (A)}".'
    elif args.data in ['cnn_daily']:
        return ' Make sure to provide your summary after stating "# Summary # ".'
    elif args.data in ['mhstigma']:
        # mhstigma 的小模型路径不依赖生成式答案抽取。
        return ''



def evaluate_arithmetics(responses, answer):
    # Returns True if corret, False if incorrect
    final_answers = []
    for _, response in responses.items():

        try:
            pred = re.findall(r"\{(.*?)\}", response)[-1]
            pred = float(pred.replace("final answer:", "").strip())
            final_answers.append(np.round(pred, 1))
        except :
            final_answers.append("")


    if len(set(final_answers)) == 1 and list(set(final_answers))[0] == "":
        final_answers = [""] * len(final_answers)
        debate_answer = ""
    else :
        counter = collections.Counter([x for x in final_answers if x != ""])
        max_count = max(counter.values())
        most_common = [key for key, value in counter.items() if value == max_count]
        debate_answer = random.choice(most_common) # if there is a tie, will choose randomly

    return final_answers, debate_answer, debate_answer == np.round(answer, 1)


def evaluate_mcq(responses, answer):
    # Returns True if corret, False if incorrect
    final_answers = []
    for _, response in responses.items():

        try:
            pred = re.findall(r"\{(.*?)\}", response)[-1]
            pred = pred.replace("final answer:", "").strip()
            if len(pred) == 0 :
                final_answers.append("")
            elif len(pred) < 3 :
                pred = pred[0]
                final_answers.append(f"({pred})")
            else :
                pred = pred[1]
                final_answers.append(f"({pred})")
        except :
            final_answers.append("")

    if len(set(final_answers)) == 1 and list(set(final_answers))[0] == "":
        final_answers = [""] * len(final_answers)
        debate_answer = ""
    else :
        counter = collections.Counter([x for x in final_answers if x != ""])
        max_count = max(counter.values())
        most_common = [key for key, value in counter.items() if value == max_count]
        debate_answer = random.choice(most_common) # if there is a tie, will choose randomly
    return final_answers, debate_answer, debate_answer == answer

def evaluate_gen(responses, answer):
    final_answers = []
    debate_answer = None
    best_score = 0
    for _, input_str in responses.items():
        summary = input_str.split("# Summary #")[-1]
        final_answers.append(summary)

        scores = ROUGE.score(answer, summary)
        rouge1 = scores['rouge1'].fmeasure
        rouge2 = scores['rouge2'].fmeasure
        rougeL = scores['rougeL'].fmeasure

        if rougeL > best_score :
            debate_answer = summary
            best_scores = (rouge1, rouge2, rougeL)

    return final_answers, debate_answer, best_scores

def base_evaluate_arithmetics(responses, answer):
    final_answers = []
    for _, sentence in responses.items():
        parts = sentence.split(" ")

        for part in parts[::-1]:
            try:
                ans = float(part)
                final_answers.append(ans)
                break
            except:
                continue

    counter = collections.Counter([x for x in final_answers if x != ""])
    try:
        max_count = max(counter.values())
        most_common = [key for key, value in counter.items() if value == max_count]
        debate_answer = random.choice(most_common) # if there is a tie, will choose randomly
    except :
        debate_answer = ""

    return final_answers, debate_answer, debate_answer == np.round(answer, 1)

def base_evaluate_mcq(responses, answer):

    final_answers = []
    for _, input_str in responses.items():

        pattern = r'\((\w)\)'
        matches = re.findall(pattern, input_str)

        solution = None
        for match_str in matches[::-1]:
            solution = match_str.upper()
            if solution:
                final_answers.append(f"({solution})")
                break

    counter = collections.Counter([x for x in final_answers if x != ""])
    try :
        max_count = max(counter.values())
        most_common = [key for key, value in counter.items() if value == max_count]
        debate_answer = random.choice(most_common) # if there is a tie, will choose randomly
    except :
        debate_answer = ""
    return final_answers, debate_answer, debate_answer == answer


def _safe_divide(numerator, denominator):
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def _binary_kappa(tp, fp, fn, tn):
    total = tp + fp + fn + tn
    if total == 0:
        return 0.0
    observed = _safe_divide(tp + tn, total)
    true_pos = tp + fn
    true_neg = fp + tn
    pred_pos = tp + fp
    pred_neg = fn + tn
    expected = _safe_divide(true_pos * pred_pos + true_neg * pred_neg, total * total)
    if expected == 1.0:
        return 0.0
    return _safe_divide(observed - expected, 1.0 - expected)


def _cohen_kappa_from_confusion(confusion):
    total = confusion.sum()
    if total == 0:
        return 0.0
    observed = _safe_divide(np.trace(confusion), total)
    row_sums = confusion.sum(axis=1)
    col_sums = confusion.sum(axis=0)
    expected = _safe_divide(np.dot(row_sums, col_sums), total * total)
    if expected == 1.0:
        return 0.0
    return _safe_divide(observed - expected, 1.0 - expected)


def compute_mhstigma_metrics(y_true, y_pred, id_to_label):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    label_ids = sorted(id_to_label.keys())
    num_labels = len(label_ids)
    confusion = np.zeros((num_labels, num_labels), dtype=np.int64)
    # 先构造混淆矩阵，再从中统一推导每类指标和整体指标，
    # 这样运行时不强依赖 sklearn。
    for true_id, pred_id in zip(y_true, y_pred):
        confusion[int(true_id), int(pred_id)] += 1

    total = int(confusion.sum())
    per_label = {}
    precisions, recalls, f1s, supports = [], [], [], []

    for label_id in label_ids:
        tp = int(confusion[label_id, label_id])
        fp = int(confusion[:, label_id].sum() - tp)
        fn = int(confusion[label_id, :].sum() - tp)
        tn = int(total - tp - fp - fn)
        support = int(confusion[label_id, :].sum())

        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        f1 = _safe_divide(2 * precision * recall, precision + recall) if precision + recall > 0 else 0.0

        per_label[id_to_label[label_id]] = {
            "precision": precision,
            "recall": recall,
            "f1-score": f1,
            "support": support,
            "accuracy": _safe_divide(tp + tn, total),
            "cohen_kappa": _binary_kappa(tp, fp, fn, tn),
        }

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)

    supports = np.asarray(supports, dtype=np.float64)
    accuracy = _safe_divide(np.trace(confusion), total)

    metrics = {
        "accuracy": accuracy,
        "cohen_kappa": _cohen_kappa_from_confusion(confusion),
        "macro avg": {
            "precision": float(np.mean(precisions)) if precisions else 0.0,
            "recall": float(np.mean(recalls)) if recalls else 0.0,
            "f1-score": float(np.mean(f1s)) if f1s else 0.0,
        },
        "weighted avg": {
            "precision": float(np.average(precisions, weights=supports)) if supports.sum() else 0.0,
            "recall": float(np.average(recalls, weights=supports)) if supports.sum() else 0.0,
            "f1-score": float(np.average(f1s, weights=supports)) if supports.sum() else 0.0,
        },
        "confusion_matrix": confusion.tolist(),
        "per_label": per_label,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "weighted_f1": float(np.average(f1s, weights=supports)) if supports.sum() else 0.0,
    }
    return metrics


def compute_mhstigma_training_metrics(y_true, y_pred, id_to_label):
    # Trainer 选 best checkpoint 时只接受扁平的标量字典。
    metrics = compute_mhstigma_metrics(y_true=y_true, y_pred=y_pred, id_to_label=id_to_label)
    return {
        "accuracy": metrics["accuracy"],
        "cohen_kappa": metrics["cohen_kappa"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "macro_precision": metrics["macro avg"]["precision"],
        "macro_recall": metrics["macro avg"]["recall"],
        "weighted_precision": metrics["weighted avg"]["precision"],
        "weighted_recall": metrics["weighted avg"]["recall"],
    }
