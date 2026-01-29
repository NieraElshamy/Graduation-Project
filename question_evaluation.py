# question_evaluation.py

import evaluate
import pandas as pd
from nltk.tokenize import word_tokenize

# تحميل metrics
bleu = evaluate.load("bleu")
rouge = evaluate.load("rouge")

def evaluate_questions(pred_questions, ref_questions):
    """
    pred_questions: list of predicted questions
    ref_questions: list of list of reference questions (ground truth)
    """
    # BLEU يحتاج tokenization
    pred_tokens = [word_tokenize(q.lower()) for q in pred_questions]
    ref_tokens = [[word_tokenize(r.lower())] for r in ref_questions]  # list of list
    
    bleu_score = bleu.compute(predictions=pred_tokens, references=ref_tokens)
    
    # ROUGE يقبل نصوص كاملة
    rouge_score = rouge.compute(predictions=pred_questions, references=ref_questions)
    
    # جمع النتائج في dictionary
    score_dict = {
        "bleu": bleu_score["bleu"],
        "rouge1": rouge_score["rouge1"],
        "rouge2": rouge_score["rouge2"],
        "rougeL": rouge_score["rougeL"],
        "rougeLsum": rouge_score["rougeLsum"]
    }
    return score_dict

def evaluate_dataset(dataset, nlp_pipeline, context_col="context", ref_col="ground_truth_questions"):
    """
    dataset: list of dicts أو HuggingFace Dataset
    nlp_pipeline: أي pipeline من QG/E2E
    context_col: اسم عمود النصوص
    ref_col: اسم عمود الأسئلة الحقيقية
    """
    results = []

    for i, row in enumerate(dataset):
        context = row[context_col]
        ref_questions = row[ref_col]
        
        # توليد أسئلة باستخدام pipeline
        pred_questions = nlp_pipeline(context)
        
        score = evaluate_questions(pred_questions, ref_questions)
        score["index"] = i
        results.append(score)

    df_results = pd.DataFrame(results)
    df_results.set_index("index", inplace=True)
    return df_results
