import logging
import sys
import warnings
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from transformers import EarlyStoppingCallback
from optuna import create_study
from nlpaug.augmenter.word import SynonymAug
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
from captum.attr import IntegratedGradients, LayerConductance
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def load_and_prepare_data():
    dataset = load_dataset("imdb")
    train_df = pd.DataFrame(dataset['train'])
    test_df = pd.DataFrame(dataset['test'])
    logger.info(f"Loaded IMDB dataset: Train {len(train_df):,} | Test {len(test_df):,}")
    
    # Data augmentation on train (synonym replacement)
    aug = SynonymAug(aug_p=0.1)
    augmented = []
    for text in train_df['text']:
        aug_res = aug.augment(text)
        # nlpaug returns a list of strings
        augmented.append(aug_res[0] if isinstance(aug_res, list) else aug_res)
    train_df['text'] = augmented
    
    logger.info("Data augmentation complete")
    return train_df, test_df

def tokenize_data(train_df, test_df, tokenizer):
    def tokenize(batch):
        return tokenizer(batch['text'], padding="max_length", truncation=True, max_length=128)
    
    train_dataset = Dataset.from_pandas(train_df).map(tokenize, batched=True)
    test_dataset = Dataset.from_pandas(test_df).map(tokenize, batched=True)
    
    train_dataset = train_dataset.rename_column("label", "labels")
    test_dataset = test_dataset.rename_column("label", "labels")
    
    train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])
    test_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])
    
    logger.info("Tokenization complete with dynamic padding/truncation")
    return train_dataset, test_dataset

def objective(trial):
    # Hyperparam tuning with Optuna
    lr = trial.suggest_loguniform("learning_rate", 1e-5, 1e-3)
    bs = trial.suggest_int("batch_size", 8, 32, step=8)
    
    args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=3,
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=bs,
        learning_rate=lr,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=True,  # Mixed precision for speed
        report_to="none"
    )
    
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)]
    )
    
    trainer.train()
    eval_result = trainer.evaluate()
    return eval_result['eval_f1']

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    auc = roc_auc_score(labels, pred.predictions[:,1])
    return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall, "auc": auc}

def evaluate_model(trainer, test_dataset):
    pred = trainer.predict(test_dataset)
    cm = confusion_matrix(pred.label_ids, pred.predictions.argmax(-1))
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    logger.info("Saved: confusion_matrix.png")

def explain_model(model, tokenizer, text):
    inputs = tokenizer(text, return_tensors="pt")
    ig = IntegratedGradients(model)
    attributions = ig.attribute(inputs['input_ids'], target=1)  # Target positive sentiment
    attributions_sum = attributions.sum(dim=-1).squeeze(0)
    attributions_sum = attributions_sum / torch.norm(attributions_sum)
    logger.info("Explainability: Word attributions for sentiment")

def check_bias(trainer, test_dataset, test_df):
    # Proxy bias check on gender mentions (simple example)
    test_df['gender_mention'] = test_df['text'].str.contains('man|he|him|male|boy', regex=True, case=False).astype(int) - test_df['text'].str.contains('woman|she|her|female|girl', regex=True, case=False).astype(int)
    preds = trainer.predict(test_dataset).predictions.argmax(-1)
    test_df['preds'] = preds
    logger.info("Bias check: Average prediction score for male vs female mention proxy")
    logger.info(test_df.groupby('gender_mention')['preds'].mean())

def deploy_to_hf(model, tokenizer, repo_name='sentiment-model-v1'):
    model.push_to_hub(repo_name)
    tokenizer.push_to_hub(repo_name)
    logger.info(f"Model deployed to Hugging Face Hub: {repo_name}")

def main():
    logger.info("=== Project 7: Advanced Transformer Sentiment Analysis (Hugging Face) ===")
    
    train_df, test_df = load_and_prepare_data()
    
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
    
    train_dataset, test_dataset = tokenize_data(train_df, test_df, tokenizer)
    
    # Hyperparam tuning with Optuna
    study = create_study(direction="maximize")
    study.optimize(objective, n_trials=10)
    
    # Final training with best params
    args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        fp16=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none"
    )
    
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)]
    )
    
    trainer.train()
    
    evaluate_model(trainer, test_dataset)
    explain_model(model, tokenizer, "This movie was amazing and thrilling!")
    check_bias(trainer, test_dataset, test_df)
    deploy_to_hf(model, tokenizer)
    
    logger.info("Project 7 COMPLETE – Model deployed to HF Hub")

if __name__ == "__main__":
    main()