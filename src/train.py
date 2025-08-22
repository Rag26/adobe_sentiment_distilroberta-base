import argparse, os
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils.multiclass import unique_labels
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    DataCollatorWithPadding,
)

def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune a classifier on Adobe comments.")
    p.add_argument("--csv", required=True, help="Train CSV path")
    p.add_argument("--val", required=True, help="Validation CSV path")
    p.add_argument("--test", required=True, help="Test CSV path")
    p.add_argument("--text-col", default="cleaned_comment_for_sentiment", help="Text column name")
    p.add_argument("--label-col", default="sentiment_label", help="Label column name (sentiment_label or engagement_label)")
    p.add_argument("--model", default="distilroberta-base", help="HF model name (e.g., distilroberta-base, roberta-base, bert-base-uncased)")
    p.add_argument("--outdir", default="models/run", help="Where to save model + tokenizer")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max-length", type=int, default=256)
    return p.parse_args()

def load_df(path, text_col, label_col):
    df = pd.read_csv(path).dropna(subset=[text_col, label_col]).copy()
    # Clean text
    df[text_col] = df[text_col].astype(str).str.strip()
    # Normalize labels: strip + lowercase + simple synonym merges
    df[label_col] = (
        df[label_col]
        .astype(str).str.strip().str.lower()
        .replace({
            "features": "feature",
            "appreciations": "appreciation",
            # add any other merges if you discover them
        })
    )
    return df

def build_label_maps(series):
    classes = sorted(series.unique().tolist())
    label2id = {c: i for i, c in enumerate(classes)}
    id2label = {i: c for c, i in label2id.items()}
    return label2id, id2label

def df_to_hfds(df, text_col, label_col, label2id):
    tmp = df[[text_col, label_col]].copy()
    tmp["label"] = tmp[label_col].map(label2id)
    # Drop rows that map to NaN (labels unseen in training)
    tmp = tmp.dropna(subset=["label"]).copy()
    tmp["label"] = tmp["label"].astype(int)
    return Dataset.from_pandas(tmp[[text_col, "label"]], preserve_index=False)

class WeightedTrainer(Trainer):
    """Trainer that applies class-weighted cross-entropy."""
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    # IMPORTANT: accept **kwargs to be compatible with HF passing num_items_in_batch etc.
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        if self.class_weights is not None:
            loss_fct = torch.nn.CrossEntropyLoss(weight=self.class_weights)
        else:
            loss_fct = torch.nn.CrossEntropyLoss()
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss

def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    log_dir = os.path.join("logs", os.path.basename(args.outdir.strip("/")))
    os.makedirs(log_dir, exist_ok=True)

    # Load + normalize data
    train_df = load_df(args.csv, args.text_col, args.label_col)
    val_df   = load_df(args.val, args.text_col, args.label_col)
    test_df  = load_df(args.test, args.text_col, args.label_col)

    # 🔎 DEBUG: Unique labels by split (normalized)
    print("\n=== DEBUG: Unique labels by split (normalized) ===")
    print("Train unique labels:", sorted(train_df[args.label_col].unique()))
    print("Train label count:", len(train_df[args.label_col].unique()))
    print("Val unique labels:", sorted(val_df[args.label_col].unique()))
    print("Val label count:", len(val_df[args.label_col].unique()))
    print("Test unique labels:", sorted(test_df[args.label_col].unique()))
    print("Test label count:", len(test_df[args.label_col].unique()))
    print("====================================\n")

    # Label maps from TRAIN (avoid leaking unseen labels)
    label2id, id2label = build_label_maps(train_df[args.label_col])
    num_labels = len(label2id)
    if num_labels < 2:
        raise ValueError(f"Need >=2 classes in {args.label_col}, got: {list(label2id.keys())}")

    # Drop unseen labels from val/test (robustness)
    allowed = set(label2id.keys())
    val_df  = val_df[val_df[args.label_col].isin(allowed)].copy()
    test_df = test_df[test_df[args.label_col].isin(allowed)].copy()

    # Convert to HF datasets
    train_ds = df_to_hfds(train_df, args.text_col, args.label_col, label2id)
    val_ds   = df_to_hfds(val_df,   args.text_col, args.label_col, label2id)
    test_ds  = df_to_hfds(test_df,  args.text_col, args.label_col, label2id)

    # Tokenizer + dynamic padding
    tok = AutoTokenizer.from_pretrained(args.model)
    def tok_fn(batch):
        return tok(batch[args.text_col], truncation=True, padding=True, max_length=args.max_length)
    train_ds = train_ds.map(tok_fn, batched=True)
    val_ds   = val_ds.map(tok_fn, batched=True)
    test_ds  = test_ds.map(tok_fn, batched=True)

    data_collator = DataCollatorWithPadding(tok)

    # Model
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    # Metrics
    def metrics(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(axis=1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro"),
            "f1_weighted": f1_score(labels, preds, average="weighted"),
        }

    # Compute class weights from train distribution
    y_train_ids = train_df[args.label_col].map(label2id).values
    classes = np.arange(num_labels)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train_ids)
    class_weights = torch.tensor(weights, dtype=torch.float)
    # Put weights on device (MPS if present; CPU otherwise)
    if torch.backends.mps.is_available():
        class_weights = class_weights.to("mps")
    elif torch.cuda.is_available():
        class_weights = class_weights.to("cuda")

    # Training args (epoch-based eval/save; best model by macro F1)
    targs = TrainingArguments(
        output_dir=args.outdir,
        learning_rate=args.lr,
        weight_decay=0.05,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=max(8, args.batch),
        gradient_accumulation_steps=2,      # effective train batch ~= 2*batch
        warmup_ratio=0.1,

        eval_strategy="epoch",              # NOTE: your version uses eval_strategy (not evaluation_strategy)
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,

        logging_dir=log_dir,
        logging_steps=50,
        save_total_limit=2,

        dataloader_pin_memory=False,        # avoid MPS warning
        use_mps_device=torch.backends.mps.is_available(),
        report_to=[],                       # disable WandB, etc.
    )

    trainer = WeightedTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,               # replaces deprecated tokenizer=tok
        data_collator=data_collator,
        compute_metrics=metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        class_weights=class_weights,
    )

    trainer.train()

    # Evaluate on test
    test_metrics = trainer.evaluate(test_ds)
    print("\n=== TEST METRICS ===")
    for k, v in test_metrics.items():
        if k.startswith("eval_"):
            print(f"{k}: {v}")

    # Detailed class reports (clean + full)
    preds = trainer.predict(test_ds)
    y_true = preds.label_ids
    y_pred = preds.predictions.argmax(axis=1)

    print("\nClass report on TEST (only labels present in test):\n")
    lbls_present = unique_labels(y_true, y_pred)
    print(classification_report(
        y_true,
        y_pred,
        labels=lbls_present,
        target_names=[id2label[i] for i in lbls_present],
        zero_division=0
    ))

    print("\nClass report on TEST (all training labels):\n")
    all_lbls = list(range(num_labels))
    print(classification_report(
        y_true,
        y_pred,
        labels=all_lbls,
        target_names=[id2label[i] for i in all_lbls],
        zero_division=0
    ))

    # Save
    trainer.save_model(args.outdir)
    tok.save_pretrained(args.outdir)
    print(f"\n✅ Saved to: {args.outdir}")
    print(f"Labels: {label2id}")
    print(f"Text: {args.text_col} | Label: {args.label_col} | Model: {args.model}")

if __name__ == "__main__":
    main()
