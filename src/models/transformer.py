"""Transformer fine-tuning for fake news classification (DistilBERT/RoBERTa)."""

import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from sklearn.metrics import accuracy_score, f1_score

from src.models.base import BaseClassifier

logger = logging.getLogger(__name__)


class TextDataset(Dataset):
    """Simple text classification dataset."""

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "f1_weighted": f1_score(labels, preds, average="weighted"),
    }


class TransformerClassifier(BaseClassifier):
    """Fine-tuned transformer model for classification."""

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        max_length: int = 512,
        batch_size: int = 16,
        epochs: int = 5,
        learning_rate: float = 2e-5,
        early_stopping_patience: int = 2,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.patience = early_stopping_patience
        self.tokenizer = None
        self.model = None
        self.label2id = {}
        self.id2label = {}
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def name(self) -> str:
        return f"transformer_{self.model_name.split('/')[-1]}"

    def _encode(self, texts: list[str]):
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

    def train(self, texts: list[str], labels: list[str], val_texts=None, val_labels=None):
        # Build label mapping
        unique_labels = sorted(set(labels))
        self.label2id = {lab: i for i, lab in enumerate(unique_labels)}
        self.id2label = {i: lab for lab, i in self.label2id.items()}
        num_labels = len(unique_labels)

        logger.info(f"Training {self.name} on {len(texts)} samples, {num_labels} classes")
        logger.info(f"Using device: {self._device}")

        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=num_labels,
            id2label=self.id2label,
            label2id=self.label2id,
        )

        # Encode data
        train_enc = self._encode(texts)
        train_labels = [self.label2id[l] for l in labels]
        train_dataset = TextDataset(train_enc, train_labels)

        eval_dataset = None
        if val_texts and val_labels:
            val_enc = self._encode(val_texts)
            eval_labels = [self.label2id[l] for l in val_labels]
            eval_dataset = TextDataset(val_enc, eval_labels)

        # Training arguments
        output_dir = f"data/models/{self.name}_checkpoints"
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.epochs,
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size * 2,
            learning_rate=self.learning_rate,
            weight_decay=0.01,
            eval_strategy="epoch" if eval_dataset else "no",
            save_strategy="epoch" if eval_dataset else "no",
            load_best_model_at_end=bool(eval_dataset),
            metric_for_best_model="f1_macro",
            logging_steps=50,
            report_to="none",
        )

        callbacks = []
        if eval_dataset:
            callbacks.append(EarlyStoppingCallback(early_stopping_patience=self.patience))

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
        )

        trainer.train()

        if eval_dataset:
            metrics = trainer.evaluate()
            logger.info(f"Final eval metrics: {metrics}")

    def predict(self, texts: list[str]) -> list[dict]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call train() or load() first.")

        self.model.eval()
        self.model.to(self._device)

        results = []
        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self._device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
                confidences, pred_ids = torch.max(probs, dim=-1)

            for conf, pid in zip(confidences.cpu().numpy(), pred_ids.cpu().numpy()):
                results.append({
                    "label": self.id2label[int(pid)],
                    "confidence": float(conf),
                })

        return results

    def save(self, path: str):
        save_path = Path(path) / self.name
        save_path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        # Save label mapping
        import json
        with open(save_path / "label_mapping.json", "w") as f:
            json.dump({"label2id": self.label2id, "id2label": self.id2label}, f)
        logger.info(f"Saved {self.name} to {save_path}")

    def load(self, path: str):
        load_path = Path(path) / self.name
        self.tokenizer = AutoTokenizer.from_pretrained(load_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(load_path)
        import json
        with open(load_path / "label_mapping.json") as f:
            mapping = json.load(f)
            self.label2id = mapping["label2id"]
            self.id2label = {int(k): v for k, v in mapping["id2label"].items()}
        logger.info(f"Loaded {self.name} from {load_path}")
