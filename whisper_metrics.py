from datasets import load_from_disk, load_dataset
from transformers import (
    WhisperProcessor, WhisperTokenizer, WhisperFeatureExtractor,
    WhisperForConditionalGeneration, Seq2SeqTrainingArguments, Seq2SeqTrainer,
)
import numpy as np
import evaluate
import torch
import argparse

def evaluate_metrics(args):
    DATA_PATH = args.data_root    # your preprocessed dataset on disk
    MODEL_ID  = args.model_path
    LANGUAGE  = args.language
    TASK      = args.task

    print(DATA_PATH)
    print(os.path.exists(DATA_PATH))
    # 1) Load dataset
    if os.path.exists(DATA_PATH):
        ds = load_from_disk(DATA_PATH)   # expects columns: input_features, labels (token ids), etc.
    else:
        ds = load_dataset(DATA_PATH)

    # 2) Load processor & model (pretrained)
    feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_ID)
    tokenizer = WhisperTokenizer.from_pretrained(MODEL_ID, language=LANGUAGE, task=TASK)
    processor = WhisperProcessor.from_pretrained(MODEL_ID, language=LANGUAGE, task=TASK)

    model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
    # model.generation_config.language = LANGUAGE
    # model.generation_config.task = TASK
    model.generation_config.forced_decoder_ids = None

    # For evaluation/inference, keeping cache ON is fine:
    model.config.use_cache = True
    model.eval()

    # 3) Data collator (same as your training collator)
    from dataclasses import dataclass
    from typing import Any, Dict, List, Union

    @dataclass
    class DataCollatorSpeechSeq2SeqWithPadding:
        processor: Any
        decoder_start_token_id: int

        def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
            # Encoder inputs
            input_features = [{"input_features": f["input_features"]} for f in features]
            batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

            # Decoder labels
            label_features = [{"input_ids": f["labels"]} for f in features]
            labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

            labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
            # Remove BOS if present (Trainer adds it later)
            if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
                labels = labels[:, 1:]
                labels_batch["attention_mask"] = labels_batch["attention_mask"][:, 1:]

            batch["labels"] = labels
            # Optional: silences the pad==eos warning during generation
            batch["decoder_attention_mask"] = labels_batch["attention_mask"]
            return batch

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    # 4) Metrics (WER) + optional normalization
    wer_metric = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        label_ids = pred.label_ids

        # Replace ignore index with pad for decoding refs
        label_ids = np.where(label_ids != -100, label_ids, tokenizer.pad_token_id)

        # Decode to strings
        pred_str  = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        # Optional normalization (uncomment if you want case/punct-insensitive WER)
        # pred_str  = [s.lower() for s in pred_str]
        # label_str = [s.lower() for s in label_str]

        wer = 100 * wer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    # 5) Arguments for *evaluation only*
    args = Seq2SeqTrainingArguments(
        output_dir="./whisper-base-msti-baseline",
        per_device_eval_batch_size=8,
        predict_with_generate=True,     # will call model.generate(...)
        generation_max_length=225,      # can lower if your refs are short
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        group_by_length=True,           # faster, less padding
        report_to=["none"],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        tokenizer=processor.feature_extractor,  # for padding input features
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # 6) Run baseline on validation & test
    print("Baseline WER on validation:")
    val_metrics = trainer.predict(ds["validation"])
    print(val_metrics.metrics)   # {'test_loss':..., 'test_wer':..., 'test_runtime':...}

    print("\nBaseline WER on test:")
    test_metrics = trainer.predict(ds["test"])
    print(test_metrics.metrics)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True, help="Can be huggingface directory name or local path")
    parser.add_argument("--language", type=str, default="en", help="Can be huggingface directory name or local path")
    parser.add_argument("--task", type=str, default="transcribe", help="Can be huggingface directory name or local path")
    
    args = parser.parse_args()
    
    evaluate_metrics(args)
