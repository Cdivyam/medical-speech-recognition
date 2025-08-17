from datasets import load_dataset, DatasetDict, load_dataset_builder, Audio, load_from_disk
from transformers import WhisperFeatureExtractor, WhisperTokenizer, WhisperProcessor,\
    WhisperForConditionalGeneration, Seq2SeqTrainingArguments, Seq2SeqTrainer

import torch

from dataclasses import dataclass
from typing import Any, Dict, List, Union
import evaluate

import argparse
import subprocess
import os


def train(args):
    TRAIN_DATA         = args.train_data_path
    EVAL_DATA          = args.eval_data_path
    MODEL_ID           = args.model
    FINETUNED_MODEL_ID = args.save_model
    LANGUAGE           = args.language
    TASK               = args.task
    CHUNK_S            = args.chunk_s
    STRIDE_S           = args.stride_s
    BATCH_SIZE         = args.batch_size
    AUDIO_COL          = args.audio_col
    REF_COL            = args.ref_col
    
    if os.path.exists(TRAIN_DATA):
        ds = load_from_disk(TRAIN_DATA)   # expects columns: input_features, labels (token ids), etc.
    else:
        ds = load_dataset(TRAIN_DATA)

    feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_ID)
    tokenizer = WhisperTokenizer.from_pretrained(MODEL_ID, language=LANGUAGE, task=TASK)
    processor = WhisperProcessor.from_pretrained(MODEL_ID, language=LANGUAGE, task=TASK)

    model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)

    # model.generation_config.language = LANGUAGE
    # model.generation_config.task = TASK

    model.generation_config.forced_decoder_ids = None
    # model.config.use_cache = True

    @dataclass
    class DataCollatorSpeechSeq2SeqWithPadding:
        processor: Any
        decoder_start_token_id: int

        def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
            # split inputs and labels since they have to be of different lengths and need different padding methods
            # first treat the audio inputs by simply returning torch tensors
            input_features = [{"input_features": feature["input_features"]} for feature in features]
            batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

            # get the tokenized label sequences
            label_features = [{"input_ids": feature["labels"]} for feature in features]
            # pad the labels to max length
            labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

            # replace padding with -100 to ignore loss correctly
            labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

            # if bos token is appended in previous tokenization step,
            # cut bos token here as it's append later anyways
            if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
                labels = labels[:, 1:]

            batch["labels"] = labels
            batch["decoder_attention_mask"] = labels_batch["attention_mask"]

            return batch

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    metric = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids

        # replace -100 with the pad_token_id
        label_ids[label_ids == -100] = tokenizer.pad_token_id

        # we do not want to group tokens when computing the metrics
        pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        wer = 100 * metric.compute(predictions=pred_str, references=label_str)

        return {"wer": wer}

    training_args = Seq2SeqTrainingArguments(
        output_dir=FINETUNED_MODEL_ID,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=1,
        learning_rate=1e-5,
        warmup_steps=100,
        max_steps=1500,
        gradient_checkpointing=False,
        fp16=True,
        save_strategy="steps",
        eval_strategy="no",
        per_device_eval_batch_size=8,
        predict_with_generate=False,
        generation_max_length=225,
        save_steps=500,
        # eval_steps=100,
        # logging_steps=100,
        report_to=["tensorboard"],
        load_best_model_at_end=False,
        metric_for_best_model="wer",
        greater_is_better=False,
        push_to_hub=True,
        dataloader_num_workers=8,
        dataloader_pin_memory=True,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=ds["train"],
        # eval_dataset=ds["test"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        tokenizer=processor.feature_extractor,
    )

    processor.save_pretrained(training_args.output_dir)

    trainer.train()

    if EVAL_DATA is None:
        print("FineTuned WER on validation:")
        val_metrics = trainer.predict(ds["validation"])
        print(val_metrics.metrics) 

        print("\nFineTuned WER on test:")
        test_metrics = trainer.predict(ds["test"])
        print(test_metrics.metrics)
    else:
        cmd = [
            "python", "evaluation.py",
            "--data", EVAL_DATA,
            "--model_path", FINETUNED_MODEL_ID
        ]
        
        print(f"Running Command: {" ".join(cmd)}")
        
        subprocess.run(cmd)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data_path", type=str, required=True)
    parser.add_argument("--eval_data_path", type=str, default=None)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--save_model", type=str, required=True)
    parser.add_argument("--language", type=str, default="en")
    parser.add_argument("--task", type=str, default="transcribe")
    parser.add_argument("--audio_col", type=str, default="audio", help="HF Audio column or file path column name")
    parser.add_argument("--ref_col", type=str, default="sentence", help="Reference text column (e.g., 'sentence'/'text'/'phrase')")
    parser.add_argument("--chunk_s", type=float, default=30.0)
    parser.add_argument("--stride_s", type=float, default=5.0)
    parser.add_argument("--batch_size", type=int, default=1, help="How many files to process at once")
    
    args = parser.parse_args()
    
    train(args)