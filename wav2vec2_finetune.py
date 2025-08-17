import numpy as np 
import pandas as pd 
import os
import glob
import torch
import torch.nn as nn
import soundfile as sf 
from datasets import load_dataset, DatasetDict, Audio, load_from_disk
from transformers import (
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Processor,
    Wav2Vec2ForCTC,
    TrainingArguments,
    Trainer,
    set_seed,
)
from utils import norm_txt, norm_txt_pre_w2v2
import evaluate

from dataclasses import dataclass
from typing import Dict, List, Union
# ======== USER SETTINGS ========
DATA_PATH   = "data/MSTI-00"                # Data Path
MODEL_ID    = "facebook/wav2vec2-base-960h" # or -base/-medium/-large-v3
SEED        = 42
SAMPLE_RATE = 16000
# =================================
set_seed(SEED)

if os.path.exists(DATA_PATH):
    ds: DatasetDict = load_from_disk(DATA_PATH)
else:
    ds: DatasetDict = load_dataset(DATA_PATH)

AUDIO_COL = "audio"
if AUDIO_COL in ds["train"].column_names:
    ds = ds.cast_column(AUDIO_COL, Audio(sampling_rate=SAMPLE_RATE))
else:
    raise ValueError(f"Expected an '{AUDIO_COL}' column with HF Audio objects.")


tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(MODEL_ID)
feature_extractor = Wav2Vec2FeatureExtractor(
    feature_size=1, sampling_rate=SAMPLE_RATE, padding_value=0.0,
    do_normalize=True, return_attention_mask=False
)
processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)

TEXT_COL = "sentence"   # change if your reference column is different
if TEXT_COL not in ds["train"].column_names:
    raise ValueError(f"Reference text column '{TEXT_COL}' not found.")

def prepare_batch(batch):
    # Audio to input_values
    audio = batch[AUDIO_COL]
    batch["input_values"] = processor(audio["array"], sampling_rate=audio["sampling_rate"]).input_values[0]
    # Labels to input_ids (CTC targets)
    # with processor.as_target_processor():
    batch["labels"] = processor(text=norm_txt_pre_w2v2(batch[TEXT_COL])).input_ids
    return batch

ds = ds.map(prepare_batch, remove_columns=[c for c in ds["train"].column_names if c not in [AUDIO_COL, TEXT_COL]],
            num_proc=8)

# print(ds)
# print(ds['train'][0]['labels'])
# print(ds['train'][0]['sentence'])
# exit()
model = Wav2Vec2ForCTC.from_pretrained(
    MODEL_ID,
    ctc_loss_reduction="mean",
    pad_token_id=processor.tokenizer.pad_token_id,
)
# model.save_to
model.config.ctc_zero_infinity = True
model.freeze_feature_encoder()

@dataclass
class DataCollatorCTCWithPadding:
    processor: Wav2Vec2Processor
    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # features contain 'input_values' (1D float) and 'labels' (list[int])
        batch_audio = [{"input_values": f["input_values"]} for f in features]
        batch_labels = [{"input_ids": f["labels"]} for f in features]

        batch = self.processor.pad(batch_audio, return_tensors="pt")
        with self.processor.as_target_processor():
            labels_batch = self.processor.pad(batch_labels, return_tensors="pt")

        # Replace padding with -100 to ignore in CTC loss
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch

collator = DataCollatorCTCWithPadding(processor)

wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")
wd = processor.tokenizer.word_delimiter_token or "|"

def postprocess_text(pred_ids, label_ids):
    # decode
    pred_str = processor.batch_decode(pred_ids)
    # unmask -100 then decode labels
    # print("label_ids[0] before: ", label_ids[0])
    label_ids = np.where(label_ids != -100, label_ids, processor.tokenizer.pad_token_id)
    # print("label_ids[0] after: ", label_ids[0])
    label_str = processor.batch_decode(label_ids, group_tokens=False)
    # print("label_str[0]: ", label_str[0])
    # print("pred_str[0]: ", pred_str[0])
    # # normalize + replace delimiter
    pred_str = [norm_txt(s.replace(wd, " ")) for s in pred_str]
    label_str = [norm_txt(s.replace(wd, " ")) for s in label_str]
    return pred_str, label_str

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    pred_ids = np.argmax(logits, axis=-1)
    preds, refs = postprocess_text(pred_ids, labels)
    # for p, r in zip(preds, refs):
    #     # print("eeeeeeeeeee")
    #     print("p: ", p)
    #     print("r: ", r)
    #     break
    # exit()
    wer = wer_metric.compute(predictions=preds, references=refs)
    cer = cer_metric.compute(predictions=preds, references=refs)
    return {"wer": wer, "cer": cer}

args = TrainingArguments(
    output_dir="wav2vec2-960h-msti",
    max_steps=1500,
    learning_rate=2e-5,
    warmup_ratio=0.08,
    weight_decay=0.01,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=1,
    fp16=True,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=50,
    # save_total_limit=3,
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    dataloader_num_workers=8,
    dataloader_pin_memory=True,
    report_to=["tensorboard"],
    push_to_hub=True,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ds["train"],
    eval_dataset=ds["validation"],
    data_collator=collator,
    tokenizer=processor,          # for saving; not used in forward
    compute_metrics=compute_metrics,
)

trainer.train()

print("Validation metrics:")
print(trainer.evaluate(ds["validation"]))

print("\nTest metrics:")
print(trainer.evaluate(ds["test"]))

# Quick spot-check on a sample
def greedy_transcribe(wave_16k):\
    
    device = next(model.parameters()).device if next(model.parameters()).is_cuda else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    model.to(device).eval()
    
    inputs = processor(wave_16k, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    ids = torch.argmax(logits, dim=-1).cpu().numpy()
    txt = processor.batch_decode(ids)[0].replace(wd, " ")
    return norm_txt(txt)

sample = ds["validation"][0][AUDIO_COL]["array"]
print("\nSample transcription:")
print(greedy_transcribe(sample))
# exit()