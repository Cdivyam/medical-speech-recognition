from datasets import load_from_disk, load_dataset
from transformers import AutoProcessor, Wav2Vec2ForCTC, pipeline
import torch, evaluate, argparse, os
import soundfile as sf
from utils import normalize_medical
from gpt_api import GPTAPI
from tqdm import tqdm

def evaluate_metrics(args):
    DATA_PATH   = args.data_root
    MODEL_ID    = args.model_path
    CHUNK_S     = args.chunk_s
    STRIDE_S    = args.stride_s
    BATCH_SIZE  = args.batch_size
    AUDIO_COL   = args.audio_col
    REF_COL     = args.ref_col
    USE_LLM     = args.llms

    # Load dataset
    if os.path.exists(DATA_PATH):
        ds = load_from_disk(DATA_PATH)
    else:
        ds = load_dataset(DATA_PATH)

    # Load model + processor (CTC)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID)
    model.eval()

    # Pipeline for long-form with chunking (works for CTC too)
    device = 0 if torch.cuda.is_available() else -1
    asr = pipeline(
        task="automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer if hasattr(processor, "tokenizer") else processor,  # some processors are both
        feature_extractor=processor.feature_extractor if hasattr(processor, "feature_extractor") else processor,
        device=device,
        chunk_length_s=CHUNK_S,
        stride_length_s=STRIDE_S,
        # No generation kwargs for CTC models
    )

    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")

    # Helper: minimal, consistent normalization
    def normalize(s: str) -> str:
        return normalize_medical(s)

    # Helper: turn a dataset example into pipeline-ready audio input
    def to_audio_input(ex):
        # Case 1: HF Audio column (dict with 'array' and 'sampling_rate')
        if AUDIO_COL in ex and isinstance(ex[AUDIO_COL], dict) and "array" in ex[AUDIO_COL]:
            return ex[AUDIO_COL]
        # Case 2: file path -> load via soundfile
        if AUDIO_COL in ex and isinstance(ex[AUDIO_COL], str) and os.path.exists(ex[AUDIO_COL]):
            arr, sr = sf.read(ex[AUDIO_COL], always_2d=False)
            if arr.ndim > 1:
                arr = arr.mean(axis=1)  # mono
            return {"array": arr, "sampling_rate": sr}
        raise ValueError(f"Cannot find audio in example. Expected '{AUDIO_COL}' as HF Audio or file path.")

    def run_split(split_name: str, USE_LLMS=False, max_num=100000):
        if USE_LLMS:
            gpts = {
                # "gpt5nano": {"model": GPTAPI("gpt-5-nano"), "preds": []},
                # "gpt5mini": {"model": GPTAPI("gpt-5-mini"), "preds": []},
                "gpt5nano": {"model": GPTAPI("gpt-5-nano"), "preds": []},
                "gpt41nano": {"model": GPTAPI("gpt-4.1-nano"), "preds": []},
                # "gpt41mini": {"model": GPTAPI("gpt-4.1-mini"), "preds": []},
                # "gpt4omini": {"model": GPTAPI("gpt-4o-mini"), "preds": []},
            }
        if split_name not in ds:
            print(f"[INFO] split '{split_name}' not found; skipping.")
            return None

        dsplit = ds[split_name]
        preds, refs = [], []

        n = min(len(dsplit), max_num)
        i = 0
        with tqdm(total=n, desc="Processing batches") as pbar:
            while i < n:
                j = min(i + BATCH_SIZE, n)
                batch = [dsplit[k] for k in range(i, j)]
                audio_inputs = [to_audio_input(ex) for ex in batch]

                outs = asr(audio_inputs)
                if isinstance(outs, dict):
                    outs = [outs]

                for out, ex in zip(outs, batch):
                    hyp = normalize(out["text"])
                    if REF_COL not in ex:
                        raise KeyError(f"Reference column '{REF_COL}' not found in dataset example.")
                    ref = normalize(ex[REF_COL])
                    if USE_LLMS:
                        for k, v in gpts.items():
                            # print(f"Getting output for {k}...")
                            v['preds'].append(normalize_medical(v['model'].chat(hyp)))
                    preds.append(hyp)
                    refs.append(ref)
                    pbar.update(1)

                i = j

        wer = 100 * wer_metric.compute(predictions=preds, references=refs)
        cer = 100 * cer_metric.compute(predictions=preds, references=refs)
        print(f"{split_name} WER (%): {wer:.2f} | CER (%): {cer:.2f}")
        
        if USE_LLMS:
            for k in gpts.keys():
                print(f"FOR {k}")
                gpts[k]['wer'] = 100 * wer_metric.compute(predictions=gpts[k]['preds'], references=refs)
                gpts[k]['cer'] = 100 * cer_metric.compute(predictions=gpts[k]['preds'], references=refs)
                print(f"{split_name}+{gpts[k]['model'].model} WER (%): {gpts[k]['wer']:.2f} | CER (%): {gpts[k]['cer']:.2f}")
                print("="*50, "\n")

        print(f"{'preds':<40} {'refs'}")
        for a, b in zip(preds[:2], refs[:2]):
            print(f"{a[:20]:<40} {b[:20]}")
        return wer, cer

    print("Evaluating wav2vec2 CTC (long-form) with chunking…")
    print(f"{DATA_PATH} ---- {MODEL_ID}")
    run_split("validation", USE_LLMS=USE_LLM, max_num=5)
    run_split("test", USE_LLMS=USE_LLM, max_num=5)
    print("="*50, "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True, help="Path to load_from_disk dataset or HF dataset name")
    parser.add_argument("--model_path", type=str, default="facebook/wav2vec2-base-960h",
                        help="HF repo id or local checkpoint dir (CTC model)")
    parser.add_argument("--audio_col", type=str, default="audio", help="HF Audio column or file path column name")
    parser.add_argument("--ref_col", type=str, default="sentence", help="Reference text column")
    parser.add_argument("--chunk_s", type=float, default=25.0, help="Chunk length for long-form audio")
    parser.add_argument("--stride_s", type=float, default=5.0, help="Overlap between chunks (seconds)")
    parser.add_argument("--batch_size", type=int, default=1, help="How many files to process at once")
    parser.add_argument("--llms", action="store_true", help="Augment with llm")
    args = parser.parse_args()
    evaluate_metrics(args)
