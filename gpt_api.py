# pip install openai
import os, json
from typing import Dict, Any
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()
class GPTAPI:
    def __init__(self, model:str = "gpt-4.1-nano", temp:float = 0.1, system_prompt:str = None, schema:Dict[str, Any] = None):
        
        self.model = model           # or "o4-mini" for a cheaper, fast option
        self.temp = temp         # keep low for deterministic editing
        
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        self.system_prompt = system_prompt
        if system_prompt is None:
            self.system_prompt = """
            You are a clinical transcription post-editor. Your job:
            - Correct transcription errors (spelling, casing, punctuation).
            - Prefer medical terminology (drugs, anatomy, labs, procedures) over common homophones.
            - Expand common dictation shorthands where obvious (“q.d.” -> “once daily”, “BP” ok).
            - DO NOT EXPAND medical terms like "BP", "CBC".
            - DO NOT invent facts; if unsure, mark the span with [?] and keep original wording.
            - Preserve numbers and dosages; be careful with decimal points and units (mg vs mcg).
            - Keep speaker intent; do not summarize or reorder content.
            Return only the corrected transcript as plain text.
            """
        self.schema = schema

    def chat(
        self,
        raw_text: str,
        locale: str = "en-IN"
    ) -> Dict[str, Any]:
        """Send ASR text to GPT for medical post-editing and return structured JSON."""

        context_line = f"Locale: {locale}."

        msg_user = (
            f"{context_line}\n\n"
            "Edit the following transcript. Keep wording unchanged unless correcting errors.\n\n"
            f"--- BEGIN TRANSCRIPT ---\n{raw_text}\n--- END TRANSCRIPT ---"
        )
        
        resp = self.client.chat.completions.create(
            model=self.model,
            # temperature=self.temp,
            # response_format=self.schema,  # Structured outputs (JSON schema)
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": msg_user},
            ],
        )

        content = resp.choices[0].message.content
        return content

# -----------------------------
# Example usage:
if __name__ == "__main__":
    asr_text = "pt complains of chest pane since 2 hrs, bp 90 by 60, stat give nitro .4 mg"
    
    api = GPTAPI()
    result = api.chat(asr_text)
    print(result)
