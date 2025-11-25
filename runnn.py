#!/usr/bin/env python
import argparse
import os

import torch
import phonemizer
import soundfile as sf
from transformers import AutoTokenizer, AutoModelForCausalLM
from neucodec import NeuCodec   # pip install neucodec


# -----------------------
#  LOAD PHONEMIZER (same as training)
# -----------------------
def load_g2p():
    return phonemizer.backend.EspeakBackend(
        language="en-us",
        preserve_punctuation=True,
        with_stress=True,
        words_mismatch="ignore",
        language_switch="remove-flags",
    )


# -----------------------
#  PROMPT BUILDER
# -----------------------
def build_prompt(text: str, g2p) -> str:
    phones = g2p.phonemize([text])[0]
    phones = " ".join(phones.split())  # normalize spaces

    prompt = (
        "user: Convert the text to speech:"
        f"<|TEXT_PROMPT_START|>{phones}<|TEXT_PROMPT_END|>\n"
        "assistant:<|SPEECH_GENERATION_START|>"
    )
    return prompt


# -----------------------
#  LOAD SMOLLM BACKBONE
# -----------------------
def load_backbone(ckpt_path: str, device: str):
    print(f"Loading backbone from: {ckpt_path}")

    tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt_path,
        dtype=torch.float32,
    ).to(device)
    model.eval()

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer, model


# -----------------------
#  GENERATE SPEECH CODES
# -----------------------
def generate_codes(
    text,
    tokenizer,
    model,
    g2p,
    device,
    max_new_tokens=2048,
    temperature=0.8,
    top_p=0.9,
):
    print("Generating speech codes...")

    prompt = build_prompt(text, g2p)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    # REMOVE eos_token_id so model doesn't stop early
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_p=top_p,
            temperature=temperature,
        )

    # Convert IDs → tokens
    tokens = tokenizer.convert_ids_to_tokens(generated[0])

    # DEBUG PRINT
    print("\n--- DEBUG TOKENS (first 200 tokens) ---")
    print(tokens[:200])
    print("---------------------------------------\n")

    # Extract <|speech_*|> tokens
    speech_tokens = []
    collecting = False
    for tok in tokens:
        if tok == "<|SPEECH_GENERATION_START|>":
            collecting = True
            continue
        if tok == "<|SPEECH_GENERATION_END|>":
            break
        if collecting and tok.startswith("<|speech_") and tok.endswith("|>"):
            speech_tokens.append(tok)

    if len(speech_tokens) == 0:
        print("⚠️ WARNING: No <|speech_XXX|> tokens generated.")
        return []

    # Convert "<|speech_123|>" → int
    codes = []
    for t in speech_tokens:
        try:
            idx = int(t[len("<|speech_"):-2])
            codes.append(idx)
        except:
            continue

    print(f"Generated {len(codes)} speech codes.")
    return codes


# -----------------------
#  DECODE USING NEUCODEC
# -----------------------
def decode_codes_to_audio(codes, output_path, device="cpu"):
    if len(codes) == 0:
        print("⚠️ No codes to decode — empty audio.")
        return

    print("Loading NeuCodec…")
    codec = NeuCodec.from_pretrained("neuphonic/neucodec").to(device)
    codec.eval()

    codes_tensor = torch.tensor(codes, device=device).long()[None, None, :]

    print("Decoding FSQ codes → audio…")
    with torch.no_grad():
        wav = codec.decode_code(codes_tensor).cpu().numpy()[0, 0]

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    sf.write(output_path, wav, 24000)
    print(f"Saved audio to {output_path} (length: {len(wav)} samples)")


# -----------------------
#  ARG PARSER
# -----------------------
def parse_args():
    parser = argparse.ArgumentParser(description="SmolLM + NeuCodec inference")

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="neutts-air/checkpoints/neutts-finetune/checkpoint-16000",
        help="Path to fine-tuned SmolLM checkpoint",
    )
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Text to speak",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="output_smolm.wav",
        help="Output .wav file",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="cpu or cuda",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=2048,
        help="How many tokens to generate",
    )
    return parser.parse_args()


# -----------------------
#  MAIN
# -----------------------
def main():
    args = parse_args()

    device = args.device
    g2p = load_g2p()
    tokenizer, model = load_backbone(args.checkpoint, device)

    codes = generate_codes(
        args.text,
        tokenizer,
        model,
        g2p,
        device,
        max_new_tokens=args.max_new_tokens,
    )

    decode_codes_to_audio(codes, args.output_path, device=device)


if __name__ == "__main__":
    main()
