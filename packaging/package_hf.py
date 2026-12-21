"""Restore the `thinker.` key prefix so a training checkpoint loads via
qwen-asr / transformers `from_pretrained`.

Training saves the thinker-internal state dict (keys like
`audio_tower.*`, `model.*`, `lm_head.*`); the HF layout of
Qwen/Qwen3-ASR-0.6B expects `thinker.` prefixed on every tensor.
This rewrites only the safetensors header; tensor bytes are untouched.

Usage:
    python package_hf.py thinker_bf16.safetensors model.safetensors
"""
import json
import struct
import sys


def main(src_path, dst_path):
    with open(src_path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        payload = f.read()

    new_header = {}
    for key, value in header.items():
        if key == "__metadata__":
            new_header[key] = value
        elif key.startswith("thinker."):
            new_header[key] = value
        else:
            new_header["thinker." + key] = value

    # safetensors header must be padded to a multiple of 8 bytes
    encoded = json.dumps(new_header).encode()
    encoded += b" " * (-len(encoded) % 8)

    with open(dst_path, "wb") as f:
        f.write(struct.pack("<Q", len(encoded)))
        f.write(encoded)
        f.write(payload)
    print(f"{src_path} -> {dst_path}: {len(new_header)} header entries")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
