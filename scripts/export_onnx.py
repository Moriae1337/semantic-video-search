"""Export the CLIP *text* encoder to ONNX (fp32 + fp16) for torch-free serving.

    python scripts/export_onnx.py            # -> data/models/<model>/{text_fp32,text_fp16}.onnx

The server only embeds queries, so it needs the text tower alone: no image tower, no torch.
fp16 halves the file (254 -> 127 MB) with the same vectors. int8 quantization was tried and
dropped: dynamic int8 broke the embeddings (cosine 0.77 to torch), weight-only int8 kept them
but was 3x slower; ~100 MB of the model is the token-embedding table anyway (see decisions.md).
Checks at the end: tokenizer ids equal open_clip's, embeddings match torch (cosine).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import onnx
import open_clip
import torch
from huggingface_hub import hf_hub_download
from onnxruntime.transformers.float16 import convert_float_to_float16

from svs.config import get_settings
from svs.onnx_text import OnnxTextEmbedder, model_dir

# Same BPE vocabulary as open_clip's ViT-B-32 (OpenAI's), in the `tokenizers` format
TOKENIZER_REPO = "openai/clip-vit-base-patch32"


class TextTower(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens):
        return self.model.encode_text(tokens, normalize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", type=int, default=2000, help="captions used for the checks")
    args = parser.parse_args()

    s = get_settings()
    out = model_dir(s)
    out.mkdir(parents=True, exist_ok=True)

    model, _, _ = open_clip.create_model_and_transforms(
        s.model_name, pretrained=s.model_pretrained, device="cpu"
    )
    model.eval()
    tok = open_clip.get_tokenizer(s.model_name)

    fp32 = out / "text_fp32.onnx"
    dummy = tok(["a dog", "a cat playing"])
    torch.onnx.export(
        TextTower(model),
        (dummy,),
        fp32,
        input_names=["tokens"],
        output_names=["embedding"],
        dynamic_axes={"tokens": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    fp16 = out / "text_fp16.onnx"
    # keep_io_types: inputs/outputs stay int64/float32, only the weights and math are fp16
    onnx.save(convert_float_to_float16(onnx.load(str(fp32)), keep_io_types=True), str(fp16))
    tokenizer_src = hf_hub_download(TOKENIZER_REPO, "tokenizer.json")
    (out / "tokenizer.json").write_bytes(Path(tokenizer_src).read_bytes())
    for f in (fp32, fp16):
        print(f"{f.name}: {f.stat().st_size / 1e6:.0f} MB")

    # ---- checks on real queries --------------------------------------------------------
    captions_file = s.data_dir / "raw" / "msrvtt" / "captions.json"
    captions = [c for v in json.loads(captions_file.read_text("utf-8")).values()
                for c in v["captions"]]  # fmt: skip
    random.Random(0).shuffle(captions)
    texts = captions[: args.check]

    with torch.no_grad():
        ref = model.encode_text(tok(texts), normalize=True).numpy()
    report = {}
    for name in ("text_fp32.onnx", "text_fp16.onnx"):
        emb = OnnxTextEmbedder(out / name, out / "tokenizer.json", threads=1)
        same_ids = (emb.tokenize(texts) == tok(texts).numpy()).all(axis=1).mean()
        t0 = time.perf_counter()
        vecs = emb.embed_text(texts)
        ms = (time.perf_counter() - t0) / len(texts) * 1000
        t0 = time.perf_counter()
        for t in texts[:50]:
            emb.embed_text([t])
        single = (time.perf_counter() - t0) / 50 * 1000
        cos = (vecs * ref).sum(axis=1)
        report[name] = {
            "tokens_identical": float(same_ids),
            "cosine_mean": float(cos.mean()),
            "cosine_min": float(cos.min()),
            "ms_per_text_batched": round(ms, 2),
            "ms_one_query": round(single, 2),
        }
        print(name, report[name])
    (out / "export_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
