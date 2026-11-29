# Bear-VQA: Unified Image Captioning & Visual Question Answering Engine

A multimodal encoder-decoder deep learning system built from scratch in PyTorch that performs both **Image Captioning** and **Visual Question Answering (VQA)** through a single unified Transformer architecture and FastAPI inference service.

## Key Engineering Highlights

* **Unified Multimodal Architecture:** Pairs a fine-tuned **ResNet-50** spatial feature extractor (`7x7` visual patch grid projected to `512`-dim embeddings) with a **4-layer causal Transformer Decoder** utilizing cross-attention over visual features.

* **Single-Model Dual-Mode Inference:** Unifies image captioning and VQA into a single autoregressive sequence format:

  ```
  [<START>] + [Question / Prompt Tokens] + [<SEP>] + [Target Answer / Caption Tokens] + [<END>]
  ```

  * **Visual Question Answering:** Passing an image alongside a natural language question conditions the decoder to generate targeted answers.
  * **Image Captioning Fallback:** Leaving the question blank automatically defaults to the `"describe the image"` prompt, generating descriptive captions without requiring a separate model.

* **Answer-Only Loss Masking:** Applies dynamic `-100` target masking during training so `CrossEntropyLoss` (with label smoothing) optimizes strictly on answer and caption tokens rather than wasting capacity predicting input prompt tokens.

* **VQA-Safe Training Pipeline:** Combines **Flickr8k** and **VQAv2** with a unified punctuation-aware vocabulary and spatially preserving image augmentations (avoiding horizontal flips and aggressive crops that corrupt left/right and counting queries).

* **Production-Ready REST API:** Exposes an asynchronous **FastAPI** endpoint (`/predict`) with **Beam Search** decoding (`beam_width=3`) for coherent multi-word generation.

## Project Structure

```
bear-vqa/
├── api/
│   ├── app.py              # FastAPI server & /predict REST endpoint
│   └── inference.py        # Autoregressive beam-search decoding engine
├── dataset/
│   ├── dataloader.py       # MultimodalDataset (Flickr8k + VQAv2) & batch collation
│   └── vocab.py            # Punctuation-aware tokenizer & vocabulary builder
├── models/
│   ├── bear.py             # End-to-end Bear encoder-decoder wrapper
│   ├── encoder.py          # ResNet-50 spatial feature extractor (layers 3 & 4 fine-tuned)
│   └── decoder.py          # Transformer decoder with sinusoidal positional encoding
├── weights/                # Place bear_vqa_checkpoint.pt here (gitignored)
├── main.py                 # Dual-dataset training & validation pipeline
└── requirements.txt
```

## Model Configuration

| Component | Specification |
| :--- | :--- |
| **Visual Encoder** | ResNet-50 (pretrained, `layer3` & `layer4` fine-tuned) -> `49 x 512` spatial grid |
| **Text Decoder** | 4-Layer Transformer Decoder (`embed_dim=512`, `num_heads=8`, `hidden_dim=2048`) |
| **Decoding Strategy** | Beam Search (`beam_width=3`, `max_length=30`) |
| **Optimizer & Schedule** | Differential AdamW (`5e-5` CNN / `3e-4` Transformer) with linear warmup + cosine decay |
| **Loss Function** | Masked Cross-Entropy Loss (`ignore_index=-100`, `label_smoothing=0.05`) |

## Quickstart

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/<your-username>/bear-vqa.git
cd bear-vqa
pip install -r requirements.txt
```

### 2. Download Model Weights (Required Before Launching)

Because PyTorch checkpoints are excluded from Git tracking, download the pre-trained checkpoint into the `weights/` directory before starting the server:

```bash
mkdir -p weights
# Option A: Download from your GitHub Release / Hugging Face Hub URL
curl -L "https://huggingface.co/subham-entity/bear-vqa-transformer/blob/main/bear_checkpoint.pt" -o weights/bear_checkpoint.pt
```

> **Note:** Ensure the file is saved at `weights/bear_checkpoint.pt` so `api/app.py` can load `model_state_dict`, `vocab`, and `vocab_size` on startup.

### 3. Launch the Inference API

Once the checkpoint is inside `weights/`, start the FastAPI server:

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

Interactive Swagger UI documentation will be available at `http://127.0.0.1:8000/docs`.

### 4. Training from Scratch (Optional / Google Colab)

To retrain the unified model on combined Flickr8k and VQAv2 splits:

```bash
python main.py
```

The training pipeline logs **Caption Validation Loss** and **VQA Validation Loss** independently each epoch and saves the best checkpoint (`model_state_dict`, `vocab`, and `vocab_size`).

## API Usage

### Visual Question Answering (Image + Question)

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -F "file=@sample.jpg" \
  -F "question=What color is the dog's collar?"
```

**Response:**

```json
{
  "filename": "sample.jpg",
  "question": "What color is the dog's collar?",
  "response": "red"
}
```

### Image Captioning Mode (Image Only)

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -F "file=@sample.jpg"
```

**Response:**

```json
{
  "filename": "sample.jpg",
  "question": "describe the image",
  "response": "a brown dog running through green grass ."
}
```

