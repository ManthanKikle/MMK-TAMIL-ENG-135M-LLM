# MMK-TAMIL-ENG-135M-LLM

From scratch PyTorch pretraining pipeline for a 135M bilingual Tamil-English GPT-2 model trained on 6.1B interleaved tokens from AI4Bharat Sangraha and FineWeb Edu. Optimized for 2x T4 GPUs with torch.compile, DDP no_sync, 4 chunk cross entropy, HellaSwag evals, and automated Hugging Face checkpointing. The Total Training time for the model was about ~60 hours.

---

# Why I Built This

To really understand how LLMs are trained, I wanted to write every component myself in PyTorch from sharding and DDP gradient accumulation to learning rate scheduling and checkpoint recovery. Extending that into a bilingual Tamil English run on free 12 hour Kaggle T4 sessions forced me to solve practical VRAM, throughput, and multi session resumption problems, for 6 SHIFTS for total of 60 hours.

---

# How Train.ipynb Works

Everything runs inside the single 6 cell notebook (Train.ipynb) so it can run cleanly across multiple 12 hour Kaggle sessions:

1) Cell 1, Shift Config & Hub Setup: Chooses the current SHIFT (1 to 5) so the script knows whether to start fresh or resume from an earlier run. It also loads my Hugging Face API token from Kaggle Secrets and links the notebook to ManthanKikle/gpt2-tamil-english-135m for saving progress.

2) Cell 2, Streaming & Binary Shards: Streams Tamil (ai4bharat/sangraha) and English (HuggingFaceFW/fineweb-edu) text, skips documents already used in previous shifts, and mixes both languages 50/50. Each word/subword is converted into token IDs using zhagaramlabs/ezhuthu-64k and saved as 100M token .npy files in unsigned 16 bit integer format.

3) Cell 3, hellaswag.py: Downloads the HellaSwag validation dataset on the main GPU process while the second GPU waits, then formats each 4 choice question into token tensors and a mask so the model is only graded on the ending completions.

4) Cell 4, train.py: Writes out the full training script the 135M GPT-2 model, shard data loader, AdamW optimizer, cosine learning rate schedule, 2-GPU training loop, evaluations, and Hugging Face checkpoint sync.

5) Cell 5, DDP Launch: Launches 2 GPU training via torchrun --standalone --nproc_per_node=2 train.py with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid CUDA memory fragmentation.

6) Cell 6, Final Backup Sync: Uploads the local log/ folder (ckpt_latest.pt and log.txt) to Hugging Face Hub at the end of the session as an extra backup.

---

# Transformer Architecture (`GPT` in `train.py`)

The model is a decoder only Transformer with ~135.0M trainable parameters. It uses the standard GPT-2 layout (12 layers, 12 attention heads, 768 hidden dimensions, 1024-token context window), with the extra ~11M parameters coming from the larger 64,128 token Tamil-English vocabulary table.

```text
Input Token IDs: (B, T)  [T <= 1024]
       │
       ├──► Token Embedding (wte):    (64128, 768)  ──► 49.25M params
       └──► Position Embedding (wpe): (1024, 768)   ──►  0.79M params
       │
       ▼  x = wte(idx) + wpe(pos)  ──► (B, T, 768)
┌──────────────────────────────────────────────────────────────────┐
│  12x Pre-LayerNorm Transformer Blocks (7.08M params per block)   │
│                                                                  │
│  x ──► LayerNorm(768) ──► CausalSelfAttention ──► (+) ──► x      │
│                            • c_attn: 768 -> 2304 (12 heads x 64) │
│                            • Flash/SDPA causal mask              │
│                            • c_proj: 768 -> 768 (scaled init)    │
│                                                                  │
│  x ──► LayerNorm(768) ──► MLP ──────────────────► (+) ──► x      │
│                            • c_fc:   768 -> 3072 (4x expansion)  │
│                            • GELU(approximate='tanh')            │
│                            • c_proj: 3072 -> 768 (scaled init)   │
└──────────────────────────────────────────────────────────────────┘
       │
       ▼
  Final LayerNorm (ln_f): (768)  ──► 1,536 params
       │
       ▼
  LM Head (lm_head): Linear(768, 64128, bias=False)  [Weight-tied to wte]
       │
       ▼
  Output Logits: (B, T, 64128)
```

---

# Training & GPU Optimizations

For fitting a 64k vocab Transformer onto two 16 GB T4 GPUs within Kaggle's 12 hour limit, the following methods were used. 

1) 0.5M Token Batch Size via Gradient Accumulation: Each GPU processes 8 sequences of 1,024 tokens at a time (B = 8, T = 1024) and accumulates gradients over 32 micro-steps before updating weights

2) DDP no_sync(): Avoids syncing gradients between the two GPUs during the first 31 micro steps of each step, only communicating across GPUs on the final micro step.

3) 4-Chunk Cross-Entropy Loss: Calculating loss across all 64,128 vocabulary logits at once causes a big VRAM spike. Splitting the logits into 4 chunks and averaging the loss keeps peak memory well under 16 GB.

4) Mixed Precision + torch.compile: Trains in float16 with GradScaler on T4 GPUs (and automatically switches to bfloat16 on newer GPUs) while compiling the training graph with torch.compile. An uncompiled reference (raw_model) is kept alongside it for checkpoint saving, variable length HellaSwag evaluation, and text generation.

5) AdamW & Cosine LR Schedule: Applies weight_decay = 0.1 only to 2D weight matrices. The learning rate warms up linearly over 410 steps to 6e-4, then decays along a cosine curve down to 1.8e-5.

6) Multi-Shift Checkpointing: Every 250 steps, ckpt_latest.pt (model weights, optimizer state, GradScaler, and step counter) and log.txt are pushed to Hugging Face Hub. Moving to the next 12-hour session just means changing SHIFT in Cell 1.

---

# Evaluations & Monitoring

During training, the script checks progress in three ways:

1) Validation Loss (every 250 steps): Tests the model on 20 batches from a held out 50/50 Tamil-English validation file to make sure it isn't overfitting.

2) HellaSwag Accuracy (every 250 steps): Tests common sense reasoning across both GPUs by seeing how often the model picks the right ending out of 4 choices.

3) Sample Text Generation (every 500 steps): Prompts the model in both English ("Hello, I'm a language model,") and Tamil ("வணக்கம், நான் ஒரு மொழி மாதிரி,") so I can visually see its writing improve over time.

---

# Evaluation Results (Step 12,000)

Full evaluation notebook: `eng-tamil-eval.ipynb`

| Metric | Result | Reference |
|---|---|---|
| Parameters | 135,092,736 | GPT-2 small: 124M |
| Validation loss (50/50 Tamil-English) | 3.2126 (perplexity ~24.8) | not comparable to GPT-2 |
| HellaSwag (zero-shot) | 28.09% | GPT-2 124M: 29.45%, random: 25% |
| Tamil loss / perplexity (Sangraha) | 3.2247 / 25.15 | |
| English loss / perplexity (FineWeb-Edu) | 3.0322 / 20.74 | |

![Training and validation loss](assets/loss_curve.png)
![HellaSwag accuracy](assets/hellaswag.png)

1) Training health: Train and validation loss overlap, so there is no overfitting. Validation was still improving at step 12,000. The GPT-2 line in the plot is only a visual anchor, since per-token loss depends on the tokenizer and data.

2) HellaSwag: 28.09% is about 1.4 points below GPT-2 124M and 3 points above chance. It is English-only, so it says nothing about Tamil.

4) Generation: Text is fluent but unreliable. Expect invented facts, repetition loops, and occasional jumps into unrelated English after <|endoftext|>.

---

# Acknowledgments

1)Andrej Karpathy (build-nanogpt): The core GPT-2 model architecture, DataLoaderLite, NANOGPT_SCALE_INIT initialization, and HellaSwag evaluation structure are adapted from Andrej Karpathy's [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) tutorial and build-nanogpt repository.

2)Dataset & Tokenizer Authors: [AI4Bharat](https://huggingface.co/ai4bharat) for the Sangraha Tamil corpus, [HuggingFaceFW](https://huggingface.co/HuggingFaceFW) for FineWeb-Edu, and [Zhagaram Labs](https://huggingface.co/zhagaramlabs/ezhuthu-64k) for the ezhuthu-64k Tamil-English tokenizer.

3)Google Gemini(Hydrogen): Used as a thought partner and debugging assistant.

---
