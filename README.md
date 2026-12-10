# MMK-TAMIL-ENG-135M-LLM
From-scratch PyTorch pretraining pipeline for a 135M bilingual Tamil-English GPT-2 model trained on 6.1B interleaved tokens from AI4Bharat Sangraha and FineWeb-Edu. Optimized for 2x T4 GPUs with torch.compile, DDP no_sync, 4-chunk cross-entropy, HellaSwag evals, and automated Hugging Face checkpointing.
