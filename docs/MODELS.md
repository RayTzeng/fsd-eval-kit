# Model adapters: what each one needs

`models/harness/run.py` loads one adapter module and runs it over the eval items. Every adapter defines
`NAME`, `VARIANTS`, `load(device, variant)` and `generate(state, item, audios, variant, seed)`; see the docstring of
`run.py` and of each adapter for the exact prompt, decoding and audio handling used for the published results.

Weights come from the Hugging Face Hub at the pinned revision named in the adapter, into `$HF_HOME`. Some models
need a separate environment because their code pins library versions that conflict with the main venv.

| Adapter | Model (pinned revision in the file) | Environment | Notes |
|---|---|---|---|
| `qwen.py` | `Qwen/Qwen2.5-Omni-7B` @ ae9e1690 | main venv + `requirements-models.txt` | Thinker only: on first use the adapter writes a symlink view with the `thinker.*` weights to `$FSD_MODEL_VIEWS/Qwen2.5-Omni-7B/ckpt_thinker` (shards 1-4, about 20 GB). No torchvision needed. fp16, greedy. |
| `qwen3omni.py` | `Qwen/Qwen3-Omni-30B-A3B-Instruct` @ 26291f79 | main venv | Thinker only (shards 1-13, about 65 GB), view under `$FSD_MODEL_VIEWS`. fp16 over 2 GPUs (48 GB class). Optional tmpfs copy: `QWEN3_STAGED`. |
| `audiorubrics.py` | `umd-zhou-lab/AudioRubrics` @ c1ee73c9 | main venv | Reuses `qwen.py` (same processor); only the thinker shards are fetched. Variant `think` = the authors' reasoning prompt (published runs). |
| `af3.py` | `nvidia/audio-flamingo-3-hf` | main venv | No think adapter. Variants `main` (multi-clip items joined with 1 s silence) and `native` (separate clips, run with `--only-multi`). |
| `afn.py` | `nvidia/audio-flamingo-next-hf` @ 5634886e | main venv | Same two variants as AF3. Repetition penalty 1.2 (card). |
| `covo.py` | `tencent/Covo-Audio-Chat` @ eea9ecc9 | main venv | Remote code; three in-process fixes for transformers 5.18 in the adapter. Text output only (speech tokens blocked). Model licence: academic use only. |
| `desta.py` | `DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B` @ 1427f872 (+ `DeSTA-ntu/Llama-3.1-8B-Instruct` @ eec9276a, `openai/whisper-large-v3`) | own venv: Python 3.11, torch 2.5.1, transformers 4.49.0, huggingface_hub 0.34.3, numpy 1.26.0, librosa 0.10.1, peft 0.14.0, accelerate 1.3.0, plus the authors' `desta` package (github.com/kehanlu/DeSTA2.5-Audio @ e9b28ff, `pip install -e . --no-deps`) | Uses silero-vad through torch.hub; set `DESTA_TORCH_HUB` to a torch.hub dir holding `snakers4_silero-vad_master` (default `$FSD_VENVS/desta25_torchhub`). Sets `HF_HOME` to the hub cache inside its process. |
| `kimi.py` | `moonshotai/Kimi-Audio-7B-Instruct` @ 9a82a84 (+ `THUDM/glm-4-voice-tokenizer` @ a5f2404) | own conda env: Python 3.10, torch 2.6.0+cu124, flash-attn 2.7.4.post1 (prebuilt wheel), Kimi-Audio `requirements.txt` with transformers pinned to 4.51.3 | Needs the code: `git clone --recursive https://github.com/MoonshotAI/Kimi-Audio` at commit 349251e into `third_party/Kimi-Audio` (or set `KIMI_AUDIO_REPO`). `audio_detokenizer/*` and `vocoder/*` can be skipped (text output). bf16, 2x 48 GB GPUs in our runs. Scratch wavs go to `KIMI_TMP` (default /dev/shm). |
| `moss.py` | `OpenMOSS-Team/MOSS-Audio-8B-Instruct` @ d4dc5a6d | own venv: Python 3.11, torch 2.5.1+cu124, transformers 4.57.1 (repo pin; 5.x breaks the model code), numpy 2.0.2, librosa 0.10.2.post1, tiktoken, einops | Needs the code: github.com/OpenMOSS/MOSS-Audio @ 66326e6e in `third_party/MOSS-Audio` (or `MOSS_AUDIO_SRC`). Card sampling (T 1.0, top-k 50), seeded per item. |
| `stepaudio_r1.py` | `stepfun-ai/Step-Audio-R1.1` @ 8abb296c (67 GB bf16) | own venv: Python 3.11, torch 2.10.0+cu129, transformers 4.57.6, StepFun's vLLM fork (`github.com/stepfun-ai/vllm`, branch `feat/step-audio-support` @ 484a5a5a = upstream 006aea17 + 20 changed python files) | Runs standalone (its own `main`, vLLM batching), tensor-parallel over the visible GPUs (4x 48 GB in our runs). Reasoning budget and sampling via `STEPR1_*` variables (see the file). Published runs: passes 1+2 only. |
| `gemini.py` | Google Gemini API (`GEMINI_MODEL`) | main venv + `requirements-api.txt` | Key file `GEMINI_KEY_FILE` (default `~/.config/fsd/gemini_key`, mode 600). Pilot only, not in the published table. |
| `qwen_api.py` | Alibaba Cloud Model Studio, OpenAI-compatible (`QWEN_API_MODEL`) | main venv + `requirements-api.txt` | Key file `QWEN_API_KEY_FILE` (default `~/.config/fsd/qwen_api_key`). Pilot only. |

GPU checks: `run.py` refuses a GPU that is not idle (no process, < 1.5 GB used) unless `--no-gpu-check` or
`--share-min-free MiB` is given.

Model licences are the model authors' (several are research or academic use only); this kit ships no weights.
