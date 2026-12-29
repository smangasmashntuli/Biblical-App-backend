# Local generation and ranking

Main chat uses Qwen3 1.7B Q4_K_M. Chapter chat retains Qwen2.5 1.5B Instruct Q4_K_M with llama.cpp on localhost and MiniLM via ONNX Runtime. No paid service, API key subscription or hosted inference is required. Place the files below under backend/scripture/models or point SELAH_MODELS to a directory containing them. The Windows CPU runtime stays under backend/scripture/runtime. Do not commit the weights.

* qwen15.gguf from [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf). SHA-256 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e.
* mini.onnx from [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx). SHA-256 6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452. Use its [tokenizer.json](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json).
* [llama.cpp b13515](https://github.com/ggml-org/llama.cpp/releases/download/b13515/llama-b13515-bin-win-cpu-x64.zip) with DLLs in runtime. ZIP SHA-256 8956f5c4dac2f681965cd15c02d51301b880c908b18d6622080b0b0417093b0e.

* [Qwen3 1.7B](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_K_M.gguf) as qwen3.gguf, SHA-256 b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897. Keep the filename so the prompt disables thinking. The development copy can point to the same weights through a local models/guidance.path file containing the absolute path. If the file is absent, guidance falls back to the older generator. BIBLE_GENERATOR overrides both models for benchmark runs.

## Retrieval and generation

Install the [MS MARCO MiniLM L6 reranker](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) under the same models directory. Only local ONNX files are loaded at runtime.

| Source | Local filename | SHA-256 |
| --- | --- | --- |
| onnx/model_quint8_avx2.onnx | rank.onnx | c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9 |
| tokenizer.json | rank.json | d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66 |

The safety screen runs before guidance. The retrieval stage combines full-corpus semantic similarity with term evidence and model-generated search phrases. Up to 20 candidates per search are scored against both individual verses and their immediate neighbours in the same chapter. Relationships and theological questions also use perspective and paraphrase scores. Search expansions never become quotations. No user message is added to the index. Each accepted passage comes from the installed WEB archive.

The first generation call for each explanation receives only Scripture. The separate application call receives the message and lesson. Semantic checks, quote and duplication checks, and language filters can reject a draft. If no verified answer survives, the client requests clarification. These checks cannot establish theological truth. Keep human review in the release process. The app can return fewer than three passages, especially under the local generation time limit. During overload it queues briefly or reports busy without returning an unchecked match. Chapter questions stay inside the selected chapter.

Run python check_retrieval.py, check_generation.py, check_safety.py, check_grounding.py, check_conflict.py and check_rag.py individually from backend. Evaluate new wording with the live model as well. Check whether each answer distinguishes the speaker from the reader, avoids predictions and validates the reader's concern without assuming guilt or ownership. Never store real messages as fixtures.

