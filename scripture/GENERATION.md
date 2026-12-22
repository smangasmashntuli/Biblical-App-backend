# Local generation and ranking

The project uses Qwen2.5 1.5B Instruct Q4_K_M with llama.cpp on localhost and MiniLM via ONNX Runtime. No paid service, API key subscription or hosted inference is required. Place the files below under backend/scripture/models or point SELAH_MODELS to a directory containing them. The Windows CPU runtime stays under backend/scripture/runtime. Do not commit the weights.

* qwen15.gguf from [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf). SHA-256 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e.
* mini.onnx from [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx). SHA-256 6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452. Use its [tokenizer.json](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json).
* [llama.cpp b13515](https://github.com/ggml-org/llama.cpp/releases/download/b13515/llama-b13515-bin-win-cpu-x64.zip) with DLLs in runtime. ZIP SHA-256 8956f5c4dac2f681965cd15c02d51301b880c908b18d6622080b0b0417093b0e.

One model process runs per request and exits afterward. The model interprets the concern, suggests search terms and ranks candidates from the full corpus using only the supplied candidate IDs. The server selects at most three distinct source rows and extracts nearby verses from the same chapter. Each explanation is checked for excessive overlap, some ownership errors, and unsupported claims before display. Failed drafts get one revision. If all fail, the top verified passage remains available with a notice. Automated screening does not prove theological accuracy.

Run python check_retrieval.py, python check_generation.py and python check_safety.py from backend. For human review, vary the speaker, ownership and negation while holding vocabulary constant. Confirm each passage independently, check context in the reader and flag repetitive explanations or invented assumptions. Include nonreligious requests and distress cases. Do not store real messages in fixtures.

