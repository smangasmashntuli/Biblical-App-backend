# Local commentary — US-003

Run the Nest API and Next frontend as described in README.md. The existing Python retrieval worker starts a private CPU-only llama.cpp process on demand. This adds time per answer but avoids keeping a second model and conversation state resident between requests. No subscription or hosted inference is required.

Local files are excluded from Git. For another Windows x64 machine, download these two files and verify their SHA-256 values before use.

* [Qwen2.5 0.5B Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf) goes in this directory as qwen.gguf. SHA-256 74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db.
* [llama.cpp b13515](https://github.com/ggml-org/llama.cpp/releases/download/b13515/llama-b13515-bin-win-cpu-x64.zip) extracts to runtime/llama-server.exe with its accompanying DLLs. ZIP SHA-256 8956f5c4dac2f681965cd15c02d51301b880c908b18d6622080b0b0417093b0e.

The model receives the current concern for query interpretation. For commentary it receives the retrieved verse text and current concern. The response must have two text fields, meaning and application. Invalid output or a timeout leaves the original passage available. A model can still misread intent or produce an inaccurate explanation. Check the full chapter. The retrieval engine uses no model-generated Bible quotations.

Only the Bible vectors are stored. The local service uses a temporary loopback port and an ephemeral key for each generation. Keep personal messages out of test fixtures and logs.
