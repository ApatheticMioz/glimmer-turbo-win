# Security and exposure guidance

- The llama.cpp server and compatibility proxy bind localhost by default. Do not expose either port to
  untrusted networks without adding authentication/TLS at a trusted reverse proxy; the proxy forwards
  client headers (including Authorization) to the upstream server.
- `bench/eval_suite.py` executes model-generated Python unsandboxed for HumanEval; run only in an
  isolated environment.
- No API keys, model weights, NVIDIA runtime DLLs or private fixture payloads are redistributed.
- Report security issues privately via GitHub security advisories rather than public issues.
