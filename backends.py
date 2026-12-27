#!/usr/bin/env python3
"""Inference backends for the seed-picker.

The variable under test is Dory2.0's loop count k (config field
`n_recurrent_loops`, max 4). Every backend exposes:

    generate(prompt, loops, max_new_tokens) -> (text, n_output_tokens)

Backends:
  hf    — local transformers load of a Dory2.0 checkpoint directory.
          Loop count is set by overriding config.n_recurrent_loops at
          load time; the model is reloaded when k changes (4 loads max
          per run — simple and honest: k is an architecture setting of
          this checkpoint, not a sampling parameter).
          NVFP4 note: the NVFP4 checkpoint declares
          "requires_per_matrix_serving_qualification"; if transformers
          cannot execute it on the local torch build, load the BF16
          checkpoint instead (same weights, dequantised reference) and
          record which one ran in the results file. Loop count is a
          property of the architecture, not of the quantisation, so the
          comparison stays valid; the substitution must be reported.
  http  — any OpenAI-compatible endpoint (e.g. a vLLM serve). Loop count
          is passed as the extra body field "n_recurrent_loops" and as
          "loops"; servers that ignore unknown fields degrade to their
          configured default, so this backend records a warning — the
          pilot uses `hf` for that reason.
  mock  — deterministic scripted stand-in (kernel picker dressed in the
          same interface) for harness smoke tests ONLY. Its outputs are
          labelled backend="mock" in every result row and must never be
          reported as model results.
"""
import json
import re
import urllib.request


class HFBackend:
    name = "hf"

    def __init__(self, model_dir):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_dir = model_dir
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = None
        self.loops = None

    def _load(self, loops):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM

        cfg = AutoConfig.from_pretrained(self.model_dir)
        cfg.n_recurrent_loops = loops
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_dir, config=cfg, dtype=torch.bfloat16,
            device_map="cuda",
        )
        self.model.eval()
        self.loops = loops

    def generate(self, prompt, loops, max_new_tokens=160):
        torch = self.torch
        if self.model is None or self.loops != loops:
            self._load(loops)
        msgs = [{"role": "user", "content": prompt}]
        try:
            text = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            text = prompt
        ids = self.tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = self.model.generate(
                **ids, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=self.tok.eos_token_id)
        gen = out[0][ids["input_ids"].shape[1]:]
        return self.tok.decode(gen, skip_special_tokens=True), len(gen)


class LlamaServerBackend:
    """llama.cpp route — the only runtime that executes Dory2.0 today.

    Requires a llama-server built with Dory2 support (ggml-org/
    llama.cpp PR #32766, branch shan18/llama.cpp:nemotron-academia;
    upstream has no dory2 arch and the fleet's Nov-2026 fork knows
    only Dory1.0's "dory" arch). Loop count is a SERVER-LAUNCH setting
    here, not a per-request field: the server is (re)launched with
        --override-kv "dory2.num_loops=int:<k>,dory2.recurrent_kv_cache_mode=str:last_loop"
    whenever k changes — the same pattern the fleet's Dory1.0 matrix
    runs used (~/dory-lab/run_matrix.sh on the Thor). Prompts are sent
    with reasoning off: the Dory1.0 lab found vendor reasoning mode
    reaches answers and then fails to emit them inside the budget;
    seed proposals are one-line outputs and must not be spent inside a
    reasoning trace."""

    name = "llama"

    def __init__(self, server_bin, gguf_path, port=18123, ctx=8192):
        self.bin = server_bin
        self.gguf = gguf_path
        self.port = port
        self.ctx = ctx
        self.proc = None
        self.loops = None

    def _launch(self, loops):
        import subprocess
        import time

        self._stop()
        cmd = [self.bin, "-m", self.gguf, "--port", str(self.port),
               "-c", str(self.ctx), "--reasoning", "off",
               "--override-kv",
               f"dory2.num_loops=int:{loops},"
               "dory2.recurrent_kv_cache_mode=str:last_loop"]
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(90):
            try:
                with urllib.request.urlopen(
                        f"http://127.0.0.1:{self.port}/health",
                        timeout=3) as r:
                    if r.status == 200:
                        self.loops = loops
                        return
            except Exception:
                time.sleep(2)
        raise RuntimeError("llama-server did not become healthy")

    def _stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except Exception:
                self.proc.kill()
            self.proc = None

    def generate(self, prompt, loops, max_new_tokens=160):
        if self.proc is None or self.loops != loops:
            self._launch(loops)
        body = {"prompt": prompt, "n_predict": max_new_tokens,
                "temperature": 0, "cache_prompt": False}
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/completion",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            data = json.loads(r.read())
        return data.get("content", ""), data.get(
            "tokens_predicted", 0)


class HTTPBackend:
    name = "http"

    def __init__(self, base_url, model):
        self.base = base_url.rstrip("/")
        self.model = model

    def generate(self, prompt, loops, max_new_tokens=160):
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new_tokens,
            "temperature": 0,
            "n_recurrent_loops": loops,
            "loops": loops,
        }
        req = urllib.request.Request(
            self.base + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            data = json.loads(r.read())
        text = data["choices"][0]["message"]["content"]
        ntok = data.get("usage", {}).get("completion_tokens", 0)
        return text, ntok


class MockBackend:
    """Smoke-test stand-in: answers with the kernel picker's next choice.
    NOT a model. Exists so the harness can be validated end-to-end on a
    laptop before the 4B checkpoint is involved."""

    name = "mock"

    def __init__(self):
        self._pending = []
        self._n = 0

    def queue_seeds(self, seeds):
        self._pending = list(seeds)

    def generate(self, prompt, loops, max_new_tokens=160):
        if self._pending:
            s = self._pending.pop(0)
            return "SEED " + " ".join(str(v) for v in s), 8
        # deterministic pseudo-random ternary seed from a counter, so the
        # harness's distinct-seed / scoring / budget paths all execute
        import hashlib

        self._n += 1
        h = hashlib.sha256(f"mock-{self._n}".encode()).digest()
        s = tuple((b % 3) - 1 for b in h[:6])
        return "SEED " + " ".join(str(v) for v in s), 8


_SEED_RE = re.compile(r"SEED\s+(-?1|0|1)(?:[\s,]+(-?1|0|1)){5}", re.I)


def parse_seed(text):
    """Extract the first valid ternary 6-vector after the word SEED.
    Returns None on any malformed output (the caller counts it as a
    wasted evaluation — parsing charity would inflate the picker)."""
    m = _SEED_RE.search(text or "")
    if not m:
        return None
    nums = re.findall(r"-?1|0", m.group(0).replace(",", " "))
    # group(0) begins with 'SEED'; take the numeric tokens only
    toks = [t for t in re.split(r"[\s,]+", m.group(0)) if t in ("-1", "0", "1")]
    if len(toks) != 6:
        return None
    return tuple(int(t) for t in toks)


def make_backend(kind, **kw):
    if kind == "hf":
        return HFBackend(kw["model_dir"])
    if kind == "llama":
        return LlamaServerBackend(kw["server_bin"], kw["model"])
    if kind == "http":
        return HTTPBackend(kw["base_url"], kw["model"])
    if kind == "mock":
        return MockBackend()
    raise ValueError(kind)
