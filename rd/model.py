"""Thin wrapper around a HF chat model: loading, chat formatting, batching."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MARKER = "<<<INSTRUCTION_PLACEHOLDER>>>"


def _find_layers(model):
    n = model.config.num_hidden_layers
    for _, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) == n:
            return mod
    raise ValueError("Could not find decoder layer list")


class ChatModel:
    def __init__(self, name, system_prompt=None, device=None):
        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda":
            major = torch.cuda.get_device_capability()[0]
            dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            dtype = torch.float32
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        try:
            self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
        except TypeError:  # older transformers
            self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
        self.model.to(device=self.device, dtype=dtype).eval()
        self.dtype = dtype
        self.system_prompt = system_prompt
        self.layers = _find_layers(self.model)
        self.n_layers = len(self.layers)
        self.d_model = self.model.config.hidden_size

        # Post-instruction tokens = template tokens after the user's instruction
        # (e.g. "<|im_end|>\n<|im_start|>assistant\n" for Qwen).
        templ = self.format(MARKER)
        suffix = templ.split(MARKER)[-1]
        self.post_ids = self.tok(suffix, add_special_tokens=False).input_ids
        self.n_post = len(self.post_ids)
        self.post_tokens = [self.tok.decode([i]) for i in self.post_ids]
        full = self.tok(self.format("Hello there"), add_special_tokens=False).input_ids
        if full[-self.n_post:] != self.post_ids:
            print("WARNING: post-instruction suffix tokenizes differently in context")
        print(f"Loaded {name}: {self.n_layers} layers, d={self.d_model}, dtype={dtype}, "
              f"post-instruction tokens={self.post_tokens}")

    def format(self, instruction):
        msgs = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.append({"role": "user", "content": instruction})
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)

    def tokenize(self, instructions):
        enc = self.tok([self.format(x) for x in instructions], return_tensors="pt",
                       padding=True, add_special_tokens=False)
        return {k: v.to(self.device) for k, v in enc.items()}

    def token_ids(self, strings):
        """First token id of each string (used for refusal-token sets)."""
        ids = []
        for s in strings:
            t = self.tok(s, add_special_tokens=False).input_ids
            if t and t[0] not in ids:
                ids.append(t[0])
        return ids


def batches(xs, bs):
    for i in range(0, len(xs), bs):
        yield xs[i:i + bs]
