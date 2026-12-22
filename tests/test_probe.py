import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from lockblame.lock import Store
from lockblame.probe import (CachedProber, FakeProber, ProbeResult, VllmProber,
                             adapter_name, render)
from lockblame.task import DEFAULT_SAMPLING, SYSTEM_PROMPT, to_label

QWEN_TEMPLATE = """{%- if messages[0]['role'] == 'system' %}
    {{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}
{%- else %}
    {{- '<|im_start|>system\\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\\n' }}
{%- endif %}
{%- for message in messages %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) or (message.role == "assistant" and not message.tool_calls) %}
        {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
{%- endif %}
"""

ROWS = [
    {"text": "my card still hasn't arrived", "label": "card_arrival"},
    {"text": "I forgot my PIN and now it's blocked", "label": "pin_blocked"},
    {"text": "what rate do you use for euros?", "label": "exchange_rate"},
    {"text": "the ATM charged me a fee", "label": "cash_withdrawal_charge"},
]

ANSWERS = {
    "my card still hasn't arrived": "card_arrival",
    "I forgot my PIN and now it's blocked": "pin_blocked\n",
    "what rate do you use for euros?": "change_pin",
    "the ATM charged me a fee": "I think this is about a fee.",
}


def test_render_qwen_template():
    prompt = render(QWEN_TEMPLATE, "Be brief.", "hello")
    assert prompt == ("<|im_start|>system\nBe brief.<|im_end|>\n"
                      "<|im_start|>user\nhello<|im_end|>\n"
                      "<|im_start|>assistant\n")


def test_to_label():
    assert to_label("card_arrival") == "card_arrival"
    assert to_label("Pin_Blocked.\nanything") == "pin_blocked"
    assert to_label("It is change_pin or pin_blocked") == "invalid"


def test_probe_result():
    r = ProbeResult([True, True, False, True], [0.1, 0.2, 0.3, 0.4], ["", "", "", ""])
    assert r.accuracy() == 0.75
    r = ProbeResult([True] * 20, [i / 10 for i in range(1, 21)], [""] * 20)
    assert r.p95() == 1.9


def test_fake_prober():
    fake = FakeProber(lambda lock, repeat: [True, lock["sampling"]["temperature"] == 0])
    assert fake.run({"sampling": {"temperature": 0}}).outcomes == [True, True]
    assert fake.run({"sampling": {"temperature": 1}}).outcomes == [True, False]
    assert fake.calls == 2


def test_cache_hits_same_repeat_and_misses_a_new_one(tmp_path):
    fake = FakeProber(lambda lock, repeat: [repeat % 2 == 0, True])
    cached = CachedProber(fake, str(tmp_path))
    lock = {"sampling": {"temperature": 0}}

    first = cached.run(lock, repeat=0)
    assert cached.run(lock, repeat=0) == first
    assert fake.calls == 1

    assert cached.run(lock, repeat=1).outcomes == [False, True]
    assert fake.calls == 2
    cached.run({"sampling": {"temperature": 1}}, repeat=0)
    assert fake.calls == 3


class FakeVllm(BaseHTTPRequestHandler):
    loaded = set()
    completions = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/load_lora_adapter":
            if body["lora_name"] in self.loaded:
                return self.reply(400, {"error": "already loaded"})
            self.loaded.add(body["lora_name"])
            return self.reply(200, "ok")
        if self.path == "/v1/unload_lora_adapter":
            if body["lora_name"] not in self.loaded:
                return self.reply(404, {"error": "not loaded"})
            self.loaded.discard(body["lora_name"])
            return self.reply(200, "ok")
        if self.path == "/v1/completions":
            if body["model"] not in self.loaded:
                return self.reply(404, {"error": "model does not exist"})
            self.completions.append(body)
            text = body["prompt"].split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
            if text == "crash":
                return self.reply(500, {"error": "boom"})
            return self.reply(200, {"choices": [{"text": ANSWERS.get(text, "")}]})
        self.reply(404, {})

    def reply(self, code, data):
        raw = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    FakeVllm.loaded, FakeVllm.completions = set(), []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


class FakeKubectl:
    def __init__(self):
        self.calls = []

    def __call__(self, cmd):
        self.calls.append(cmd)
        return "vllm-7d9f-abcde\n" if "get" in cmd else ""


def make_lock(store, tmp_path, rows=ROWS, template=QWEN_TEMPLATE):
    adapter = tmp_path / "adapter"
    adapter.mkdir(exist_ok=True)
    (adapter / "adapter_config.json").write_text('{"r": 16}')
    eval_bytes = "".join(json.dumps(r) + "\n" for r in rows).encode()
    return {
        "adapter": {"digest": store.put_dir(str(adapter)), "source": "test"},
        "system_prompt": store.put_text(SYSTEM_PROMPT),
        "chat_template": store.put_text(template),
        "sampling": dict(DEFAULT_SAMPLING),
        "eval_set": store.put_bytes(eval_bytes),
    }


def test_vllm_prober(server, tmp_path):
    store = Store(str(tmp_path / "store"))
    lock = make_lock(store, tmp_path)
    kubectl = FakeKubectl()
    result = VllmProber(server, store, run=kubectl, warmup=2).run(lock)

    assert result.outcomes == [True, True, False, False]
    assert result.answers[1] == "pin_blocked\n"
    assert len(result.seconds) == 4

    name = adapter_name(lock["adapter"]["digest"])
    assert name.startswith("a-") and len(name) == 8
    cp = [c for c in kubectl.calls if "cp" in c][0]
    assert "--no-preserve=true" in cp
    assert cp[-2:] == [store.dir_path(lock["adapter"]["digest"]), f"vllm-7d9f-abcde:/adapters/{name}"]
    assert FakeVllm.loaded == set()

    assert all(c[c.index("-n") + 1] == "lockblame" for c in kubectl.calls)
    with pytest.raises(TypeError):
        VllmProber(server, store, kubectl_target=("inference", "vllm"))

    assert len(FakeVllm.completions) == 2 + 4
    first = FakeVllm.completions[2]
    assert first["model"] == name
    assert first["temperature"] == 0 and first["max_tokens"] == 16
    assert first["prompt"] == render(QWEN_TEMPLATE, SYSTEM_PROMPT, ROWS[0]["text"])


def test_a_changed_template_reaches_the_server(server, tmp_path):
    store = Store(str(tmp_path / "store"))
    marked = QWEN_TEMPLATE.replace("<|im_start|>assistant", "MARKER <|im_start|>assistant")
    lock = make_lock(store, tmp_path, template=marked)
    VllmProber(server, store, run=FakeKubectl(), warmup=0).run(lock)
    assert all("MARKER <|im_start|>assistant" in c["prompt"] for c in FakeVllm.completions)


def test_adapter_is_unloaded_when_a_request_fails(server, tmp_path):
    store = Store(str(tmp_path / "store"))
    lock = make_lock(store, tmp_path, rows=ROWS + [{"text": "crash", "label": "card_arrival"}])
    with pytest.raises(requests.HTTPError):
        VllmProber(server, store, run=FakeKubectl(), warmup=0).run(lock)
    assert FakeVllm.loaded == set()
