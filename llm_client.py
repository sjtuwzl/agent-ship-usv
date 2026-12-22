# -*- coding: utf-8 -*-
"""统一 DeepSeek JSON 客户端（自包含，支持 SHA256 本地缓存与重试）。"""
import hashlib
import json
import os
import re
import time
import urllib.request

import config


class LLMClient(object):
    def __init__(self, temperature=0.0, max_tokens=1536, use_cache=True, api_key=None):
        self.key = config.get_api_key(api_key)
        self.url = config.BASE_URL.rstrip("/") + "/chat/completions"
        self.model = config.MODEL
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.use_cache = bool(use_cache)
        self.cache_dir = config.CACHE_DIR
        os.makedirs(self.cache_dir, exist_ok=True)
        self.n_calls = 0
        self.n_cache_hits = 0
        self.total_latency_s = 0.0

    def _cache_path(self, sys_msg, user_msg):
        h = hashlib.sha256(
            (self.model + "|" + str(self.temperature) + "|" + sys_msg + "|" + user_msg).encode("utf-8")
        ).hexdigest()[:24]
        return os.path.join(self.cache_dir, h + ".json")

    def ask_json(self, sys_msg, user_msg, tag=""):
        cpath = self._cache_path(sys_msg, user_msg)
        if self.use_cache and self.temperature == 0.0 and os.path.isfile(cpath):
            self.n_cache_hits += 1
            with open(cpath, "r", encoding="utf-8") as f:
                return json.load(f)["parsed"]

        payload = json.dumps({
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
        }).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=payload,
            headers={
                "Authorization": f"Bearer {self.key}",
                "Content-Type": "application/json",
            },
        )
        last_err = None
        for attempt in range(3):
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                lat = time.perf_counter() - t0
                self.n_calls += 1
                self.total_latency_s += lat
                txt = body["choices"][0]["message"]["content"]
                m = re.search(r"\{.*\}", txt, re.S)
                parsed = json.loads(m.group(0) if m else txt)
                if self.use_cache and self.temperature == 0.0:
                    with open(cpath, "w", encoding="utf-8") as f:
                        json.dump(
                            {"tag": tag, "latency_s": round(lat, 3), "parsed": parsed},
                            f,
                            ensure_ascii=False,
                            indent=2,
                        )
                return parsed
            except Exception as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM call failed ({tag}): {last_err}")


# Item #2B 评测脚本按名称引用 DeepSeekClient；与 LLMClient 为同一实现。
DeepSeekClient = LLMClient
