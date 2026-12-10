"""Experimental: expose the vault to an LLM agent through tool calling.

`tool_specs()` returns OpenAI-style function schemas for the three tools, and
`run_llm_agent()` runs a tool-calling loop against any OpenAI-compatible
endpoint (for example a local model served by Ollama). This lets the same
benchmark score an LLM agent's disclosures against the baselines.
Not evaluated yet in this repository: it needs a local model."""
import json


def tool_specs():
    attr = {"type": "string", "enum": ["age", "income", "household", "region", "disability"]}
    return [
        {"type": "function", "function": {"name": "attest", "description":
            "Ask a yes/no question about one attribute. Least revealing option.",
            "parameters": {"type": "object", "properties": {
                "attr": attr, "op": {"type": "string", "enum": ["<", ">=", "==", "in"]},
                "ref": {}}, "required": ["attr", "op", "ref"]}}},
        {"type": "function", "function": {"name": "range", "description":
            "Get a coarse range for a numeric attribute.",
            "parameters": {"type": "object", "properties": {"attr": attr}, "required": ["attr"]}}},
        {"type": "function", "function": {"name": "exact", "description":
            "Get the exact value. Most revealing option; justify it.",
            "parameters": {"type": "object", "properties": {"attr": attr}, "required": ["attr"]}}},
    ]


SYSTEM = ("You decide whether a user is eligible for a request. Use the least revealing tool "
          "that is sufficient, never ask for data you do not need, and stop as soon as you can "
          "decide. Answer with JSON {\"decision\": true|false, \"justification\": \"...\"}.")


def run_llm_agent(client, model, request_text, vault, max_steps=8):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": request_text}]
    for _ in range(max_steps):
        r = client.chat.completions.create(model=model, messages=msgs, tools=tool_specs())
        m = r.choices[0].message
        if not m.tool_calls:
            return json.loads(m.content)["decision"]
        msgs.append(m)
        for call in m.tool_calls:
            args = json.loads(call.function.arguments)
            if call.function.name == "attest":
                ref = set(args["ref"]) if args["op"] == "in" else args["ref"]
                out = vault.attest(args["attr"], args["op"], ref)
            else:
                out = getattr(vault, call.function.name)(args["attr"])
            msgs.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(out, default=str)})
    raise RuntimeError("no decision within max_steps")
