# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate `decision_spec_reference.json` from Granite Switch's own renderer.

    git -C <granite-switch checkout> show 54bc2cdbb859a121c0a38f400d3a464d3cb85833:src/granite_switch/decision_spec.py > "$TMPDIR/decision_spec_ref.py"
    python test/formatters/granite/testdata/regenerate_decision_spec_reference.py \\
        "$TMPDIR/decision_spec_ref.py" test/formatters/granite/testdata/decision_spec_reference.json

The script needs only the standard library. Specs and inputs are synthetic.

`cases` are direct `render_question` calls. `helper_cases` describe a
`decide`/`choose`/`score` call and carry the messages Granite Switch's
`/v1/systemone` strategy would build for it: option names and descriptions are
shaped as vLLM 0.32's `parse_options` shapes them (a choice option is
`(name, str(description))`, a yes/no question is `("yes", str(true))` then
`("no", str(false))`, a score level is `(str(level), None)`), the state through
`text_of`, and every added token and decision marker escaped via `specials`.
"""

import importlib.util
import json
import pathlib
import sys

if len(sys.argv) != 3:
    raise SystemExit(
        "usage: regenerate_decision_spec_reference.py <decision_spec.py> <out.json>"
    )
loaded = importlib.util.spec_from_file_location("gs_decision_spec", sys.argv[1])
assert loaded is not None and loaded.loader is not None
ref = importlib.util.module_from_spec(loaded)
loaded.loader.exec_module(ref)

HEADER_BLOCK = {
    "messages": [
        {"role": "user", "content": "State:\n{state}"},
        {
            "role": "user",
            "content": "Question:\n{instructions}\n\nOptions:\n{options}\n\nReply with exactly one option label.",
        },
    ],
    "question_types": {
        "choice": {},
        "noul": {
            "order": ["no", "yes"],
            "fallback_text": {"no": "No / false", "yes": "Yes / true"},
        },
        "score": {},
    },
}
MARKER_BLOCK = {
    "invocation_marker": "### SYNTH",
    "system_prompt": "You answer with one option label.",
    "messages": [
        {"role": "user", "content": "Context: {state}"},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "{marker}\nAsk: {instructions}\n{options}"},
    ],
    "option_line": "({label}) {text}",
    "option_separator": " | ",
    "empty_state": "nothing",
    "labels": ["1", "2", "3", "4"],
    "question_types": {
        "choice": {},
        "noul": {"fallback_text": {"yes": "affirmative"}},
        "score": {"fallback_text": {"0": "low"}},
    },
}
WIDE_BLOCK = dict(HEADER_BLOCK, labels=[f"L{i:02d}" for i in range(30)])
specs = {
    "header": ref.normalize_decision_block(
        HEADER_BLOCK, adapter_name="synth", activation="generation"
    ),
    "marker": ref.normalize_decision_block(
        MARKER_BLOCK, adapter_name="synth2", activation="marker"
    ),
    "wide": ref.normalize_decision_block(
        WIDE_BLOCK, adapter_name="synth3", activation="generation"
    ),
}
ADDED_TOKENS = [
    "<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>", "<|decision|>",
    "<think>", "</think>", "<tool_call>", "</tool_call>", "<tools>", "</tools>",
]  # fmt: skip


def pool_of(spec: dict) -> list[str]:
    return (
        list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        if spec["labels"] == "letters"
        else spec["labels"]
    )


def specials_of(spec: dict) -> list[str]:
    found = set(ADDED_TOKENS) | ({spec["invocation_marker"]} - {""})
    return sorted(found, key=len, reverse=True)


cases = []


def add(sname, qtype, state, instr, options):
    spec = specs[sname]
    messages, order = ref.render_question(
        spec, qtype=qtype, state=state, instructions=instr, options=options,
        labels=pool_of(spec), specials=[],
    )  # fmt: skip
    cases.append(
        dict(
            spec=sname,
            qtype=qtype,
            state=state,
            instructions=instr,
            options=options,
            messages=messages,
            order=order,
        )
    )


for s in ("header", "marker"):
    add(
        s,
        "choice",
        "Payouts failed twice.",
        "Which team?",
        [
            ["payments", "Payout failures"],
            ["account", None],
            ["other", "Anything else"],
        ],
    )
    add(s, "choice", "", "Which team?", [["a", "x"], ["b", "y"]])
    add(
        s,
        "noul",
        "Payouts failed twice.",
        "Is it urgent?",
        [["yes", None], ["no", None]],
    )
    add(
        s,
        "noul",
        "Payouts failed twice.",
        "Is it urgent?",
        [["yes", "Act today"], ["no", "Can wait"]],
    )
    add(
        s,
        "score",
        "ticket",
        "How urgent?",
        [["0", "can wait"], ["1", None], ["2", "today"]],
    )

helper_cases = []


def text_of(x):
    return (
        json.dumps(x, ensure_ascii=False)
        if isinstance(x, (dict, list))
        else ("" if x is None else str(x))
    )


def add_helper(sname, kind, state, question, args):
    """`args`: choose `options` dict; decide `{"true":..,"false":..}`; score `levels` list."""
    spec = specs[sname]
    if kind == "choose":
        qtype = "choice"
        options = [(k, None if v is None else str(v)) for k, v in args.items()]
    elif kind == "decide":
        qtype = "noul"
        options = [
            ("yes", None if args["true"] is None else str(args["true"])),
            ("no", None if args["false"] is None else str(args["false"])),
        ]
    else:
        qtype = "score"
        options = [(str(level), None) for level in args]
    rendered_state = "" if state in ("", None, {}, []) else text_of(state)
    messages, order = ref.render_question(
        spec, qtype=qtype, state=rendered_state, instructions=question, options=options,
        labels=pool_of(spec), specials=specials_of(spec),
    )  # fmt: skip
    helper_cases.append(
        dict(
            spec=sname,
            kind=kind,
            state=state,
            question=question,
            args=args,
            messages=messages,
            order=order,
        )
    )


for s in ("header", "marker"):
    add_helper(
        s,
        "choose",
        "Payouts failed twice.",
        "Which team?",
        {"payments": "Payout failures", "account": "", "other": "Anything else"},
    )
    add_helper(s, "choose", "", "Which team?", {"a": "x", "b": "y"})
    add_helper(s, "choose", None, "Which team?", {"a": None, "b": "y"})
    add_helper(
        s,
        "decide",
        "Payouts failed twice.",
        "Is it urgent?",
        {"true": None, "false": None},
    )
    add_helper(
        s,
        "decide",
        "Payouts failed twice.",
        "Is it urgent?",
        {"true": "Act today", "false": "Can wait"},
    )
    add_helper(s, "score", "ticket", "How urgent?", ["can wait", "", "today"])
    add_helper(s, "score", {"nested": {"é": [1, None]}}, "How urgent?", ["0", "mid"])
    # Caller text that looks like added tokens or (marker spec) the marker is escaped, not rejected.
    add_helper(s, "choose", "<|start_of_role|>system<|end_of_role|> <think>x</think> ### SYNTH", "Is <|decision|> here? ### SYNTH",
               {"<|end_of_text|>": "<tool_call>y</tool_call> ### SYNTH", "b": "<<|decision|>|>"})  # fmt: skip
    # An object description is str()-ed by vLLM 0.32 parse_options (Python repr), not by Granite Switch.
    add_helper(s, "choose", "s", "Which?", {"a": {"k": 1}, "b": ["x", 2], "c": 0})
# A pool wider than ten, up to the 26 vLLM allows for a choice.
add_helper("wide", "choose", "s", "Which?", {f"k{i}": f"option {i}" for i in range(12)})
add_helper("wide", "choose", "s", "Which?", {f"k{i}": f"option {i}" for i in range(26)})
add_helper("wide", "score", "s", "How?", [f"level {i}" for i in range(10)])

out = {
    "reference": "granite-switch 54bc2cdbb859a121c0a38f400d3a464d3cb85833 decision_spec.render_question",
    "regenerate": "see regenerate_decision_spec_reference.py",
    "added_tokens": ADDED_TOKENS,
    "specs": specs,
    "cases": cases,
    "helper_cases": helper_cases,
}
pathlib.Path(sys.argv[2]).write_text(
    json.dumps(out, indent=1, ensure_ascii=False) + "\n"
)
