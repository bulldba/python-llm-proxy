"""System prompt enrichment: replacements, append, and progress injection."""

from __future__ import annotations

import json
import posixpath
from typing import Any

from ..config import ModelConfig
from ..translate.canonical import (
    Message, Role, TextBlock, ToolResultBlock, ToolUseBlock,
)


def apply_system_mods(system: str, cfg: ModelConfig, msgs: list[Message]) -> str:
    # 1. Text replacements
    for old, repl in cfg.system_replacements.items():
        system = system.replace(old, repl)
    # 2. Static append
    if cfg.system_append:
        if system:
            system += "\n\n"
        system += cfg.system_append.strip()
    # 3. Dynamic progress
    if cfg.inject_progress and msgs:
        prog = _build_progress_summary(msgs)
        if prog:
            system += "\n\n" + prog
    return system


def _build_progress_summary(msgs: list[Message]) -> str:
    ops: list[tuple[str, str, str]] = []  # (name, cmd, result)
    cwd = ""
    pending: list[tuple[int, str, str]] = []  # (msg_idx, name, cmd)

    for i, msg in enumerate(msgs):
        if msg.role == Role.ASSISTANT:
            for blk in msg.blocks:
                if not isinstance(blk, ToolUseBlock):
                    continue
                args = _any_to_dict(blk.input)
                cmd = _extract_cmd_or_path(blk.name, args)
                if blk.name == "Bash":
                    d = _infer_cwd(cwd, cmd)
                    if d:
                        cwd = d
                if posixpath.isabs(cmd) and blk.name in ("Write", "Edit"):
                    cwd = posixpath.dirname(cmd)
                pending.append((i, blk.name, cmd))

        elif msg.role == Role.USER:
            results: list[str] = []
            for blk in msg.blocks:
                if isinstance(blk, ToolResultBlock):
                    t = _extract_block_text(blk.blocks).strip()
                    if t:
                        results.append(t)
            for j, (pidx, pname, pcmd) in enumerate(pending):
                if pidx == i - 1:
                    result = _truncate(results[j], 80) if j < len(results) else ""
                    ops.append((pname, pcmd, result))
            if results and not pending:
                for r in results:
                    if r:
                        ops.append(("outcome", "", _truncate(r, 80)))
            pending = []

    for _, pname, pcmd in pending:
        ops.append((pname, pcmd, ""))

    current_task = _last_user_text(msgs)
    if not ops and not cwd and not current_task:
        return ""

    parts: list[str] = ["---"]
    if cwd:
        parts.append(f"**Current working directory**: `{cwd}`\n")
    if current_task:
        parts.append(f"**Current task**: {_truncate(current_task, 200)}\n")
    if ops:
        max_ops = 30
        parts.append("**Already completed in this session**:")
        start = max(0, len(ops) - max_ops)
        if len(ops) > max_ops:
            parts.append(f"_(last {max_ops} of {len(ops)} operations)_")
        for name, cmd, result in ops[start:]:
            line = f"- [{name}]"
            if cmd:
                line += f" {cmd}"
            if result:
                line += f" → {result}"
            parts.append(line)
    parts.append("---")
    return "\n".join(parts)


def _extract_cmd_or_path(tool_name: str, args: dict[str, Any]) -> str:
    if tool_name == "Bash":
        return _truncate(args.get("command", ""), 120)
    if tool_name in ("Write", "Edit", "Read"):
        return args.get("file_path", "")
    if tool_name == "Glob":
        return args.get("pattern", "")
    return ""


def _infer_cwd(current: str, cmd: str) -> str:
    result = ""
    for part in _split_shell_chain(cmd):
        part = part.strip()
        if not part.startswith("cd "):
            continue
        arg = part[3:].strip().split()[0].strip("\"'") if part[3:].strip() else ""
        if not arg or arg in ("-", ".."):
            continue
        if arg.startswith("/"):
            result = arg
        elif current:
            result = current + "/" + arg
    return result


def _split_shell_chain(cmd: str) -> list[str]:
    for sep in ("&&", "||", ";", "|"):
        cmd = cmd.replace(sep, "\n")
    return cmd.split("\n")


def _last_user_text(msgs: list[Message]) -> str:
    for msg in reversed(msgs):
        if msg.role != Role.USER:
            continue
        for blk in msg.blocks:
            if isinstance(blk, TextBlock) and blk.text.strip():
                if blk.text.startswith("<system-reminder>"):
                    continue
                return blk.text.strip()
    return ""


def _extract_block_text(blocks: list) -> str:
    return "".join(b.text for b in blocks if isinstance(b, TextBlock))


def _truncate(s: str, max_len: int) -> str:
    if len(s) <= max_len:
        return s
    return s[:max_len] + "…"


def _any_to_dict(v: Any) -> dict[str, Any]:
    if isinstance(v, dict):
        return v
    if v is None:
        return {}
    try:
        return json.loads(json.dumps(v))
    except (TypeError, ValueError):
        return {}
