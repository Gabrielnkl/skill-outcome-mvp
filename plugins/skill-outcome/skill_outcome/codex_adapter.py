"""Extract turn evidence from Codex rollout transcripts.

Shapes were verified against codex-cli 0.179.0 (see docs/codex-hook-findings.md):

- Skills named with ``$skill`` are injected as a user message containing a
  ``<skill><name>...</name><path>...</path>...</skill>`` block.
- Plain-text skill requests make the model read ``SKILL.md`` via a successful
  shell command instead, so both signals are collected.
- Command failures, MCP failures, and successful file changes are structured
  ``event_msg.item_completed`` items.
- Failed ``apply_patch`` calls have no structured item; they only appear as a
  code-mode ``custom_tool_call`` / ``custom_tool_call_output`` pair.
"""

from __future__ import annotations

import json
import os
import re
import shlex
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import unquote, urlparse

from .models import FileMutation, Provenance, Skill, SuccessfulAction, ToolError
from .skills import load_skill, parse_skill_markdown
from .trust import load_trust_config, load_trust_roots, provenance_for_path

_SKILL_BLOCK_RE = re.compile(r"<skill>(.*?)</skill>", re.DOTALL)
_SKILL_NAME_RE = re.compile(r"<name>\s*(.*?)\s*</name>", re.DOTALL)
_SKILL_PATH_RE = re.compile(r"<path>\s*(.*?)\s*</path>", re.DOTALL)
_SKILL_PATH_TOKEN_RE = re.compile(
    r"""(?:'([^']*?SKILL\.md)'|"([^"]*?SKILL\.md)"|([^\s'"`;|&<>()]*?SKILL\.md))"""
)
_PATCH_FILE_RE = re.compile(
    r"\*\*\* (?:Update|Add|Delete) File:\s*(.+?)(?:\\n|\"|\n|$)"
)
_READ_COMMANDS = {
    "cat",
    "head",
    "tail",
    "sed",
    "less",
    "more",
    "bat",
    "nl",
    "awk",
    "grep",
    "rg",
    "python",
    "python3",
    "open",
}
_FINAL_FAILURE_MARKERS = (
    "Script failed",
    "Script error:",
    "apply_patch verification failed",
)
_MAX_MESSAGE = 500


@dataclass(frozen=True)
class UsedSkill:
    name: str
    path: str
    source: str  # "injected" | "read"


@dataclass(frozen=True)
class CodexTurn:
    turn_id: str
    session_id: str
    transcript_path: str
    cwd: str
    used_skills: tuple[UsedSkill, ...] = ()
    prompt: str = ""
    final_answer: str = ""
    tool_errors: tuple[ToolError, ...] = ()
    failed_mutations: tuple[FileMutation, ...] = ()
    successful_actions: tuple[SuccessfulAction, ...] = ()
    transcript_error: str | None = None

    @property
    def used_skill_names(self) -> tuple[str, ...]:
        return tuple(sorted({skill.name for skill in self.used_skills}))


def _content_text(pl: dict[str, Any]) -> str:
    content = pl.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict):
            text = block.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "\n".join(parts)


def _output_text(pl: dict[str, Any]) -> str:
    output = pl.get("output")
    if isinstance(output, str):
        return output
    if not isinstance(output, list):
        return ""
    parts: list[str] = []
    for block in output:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            text = block.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "\n".join(parts)


def _load_transcript(transcript_path: str) -> tuple[list[dict[str, Any]], str | None]:
    entries: list[dict[str, Any]] = []
    if not transcript_path:
        return entries, "transcript path is empty"
    try:
        with open(transcript_path, encoding="utf-8") as handle:
            for raw in handle:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    item = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    entries.append(item)
    except (OSError, UnicodeError) as exc:
        return [], f"could not read transcript: {exc}"
    return entries, None


def _default_turn_id(entries: Iterable[dict[str, Any]]) -> str:
    target = ""
    for entry in entries:
        pl = entry.get("payload")
        if not isinstance(pl, dict):
            continue
        if (
            entry.get("type") == "event_msg"
            and pl.get("type") == "task_started"
            and isinstance(pl.get("turn_id"), str)
        ):
            target = pl["turn_id"]
        elif not target and isinstance(pl.get("turn_id"), str):
            target = pl["turn_id"]
    return target


def _iter_turn_entries(entries: Iterable[dict[str, Any]], turn_id: str):
    current = ""
    for entry in entries:
        pl = entry.get("payload")
        if not isinstance(pl, dict):
            continue
        explicit = pl.get("turn_id") if isinstance(pl.get("turn_id"), str) else None
        if explicit is None:
            meta = pl.get("internal_chat_message_metadata_passthrough")
            if isinstance(meta, dict) and isinstance(meta.get("turn_id"), str):
                explicit = meta["turn_id"]
        if (
            entry.get("type") == "event_msg"
            and pl.get("type") == "task_started"
            and isinstance(pl.get("turn_id"), str)
        ):
            current = pl["turn_id"]
        line_turn = explicit if explicit is not None else current
        if line_turn == turn_id:
            yield entry, pl


def _extract_injected_skills(text: str) -> list[UsedSkill]:
    skills: list[UsedSkill] = []
    for block in _SKILL_BLOCK_RE.findall(text):
        name_match = _SKILL_NAME_RE.search(block)
        if name_match is None:
            continue
        name = name_match.group(1).strip()
        path_match = _SKILL_PATH_RE.search(block)
        path = path_match.group(1).strip() if path_match else ""
        if name:
            skills.append(UsedSkill(name=name, path=path, source="injected"))
    return skills


def _is_selected_skill_instructions(message: dict[str, Any]) -> bool:
    """Only Codex-tagged skill injection messages may establish skill use.

    A user can type text that looks like a ``<skill>`` block. The passthrough
    metadata is supplied by Codex and distinguishes selected skill content
    from ordinary user text in the rollout.
    """
    metadata = message.get("internal_chat_message_metadata_passthrough")
    if not isinstance(metadata, dict):
        return False
    kinds = metadata.get("content_item_kinds")
    return isinstance(kinds, list) and "skills.selected_skill_instructions" in kinds


def _command_script(item: dict[str, Any]) -> str:
    command = item.get("command")
    if isinstance(command, str):
        return command
    if isinstance(command, list):
        parts = [str(part) for part in command]
        for idx, part in enumerate(parts):
            if part in ("-lc", "-c") and idx + 1 < len(parts):
                return parts[idx + 1]
        return " ".join(parts)
    return ""


def _command_cwd(item: dict[str, Any], fallback: str) -> str:
    raw = item.get("cwd")
    if not isinstance(raw, str) or not raw:
        return fallback
    if raw.startswith("file://"):
        parsed = urlparse(raw)
        return unquote(parsed.path) or fallback
    return raw


def _looks_like_read_command(script: str) -> bool:
    try:
        tokens = shlex.split(script)
    except ValueError:
        tokens = script.split()
    for token in tokens:
        if os.path.basename(token) in _READ_COMMANDS:
            return True
    return False


def _skill_name_from_path(path: str) -> str:
    file_path = Path(path)
    skill_dir = file_path.parent
    try:
        if file_path.is_file():
            parsed = parse_skill_markdown(
                file_path.read_text(encoding="utf-8"), path=str(skill_dir)
            )
            if parsed.name and parsed.name != "unnamed":
                parts = file_path.parts
                if "plugins" in parts and "cache" in parts:
                    cache_idx = parts.index("cache")
                    if cache_idx + 1 < len(parts):
                        return f"{parts[cache_idx + 1]}:{parsed.name}"
                return parsed.name
    except Exception:
        pass
    parts = file_path.parts
    if "plugins" in parts and "cache" in parts:
        cache_idx = parts.index("cache")
        if cache_idx + 1 < len(parts) and "skills" in parts[cache_idx:]:
            skills_rel = parts.index("skills", cache_idx)
            if skills_rel + 1 < len(parts):
                return f"{parts[cache_idx + 1]}:{parts[skills_rel + 1]}"
    return skill_dir.name


def _extract_read_skills(item: dict[str, Any], cwd: str) -> list[UsedSkill]:
    if item.get("status") != "completed" or item.get("exit_code") != 0:
        return []
    script = _command_script(item)
    if not script or not _looks_like_read_command(script):
        return []
    command_cwd = _command_cwd(item, cwd)
    skills: list[UsedSkill] = []
    seen: set[str] = set()
    for match in _SKILL_PATH_TOKEN_RE.finditer(script):
        token = next((group for group in match.groups() if group), "")
        token = token.strip()
        if not token:
            continue
        if not os.path.isabs(token):
            token = os.path.join(command_cwd, token)
        token = os.path.normpath(token)
        # Listing/search commands can contain SKILL.md as a glob (for example
        # ``rg --files -g SKILL.md``). Only count a skill when that exact file
        # exists and was therefore a plausible successful read target.
        if not Path(token).is_file():
            continue
        name = _skill_name_from_path(token)
        if not name or name in seen:
            continue
        seen.add(name)
        skills.append(UsedSkill(name=name, path=token, source="read"))
    return skills


def _command_error_message(item: dict[str, Any]) -> str:
    script = _command_script(item)
    output = str(item.get("aggregated_output") or "").strip()
    exit_code = item.get("exit_code")
    parts = [f"exit_code={exit_code}"]
    if script:
        parts.append(f"cmd={script}")
    if output:
        parts.append(output)
    message = "; ".join(parts)
    return message[:_MAX_MESSAGE]


def _mcp_error_message(item: dict[str, Any]) -> str:
    result = item.get("result")
    if isinstance(result, dict):
        content = result.get("content")
        if isinstance(content, list):
            texts = [
                str(block.get("text"))
                for block in content
                if isinstance(block, dict) and block.get("text")
            ]
            if texts:
                return " ".join(texts)[:_MAX_MESSAGE]
    error = item.get("error")
    if error:
        return str(error)[:_MAX_MESSAGE]
    return str(item.get("status") or "MCP tool failed")[:_MAX_MESSAGE]


def _mcp_success_message(item: dict[str, Any]) -> str:
    result = item.get("result")
    if isinstance(result, dict):
        content = result.get("content")
        if isinstance(content, list):
            texts = [
                str(block.get("text"))
                for block in content
                if isinstance(block, dict) and block.get("text")
            ]
            if texts:
                return " ".join(texts)[:_MAX_MESSAGE]
    return "completed successfully"


def _patch_target_paths(call_input: str, cwd: str) -> list[str]:
    paths: list[str] = []
    for match in _PATCH_FILE_RE.finditer(call_input):
        raw = match.group(1).strip()
        if not raw:
            continue
        if not os.path.isabs(raw) and cwd:
            raw = os.path.join(cwd, raw)
        paths.append(os.path.normpath(raw))
    return paths


def _patch_error_message(output: str) -> str:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in lines:
        lowered = line.lower()
        if "apply_patch" in lowered and ("failed" in lowered or "error" in lowered):
            return line[:_MAX_MESSAGE]
    for line in lines:
        if line.startswith("Script error:") or line.startswith("Script failed"):
            return line[:_MAX_MESSAGE]
    fallback = " ".join(lines)[:_MAX_MESSAGE]
    return fallback or "apply_patch failed"


def extract_turn(
    transcript_path: str,
    *,
    turn_id: str | None = None,
    session_id: str = "",
    cwd: str = "",
    last_assistant_message: str = "",
) -> CodexTurn:
    """Parse one turn's prompt, skills, final answer, errors, and mutations."""
    entries, transcript_error = _load_transcript(transcript_path)
    target_turn = turn_id or _default_turn_id(entries)
    effective_session = session_id
    effective_cwd = cwd
    for entry in entries[:2]:
        if entry.get("type") == "session_meta" and isinstance(entry.get("payload"), dict):
            meta = entry["payload"]
            if not effective_session and isinstance(meta.get("session_id"), str):
                effective_session = meta["session_id"]
            if not effective_cwd and isinstance(meta.get("cwd"), str):
                effective_cwd = meta["cwd"]

    injected: list[UsedSkill] = []
    read: list[UsedSkill] = []
    prompt = ""
    fallback_prompt = ""
    final_answer = ""
    last_agent_text = ""
    task_complete_message = ""
    tool_errors: list[ToolError] = []
    failed_mutations: list[FileMutation] = []
    successful_actions: list[SuccessfulAction] = []
    successful_action_keys: set[tuple[str, str]] = set()
    mutation_keys: set[tuple[str, str]] = set()
    pending_patch_calls: dict[str, str] = {}

    def add_mutation(path: str, error: str) -> None:
        key = (path, error)
        if key in mutation_keys:
            return
        mutation_keys.add(key)
        failed_mutations.append(FileMutation(path=path, error=error))

    def add_successful_action(tool: str, summary: str) -> None:
        summary = " ".join(summary.split())[:300]
        key = (tool, summary)
        if not summary or key in successful_action_keys or len(successful_actions) >= 40:
            return
        successful_action_keys.add(key)
        successful_actions.append(SuccessfulAction(tool=tool, summary=summary))

    for entry, pl in _iter_turn_entries(entries, target_turn):
        entry_type = entry.get("type")
        if entry_type == "response_item":
            kind = pl.get("type")
            if kind == "message":
                role = pl.get("role")
                text = _content_text(pl)
                if role == "user":
                    if _is_selected_skill_instructions(pl) and "<skill>" in text:
                        injected.extend(_extract_injected_skills(text))
                    elif (
                        text
                        and "<environment_context>" not in text
                        and "<skills_instructions>" not in text
                    ):
                        fallback_prompt = text
                elif role == "assistant" and text:
                    last_agent_text = text
            elif kind == "custom_tool_call":
                call_id = pl.get("call_id")
                call_input = pl.get("input")
                if (
                    isinstance(call_id, str)
                    and isinstance(call_input, str)
                    and pl.get("name") == "exec"
                    and "tools.apply_patch" in call_input
                ):
                    pending_patch_calls[call_id] = call_input
            elif kind == "custom_tool_call_output":
                call_id = pl.get("call_id")
                if isinstance(call_id, str) and call_id in pending_patch_calls:
                    output = _output_text(pl)
                    if any(marker in output for marker in _FINAL_FAILURE_MARKERS):
                        error = _patch_error_message(output)
                        paths = _patch_target_paths(pending_patch_calls[call_id], effective_cwd)
                        for path in paths or ["<unknown>"]:
                            add_mutation(path, error)
        elif entry_type == "event_msg":
            kind = pl.get("type")
            if kind == "item_completed":
                item = pl.get("item")
                if not isinstance(item, dict):
                    continue
                item_type = item.get("type")
                if item_type == "UserMessage":
                    text = _content_text(item)
                    if text:
                        prompt = text
                elif item_type == "AgentMessage":
                    text = _content_text(item)
                    if text:
                        last_agent_text = text
                        if item.get("phase") == "final_answer":
                            final_answer = text
                elif item_type == "CommandExecution":
                    read.extend(_extract_read_skills(item, effective_cwd))
                    exit_code = item.get("exit_code")
                    failed = item.get("status") == "failed" or (
                        isinstance(exit_code, int) and exit_code != 0
                    )
                    if failed:
                        tool_errors.append(
                            ToolError("shell", _command_error_message(item))
                        )
                    elif item.get("status") == "completed" and exit_code == 0:
                        script = _command_script(item).strip()
                        summary = "successful command"
                        if script:
                            summary += f": {script[:240]}"
                        add_successful_action("shell", summary)
                elif item_type == "McpToolCall":
                    result = item.get("result")
                    failed = (
                        item.get("status") == "failed"
                        or item.get("error") is not None
                        or (isinstance(result, dict) and result.get("isError") is True)
                    )
                    if failed:
                        server = item.get("server") or "mcp"
                        tool = item.get("tool") or "unknown"
                        tool_errors.append(
                            ToolError(
                                f"mcp__{server}__{tool}", _mcp_error_message(item)
                            )
                        )
                    elif item.get("status") == "completed" or (
                        isinstance(result, dict) and result.get("isError") is False
                    ):
                        server = item.get("server") or "mcp"
                        tool = item.get("tool") or "unknown"
                        tool_name = f"mcp__{server}__{tool}"
                        add_successful_action(
                            tool_name,
                            f"{tool_name} completed successfully: "
                            f"{_mcp_success_message(item)}",
                        )
                elif item_type == "FileChange":
                    status = item.get("status")
                    if status in ("failed", "error"):
                        detail = (
                            str(item.get("stderr") or "").strip()
                            or str(item.get("stdout") or "").strip()
                            or f"file change {status}"
                        )[:_MAX_MESSAGE]
                        changes = item.get("changes")
                        if isinstance(changes, dict) and changes:
                            for path in changes:
                                add_mutation(str(path), detail)
                        else:
                            add_mutation("<unknown>", detail)
                    elif status == "completed":
                        changes = item.get("changes")
                        if isinstance(changes, dict):
                            for path, change in changes.items():
                                operation = (
                                    str(change.get("type") or "changed")
                                    if isinstance(change, dict)
                                    else "changed"
                                )
                                add_successful_action(
                                    "file_change", f"{operation} {path}"
                                )
            elif kind == "task_complete":
                msg = pl.get("last_agent_message")
                if isinstance(msg, str) and msg:
                    task_complete_message = msg

    used_by_name: dict[str, UsedSkill] = {}
    for skill in [*injected, *read]:
        used_by_name.setdefault(skill.name, skill)

    return CodexTurn(
        turn_id=target_turn,
        session_id=effective_session,
        transcript_path=transcript_path,
        cwd=effective_cwd,
        used_skills=tuple(used_by_name.values()),
        prompt=prompt or fallback_prompt,
        final_answer=final_answer or last_agent_text or task_complete_message or last_assistant_message,
        tool_errors=tuple(tool_errors),
        failed_mutations=tuple(failed_mutations),
        successful_actions=tuple(successful_actions),
        transcript_error=transcript_error,
    )


def load_skills_for_turn(turn: CodexTurn, cwd: str | None = None) -> dict[str, Skill]:
    """Build the skill catalog needed by finalize_turn for this turn's skills.

    Provenance comes from trusted path/config resolution, never from SKILL.md
    metadata.
    """
    trust = load_trust_config()
    trust_roots = load_trust_roots()
    skills: dict[str, Skill] = {}
    for used in turn.used_skills:
        path = used.path
        skill_dir = Path(path).parent if path.endswith("SKILL.md") else Path(path)
        provenance = provenance_for_path(
            used.name,
            skill_dir,
            workspace_root=cwd,
            trust=trust,
            roots=trust_roots,
        )
        skill: Skill | None = None
        try:
            if (skill_dir / "SKILL.md").is_file():
                skill = load_skill(skill_dir, provenance=provenance)
        except Exception:
            skill = None
        if skill is None:
            skill = Skill(
                name=used.name,
                path=str(skill_dir) if path else (cwd or ""),
                provenance=provenance,
            )
        skills[used.name] = replace(skill, name=used.name)
    return skills


def discover_workspace_skills(
    cwd: str | Path, *, include_global: bool = False
) -> dict[str, Skill]:
    """Discover skills in the roots Codex reads.

    Project roots (``skills/``, ``.codex/skills/``, ``.agents/skills/``) come
    first. With ``include_global=True``, global roots and plugin cache skills
    (namespaced ``plugin:skill``) are added too, matching how the hook resolves
    skills from transcript paths. Provenance is resolved from trusted roots and
    the user-managed trust file.
    """
    root = Path(cwd)
    trust = load_trust_config()
    trust_roots = load_trust_roots()
    workspace_roots = [
        (root / "skills", root),
        (root / ".codex" / "skills", root),
        (root / ".agents" / "skills", root),
    ]
    global_roots = []
    if include_global:
        home = Path.home()
        global_roots.extend(
            [
                (home / ".codex" / "skills", None),
                (home / ".agents" / "skills", None),
            ]
        )
    found: dict[str, Skill] = {}
    for skills_dir, workspace_root in [*workspace_roots, *global_roots]:
        if not skills_dir.is_dir():
            continue
        for child in sorted(skills_dir.iterdir()):
            if not child.is_dir() or not (child / "SKILL.md").is_file():
                continue
            try:
                skill = load_skill(
                    child,
                    workspace_root=workspace_root,
                    trust=trust,
                    trust_roots=trust_roots,
                )
            except Exception:
                continue
            found.setdefault(skill.name, skill)
    if include_global:
        cache = Path.home() / ".codex" / "plugins" / "cache"
        if cache.is_dir():
            for plugin_entry in sorted(cache.iterdir()):
                if not plugin_entry.is_dir():
                    continue
                for skills_dir in sorted(plugin_entry.glob("*/*/skills")):
                    if not skills_dir.is_dir():
                        continue
                    for child in sorted(skills_dir.iterdir()):
                        if not child.is_dir() or not (child / "SKILL.md").is_file():
                            continue
                        try:
                            skill = load_skill(child, provenance=Provenance.UNMANAGED)
                        except Exception:
                            continue
                        namespaced = f"{plugin_entry.name}:{skill.name}"
                        provenance = provenance_for_path(
                            namespaced,
                            child,
                            workspace_root=None,
                            trust=trust,
                            roots=trust_roots,
                        )
                        found.setdefault(
                            namespaced,
                            replace(skill, name=namespaced, provenance=provenance),
                        )
    return found
