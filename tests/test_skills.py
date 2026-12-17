"""Skills: native discovery + payload, forced injection via `prompt(skill=...)`.

The discovery tests are pure Python (no sidecar). The end-to-end test runs
the real sidecar against a local fake OpenAI chat-completions SSE endpoint:
turn 1 must carry the <available_skills> system block and the read_skill
tool; the model calls read_skill; turn 2 answers from the tool result.
"""

import json
import os
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from pi2py import Agent, Skill, default_skill_dirs, load_skill, load_skills

NODE = shutil.which("node") or os.environ.get("PI2PY_NODE")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js not available")


def _skill_md(
    path: Path, name: str, description: str, body: str = "Skill body.", **extra: str
) -> Path:
    front = f"name: {name}\ndescription: {description}\n"
    front += "".join(f"{k}: {v}\n" for k, v in extra.items())
    path.write_text(f"---\n{front}---\n\n{body}", encoding="utf-8")
    return path


# --- load_skill: body extraction (forced-injection path) --------------------


def test_load_skill_strips_frontmatter(tmp_path: Path) -> None:
    skill = tmp_path / "SKILL.md"
    skill.write_text(
        "---\nname: humanizer\ndescription: Remove AI-sounding writing.\n---\n\nRewrite the text naturally.\n",
        encoding="utf-8",
    )
    assert load_skill(skill) == "Rewrite the text naturally.\n"


def test_load_skill_accepts_skill_directory(tmp_path: Path) -> None:
    (tmp_path / "SKILL.md").write_text("Body.", encoding="utf-8")
    assert load_skill(tmp_path) == "Body."


def test_load_skill_plain_markdown_passthrough(tmp_path: Path) -> None:
    skill = tmp_path / "notes.md"
    skill.write_text("# Notes\n\nBody.\n", encoding="utf-8")
    assert load_skill(skill) == "# Notes\n\nBody.\n"


def test_load_skill_keeps_body_horizontal_rules(tmp_path: Path) -> None:
    # First \n--- closes the frontmatter; later rules are body.
    skill = tmp_path / "SKILL.md"
    skill.write_text("---\nname: s\n---\n\nIntro.\n\n---\n\nOutro.", encoding="utf-8")
    assert load_skill(skill) == "Intro.\n\n---\n\nOutro."


def test_load_skill_missing_path_is_a_clean_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no-such-skill"):
        load_skill(tmp_path / "no-such-skill")


# --- load_skills: discovery (pi's rules) ------------------------------------


def test_skill_root_is_not_recursed_into(tmp_path: Path) -> None:
    root = tmp_path / "my-skill"
    root.mkdir()
    _skill_md(root / "SKILL.md", "my-skill", "Do things.")
    (root / "reference.md").write_text("# internal notes", encoding="utf-8")
    assert load_skills([root]) == [
        Skill("my-skill", "Do things.", root / "SKILL.md", root),
    ]


def test_loose_md_children_and_nested_skill_roots(tmp_path: Path) -> None:
    scan = tmp_path / "scan"
    scan.mkdir()
    _skill_md(scan / "alpha.md", "alpha", "Alpha things.")
    nested = scan / "nested"
    nested.mkdir()
    _skill_md(nested / "SKILL.md", "nested", "Nested things.")
    found = load_skills([scan])
    assert found == [
        Skill("alpha", "Alpha things.", scan / "alpha.md", scan),
        Skill("nested", "Nested things.", nested / "SKILL.md", nested),
    ]


def test_name_falls_back_to_parent_directory(tmp_path: Path) -> None:
    scan = tmp_path / "scan"
    scan.mkdir()
    md = scan / "helper.md"
    md.write_text("---\ndescription: Helps with things.\n---\n\nBody.", encoding="utf-8")
    assert load_skills([scan]) == [Skill("scan", "Helps with things.", md, scan)]


def test_missing_description_is_skipped(tmp_path: Path) -> None:
    scan = tmp_path / "scan"
    scan.mkdir()
    (scan / "nodesc.md").write_text("---\nname: x\n---\n\nBody.", encoding="utf-8")
    root = tmp_path / "root-skill"
    root.mkdir()
    (root / "SKILL.md").write_text("---\nname: y\n---\n\nBody.", encoding="utf-8")
    assert load_skills([scan, root]) == []


def test_disable_model_invocation_reaches_the_payload(tmp_path: Path) -> None:
    root = tmp_path / "explicit-only"
    root.mkdir()
    _skill_md(
        root / "SKILL.md",
        "explicit-only",
        "Never auto-invoked.",
        **{"disable-model-invocation": "true"},
    )
    (skill,) = load_skills([root])
    assert skill.payload()["disableModelInvocation"] is True


def test_frontmatter_values_are_unquoted(tmp_path: Path) -> None:
    root = tmp_path / "quoted"
    root.mkdir()
    md = root / "SKILL.md"
    md.write_text(
        "---\nname: \"quoted\"\ndescription: 'Single-quoted description.'\n---\n\nBody.",
        encoding="utf-8",
    )
    (skill,) = load_skills([root])
    assert skill.name == "quoted"
    assert skill.description == "Single-quoted description."


def test_crlf_frontmatter_is_supported(tmp_path: Path) -> None:
    root = tmp_path / "crlf-skill"
    root.mkdir()
    md = root / "SKILL.md"
    md.write_text(
        "---\r\nname: crlf-skill\r\ndescription: A CRLF skill.\r\n---\r\n\r\nBody.",
        encoding="utf-8",
    )
    assert load_skills([root]) == [
        Skill("crlf-skill", "A CRLF skill.", root / "SKILL.md", root),
    ]
    assert load_skill(root) == "Body."


def test_unreadable_skill_directory_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    scan = tmp_path / "scan"
    scan.mkdir()

    def denied(self: Path) -> object:
        raise OSError("permission denied")

    monkeypatch.setattr(Path, "iterdir", denied)
    with caplog.at_level("WARNING"):
        assert load_skills([scan]) == []
    assert "cannot read skill directory" in caplog.text


def test_name_collision_keeps_first_discovered(tmp_path: Path) -> None:
    first = tmp_path / "a"
    first.mkdir()
    _skill_md(first / "SKILL.md", "dup", "First.")
    second = tmp_path / "b"
    second.mkdir()
    _skill_md(second / "SKILL.md", "dup", "Second.")
    found = load_skills([first, second])
    assert [s.description for s in found] == ["First."]


def test_duplicate_path_is_deduplicated(tmp_path: Path) -> None:
    root = tmp_path / "skill"
    root.mkdir()
    _skill_md(root / "SKILL.md", "skill", "Once.")
    assert load_skills([root, root / "SKILL.md", str(root)]) == [
        Skill("skill", "Once.", root / "SKILL.md", root),
    ]


def test_missing_or_unsuitable_paths_are_skipped(tmp_path: Path) -> None:
    not_md = tmp_path / "notes.txt"
    not_md.write_text("no frontmatter here", encoding="utf-8")
    assert load_skills([tmp_path / "no-such-dir", not_md]) == []


# --- default_skill_dirs -----------------------------------------------------


def test_default_skill_dirs_user_and_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    (home / ".pi" / "agent" / "skills").mkdir(parents=True)
    project = tmp_path / "project"
    (project / ".agents" / "skills").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(project)
    assert default_skill_dirs() == [
        home / ".pi" / "agent" / "skills",
        project / ".agents" / "skills",
    ]


def test_agent_include_default_skills_adds_standard_locations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    user_skill = home / ".pi" / "agent" / "skills" / "user-skill"
    user_skill.mkdir(parents=True)
    _skill_md(user_skill / "SKILL.md", "user-skill", "From the home dir.")
    project = tmp_path / "project"
    project.mkdir()
    explicit = project / "explicit"
    explicit.mkdir()
    _skill_md(explicit / "SKILL.md", "explicit-skill", "Explicit wins.")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(project)
    agent = Agent(
        model="m",
        provider={"id": "p", "baseUrl": "https://x.example"},
        skills=[explicit],
        include_default_skills=True,
    )
    assert [s["name"] for s in agent._payload["skills"]] == [
        "explicit-skill",
        "user-skill",
    ]
    assert agent._instructions is None


# --- Agent payload: metadata, not body injection -----------------------------


def test_agent_ships_skill_metadata_not_the_body(tmp_path: Path) -> None:
    root = tmp_path / "my-skill"
    root.mkdir()
    _skill_md(
        root / "SKILL.md",
        "my-skill",
        "Remove AI-sounding writing.",
        body="Rewrite the text naturally.",
    )
    agent = Agent(model="m", provider={"id": "p", "baseUrl": "https://x.example"}, instructions="Base.", skills=[root])
    assert agent._instructions == "Base."
    assert agent._payload["skills"] == [
        {
            "name": "my-skill",
            "description": "Remove AI-sounding writing.",
            "filePath": str(root / "SKILL.md"),
            "baseDir": str(root),
        }
    ]


def test_agent_without_skills_sends_no_skills_field(tmp_path: Path) -> None:
    agent = Agent(model="m", provider={"id": "p", "baseUrl": "https://x.example"})
    assert "skills" not in agent._payload


# --- prompt(skill=...): forced injection for one turn --------------------------------


async def test_skill_argument_injects_for_one_prompt_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "SKILL.md").write_text("---\nname: s\n---\n\nSkill body.", encoding="utf-8")
    agent = Agent(model="m", provider={"id": "p", "baseUrl": "https://x.example"}, instructions="Base.")

    captured: list[dict] = []

    class FakeProcess:
        async def request(
            self,
            command: str,
            payload: dict,
            *,
            timeout: float | None = None,  # noqa: ASYNC109
        ) -> dict:
            captured.append(payload)
            return {"content": "ok"}

    monkeypatch.setattr(agent, "_process", FakeProcess())

    assert (await agent.prompt("the args", skill=tmp_path)).content == "ok"
    assert captured[0]["instructions"] == "Base.\n\nSkill body."
    assert captured[0]["input"] == "the args"

    await agent.prompt("next question")  # a plain prompt is unaffected
    assert captured[1]["instructions"] == "Base."


# --- end-to-end: real sidecar, fake OpenAI endpoint --------------------------


class _FakeOpenAI:
    """Scripted OpenAI-compatible chat-completions SSE endpoint.

    Turn 1 (messages contain no tool result): emit a read_skill tool call
    for the skill file. Turn 2: answer from the (asserted) tool result.
    Every request body is kept for assertions.
    """

    def __init__(self, skill_file: Path) -> None:
        self.skill_file = skill_file
        self.requests: list[dict] = []

    def handler(self) -> type[BaseHTTPRequestHandler]:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                fake.requests.append(body)
                chunks = fake._script(body)
                payload = (
                    b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks)
                    + b"data: [DONE]\n\n"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: object) -> None:
                pass

        return Handler

    def _script(self, body: dict) -> list[dict]:
        if any(m.get("role") == "tool" for m in body.get("messages", [])):
            return [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "skill body loaded"},
                            "finish_reason": None,
                        }
                    ]
                },
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            ]
        args = json.dumps({"path": str(self.skill_file)})
        return [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "read_skill", "arguments": args},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ]
            },
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        ]


@needs_node
async def test_native_skills_end_to_end(tmp_path: Path) -> None:
    skill_dir = tmp_path / "skills"
    skill_dir.mkdir()
    _skill_md(
        skill_dir / "SKILL.md",
        "humanizer",
        "Remove AI-sounding writing.",
        body="Rewrite the text naturally.",
    )

    fake = _FakeOpenAI(skill_dir / "SKILL.md")
    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        provider = {
            "id": "fake",
            "name": "Fake",
            "baseUrl": f"http://127.0.0.1:{server.server_address[1]}",
            "api": "openai-completions",
            "apiKey": "test-key",
            "models": [
                {
                    "id": "fake-model",
                    "name": "Fake Model",
                    "reasoning": False,
                    "input": ["text"],
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                    "contextWindow": 128000,
                    "maxTokens": 4096,
                }
            ],
        }
        agent = Agent(
            model="fake-model",
            provider=provider,
            instructions="Be terse.",
            skills=[skill_dir],
        )
        out = await agent.prompt("polish this text")
        assert out.content == "skill body loaded"
    finally:
        server.shutdown()

    # Turn 1: system prompt carries the available_skills block, and the
    # read_skill tool is declared alongside it.
    first = fake.requests[0]
    system = next(m for m in first["messages"] if m["role"] == "system")
    assert "Be terse." in system["content"]
    assert "<available_skills>" in system["content"]
    assert "humanizer" in system["content"]
    assert str(skill_dir / "SKILL.md") in system["content"]
    assert "Rewrite the text naturally." not in system["content"]  # body stays on disk
    tool_names = {t["function"]["name"] for t in first.get("tools", [])}
    assert "read_skill" in tool_names

    # Turn 2: the read_skill tool result carried the body back to the model.
    second = fake.requests[1]
    tool_messages = [m for m in second["messages"] if m["role"] == "tool"]
    assert "Rewrite the text naturally." in tool_messages[0]["content"]
