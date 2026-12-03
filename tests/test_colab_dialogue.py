import ast
import json
import os
import re
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest


@pytest.fixture
def dialogue():
    notebook_path = Path(__file__).resolve().parents[1] / "notebooks/colab_bootstrap.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = next(
        "".join(cell["source"]) for cell in notebook["cells"]
        if "def synthesize_dialogue(" in "".join(cell["source"])
    )
    # Load the notebook callbacks without installing packages or launching Gradio.
    tree = ast.parse("\n".join(line for line in source.splitlines() if not line.startswith("!")))
    functions = ast.Module(
        body=[node for node in tree.body if isinstance(node, ast.FunctionDef)],
        type_ignores=[],
    )
    scope = {"re": re, "gr": SimpleNamespace(Error=ValueError, Progress=Mock)}
    exec(compile(functions, str(notebook_path), "exec"), scope)
    return scope


def test_point_tag_on_continuation_keeps_the_previous_voice(dialogue):
    parse = dialogue["parse_dialogue_script"]
    script = "甲：[laughs] 你来了！\n[whisper] 小声一点。\n乙：[sighs] 我知道了。"

    assert parse(script, ["甲", "乙"]) == [
        ("甲", "[laughs] 你来了！\n[whisper] 小声一点。"),
        ("乙", "[sighs] 我知道了。"),
    ]


@pytest.fixture
def synthesize(dialogue):
    run = Mock(return_value=SimpleNamespace(returncode=0))
    dialogue.update(
        load_voices=lambda: {
            "旁白": {"wav": "narrator.wav", "ref_text": "旁白参考"},
            "laughs": {"wav": "second.wav", "ref_text": "第二个角色的参考"},
        },
        subprocess=SimpleNamespace(run=run),
        os=SimpleNamespace(environ={}, path=os.path, makedirs=Mock()),
        time=time,
        tempfile=tempfile,
        np=MagicMock(),
        wavfile=SimpleNamespace(write=Mock()),
        read_wav_f32=lambda _: (44100, [0.1]),
        trim_and_fade=lambda wave, _: wave,
        LLAMA_TTS_BIN="llama-tts",
        BACKBONE_PATH="backbone.gguf",
        MMPROJ_PATH="mmproj.gguf",
    )

    def render(script, chunk_size):
        run.reset_mock()
        dialogue["synthesize_dialogue"](script, chunk_size, 0, 0, False, 1000, 42, 99, False)
        commands = [call.args[0] for call in run.call_args_list]
        return [(cmd[cmd.index("--tts-speaker-file") + 1], cmd[cmd.index("-p") + 1]) for cmd in commands]

    return render


def test_synthesis_passes_intact_tags_with_each_roles_reference(synthesize):
    script = "旁白：\n[laughs] 你来了！\n[thinking... really?] 好久不见。 [sighs]\nlaughs: [whisper] 小声一点"

    assert synthesize(script, 1) == [
        ("narrator.wav", "[laughs] 你来了！"),
        ("narrator.wav", "[thinking... really?] 好久不见。 [sighs]"),
        ("second.wav", "[whisper] 小声一点"),
    ]


def test_chunk_size_counts_unpunctuated_lines_and_keeps_tags_with_speech(synthesize):
    script = "旁白：你来了\n[whisper]\n先把门关上\n别让人听见"

    assert synthesize(script, 1) == [
        ("narrator.wav", "你来了"),
        ("narrator.wav", "[whisper]\n先把门关上"),
        ("narrator.wav", "别让人听见"),
    ]
    assert synthesize(script, 2) == [
        ("narrator.wav", "你来了\n[whisper]\n先把门关上"),
        ("narrator.wav", "别让人听见"),
    ]


def test_chunk_size_groups_adjacent_lines_of_the_same_role_only(synthesize):
    script = "旁白：你来了。 [sighs]\n旁白：门开着。\nlaughs：[whisper] 我看见了。\n旁白：进来吧。"

    assert synthesize(script, 1) == [
        ("narrator.wav", "你来了。 [sighs]"),
        ("narrator.wav", "门开着。"),
        ("second.wav", "[whisper] 我看见了。"),
        ("narrator.wav", "进来吧。"),
    ]
    assert synthesize(script, 2) == [
        ("narrator.wav", "你来了。 [sighs]\n门开着。"),
        ("second.wav", "[whisper] 我看见了。"),
        ("narrator.wav", "进来吧。"),
    ]


def test_insert_role_uses_colon_prefix(dialogue):
    assert dialogue["append_speaker_tag"]("甲：你好。", "laughs") == "甲：你好。\nlaughs： "
