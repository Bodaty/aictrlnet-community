"""A process that never runs the app's startup still finds the AI adapters.

A workflow run started outside the app process (a script driving the scheduler or node executor
through `docker exec`) never ran the app's startup adapter registration, so an AI step failed
partway through its run with "No AI adapters available" (Beast, run 01e6d41b, 4 Dec 2026). The
registry now loads the edition's adapter classes on its first read (adapters.registry
.ensure_adapter_classes). This starts a fresh interpreter, with no app, and reads the registry the
way the AI step does.
"""
import os
import subprocess
import sys
from pathlib import Path

FRESH_PROCESS = """
from adapters.registry import adapter_registry
assert not adapter_registry._adapter_classes, "a fresh process starts with an empty registry"
classes = adapter_registry.get_available_adapter_classes()   # what the AI step's auto-select reads
assert adapter_registry.get_adapter_class("ollama") is not None, sorted(classes)
assert "llm-service" in classes, sorted(classes)
print("ADAPTERS", len(classes))
"""


def test_a_fresh_process_finds_the_adapters_on_its_first_read():
    result = subprocess.run([sys.executable, "-c", FRESH_PROCESS], capture_output=True, text=True,
                            timeout=120, env=dict(os.environ))
    assert result.returncode == 0, result.stderr[-1500:]
    count = int(result.stdout.split("ADAPTERS", 1)[1].split()[0])
    assert count >= 10, result.stdout


def test_the_ai_step_reads_the_registry_through_its_accessor():
    import nodes.implementations.ai_process_node as node
    source = Path(node.__file__).read_text()
    assert "adapter_registry._adapter_classes" not in source  # a direct read skips the first-read load
