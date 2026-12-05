"""Shared pytest configuration: dependency stubs for fast, hermetic unit tests.

Why this file exists
--------------------
``app.py`` imports heavy third-party packages at module level (Gradio, Whisper,
LangChain/Ollama, Qdrant, PyTorch, pyannote, ...). Importing the real packages
would make unit tests slow, require a GPU or a running Ollama server, and make
the result depend on the machine.

This module therefore replaces those packages with lightweight stubs in
``sys.modules`` *before* any test module is collected. The unit tests then
exercise only the application's own logic, with:

* no GPU, model downloads or Ollama server,
* no network access,
* no real filesystem side effects from third-party libraries.

How it works
------------
``pytest_configure`` runs before collection, so the stubs are in place when
``import app`` is executed by a test module. ``pytest_unconfigure`` restores the
original ``sys.modules`` entries so the stubs cannot leak into other tooling
that shares the interpreter (for example, a plugin or an IDE test runner).

Run the suite with::

    pytest -v

Tests that need the real models should be marked ``@pytest.mark.integration``
and are meant to be run explicitly, e.g. ``pytest -m integration``.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any, Dict, Iterable, List
from unittest.mock import MagicMock

import pytest

# Make the project root importable regardless of the directory pytest starts in.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Names of the models the app's startup health check expects Ollama to report.
FAKE_OLLAMA_MODELS = ("llama3.1:8b-instruct-q8_0", "mxbai-embed-large")

# Gradio components used by the UI builder; each becomes an inert MagicMock.
GRADIO_COMPONENTS = (
    "State", "Row", "Column", "Textbox", "Button", "Slider", "Markdown",
    "Tabs", "TabItem", "Label", "Chatbot", "File", "Accordion", "HTML",
    "Dataframe", "CheckboxGroup",
)

# Sentinel used to remember that a module was not imported before stubbing.
_MISSING = object()

# Original sys.modules entries saved so they can be restored after the run.
_ORIGINAL_MODULES: Dict[str, Any] = {}


# --------------------------------------------------------------------------- #
# Stub helpers
# --------------------------------------------------------------------------- #

def _install_stub(name: str, **attributes: Any) -> types.ModuleType:
    """Register a fake module in ``sys.modules`` and return it.

    The module is marked as a package (empty ``__path__``) so that dotted
    sub-modules such as ``langchain_core.prompts`` import correctly. Any
    previously imported module with the same name is remembered and restored
    in :func:`pytest_unconfigure`.

    Args:
        name: Fully qualified module name, e.g. ``"qdrant_client.models"``.
        **attributes: Attributes to set on the stub (classes, functions, ...).

    Returns:
        The newly created stub module.
    """
    _ORIGINAL_MODULES.setdefault(name, sys.modules.get(name, _MISSING))

    module = types.ModuleType(name)
    module.__path__ = []  # type: ignore[attr-defined]
    for attr, value in attributes.items():
        setattr(module, attr, value)
    sys.modules[name] = module

    # Expose the child on its parent so ``import a.b; a.b`` also works.
    parent_name, _, child_name = name.rpartition(".")
    if parent_name and parent_name in sys.modules:
        setattr(sys.modules[parent_name], child_name, module)
    return module


def _install_mocks(name: str, attribute_names: Iterable[str]) -> types.ModuleType:
    """Stub a module whose only role is to expose names the app imports.

    Every name in ``attribute_names`` becomes a fresh ``MagicMock``, so
    ``from module import Name`` succeeds without the real dependency.
    """
    return _install_stub(name, **{attr: MagicMock() for attr in attribute_names})


def _make_gradio_stub() -> types.ModuleType:
    """Create a Gradio stand-in that supports ``with gr.Blocks(...) as demo:``.

    ``gr.Blocks`` returns a context manager so the UI-building code can run
    during import or tests without launching a server. All other components
    are plain mocks.
    """
    context = MagicMock()
    context.__enter__ = MagicMock(return_value=MagicMock())
    context.__exit__ = MagicMock(return_value=False)

    attributes: Dict[str, Any] = {"Blocks": MagicMock(return_value=context)}
    attributes.update({name: MagicMock() for name in GRADIO_COMPONENTS})
    return _install_stub("gradio", **attributes)


def _make_requests_stub() -> types.ModuleType:
    """Create a ``requests`` stand-in whose Ollama health check always passes.

    ``requests.get`` returns a response listing the models the app requires, so
    startup checks such as ``ensure_ollama_ready`` succeed offline.
    """
    response = MagicMock()
    response.raise_for_status = MagicMock()
    response.json.return_value = {"models": [{"name": n} for n in FAKE_OLLAMA_MODELS]}
    return _install_stub("requests", get=MagicMock(return_value=response))


def _make_tiktoken_stub() -> types.ModuleType:
    """Create a ``tiktoken`` stand-in with a deterministic tokenizer.

    The fake encoder splits on whitespace, so "token count" equals word count.
    That is predictable and fast, and good enough for budget and chunking
    logic; it is not a model-accurate token count.
    """
    encoder = MagicMock()
    encoder.encode.side_effect = lambda text: text.split()
    return _install_stub("tiktoken", get_encoding=MagicMock(return_value=encoder))


def _make_torch_stub() -> types.ModuleType:
    """Create a ``torch`` stand-in that reports no CUDA device."""
    cuda = MagicMock()
    cuda.is_available = MagicMock(return_value=False)
    return _install_stub("torch", device=MagicMock(), cuda=cuda)


# --------------------------------------------------------------------------- #
# pytest hooks
# --------------------------------------------------------------------------- #

def pytest_configure(config: pytest.Config) -> None:
    """Register markers and install all dependency stubs before collection.

    Stubs must exist before any test module executes ``import app``; otherwise
    the real, heavy packages would be imported.
    """
    config.addinivalue_line(
        "markers", "integration: requires real Ollama/Whisper models (run explicitly)"
    )

    _make_gradio_stub()
    _install_mocks("faster_whisper", ["WhisperModel"])

    # LangChain 0.3.x package family.
    _install_mocks("langchain_ollama", ["ChatOllama", "OllamaEmbeddings"])
    _install_stub("langchain_core")
    _install_mocks("langchain_core.prompts", ["PromptTemplate"])
    _install_mocks("langchain_core.runnables", ["RunnableSequence"])
    _install_mocks("langchain_core.messages", ["AIMessage"])
    _install_mocks("langchain_text_splitters", ["RecursiveCharacterTextSplitter"])
    _install_stub("langchain_community")
    _install_mocks("langchain_community.vectorstores", ["FAISS"])

    # Vector store and sparse retrieval.
    _install_mocks("langchain_qdrant", ["Qdrant", "QdrantVectorStore"])
    _install_mocks("qdrant_client", ["QdrantClient"])
    _install_mocks("qdrant_client.models", ["VectorParams", "Distance"])
    _install_mocks("rank_bm25", ["BM25Okapi"])

    # Acoustic diarization and tensor library.
    _install_stub("pyannote")
    _install_mocks("pyannote.audio", ["Pipeline"])
    _make_torch_stub()

    # Environment loading, HTTP and tokenization.
    _install_mocks("dotenv", ["load_dotenv"])
    _make_requests_stub()
    _make_tiktoken_stub()


def pytest_unconfigure(config: pytest.Config) -> None:
    """Restore ``sys.modules`` so stubs do not outlive the test session."""
    for name, original in _ORIGINAL_MODULES.items():
        if original is _MISSING:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original
    _ORIGINAL_MODULES.clear()


# --------------------------------------------------------------------------- #
# Shared fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture
def mock_embeddings() -> MagicMock:
    """Embedding client returning constant 768-d vectors, so no model is needed.

    Available to every test module; individual files no longer need their own copy.
    """
    emb = MagicMock()
    emb.embed_documents.side_effect = lambda texts: [[0.1] * 768 for _ in texts]
    emb.embed_query.return_value = [0.1] * 768
    return emb