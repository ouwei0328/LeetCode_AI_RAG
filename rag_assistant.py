from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


_MODULE_PATH = Path(__file__).with_name("3_rag_assistant.py")
_SPEC = spec_from_file_location("rag_assistant_impl", _MODULE_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Cannot load assistant module from {_MODULE_PATH}")

_MODULE = module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

LeetCodeRAGAssistant = _MODULE.LeetCodeRAGAssistant
OLLAMA_MODEL = _MODULE.OLLAMA_MODEL
list_ollama_models = _MODULE.list_ollama_models
