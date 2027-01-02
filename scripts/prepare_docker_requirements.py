"""Generate Linux CPU-runtime inputs from the existing pinned project environment.

No network calls; run with the SupportIQ virtualenv. Never print requirement URLs or secrets.
"""
import ast
import sys
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
CORE = {
    "fastapi", "uvicorn", "pydantic", "python-dotenv", "sqlalchemy", "psycopg",
    "torch", "transformers", "sentence-transformers", "scikit-learn", "joblib",
    "numpy", "pandas", "qdrant-client", "google-genai",
}
SPECIAL = {
    "dotenv": "python-dotenv",
    "sklearn": "scikit-learn",
    "PIL": "pillow",
    "yaml": "pyyaml",
    "google.genai": "google-genai",
    "google.generativeai": "google-generativeai",
    "google.auth": "google-auth",
    "google.api_core": "google-api-core",
    "google.protobuf": "protobuf",
    "psycopg": "psycopg",
    "bs4": "beautifulsoup4",
    "starlette": "starlette",
}
CPU_FAMILY = {"torch", "torchvision", "torchaudio"}
OPTIONAL_TOKENIZERS = {"sentencepiece", "protobuf"}
WINDOWS_ONLY = {"pywin32", "pywinpty", "win-inet-pton", "windows-curses", "pywin32-ctypes"}


def read_pins(path):
    pins = {}
    for line_number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            req = Requirement(line)
            specs = list(req.specifier)
            if req.url or req.marker or len(specs) != 1 or specs[0].operator != "==" or "*" in specs[0].version:
                raise ValueError()
            version = str(Version(specs[0].version))
            name = canonicalize_name(req.name)
            if name in pins and pins[name] != version:
                raise ValueError()
        except Exception:
            raise ValueError(f"requirements.txt line {line_number}: review non-exact or conflicting pin.") from None
        pins[name] = version
    return pins


def source_imports(root):
    sources = sorted((root / "backend").rglob("*.py"))
    sources.append(root / "scripts/init_database.py")
    for path in sources:
        if "__pycache__" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))):
            if isinstance(node, ast.Import):
                yield from (alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module == "google":
                    yield from ("google." + alias.name for alias in node.names)
                else:
                    yield node.module


def direct_packages(imports, pins, distributions):
    packages = set(CORE)
    for module in sorted(set(imports)):
        top = module.split(".")[0]
        if top in sys.stdlib_module_names or top in {"backend", "scripts", "__future__"}:
            continue
        special = next((dist for prefix, dist in SPECIAL.items()
                        if module == prefix or module.startswith(prefix + ".")), None)
        choices = {canonicalize_name(special)} if special else {
            canonicalize_name(dist) for dist in distributions.get(top, [])
            if canonicalize_name(dist) in pins
        }
        if len(choices) != 1:
            raise ValueError(f"Resolve runtime import {module!r} in SPECIAL before proceeding.")
        packages.update(choices)
    packages.update(OPTIONAL_TOKENIZERS & pins.keys())
    missing = packages - pins.keys()
    if missing:
        raise ValueError("Missing exact requirement pins: " + ", ".join(sorted(missing)))
    if packages & WINDOWS_ONLY:
        raise ValueError("Backend imports a Windows-only dependency; review before Linux deployment.")
    return packages


def dependency_texts(pins, packages):
    # Constraint files do not install packages by themselves. Drop OS/GPU-only pins.
    portable = {name: version for name, version in pins.items()
                if name not in WINDOWS_ONLY and not name.startswith("nvidia-")
                and name not in {"triton", "pytorch-triton"}}
    cpu = sorted(packages & CPU_FAMILY)
    if "torch" not in cpu:
        raise ValueError("Expected torch in runtime dependencies.")
    for name in cpu:
        # A local Windows CUDA/CPU build suffix is not a Linux binary selection.
        # Preserve the exact public version and fetch from PyTorch's CPU index.
        portable[name] = Version(pins[name]).public
    if packages - portable.keys():
        raise ValueError("Unsupported platform-specific runtime dependency.")
    def pin(name):
        extras = "[binary]" if name == "psycopg" else ""
        return f"{name}{extras}=={portable[name]}"
    return {
        "requirements.docker.txt": "\n".join(pin(name) for name in sorted(packages)) + "\n",
        "requirements.docker-constraints.txt": "\n".join(f"{name}=={v}" for name, v in sorted(portable.items())) + "\n",
        "requirements.docker-torch.txt": "\n".join(pin(name) for name in cpu) + "\n",
    }


def main():
    pins = read_pins(ROOT / "requirements.txt")
    packages = direct_packages(source_imports(ROOT), pins, metadata.packages_distributions())
    files = dependency_texts(pins, packages)
    for name, content in files.items():
        path = ROOT / name
        if path.exists() and path.read_text(encoding="utf-8") != content:
            raise RuntimeError(f"{name} differs. Review existing file before regenerating.")
    for name, content in files.items():
        (ROOT / name).write_text(content, encoding="utf-8", newline="\n")
    print(f"Prepared {len(packages)} pinned direct runtime packages; CPU torch index selected.")
    print("Original requirements.txt is unchanged.")


if __name__ == "__main__":
    main()
