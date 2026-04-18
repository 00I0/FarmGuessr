"""PyCharm-friendly launcher for benchmarking the currently selected model file.

This module is a thin convenience wrapper around ``farmguessr_ml.benchmark``.
It lets an IDE run configuration pass the currently focused Python file via
PyCharm's ``$FilePath$`` macro, or choose a model file with a native file dialog.
The launcher derives ``module:create_model`` from that file and then runs the
normal benchmark.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

from farmguessr_ml.benchmark import PROJECT_ROOT, main as benchmark_main


DEFAULT_FACTORY_FUNCTION = "create_model"


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    """Parse launcher arguments and return unknown args for the benchmark."""

    parser = argparse.ArgumentParser(
        description="Run the FarmGuessr benchmark for a selected model Python file.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--model-file",
        type=Path,
        default=None,
        help="Model Python file. In PyCharm, pass $FilePath$ here.",
    )
    parser.add_argument(
        "--choose-file",
        action="store_true",
        help="Open a native file chooser instead of using --model-file.",
    )
    parser.add_argument(
        "--factory-function",
        default=DEFAULT_FACTORY_FUNCTION,
        help="Factory callable inside the model file. Default: create_model.",
    )
    parser.add_argument(
        "--experiment-name",
        default=None,
        help="Benchmark experiment name. Defaults to the selected model file stem.",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=None,
        help="Explicit model config JSON path.",
    )
    parser.add_argument(
        "--no-auto-model-config",
        action="store_true",
        help="Do not automatically use configs/<model_file_stem>.json when present.",
    )
    parser.add_argument(
        "--git-label",
        default=None,
        help="Git label to store in benchmark metadata. Defaults to experiment name.",
    )
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="Print the resolved benchmark argv without running it.",
    )
    args, benchmark_args = parser.parse_known_args(argv)
    if benchmark_args and benchmark_args[0] == "--":
        benchmark_args = benchmark_args[1:]
    return args, benchmark_args


def choose_model_file() -> Path:
    """Open a native file chooser and return the selected Python model file."""

    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as exc:  # pragma: no cover - depends on local GUI support
        raise RuntimeError("Could not import tkinter for the file chooser") from exc

    root = tk.Tk()
    root.withdraw()
    root.update()
    selected = filedialog.askopenfilename(
        title="Select FarmGuessr model file",
        initialdir=str(PROJECT_ROOT / "farmguessr_models"),
        filetypes=[("Python files", "*.py"), ("All files", "*.*")],
    )
    root.destroy()
    if not selected:
        raise RuntimeError("No model file selected")
    return Path(selected)


def normalize_model_file(path: Path | None, *, choose_file: bool) -> Path:
    """Resolve a selected model path, falling back to a file chooser if needed."""

    unresolved_macro_values = {"", "$FilePath$", "$filePath$", "$FILE_PATH$"}
    if choose_file or path is None or str(path) in unresolved_macro_values:
        path = choose_model_file()
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Selected model file does not exist: {resolved}")
    if resolved.suffix != ".py":
        raise ValueError(f"Selected model file must be a .py file: {resolved}")
    if resolved.name == "__init__.py":
        raise ValueError("Select a concrete model file, not __init__.py")
    return resolved


def module_name_from_file(path: Path) -> str:
    """Convert a project-relative Python file path to an import module name."""

    try:
        relative = path.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError(f"Model file must live under project root {PROJECT_ROOT}: {path}") from exc
    if relative.parts[0].startswith("."):
        raise ValueError(f"Model file cannot be inside a hidden directory: {path}")
    return ".".join(relative.with_suffix("").parts)


def file_defines_function(path: Path, function_name: str) -> bool:
    """Return whether a Python file defines the requested top-level function."""

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return any(isinstance(node, ast.FunctionDef) and node.name == function_name for node in tree.body)


def auto_model_config_path(model_file: Path) -> Path | None:
    """Return ``configs/<model_stem>.json`` if it exists."""

    candidate = PROJECT_ROOT / "configs" / f"{model_file.stem}.json"
    return candidate if candidate.exists() else None


def build_benchmark_argv(args: argparse.Namespace, benchmark_args: list[str]) -> list[str]:
    """Build the argv passed to ``farmguessr_ml.benchmark``."""

    model_file = normalize_model_file(args.model_file, choose_file=args.choose_file)
    if not file_defines_function(model_file, args.factory_function):
        raise ValueError(f"{model_file} does not define a top-level {args.factory_function}() function")

    module_name = module_name_from_file(model_file)
    experiment_name = args.experiment_name or model_file.stem
    git_label = args.git_label or experiment_name
    model_config = args.model_config
    if model_config is None and not args.no_auto_model_config:
        model_config = auto_model_config_path(model_file)

    argv = [
        "--experiment-name",
        experiment_name,
        "--model-factory",
        f"{module_name}:{args.factory_function}",
        "--git-label",
        git_label,
    ]
    # print(argv)
    if model_config is not None:
        argv.extend(["--model-config", str(model_config.expanduser())])
    argv.extend(benchmark_args)
    return argv


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""

    args, benchmark_args = parse_args(argv)
    resolved_argv = build_benchmark_argv(args, benchmark_args)
    if args.print_only:
        print("farmguessr_ml.benchmark", " ".join(resolved_argv))
        return
    benchmark_main(resolved_argv)


if __name__ == "__main__":
    main(sys.argv[1:])
