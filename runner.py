import json
from pathlib import Path
from typing import List, Optional, Sequence, Union


def parse_target(target: Optional[Union[str, int, Sequence[int]]]) -> Optional[List[int]]:
    if target is None:
        return None
    if isinstance(target, int):
        return [target]
    if isinstance(target, (list, tuple)):
        return [int(item) for item in target]

    target_text = str(target).strip()
    if not target_text:
        return None

    return [int(item.strip()) for item in target_text.split(",") if item.strip()]


def resolve_config_path(config_path: Union[str, Path]) -> Path:
    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Config path is not a file: {path}")
    return path


def load_config(config_path: Union[str, Path]) -> dict:
    path = resolve_config_path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def run_pipeline(
    config_path: Union[str, Path],
    tag: str,
    target: Optional[Union[str, int, Sequence[int]]] = None,
    output_path: Optional[str] = None,
    checkpoint: Optional[str] = None,
    multi_process: bool = False,
    model=None,
):
    # Validate JSON early for clearer errors before heavy imports.
    resolved_config_path = resolve_config_path(config_path)
    load_config(resolved_config_path)
    parsed_target = parse_target(target)

    if multi_process:
        from pipeline_wrapper import Pipeline_multi_process

        pipeline_obj = Pipeline_multi_process(model=model, jsonpath=str(resolved_config_path), chekpoint=checkpoint)
    else:
        from pipeline import Pipeline

        pipeline_obj = Pipeline(model=model, jsonpath=str(resolved_config_path), chekpoint=checkpoint)

    kwargs = {"tag": tag}
    if parsed_target is not None:
        kwargs["target"] = parsed_target
    if output_path:
        kwargs["output_path"] = output_path

    pipeline_obj.interpret_explain(**kwargs)
    return pipeline_obj
