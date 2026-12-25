"""冻结当前正式方案或核对指纹；不运行新评价，不读取或保存API密钥。"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import platform
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results/Final_freeze_manifest_v1.json"
SNAPSHOT = ROOT / "results/Final_source_snapshot_v1.zip"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def file_records(base, paths):
    return {path.relative_to(base).as_posix(): {"bytes": path.stat().st_size, "sha256": digest(path)}
            for path in sorted(paths) if path.is_file()}


def source_paths():
    files = list((ROOT / "src/devtrace").rglob("*.py"))
    files += list((ROOT / "src/devtrace/web").glob("*"))
    files += list((ROOT / "scripts").glob("Final_*.py"))
    files += list((ROOT / "configs").glob("Final_*.json"))
    files += list((ROOT / "configs").glob("Final_*.yaml"))
    files += list((ROOT / "docs").glob("Final_*.md"))
    files += [ROOT / "Final_requirements.txt", ROOT / "Final_env.example"]
    return files


def model_paths(folder):
    return [p for p in folder.rglob("*") if p.is_file()
            and not any(part in {".cache", ".git", "__pycache__", "onnx", "openvino"} for part in p.relative_to(folder).parts)]


def current_identity():
    from Final_generate import load_api_settings
    settings = load_api_settings(ROOT)
    runtime = json.loads((ROOT / "configs/Final_runtime.json").read_text(encoding="utf-8"))
    models = json.loads((ROOT / "configs/Final_models.json").read_text(encoding="utf-8"))
    index = ROOT / runtime["index_dir"]
    flashrag = Path(util.find_spec("flashrag").origin).parent
    packages = {dist.metadata["Name"]: dist.version for dist in metadata.distributions() if dist.metadata.get("Name")}
    print("Hashing final source, saved index and FlashRAG fork...", flush=True)
    identity = {
        "runtime": runtime,
        "generation": {"model": settings["PARATERA_CHAT_MODEL"], "base_url": settings["PARATERA_BASE_URL"].rstrip("/"),
                       "temperature": 0, "timeout_seconds": 90, "max_retries": 0, "thinking": False,
                       "credentials": "excluded_key_may_rotate_without_changing_model"},
        "python": platform.python_version(), "platform": platform.platform(), "packages": dict(sorted(packages.items())),
        "project_files": file_records(ROOT, source_paths()),
        "index": {"path": runtime["index_dir"], "files": file_records(index, [p for p in index.rglob("*") if p.is_file()])},
        "flashrag": {"path": str(flashrag), "files": file_records(flashrag, list(flashrag.rglob("*.py")) + list(flashrag.rglob("*.yaml")))},
        "models": {},
    }
    for name, location in models.items():
        folder = Path(location)
        if not folder.is_absolute():
            folder = ROOT / folder
        print(f"Hashing {name} weights and tokenizer files...", flush=True)
        identity["models"][name] = {"path": str(folder.resolve()), "files": file_records(folder, model_paths(folder))}
    for name, path in [("development", "data/eval/pytorch_docs_eval_dev_v4.jsonl"),
                       ("consumed_test_marker", "data/eval/pytorch_docs_test_freeze_v4.json"),
                       ("conversation_development", "data/eval/pytorch_docs_conversation_dev_v1.jsonl")]:
        identity.setdefault("used_data", {})[name] = {"path": path, "sha256": digest(ROOT / path)}
    return identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只核对已封存指纹，不覆盖清单")
    args = parser.parse_args()
    if not args.check and (MANIFEST.exists() or SNAPSHOT.exists()):
        raise SystemExit("Final v1已存在；不得覆盖。核对用--check，改方案应创建新版本。")
    identity = current_identity()
    if args.check:
        frozen = json.loads(MANIFEST.read_text(encoding="utf-8"))
        differences = [key for key in sorted(set(identity) | set(frozen["identity"])) if identity.get(key) != frozen["identity"].get(key)]
        snapshot_matches = SNAPSHOT.is_file() and digest(SNAPSHOT) == frozen["snapshot_sha256"]
        acceptance_path = ROOT / frozen["acceptance"]["path"]
        acceptance_matches = acceptance_path.is_file() and digest(acceptance_path) == frozen["acceptance"]["sha256"]
        print(json.dumps({"matches": not differences and snapshot_matches and acceptance_matches, "changed_sections": differences,
                          "source_snapshot_matches": snapshot_matches, "acceptance_record_matches": acceptance_matches}, ensure_ascii=False))
        if differences or not snapshot_matches or not acceptance_matches:
            raise SystemExit(1)
        return
    acceptance_path = ROOT / "results/Final_acceptance_v1.json"
    acceptance = json.loads(acceptance_path.read_text(encoding="utf-8"))
    if acceptance.get("status") != "passed":
        raise SystemExit("先完成代表性正式入口验收，再冻结方案。")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SNAPSHOT, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in identity["project_files"]:
            archive.write(ROOT / relative, "DevTrace-RAG/" + relative)
        flashrag = Path(identity["flashrag"]["path"])
        for relative in identity["flashrag"]["files"]:
            archive.write(flashrag / relative, "FlashRAG/flashrag/" + relative)
    frozen = {"freeze_id": "Final_v1", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
              "status": "implementation_and_evaluation_protocol_frozen_new_test_pending",
              "identity": identity, "snapshot": SNAPSHOT.relative_to(ROOT).as_posix(), "snapshot_sha256": digest(SNAPSHOT),
              "acceptance": {"path": acceptance_path.relative_to(ROOT).as_posix(), "sha256": digest(acceptance_path)},
              "limits": ["API model name does not pin provider weights", "Current default has no new held-out score yet",
                         "No claim of overall factual accuracy, prompt-injection immunity or cross-machine reproduction",
                         "Snapshot excludes credentials, weights, index binaries and original web corpus; artifact hashes and locations are retained"],
              "change_policy": "Keep Final_v1 immutable. Future algorithm or label changes require a new freeze identity; data freeze is separate before final evaluation."}
    with MANIFEST.open("x", encoding="utf-8") as file:
        json.dump(frozen, file, ensure_ascii=False, indent=2)
    print("Frozen:", MANIFEST, flush=True)
    print("Source snapshot:", SNAPSHOT, flush=True)


if __name__ == "__main__":
    main()
