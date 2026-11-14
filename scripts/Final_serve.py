"""启动模型常驻的本地聊天页面与 API；单进程，避免重复占用显存。"""

import argparse
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from devtrace.retrieval.runtime import load_runtime_settings
    settings = load_runtime_settings(root)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=settings["embedding_device"])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--index-dir", help="覆盖统一运行配置中的索引目录")
    parser.add_argument("--reranker-device", choices=["cpu", "cuda"], default=settings["reranker_device"], help="重排模型可使用独立设备")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("端口应在 1024 到 65535 之间。")
    sys.path.insert(0, str(root / "src"))
    import uvicorn
    from devtrace.server import create_app
    print(f"模型加载完成后打开：http://127.0.0.1:{args.port}")
    
    uvicorn.run(create_app(root, device=args.device, index_dir=args.index_dir, reranker_device=args.reranker_device), host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()
