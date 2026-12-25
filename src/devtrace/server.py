"""本地 FastAPI 服务：模型常驻，复用命令行处理链及会话组件。"""

from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import re
import sys
from threading import Lock
from time import perf_counter
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from devtrace.retrieval.runtime import ResidentRetriever

"""
        scripts/Final_serve.py
            → create_app() 创建 FastAPI 应用
            → Uvicorn 启动服务
            → lifespan() 执行启动逻辑
            → ResidentRetriever.__init__()
                    ├─ 加载 BM25 索引
                    ├─ 加载 FAISS 索引和 BGE-M3
                    └─ 加载本地 Reranker（模型存在时）

#   网页发送 JSON
#     → FastAPI 校验参数
#     → 调用原来的 RAG 函数
#     → 返回 JSON
#     → 网页展示回答

# 网页 → 发送 GET 或 POST 请求 → 服务器
# 网页 ←       返回结果       ← 服务器

都是网页发起请求，get是网页请求获得服务器的信息，post是网页带着body里面的数据向服务器提交数据获得回答


完整线路：
网页 POST /api/query
    → server.py：query()
    → Final_query.py：main(argv, resident=...)
    → 问题改写 / 环境信息处理
    → BM25 + Dense → RRF → 可选 Reranker
    → Final_generate.py：生成、结构校验、引用检查
    → 保存结果和会话
    → FastAPI 返回 JSON
    → 网页显示
"""

# FastAPI 校验参数。接收网页传来的消息
class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=8000)
    session_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    pytorch_version: str | None = Field(default=None, max_length=80)
    cuda_version: str | None = Field(default=None, max_length=80)
    target_os: str | None = Field(default=None, max_length=80)
    target_gpu: str | None = Field(default=None, max_length=120)
    rerank: bool = True
    extract_environment: bool = True
    generate: bool = True
    trace: bool = False
    context_policy: str | None = Field(default=None, pattern=r"^(recent|layered|managed)$")
    query_expansion: Literal["off", "multi_union", "multi_rrf", "stepback_all", "stepback_routed", "multi_rrf_stepback"] = "off"
    evidence_ranking: Literal["reranker", "rank_fusion"] = "reranker"

    @field_validator("query")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("问题不能为空。")
        return value.strip()



def create_app(root=None, device="cpu", storage_dir=None, index_dir=None, reranker_device=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    storage = Path(storage_dir) if storage_dir is not None else root / "results/devtrace_service"
    context_settings = json.loads((root / "configs/Final_context_history.json").read_text(encoding="utf-8"))
    lock = Lock()

    @asynccontextmanager
    async def lifespan(app):
        
        # 模型在服务启动时，由 ResidentRetriever.__init__() 加载；
        # 服务运行期间：模型保存在 app.state.runtime，供请求复用。
        app.state.runtime = ResidentRetriever(root, device, index_dir=index_dir, reranker_device=reranker_device)
        try:
            yield
        finally:
            app.state.runtime.close()

    app = FastAPI(title="DevTrace-RAG", version="0.1.0", lifespan=lifespan)
    app.mount("/assets", StaticFiles(directory=root / "src/devtrace/web"), name="web-assets")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(root / "src/devtrace/web/index.html")

    @app.get("/health")
    async def health():
        runtime = app.state.runtime
        return {"ready": True, "corpus_count": runtime.settings["count"], "device": device,
                "index_dir": str(runtime.index_dir.relative_to(root)),
                "reranker_device": runtime.reranker_device,
                "answer_statuses": ["answered", "needs_clarification", "insufficient_evidence"],
                "reranker_ready": runtime.reranker is not None,
                "model_load_count": runtime.model_load_count,
                "pipeline": {key: runtime.execution[key] for key in
                    ["candidate_depth", "assembly_policy", "context_limit", "context_token_budget"]},
                "web_defaults": {"context_policy": "managed", "query_expansion": "off", "evidence_ranking": "reranker"},
                "context_settings": context_settings,
                "startup_seconds": runtime.load_seconds, "busy": lock.locked()}

    @app.get("/api/sessions/{session_id}")
    def session_info(session_id: str):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", session_id):
            raise HTTPException(400, "会话标识无效。")
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "会话正在处理，请稍后刷新。")
        try:
            from devtrace.conversation import load_session
            from devtrace.memory_store import load_archived_session
            archived = load_archived_session(storage / "sessions" / f"{session_id}.json")
            if archived is not None:
                return archived
            return load_session(storage / "sessions" / f"{session_id}.json")
        finally:
            lock.release()

    @app.get("/api/runs/{run_id}")
    def run_record(run_id: str):
        if not re.fullmatch(r"[a-f0-9]{32}", run_id):
            raise HTTPException(400, "记录标识无效。")
        path = storage / "runs" / f"{run_id}.json"
        if not path.is_file():
            raise HTTPException(404, "记录不存在。")
        return FileResponse(path, media_type="application/json", filename=f"{run_id}.json")




    @app.post("/api/query")
    def query(request: QueryRequest):
        if request.rerank and app.state.runtime.reranker is None:
            raise HTTPException(400, "本地重排模型未就绪，请关闭重排或下载模型后重启服务。")
        if request.trace and not request.generate:
            raise HTTPException(400, "追踪选项需要开启回答生成。")
        if request.evidence_ranking == "rank_fusion" and not request.rerank:
            raise HTTPException(400, "名次融合需要开启重排。")
        if not lock.acquire(blocking=False):
            raise HTTPException(429, "正在处理另一个问题，请稍后再试。")
        started = perf_counter()
        session_id, run_id = request.session_id or uuid4().hex, uuid4().hex
        output = storage / "runs" / f"{run_id}.json"
        argv = ["--query", request.query, "--device", device, "--output", str(output),
                "--session", str(storage / "sessions" / f"{session_id}.json")]
        if request.context_policy:
            argv.extend(["--context-policy", request.context_policy])
        argv.extend(["--query-expansion", request.query_expansion, "--evidence-ranking", request.evidence_ranking])
        for flag, value in [("--pytorch-version", request.pytorch_version), ("--cuda-version", request.cuda_version),
                            ("--target-os", request.target_os), ("--target-gpu", request.target_gpu)]:
            if value is not None:
                argv.extend([flag, value])
        for flag, enabled in [("--rerank", request.rerank), ("--extract-environment", request.extract_environment),
                                ("--generate", request.generate), ("--trace", request.trace)]:
            if enabled:
                argv.append(flag)
        try:
            sys.path.insert(0, str(root / "scripts"))

            # 调用py函数
            from Final_query import main as run_query

            result = run_query(argv, resident=app.state.runtime)
            response = {"run_id": run_id, "session_id": session_id, "record_url": f"/api/runs/{run_id}",
                        "seconds": perf_counter() - started, "result": result}
            failed = result["status"] in {"generation_failed", "schema_validation_failed", "citation_validation_failed"}
            return JSONResponse(status_code=502 if failed else 200, content=response)
        except (ValueError, RuntimeError, SystemExit) as error:
            detail = str(error) if not isinstance(error, SystemExit) else "请求参数无效，请查看服务终端。"
            # 尚未完成检索的错误也留运行记录，避免 API 出错后无从排查。
            if not output.exists():
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps({"status": "request_failed", "query": request.query,
                    "session_id": session_id, "error": detail}, ensure_ascii=False, indent=2), encoding="utf-8")
            return JSONResponse(status_code=400 if isinstance(error, (ValueError, SystemExit)) else 502,
                content={"detail": detail, "session_id": session_id, "run_id": run_id,
                         "record_url": f"/api/runs/{run_id}"})
        except Exception:
            logging.exception("DevTrace request failed")
            raise HTTPException(500, "服务处理失败，请查看终端日志。") from None
        finally:
            lock.release()

    return app
