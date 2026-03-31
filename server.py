from __future__ import annotations

import asyncio
import base64
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "frontend"
VIOLATIONS_DIR = BASE_DIR / "violations"
CLIP_DIR = VIOLATIONS_DIR / "clips"
META_DIR = VIOLATIONS_DIR / "meta"


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class IncomingViolation(BaseModel):
    violation_id: str
    timestamp: str
    person_track_id: str
    garbage_class: str
    confidence: float
    screenshot_b64: str = ""
    screenshot_path: str = ""
    location: str = "Unknown"
    frame_number: int = 0
    throw_speed_px_per_frame: float = Field(default=0.0, alias="throw_speed")
    clip_b64: str
    clip_filename: Optional[str] = None
    person_bbox: Optional[list[int]] = None
    garbage_center: Optional[list[int]] = None


class ViolationStore:
    def __init__(self, max_items: int = 500) -> None:
        self.max_items = max_items
        self._items: list[dict[str, Any]] = []
        self._lock = asyncio.Lock()

    def seed(self, items: list[dict[str, Any]]) -> None:
        self._items = items[: self.max_items]

    async def add(self, item: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            self._items.insert(0, item)
            self._items = self._items[: self.max_items]
            return item

    async def list(self) -> list[dict[str, Any]]:
        async with self._lock:
            return list(self._items)

    async def get(self, violation_id: str) -> Optional[dict[str, Any]]:
        async with self._lock:
            for item in self._items:
                if item.get("violation_id") == violation_id:
                    return item
        return None


class ConnectionManager:
    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        self._connections.discard(websocket)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        stale: list[WebSocket] = []
        for websocket in list(self._connections):
            try:
                await websocket.send_json(payload)
            except Exception:
                stale.append(websocket)

        for websocket in stale:
            self.disconnect(websocket)


def _load_persisted_violations(location: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    META_DIR.mkdir(parents=True, exist_ok=True)
    CLIP_DIR.mkdir(parents=True, exist_ok=True)

    for meta_file in sorted(META_DIR.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True):
        try:
            item = json.loads(meta_file.read_text(encoding="utf-8"))
            clip_name = item.get("clip_filename") or f'{item["violation_id"]}.mp4'
            item["clip_path"] = f"/clips/{clip_name}"
            item["video_path"] = item["clip_path"]
            item.setdefault("location", location)
            items.append(item)
        except Exception:
            continue

    if items:
        return items

    for clip_file in sorted(CLIP_DIR.glob("*.mp4"), key=lambda path: path.stat().st_mtime, reverse=True):
        stem = clip_file.stem
        items.append(
            {
                "violation_id": stem,
                "timestamp": datetime.fromtimestamp(clip_file.stat().st_mtime).isoformat(),
                "person_track_id": "unknown",
                "garbage_class": "saved_clip",
                "confidence": 1.0,
                "screenshot_b64": "",
                "screenshot_path": "",
                "clip_path": f"/clips/{clip_file.name}",
                "video_path": f"/clips/{clip_file.name}",
                "location": location,
                "frame_number": 0,
                "throw_speed_px_per_frame": 0.0,
            }
        )

    return items


def create_app() -> FastAPI:
    app = FastAPI(title="Littering Violation Hub")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    store = ViolationStore()
    manager = ConnectionManager()
    app.state.store = store
    app.state.manager = manager

    location = os.getenv("LITTERING_LOCATION", "Test Camera")
    existing_items = _load_persisted_violations(location)
    store.seed(existing_items)

    async def save_uploaded_violation(payload: IncomingViolation) -> dict[str, Any]:
        CLIP_DIR.mkdir(parents=True, exist_ok=True)
        META_DIR.mkdir(parents=True, exist_ok=True)

        clip_name = payload.clip_filename or f"{payload.violation_id}.mp4"
        clip_path = CLIP_DIR / clip_name
        clip_path.write_bytes(base64.b64decode(payload.clip_b64))

        item = {
            "violation_id": payload.violation_id,
            "timestamp": payload.timestamp,
            "person_track_id": payload.person_track_id,
            "garbage_class": payload.garbage_class,
            "confidence": round(payload.confidence, 3),
            "screenshot_b64": payload.screenshot_b64,
            "screenshot_path": payload.screenshot_path,
            "clip_path": f"/clips/{clip_name}",
            "video_path": f"/clips/{clip_name}",
            "location": payload.location,
            "frame_number": payload.frame_number,
            "throw_speed_px_per_frame": round(payload.throw_speed_px_per_frame, 2),
            "person_bbox": payload.person_bbox,
            "garbage_center": payload.garbage_center,
            "clip_filename": clip_name,
        }

        meta_file = META_DIR / f"{payload.violation_id}.json"
        meta_file.write_text(json.dumps(item, ensure_ascii=False), encoding="utf-8")

        stored = await store.add(item)
        await manager.broadcast({"type": "violation_saved", "violation": stored})
        return stored

    @app.on_event("startup")
    async def startup() -> None:
        CLIP_DIR.mkdir(parents=True, exist_ok=True)
        META_DIR.mkdir(parents=True, exist_ok=True)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/violations")
    async def list_violations(limit: int = 100) -> JSONResponse:
        items = await store.list()
        return JSONResponse(items[:limit])

    @app.get("/api/violations/{violation_id}")
    async def get_violation(violation_id: str) -> JSONResponse:
        item = await store.get(violation_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Violation not found")
        return JSONResponse(item)

    @app.post("/api/violations", status_code=201)
    async def create_violation(payload: IncomingViolation) -> JSONResponse:
        stored = await save_uploaded_violation(payload)
        return JSONResponse(stored, status_code=201)

    @app.get("/clips/{clip_name}")
    async def get_clip(clip_name: str) -> FileResponse:
        requested = (CLIP_DIR / clip_name).resolve()
        clip_root = CLIP_DIR.resolve()
        if clip_root not in requested.parents and requested != clip_root:
            raise HTTPException(status_code=400, detail="Invalid clip path")
        if not requested.exists():
            raise HTTPException(status_code=404, detail="Clip not found")
        return FileResponse(requested)

    @app.websocket("/ws/violations")
    async def websocket_violations(websocket: WebSocket) -> None:
        await manager.connect(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            manager.disconnect(websocket)
        except Exception:
            manager.disconnect(websocket)

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port, reload=False)
