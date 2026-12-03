"""EndoSpot — демо-сервер анализа капсульной эндоскопии.

Отдаёт два предразмеченных видео и по-кадровые предсказания модели.
Запуск из корня проекта:
    .venv/bin/python web/server.py
Затем открыть http://127.0.0.1:8010
"""
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

PROJECT = Path(__file__).resolve().parent.parent
WEB = PROJECT / "web"
DATA = WEB / "data"
MEDIA = WEB / "media"

app = FastAPI(title="EndoSpot Demo")
app.mount("/media", StaticFiles(directory=str(MEDIA)), name="media")
app.mount("/static", StaticFiles(directory=str(WEB / "static")), name="static")


def _manifest():
    return json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))


@app.get("/")
def index():
    return FileResponse(WEB / "static" / "index.html")


@app.get("/map.html")
def legacy_map(request: Request):
    return RedirectResponse(request.url.replace(path="/"), status_code=302)


@app.get("/api/videos")
def list_videos():
    return _manifest()


@app.get("/api/videos/{vid}")
def get_video(vid: str):
    for v in _manifest():
        if v["id"] == vid:
            return v
    raise HTTPException(status_code=404, detail="video not found")


@app.get("/api/videos/{vid}/frames")
def get_frames(vid: str):
    frames = json.loads((DATA / "frames.json").read_text(encoding="utf-8"))
    if vid not in frames:
        raise HTTPException(status_code=404, detail="video not found")
    return frames[vid]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8010)
