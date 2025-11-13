"""
Playlist Manager - Simple in-memory playlist storage
In production, use a database like SQLite or PostgreSQL
"""
import json
import os
import uuid
from typing import List, Dict, Any

PLAYLIST_FILE = "playlists.json"

def _load_playlists() -> Dict[str, Any]:
    """Load playlists from file or return empty dict."""
    if os.path.exists(PLAYLIST_FILE):
        try:
            with open(PLAYLIST_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def _save_playlists(playlists: Dict[str, Any]):
    """Save playlists to file."""
    try:
        with open(PLAYLIST_FILE, "w", encoding="utf-8") as f:
            json.dump(playlists, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[playlist] Error saving: {e}")

def get_playlists() -> List[Dict[str, Any]]:
    """Get all playlists."""
    data = _load_playlists()
    return list(data.values())

def get_playlist(playlist_id: str) -> Dict[str, Any]:
    """Get a specific playlist by ID."""
    data = _load_playlists()
    return data.get(playlist_id, {})

def create_playlist(name: str) -> str:
    """Create a new playlist and return its ID."""
    playlist_id = str(uuid.uuid4())
    playlists = _load_playlists()
    playlists[playlist_id] = {
        "id": playlist_id,
        "name": name,
        "songs": [],
        "created_at": str(uuid.uuid1().time)
    }
    _save_playlists(playlists)
    return playlist_id

def add_to_playlist(playlist_id: str, song: Dict[str, Any]):
    """Add a song to a playlist."""
    playlists = _load_playlists()
    if playlist_id in playlists:
        if "songs" not in playlists[playlist_id]:
            playlists[playlist_id]["songs"] = []
        playlists[playlist_id]["songs"].append(song)
        _save_playlists(playlists)
        return True
    return False

def remove_from_playlist(playlist_id: str, song_index: int):
    """Remove a song from a playlist by index."""
    playlists = _load_playlists()
    if playlist_id in playlists and "songs" in playlists[playlist_id]:
        if 0 <= song_index < len(playlists[playlist_id]["songs"]):
            playlists[playlist_id]["songs"].pop(song_index)
            _save_playlists(playlists)
            return True
    return False

def delete_playlist(playlist_id: str):
    """Delete a playlist."""
    playlists = _load_playlists()
    if playlist_id in playlists:
        del playlists[playlist_id]
        _save_playlists(playlists)
        return True
    return False

