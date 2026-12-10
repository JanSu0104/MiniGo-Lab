"""Paths shared by the entry point, web front end and local engines."""
from pathlib import Path

PROJECT_ROOT=Path(__file__).resolve().parents[2]
DATA_ROOT=PROJECT_ROOT/".minigo-data"
LEGACY_DATA=PROJECT_ROOT.parent/"19×19数据"
KATAGO_ROOT=PROJECT_ROOT/"KataGo"
WEB_ASSETS=Path(__file__).resolve().parent/"web"/"assets"
