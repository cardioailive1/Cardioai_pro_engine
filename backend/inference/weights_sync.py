"""
Pull the approved model files from a PRIVATE Cloudflare R2 bucket into the weights folder when the service starts.

Why: the trained models stay out of git and out of the Docker image. They are exported from the Mayo Workspace by Mayo's approved route, stored in
their own private bucket (not the Data Room bucket), and fetched here. Opt-in: nothing happens unless MODEL_R2_BUCKET_NAME is set.

Layout in the bucket (what Workspace cell 67 stages in export_bundle/):  <prefix>MANIFEST.json and every file the manifest lists, same relative names.
The manifest carries Mayo's export approval (who, when) and the SHA-256 and size of every file.

Safety rules (a joblib file is a pickle, so a tampered file could run code):
  * the manifest must match MODEL_MANIFEST_SHA256, a value you set in the Render dashboard (out of band, so a bucket change alone cannot swap files);
    without it the sync refuses unless MODEL_MANIFEST_ALLOW_UNPINNED=1 (testing only);
  * the manifest must record who at Mayo approved the export and when, or the sync refuses;
  * every file is checked against the manifest SHA-256 and size before it is moved into place; a bad file is never written;
  * only relative paths with .pt / .joblib / .json endings, no "..", each at most 500 MB;
  * the sync never raises: any problem leaves the placeholder scoring, and the reason is in the report (GET /api/models/status, weights_sync).
The loaders still make their own checks afterwards (approval record names the approver, checksums match the card).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Optional

log = logging.getLogger("cardioai.weights_sync")
ALLOWED_SUFFIXES = (".pt", ".joblib", ".json")
MAX_BYTES = 500 * 1024 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024
HEX64 = re.compile(r"^[0-9a-f]{64}$")
LAST_REPORT: dict[str, Any] = {"status": "not_configured"}


def _configured(env) -> bool:
    return bool(env.get("MODEL_R2_BUCKET_NAME") and (env.get("MODEL_R2_ENDPOINT_URL") or env.get("MODEL_R2_ACCOUNT_ID"))
                and env.get("MODEL_R2_ACCESS_KEY_ID") and env.get("MODEL_R2_SECRET_ACCESS_KEY"))


def _client(env):
    import boto3
    endpoint = env.get("MODEL_R2_ENDPOINT_URL") or f"https://{env['MODEL_R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
    return boto3.client("s3", endpoint_url=endpoint, aws_access_key_id=env["MODEL_R2_ACCESS_KEY_ID"],
                        aws_secret_access_key=env["MODEL_R2_SECRET_ACCESS_KEY"], region_name="auto")


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_name(name: Any) -> Optional[str]:
    if not isinstance(name, str) or not name or "\\" in name:
        return None
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or p.suffix.lower() not in ALLOWED_SUFFIXES:
        return None
    return str(p)


def sync_weights(dest_dir: str, env: Optional[dict] = None, client: Any = None) -> dict[str, Any]:
    """Returns a report dict; never raises. status: not_configured | skipped_runtime_off | refused | ok | partial | error."""
    env = os.environ if env is None else env
    try:
        if client is None and not _configured(env):
            return {"status": "not_configured"}
        if env.get("WITH_MODEL_RUNTIME") == "0":
            return {"status": "skipped_runtime_off", "detail": "WITH_MODEL_RUNTIME is 0; model files are not downloaded."}
        client = client or _client(env)
        bucket = env.get("MODEL_R2_BUCKET_NAME", ""); prefix = env.get("MODEL_R2_PREFIX", "approved/")
        prefix = prefix if (not prefix or prefix.endswith("/")) else prefix + "/"
        obj = client.get_object(Bucket=bucket, Key=prefix + "MANIFEST.json")
        raw = obj["Body"].read(MAX_MANIFEST_BYTES + 1)
        if len(raw) > MAX_MANIFEST_BYTES:
            return {"status": "refused", "reason": "manifest_too_large"}
        msha = hashlib.sha256(raw).hexdigest(); pin = (env.get("MODEL_MANIFEST_SHA256") or "").strip().lower()
        if pin:
            if pin != msha:
                return {"status": "refused", "reason": "manifest_mismatch", "detail": "MANIFEST.json does not match MODEL_MANIFEST_SHA256; nothing was downloaded.", "manifest_sha256": msha}
        elif env.get("MODEL_MANIFEST_ALLOW_UNPINNED") != "1":
            return {"status": "refused", "reason": "manifest_not_pinned", "detail": "Set MODEL_MANIFEST_SHA256 (sha256 of MANIFEST.json) in the service settings.", "manifest_sha256": msha}
        man = json.loads(raw)
        ap = man.get("mayo_export_approval") or {}
        if not (str(ap.get("by", "")).strip() and str(ap.get("date", "")).strip()):
            return {"status": "refused", "reason": "no_export_approval_recorded", "detail": "The manifest must name who at Mayo approved the export and when.", "manifest_sha256": msha}
        files = man.get("files")
        if not isinstance(files, dict) or not files:
            return {"status": "refused", "reason": "manifest_has_no_files", "manifest_sha256": msha}
        plan = {}
        for name, meta in files.items():
            ok = _safe_name(name)
            sha = str((meta or {}).get("sha256", "")).lower(); size = (meta or {}).get("bytes")
            if not ok or not HEX64.match(sha) or not isinstance(size, int) or not (0 < size <= MAX_BYTES):
                return {"status": "refused", "reason": "bad_manifest_entry", "detail": f"unacceptable entry: {str(name)[:80]}", "manifest_sha256": msha}
            plan[ok] = (sha, size)
        dest = Path(dest_dir); dest.mkdir(parents=True, exist_ok=True)
        rep: dict[str, Any] = {"status": "ok", "manifest_sha256": msha, "approved_by": str(ap["by"]), "approved_date": str(ap["date"]), "downloaded": [], "skipped": [], "errors": []}
        for name, (sha, size) in plan.items():
            target = dest / name
            try:
                if target.is_file() and target.stat().st_size == size and _sha_file(target) == sha:
                    rep["skipped"].append(name); continue
                target.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp = tempfile.mkstemp(dir=str(target.parent), prefix=".dl-"); os.close(fd)
                try:
                    h = hashlib.sha256(); n = 0
                    body = client.get_object(Bucket=bucket, Key=prefix + name)["Body"]
                    with open(tmp, "wb") as f:
                        for chunk in iter(lambda: body.read(1 << 20), b""):
                            n += len(chunk)
                            if n > size:
                                break
                            h.update(chunk); f.write(chunk)
                    if n != size or h.hexdigest() != sha:
                        raise ValueError("size or checksum does not match the manifest")
                    os.replace(tmp, target); rep["downloaded"].append(name)
                finally:
                    if os.path.exists(tmp):
                        os.remove(tmp)
            except Exception as e:
                rep["errors"].append({"file": name, "reason": type(e).__name__ + ": " + str(e)[:120]})
        if rep["errors"]:
            rep["status"] = "partial" if (rep["downloaded"] or rep["skipped"]) else "error"
        return rep
    except Exception as e:
        return {"status": "error", "reason": type(e).__name__, "detail": str(e)[:200]}


def sync_weights_if_configured() -> dict[str, Any]:
    """Called once when the model registry is built. Records the report for GET /api/models/status and logs one line (no secrets)."""
    global LAST_REPORT
    LAST_REPORT = sync_weights(os.environ.get("CARDIOAI_WEIGHTS_DIR", "weights"))
    if LAST_REPORT.get("status") != "not_configured":
        log.warning("model weights sync: %s %s", LAST_REPORT.get("status"), LAST_REPORT.get("reason", ""))
    return LAST_REPORT
