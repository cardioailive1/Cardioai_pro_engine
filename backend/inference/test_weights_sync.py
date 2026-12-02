"""R2 weights sync: manifest pin, export approval, per-file checksum, path rules, never raises. Uses moto's S3 mock (real boto3 calls)."""
import hashlib
import json

import pytest

boto3 = pytest.importorskip("boto3")
moto = pytest.importorskip("moto")

from inference.weights_sync import sync_weights  # noqa: E402

sha = lambda b: hashlib.sha256(b).hexdigest()
FILES = {"claims_risk_v1.joblib": b"JOBLIB-BYTES" * 50, "claims_risk_v1.json": b'{"approved_for_live": true}', "ecg_mace_v2/stacker_v2.joblib": b"STACKER" * 40}


def _manifest(files, approval=True, **over):
    m = {"mayo_export_approval": {"by": "Test Approver", "date": "2026-12-01"} if approval else {}, "files": {n: {"sha256": sha(b), "bytes": len(b)} for n, b in files.items()}}
    m.update(over); return json.dumps(m).encode()


@pytest.fixture()
def s3():
    with moto.mock_aws():
        c = boto3.client("s3", region_name="us-east-1"); c.create_bucket(Bucket="models")
        yield c


def _put(c, files, manifest, prefix="approved/"):
    for n, b in files.items(): c.put_object(Bucket="models", Key=prefix + n, Body=b)
    c.put_object(Bucket="models", Key=prefix + "MANIFEST.json", Body=manifest)


def _env(manifest, **kw):
    e = {"MODEL_R2_BUCKET_NAME": "models", "MODEL_R2_ENDPOINT_URL": "https://x", "MODEL_R2_ACCESS_KEY_ID": "k", "MODEL_R2_SECRET_ACCESS_KEY": "s", "MODEL_MANIFEST_SHA256": sha(manifest)}
    e.update(kw); return e


def test_downloads_verifies_and_skips_next_time(s3, tmp_path):
    m = _manifest(FILES); _put(s3, FILES, m)
    r = sync_weights(str(tmp_path), env=_env(m), client=s3)
    assert r["status"] == "ok" and sorted(r["downloaded"]) == sorted(FILES) and r["approved_by"] == "Test Approver"
    assert all((tmp_path / n).read_bytes() == b for n, b in FILES.items())
    r2 = sync_weights(str(tmp_path), env=_env(m), client=s3)
    assert r2["status"] == "ok" and r2["downloaded"] == [] and sorted(r2["skipped"]) == sorted(FILES)
    assert not list(tmp_path.rglob(".dl-*"))                                     # no temp files left behind


def test_tampered_file_is_never_written(s3, tmp_path):
    m = _manifest(FILES); _put(s3, {**FILES, "claims_risk_v1.joblib": b"EVIL" * 60}, m)
    r = sync_weights(str(tmp_path), env=_env(m), client=s3)
    assert r["status"] == "partial" and [e["file"] for e in r["errors"]] == ["claims_risk_v1.joblib"]
    assert not (tmp_path / "claims_risk_v1.joblib").exists() and (tmp_path / "claims_risk_v1.json").exists()


def test_manifest_must_match_the_pin_and_pin_is_required(s3, tmp_path):
    m = _manifest(FILES); _put(s3, FILES, m)
    bad = sync_weights(str(tmp_path), env=_env(m, MODEL_MANIFEST_SHA256="0" * 64), client=s3)
    assert bad["status"] == "refused" and bad["reason"] == "manifest_mismatch" and not any(tmp_path.iterdir())
    env = _env(m); env.pop("MODEL_MANIFEST_SHA256")
    assert sync_weights(str(tmp_path), env=env, client=s3)["reason"] == "manifest_not_pinned"
    assert sync_weights(str(tmp_path), env={**env, "MODEL_MANIFEST_ALLOW_UNPINNED": "1"}, client=s3)["status"] == "ok"


def test_manifest_without_mayo_approval_is_refused(s3, tmp_path):
    m = _manifest(FILES, approval=False); _put(s3, FILES, m)
    r = sync_weights(str(tmp_path), env=_env(m), client=s3)
    assert r["status"] == "refused" and r["reason"] == "no_export_approval_recorded" and not any(tmp_path.iterdir())


@pytest.mark.parametrize("bad", ["../evil.joblib", "/etc/passwd.json", "ecg/../../x.pt", "run.sh", "a\\b.json"])
def test_unsafe_names_are_refused(s3, tmp_path, bad):
    files = {**FILES, bad: b"x"}; m = _manifest(files); _put(s3, FILES, m)
    r = sync_weights(str(tmp_path), env=_env(m), client=s3)
    assert r["status"] == "refused" and r["reason"] == "bad_manifest_entry" and not any(tmp_path.iterdir())


def test_not_configured_runtime_off_and_missing_manifest_never_raise(s3, tmp_path):
    assert sync_weights(str(tmp_path), env={})["status"] == "not_configured"
    m = _manifest(FILES); _put(s3, FILES, m)
    assert sync_weights(str(tmp_path), env=_env(m, WITH_MODEL_RUNTIME="0"), client=s3)["status"] == "skipped_runtime_off"
    s3.delete_object(Bucket="models", Key="approved/MANIFEST.json")
    r = sync_weights(str(tmp_path), env=_env(m), client=s3)
    assert r["status"] == "error" and not any(tmp_path.iterdir())


def test_custom_prefix(s3, tmp_path):
    m = _manifest(FILES); _put(s3, FILES, m, prefix="v2/")
    assert sync_weights(str(tmp_path), env=_env(m, MODEL_R2_PREFIX="v2"), client=s3)["status"] == "ok"


def test_registry_starts_without_config_and_status_reports_sync(monkeypatch):
    for k in ("MODEL_R2_BUCKET_NAME", "MODEL_R2_ENDPOINT_URL", "MODEL_R2_ACCOUNT_ID"): monkeypatch.delenv(k, raising=False)
    from inference.model_status import model_status
    from inference.models import ModelRegistry
    ModelRegistry()
    assert model_status()["weights_sync"]["status"] == "not_configured"
