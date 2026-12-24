"""W3b2 offline controls for restoring a C8-qualified snapshot.

Recovery may read an originally valid snapshot after its window has expired, so
stale evidence can reconcile. That is not an excuse to skip structural validation
of the restored bytes: rate labels, profile fields and verification semantics may
not be rewritten merely because the window is no longer current. These controls
use synthetic route bytes only; nothing here sends a provider request or
qualifies a real route.
"""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import pytest

import provider_attempts as pa
import provider_prices as pp
from provider_prices import ArtifactRef, json_bytes, sha, validate_snapshot, verify_snapshot
from spend_ledger import ValidationError
import test_verified_route_admission as verified


def _verified_snapshot():
    route, (start, end), catalog, endpoints, verification, profile = verified._blobs()
    snapshot = validate_snapshot((catalog, endpoints, json_bytes(profile), verification),
                                 route, start, end)
    assert snapshot.qualification == "c8_verified"
    assert sha(verification) == snapshot.source_refs[3].sha256
    return route, catalog, endpoints, json_bytes(profile), snapshot


def _replace_sources(snapshot, catalog, endpoints, profile, verification):
    raw = (catalog, endpoints, json_bytes(profile), verification)
    refs = tuple(ArtifactRef.of(f"price_source_{n}", value) for n, value in enumerate(raw))
    return replace(snapshot, _sources=raw, source_refs=refs)


def _verification(snapshot):
    return json.loads(snapshot._sources[3])


def test_recovery_still_accepts_stale_verified_evidence(monkeypatch):
    fixed = datetime.now(timezone.utc) - timedelta(days=2)

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed if tz else fixed.replace(tzinfo=None)

    # Build a snapshot whose ORIGINAL window was valid when the evidence was
    # made, then let that window expire before testing only the recovery path.
    with monkeypatch.context() as m:
        m.setattr(pp, "datetime", FrozenDateTime)
        m.setattr(verified, "datetime", FrozenDateTime)
        *_, snapshot = _verified_snapshot()
    with pytest.raises(ValidationError, match="stale or future"):
        validate_snapshot(snapshot._sources, snapshot.route, snapshot.observed_at, snapshot.expires_at)
    with pytest.raises(ValidationError, match="stale or future"):
        verify_snapshot(snapshot)
    assert verify_snapshot(snapshot, require_current=False) is snapshot


def test_recovery_rejects_rate_rewrite_even_with_unchanged_source_bytes():
    *_, snapshot = _verified_snapshot()
    rewritten = replace(snapshot.rate_components[0], usd_per_unit="0")
    tampered = replace(snapshot, rate_components=(rewritten, *snapshot.rate_components[1:]))
    with pytest.raises(ValidationError):
        verify_snapshot(tampered, require_current=False)


@pytest.mark.parametrize("field,value", [("verdict", "FAIL"), ("route_independent", False),
                                        ("subject", "some/other-model"), ("verifier", "someone-else")])
def test_recovery_rechecks_what_the_verification_artifact_says(field, value):
    route, catalog, endpoints, profile, snapshot = _verified_snapshot()
    original_verification = _verification(snapshot)
    changed_verification = dict(original_verification, **{field: value})
    # Keep the profile's digest consistent with the changed artifact, the way a
    # forged snapshot would. Byte checks alone cannot see the semantic change.
    changed_profile = dict(json.loads(profile), verification_sha256=sha(json_bytes(changed_verification)))
    # Preserve the original quote prefix; only the recovery check is under test.
    tampered = _replace_sources(snapshot, catalog, endpoints, changed_profile, json_bytes(changed_verification))
    with pytest.raises(ValidationError):
        verify_snapshot(tampered, require_current=False)


def test_verified_profile_cannot_relabel_its_source_as_synthetic():
    route, catalog, endpoints, profile, snapshot = _verified_snapshot()
    # Only classification changes; the hash is deliberately left stale so the
    # positive control is that the classification is derived, not trusted.
    forged_snapshot = replace(snapshot, qualification="offline_fixture")
    with pytest.raises(ValidationError):
        verify_snapshot(forged_snapshot, require_current=False)


def test_forged_verified_admission_does_not_reach_transport(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    plan, ledger, admission, _ = verified.make_verified_case(root)
    monkeypatch.setenv(pa.CREDENTIAL_ENV, "not-a-real-key-test-only")
    # There must be no call into the network even if a bad admission is accepted;
    # replace the network seam so a regression is an error here, not a live send.
    def unexpected_send(*args, **kwargs):
        raise AssertionError("transport constructed for an unverified admission")
    monkeypatch.setattr(pa, "_transport", unexpected_send)
    forged = replace(admission, assignment_hash="0" * 64)
    with pytest.raises(ValidationError):
        __import__("asyncio").run(pa.execute_attempt(plan, ledger, forged, None))
    # Positive control: the exact same plan under the genuine admission still
    # passes admission before reaching the deliberately-failing transport seam.
    with pytest.raises(AssertionError, match="unverified admission"):
        __import__("asyncio").run(pa.execute_attempt(plan, ledger, admission, None))
    status = ledger.status()
    assert status["attempt_ids"] == []
    assert not (plan.evidence_root / "attempts" / plan.spec.attempt_id / "transport.json").exists()


def test_paid_dispatch_gate_is_still_closed():
    from measurement_contract import require_paid_dispatch
    with pytest.raises(ValueError, match="Paid dispatch disabled"):
        require_paid_dispatch()
