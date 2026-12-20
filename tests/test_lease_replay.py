"""A pod is never admitted under a cancelled reservation its lease key replays.

The app answers a replayed ``idempotency_key`` with the reservation it first
created for that key, *even once it is cancelled* (RESERVATION-API.md,
"Creating on-demand reservations").  The controller used to key every lease
ask by the pod UID alone, so a pod whose granted lease it had to give back
(a compensating cancel, after a budget race or a transient patch error) got
that same cancelled reservation back on its next attempt -- and was admitted
under it: tolerated, stamped ``res-<cancelled id>``, running with no live
guarantee and a preemption victim from its first tick.

Two changes close it, and both are pinned here:

- each ask carries its own key -- the pod UID, then ``<uid>.<n>`` once *n*
  reservations granted for the pod have been cancelled
  (``OnDemandCandidate.lease_key``), and the admission dry run's ``pod_uid``
  is that same key, as the contract requires;
- a granted answer that is not ``active`` is a stale replay: the pod is not
  admitted, and the next ask moves to a new key.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from app.controller import ControllerState, OnDemandCandidate
from app.reservation_client import AdmissionSelection, LeaseAttempt
from tests.conftest import (
    GPU_CLASS_ID,
    GPU_CLASS_LABEL,
    GROUP_NAME,
    USERNAME,
    make_config,
    reservation,
)


def _main(monkeypatch):
    monkeypatch.setenv("RESERVATION_API_URL", "http://localhost:9999")
    monkeypatch.setenv("RESERVATION_API_KEY", "test-key-replay")
    import app.main as main_module

    return main_module


def _pod(uid="uid-1"):
    """A pending pod the scheduler has turned away for want of a GPU."""
    return SimpleNamespace(
        metadata=SimpleNamespace(
            uid=uid, name="pod-1", namespace=USERNAME,
            annotations=None, labels={"gpu-class": GPU_CLASS_LABEL},
        ),
        status=SimpleNamespace(
            phase="Pending",
            conditions=[SimpleNamespace(
                type="PodScheduled", status="False", reason="Unschedulable",
                message="0/10 nodes are available: 5 Insufficient nvidia.com/gpu.",
            )],
        ),
        spec=SimpleNamespace(tolerations=[], containers=[], scheduling_gates=None),
    )


def _candidate(uid="uid-1", *, lease_attempt=0):
    now = datetime.now(timezone.utc)
    return OnDemandCandidate(
        pod_uid=uid, pod_name="pod-1", pod_namespace=USERNAME,
        gpu_class_label=GPU_CLASS_LABEL, gpu_requested=1,
        min_runtime_seconds=600, pod_created_at=now, next_attempt_at=now,
        usage_group=GROUP_NAME, lease_attempt=lease_attempt,
    )


def _lease(res_id=500, *, status="active"):
    now = datetime.now(timezone.utc)
    return reservation(
        res_id, start_utc=now, end_utc=now + timedelta(minutes=30),
        kind="on_demand", gpu_count=1, gpu_class_label=GPU_CLASS_LABEL,
        username=USERNAME, status=status, with_user=True,
    )


def _state():
    state = ControllerState()
    state.gpu_class_labels = {GPU_CLASS_ID: GPU_CLASS_LABEL}
    state.gpu_class_ids = {GPU_CLASS_LABEL: GPU_CLASS_ID}
    return state


class _Client:
    """Answers each create from *by_key* (keyed by idempotency key)."""

    def __init__(self, by_key, *, cancel_result=True, selection=None):
        self.by_key = by_key
        self.cancel_result = cancel_result
        self.selection = selection
        self.create_keys: list[str] = []
        self.cancels: list[tuple[int, str]] = []
        self.offered: list[list[str]] = []

    async def create_ondemand_reservation(self, req):
        self.create_keys.append(req.idempotency_key)
        lease = self.by_key.get(req.idempotency_key)
        if lease is None:
            return LeaseAttempt(status=409)
        return LeaseAttempt(reservation=lease, status=200)

    async def cancel_reservation(self, reservation_id, reason):
        self.cancels.append((reservation_id, reason))
        return self.cancel_result

    async def select_ondemand_admissions(self, req):
        self.offered.append([c.pod_uid for c in req.candidates])
        return self.selection


def _wire(monkeypatch, m, *, apply_error=None):
    """Stub the Kubernetes calls admission makes; record toleration patches."""
    patched: list[str] = []

    async def read_pod(name, namespace):
        return _pod()

    async def apply_toleration(name, namespace, pod, key, value, booking_reference):
        if apply_error is not None:
            raise apply_error
        patched.append(booking_reference)

    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(m, "read_pod", read_pod)
    monkeypatch.setattr(m, "apply_toleration", apply_toleration)
    monkeypatch.setattr(m, "annotate_runtime_guarantee", noop)
    monkeypatch.setattr(m, "emit_runtime_guaranteed_event", noop)
    return patched


class TestLeaseKey:
    def test_first_ask_is_keyed_by_the_pod_uid(self):
        assert _candidate(lease_attempt=0).lease_key == "uid-1"

    def test_later_asks_carry_the_attempt(self):
        assert _candidate(lease_attempt=2).lease_key == "uid-1.2"


class TestStaleReplay:
    def test_a_cancelled_replay_is_not_admitted(self, monkeypatch):
        m = _main(monkeypatch)
        patched = _wire(monkeypatch, m)
        state = _state()
        candidate = _candidate()
        client = _Client({"uid-1": _lease(500, status="cancelled")})

        done = asyncio.run(m._try_request_lease(
            state, client, make_config(), "uid-1", candidate,
        ))

        assert done is False
        assert patched == []                      # never tolerated
        assert "uid-1" not in state.occupancy.get(500, {})
        assert all(r.id != 500 for r in state.reservations)
        # The next ask moves to a key of its own, and soon: nothing is wrong
        # with the ask itself.
        assert candidate.lease_attempt == 1
        assert candidate.next_attempt_at - datetime.now(timezone.utc) < timedelta(minutes=2)

    def test_the_next_ask_uses_the_new_key_and_is_admitted(self, monkeypatch):
        m = _main(monkeypatch)
        patched = _wire(monkeypatch, m)
        state = _state()
        candidate = _candidate()
        client = _Client({
            "uid-1": _lease(500, status="cancelled"),
            "uid-1.1": _lease(501),
        })
        config = make_config()

        asyncio.run(m._try_request_lease(state, client, config, "uid-1", candidate))
        done = asyncio.run(m._try_request_lease(state, client, config, "uid-1", candidate))

        assert done is True
        assert client.create_keys == ["uid-1", "uid-1.1"]
        assert patched == ["res-501"]
        assert state.occupancy[501] == {"uid-1": 1}

    def test_a_replayed_live_lease_is_still_used(self, monkeypatch):
        # Idempotency's whole point: a retry that gets the same *active* lease
        # back is admitted under it rather than asking for another.
        m = _main(monkeypatch)
        patched = _wire(monkeypatch, m)
        state = _state()
        candidate = _candidate()
        client = _Client({"uid-1": _lease(500)})

        done = asyncio.run(m._try_request_lease(
            state, client, make_config(), "uid-1", candidate,
        ))

        assert done is True
        assert patched == ["res-500"]
        assert candidate.lease_attempt == 0


class TestCompensatingCancel:
    def test_a_cancel_that_lands_moves_the_key_on(self, monkeypatch):
        m = _main(monkeypatch)
        _wire(monkeypatch, m, apply_error=RuntimeError("patch refused"))
        state = _state()
        candidate = _candidate()
        client = _Client({"uid-1": _lease(500)}, cancel_result=True)

        done = asyncio.run(m._try_request_lease(
            state, client, make_config(), "uid-1", candidate,
        ))

        assert done is False
        assert client.cancels == [(500, "controller-revoked")]
        assert candidate.lease_attempt == 1
        assert candidate.lease_key == "uid-1.1"

    def test_a_cancel_that_fails_keeps_the_key(self, monkeypatch):
        # The lease is still live: replaying its key is how the next attempt
        # gets it back, rather than leaving it charged and unused.
        m = _main(monkeypatch)
        _wire(monkeypatch, m, apply_error=RuntimeError("patch refused"))
        state = _state()
        candidate = _candidate()
        client = _Client({"uid-1": _lease(500)}, cancel_result=False)

        asyncio.run(m._try_request_lease(
            state, client, make_config(), "uid-1", candidate,
        ))

        assert candidate.lease_attempt == 0
        assert candidate.lease_key == "uid-1"


class TestDelegatedBatch:
    def test_the_ask_carries_the_lease_key_and_its_grant_is_honoured(self, monkeypatch):
        m = _main(monkeypatch)
        patched = _wire(monkeypatch, m)
        state = _state()
        candidate = _candidate(lease_attempt=2)
        state.ondemand_candidates["uid-1"] = candidate
        client = _Client(
            {"uid-1.2": _lease(502)},
            selection=AdmissionSelection(granted=["uid-1.2"], withheld={}),
        )

        asyncio.run(m._run_ondemand_admission_once(
            state, client, make_config(ondemand_delegate_admission=True),
        ))

        assert client.offered == [["uid-1.2"]]
        assert client.create_keys == ["uid-1.2"]
        assert patched == ["res-502"]
        assert "uid-1" not in state.ondemand_candidates

    def test_a_grant_named_by_the_bare_pod_uid_is_not_one_it_was_offered(
        self, monkeypatch,
    ):
        # The app answers in the keys it was offered; a uid it was not offered
        # is ignored (_map_granted_uids), however much it resembles one.
        m = _main(monkeypatch)
        patched = _wire(monkeypatch, m)
        state = _state()
        state.ondemand_candidates["uid-1"] = _candidate(lease_attempt=1)
        client = _Client(
            {"uid-1": _lease(500), "uid-1.1": _lease(501)},
            selection=AdmissionSelection(granted=["uid-1"], withheld={}),
        )

        asyncio.run(m._run_ondemand_admission_once(
            state, client, make_config(ondemand_delegate_admission=True),
        ))

        assert client.create_keys == []
        assert patched == []
