"""GPU Reservation Kubernetes Controller — entry point.

Starts five background asyncio tasks inside a FastAPI lifespan:

1. reservation_fetch_loop  — periodically refreshes the reservation list
2. pod_watch_loop          — streams pod events and updates the work queue
3. queue_processor_loop    — applies tolerations when reservation windows open
4. preemption_loop         — recovers capacity from overstaying pods near a
                              reservation boundary (demand-driven preemption)
5. capacity_audit_loop     — reconciles app-side vs physical GPU capacity

Additionally, when a pod is detected arriving *inside* an already-open
reservation window (e.g. a JupyterHub notebook pod), the pod-watch loop
bypasses the queue-processor polling interval (QUEUE_PROCESSOR_INTERVAL,
default 300 s) and attempts to apply the toleration immediately, minimising
scheduler delay for the user.

With JOB_ADMISSION_ENABLED, two more admit Kubernetes Jobs as a whole:
job_watch_loop streams the Jobs labelled galends/admission-mode, and
job_admission_loop unsuspends each once every pod it runs at once is covered
by one reservation (and suspends and requeues one whose pods did not all
start in time).

A further task, lease_guard_loop, runs unless SINGLETON_LEASE_ENABLED is off:
it holds a coordination Lease so a *second* controller instance refuses to
run (two would issue duplicate toleration patches).  This is a
duplicate-instance guard, not leader election — there is no waiting to take
over — and it fails open if coordination.k8s.io is unreachable.

Every task is supervised (``_on_task_done``): an unhandled exception is
logged CRITICAL and recorded in ``_task_health``, and GET /health — the
liveness, readiness, and container health probe — turns 503 so Kubernetes
restarts the pod (in-memory state rebuilds on startup by design; there is
deliberately no in-process task restart).
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import secrets
import socket
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import (
    AsyncIterator, Awaitable, Callable, Iterable, Mapping, NamedTuple, Optional, Sequence,
)

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse

from . import trace
from .config import Config, timezone_label
from .log_fields import changes, kv, scrub
from .controller import (
    PENDING_TOPIC_ANNOTATIONS,
    PENDING_TOPIC_HOLD,
    TOLERATION_KEY,
    BoundaryPreemptionNeed,
    CapacityDiff,
    ControllerState,
    GuaranteeStatus,
    LimitExcess,
    NearMiss,
    OnDemandCandidate,
    OnDemandGate,
    PodRuntimeView,
    PreemptionForecast,
    QueueEntry,
    TerminationWarning,
    GpuPod,
    HeldJobPod,
    JobPlan,
    ManagedJob,
    JOB_PROBLEM_BAD_DURATION,
    JOB_PROBLEM_BAD_RESERVATION_ID,
    JOB_PROBLEM_NO_DURATION,
    JOB_PROBLEM_NO_GPU_CLASS,
    JOB_PROBLEM_NO_GPUS,
    JOB_PROBLEM_NO_GROUP,
    JOB_PROBLEM_NO_PODS,
    JOB_PROBLEM_NO_RESERVATION_ID,
    JOB_PROBLEM_ON_DEMAND_DISABLED,
    JOB_PROBLEM_UNKNOWN_MODE,
    apply_push_to_active,
    build_preemption_plan,
    canceller_description,
    capacity_frees_up,
    format_quantity,
    gang_slots,
    gang_slots_lost_to_claims,
    gpu_capacity_by_class,
    gpu_pod_record,
    most_if_none_fits,
    node_counts_by_class,
    owned_by,
    per_gpu_limit_excess,
    placement_nodes,
    placement_stall_reason,
    reconcile_capacity,
    select_victims_locally,
    slot_end,
    slot_start,
)
from .k8s_client import (
    ADMITTED_AT,
    ANNOTATION_IGNORED_REASON,
    BOOKING_REFERENCE_ANNOTATION,
    EXCEEDS_NODE_SIZE_REASON,
    EXCEEDS_PER_GPU_LIMIT_REASON,
    JOB_ADMISSION_ATTEMPT_ANNOTATION,
    JOB_ADMISSION_MODES,
    JOB_ADMISSION_MODE_LABEL,
    JOB_ADMITTED_REASON,
    JOB_CONFLICT_REASON,
    JOB_DOES_NOT_FIT_REASON,
    JOB_HELD_REASON,
    JOB_HOLD_ANNOTATION,
    JOB_HOLD_CONFLICT,
    JOB_HOLD_PAUSE,
    JOB_IGNORED_REASON,
    JOB_MODE_ON_DEMAND,
    JOB_MODE_RESERVATION,
    JOB_MODE_RESERVATION_ID,
    JOB_NOT_ADMISSIBLE_REASON,
    JOB_RESERVATION_ID_ANNOTATION,
    JOB_STARTED_AT_ANNOTATION,
    JOB_SUSPENDED_REASON,
    RESERVATION_TOO_SHORT_REASON,
    RESERVATION_UNAVAILABLE_REASON,
    JobWatcher,
    LEASE_NAME,
    LEASE_REJECTED_REASON,
    MIN_RUNTIME_ANNOTATION,
    NO_MATCHING_NODE_REASON,
    NO_GPU_REQUEST_REASON,
    NO_RESERVATION_REASON,
    PER_GPU_LIMIT_KEYS,
    RESERVATION_FULL_REASON,
    RESERVATION_TOO_SMALL_REASON,
    RUNTIME_GUARANTEE_ANNOTATION,
    RUNTIME_GUARANTEE_VALUES,
    TERMINAL_PHASES,
    UNKNOWN_GPU_CLASS_REASON,
    USAGE_GROUP_ANNOTATION,
    WAITING_FOR_CAPACITY_REASON,
    WAITING_FOR_NODE_REASON,
    WAITING_FOR_RESERVATION_REASON,
    AnnotationProblem,
    NodePlacement,
    PodWatcher,
    ReservationFacts,
    acquire_singleton_lease,
    annotate_guarantee_status,
    annotate_reservation_facts,
    annotate_runtime_guarantee,
    annotate_termination_warning,
    apply_toleration,
    clear_termination_warning,
    delete_pod,
    emit_admission_paused_event,
    emit_lease_denied_event,
    emit_overstay_relinked_event,
    emit_reservation_relinked_event,
    emit_pending_pod_event,
    emit_preempted_event,
    emit_reservation_cancelled_event,
    emit_reservation_reassigned_event,
    emit_best_effort_admitted_event,
    emit_runtime_guaranteed_event,
    get_job_admission_attempt,
    get_job_annotation,
    get_job_galends_annotations,
    get_job_min_runtime_seconds,
    get_job_pod_target,
    get_job_reservation_id,
    annotate_job,
    get_owner_job_ref,
    get_owner_job_uid,
    get_template_gpu_count,
    get_job_hold,
    is_conflict,
    job_is_finished,
    job_is_suspended,
    lookup_job,
    job_managed_elsewhere,
    list_admission_jobs,
    patch_job_admission,
    read_job,
    get_pod_annotation_problems,
    get_pod_booking_reference,
    get_pod_cpu_memory_requests,
    get_pod_creation_timestamp,
    get_pod_galends_annotations,
    get_pod_gpu_count,
    get_pod_guarantee_status,
    get_pod_min_runtime_seconds,
    get_pod_node_placement,
    get_pod_runtime_guarantee_request,
    get_pod_phase,
    get_pod_requests,
    get_pod_usage_group,
    get_unschedulable_message,
    init_k8s,
    is_gpu_gated_pending,
    is_terminal_phase,
    local_display,
    make_booking_reference,
    parse_booking_reference,
    pod_has_toleration,
    read_pod,
    remove_scheduling_gate,
    renew_singleton_lease,
    set_display_timezone,
    snapshot_node_gpu_capacity,
    snapshot_node_gpu_inventory,
    snapshot_tolerated_pods,
    utc_iso,
)
from .reservation_client import (
    CAPACITY_DENIAL_CODES,
    LEASE_DENIED_STATUS,
    LEASE_NOT_FOUND_STATUS,
    AdmissionWithheld,
    LeaseAttempt,
    ReservationClient,
)
from .schemas import (
    ForecastBucket,
    ForecastClassSummary,
    ForecastPod,
    ForecastPodBucket,
    BestEffortReservationRequest,
    OnDemandAdmissionCandidate,
    OnDemandAdmissionRequest,
    OnDemandReservationRequest,
    OverstayReportRequest,
    PreemptionCandidate,
    PreemptionRiskForecastResponse,
    PreemptionSelectionRequest,
    ReservationPushRequest,
    ReservationPushResponse,
    ReservationResponse,
)

class _TraceContextFilter(logging.Filter):
    """Stamp the in-scope trace id onto every LogRecord.

    Stamping happens at emit time, so a record captured mid-operation carries
    the trace that was in force then, not whatever is current when it is
    formatted.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.req_trace = trace.current()  # type: ignore[attr-defined]
        return True


logging.basicConfig(
    # ``actor=`` is rendered here rather than at each call site because it is
    # constant: unlike the app, this daemon has exactly one principal. Emitting
    # it anyway means a line from either side of the pair parses under the one
    # ``key=value`` grammar (see docs/LOG-FIELDS.md).
    #
    # ``trace=`` is the unit-of-work id (see app/trace.py) — one per fetch cycle,
    # queue tick, sweep, admission batch or pod event, propagated to the app over
    # ``X-Client-Trace`` so both sides of an operation share it. "-" when no unit
    # of work is in scope.
    format=(
        "%(asctime)s %(levelname)-8s %(name)s: "
        "actor=controller trace=%(req_trace)s %(message)s"
    ),
)
_trace_filter = _TraceContextFilter()
for _handler in logging.root.handlers:
    _handler.addFilter(_trace_filter)
log = logging.getLogger(__name__)


# Third-party client libraries whose verbose output is wire-level tracing, not
# controller behaviour: ``kubernetes.client.rest`` dumps whole response bodies at
# DEBUG, ``urllib3`` / ``httpcore`` log every connection and request, and
# ``httpx`` logs one ``HTTP Request:`` line per call even at INFO.
_LIBRARY_LOGGERS = ("httpx", "httpcore", "urllib3", "kubernetes")


def _configure_logging(config: Config) -> None:
    """Apply the configured log levels (LOG_LEVEL via Config, CODE-REVIEW H1).

    Keeps all environment parsing in ``config.py`` — ``main.py`` no longer reads
    ``os.environ`` directly.

    The client libraries get ``LIBRARY_LOG_LEVEL`` instead of inheriting the
    root level, so ``LOG_LEVEL=DEBUG`` shows the controller's own DEBUG events
    without the raw API traces underneath them.  It can only make them quieter:
    the effective level is the stricter of the two, so ``LOG_LEVEL`` stays the
    ceiling on verbosity and ``LOG_LEVEL=ERROR`` still silences library warnings.
    """
    root = logging.getLogger()
    root.setLevel(config.log_level.upper())
    library_level = max(
        root.getEffectiveLevel(),
        logging.getLevelNamesMapping()[config.library_log_level],
    )
    for name in _LIBRARY_LOGGERS:
        logging.getLogger(name).setLevel(library_level)


# Retry backoff shared by both admission paths (CODE-REVIEW D1e).  The jittered
# range is used when a placement attempt fails for budget/transient reasons; the
# short retry is used when a pod's scheduling state is not yet knowable and we
# want to look again promptly (well within one QUEUE_PROCESSOR_INTERVAL tick).
RETRY_JITTER_RANGE = (120, 300)
SHORT_RETRY_SECONDS = 30

# Backoff for a lease failure that waiting cannot fix (a 4xx that is not 409).
# Doubles per consecutive failure from the ordinary denial floor up to the cap,
# so a deployment with a read-only service key settles at one attempt per half
# hour per pod instead of one every 2-5 min forever.
ERROR_RETRY_CAP_SECONDS = 1800


def _jittered_retry_at(now: datetime) -> datetime:
    """Return *now* pushed forward by a random 2–5 min backoff."""
    return now + timedelta(seconds=random.randint(*RETRY_JITTER_RANGE))


def _error_retry_at(now: datetime, failures: int) -> datetime:
    """Return *now* pushed forward by an exponential backoff for *failures*.

    Starts at the ordinary jittered denial delay and doubles per consecutive
    non-retryable failure, capped at ``ERROR_RETRY_CAP_SECONDS``.  The jitter is
    kept so a class-wide fault (every pod holding the same bad credential) does
    not resynchronise every candidate onto the same instant.
    """
    base = random.randint(*RETRY_JITTER_RANGE)
    delay = min(base * (2 ** max(0, failures - 1)), ERROR_RETRY_CAP_SECONDS)
    return now + timedelta(seconds=delay)


def _denial_retry_at(now: datetime, not_before: Optional[datetime]) -> datetime:
    """Return when to retry a contended lease denial.

    The ordinary 2–5 min jittered delay -- unless the app said when the denial
    clears (the envelope's ``not_before``: a budget window's end, a group's
    ``valid_from``), in which case polling toward that instant is wasted, so the
    retry waits for it.  Capped at ``ERROR_RETRY_CAP_SECONDS`` rather than
    sleeping days: the instant is advisory and can clear sooner (a cancellation
    frees budget), and a pod should not sit a week behind a stale estimate.
    """
    retry_at = _jittered_retry_at(now)
    if not_before is not None:
        capped = min(not_before, now + timedelta(seconds=ERROR_RETRY_CAP_SECONDS))
        retry_at = max(retry_at, capped)
    return retry_at


def _short_retry_at(now: datetime) -> datetime:
    """Return *now* pushed forward by the short (30 s) retry interval."""
    return now + timedelta(seconds=SHORT_RETRY_SECONDS)


# ---------------------------------------------------------------------------
# Background-task supervision
# ---------------------------------------------------------------------------


class TaskHealth:
    """Names of critical background tasks that have died, for GET /health.

    Module-level rather than ``app.state`` so ``health()`` stays a zero-arg
    handler directly callable in tests, matching the codebase's
    monkeypatch-a-module-global seam convention.  One process, one instance;
    ``lifespan`` resets it at startup so repeated ``TestClient`` uses of the
    module-level ``app`` stay isolated.
    """

    def __init__(self) -> None:
        self.dead: dict[str, str] = {}  # task name -> "ExceptionType: message"

    def mark_dead(self, name: str, exc: BaseException) -> None:
        self.dead[name] = f"{type(exc).__name__}: {exc}"

    def reset(self) -> None:
        self.dead.clear()

    @property
    def ok(self) -> bool:
        return not self.dead


_task_health = TaskHealth()

# Singleton-lease timings.  A 60 s duration renewed every 20 s tolerates two
# consecutive failed renewals before any observer can consider us expired.
LEASE_DURATION_SECONDS = 60
LEASE_RENEW_INTERVAL_SECONDS = 20


def _terminate_process() -> None:
    """Exit immediately, non-zero, so the kubelet restarts (or backs off).

    ``os._exit`` skips atexit handlers deliberately: the CRITICAL line
    explaining why is already flushed (logging's StreamHandler flushes per
    record), and a controller that has lost the singleton lease must stop
    patching pods *now*, not after a graceful unwind.  Single seam so tests
    can monkeypatch it.
    """
    os._exit(1)


def _lease_namespace(config: Config) -> str:
    """Namespace the singleton Lease lives in.

    POD_NAMESPACE (downward API) in-cluster; otherwise the service-account
    namespace file; otherwise "default" for out-of-cluster development.  The
    runtime fallbacks live here rather than in Config, which stays
    environment-only.
    """
    if config.pod_namespace:
        return config.pod_namespace
    try:
        with open(
            "/var/run/secrets/kubernetes.io/serviceaccount/namespace",
            encoding="utf-8",
        ) as handle:
            return handle.read().strip() or "default"
    except OSError:
        return "default"


def _lease_holder(config: Config) -> str:
    """Identity claimed in the Lease — the pod name, else the hostname."""
    return config.pod_name or socket.gethostname()


def _on_task_done(task: asyncio.Task) -> None:
    """Done-callback for every background task: make an unexpected death loud.

    Without this a crashed loop logs nothing at all — the ``tasks`` list holds
    a strong reference (so the "exception was never retrieved" warning never
    fires) and shutdown's ``gather(return_exceptions=True)`` discards it.  A
    clean return is *not* marked dead: the loops are ``while True`` and cannot
    return in production, and test harnesses stub them with no-op coroutines.
    """
    if task.cancelled():
        return  # normal shutdown path
    exc = task.exception()
    if exc is None:
        return
    _task_health.mark_dead(task.get_name(), exc)
    # exc_info takes the instance: a done-callback has no active exception
    # context for exc_info=True to pick up.
    log.critical("%s", kv(event="task.crashed", task=task.get_name(), err=exc), exc_info=exc)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


class GpuClassMaps(NamedTuple):
    """The three per-class lookup maps a reconcile installs together.

    Resolved *outside* ``reservation_lock`` and handed in, so the HTTP round
    trips that build them do not serialise against the inbound push endpoint.
    """

    labels: dict[int, str]   # gpu_class_id → label_value
    ids: dict[str, int]      # label_value → gpu_class_id
    capacity: dict[str, int]  # label_value → app-side GPU count (audit input)
    # Whether ``ids`` is the app's whole class list: built from a successful
    # bulk GET /api/gpu-classes, now or on an earlier cycle.  A map resolved
    # only through the per-id fallback holds just the classes some reservation
    # happened to name, which cannot say a label is *unknown* to the app.
    complete: bool = False


async def _resolve_gpu_class_maps(
    client: ReservationClient,
    class_ids: set[int],
    prior: GpuClassMaps,
) -> GpuClassMaps:
    """Build the GPU-class lookup maps, doing every HTTP call here.

    Split out of ``_reconcile_after_reservation_change`` so it can run **before**
    the reservation lock is taken.  It reads no shared state — *prior* is a copy
    the caller passes for the bulk-fetch-failure path — which is what makes the
    hoist safe.

    That matters because in steady state the reconcile evicts nothing (both
    handlers are conditional), so this was the *only* thing the lock was held
    across: one 15 s-timeout bulk fetch plus a 10 s per-id fallback for each
    unresolved class, on every cycle, blocking any push that arrived meanwhile.
    """
    # A failed bulk fetch keeps the previous cycle's maps rather than losing all
    # label resolution.
    gpu_classes = await client.fetch_gpu_classes()
    if gpu_classes is not None:
        new_labels: dict[int, str] = {}
        new_ids: dict[str, int] = {}
        new_capacity: dict[str, int] = {}
        for gc in gpu_classes:
            if gc.label_value:
                new_labels[gc.id] = gc.label_value
                new_ids[gc.label_value] = gc.id
                # App-side GPU count for the hourly capacity audit: the
                # override-resolved count the app actually admits against, not
                # the configured default.  Recorded only when known (see
                # GpuClassDetail.audit_gpus).
                if gc.audit_gpus is not None:
                    new_capacity[gc.label_value] = gc.audit_gpus
    else:
        new_labels = dict(prior.labels)
        new_ids = dict(prior.ids)
        new_capacity = dict(prior.capacity)
    complete = gpu_classes is not None or prior.complete

    # Fallback: resolve any class the bulk list didn't cover (e.g. one created
    # since the last successful fetch, or referenced by a pushed reservation
    # whose id we have not seen).
    for cid in class_ids:
        if cid in new_labels:
            continue
        gpu_class = await client.fetch_gpu_class(cid)
        if gpu_class and gpu_class.label_value:
            new_labels[cid] = gpu_class.label_value
            new_ids[gpu_class.label_value] = cid
            if gpu_class.audit_gpus is not None:
                new_capacity[gpu_class.label_value] = gpu_class.audit_gpus
            log.info("%s", kv(event="class.resolved", cid=cid, class_=gpu_class.name, clabel=gpu_class.label_value))
        else:
            log.warning("%s", kv(
                event="class.unresolvable", cid=cid, reason="no_label_value",
            ))

    return GpuClassMaps(new_labels, new_ids, new_capacity, complete)


async def _reconcile_after_reservation_change(
    state: ControllerState,
    client: ReservationClient,
    config: Config,
    active_reservations: list[ReservationResponse],
    cancelled_in_window: list[ReservationResponse],
    owner_changes: list[tuple[ReservationResponse, str]],
    now: datetime,
    gpu_class_maps: GpuClassMaps,
) -> list[_PodEviction]:
    """Apply a new active reservation set and run the reconciliation tail.

    Shared by the periodic fetch loop (which supplies a full snapshot) and the
    inbound push endpoint (which supplies a partial delta merged into the current
    set).  Installs the *gpu_class_maps* the caller resolved, assigns the new
    reservation list, reconciles the task queue, and evicts pods for any
    in-window cancellations or owner changes (adoption).

    The caller must already hold ``state.reservation_lock`` and must have computed
    *cancelled_in_window* and *owner_changes* against the OLD reservation set (both
    detectors compare the incoming entries with ``state.reservations`` before it is
    replaced here).  It must **also** have resolved *gpu_class_maps* before taking
    the lock (``_resolve_gpu_class_maps``) — that is the one part of this tail
    that needs the network, and holding the lock across it is what made the push
    endpoint wait out a whole fetch cycle.
    """
    state.require_reservation_lock("_reconcile_after_reservation_change")

    # Everything from here to reconcile_queue() is synchronous: on a cycle with
    # no evictions — the overwhelming majority — the whole critical section is
    # await-free.
    state.reservations = active_reservations
    state.gpu_class_labels = gpu_class_maps.labels
    state.gpu_class_ids = gpu_class_maps.ids
    state.gpu_class_capacity = gpu_class_maps.capacity
    state.gpu_classes_known = gpu_class_maps.complete

    # Drop / re-match queue entries whose reservation was cancelled.
    state.reconcile_queue()
    # Occupancy is rebuilt from a live cluster snapshot each queue-processor
    # tick (reconcile_occupancy), so no reservation-driven prune is needed here.
    # A booking made, cancelled or changed may be what a waiting Job needed.
    state.job_wakeup.set()

    if not (cancelled_in_window or owner_changes):
        # The common case: nothing to evict, so the whole critical section was
        # the synchronous block above.
        return []

    # One snapshot serves both planners, taken lazily — we only know whether it
    # is needed after detection, and detection happens under the lock.
    pod_snapshot = await _snapshot_pods_for_eviction(config)

    evictions: list[_PodEviction] = []
    # Mid-window cancellations: re-link each admitted pod onto another open
    # booking its user holds where possible (the Continue/supersede flow),
    # evicting only the pods with nowhere to go.
    if cancelled_in_window:
        evictions += await _plan_cancelled_reservations(
            state, config, cancelled_in_window, now, pod_snapshot
        )

    # Owner changes (adoption): evict the prior owner's admitted pod so the new
    # owner can claim the still-active reservation.
    if owner_changes:
        evictions += _plan_owner_changes(state, owner_changes, pod_snapshot)

    return evictions


async def _refresh_reservations(
    state: ControllerState, client: ReservationClient, config: Config
) -> None:
    """Fetch the current reservation list and update shared state.

    Pulls the full ``status=all`` reservation set and resolves the GPU-class
    maps — both network round trips, both **outside** ``reservation_lock`` — then
    hands the results to ``_reconcile_after_reservation_change`` under the lock
    to apply them and run the reconciliation tail.
    """
    all_reservations = await client.fetch_reservations()
    active_reservations = [r for r in all_reservations if r.status == "active"]

    # Resolved before the lock: this is HTTP, and a push arriving mid-fetch used
    # to wait it out.  Reading the prior maps here is safe because they are only
    # a fallback for a failed bulk fetch, and the three are replaced together
    # under the lock below (last writer wins on the whole map — the same
    # granularity as before).
    gpu_class_maps = await _resolve_gpu_class_maps(
        client,
        {r.gpu_class_id for r in active_reservations},
        GpuClassMaps(
            dict(state.gpu_class_labels),
            dict(state.gpu_class_ids),
            dict(state.gpu_class_capacity),
            state.gpu_classes_known,
        ),
    )

    now = datetime.now(timezone.utc)
    async with state.reservation_lock:
        # Detect reservations cancelled mid-window or reassigned to a new owner
        # before overwriting the state (both compare against the old owner set).
        cancelled_in_window = state.detect_cancelled_in_window(all_reservations, now)
        owner_changes = state.detect_owner_changed_in_window(all_reservations, now)
        # Bridge the grant-vs-snapshot race: keep our own recently-granted
        # on-demand leases the app has not surfaced in this snapshot yet, so a
        # live lease's pod is not dropped to guarantee_end=None and wrongly
        # preempted (see ControllerState.preserve_local_ondemand_leases).  These
        # ids are absent from the fetch, so they never collide with the active
        # subset, the cancellation detector, or the owner-change detector.
        preserved = state.preserve_local_ondemand_leases(all_reservations, now)
        if preserved:
            log.info("%s", kv(
                event="lease.preserved", count=len(preserved),
                ids=[r.id for r in preserved], reason="absent_from_fetch_snapshot",
            ))
        evictions = await _reconcile_after_reservation_change(
            state,
            client,
            config,
            active_reservations + preserved,
            cancelled_in_window,
            owner_changes,
            now,
            gpu_class_maps,
        )
        # Only a full fetch can vouch for the whole reservation list: a push
        # is a delta, and before the first fetch lands the list is merely empty.
        state.reservations_known = True

    # Deleting pods is per-pod Kubernetes I/O over shared-state-free data, so it
    # runs with the lock released.
    await _execute_evictions(state, evictions, client=client, config=config)


# ---------------------------------------------------------------------------
# Cancellation and owner-change handlers
#
# Each is split "plan under the lock / execute outside it".  The planning half
# reads the merged reservation set and re-homes occupancy, so it must be atomic
# with the replace; the execution half is per-pod Kubernetes I/O that reads no
# shared state, and holding the lock across it made every eviction a serialising
# event for the push endpoint.
# ---------------------------------------------------------------------------


class _PodEviction(NamedTuple):
    """One pod to evict, and everything the execution half needs to do it."""

    pod: "ToleratedPodInfo"
    reason: str            # human-readable, rendered into the Kubernetes event
    event_reason: str      # the event's `reason` field, for failure logging
    emit: Callable         # emit_reservation_{cancelled,reassigned}_event


async def _snapshot_pods_for_eviction(config: Config) -> list:
    """One tolerated-pod snapshot, shared by both eviction planners.

    Taken lazily — only when a reconcile actually has something to evict.  A
    speculative LIST on every push would add latency to exactly the path this
    change exists to make fast.

    required_group_label must be passed: without it every ToleratedPodInfo
    carries group_label=None, `_group_ok` then rejects every reservation while
    the feature is enabled, and the adoption re-link can never find a booking to
    carry the pod onto.  default_usage_group rides along for the same reason: a
    pod admitted under the default group must read back carrying it.
    """
    try:
        return await snapshot_tolerated_pods(
            TOLERATION_KEY, config.required_group_label, config.default_usage_group
        )
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "%s", kv(event="evict.snapshot_failed", target="pods", err=exc),
            exc_info=True,
        )
        return []


async def _plan_cancelled_reservations(
    state: ControllerState,
    config: Config,
    cancelled_in_window: list[ReservationResponse],
    now: datetime,
    pod_snapshot: list,
) -> list[_PodEviction]:
    """Re-link what can be rescued; return what still has to be evicted.

    For each in-window cancelled reservation (already carrying canceller info
    from the ``status=all`` fetch):
    1. Filter the snapshot to pods admitted under this reservation.
    2. **Adoption first** (``POD_ADOPTION_ENABLED``): a cancelled reservation's
       pod is by definition past its guarantee, so ``_adopt_pods`` re-links it
       onto another currently-open booking its user holds with spare budget —
       this is what carries a running job forward when the app supersedes its
       source via ``POST /api/reservations/{id}/continue`` (the new booking
       arrives in the same push/fetch as the ``superseded`` cancellation), and
       it matches the lazy re-link the next queue tick would do anyway, minus
       the eviction race.  The caller has already replaced
       ``state.reservations`` with the merged set, so the follow-on booking is
       visible to ``find_open_booking_for``.
    3. Everything not rescued is returned for the caller to evict once the lock
       is released.

    The caller must hold ``state.reservation_lock``: step 2 reads the merged
    ``state.reservations`` and mutates occupancy, so a concurrent fetch's
    wholesale replace landing mid-adoption would re-link a pod onto a booking
    that is no longer in the set.  This half is therefore *not* await-free —
    ``_adopt_pods`` patches each rescued pod — which is why lifting adoption's
    I/O is named as follow-up work rather than claimed as done.
    """
    state.require_reservation_lock("_plan_cancelled_reservations")
    evictions: list[_PodEviction] = []

    for cancelled_res in cancelled_in_window:
        cancelled_by_desc = canceller_description(cancelled_res)

        pods_for_res = [p for p in pod_snapshot if p.reservation_id == cancelled_res.id]

        if pods_for_res and config.pod_adoption_enabled and state.jobs:
            # A managed Job's pods move together, onto a booking that takes
            # the whole Job, before any pod is adopted on its own.
            job_views = [_pod_view(p) for p in pods_for_res]
            moved = await _adopt_jobs(
                state, config, job_views, now, cause="replaced",
                reservation_ids={cancelled_res.id},
            )
            if moved:
                log.info("%s", kv(
                    event="cancel.pods_relinked", rid=cancelled_res.id, count=len(moved),
                ))
                pods_for_res = [p for p in pods_for_res if p.uid not in moved]

        if pods_for_res and config.pod_adoption_enabled:
            views = [_pod_view(p) for p in pods_for_res]
            await _adopt_pods(state, config, views, now, cause="replaced")
            adopted_uids = {
                v.uid for v in views if v.reservation_id != cancelled_res.id
            }
            if adopted_uids:
                log.info("%s", kv(
                    event="cancel.pods_relinked", rid=cancelled_res.id,
                    count=len(adopted_uids),
                ))
                pods_for_res = [p for p in pods_for_res if p.uid not in adopted_uids]

        if pods_for_res:
            log.info("%s", kv(
                event="cancel.evicting", rid=cancelled_res.id,
                count=len(pods_for_res), detail=cancelled_by_desc,
            ))
        evictions.extend(
            _PodEviction(
                pod=pod_info,
                reason=cancelled_by_desc,
                event_reason="ReservationCancelled",
                emit=emit_reservation_cancelled_event,
            )
            for pod_info in pods_for_res
        )

    return evictions


def _plan_owner_changes(
    state: ControllerState,
    owner_changes: list[tuple[ReservationResponse, str]],
    pod_snapshot: list,
) -> list[_PodEviction]:
    """Return the prior owner's admitted pods for each reassigned reservation.

    For each in-progress reservation whose owner changed (adoption), the pod
    already admitted under it lives in the *prior* owner's namespace and can no
    longer be legitimately matched to the reservation.  Pods are filtered by
    reservation id **and** the prior owner's namespace (the ``namespace ==
    prior_username`` guard ensures a pod the new owner may already have had
    admitted is never touched), then handed back for the caller to evict once
    the lock is released.

    Unlike cancellation, the reservation stays active; it simply changes hands.

    The caller must hold ``state.reservation_lock``.  Unlike its cancellation
    sibling this planner reads ``state.reservations`` not at all and is entirely
    pure — the requirement is a **consistency choice**, not a data dependency: it
    runs as one step of a reconcile that must appear atomic, and a caller that
    could reach it without the lock would be a caller in the wrong place.
    """
    state.require_reservation_lock("_plan_owner_changes")
    evictions: list[_PodEviction] = []

    for res, prior_username in owner_changes:
        new_owner = res.user.username if res.user else "another user"
        new_owner_desc = f"to {new_owner}"

        pods_for_res = [
            p
            for p in pod_snapshot
            if p.reservation_id == res.id and p.namespace == prior_username
        ]
        if pods_for_res:
            log.info("%s", kv(
                event="owner_change.evicting", rid=res.id, count=len(pods_for_res),
                detail=new_owner_desc, **{"old.user": prior_username},
            ))
        evictions.extend(
            _PodEviction(
                pod=pod_info,
                reason=new_owner_desc,
                event_reason="ReservationReassigned",
                emit=emit_reservation_reassigned_event,
            )
            for pod_info in pods_for_res
        )

    return evictions


async def _execute_evictions(
    state: ControllerState,
    evictions: list[_PodEviction],
    *,
    client: Optional[ReservationClient] = None,
    config: Optional[Config] = None,
) -> None:
    """Emit an event on each doomed pod and delete it — **outside** the lock.

    Reads no shared state.  ``release_pod`` is a synchronous occupancy edit
    keyed by pod uid, and occupancy is rebuilt wholesale from a live cluster
    snapshot every queue-processor tick, so a release lost to a crash here
    self-heals within one tick.

    Deliberately keeps ``release_pod`` *inside* the delete ``try``: a failed
    delete must leave occupancy alone, or the controller would believe capacity
    was freed while the pod is still holding GPUs.
    """
    suspended_jobs: set[str] = set()
    for eviction in evictions:
        pod_info = eviction.pod
        job = state.managed_job(getattr(pod_info, "job_uid", None))
        if job is not None and client is not None and config is not None:
            # A managed Job's pods are stopped together, by suspending it --
            # once, however many of its pods are listed.
            if job.uid not in suspended_jobs:
                suspended_jobs.add(job.uid)
                await _release_job(
                    state, client, config, job, reason="reservation_lost",
                    now=datetime.now(timezone.utc),
                    message=(
                        f"Suspended: the GPU reservation it ran under is no longer "
                        f"its to use -- {scrub(eviction.reason)}. It will be "
                        f"admitted again when its GPUs can be covered."
                    ),
                )
            continue
        # Emit event before deletion so the event record survives.
        try:
            pod_obj = await read_pod(pod_info.name, pod_info.namespace)
            await eviction.emit(
                pod_obj, pod_info.name, pod_info.namespace, eviction.reason
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("%s", kv(
                event="k8s.event_failed", ns=pod_info.namespace, pod=pod_info.name,
                reason=eviction.event_reason, err=exc,
            ))
        try:
            await delete_pod(pod_info.name, pod_info.namespace)
            state.release_pod(pod_info.uid)
        except Exception as exc:  # noqa: BLE001
            log.warning("%s", kv(
                event="pod.delete_failed", ns=pod_info.namespace,
                pod=pod_info.name, err=exc,
            ))


# ---------------------------------------------------------------------------
# Toleration applicator (shared by the queue processor and the fast path)
# ---------------------------------------------------------------------------


def _reservation_facts(reservation: ReservationResponse) -> ReservationFacts:
    """Digest *reservation* into the plain fields stamped onto an admitted pod.

    Keeps ``k8s_client`` free of the Pydantic response models, the mirror of the
    ``PodRuntimeView`` digest that keeps ``controller`` free of Kubernetes
    shapes.  The window goes through ``slot_start``/``slot_end`` so these stamps
    cannot disagree with the window arithmetic every other consumer uses.
    """
    return ReservationFacts(
        kind=reservation.kind,
        start_utc=slot_start(reservation),
        end_utc=slot_end(reservation),
        gpu_count=reservation.gpu_count,
        gpu_class_name=reservation.gpu_class.name,
    )


async def _record_guarantee(
    pod_name: str,
    namespace: str,
    fresh_pod,
    guaranteed_until: datetime,
    now: datetime,
    reservation: ReservationResponse,
    *,
    first_admission: bool = False,
) -> None:
    """Annotate the pod with its runtime guarantee and emit a RuntimeGuaranteed Event.

    Callers compute *guaranteed_until* by chaining back-to-back windows
    (``compute_guaranteed_until``).  This sets no Kubernetes enforcement — no
    ``spec.activeDeadlineSeconds`` is patched, so a pod may run past its
    guarantee freely.  Demand-driven preemption recovers capacity from an
    overstaying pod only when needed (see ``preemption_loop``), deciding by
    recomputing the guarantee live from reservation state
    (``ControllerState.guarantee_end``) — never by reading these annotations
    back.

    *reservation* is the one the pod is now linked to; its descriptive facts ride
    the same patch as the guarantee (no extra API call).  This runs again on every
    re-link (adoption, lease-to-booking merge), which is what keeps those facts
    describing the pod's *current* reservation rather than a retired one.
    *first_admission* distinguishes those re-links from a genuine admission: only
    the latter stamps ``galends/admitted-at``, so a re-link cannot restart a
    session-elapsed clock mid-job.

    Best-effort: logs a warning on failure but does not raise, so a failure to
    record the guarantee never rolls back an already-applied toleration.
    """
    try:
        # A best-effort stub's window is already over, so its guarantee is
        # genuinely zero -- the max(1, ...) floor exists to keep a real
        # guarantee's countdown from rendering as 0, and applying it here would
        # advertise a one-second guarantee nobody promised.
        best_effort = reservation.kind == "best_effort"
        seconds = 0 if best_effort else max(1, int((guaranteed_until - now).total_seconds()))
        await annotate_runtime_guarantee(
            pod_name,
            namespace,
            seconds,
            guaranteed_until,
            _reservation_facts(reservation),
            admitted_at=now if first_admission else None,
        )
        if best_effort:
            # Not RuntimeGuaranteed: that message would read "guaranteed for
            # 0m00s, until <now>", which is nonsense to the pod's owner.
            await emit_best_effort_admitted_event(fresh_pod, pod_name, namespace)
        else:
            await emit_runtime_guaranteed_event(
                fresh_pod, pod_name, namespace, seconds, guaranteed_until
            )
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(
            event="pod.guarantee_record_failed", ns=namespace, pod=pod_name, err=exc,
        ))


async def _enforce_scheduling_gate_removal(
    pod_name: str, namespace: str, fresh_pod, gate_name: str | None
) -> None:
    """Remove the configured scheduling gate from *fresh_pod* if present.

    Best-effort: logs a warning on failure; never revokes an applied toleration.
    """
    if not gate_name:
        return
    try:
        await remove_scheduling_gate(pod_name, namespace, fresh_pod, gate_name)
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(
            event="pod.gate_remove_failed", ns=namespace, pod=pod_name,
            gate=gate_name, err=exc,
        ))


def _gpu_pod_of_snapshot(p) -> Optional[GpuPod]:
    """What a ``k8s_client.ToleratedPodInfo`` holds, for ``state.gpu_pods``."""
    return gpu_pod_record(
        namespace=p.namespace,
        name=p.name,
        gpu_class=p.gpu_class,
        gpu_count=p.gpu_count,
        phase=p.phase,
        scheduled_false=p.scheduled_false,
        terminating=p.deletion_timestamp is not None,
        node_name=p.node_name,
        placement=p.placement,
        reservation_id=p.reservation_id,
    )


def _gpu_pod_of_watched(pod, gpu_class_label: str) -> Optional[GpuPod]:
    """What a pod the watch saw carrying our toleration holds, for
    ``state.gpu_pods`` -- the same digest ``snapshot_tolerated_pods`` makes, so
    the live map and the tick's rebuild agree."""
    status = getattr(pod, "status", None)
    conditions = getattr(status, "conditions", None) or []
    scheduled = next(
        (c for c in conditions if getattr(c, "type", None) == "PodScheduled"), None
    )
    return gpu_pod_record(
        namespace=pod.metadata.namespace,
        name=pod.metadata.name,
        gpu_class=gpu_class_label,
        gpu_count=get_pod_gpu_count(pod),
        phase=get_pod_phase(pod),
        scheduled_false=scheduled is not None and getattr(scheduled, "status", None) == "False",
        terminating=getattr(pod.metadata, "deletion_timestamp", None) is not None,
        node_name=getattr(getattr(pod, "spec", None), "node_name", None),
        placement=get_pod_node_placement(pod),
        reservation_id=parse_booking_reference(get_pod_booking_reference(pod)),
    )


def _note_gpu_pod(
    state: ControllerState, uid: str, record: Optional[GpuPod], now: datetime
) -> bool:
    """Record what pod *uid* now holds (``state.set_gpu_pod``) and say whether
    an admission batch should run: the change made room, and a candidate guard
    5 was holding now fits (made due by ``_retry_node_fit_holds``)."""
    previous = state.set_gpu_pod(uid, record, now)
    if previous is None or not capacity_frees_up(previous, record):
        return False
    return _retry_node_fit_holds(state, previous.gpu_class, now)


def _note_admitted(state: ControllerState, uid: str, entry: QueueEntry, pod) -> None:
    """Record a pod just admitted under *entry* as a claim on its class's nodes.

    The watch records it too, from the MODIFIED the toleration patch causes --
    but only after this coroutine yields, and the grant loop judges the next
    candidate before then.  Nothing is recorded for a pod the watch already
    tracks (it has the fresher view) or one already bound, nor for one released
    while the patch was in flight: it was deleted or went terminal, and a claim
    for it would hold guard 5 until the next tick's rebuild.
    """
    if uid not in state.occupancy.get(entry.reservation.id, {}):
        return
    if uid in state.gpu_pods or getattr(getattr(pod, "spec", None), "node_name", None):
        return
    state.set_gpu_pod(
        uid,
        GpuPod(
            namespace=entry.pod_namespace,
            name=entry.pod_name,
            gpu_class=entry.gpu_class_label,
            gpu_count=entry.gpu_requested,
            placement=get_pod_node_placement(pod),
            reservation_id=entry.reservation.id,
        ),
        datetime.now(timezone.utc),
    )


async def _try_apply_toleration(
    state: ControllerState, uid: str, entry: QueueEntry,
    scheduling_gate_name: str | None = None,
    *,
    config: Optional[Config] = None,
) -> bool:
    """Check GPU budget and patch the toleration onto the pod if eligible.

    Returns ``True``  — entry should be removed from the queue (toleration
                        applied, or the pod already carried it, went terminal,
                        or is refused for its cpu / memory per GPU).
    Returns ``False`` — entry should remain; ``entry.next_attempt_at`` has
                        been pushed forward (budget full or transient error).

    The budget check reads the in-memory occupancy map (no API round-trip) and
    optimistically records the placement before any ``await`` so two concurrent
    attempts on the single event loop cannot both claim the same slot; the record
    is rolled back on failure.

    The per-GPU cpu / memory limits are judged here against the re-read pod,
    on every path, as the last word: a pod can wait in the queue for days while
    its class's nodes are relabelled.  A refused pod's owner is told when
    *config* is given (every caller in this module passes it).  On the JIT path
    the refusal leaves the pod unadmitted, so ``_grant_and_admit`` cancels the
    lease it was granted.

    **Does not** evaluate timing (window open/closed, retry cooldown); callers
    are responsible for those guards before invoking this function.
    """
    booking_reference = make_booking_reference(entry.reservation.id)

    # A managed Job's pod may spend the GPUs its own Job claims on the
    # reservation; every other pod is kept out of what any Job claims.
    available = state.available(entry.reservation, exclude_uid=uid, job_uid=entry.job_uid)
    if entry.gpu_requested > available:
        now = datetime.now(timezone.utc)
        log.debug("%s", kv(
            event="pod.budget_full", ns=entry.pod_namespace, pod=entry.pod_name,
            rid=entry.reservation.id, gpus=entry.gpu_requested,
            free=available, reserved=entry.reservation.gpu_count,
        ))
        entry.next_attempt_at = _jittered_retry_at(now)
        return False

    # Optimistically reserve capacity before any await (single-threaded loop).
    state.record_placement(entry.reservation.id, uid, entry.gpu_requested)
    # Counted as its Job's from the same instant, or the Job's claim would
    # count these GPUs a second time while the patch is in flight.
    if entry.job_uid is not None:
        state.pod_jobs[uid] = entry.job_uid
    # And say whose it is, for a pod left waiting on the same reservation
    # (inert if this is rolled back: holders are looked up through occupancy).
    state.holder_names[uid] = (entry.pod_namespace, entry.pod_name)
    try:
        # Re-fetch the pod immediately before patching so we include any
        # tolerations that arrived since we last saw it.
        fresh_pod = await read_pod(entry.pod_name, entry.pod_namespace)

        # Drop a pod that completed while queued — mirrors the on-demand path's
        # terminal-phase drop, so a finished pod is never tolerated / stamped with
        # a guarantee (which would only fail into the warning path) (CODE-REVIEW D1c).
        if is_terminal_phase(fresh_pod):
            log.info("%s", kv(
                event="pod.queue_dropped", ns=entry.pod_namespace, pod=entry.pod_name,
                phase=get_pod_phase(fresh_pod), reason="terminal_phase",
            ))
            state.release_pod(uid)
            state.pod_jobs.pop(uid, None)
            return True

        if pod_has_toleration(
            fresh_pod, TOLERATION_KEY, entry.gpu_class_label, "NoSchedule"
        ):
            log.info("%s", kv(
                event="pod.dequeued", ns=entry.pod_namespace, pod=entry.pod_name,
                reason="toleration_already_present",
            ))
        else:
            # A Job's pod is covered by the verdict on its whole Job
            # (_job_limit_excess), given before the Job was unsuspended.
            excess = () if entry.job_uid is not None else _per_gpu_limit_excess(
                state, fresh_pod, entry.gpu_class_label, entry.gpu_requested
            )
            if excess:
                state.release_pod(uid)
                await _refuse_over_per_gpu_limits(
                    config, state, uid, entry.pod_name, entry.pod_namespace,
                    entry.gpu_class_label, entry.gpu_requested, excess,
                    datetime.now(timezone.utc),
                )
                return True
            await apply_toleration(
                entry.pod_name,
                entry.pod_namespace,
                fresh_pod,
                TOLERATION_KEY,
                entry.gpu_class_label,
                booking_reference,
            )
            now = datetime.now(timezone.utc)
            guaranteed_until = state.compute_guaranteed_until(now, entry.reservation)
            await _record_guarantee(
                entry.pod_name,
                entry.pod_namespace,
                fresh_pod,
                guaranteed_until,
                now,
                entry.reservation,
                first_admission=True,
            )
            await _enforce_scheduling_gate_removal(
                entry.pod_name, entry.pod_namespace, fresh_pod, scheduling_gate_name
            )
            log.info("%s", kv(
                event="pod.admitted", ns=entry.pod_namespace, pod=entry.pod_name,
                rid=entry.reservation.id, clabel=entry.gpu_class_label,
                gpus=entry.gpu_requested, free=state.available(entry.reservation),
                reserved=entry.reservation.gpu_count, until=guaranteed_until,
            ))
        _note_admitted(state, uid, entry, fresh_pod)
        return True

    except Exception as exc:  # noqa: BLE001
        # Roll back the optimistic reservation so capacity is not leaked.
        state.release_pod(uid)
        state.pod_jobs.pop(uid, None)
        log.warning("%s", kv(
            event="pod.admission_error", ns=entry.pod_namespace, pod=entry.pod_name,
            rid=entry.reservation.id, err=exc,
        ))
        entry.next_attempt_at = _jittered_retry_at(datetime.now(timezone.utc))
        return False


async def _retry_waiters(
    state: ControllerState, config: Config, reservation_id: Optional[int]
) -> None:
    """A pod holding *reservation_id* has just gone: try the pods waiting on it.

    Without this a pod waiting on a full reservation -- told its owner's other
    pods hold it (``ReservationFull``) -- was retried only on the queue tick,
    and after a cooldown, so it could sit up to two ticks after the GPU it
    wanted came free: a queue of jobs run one after another under one booking
    lost minutes between each.  A release is new information, so the cooldown
    is not honoured here; the budget check in ``_try_apply_toleration`` is
    in-memory, so a waiter that still does not fit costs nothing.  Nothing is
    told from here: a waiter left waiting is re-told on the tick, which is what
    bounds how often a reservation's churn can restate it.  *reservation_id*
    ``None`` (the pod held nothing) is a no-op, so callers pass
    ``release_pod``'s result straight through.
    """
    if reservation_id is None:
        return
    now = datetime.now(timezone.utc)
    for uid, entry in list(state.task_queue.items()):
        if (
            entry.reservation.id != reservation_id
            # Changed by another event while an earlier waiter was patched.
            or state.task_queue.get(uid) is not entry
            or not slot_start(entry.reservation) <= now < slot_end(entry.reservation)
            # Already being admitted -- by the queue tick, mid-patch: an
            # attempt records its placement before its first await -- or
            # admitted and not yet dequeued.  A second attempt would only
            # patch the pod again and post a second RuntimeGuaranteed.
            or uid in state.occupancy.get(reservation_id, {})
        ):
            continue
        if await _try_apply_toleration(
            state, uid, entry, config.scheduling_gate_name, config=config
        ):
            state.dequeue_pod(uid)


# ---------------------------------------------------------------------------
# JIT on-demand admission: preflight, grant, and the batch orchestrator
# ---------------------------------------------------------------------------

# Preflight outcomes (see _preflight_ondemand_candidate).
_PREFLIGHT_REMOVE = "remove"  # candidate is done: gone/terminal, rerouted, or ineligible
_PREFLIGHT_RETRY = "retry"    # keep it; candidate.next_attempt_at already pushed forward
_PREFLIGHT_READY = "ready"    # candidate is a valid on-demand ask (2nd tuple element set)


class _FitInputs(NamedTuple):
    """What guards 4 and 5 read about one candidate, kept so it can be judged again.

    Preflight judges every candidate of a batch on its own; the grant loop
    judges each again in grant order, against the GPUs the grants ahead of it
    took (``_hold_on_fit``).  The placement comes off the pod preflight read,
    which the grant loop does not re-read; the node maps are read live each
    time, since they move as pods bind and end (``ControllerState.gpu_pods``).
    """

    placement: Optional[NodePlacement]
    duration_seconds: int


async def _preflight_ondemand_candidate(
    state: ControllerState,
    config: Config,
    uid: str,
    candidate: OnDemandCandidate,
) -> tuple[str, Optional[OnDemandAdmissionCandidate]]:
    """Vet a JIT candidate before it is offered to the app for admission.

    Runs the controller-owned eligibility checks (formerly steps 1-5 of
    ``_try_request_lease``):

    1. Re-read the pod; drop if gone/terminal/Unknown, or if it requests more
       cpu or memory than its class's nodes allow per GPU (told to its owner
       as ``ExceedsPerGpuLimit``; ``_refuse_over_per_gpu_limits``).
    2. Re-run the reserved-path routing check: a matching reservation may have
       appeared since the candidate was queued (a new booking, or simply time
       passing into the horizon) — route there instead of requesting a lease.
    3. Resolve the pod's gpu-class label to the app's numeric class id; a label
       the app does not know holds the candidate, and its owner is told with an
       ``UnknownGpuClass`` Event (``_emit_unknown_class_event``).
    4. Guard 1 (Pending for a reason a lease can fix, the class has nodes, and
       the pod's node selector / required affinity allows at least one of
       them -- told to its owner as ``NoMatchingNode`` when it allows none).
    5. Guard 3 (stuck reservation-holder safety interlock).
    6. Guard 4 (a gpu-class the app over-counts): the lease must fit in the
       physical GPUs for its whole duration, alongside every reservation
       already booked in that time (``ONDEMAND_OVERCOMMIT_FIT``, the default),
       or, with that off, the whole class is paused.  Not applied to a
       best-effort candidate, which consumes no app-side capacity to
       overcommit.  A pod held by guard 1b, 3 or 4 is told so with an
       ``OnDemandAdmissionPaused`` Event (``_emit_admission_paused_event``).
    7. Guard 5 (per-node feasibility: no single node can host the ask) — applied
       to a multi-GPU ask, and to **every** best-effort ask regardless of count,
       since nothing app-side bounds how many of those are admitted; and to
       every ask whose node placement narrows the class, over only the nodes
       it allows (told to its owner as ``WaitingForNode``).
    8. Size the ask.

    Guards 4 and 5 judge the candidate on its own here.  The admission batch
    judges a granted candidate again at grant time, in grant order, against
    what the grants ahead of it took (``_hold_on_fit``).

    Returns one of:
    - ``(_PREFLIGHT_REMOVE, None)`` — drop the candidate (gone/terminal, routed
      to the reserved queue, or blocked by something no lease can fix).
    - ``(_PREFLIGHT_RETRY, None)`` — keep it; ``candidate.next_attempt_at`` has
      been pushed forward (transient read error, conditions not yet set, a
      drained gpu-class, guard-3 interlock, a guard-4 or guard-5 hold, or
      unknown gpu-class id).
    - ``(_PREFLIGHT_READY, ask)`` — the candidate is a valid on-demand ask.
    """
    status, ask, _fit = await _preflight_with_fit(state, config, uid, candidate)
    return status, ask


async def _preflight_with_fit(
    state: ControllerState,
    config: Config,
    uid: str,
    candidate: OnDemandCandidate,
) -> tuple[str, Optional[OnDemandAdmissionCandidate], Optional[_FitInputs]]:
    """:func:`_preflight_ondemand_candidate`, also returning what guards 4 and 5 read.

    The third element is set exactly when the candidate is READY, so the batch
    can judge it again at grant time without re-reading the pod.
    """
    if candidate.job_uid is not None:
        return await _preflight_job_candidate(state, config, uid, candidate)
    now = datetime.now(timezone.utc)
    # Describes this attempt only; guards 4 and 5 set them again if they still
    # hold.
    candidate.held_by_overcommit = False
    candidate.held_by_node_fit = False
    try:
        fresh_pod = await read_pod(candidate.pod_name, candidate.pod_namespace)
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(
            event="ondemand.pod_read_failed", ns=candidate.pod_namespace,
            **_candidate_subject(candidate), err=exc,
        ))
        candidate.next_attempt_at = _jittered_retry_at(now)
        return _PREFLIGHT_RETRY, None, None

    phase = get_pod_phase(fresh_pod)
    if phase in TERMINAL_PHASES or phase == "Unknown":
        log.info("%s", kv(
            event="ondemand.candidate_dropped", ns=candidate.pod_namespace,
            **_candidate_subject(candidate), phase=phase, reason="terminal_phase",
        ))
        return _PREFLIGHT_REMOVE, None, None

    # Per-GPU cpu / memory limits, judged against the re-read pod: its class's
    # nodes may have been relabelled since it was routed.  Ahead of everything
    # else, because no reservation or lease could admit it -- and a lease
    # requested anyway would be charged and then revoked.
    excess = _per_gpu_limit_excess(
        state, fresh_pod, candidate.gpu_class_label, candidate.gpu_requested
    )
    if excess:
        await _refuse_over_per_gpu_limits(
            config, state, uid, candidate.pod_name, candidate.pod_namespace,
            candidate.gpu_class_label, candidate.gpu_requested, excess, now,
        )
        return _PREFLIGHT_REMOVE, None, None

    # Step 2: a matching reservation may have appeared since this candidate
    # was queued (or since its last attempt) — prefer it over requesting a
    # fresh lease.
    horizon = timedelta(minutes=config.ondemand_horizon_minutes)
    admittable = state.find_admittable_reservation(
        candidate.pod_namespace,
        candidate.gpu_class_label,
        candidate.gpu_requested,
        now,
        horizon,
        candidate.group_label,
    )
    if admittable is not None:
        state.enqueue_pod(
            uid,
            candidate.pod_name,
            candidate.pod_namespace,
            candidate.gpu_class_label,
            candidate.gpu_requested,
            candidate.group_label,
            reservation=admittable,
        )
        entry = state.task_queue.get(uid)
        if entry is not None:
            # Re-fetch now: enqueue_pod just stamped next_attempt_at with its
            # own datetime.now(), which can be a hair later than the *now*
            # captured at the top of this function.
            fast_path_now = datetime.now(timezone.utc)
            if (
                slot_start(entry.reservation) <= fast_path_now < slot_end(entry.reservation)
                and fast_path_now >= entry.next_attempt_at
            ):
                if await _try_apply_toleration(
                    state, uid, entry, config.scheduling_gate_name, config=config
                ):
                    state.dequeue_pod(uid)
            # Still queued -- its booking opens within the horizon -- so it now
            # waits for that, and the newest thing it was told (a denied lease,
            # a paused class) no longer applies: say so straight away rather
            # than at the next tick.
            if uid in state.task_queue:
                await _tell_queued_status(config, state, uid, entry, fast_path_now)
        return _PREFLIGHT_REMOVE, None, None

    # A gpu-class label the app does not know can never be granted anything,
    # whatever the scheduler or the guards below would say, so it is settled
    # first: that way the owner hears about a mistyped label straight away,
    # rather than only once the scheduler has ruled and every guard has passed
    # (and never, if guard 1a drops the pod first).
    gpu_class_id = state.gpu_class_ids.get(candidate.gpu_class_label)
    if gpu_class_id is None:
        log.warning("%s", kv(
            event="ondemand.candidate_held", ns=candidate.pod_namespace,
            **_candidate_subject(candidate), clabel=candidate.gpu_class_label,
            reason="class_id_unknown",
        ))
        candidate.next_attempt_at = _jittered_retry_at(now)
        await _emit_unknown_class_event(
            config, state, uid, candidate.pod_name, candidate.pod_namespace,
            candidate.gpu_class_label, now,
        )
        return _PREFLIGHT_RETRY, None, None

    # Guard 1a: is the pod Pending for something a lease could fix?  The
    # scheduler's verdict is read for the blockers it can still name — it
    # cannot name a GPU shortage on this pod's own class, whose nodes it
    # rejected on our untolerated taint before ever weighing resources.
    gpu_gated = is_gpu_gated_pending(fresh_pod, TOLERATION_KEY)
    # Record *why* the candidate is (or isn't) waiting: True only when the
    # scheduler has not yet recorded a verdict (gpu_gated is None), so the
    # MODIFIED-driven fast re-attempt in pod_watch_loop fires solely for this
    # case and never short-circuits a denial or guard-3/4 backoff.
    candidate.awaiting_schedule_signal = gpu_gated is None
    if gpu_gated is False:
        log.info("%s", kv(
            event="ondemand.candidate_dropped", ns=candidate.pod_namespace,
            **_candidate_subject(candidate), reason="blocked_not_by_gpu_gating",
            detail=get_unschedulable_message(fresh_pod),
        ))
        return _PREFLIGHT_REMOVE, None, None
    if gpu_gated is None:
        log.debug("%s", kv(
            event="ondemand.candidate_held", ns=candidate.pod_namespace,
            **_candidate_subject(candidate), guard=1, reason="schedule_verdict_pending",
        ))
        candidate.next_attempt_at = _short_retry_at(now)
        return _PREFLIGHT_RETRY, None, None

    # Guard 1b: the physical half of the same question.  1a concluded only that
    # *something* we might tolerate is in the way; confirm the class actually
    # has a node to land on before minting an SU-charged lease.  The inventory
    # already excludes cordoned, terminating and NotReady nodes, so a known count
    # of zero means a fully drained or down class — hold, since nodes come back.
    # A class with no data is unknown and never blocks (fail-open, matching
    # guard 5), so a snapshot gap cannot wedge admission.  (Zero is "known" for every class
    # the app knows; see node_counts_by_class.)
    #
    # Guards 1b, 3 and 4 are class-wide pauses the pod's owner can neither see
    # nor fix, so each hold is also told to them as an Event (throttled; see
    # _emit_admission_paused_event).
    class_nodes = state.class_node_counts.get(candidate.gpu_class_label)
    if class_nodes == 0:
        log.info("%s", kv(
            event="ondemand.candidate_held", guard=1, reason="no_class_nodes",
            ns=candidate.pod_namespace, **_candidate_subject(candidate),
            clabel=candidate.gpu_class_label, nodes=0,
        ))
        candidate.next_attempt_at = _short_retry_at(now)
        await _emit_admission_paused_event(config, state, uid, candidate, 1, now)
        return _PREFLIGHT_RETRY, None, None

    # Guard 1, the pod's own half of 1b: the class has nodes, but does the pod
    # allow any of them?  A node selector or required node affinity is as
    # invisible to 1a as a GPU shortage -- the scheduler rejected the class's
    # nodes on our taint before weighing affinity -- so it is checked here,
    # against the labels of the nodes the inventory counted.  A pod allowing
    # none is held rather than dropped (the node it names may only be cordoned
    # or NotReady)
    # and its owner told: a lease would be charged for a pod that cannot start,
    # and once admitted and stuck it would trip guard 3 for the whole class.
    # Unknown stays open: no inventory yet, or a placement it cannot read.
    placement = get_pod_node_placement(fresh_pod)
    # Kept for the watch, which re-judges a guard-5 hold without the pod.
    candidate.placement = placement
    class_free_by_node = state.node_free_by_node_class.get(candidate.gpu_class_label)
    allowed_nodes = _placement_nodes(placement, class_free_by_node, state.node_labels)
    if allowed_nodes is not None and not allowed_nodes:
        assert placement is not None and class_free_by_node is not None
        log.info("%s", kv(
            event="ondemand.candidate_held", guard=1, reason="no_matching_node",
            ns=candidate.pod_namespace, **_candidate_subject(candidate),
            clabel=candidate.gpu_class_label, nodes=len(class_free_by_node),
            detail=_placement_text(placement),
        ))
        candidate.next_attempt_at = _jittered_retry_at(now)
        other_classes = tuple(sorted(
            label for label, nodes in state.node_free_by_node_class.items()
            if label != candidate.gpu_class_label
            and placement.matching_nodes(nodes, state.node_labels)
        ))
        await _emit_placement_event(
            config, state, uid, candidate, NO_MATCHING_NODE_REASON,
            _no_matching_node_message(
                candidate.gpu_class_label, placement, len(class_free_by_node),
                other_classes, config,
            ),
            now,
        )
        return _PREFLIGHT_RETRY, None, None

    # Guard 1, the pod's size: could any node it may use hold it, even empty?
    # The scheduler's own "Insufficient cpu" says nothing about that -- it is
    # about nodes outside the class (see is_gpu_gated_pending) -- so the class's
    # nodes are asked.  Held and told for the reasons a pod that allows none of
    # them is: its lease would be charged for nothing, and the pod stuck under
    # it would trip guard 3 for the whole class.  Room taken on those nodes by
    # other pods is not judged here.
    requests = get_pod_requests(fresh_pod)
    usable_nodes = allowed_nodes if allowed_nodes is not None else (class_free_by_node or {})
    most = most_if_none_fits(requests, usable_nodes, state.node_sizes)
    if most is not None:
        requested, available = _node_size_phrases(requests, most)
        log.info("%s", kv(
            event="ondemand.candidate_held", guard=1, reason="exceeds_node_size",
            ns=candidate.pod_namespace, **_candidate_subject(candidate),
            clabel=candidate.gpu_class_label, nodes=len(usable_nodes),
            detail=f"requests {requested}; nodes have {available}",
        ))
        candidate.next_attempt_at = _jittered_retry_at(now)
        await _emit_placement_event(
            config, state, uid, candidate, EXCEEDS_NODE_SIZE_REASON,
            _exceeds_node_size_message(
                candidate.gpu_class_label, requested, available,
                placement if allowed_nodes is not None else None, config,
            ),
            now,
        )
        return _PREFLIGHT_RETRY, None, None

    # Guard 3: safety interlock — hold JIT requests for any GPU class that has
    # a stuck reservation-holder pod.  Other classes are unaffected.
    if candidate.gpu_class_label in state.stuck_holder_gpu_classes:
        log.debug("%s", kv(
            event="ondemand.candidate_held", guard=3, reason="stuck_holder_interlock",
            ns=candidate.pod_namespace, **_candidate_subject(candidate),
            clabel=candidate.gpu_class_label,
        ))
        candidate.next_attempt_at = _short_retry_at(now)
        await _emit_admission_paused_event(config, state, uid, candidate, 3, now)
        return _PREFLIGHT_RETRY, None, None

    # A best-effort admission reserves no window, so there is nothing to size.
    # The field is required by the delegation schema (shared with the lease
    # path), so it carries 0 -- which is also what the app would price it at.
    duration_seconds = (
        0 if candidate.best_effort
        else candidate.min_runtime_seconds + config.ondemand_lease_buffer_minutes * 60
    )

    # Guards 4 and 5 judge whether the ask could physically land -- see
    # _hold_on_fit.  Judged here on its own, and again in the grant loop, in the
    # order the grants are made.
    fit = _FitInputs(placement=placement, duration_seconds=duration_seconds)
    if await _hold_on_fit(state, config, uid, candidate, fit, now):
        return _PREFLIGHT_RETRY, None, None

    ask = OnDemandAdmissionCandidate(
        # The create's idempotency key, which the contract has this equal: the
        # pod UID, or "<uid>.<n>" once a reservation granted for it has been
        # cancelled (OnDemandCandidate.lease_key).
        pod_uid=candidate.lease_key,
        # Evidence about the pod, alongside the ask itself.  The creation time is
        # the candidate's own FIFO key, so the app orders by exactly what the
        # controller orders by; the annotations come off *fresh_pod* rather than
        # the candidate, so a pod re-annotated while it waited is offered as it
        # is now, not as it was when first seen.
        pod_created_at=candidate.pod_created_at,
        pod_annotations=get_pod_galends_annotations(fresh_pod),
        username=candidate.pod_namespace,
        group_name=candidate.usage_group,
        gpu_class_id=gpu_class_id,
        gpu_count=candidate.gpu_requested,
        duration_seconds=duration_seconds,
        best_effort=candidate.best_effort,
    )
    return _PREFLIGHT_READY, ask, fit


async def _preflight_job_candidate(
    state: ControllerState,
    config: Config,
    uid: str,
    candidate: OnDemandCandidate,
) -> tuple[str, Optional[OnDemandAdmissionCandidate], Optional[_FitInputs]]:
    """Preflight for an ``on-demand`` Job: one ask for all its pods.

    The pod preflight's steps, for a Job with no pods yet: the Job must still be
    pending; a booking of its owner's that takes the whole Job now beats a lease
    (it is paid for already) and admits it on the spot; then the class id,
    guard 1b (the class has nodes), guard 3 (stuck holders), and guards 4 and 5
    through ``_hold_on_fit`` -- guard 4 over the whole ask, guard 5 as a gang
    fit (``_job_gang_fit``).  There is no guard 1a: the scheduler has no
    verdict on pods that do not exist yet.  The ask carries the Job's creation
    time and its own ``galends/`` annotations as the pod evidence, and its
    lease key, which carries its admission attempt.
    """
    now = datetime.now(timezone.utc)
    candidate.held_by_overcommit = False
    candidate.held_by_node_fit = False
    job = state.jobs.get(candidate.job_uid or "")
    if (
        job is None or not job.pending or job.problems or job.mode != JOB_MODE_ON_DEMAND
        # Over its class's per-GPU limits since the pass added it: the next
        # pass tells its owner, and no lease is asked for meanwhile.
        or _job_limit_excess(state, job)
    ):
        return _PREFLIGHT_REMOVE, None, None

    plan = state.plan_job_reservation(job, now, mode=JOB_MODE_RESERVATION)
    if plan.action == "admit" and plan.reservation is not None:
        if not await _hold_job_on_fit(state, config, job, now) and await _admit_job(
            state, config, job, plan.reservation, now,
        ):
            return _PREFLIGHT_REMOVE, None, None
        candidate.next_attempt_at = job.next_attempt_at or _short_retry_at(now)
        return _PREFLIGHT_RETRY, None, None

    gpu_class_id = state.gpu_class_ids.get(candidate.gpu_class_label)
    if gpu_class_id is None:
        log.warning("%s", kv(
            event="ondemand.candidate_held", ns=job.namespace, job=job.name,
            clabel=candidate.gpu_class_label, reason="class_id_unknown",
        ))
        candidate.next_attempt_at = _jittered_retry_at(now)
        await _emit_unknown_class_event(
            config, state, uid, job.name, job.namespace, candidate.gpu_class_label,
            now, involved_kind="Job",
        )
        return _PREFLIGHT_RETRY, None, None

    if state.class_node_counts.get(candidate.gpu_class_label) == 0:
        log.info("%s", kv(
            event="ondemand.candidate_held", guard=1, reason="no_class_nodes",
            ns=job.namespace, job=job.name, clabel=candidate.gpu_class_label, nodes=0,
        ))
        candidate.next_attempt_at = _short_retry_at(now)
        await _emit_admission_paused_event(config, state, uid, candidate, 1, now)
        return _PREFLIGHT_RETRY, None, None

    if candidate.gpu_class_label in state.stuck_holder_gpu_classes:
        log.debug("%s", kv(
            event="ondemand.candidate_held", guard=3, reason="stuck_holder_interlock",
            ns=job.namespace, job=job.name, clabel=candidate.gpu_class_label,
        ))
        candidate.next_attempt_at = _short_retry_at(now)
        await _emit_admission_paused_event(config, state, uid, candidate, 3, now)
        return _PREFLIGHT_RETRY, None, None

    duration_seconds = candidate.min_runtime_seconds + config.ondemand_lease_buffer_minutes * 60
    fit = _FitInputs(placement=job.placement, duration_seconds=duration_seconds)
    if await _hold_on_fit(state, config, uid, candidate, fit, now):
        return _PREFLIGHT_RETRY, None, None

    ask = OnDemandAdmissionCandidate(
        pod_uid=candidate.lease_key,
        pod_created_at=job.created_at,
        pod_annotations=dict(job.annotations or {}),
        username=job.namespace,
        group_name=candidate.usage_group,
        gpu_class_id=gpu_class_id,
        gpu_count=job.total_gpus,
        duration_seconds=duration_seconds,
        best_effort=False,
    )
    return _PREFLIGHT_READY, ask, fit


class _NodeFit(NamedTuple):
    """Guard 5's arithmetic for one candidate (:func:`_node_fit`)."""

    largest_free: int    # the largest single-node opening the ask may use
    claimed: int         # GPUs admitted, unbound pods may take from those nodes
    narrowing: Optional[NodePlacement]  # the placement, when it narrows the class
    # A Job candidate's gang fit instead: pods of its size that fit at once (net
    # of claims), and how many it runs.  The single-opening fields are then 0.
    pod_slots: Optional[int] = None
    pods: Optional[int] = None

    def fits(self, gpus: int) -> bool:
        if self.pods is not None:
            return (self.pod_slots or 0) >= self.pods
        return self.largest_free - self.claimed >= gpus


def _node_fit(
    state: ControllerState,
    uid: str,
    candidate: OnDemandCandidate,
    placement: Optional[NodePlacement],
) -> Optional[_NodeFit]:
    """Guard 5 for *candidate* against the live node maps, or ``None`` when it
    does not apply (a 1-GPU guaranteed ask its placement does not narrow) or has
    nothing to go on (fail-open: no data for the class).

    Shared by the hold (``_hold_on_fit``) and the watch's re-judgment of a held
    candidate (``_retry_node_fit_holds``), so the two cannot disagree about
    whether the ask now fits.  For a Job candidate it is the Job's gang fit
    (``_job_gang_fit``): every pod placed at once, each on one node.
    """
    if candidate.job_uid is not None:
        job = state.jobs.get(candidate.job_uid)
        gang = _job_gang_fit(state, job) if job is not None else None
        if gang is None:
            return None
        return _NodeFit(0, 0, gang.narrowing, pod_slots=gang.slots, pods=gang.needed)
    class_free_by_node = state.node_free_by_node_class.get(candidate.gpu_class_label)
    allowed = _placement_nodes(placement, class_free_by_node, state.node_labels)
    narrowing = placement if allowed is not None else None
    if not (narrowing is not None or candidate.gpu_requested >= 2 or candidate.best_effort):
        return None
    if allowed is not None:
        assert class_free_by_node is not None
        largest_free = max((class_free_by_node.get(n, 0) for n in allowed), default=0)
    else:
        known = state.node_free_by_class.get(candidate.gpu_class_label)
        if known is None:
            return None
        largest_free = known
    claimed = state.node_claims(candidate.gpu_class_label, allowed, exclude_uid=uid)
    return _NodeFit(largest_free, claimed, narrowing)


async def _hold_on_fit(
    state: ControllerState,
    config: Config,
    uid: str,
    candidate: OnDemandCandidate,
    fit: _FitInputs,
    now: datetime,
) -> bool:
    """Guards 4 and 5: hold an ask whose GPUs could not physically land.

    Judged twice for a candidate that is granted: at preflight, on its own,
    and in the grant loop, in the order the grants are made.  The second is
    what lets the app's order decide who gets the scarcest physical capacity;
    a tally accrued at preflight, in creation order, would have chosen before
    the app was asked.  Guard 4 needs no tally for it -- a lease granted
    earlier in the batch is upserted into ``state.reservations`` before the
    next grant is judged -- and nor does guard 5: a grant admits its pod, and
    an admitted pod not yet bound is a claim (``ControllerState.node_claims``)
    netted off the openings the next ask is measured against, in this batch
    and every later one until the pod binds.

    Returns ``True`` when held: ``candidate.next_attempt_at`` has been pushed
    forward, and the hold logged and told to the pod's owner.
    """
    # Guard 4: capacity overcommit — a GPU class whose app-side count exceeds
    # observed physical capacity (set by the hourly capacity audit; recomputed
    # each tick so it clears when the deficiency is resolved).  The app sells a
    # lease only if it fits in its calendar against its *own* count, so on such
    # a class it can sell GPUs that do not exist.  With ONDEMAND_OVERCOMMIT_FIT
    # (the default) the controller re-runs that check against the physical
    # count, over the lease's whole duration -- a booking that starts mid-lease
    # counts, since its holder would otherwise find the lease pod on the GPU it
    # paid for, beyond the reach of boundary preemption -- so a node outage on
    # a lightly loaded class does not stop on-demand work.  A lease granted
    # earlier in the batch, or by an earlier batch, is in state.reservations
    # already.  With the flag off, the whole class is paused.
    # A best-effort candidate is exempt: overcommit means the *app's* per-class
    # count exceeds physical capacity, and a best-effort stub consumes no
    # app-side count at all, so the mismatch says nothing about whether one can
    # be admitted.  Guard 5 below checks the physical question directly, and for
    # a best-effort candidate it checks it at every GPU count.
    if (
        not candidate.best_effort
        and candidate.gpu_class_label in state.overcommitted_gpu_classes
    ):
        if config.ondemand_overcommit_fit:
            physical = state.physical_gpu_capacity.get(candidate.gpu_class_label, 0)
            committed, peak_at = state.peak_committed_gpus(
                candidate.gpu_class_label, now,
                now + timedelta(seconds=fit.duration_seconds),
            )
            held = committed + candidate.gpu_requested > physical
            if held:
                log.info("%s", kv(
                    event="ondemand.candidate_held", guard=4,
                    reason="overcommit_no_fit",
                    ns=candidate.pod_namespace, **_candidate_subject(candidate),
                    clabel=candidate.gpu_class_label, gpus=candidate.gpu_requested,
                    phys_gpus=physical, committed=committed, peak_at=peak_at,
                ))
        else:
            held = True
            log.info("%s", kv(
                event="ondemand.candidate_held", guard=4,
                reason="class_overcommitted",
                ns=candidate.pod_namespace, **_candidate_subject(candidate),
                clabel=candidate.gpu_class_label,
            ))
        if held:
            candidate.held_by_overcommit = True
            candidate.next_attempt_at = _short_retry_at(now)
            await _emit_admission_paused_event(config, state, uid, candidate, 4, now)
            return True

    # Guard 5: per-node feasibility — a multi-GPU (>=2) pod can only schedule if
    # some single node has enough free GPUs, and node-scoped extended resources
    # (nvidia.com/gpu) cannot be split across nodes.  Granting a lease when the
    # class has budget in aggregate but the free GPUs are fragmented one-per-node
    # would mint an SU-charged reservation the pod can never run under.  Hold
    # until a single-node opening appears.  Only a *known* per-class value blocks
    # (fail-open on unknown, so a stale/absent map never wedges admission); the
    # 1-GPU path is unaffected.  See ControllerState.node_free_by_class.
    #
    # A **best-effort** candidate is checked at every GPU count, not just >=2.
    # A guaranteed lease is bounded app-side -- it holds calendar capacity, so
    # the app refuses to sell the same GPU-hour twice.  A best-effort stub is
    # zero-length and therefore invisible to that arithmetic, so the app would
    # admit an unbounded number of them onto the same idle GPU and every one
    # after the first would sit Pending under a reservation it could never run
    # under.  Nothing else closes that; this is the only physical bound on
    # best-effort admission.
    #
    # A pod whose node placement narrows the class is checked at every GPU
    # count too, against only the nodes it allows: pinned to one busy host, a
    # 1-GPU pod is exactly as unable to start as a fragmented 4-GPU one, and
    # the class's free GPUs elsewhere are no use to it.  Its owner is told
    # (WaitingForNode), since the scheduler's own message names only our taint.
    #
    # The openings are net of *claims*: pods already admitted -- by a grant
    # ahead of this one in the batch, an earlier batch, or the reserved path --
    # that have not been bound yet, and whose own placement lets them land on a
    # node this ask could use.  The scheduler hands an opening to a pod that
    # already tolerates the node before a lease for another pod could land, so
    # granting against a claimed opening charges SU for a pod that will not
    # start.  A claim that may land elsewhere is still counted, which costs at
    # most a short retry: it binds in seconds, and the watch then re-judges
    # this ask (_retry_node_fit_holds).
    if candidate.job_uid is not None:
        # A whole Job: its pods must all be placed at once.  Told on the Job,
        # in its own terms (NoMatchingNode / JobDoesNotFit / WaitingForNode).
        job = state.jobs.get(candidate.job_uid)
        if job is not None and await _hold_job_on_fit(state, config, job, now):
            candidate.next_attempt_at = _short_retry_at(now)
            candidate.held_by_node_fit = True
            return True
        return False
    node_fit = _node_fit(state, uid, candidate, fit.placement)
    if node_fit is not None and not node_fit.fits(candidate.gpu_requested):
        narrowing = node_fit.narrowing
        log.info("%s", kv(
            event="ondemand.candidate_held", guard=5,
            reason="no_single_node_fit",
            ns=candidate.pod_namespace, **_candidate_subject(candidate),
            clabel=candidate.gpu_class_label, gpus=candidate.gpu_requested,
            node_free=node_fit.largest_free, claimed=node_fit.claimed or None,
            # Present only when node_free is over the nodes the pod's
            # placement allows rather than the whole class.
            detail=_placement_text(narrowing) if narrowing else None,
        ))
        candidate.next_attempt_at = _short_retry_at(now)
        candidate.held_by_node_fit = True
        if narrowing is not None:
            await _emit_placement_event(
                config, state, uid, candidate, WAITING_FOR_NODE_REASON,
                _waiting_for_node_message(
                    candidate.gpu_class_label, narrowing,
                    candidate.gpu_requested,
                ),
                now,
            )
        return True
    return False


def _retry_node_fit_holds(state: ControllerState, gpu_class: str, now: datetime) -> bool:
    """GPUs of *gpu_class* just came free: make due every candidate guard 5
    was holding that would now fit, and say whether there was one.

    A guard-5 hold used to wait for its retry clock *and* for the next queue
    tick's node snapshot, since nothing else refreshed the map it was measured
    against -- up to a ``QUEUE_PROCESSOR_INTERVAL`` of an idle GPU after the
    pod ahead of it ended, during which anything else could take the GPU.  The
    pod watch now keeps that map current, and calls this whenever a change to
    it can only have helped (``controller.capacity_frees_up``).  The re-judgment
    is in memory (:func:`_node_fit`, the hold's own arithmetic, over the
    placement preflight last read), so a change that does not make room costs
    no batch: a busy class's churn cannot hammer the app's selection endpoint.
    The caller runs the batch; preflight then re-reads each pod and judges it
    again in full.
    """
    woken = False
    for uid, candidate in state.ondemand_candidates.items():
        if not candidate.held_by_node_fit or candidate.gpu_class_label != gpu_class:
            continue
        node_fit = _node_fit(state, uid, candidate, candidate.placement)
        if node_fit is not None and not node_fit.fits(candidate.gpu_requested):
            continue
        candidate.held_by_node_fit = False
        candidate.next_attempt_at = min(candidate.next_attempt_at, now)
        job_fit = node_fit is not None and node_fit.pods is not None
        log.debug("%s", kv(
            event="ondemand.node_fit_retry", ns=candidate.pod_namespace,
            **_candidate_subject(candidate), clabel=gpu_class, gpus=candidate.gpu_requested,
            node_free=node_fit.largest_free if node_fit and not job_fit else None,
            claimed=(node_fit.claimed or None) if node_fit and not job_fit else None,
            slots=node_fit.pod_slots if job_fit else None,
            job_pods=node_fit.pods if job_fit else None,
        ))
        woken = True
    return woken


async def _post_pending_status(
    config: Config,
    state: ControllerState,
    uid: str,
    pod_name: str,
    namespace: str,
    key: tuple[str, str],
    now: datetime,
    emit: Callable[[], Awaitable[None]],
    *,
    topic: str = PENDING_TOPIC_HOLD,
    involved_kind: str = "Pod",
) -> None:
    """Put a status Event on a still-pending pod, unless it would only repeat
    the last one too soon.

    (Or on a Job the controller admits as a whole, *involved_kind* ``"Job"``,
    keyed by the Job's uid: until it is admitted it has no pods to tell.)

    The one throttle behind every Event addressed to the owner of a pod that is
    not running: the app refusing its lease ask (``OnDemandLeaseDenied``,
    ``OnDemandLeaseRejected``), a class-wide pause (``OnDemandAdmissionPaused``),
    nothing able to admit the pod as written (``UnknownGpuClass``,
    ``NoReservation``, ``NoGpuRequest``, ``ExceedsPerGpuLimit``), an
    annotation it had to ignore (``AnnotationIgnored``)
    and what its reservation is waiting on (``WaitingForReservation``,
    ``ReservationFull``, ``ReservationTooSmall``).  *key* is the Event's reason
    plus the text that varies with it; *emit* writes the Event.

    **Throttled by content, not only by clock.**  A key that differs from the
    last one told is new information and is emitted immediately; an unchanged
    one waits out ``ondemand_denial_event_repeat_minutes``, because the retry
    cadence is minutes and a pod blocked for an afternoon would otherwise
    accumulate a hundred identical Events.  The repeat is what keeps the signal
    alive rather than reporting once and going quiet: Events expire (an hour,
    by default), so a pod still waiting must restate its reason or ``kubectl
    describe`` goes blank on a pod that is still blocked.  ``0`` disables the
    throttle entirely.

    **One story per pod.**  What was told is kept in ``state.pending_status``
    under the pod's uid -- not on whichever object happens to track the pod --
    so a pod moving between the candidate list, the reserved queue and no path
    at all keeps one account, and one that goes paused, then denied, then
    paused again is told each time instead of its newest Event describing a
    block that no longer applies.  *topic* keeps apart the one thing that is
    not part of that story: an ignored annotation
    (``PENDING_TOPIC_ANNOTATIONS``) stays true whatever holds the pod, and
    sharing the hold's key would make the two alternate -- each a "change" --
    and restate both on every retry.

    Best-effort throughout, like every other emitter here: a failure to emit is
    logged and never disturbs the retry cadence, which is the thing that
    actually gets the pod running.
    """
    repeat = timedelta(minutes=config.ondemand_denial_event_repeat_minutes)
    if not state.pending_status_due(uid, topic, key, now, repeat):
        return
    try:
        await emit()
    except Exception as exc:  # noqa: BLE001
        is_job = involved_kind == "Job"
        log.warning("%s", kv(
            event="k8s.event_failed", ns=namespace,
            pod=None if is_job else pod_name, job=pod_name if is_job else None,
            reason=key[0], err=exc,
        ))
        return
    # Stamped only on a successful emit, so a failed one is retried on the next
    # attempt rather than being suppressed for the whole repeat interval.
    state.record_pending_status(uid, topic, key, now)


# How long a pod can go untold before what it *was* told is forgotten, at the
# least -- the queue tick widens it to three repeat intervals when the repeat is
# set longer.  Only a pod nothing is evaluating any more goes this long: one
# still pending re-reports on every repeat interval.
_PENDING_STATUS_RETENTION = timedelta(hours=2)


def _support_phrase(config: Config) -> str:
    """The "contact support" ending shared by every Event addressed to a pod's owner.

    The contact ends the message with no full stop after it, so an address or
    URL copied out of ``kubectl describe`` does not pick one up.
    """
    return (
        f"contact support: {config.support_contact}"
        if config.support_contact else "contact support."
    )


# Text quoted back to a pod's owner is bounded and stripped of control
# characters even though most of it is their own: kubectl prints an Event
# message verbatim to a terminal, and an annotation value is free text.
_EVENT_QUOTE_MAX_CHARS = 64


def _kind_kwargs(involved_kind: str) -> dict[str, str]:
    """``{"involved_kind": "Job"}`` for a Job, nothing for a pod: what an
    owner-facing emitter is told about its subject, keeping a pod's call
    exactly as it always was."""
    return {"involved_kind": involved_kind} if involved_kind != "Pod" else {}


def _candidate_subject(candidate: OnDemandCandidate) -> dict[str, str]:
    """``pod=<name>``, or ``job=<name>`` for a Job candidate: the log field
    naming what an on-demand candidate is."""
    if candidate.job_uid is not None:
        return {"job": candidate.pod_name}
    return {"pod": candidate.pod_name}


def _subject(involved_kind: str) -> tuple[str, str]:
    """How an owner-facing message names what it is about, and what not
    running means for it: a pod stays Pending, a Job stays suspended."""
    if involved_kind == "Job":
        return "Job", "stays suspended"
    return "pod", "stays Pending"


def _plain(value: str) -> str:
    """*value* made fit to print in an Event message."""
    cleaned = scrub(value)
    if len(cleaned) > _EVENT_QUOTE_MAX_CHARS:
        cleaned = cleaned[:_EVENT_QUOTE_MAX_CHARS] + "…"
    return cleaned


def _quoted(value: str) -> str:
    """*value* made fit to print, in quotes -- for free text such as an
    annotation value, where the quotes show what was actually written."""
    return f"'{_plain(value)}'"


def _listed(names: tuple[str, ...], limit: int = 3) -> str:
    """Up to *limit* names, comma-joined, with an ellipsis standing for the rest."""
    shown = ", ".join(_plain(name) for name in names[:limit])
    return shown + (", …" if len(names) > limit else "")


async def _emit_lease_denial_event(
    config: Config,
    state: ControllerState,
    uid: str,
    candidate: OnDemandCandidate,
    detail: Optional[str],
    now: datetime,
    *,
    structural: bool = False,
    not_before: Optional[datetime] = None,
) -> None:
    """Tell the pod's owner why its JIT lease was refused, via a Kubernetes Event.

    This is the app's documented 409: capacity, an SU budget or a policy gate.
    A network failure or a 5xx says nothing about the ask, and the rest of the
    non-retryable 4xx (a read-only service key, a schema mismatch) is an
    operator fault the pod's owner can neither read usefully nor act on -- it
    already gets a WARNING log line.  The one exception, a 404 for a name the
    pod itself supplied, has an Event of its own (``_emit_lease_rejected_event``).
    Throttled by ``_post_pending_status``, keyed on the app's reason and on
    whether it is *structural* -- the same reason moving between "retrying" and
    "waiting will not help" changes what the owner should do, so it is news.
    """
    if not config.ondemand_denial_event_enabled or not detail:
        return
    key_text = f"structural: {detail}" if structural else detail
    await _post_pending_status(
        config, state, uid, candidate.pod_name, candidate.pod_namespace,
        ("OnDemandLeaseDenied", key_text), now,
        lambda: emit_lease_denied_event(
            uid,
            candidate.pod_name,
            candidate.pod_namespace,
            detail,
            gpu_class=candidate.gpu_class_label,
            gpu_count=candidate.gpu_requested,
            structural=structural,
            not_before=not_before,
            support=_support_phrase(config) if structural else None,
            **_kind_kwargs(candidate.involved_kind),
        ),
        **_kind_kwargs(candidate.involved_kind),
    )


def _usage_group_source_phrase(source: Optional[str], config: Config) -> Optional[str]:
    """Where a candidate's usage group came from, in terms its owner recognises.

    *source* is ``OnDemandCandidate.usage_group_source``.  The default is the
    case that matters most: the owner never wrote that group anywhere, so
    without this they would have no idea where it came from.
    """
    if source == "label" and config.required_group_label:
        return f"from the pod's {config.required_group_label} label"
    if source == "annotation":
        return f"from the pod's {USAGE_GROUP_ANNOTATION} annotation"
    if source == "default":
        return "the cluster's default usage group, as the pod names none"
    return None


def _near_miss_hint(
    miss: NearMiss, gpu_class: str, group: Optional[str], config: Config
) -> Optional[str]:
    """Name the reservations the user holds that this pod narrowly misses.

    "No reservation matches" is the wrong thing to tell someone looking at one
    in the booking calendar, so when they hold a live booking of this class
    under another usage group, or one of another class, say so and say which
    of the pod's labels decides it.  *group* is the pod's own usage group for
    matching (``QueueEntry.group_label``).  ``None`` when there is nothing to
    add.  Stable while the user's bookings are: it ends up in a throttle key.
    """
    sentences: list[str] = []
    if miss.other_groups and config.required_group_label:
        pod_group = (
            f"this pod's usage group is {_quoted(group)}" if group
            else "this pod names no usage group"
        )
        sentences.append(
            f"You do have a gpu-class {gpu_class} reservation under usage group "
            f"{_listed(miss.other_groups)}, but {pod_group}; set its "
            f"{config.required_group_label} label to that group to use it."
        )
    if miss.other_classes:
        sentences.append(
            f"You do have a reservation for gpu-class "
            f"{_listed(miss.other_classes)}, but this pod's gpu-class label is "
            f"{gpu_class}."
        )
    return " ".join(sentences) or None


def _lease_rejected_message(
    candidate: OnDemandCandidate,
    detail: Optional[str],
    hint: Optional[str],
    config: Config,
) -> str:
    """What the owner of a pod whose lease ask the app answered 404 reads.

    Every name a 404 can be about came off the pod, so beside the app's own
    reason the message says which names were sent and where the usage group
    came from -- which the app cannot know -- and that waiting will not fix it.
    It is the throttle key (``_post_pending_status``), so it carries nothing
    that changes between retries.
    """
    what = (
        f"On-demand GPU lease for {candidate.gpu_requested} x "
        f"{candidate.gpu_class_label} was rejected by the reservation service"
    )
    if detail:
        what += f": {scrub(detail).rstrip('.')}."
    else:
        what += (
            ", which does not recognise the user, usage group or GPU class it named."
        )
    source = _usage_group_source_phrase(candidate.usage_group_source, config)
    subject, _ = _subject(candidate.involved_kind)
    sent = (
        f"The request named user {candidate.pod_namespace} (this {subject}'s namespace) "
        f"and usage group {_quoted(candidate.usage_group or '')}"
        + (f" ({source})" if source else "")
        + "."
    )
    todo = (
        "Waiting will not fix this: if the usage group is wrong, correct it and "
        f"recreate the {subject}; if these look right, {_support_phrase(config)}"
    )
    return " ".join(part for part in (what, sent, hint, todo) if part)


async def _emit_lease_rejected_event(
    config: Config,
    state: ControllerState,
    uid: str,
    candidate: OnDemandCandidate,
    detail: Optional[str],
    now: datetime,
) -> None:
    """Tell the pod's owner the app did not recognise a name its lease ask carried.

    The app answers 404 for an unknown or inactive user, usage group or GPU
    class, and all three come from the pod: its namespace, its group label or
    ``galends/usage-group`` annotation, its ``gpu-class`` label.  So unlike the
    rest of the non-retryable 4xx this is the pod owner's to fix -- a mistyped
    group label is the usual cause -- or at least theirs to report.  The retry
    keeps its exponential backoff; only the telling is new.  Emitted even
    without a ``detail``, because the names that were sent say enough on their
    own.  Rides the denial Event's switch: it is the app's refusal of the same
    ask.
    """
    if not config.ondemand_denial_event_enabled:
        return
    # Only a booking under another usage group is worth naming here: the usual
    # 404 is a mistyped group, and the user's bookings of other classes have
    # nothing to do with it.
    miss = state.near_miss_bookings(
        candidate.pod_namespace, candidate.gpu_class_label, candidate.group_label, now,
    )
    hint = _near_miss_hint(
        miss._replace(other_classes=()),
        candidate.gpu_class_label, candidate.group_label, config,
    )
    message = _lease_rejected_message(candidate, detail, hint, config)
    await _post_pending_status(
        config, state, uid, candidate.pod_name, candidate.pod_namespace,
        (LEASE_REJECTED_REASON, message), now,
        lambda: emit_pending_pod_event(
            uid, candidate.pod_name, candidate.pod_namespace, message,
            reason=LEASE_REJECTED_REASON,
            gpu_class=candidate.gpu_class_label, gpu_count=candidate.gpu_requested,
            **_kind_kwargs(candidate.involved_kind),
        ),
        **_kind_kwargs(candidate.involved_kind),
    )


# At most this many known class labels are listed in an UnknownGpuClass Event.
_KNOWN_CLASSES_SHOWN = 10


def _unknown_class_message(
    gpu_class: str, known: tuple[str, ...], config: Config, involved_kind: str = "Pod",
) -> str:
    """What the owner of a pod whose gpu-class label the app does not know reads.

    Lists the classes the app does know, because a typo is the likeliest cause
    and the list is how to spot one.  Changes only when that list does.
    """
    known_classes = (
        f"Known classes: {_listed(known, _KNOWN_CLASSES_SHOWN)}."
        if known else "The reservation service lists no GPU classes at all."
    )
    subject, _ = _subject(involved_kind)
    whose = "This Job's pod template's" if involved_kind == "Job" else "This pod's"
    return (
        f"{whose} gpu-class label is {_plain(gpu_class)}, which is not a GPU "
        f"class the reservation service knows, so no reservation can match it and "
        f"it cannot be admitted on demand. {known_classes} Correct the label and "
        f"recreate the {subject}; if it is right, {_support_phrase(config)}"
    )


async def _emit_unknown_class_event(
    config: Config,
    state: ControllerState,
    uid: str,
    pod_name: str,
    namespace: str,
    gpu_class: str,
    now: datetime,
    involved_kind: str = "Pod",
) -> None:
    """Tell the pod's owner its gpu-class label names no class the app knows.

    (A managed Job's owner, *involved_kind* ``"Job"``: its pod template's.)

    Only once the app has listed every class it *does* know
    (``state.gpu_classes_known``): before the first successful bulk class
    fetch a label can be missing from the map for want of data, and blaming the
    pod for the controller's own gap would be false.  A class created in the app
    since the last refresh can be reported for up to one fetch interval; the
    next attempt after the refresh proceeds normally.
    """
    if not state.gpu_classes_known or not config.pod_problem_event_enabled:
        return
    message = _unknown_class_message(
        gpu_class, tuple(sorted(state.gpu_class_ids)), config, involved_kind,
    )
    await _post_pending_status(
        config, state, uid, pod_name, namespace,
        (UNKNOWN_GPU_CLASS_REASON, message), now,
        lambda: emit_pending_pod_event(
            uid, pod_name, namespace, message,
            reason=UNKNOWN_GPU_CLASS_REASON, gpu_class=gpu_class,
            **_kind_kwargs(involved_kind),
        ),
        **_kind_kwargs(involved_kind),
    )


def _no_gpu_request_message(gpu_class: str, config: Config) -> str:
    """What the owner of a gpu-class pod that requests no GPUs reads.

    Constant per class, so the shared throttle restates it only on its repeat.
    """
    return (
        f"This pod has the gpu-class label {_plain(gpu_class)} but requests no "
        f"GPUs: no container sets an nvidia.com/gpu resource limit or request. "
        f"The GPU reservation controller ignores it -- it will not be admitted "
        f"under a reservation or on demand. Set resources.limits nvidia.com/gpu "
        f"on the container that needs the GPU and recreate the pod, or remove the "
        f"gpu-class label if it needs none; if this is wrong, "
        f"{_support_phrase(config)}"
    )


async def _emit_no_gpu_request_event(
    config: Config,
    state: ControllerState,
    uid: str,
    pod_name: str,
    namespace: str,
    gpu_class: str,
    now: datetime,
) -> None:
    """Tell the pod's owner a gpu-class pod requesting no GPUs is ignored.

    Such a pod has nothing for a reservation to hold: the app refuses a
    ``gpu_count`` of 0 on every create shape (422), and admitting it under a
    booking would only put a CPU-only pod on a GPU node.  So no path takes it,
    and this Event is the whole of the controller's response -- told on first
    sight and each watch resync, on the shared pending-status throttle, like
    the other problems with the pod itself.
    """
    if not config.pod_problem_event_enabled:
        return
    message = _no_gpu_request_message(gpu_class, config)
    await _post_pending_status(
        config, state, uid, pod_name, namespace,
        (NO_GPU_REQUEST_REASON, message), now,
        lambda: emit_pending_pod_event(
            uid, pod_name, namespace, message,
            reason=NO_GPU_REQUEST_REASON, gpu_class=gpu_class, gpu_count=0,
        ),
    )


# ---------------------------------------------------------------------------
# Per-GPU cpu / memory limits: refusing a pod that asks for too much
# ---------------------------------------------------------------------------


# The reason a pod or a Job is refused for its cpu / memory per GPU, on
# pod.refused and job.not_admissible alike.
EXCEEDS_PER_GPU_LIMIT = "exceeds_per_gpu_limit"


def _per_gpu_limit_excess(
    state: ControllerState, pod, gpu_class: str, gpus: int
) -> tuple[LimitExcess, ...]:
    """What *pod* requests beyond its class's per-GPU cpu / memory limits.

    Empty when it is within them -- or when the class bounds nothing, which is
    also every class before the first node snapshot (fail-open, like the
    guards).  The pod's own requests are only read when there is a limit to
    hold them to.
    """
    limits = state.per_gpu_limits.get(gpu_class)
    if not limits:
        return ()
    return per_gpu_limit_excess(get_pod_cpu_memory_requests(pod), gpus, limits)


def _gpus_phrase(gpus: int) -> str:
    return "1 GPU" if gpus == 1 else f"{gpus} GPUs"


def _amount_phrase(resource: str, qty) -> str:
    """``8 CPUs``, ``1 CPU``, ``64Gi of memory`` -- for an Event message."""
    text = format_quantity(resource, qty)
    if resource == "cpu":
        return f"{text} CPU" if qty == 1 else f"{text} CPUs"
    return f"{text} of {resource}"


def _excess_phrases(
    gpus: int, excess: tuple[LimitExcess, ...]
) -> tuple[str, str]:
    """``("32 CPUs with 2 GPUs", "8 CPUs per GPU -- 16 CPUs for 2 GPUs")``.

    What is requested and what the GPUs allow, naming only what is over: as the
    per-GPU limit and as the total the GPU count allows, because the allowance
    scaling with GPUs is the rule the owner has to apply.  Shared by the pod's
    Event and a Job's, so the two state the rule identically.
    """
    requested = " and ".join(_amount_phrase(e.resource, e.requested) for e in excess)
    per_gpu = " and ".join(_amount_phrase(e.resource, e.per_gpu) for e in excess)
    allowed = (
        ""
        if gpus == 1
        else " -- " + " and ".join(_amount_phrase(e.resource, e.allowed) for e in excess)
        + f" for {_gpus_phrase(gpus)}"
    )
    return f"{requested} with {_gpus_phrase(gpus)}", f"{per_gpu} per GPU{allowed}"


def _exceeds_per_gpu_limit_message(
    gpu_class: str, gpus: int, excess: tuple[LimitExcess, ...], config: Config
) -> str:
    """What the owner of a pod refused for asking too much cpu or memory reads.

    Built from the pod's requests and the class's limits alone, so it changes
    only when one of those does and the shared throttle restates it only on its
    repeat.
    """
    requested, allowed = _excess_phrases(gpus, excess)
    lower = " and ".join(e.resource for e in excess)
    request_word = "request" if len(excess) == 1 else "requests"
    return (
        f"This pod requests {requested}, but gpu-class {_plain(gpu_class)} nodes "
        f"allow at most {allowed}. "
        f"The GPU reservation controller will not admit it, under a reservation "
        f"or on demand: a pod taking more than its GPUs' share of a node would "
        f"leave too little for the node's other GPUs. Lower the pod's {lower} "
        f"{request_word} (a limit stands in for an unset request; init "
        f"containers count too) and recreate it; if this is wrong, "
        f"{_support_phrase(config)}"
    )


def _job_limit_excess(state: ControllerState, job: ManagedJob) -> tuple[LimitExcess, ...]:
    """What each of *job*'s pods requests beyond its class's per-GPU limits.

    A Job is judged once, as a whole, before it is admitted -- each of its pods
    is one template, so one verdict covers them all -- and its pods are not
    judged again one by one (``_try_apply_toleration`` skips a Job's pod): a
    replacement pod of a running Job refused after a limit tightened would
    leave its gang short, and the start timeout would stop the whole Job over
    a pod identical to the ones already running.  Empty when the Job is within
    its class's limits, or the class bounds nothing.
    """
    limits = state.per_gpu_limits.get(job.gpu_class_label or "")
    if not limits:
        return ()
    return per_gpu_limit_excess(job.pod_requests or {}, job.gpus_per_pod, limits)


def _job_limit_clause(job: ManagedJob, excess: tuple[LimitExcess, ...]) -> str:
    """The per-GPU limit, as one clause of a ``JobNotAdmissible`` message."""
    requested, allowed = _excess_phrases(job.gpus_per_pod, excess)
    return (
        f"each of its pods requests {requested}, but gpu-class "
        f"{_plain(job.gpu_class_label or '')} nodes allow at most {allowed} "
        f"(lower the pod template's {' and '.join(e.resource for e in excess)}: "
        f"a limit stands in for an unset request, and init containers count too)"
    )


async def _refuse_over_per_gpu_limits(
    config: Optional[Config],
    state: ControllerState,
    uid: str,
    pod_name: str,
    namespace: str,
    gpu_class: str,
    gpus: int,
    excess: tuple[LimitExcess, ...],
    now: datetime,
    *,
    tell: bool = True,
) -> None:
    """Record that a pod was refused admission for its cpu / memory per GPU,
    and tell its owner.

    The caller has already taken the pod off whichever path it was on; this is
    the log line and the ``ExceedsPerGpuLimit`` Event.  Told on the shared
    pending-status throttle, like the other problems with the pod itself, and
    only when *config* is given and *tell* is set (a pod not Pending has no one
    waiting on it).  The refusal is re-judged whenever the pod is next routed --
    each watch resync -- so a pod refused before its class's nodes were
    relabelled is admitted once they allow it.
    """
    by_resource = {e.resource: e for e in excess}
    cpu = by_resource.get("cpu")
    memory = by_resource.get("memory")
    log.info("%s", kv(
        event="pod.refused", ns=namespace, pod=pod_name, clabel=gpu_class,
        gpus=gpus, reason=EXCEEDS_PER_GPU_LIMIT,
        cpu=format_quantity("cpu", cpu.requested) if cpu else None,
        cpu_per_gpu=format_quantity("cpu", cpu.per_gpu) if cpu else None,
        memory=format_quantity("memory", memory.requested) if memory else None,
        memory_per_gpu=format_quantity("memory", memory.per_gpu) if memory else None,
    ))
    if not tell or config is None or not config.pod_problem_event_enabled:
        return
    message = _exceeds_per_gpu_limit_message(gpu_class, gpus, excess, config)
    await _post_pending_status(
        config, state, uid, pod_name, namespace,
        (EXCEEDS_PER_GPU_LIMIT_REASON, message), now,
        lambda: emit_pending_pod_event(
            uid, pod_name, namespace, message,
            reason=EXCEEDS_PER_GPU_LIMIT_REASON, gpu_class=gpu_class, gpu_count=gpus,
        ),
    )


# At most this many node names are listed per value in a
# node_limits.inconsistent line; a class can have hundreds of nodes.
_LIMIT_NODES_SHOWN = 5


def _limit_text(resource: str, limits: dict) -> Optional[str]:
    qty = limits.get(resource)
    return None if qty is None else format_quantity(resource, qty)


def _per_gpu_limit_breakdown(nodes: dict[str, dict]) -> str:
    """Which of a class's nodes declare what, for each resource they disagree on.

    ``cpu_per_gpu 8 on gpu-b1; 16 on gpu-a1, gpu-a2; not set on gpu-c1`` --
    strictest first, as that is the value in force, and "not set" last.
    """
    parts = []
    for resource in PER_GPU_LIMIT_KEYS:
        groups: dict[Optional[object], list[str]] = {}
        for node in sorted(nodes):
            groups.setdefault(nodes[node].get(resource), []).append(node)
        if len(groups) < 2:
            continue
        ordered = sorted(
            groups.items(), key=lambda item: (item[0] is None, item[0] or 0),
        )
        phrases = []
        for qty, names in ordered:
            shown = ", ".join(names[:_LIMIT_NODES_SHOWN])
            if len(names) > _LIMIT_NODES_SHOWN:
                shown += f" (+{len(names) - _LIMIT_NODES_SHOWN} more)"
            value = "not set" if qty is None else format_quantity(resource, qty)
            phrases.append(f"{value} on {shown}")
        parts.append(f"{resource}_per_gpu " + "; ".join(phrases))
    return ". ".join(parts)


def _refresh_per_gpu_limits(
    state: ControllerState, declared: dict[str, dict[str, dict]]
) -> None:
    """Adopt the per-GPU limits one good node snapshot declared, and say what moved.

    Every queue tick and the startup seed call it, so a node that joins, leaves
    or is relabelled is noticed within one ``QUEUE_PROCESSOR_INTERVAL``.  Only a
    class whose nodes' declarations changed says anything -- a quiet cluster,
    and one that does not use the labels, logs nothing:

    - ``node_limits.changed`` (INFO) when the limits the class enforces move --
      at startup, from nothing;
    - ``node_limits.inconsistent`` (WARNING) when its nodes disagree, naming
      which declare what, since every pod of the class is held to the strictest;
    - ``node_limits.consistent`` (INFO) when nodes that disagreed now agree.
    """
    for change in state.install_per_gpu_limits(declared):
        if change.old != change.new:
            log.info("%s", kv(
                event="node_limits.changed", clabel=change.gpu_class,
                nodes=len(change.nodes),
                **changes({
                    f"{resource}_per_gpu": (
                        _limit_text(resource, change.old),
                        _limit_text(resource, change.new),
                    )
                    for resource in PER_GPU_LIMIT_KEYS
                    if change.old.get(resource) != change.new.get(resource)
                }),
            ))
        if not change.agrees:
            log.warning("%s", kv(
                event="node_limits.inconsistent", clabel=change.gpu_class,
                nodes=len(change.nodes),
                cpu_per_gpu=_limit_text("cpu", change.new),
                memory_per_gpu=_limit_text("memory", change.new),
                detail=(
                    f"{_per_gpu_limit_breakdown(change.nodes)}. Every pod of the "
                    f"class is held to the strictest value, so it is refused even "
                    f"where a node would allow more; make the nodes agree, or give "
                    f"the differing ones a GPU class of their own"
                ),
            ))
        elif not change.agreed_before:
            log.info("%s", kv(
                event="node_limits.consistent", clabel=change.gpu_class,
                nodes=len(change.nodes),
                cpu_per_gpu=_limit_text("cpu", change.new),
                memory_per_gpu=_limit_text("memory", change.new),
            ))


def _placement_nodes(
    placement: Optional[NodePlacement],
    class_nodes: Optional[Iterable[str]],
    node_labels: dict[str, dict[str, str]],
) -> Optional[frozenset[str]]:
    """The nodes of a GPU class a pod's node placement allows, if it narrows them.

    ``None`` -- treat the pod as unconstrained -- when it has no placement,
    when the class's nodes are not known yet, when any of them has no recorded
    labels (a pod is never held on data the controller lacks, as with guards 1b
    and 5), or when the placement allows every node of the class (a node
    selector that restates the GPU class, say).  Otherwise the allowed subset,
    which may be empty.  ``controller.placement_nodes``, which claims are
    measured with too, so a claim and the ask it is netted off agree.
    """
    return placement_nodes(placement, class_nodes, node_labels)


# A pod's placement is quoted back to its owner and logged, and nothing bounds
# how many affinity terms a pod may carry.
_PLACEMENT_MAX_CHARS = 200


def _placement_text(placement: NodePlacement) -> str:
    """*placement* in a line fit for an Event message or a log field."""
    text = scrub(placement.describe())
    if len(text) > _PLACEMENT_MAX_CHARS:
        text = text[:_PLACEMENT_MAX_CHARS] + "…"
    return text


def _no_matching_node_message(
    gpu_class: str,
    placement: NodePlacement,
    class_nodes: int,
    other_classes: tuple[str, ...],
    config: Config,
) -> str:
    """What the owner of a pod whose node constraints rule out its whole GPU
    class reads.

    Names the GPU classes whose nodes the constraints *do* match, since asking
    for one class's hardware under another's label is the likeliest mistake
    after a mistyped host name.
    """
    elsewhere = (
        f" It does match nodes of GPU class {_listed(other_classes)}, so the "
        f"pod's gpu-class label may be what is wrong."
        if other_classes else ""
    )
    return (
        f"This pod's {_placement_text(placement)} matches none of the "
        f"{class_nodes} schedulable node(s) of GPU class {_plain(gpu_class)}, so "
        f"it could not start on any of them and no on-demand lease is being "
        f"requested for it.{elsewhere} Correct the node selector or affinity and "
        f"recreate the pod; if it is right, the nodes it names may be cordoned or "
        f"out of service, so {_support_phrase(config)}"
    )


def _node_size_phrases(
    requests: Mapping[str, Decimal], most: Mapping[str, Decimal]
) -> tuple[str, str]:
    """``("200 CPUs", "at most 64 CPUs")``: what a pod too big for every node of
    its class requests, and the *most* any of them has (``most_if_none_fits``).

    Names only what is over.  A pod that is over on nothing alone, because the
    nodes with enough of one resource lack another, has all of it named.  Bytes
    are rounded down to whole GiB, since a kubelet reports 263842940Ki.
    """
    over = {name for name in most if requests[name] > most[name]}
    named = sorted(over or most)
    requested = " and ".join(_amount_phrase(name, requests[name]) for name in named)
    available = " and ".join(
        _amount_phrase(name, qty - qty % 2**30 if name != "cpu" and qty >= 2**30 else qty)
        for name, qty in ((name, most[name]) for name in named)
    )
    return requested, f"at most {available}" + ("" if over else ", on different nodes")


def _exceeds_node_size_message(
    gpu_class: str,
    requested: str,
    available: str,
    placement: Optional[NodePlacement],
    config: Config,
) -> str:
    """What the owner of a pod no node of its GPU class could hold reads.

    *placement* is given when the pod's own node constraints narrow the class,
    since a node they rule out may be big enough.
    """
    allowed = (
        f" that its {_placement_text(placement)} allows" if placement is not None else ""
    )
    return (
        f"This pod requests {requested}, more than any one schedulable node of "
        f"GPU class {_plain(gpu_class)}{allowed} has ({available}), so it could "
        f"not start there even with a node to itself and no on-demand lease is "
        f"being requested for it. Lower the request and recreate the pod (every "
        f"container counts, init containers too, and a limit stands in for an "
        f"unset request); if it is right, a larger node may be cordoned or out of "
        f"service, so {_support_phrase(config)}"
    )


def _waiting_for_node_message(
    gpu_class: str, placement: NodePlacement, gpus: int
) -> str:
    """What the owner of a pod waiting for room on the nodes it allows reads.

    Carries no free-GPU count: the message is the throttle key, and a count
    would make every change in occupancy a new Event.
    """
    return (
        f"No node of GPU class {_plain(gpu_class)} that this pod's "
        f"{_placement_text(placement)} allows has {gpus} GPU(s) free, so no "
        f"on-demand lease is being requested yet: one would be charged while the "
        f"pod waited. It is retried until one of those nodes has room. Widening "
        f"or removing the node selector or affinity would let it use the class's "
        f"other nodes."
    )


async def _emit_placement_event(
    config: Config,
    state: ControllerState,
    uid: str,
    candidate: OnDemandCandidate,
    reason: str,
    message: str,
    now: datetime,
) -> None:
    """Tell the owner of a JIT candidate that no node it may use can take it
    (``NoMatchingNode``, ``ExceedsNodeSize``, ``WaitingForNode``), on the
    pending-status throttle."""
    if not config.pod_problem_event_enabled:
        return
    await _post_pending_status(
        config, state, uid, candidate.pod_name, candidate.pod_namespace,
        (reason, message), now,
        lambda: emit_pending_pod_event(
            uid, candidate.pod_name, candidate.pod_namespace, message,
            reason=reason, gpu_class=candidate.gpu_class_label,
            gpu_count=candidate.gpu_requested,
            **_kind_kwargs(candidate.involved_kind),
        ),
        **_kind_kwargs(candidate.involved_kind),
    )


def _annotation_problem_clause(problem: AnnotationProblem) -> str:
    """One ignored annotation, described for the pod's owner.

    Shared by the ``AnnotationIgnored`` notice and by ``NoReservation``, which
    names an ignored annotation in place of the missing input it explains.
    """
    value = _quoted(problem.value)
    if problem.reason == "not_enabled":
        return (
            f"its {problem.annotation} annotation ({value}) has no effect, because "
            f"best-effort admission is not enabled on this cluster"
        )
    if problem.annotation == MIN_RUNTIME_ANNOTATION:
        return (
            f"its {problem.annotation} annotation is {value}, which is not a whole "
            f"number of seconds greater than zero"
        )
    accepted = ", ".join(f"'{v}'" for v in sorted(RUNTIME_GUARANTEE_VALUES))
    return (
        f"its {problem.annotation} annotation is {value}, which is not a value it "
        f"accepts ({accepted})"
    )


def _annotation_notice_message(
    problems: list[AnnotationProblem], *, config: Config
) -> str:
    """What the owner of an on-demand candidate with ignored annotations reads.

    A candidate can only have an ignored runtime if the cluster default stood
    in for it, and an ignored runtime guarantee means it is charged a lease.
    """
    one = len(problems) == 1
    parts = [
        f"Ignored {'an annotation' if one else 'annotations'} on this pod: "
        + "; ".join(_annotation_problem_clause(p) for p in problems) + "."
    ]
    if any(p.annotation == MIN_RUNTIME_ANNOTATION for p in problems):
        parts.append(
            f"The cluster's default minimum runtime of "
            f"{config.default_min_runtime_seconds} seconds is used instead."
        )
    if any(p.annotation == RUNTIME_GUARANTEE_ANNOTATION for p in problems):
        parts.append(
            "It is admitted with a guaranteed runtime, charged like any "
            "on-demand lease, rather than on a best-effort basis."
        )
    parts.append(
        f"To change that, correct the {'annotation' if one else 'annotations'} "
        f"and recreate the pod."
    )
    return " ".join(parts)


async def _emit_annotation_notice(
    config: Config,
    state: ControllerState,
    uid: str,
    pod_name: str,
    namespace: str,
    problems: list[AnnotationProblem],
    now: datetime,
) -> None:
    """Tell the owner of a pod that went ahead which of its annotations were ignored.

    For an on-demand candidate -- running on the cluster's default runtime, or
    charged a lease it asked to be spared -- where the annotation changed the
    outcome but nothing else reports it.  A pod no path will admit is told the
    same thing inside ``NoReservation`` instead, and one queued for a booking
    inside its reservation-wait Event, where in both it is why the pod cannot
    start on demand.

    On its own topic (``PENDING_TOPIC_ANNOTATIONS``): an ignored annotation
    stays true whatever holds the pod, so sharing the hold's key would make the
    two alternate and restate each other on every retry.
    """
    if not config.pod_problem_event_enabled or not problems:
        return
    message = _annotation_notice_message(problems, config=config)
    await _post_pending_status(
        config, state, uid, pod_name, namespace,
        (ANNOTATION_IGNORED_REASON, message), now,
        lambda: emit_pending_pod_event(
            uid, pod_name, namespace, message, reason=ANNOTATION_IGNORED_REASON,
        ),
        topic=PENDING_TOPIC_ANNOTATIONS,
    )


def _ondemand_ineligibility(
    config: Config,
    *,
    min_runtime: Optional[int],
    best_effort: bool,
    usage_group: Optional[str],
    problems: list[AnnotationProblem],
    has_usage_group_annotation: bool,
) -> list[str]:
    """Why a Pending pod does not qualify for on-demand admission, one clause each.

    Mirrors the ``jit_eligible`` test in ``pod_watch_loop``: on-demand admission
    switched off, no usable minimum runtime (unless best-effort stands in for
    one), no usage group.  An ignored annotation is named in place of the
    "has none" clause it explains, so the owner reads what to correct rather
    than only what is missing.  Empty when the pod qualifies.
    """
    if not config.ondemand_lease_enabled:
        return ["on-demand admission is not enabled on this cluster"]
    reasons: list[str] = []
    if min_runtime is None and not best_effort:
        runtime_problems = [p for p in problems if p.annotation == MIN_RUNTIME_ANNOTATION]
        reasons.extend(_annotation_problem_clause(p) for p in runtime_problems)
        if not runtime_problems:
            reasons.append(
                f"it has no {MIN_RUNTIME_ANNOTATION} annotation saying how long it "
                f"needs to run, in seconds"
            )
        # A runtime-guarantee annotation that could have stood in for the runtime.
        reasons.extend(
            _annotation_problem_clause(p) for p in problems
            if p.annotation == RUNTIME_GUARANTEE_ANNOTATION
        )
    if usage_group is None:
        if config.required_group_label:
            clause = (
                f"it has no {config.required_group_label} label naming its usage group"
            )
            if has_usage_group_annotation:
                clause += (
                    f" (the {USAGE_GROUP_ANNOTATION} annotation is not used on this "
                    f"cluster)"
                )
        else:
            clause = f"it has no {USAGE_GROUP_ANNOTATION} annotation naming its usage group"
        reasons.append(clause)
    return reasons


def _joined(clauses: Sequence[str]) -> str:
    """*clauses* as one list in prose: ``a``, ``a; and b``, ``a; b; and c``.

    Semicolons rather than commas, because the clauses themselves have commas.
    """
    if len(clauses) > 1:
        return "; ".join(clauses[:-1]) + "; and " + clauses[-1]
    return clauses[0]


def _no_reservation_message(
    namespace: str,
    gpu_class: str,
    group: Optional[str],
    reasons: list[str],
    hint: Optional[str],
    config: Config,
) -> str:
    """What the owner of a pod that no path will admit reads.

    States what the pod was matched on, every reason it cannot be admitted on
    demand, any booking it narrowly misses, and what to do.  The throttle key,
    so nothing in it changes between evaluations of an unchanged pod.
    """
    matched_on = f"user {namespace}, gpu-class {gpu_class}"
    if config.required_group_label and group:
        matched_on += f", usage group {_plain(group)}"
    if config.ondemand_lease_enabled:
        todo = (
            f"correct the pod and recreate it, or book a gpu-class {gpu_class} "
            f"reservation."
        )
    else:
        todo = f"book a gpu-class {gpu_class} reservation to run it."
    todo = ("Otherwise, " + todo) if hint else (todo[0].upper() + todo[1:])
    return " ".join(part for part in (
        f"No GPU reservation matches this pod ({matched_on}), and it cannot be "
        f"admitted on demand: {_joined(reasons)}.",
        hint,
        todo,
    ) if part)


async def _emit_no_reservation_event(
    config: Config,
    state: ControllerState,
    uid: str,
    pod_name: str,
    namespace: str,
    gpu_class: str,
    group: Optional[str],
    reasons: list[str],
    now: datetime,
) -> None:
    """Tell the owner of a Pending pod that nothing will admit it as written.

    The pod matches no reservation, open or future, and does not qualify for
    on-demand admission, so no path will ever pick it up; before this it logged
    ``pod.left_pending`` at DEBUG and nothing else, and sat Pending indefinitely.
    *reasons* are ``_ondemand_ineligibility``'s clauses; a booking the user
    holds that the pod narrowly misses is named too.
    """
    if not config.pod_problem_event_enabled or not reasons:
        return
    hint = _near_miss_hint(
        state.near_miss_bookings(namespace, gpu_class, group, now),
        gpu_class, group, config,
    )
    message = _no_reservation_message(namespace, gpu_class, group, reasons, hint, config)
    await _post_pending_status(
        config, state, uid, pod_name, namespace,
        (NO_RESERVATION_REASON, message), now,
        lambda: emit_pending_pod_event(
            uid, pod_name, namespace, message,
            reason=NO_RESERVATION_REASON, gpu_class=gpu_class,
        ),
    )


def _gpus(n: int) -> str:
    """``1 GPU``, ``2 GPUs``."""
    return f"{n} GPU" if n == 1 else f"{n} GPUs"


def _reservation_phrase(entry: QueueEntry) -> str:
    """A queued pod's reservation, as its owner would find it in the calendar.

    Absolute instants only: the result ends up in a throttle key, so anything
    relative ("opens in 20 minutes") would make every evaluation a change.
    """
    r = entry.reservation
    return (
        f"GPU reservation #{r.id} ({r.gpu_count} x {entry.gpu_class_label}, "
        f"{local_display(slot_start(r))} to {local_display(slot_end(r))})"
    )


def _ondemand_meanwhile(entry: QueueEntry, when: str) -> Optional[str]:
    """Why the pod cannot start on demand *when* (``before then``, ...), if
    routing recorded why (``QueueEntry.ondemand_ineligibility``)."""
    if not entry.ondemand_ineligibility:
        return None
    return (
        f"It cannot be admitted on demand {when}: "
        f"{_joined(entry.ondemand_ineligibility)}."
    )


def _holders_phrase(names: tuple[str, ...], others: int) -> Optional[str]:
    """The pods holding a reservation: up to three of the owner's by name,
    the rest counted (``ControllerState.reservation_holders``)."""
    shown = names[:3]
    hidden = len(names) - len(shown) + others
    if not shown:
        return f"{hidden} other pod{'s' if hidden != 1 else ''}" if hidden else None
    named = (
        f"your pod{'s' if len(shown) > 1 else ''} "
        + ", ".join(_plain(name) for name in shown)
    )
    return named + (f" and {hidden} other{'s' if hidden != 1 else ''}" if hidden else "")


def _waiting_for_reservation_message(entry: QueueEntry) -> str:
    """What the owner of a pod queued for a reservation not yet open reads."""
    return " ".join(part for part in (
        f"Waiting for your {_reservation_phrase(entry)} to open; this pod will be "
        f"admitted shortly after it does.",
        _ondemand_meanwhile(entry, "before then"),
    ) if part)


def _reservation_full_message(
    entry: QueueEntry, free: int, names: tuple[str, ...], others: int
) -> str:
    """What the owner of a pod whose reservation is open but taken reads.

    Names the owner's pods holding it, since a forgotten notebook server is
    the usual cause and the name is how to find it.  Changes as those pods
    come and go -- each a real change of status, told straight away.
    """
    held = _holders_phrase(names, others)
    if free:
        what = (
            f"Your {_reservation_phrase(entry)} has only {free} of its "
            f"{entry.reservation.gpu_count} GPUs free, and this pod requests "
            f"{entry.gpu_requested}" + (f"; the rest are in use by {held}" if held else "")
            + "."
        )
    else:
        what = (
            f"Your {_reservation_phrase(entry)} is fully in use"
            + (f" by {held}" if held else "") + "."
        )
    enough = _gpus(entry.gpu_requested) + (" is" if entry.gpu_requested == 1 else " are")
    return " ".join(part for part in (
        what,
        f"This pod will be admitted as soon as {enough} free.",
        _ondemand_meanwhile(entry, "meanwhile"),
    ) if part)


def _reservation_too_small_message(entry: QueueEntry) -> str:
    """What the owner of a pod asking for more GPUs than its reservation holds reads.

    Routing queues a pod on a reservation too small for it only when its owner
    holds no larger one of the class, so booking one is the fix.
    """
    return " ".join(part for part in (
        f"This pod requests {_gpus(entry.gpu_requested)}, but your "
        f"{_reservation_phrase(entry)} holds only {entry.reservation.gpu_count}, "
        f"so the pod can never be admitted under it.",
        _ondemand_meanwhile(entry, "either"),
        f"Book a gpu-class {entry.gpu_class_label} reservation of at least "
        f"{_gpus(entry.gpu_requested)}, or lower the pod's nvidia.com/gpu request "
        f"and recreate it.",
    ) if part)


def _queued_status(
    state: ControllerState, entry: QueueEntry, now: datetime
) -> Optional[tuple[str, str]]:
    """What a pod on the reserved queue is waiting on: an Event reason and message.

    ``None`` when nothing holds it there but the queue's own cadence -- the
    window is open and has room, so the next attempt admits it, or an admission
    error is being retried, which is an operator's to see rather than the
    owner's.  Too small is checked first: waiting for such a reservation to
    open would be waiting for nothing.  It also implies the owner holds no
    larger one, so it waits, like ``NoReservation``, for a full reservation
    fetch (``state.reservations_known``).
    """
    r = entry.reservation
    if entry.gpu_requested > r.gpu_count:
        # Queued on a reservation too small only when its owner holds nothing
        # larger -- which only a full fetch can show (a push is a delta).
        if not state.reservations_known:
            return None
        return RESERVATION_TOO_SMALL_REASON, _reservation_too_small_message(entry)
    if now < slot_start(r):
        return WAITING_FOR_RESERVATION_REASON, _waiting_for_reservation_message(entry)
    free = state.available(r, exclude_uid=entry.pod_uid)
    if free < entry.gpu_requested:
        names, others = state.reservation_holders(
            r.id, entry.pod_namespace, exclude_uid=entry.pod_uid
        )
        return RESERVATION_FULL_REASON, _reservation_full_message(entry, free, names, others)
    return None


async def _tell_queued_status(
    config: Config,
    state: ControllerState,
    uid: str,
    entry: QueueEntry,
    now: datetime,
) -> None:
    """Tell the owner of a pod queued for one of their reservations what it waits on.

    A queued pod used to get no Event at all: kube-scheduler's
    ``FailedScheduling`` names only an untolerated taint, and the newest Event
    the controller had put on it could be a ``NoReservation`` from before its
    owner booked -- telling them to book what they already had.  Called where
    the pod is routed to the queue (first sight, each watch resync, and a JIT
    candidate rerouted to a booking) and on every queue-processor tick it
    stays queued, through the shared throttle, so a pod waiting all afternoon
    restates its status on the repeat interval and a change -- the window
    opening onto a full reservation, a holder ending -- is told at once.
    """
    if not config.reservation_wait_event_enabled:
        return
    status = _queued_status(state, entry, now)
    if status is None:
        return
    reason, message = status
    await _post_pending_status(
        config, state, uid, entry.pod_name, entry.pod_namespace,
        (reason, message), now,
        lambda: emit_pending_pod_event(
            uid, entry.pod_name, entry.pod_namespace, message, reason=reason,
            gpu_class=entry.gpu_class_label, gpu_count=entry.gpu_requested,
        ),
    )


def _admission_paused_message(
    guard: int, gpu_class: str, config: Config, involved_kind: str = "Pod",
) -> str:
    """What the owner of a pod held by class-wide guard *guard* reads.

    *guard* is 1 (meaning 1b -- the only guard-1 outcome that holds a class; 1a
    drops a pod or waits on the scheduler), 3 or 4, as in ``ondemand.gated``.

    The pod-facing sibling of ``_ondemand_gate_detail``: the same gates, told to
    a user instead of an operator.  So it says what is happening, that nothing
    about their pod needs to change, and who to ask if it lasts -- and leaves
    out what only an operator can act on: the capacity counts and, above all,
    the stuck holders' names, which are other users' pods (a pod's namespace is
    its owner's username).

    It must not change while the gate stands.  It is the throttle key
    (``_post_pending_status``), so a count or a timestamp in it would turn every
    retry into a "changed" status and restate the Event each time.

    Guard 4 under ``ONDEMAND_OVERCOMMIT_FIT`` is not a pause of the class --
    other jobs of it are still being started -- so its message says "limited"
    and, since this job's own size is now part of the answer, that a smaller or
    shorter one may start sooner.
    """
    subject, not_running = _subject(involved_kind)
    if guard == 4 and config.ondemand_overcommit_fit:
        return (
            f"On-demand GPU admission for gpu-class {gpu_class} is limited: fewer "
            f"{gpu_class} GPUs are online in the cluster than the reservation "
            f"service expects (for example, a GPU node is down or under "
            f"maintenance), and the ones that are online are already reserved "
            f"for part of the time this job would run, so it is not started "
            f"until enough of them are free for its whole minimum runtime. "
            f"Nothing about this {subject} needs to change; it {not_running} and the "
            f"controller keeps retrying on its own. A job asking for fewer GPUs "
            f"or a shorter galends/minimum-runtime-seconds may start sooner. If "
            f"this persists, {_support_phrase(config)}"
        )
    if guard == 4:
        cause = (
            f"the reservation service expects more {gpu_class} GPUs than are "
            f"currently online in the cluster (for example, a GPU node is down or "
            f"under maintenance), so no new on-demand jobs are started on this "
            f"GPU class until that is resolved"
        )
    elif guard == 3:
        cause = (
            f"jobs that already hold a reservation for {gpu_class} GPUs are still "
            f"waiting for the cluster to place them, and reserved jobs go first, "
            f"so no new on-demand jobs are started on this GPU class until they "
            f"are running"
        )
    else:  # guard 1b
        cause = (
            f"there are no {gpu_class} GPU nodes available in the cluster right now "
            f"(for example, they are all down for maintenance), so no new on-demand "
            f"jobs are started on this GPU class until one is back"
        )
    return (
        f"On-demand GPU admission for gpu-class {gpu_class} is paused: {cause}. "
        f"Nothing about this {subject} needs to change; it {not_running} and the "
        f"controller keeps retrying on its own. If this persists, "
        f"{_support_phrase(config)}"
    )


async def _emit_admission_paused_event(
    config: Config,
    state: ControllerState,
    uid: str,
    candidate: OnDemandCandidate,
    guard: int,
    now: datetime,
) -> None:
    """Tell the pod's owner that on-demand admission for its GPU class is paused.

    Guards 1b, 3 and 4 hold on-demand candidates of a class until something
    outside the pod changes -- a node of the class comes back, a stuck
    reservation holder schedules, or an operator reconciles app-side and
    physical capacity (or, under ``ONDEMAND_OVERCOMMIT_FIT``, enough of the
    remaining GPUs come free) -- so the app is never asked and there is no
    denial to relay.  The operator gets ``ondemand.gated`` every minute; the
    owner, who cannot read the controller's log, otherwise gets nothing but a
    pod that stays Pending.  Guard 5 is not told: it is per-ask fragmentation that clears
    as other jobs finish, i.e. a full cluster rather than a fault.

    Throttled by ``_post_pending_status`` on the same cadence as a lease denial,
    keyed on the message itself.
    """
    if not config.ondemand_pause_event_enabled:
        return
    message = _admission_paused_message(
        guard, candidate.gpu_class_label, config, candidate.involved_kind,
    )
    await _post_pending_status(
        config, state, uid, candidate.pod_name, candidate.pod_namespace,
        ("OnDemandAdmissionPaused", message), now,
        lambda: emit_admission_paused_event(
            uid,
            candidate.pod_name,
            candidate.pod_namespace,
            message,
            gpu_class=candidate.gpu_class_label,
            guard=guard,
            **_kind_kwargs(candidate.involved_kind),
        ),
        **_kind_kwargs(candidate.involved_kind),
    )


def _schedule_after_denial(
    candidate: OnDemandCandidate, attempt: LeaseAttempt, now: datetime
) -> None:
    """Set a candidate's next attempt after the app refused its ask.

    Shared by a create's 409 and a gate-coded withhold from the admission
    selection, which is the same refusal reached without the create.
    *Contended*: capacity or a budget window may free up, so keep the ordinary
    cadence -- or wait for ``not_before`` when the app knows when it clears.
    *Structural* (``retryable: false``, e.g. more GPUs than the class allows):
    every retry is refused alike, so back off like a fault rather than asking
    every 2-5 min forever, but keep checking -- an administrator can change the
    answer.

    A contended **capacity** refusal also marks the candidate as waiting for
    capacity, which a delegated batch offers again whatever its cooldown: the
    app's order then decides who gets capacity as it frees, rather than each
    pod's own retry clock (``_run_ondemand_admission_once``).
    """
    if attempt.structural:
        candidate.lease_error_count += 1
        candidate.next_attempt_at = _error_retry_at(now, candidate.lease_error_count)
    else:
        candidate.lease_error_count = 0
        candidate.next_attempt_at = _denial_retry_at(now, attempt.not_before)
    candidate.awaiting_capacity = (
        not attempt.structural and attempt.code in CAPACITY_DENIAL_CODES
    )


def _capacity_wait_message(gpu_class: str, involved_kind: str = "Pod") -> str:
    """What the owner of a pod the admission selection passed over reads.

    Generic on purpose: the message is the throttle key, and a count of the
    requests ahead, or of the GPUs free, would make every batch a new Event.
    """
    subject, _ = _subject(involved_kind)
    return (
        f"Waiting for GPU capacity in class {_plain(gpu_class)}; still retrying. "
        f"The GPUs free this round went to on-demand requests ahead of this one. "
        f"Nothing about this {subject} needs to change."
    )


async def _emit_capacity_wait_event(
    config: Config,
    state: ControllerState,
    uid: str,
    candidate: OnDemandCandidate,
    now: datetime,
) -> None:
    """Tell a candidate's owner it was passed over for capacity (``WaitingForCapacity``).

    Rides ``ONDEMAND_DENIAL_EVENT_ENABLED``, being the app's answer about the
    ask, on the pending-status throttle -- keyed on the reason and a message
    that does not change from batch to batch.
    """
    if not config.ondemand_denial_event_enabled:
        return
    message = _capacity_wait_message(candidate.gpu_class_label, candidate.involved_kind)
    await _post_pending_status(
        config, state, uid, candidate.pod_name, candidate.pod_namespace,
        (WAITING_FOR_CAPACITY_REASON, message), now,
        lambda: emit_pending_pod_event(
            uid, candidate.pod_name, candidate.pod_namespace, message,
            reason=WAITING_FOR_CAPACITY_REASON, gpu_class=candidate.gpu_class_label,
            gpu_count=candidate.gpu_requested,
            **_kind_kwargs(candidate.involved_kind),
        ),
        **_kind_kwargs(candidate.involved_kind),
    )


async def _handle_withheld(
    config: Config,
    state: ControllerState,
    uid: str,
    candidate: OnDemandCandidate,
    verdict: Optional[AdmissionWithheld],
    now: datetime,
) -> None:
    """Act on the app withholding a candidate from this admission batch.

    A gate's refusal is exactly the 409 the create would have returned, so it
    is handled as one -- the same backoff and the same ``OnDemandLeaseDenied``
    Event carrying the app's reason -- without spending a create on it.
    ``outranked`` (the capacity went to grants ahead of it), and a withhold
    with no reason the controller can read, wait for capacity: offered again in
    every delegated batch, and told with the generic ``WaitingForCapacity``
    notice rather than a count.
    """
    if verdict is not None and verdict.code is not None and not verdict.outranked:
        attempt = verdict.as_denial()
        _schedule_after_denial(candidate, attempt, now)
        log.info("%s", kv(
            event="ondemand.withheld", ns=candidate.pod_namespace,
            **_candidate_subject(candidate), clabel=candidate.gpu_class_label,
            gpus=candidate.gpu_requested, reason=attempt.code,
            retryable=attempt.app_retryable, detail=attempt.detail,
            retry_s=int((candidate.next_attempt_at - now).total_seconds()),
        ))
        await _emit_lease_denial_event(
            config, state, uid, candidate, attempt.detail, now,
            structural=attempt.structural, not_before=attempt.not_before,
        )
        return
    candidate.lease_error_count = 0
    candidate.awaiting_capacity = True
    candidate.next_attempt_at = _jittered_retry_at(now)
    log.info("%s", kv(
        event="ondemand.withheld", ns=candidate.pod_namespace,
        **_candidate_subject(candidate), clabel=candidate.gpu_class_label,
        gpus=candidate.gpu_requested,
        reason=verdict.code if verdict is not None else None,
        detail=verdict.detail if verdict is not None else None,
        retry_s=int((candidate.next_attempt_at - now).total_seconds()),
    ))
    await _emit_capacity_wait_event(config, state, uid, candidate, now)


async def _grant_and_admit(
    state: ControllerState,
    client: ReservationClient,
    config: Config,
    uid: str,
    candidate: OnDemandCandidate,
    ask: OnDemandAdmissionCandidate,
) -> bool:
    """Create the reservation for a preflight-approved candidate and admit its pod.

    (Formerly steps 6-7 of ``_try_request_lease``.)  Requests either a
    guaranteed JIT lease or — for a candidate that declared
    ``galends/runtime-guarantee: none`` — a zero-length, zero-SU best-effort
    stub.  Both are idempotent by pod UID; on grant, the pod is admitted under
    the reservation and, if admission does not land, a compensating cancel
    (``reason="controller-revoked"``) keeps it from dangling.

    The two differ **only** in the request built here.  Everything downstream —
    denial classification, the 2-5 min vs exponential backoff, the
    ``OnDemandLeaseDenied`` Event, the upsert, the admission, the compensating
    cancel — is shared, which is what keeps a best-effort 409 reaching the pod's
    owner by the same route as a lease's with no second implementation.

    Returns ``True`` if the candidate is done (admitted, or the pod went terminal
    while granting and the compensating cancel released the reservation);
    ``False`` to retry — ``candidate.next_attempt_at`` has been pushed forward.
    """
    now = datetime.now(timezone.utc)
    pod_ref = f"{candidate.pod_namespace}/{candidate.pod_name}"
    if candidate.best_effort:
        attempt = await client.create_best_effort_reservation(
            BestEffortReservationRequest(
                username=ask.username,
                group_name=ask.group_name,
                gpu_class_id=ask.gpu_class_id,
                gpu_count=ask.gpu_count,
                idempotency_key=ask.pod_uid,
                notes=f"best-effort admission for pod {pod_ref}",
            )
        )
    else:
        attempt = await client.create_ondemand_reservation(
            OnDemandReservationRequest(
                username=ask.username,
                group_name=ask.group_name,
                gpu_class_id=ask.gpu_class_id,
                gpu_count=ask.gpu_count,
                duration_seconds=ask.duration_seconds,
                idempotency_key=ask.pod_uid,
                notes=(
                    f"on-demand lease for job {pod_ref}: {_pods(candidate.pod_count)} "
                    f"x {_gpus(candidate.gpus_per_pod)}"
                    if candidate.job_uid is not None
                    else f"on-demand lease for pod {pod_ref}"
                ),
            )
        )
    if not attempt.granted:
        # Whatever else follows, this attempt says the ask did not fail for
        # want of capacity -- unless it is a capacity 409, which re-marks it.
        candidate.awaiting_capacity = False
        if attempt.status == LEASE_DENIED_STATUS:
            # The app refused the ask (409), and its envelope says whether waiting
            # can ever change that.  Both stay INFO: the pod's owner, not the
            # operator, is the one to act.
            _schedule_after_denial(candidate, attempt, now)
            log.info("%s", kv(
                event="lease.denied", ns=candidate.pod_namespace, **_candidate_subject(candidate),
                clabel=candidate.gpu_class_label, gpus=candidate.gpu_requested,
                status=attempt.status, reason=attempt.code,
                retryable=attempt.app_retryable, detail=attempt.detail,
                retry_s=int((candidate.next_attempt_at - now).total_seconds()),
            ))
            # Surface the app's reason on the pod itself: the retry cadence is
            # invisible to its owner, who otherwise sees only a pod that stays
            # Pending with nothing saying why.
            await _emit_lease_denial_event(
                config, state, uid, candidate, attempt.detail, now,
                structural=attempt.structural, not_before=attempt.not_before,
            )
        elif attempt.retryable:
            # A transient network/5xx failure: it says nothing about the ask, so
            # keep the ordinary cadence and the ordinary INFO line, and tell the
            # pod nothing.
            candidate.lease_error_count = 0
            log.info("%s", kv(
                event="lease.denied", ns=candidate.pod_namespace, **_candidate_subject(candidate),
                clabel=candidate.gpu_class_label, gpus=candidate.gpu_requested,
                status=attempt.status, detail=attempt.detail,
            ))
            candidate.next_attempt_at = _jittered_retry_at(now)
        else:
            # A fault waiting will not fix — a read-only service key, a schema
            # mismatch after an app upgrade, an unknown group name.  WARNING so
            # it clears an alerting threshold, and an exponential backoff so a
            # misconfigured deployment stops hammering the app per pod forever.
            candidate.lease_error_count += 1
            candidate.next_attempt_at = _error_retry_at(now, candidate.lease_error_count)
            log.warning("%s", kv(
                event="lease.error", ns=candidate.pod_namespace, **_candidate_subject(candidate),
                clabel=candidate.gpu_class_label, gpus=candidate.gpu_requested,
                status=attempt.status, fails=candidate.lease_error_count,
                retry_s=int((candidate.next_attempt_at - now).total_seconds()),
            ))
            if attempt.status == LEASE_NOT_FOUND_STATUS:
                # Of these faults, a 404 is the one the pod's owner caused: the
                # user, group and class it can name all came off the pod.
                await _emit_lease_rejected_event(
                    config, state, uid, candidate, attempt.detail, now
                )
        return False

    candidate.lease_error_count = 0
    candidate.awaiting_capacity = False
    lease = attempt.reservation
    if lease.status != "active":
        # A replayed key: the app answered with the reservation it first
        # created for this key, which has since been cancelled -- by this
        # controller's compensating cancel in a lifetime that has not kept the
        # count (a restart), or by someone else.  Admitting the pod under it
        # would run it with no live guarantee, so the next ask carries a key of
        # its own instead, soon: nothing is wrong with the ask itself.
        candidate.lease_attempt += 1
        candidate.next_attempt_at = _short_retry_at(now)
        log.info("%s", kv(
            event="lease.stale_replay", rid=lease.id, ns=candidate.pod_namespace,
            **_candidate_subject(candidate), poduid=ask.pod_uid,
            detail=f"reservation is {lease.status}; asking again under a new key",
        ))
        return False
    log.info("%s", kv(
        event="lease.granted", rid=lease.id, ns=candidate.pod_namespace,
        **_candidate_subject(candidate), clabel=candidate.gpu_class_label,
        gpus=candidate.gpu_requested,
        # A best-effort stub has no duration to report; omitted rather than
        # printed as a 0 that would read like a zero-length *lease*.
        lease_dur_s=None if candidate.best_effort else ask.duration_seconds,
        best_effort=candidate.best_effort or None,
    ))

    if candidate.job_uid is not None:
        return await _admit_job_under_lease(state, client, config, candidate, lease, now)

    async with state.reservation_lock:
        state.reservations = apply_push_to_active(state.reservations, [lease])
        entry = QueueEntry(
            pod_uid=uid,
            pod_name=candidate.pod_name,
            pod_namespace=candidate.pod_namespace,
            gpu_class_label=candidate.gpu_class_label,
            gpu_requested=candidate.gpu_requested,
            reservation=lease,
            next_attempt_at=now,
            group_label=candidate.group_label,
        )
        admitted_queue = await _try_apply_toleration(
            state, uid, entry, config.scheduling_gate_name, config=config
        )
        admitted = uid in state.occupancy.get(lease.id, {})
        if not admitted:
            log.warning("%s", kv(
                event="lease.admission_failed", rid=lease.id,
                ns=candidate.pod_namespace, **_candidate_subject(candidate),
                detail="issuing compensating cancel",
            ))
            if await client.cancel_reservation(lease.id, "controller-revoked"):
                # The key now names a cancelled reservation, which the app
                # would hand back to a replay of it: the next ask needs its own.
                # Only when the cancel landed -- if it did not, the lease is
                # still live, and replaying the key is how the next attempt
                # gets it back rather than leaving it charged and unused.
                candidate.lease_attempt += 1
            state.reservations = [r for r in state.reservations if r.id != lease.id]

    if admitted_queue:
        # Either admitted successfully, or the pod went terminal while we were
        # granting the lease (in which case the compensating cancel above
        # already released it) — either way the candidate is done.
        return True
    # Budget-full or a transient patch error: keep the candidate, which will
    # request a fresh lease on its next attempt (under a new key, when the
    # compensating cancel landed; under the same one, getting the still-live
    # lease back, when it did not).
    candidate.next_attempt_at = _jittered_retry_at(now)
    return False


async def _admit_job_under_lease(
    state: ControllerState,
    client: ReservationClient,
    config: Config,
    candidate: OnDemandCandidate,
    lease: ReservationResponse,
    now: datetime,
) -> bool:
    """Unsuspend an ``on-demand`` Job under the lease just granted in its name.

    The pod path's grant-then-admit, for a whole Job: the lease is upserted, the
    Job unsuspended under it (``_admit_job``, which records the attempt whose
    key the lease was asked under), and if that does not land the lease is
    given back with a compensating cancel -- moving the key on only when the
    cancel lands, as for a pod.  Held under ``reservation_lock`` like the pod
    path, so a fetch cannot swap the reservation set between the upsert and
    the cancel.  ``True`` when the candidate is done: admitted, or its Job is
    gone or no longer waiting.
    """
    job = state.jobs.get(candidate.job_uid or "")
    async with state.reservation_lock:
        state.reservations = apply_push_to_active(state.reservations, [lease])
        if job is not None and job.pending and await _admit_job(
            state, config, job, lease, now, attempt=candidate.lease_attempt,
        ):
            return True
        log.warning("%s", kv(
            event="lease.admission_failed", rid=lease.id, ns=candidate.pod_namespace,
            job=candidate.pod_name, detail="issuing compensating cancel",
        ))
        if await client.cancel_reservation(lease.id, "controller-revoked"):
            candidate.lease_attempt += 1
        state.reservations = [r for r in state.reservations if r.id != lease.id]
    if job is None or not job.pending:
        return True
    candidate.next_attempt_at = _jittered_retry_at(now)
    return False


async def _try_request_lease(
    state: ControllerState,
    client: ReservationClient,
    config: Config,
    uid: str,
    candidate: OnDemandCandidate,
) -> bool:
    """Single-pod JIT admission: preflight, then (if ready) grant + admit.

    Thin wrapper preserving the original bool contract — ``True`` = remove the
    candidate (rerouted, dropped, or admitted), ``False`` = keep it
    (``next_attempt_at`` pushed forward).  The batch orchestrator
    (``_run_ondemand_admission``) calls the two seams separately so it can insert
    the app's admission decision between preflight and grant.
    """
    status, ask = await _preflight_ondemand_candidate(state, config, uid, candidate)
    if status == _PREFLIGHT_READY:
        assert ask is not None
        return await _grant_and_admit(state, client, config, uid, candidate, ask)
    return status == _PREFLIGHT_REMOVE


class _Ready(NamedTuple):
    """A candidate preflight found ready, as the batch carries it to the grant."""

    uid: str
    candidate: OnDemandCandidate
    ask: OnDemandAdmissionCandidate
    fit: _FitInputs
    # Its retry time had passed.  A candidate waiting for capacity is offered
    # before then when delegation is on; if the app cannot be asked, only a due
    # one is granted, so a failed call never multiplies the creates.
    due: bool


def _build_admission_request(ready: list[_Ready]) -> OnDemandAdmissionRequest:
    """Flatten preflight-approved candidates into an app request body."""
    return OnDemandAdmissionRequest(candidates=[r.ask for r in ready])


def _map_granted_uids(ready: list[_Ready], granted: list[str]) -> list[str]:
    """The app's granted uids, in its order, keeping only ones it was offered.

    Only pods the controller actually *offered* can be granted: an unknown uid
    is ignored (the app chooses among the candidates but can never introduce a
    new one), so a buggy or malicious response can never make the controller
    admit a pod it did not independently deem eligible this round.  The order
    is the app's and is kept -- it is the ranking -- and a uid repeated is
    granted once, where it first appears.

    The uids are the asks' ``pod_uid`` -- each candidate's lease key, which is
    its pod UID until a reservation granted for it has been cancelled -- so
    that is what the result holds, and what the batch looks a grant up by.
    """
    offered = {r.ask.pod_uid for r in ready}
    result: list[str] = []
    for uid in granted:
        if uid not in offered:
            log.warning("%s", kv(event="ondemand.unknown_grant", poduid=uid))
        elif uid not in result:
            result.append(uid)
    return result


async def _run_ondemand_admission_once(
    state: ControllerState,
    client: ReservationClient,
    config: Config,
) -> None:
    """Run one on-demand admission pass.

    Preflights every due candidate (FIFO by creation time) -- and, when
    delegation is on, every candidate waiting for capacity, whatever its
    cooldown -- offers the survivors to the app, and creates + admits a
    reservation for each granted candidate **in the order the app returned**.

    **Who is offered.**  Without delegation a candidate is tried when its
    retry time comes.  With it, a candidate the app withheld for capacity, or
    whose create a capacity gate refused, is offered in every batch until its
    answer changes: the app ranks the waiters, so capacity freed between queue
    ticks goes to the one it ranks first rather than to whichever pod's retry
    clock happens to come round.  The app answers the whole batch in one
    read-only call, so this costs no create per waiter.

    **Guards 4 and 5 are judged twice.**  Preflight judges each candidate on
    its own; the grant loop judges each again, in grant order, against what
    the grants ahead of it took (``_hold_on_fit``) -- so on the scarcest
    physical capacity it is the app's order, not creation order, that decides.
    Neither needs a tally there: a granted lease is upserted into
    ``state.reservations`` before the next grant is judged (guard 4), and its
    admitted pod is a claim on the node openings until it binds (guard 5,
    ``ControllerState.node_claims``) -- a claim that outlives the batch, so the
    next batch cannot grant the same opening again either.

    **What is not granted.**  A candidate the app withheld is handled by its
    reason (``_handle_withheld``).  If the app cannot be asked, every *due*
    survivor is granted -- the behaviour without delegation -- and a waiter
    offered early keeps its own retry time.
    """
    now = datetime.now(timezone.utc)
    ordered = sorted(
        # Not named `kv` — that is the log-field renderer imported module-wide.
        state.ondemand_candidates.items(), key=lambda item: item[1].pod_created_at
    )
    ready: list[_Ready] = []
    for uid, candidate in ordered:
        due = now >= candidate.next_attempt_at
        if not due and not (
            candidate.awaiting_capacity and config.ondemand_delegate_admission
        ):
            continue
        status, ask, fit = await _preflight_with_fit(state, config, uid, candidate)
        if status == _PREFLIGHT_READY:
            assert ask is not None and fit is not None
            ready.append(_Ready(uid, candidate, ask, fit, due))
            continue
        # Held or dropped by the controller's own checks: whatever it waits for
        # now, it is not the app's capacity.
        candidate.awaiting_capacity = False
        if status == _PREFLIGHT_REMOVE:
            state.remove_ondemand_candidate(uid)
        # _PREFLIGHT_RETRY: leave in place; next_attempt_at already stamped.

    if not ready:
        return

    # Default: grant every candidate that was due, in creation order.  When
    # delegation is enabled and the app answers, its order and its withholds
    # win; an empty answer is respected (grant none this round).  Both are in
    # the asks' own keys (ask.pod_uid), which is what the app answers in.
    granted = [r.ask.pod_uid for r in ready if r.due]
    withheld: dict[str, AdmissionWithheld] = {}
    answered = False
    if config.ondemand_delegate_admission:
        selection = await client.select_ondemand_admissions(_build_admission_request(ready))
        if selection is not None:
            answered = True
            granted = _map_granted_uids(ready, selection.granted)
            withheld = selection.withheld
        else:
            log.warning("%s", kv(
                event="ondemand.selection_unavailable", fallback="grant_all",
                candidates=len(ready),
            ))

    by_key = {r.ask.pod_uid: r for r in ready}
    for key in granted:
        r = by_key[key]
        if await _hold_on_fit(
            state, config, r.uid, r.candidate, r.fit, datetime.now(timezone.utc),
        ):
            r.candidate.awaiting_capacity = False
            continue
        if await _grant_and_admit(state, client, config, r.uid, r.candidate, r.ask):
            state.remove_ondemand_candidate(r.uid)

    if not answered:
        return
    deferred_at = datetime.now(timezone.utc)
    granted_set = set(granted)
    for r in ready:
        if r.ask.pod_uid not in granted_set:
            await _handle_withheld(
                config, state, r.uid, r.candidate, withheld.get(r.ask.pod_uid),
                deferred_at,
            )


async def _run_ondemand_admission(
    state: ControllerState,
    client: ReservationClient,
    config: Config,
) -> None:
    """Drive a coalesced batch of JIT on-demand admissions.

    Serialised by ``state.ondemand_admission_lock``: only one batch runs at a
    time.  A trigger arriving while a batch is in flight sets
    ``ondemand_rerun_requested`` and returns immediately (non-blocking), so an
    ADDED burst collapses into at most one in-flight + one trailing batch rather
    than launching a full batch per event.  (The lock check precedes the first
    ``await``, so the check-then-acquire is race-free under asyncio's
    single-threaded model.)
    """
    if not config.ondemand_lease_enabled:
        return
    if state.ondemand_admission_lock.locked():
        state.ondemand_rerun_requested = True
        return
    async with state.ondemand_admission_lock:
        while True:
            state.ondemand_rerun_requested = False
            # Per pass, not per batch: a coalesced trailing re-run is a distinct
            # unit of work and gets its own id, so the two do not blur together.
            with trace.scope("jit"):
                await _run_ondemand_admission_once(state, client, config)
            if not state.ondemand_rerun_requested:
                break


# ---------------------------------------------------------------------------
# Background loop 1: reservation refresh
# ---------------------------------------------------------------------------


async def reservation_fetch_loop(
    state: ControllerState, client: ReservationClient, config: Config
) -> None:
    """Re-fetch reservations every ``config.reservation_fetch_interval`` seconds.

    The initial fetch is done synchronously in the lifespan before this loop
    starts, so we sleep first and then enter the refresh–sleep cycle.
    """
    while True:
        await asyncio.sleep(config.reservation_fetch_interval)
        # One trace per cycle: the fetch, the class resolutions it triggers, and
        # every app call it makes all correlate — on both sides of the boundary.
        with trace.scope("fetch"):
            log.debug("%s", kv(event="fetch.start"))
            try:
                await _refresh_reservations(state, client, config)
                now = datetime.now(timezone.utc)
                state.reconcile_noshow()
                state.update_noshow_tracking(
                    now,
                    config.noshow_timeout_minutes,
                    config.noshow_grace_minutes,
                )
                log.info("%s", kv(
                    event="fetch.complete", reservations=len(state.reservations),
                    classes=len(state.gpu_class_labels),
                ))
            except Exception as exc:  # noqa: BLE001
                # exc_info so an unexpected bug (e.g. a TypeError in merge
                # arithmetic) is distinguishable from a transient API error (H2).
                log.error("%s", kv(event="fetch.failed", err=exc), exc_info=True)


# ---------------------------------------------------------------------------
# Background loop 2: pod watch
# ---------------------------------------------------------------------------


async def _teardown_ondemand_lease(
    state: ControllerState, client: ReservationClient, pod
) -> bool:
    """Cancel the JIT on-demand lease backing *pod* when the pod has gone away.

    A JIT lease exists solely to cover one pod (its ``idempotency_key`` is
    derived from the pod's UID), so once that pod terminates (clean exit /
    crash), is deleted, or
    is preempted, the lease is no longer needed and should be released back to
    the app — otherwise it keeps holding capacity and accruing SU until it
    naturally expires.

    The on-demand-vs-booking distinction is read live off the reservation's
    ``kind`` field (the app returns leases as ``kind="on_demand"`` and the pull
    keeps them in ``state.reservations``), so nothing about which reservations
    are leases is tracked in memory — the pod's ``galends/booking-reference``
    annotation resolves to the lease id, and its ``kind`` is looked up there.

    Best-effort: only ``kind == "on_demand"`` rows are ever touched (a user
    booking's pod ending never cancels anything), and only one the pod's own
    namespace holds (``owned_by``: the id is read off an annotation, and a
    lease another user holds is left alone, ``lease.teardown_skipped``).  The
    cancel is idempotent (already-cancelled / gone ids are a harmless no-op),
    and a failure just logs — the next app poll reconciles.  Occupancy is
    released separately by the caller, independent of this cancel succeeding.

    Returns ``True`` when a lease was cancelled, which returns its capacity to
    the app's calendar: the caller then starts an admission batch, so a
    candidate waiting on that capacity is offered it now rather than at the
    next queue tick.
    """
    booking_id = parse_booking_reference(get_pod_booking_reference(pod))
    if booking_id is None:
        return False
    # A managed Job's lease covers all its pods and is given back with the Job
    # (_handle_job_event), never when one of its pods ends or is replaced.
    if state.managed_job(get_owner_job_uid(pod)) is not None:
        return False
    # Hold the lock across the cancel + list edit, mirroring the compensating
    # cancel in _try_request_lease, so a concurrent fetch can't replace
    # state.reservations mid-operation.
    async with state.reservation_lock:
        res = next((r for r in state.reservations if r.id == booking_id), None)
        if res is None or res.status != "active" or res.kind != "on_demand":
            return False
        if not owned_by(res, pod.metadata.namespace):
            # The id came off the pod's annotation; a lease another user holds
            # is never this pod's to give back.
            log.warning("%s", kv(
                event="lease.teardown_skipped", ns=pod.metadata.namespace,
                pod=pod.metadata.name, rid=booking_id,
            ))
            return False
        log.info("%s", kv(
            event="lease.teardown", rid=booking_id, class_=res.gpu_class.name,
            reason="pod_gone",
        ))
        if await client.cancel_reservation(booking_id, "pod-terminated"):
            state.reservations = [r for r in state.reservations if r.id != booking_id]
            return True
    return False


def _forget_job_pod(state: ControllerState, uid: str) -> bool:
    """Drop a pod that ended from the Job bookkeeping; ``True`` when it was
    a managed Job's (held for it, or admitted under it)."""
    held = state.held_job_pods.pop(uid, None) is not None
    admitted = state.pod_jobs.pop(uid, None) is not None
    return held or admitted


def _parse_utc_iso(value: Optional[str]) -> Optional[datetime]:
    """Parse a ``galends/*`` timestamp annotation — the inverse of ``utc_iso``.

    Returns a tz-aware UTC ``datetime`` or ``None`` if absent/unparseable.
    Used for ``galends/guaranteed-until`` (overstay reporting) and
    ``galends/termination-warning-at`` (the headroom notice gate); an
    unparseable value degrades to "absent" rather than raising, because these
    annotations are read back off pods the controller does not fully control.
    """
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


async def _report_overstay_if_any(
    state: ControllerState,
    client: ReservationClient,
    config: Config,
    pod,
    now: datetime,
    end_reason: str,
) -> None:
    """Best-effort: record an ended overstay for *pod* to the reservation app.

    Called when a controller-admitted pod's life ends (deleted / terminated /
    preempted) — the moment the full overstay duration is known.  The overstay
    window is ``[guarantee-end, now)``: the start is the live chain-aware
    ``guarantee_end`` when the reservation is still resolvable, else the pod's
    frozen ``galends/guaranteed-until`` annotation (the reservation may already have
    left ``state.reservations`` by teardown).  A pod that finished **within** its
    guarantee (start unresolved, or ``now <= start``) is not an overstay and is
    skipped, so nothing is reported for the common case.

    Analysis-only and fully best-effort — gated behind ``OVERSTAY_REPORT_ENABLED``
    (ships dark), the client swallows every error, and the app dedups on the pod
    UID so a preempt + DELETED double-fire records a single row.
    """
    if not config.overstay_report_enabled or client is None:
        return
    reservation_id = parse_booking_reference(get_pod_booking_reference(pod))
    if reservation_id is None:
        return  # not a controller-admitted pod
    start = state.guarantee_end(reservation_id, now=now)
    if start is None:
        # Reservation no longer active — fall back to the frozen annotation.
        _, until_str = get_pod_guarantee_status(pod)
        start = _parse_utc_iso(until_str)
    if start is None or now <= start:
        return  # unresolvable, or the pod stayed within its guarantee
    await client.report_overstay(
        reservation_id,
        OverstayReportRequest(
            pod_uid=pod.metadata.uid,
            gpu_count=get_pod_gpu_count(pod),
            start_utc=start,
            end_utc=now,
            end_reason=end_reason,
        ),
    )


# ---------------------------------------------------------------------------
# Kubernetes Jobs admitted as a whole (galends/admission-mode)
# ---------------------------------------------------------------------------
#
# A Job that opts in with the galends/admission-mode label is born suspended,
# and the controller unsuspends it once every pod it runs at once is covered by
# one reservation: one of its owner's bookings that holds the whole Job
# (``reservation``), the booking it names (``reservation-id``), or a single
# on-demand lease asked for in its name (``on-demand``).  Unsuspending is only
# the start: each of the Job's pods is still admitted the ordinary way -- the
# toleration patch, under its Job's reservation and that reservation's budget
# -- so every pod the Job ever creates passes the same check.  The Job's own
# record is a pair of annotations the controller writes in the same patch that
# unsuspends it, so a restart reads it back.

# How often a Job admission pass may run back to back when woken repeatedly: a
# pass that admits a Job is woken by that Job's own MODIFIED event.
_JOB_PASS_MIN_GAP_S = 1.0
# How long a "this owner Job is not managed" verdict is kept.
_UNMANAGED_JOB_RETENTION = timedelta(hours=1)


def _job_view(job, config: Config) -> ManagedJob:
    """Digest a Job object into the controller's ``ManagedJob``.

    The plain fields the planners need -- GPUs derived from the pod template
    (per-pod GPUs × the pods the Job runs at once, never an annotation that
    could disagree with the spec), the class from the template's ``gpu-class``
    label, the usage group by the same rules a pod's is found -- plus what
    stops the Job being admitted as written (``problems``).
    """
    meta = job.metadata
    labels = meta.labels or {}
    template = getattr(job.spec, "template", None)
    template_meta = getattr(template, "metadata", None)
    template_labels = (getattr(template_meta, "labels", None) or {}) if template_meta else {}
    mode = labels.get(JOB_ADMISSION_MODE_LABEL, "") or ""
    gpu_class = template_labels.get("gpu-class") or None
    gpus_per_pod = get_template_gpu_count(template)
    pod_target = get_job_pod_target(job)
    finished = job_is_finished(job)

    # The usage group, found exactly as a pod's is: the template's group label
    # when REQUIRED_GROUP_LABEL is on (it is then the match axis too), else the
    # Job's galends/usage-group annotation, either standing in for the default.
    group_label = (
        template_labels.get(config.required_group_label) or config.default_usage_group
        if config.required_group_label else None
    )
    own_annotation_group = get_job_annotation(job, USAGE_GROUP_ANNOTATION)
    if config.required_group_label:
        usage_group = group_label
        own_group = template_labels.get(config.required_group_label)
        own_source = "label"
    else:
        usage_group = own_annotation_group or config.default_usage_group
        own_group = own_annotation_group
        own_source = "annotation"
    usage_group_source = own_source if own_group else ("default" if usage_group else None)

    min_runtime, min_runtime_problem = get_job_min_runtime_seconds(job)
    reservation_id, reservation_id_raw = get_job_reservation_id(job)

    problems: list[str] = []
    if mode not in JOB_ADMISSION_MODES:
        problems.append(JOB_PROBLEM_UNKNOWN_MODE)
    if gpu_class is None:
        problems.append(JOB_PROBLEM_NO_GPU_CLASS)
    if gpus_per_pod < 1:
        problems.append(JOB_PROBLEM_NO_GPUS)
    if pod_target < 1 and not finished:
        problems.append(JOB_PROBLEM_NO_PODS)
    if min_runtime_problem is not None:
        problems.append(JOB_PROBLEM_BAD_DURATION)
    elif min_runtime is None and mode in (JOB_MODE_ON_DEMAND, JOB_MODE_RESERVATION):
        # A booking-backed Job must say how long it runs to know which booking
        # accommodates it, and a lease is sized by it.  The one a Job names
        # needs none: its owner chose it.
        problems.append(JOB_PROBLEM_NO_DURATION)
    if mode == JOB_MODE_RESERVATION_ID:
        if reservation_id_raw is not None:
            problems.append(JOB_PROBLEM_BAD_RESERVATION_ID)
        elif reservation_id is None:
            problems.append(JOB_PROBLEM_NO_RESERVATION_ID)
    if mode == JOB_MODE_ON_DEMAND:
        if not config.ondemand_lease_enabled:
            problems.append(JOB_PROBLEM_ON_DEMAND_DISABLED)
        if usage_group is None:
            problems.append(JOB_PROBLEM_NO_GROUP)
    elif config.required_group_label and group_label is None:
        # Bookings match on the group label: without it none ever matches.
        problems.append(JOB_PROBLEM_NO_GROUP)

    status = getattr(job, "status", None)
    return ManagedJob(
        uid=meta.uid,
        name=meta.name,
        namespace=meta.namespace,
        created_at=meta.creation_timestamp or datetime.now(timezone.utc),
        mode=mode,
        generation=int(getattr(meta, "generation", 0) or 0),
        suspended=job_is_suspended(job),
        finished=finished,
        gpu_class_label=gpu_class,
        gpus_per_pod=gpus_per_pod,
        pod_target=pod_target,
        group_label=group_label,
        usage_group=usage_group,
        usage_group_source=usage_group_source,
        min_runtime_seconds=min_runtime,
        requested_reservation_id=reservation_id,
        admitted_reservation_id=parse_booking_reference(
            get_job_annotation(job, BOOKING_REFERENCE_ANNOTATION)
        ),
        admission_attempt=get_job_admission_attempt(job),
        start_time=getattr(status, "start_time", None) if status is not None else None,
        started_at=_parse_utc_iso(get_job_annotation(job, JOB_STARTED_AT_ANNOTATION)),
        placement=get_pod_node_placement(template) if template is not None else None,
        # A pod template is not limits-to-requests defaulted the way a Pod is;
        # get_pod_cpu_memory_requests already lets a limit stand in.
        pod_requests=get_pod_cpu_memory_requests(template) if template is not None else {},
        problems=tuple(problems),
        annotations=get_job_galends_annotations(job),
        hold=get_job_hold(job),
        completions=getattr(job.spec, "completions", None),
        succeeded=int(getattr(status, "succeeded", 0) or 0) if status is not None else 0,
        resource_version=getattr(meta, "resource_version", None),
    )


def _job_reservation(state: ControllerState, job: ManagedJob) -> Optional[ReservationResponse]:
    """The live reservation an admitted Job runs under, or ``None`` -- also once
    its window has ended: a pod the Job creates after that (a replacement) has
    nothing left to be admitted under, and is held rather than queued for a
    window that will never open again.  And when the Job's record names a
    reservation it may not (``ControllerState.job_record_check``): the record
    is an annotation its owner can write, so it admits nothing under another
    user's reservation, or another class's."""
    if not job.admitted:
        return None
    r = state.job_record_reservation(job)
    if r is None or datetime.now(timezone.utc) >= slot_end(r):
        return None
    return r


async def _owner_job(
    state: ControllerState, config: Config, pod
) -> Optional[ManagedJob]:
    """The managed Job that controls *pod*, or ``None`` for any other pod.

    Normally an in-memory lookup: the Job watch has reported every managed Job,
    and is seeded before the pod watch starts.  A pod whose owner Job the watch
    has not reported -- an ordinary Job, or a managed one created already
    running, whose pods can race its watch event -- costs one Job read, and a
    "not managed" verdict is remembered so the next event costs nothing.  A
    failed read routes the pod as an ordinary pod (fail-open, as every guard
    here is): only a Job started in breach of the protocol can be missed this
    way, and the Job admission pass suspends that Job once it sees it.
    """
    # Read tolerantly: some callers drive the watch with a partial config.
    if not getattr(config, "job_admission_enabled", False):
        return None
    ref = get_owner_job_ref(pod)
    if ref is None:
        return None
    job_uid, job_name = ref
    known = state.jobs.get(job_uid)
    if known is not None:
        # A Job on a conflict hold is hands off: its pods are ordinary pods.
        return state.managed_job(job_uid)
    if job_uid in state.unmanaged_job_uids or not job_name:
        return None
    try:
        obj = await read_job(job_name, pod.metadata.namespace)
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(
            event="job.read_failed", ns=pod.metadata.namespace, job=job_name, err=exc,
        ))
        return None
    now = datetime.now(timezone.utc)
    if (
        getattr(obj.metadata, "uid", None) != job_uid
        or JOB_ADMISSION_MODE_LABEL not in (obj.metadata.labels or {})
        or job_managed_elsewhere(obj) is not None
    ):
        state.unmanaged_job_uids[job_uid] = now
        return None
    state.upsert_job(_job_view(obj, config))
    state.job_wakeup.set()
    return state.jobs.get(job_uid)


async def _route_job_pod(
    state: ControllerState,
    config: Config,
    pod,
    job: ManagedJob,
    gpu_count: int,
    gpu_class_label: str,
    group_label: Optional[str],
) -> None:
    """Route a managed Job's untolerated pod: to its Job's reservation, or held.

    A Job's pods are admitted only under the reservation its Job was admitted
    under -- never on demand one by one, never under a booking matched for
    the pod alone -- so they spend the GPUs the Job claims there and nothing
    else.  A pod with nothing to be admitted under yet is held
    (``HeldJobPod``) until its Job is.  Unlike an ordinary pod's fast path
    this also runs on MODIFIED (honouring the retry cooldown): the pod is
    pinned, so an attempt is one in-memory budget check and, at most, one
    patch it was owed anyway.
    """
    uid = pod.metadata.uid
    name = pod.metadata.name
    namespace = pod.metadata.namespace
    state.remove_ondemand_candidate(uid)
    reservation = _job_reservation(state, job)
    if reservation is None:
        state.dequeue_pod(uid)
        if uid not in state.held_job_pods:
            state.held_job_pods[uid] = HeldJobPod(
                pod_uid=uid, pod_name=name, pod_namespace=namespace,
                gpu_class_label=gpu_class_label, gpu_requested=gpu_count,
                job_uid=job.uid, group_label=group_label,
            )
            mismatch = state.job_record_check(job)[1] if job.admitted else None
            if mismatch is not None:
                # A record the controller did not write, or one gone stale under
                # an ownership change: either way nothing is admitted under it.
                log.warning("%s", kv(
                    event="job.record_invalid", ns=job.namespace, job=job.name,
                    rid=job.admitted_reservation_id, reason=mismatch,
                ))
            log.info("%s", kv(
                event="job.pod_held", ns=namespace, pod=name, job=job.name,
                reason=(
                    "job_not_admitted" if not job.admitted
                    else "record_invalid" if mismatch is not None
                    else "reservation_gone"
                ),
            ))
        # A Job running without having been admitted is the pass's to suspend.
        if not job.suspended and job.admitted_reservation_id is None:
            state.job_wakeup.set()
        return
    state.enqueue_pod(
        uid, name, namespace, gpu_class_label, gpu_count, group_label,
        reservation=reservation, job_uid=job.uid,
    )
    entry = state.task_queue.get(uid)
    if entry is None:
        return
    now = datetime.now(timezone.utc)
    if slot_start(entry.reservation) <= now < slot_end(entry.reservation) and now >= entry.next_attempt_at:
        log.info("%s", kv(
            event="pod.fast_path", ns=namespace, pod=name, rid=entry.reservation.id,
        ))
        if await _try_apply_toleration(
            state, uid, entry, config.scheduling_gate_name, config=config
        ):
            state.dequeue_pod(uid)


async def _release_held_job_pods(
    state: ControllerState, config: Config, job: ManagedJob
) -> None:
    """Admit the pods held for *job*, now that it runs under a reservation."""
    reservation = _job_reservation(state, job)
    if reservation is None:
        return
    held = [h for h in state.held_job_pods.values() if h.job_uid == job.uid]
    for h in held:
        state.held_job_pods.pop(h.pod_uid, None)
        state.enqueue_pod(
            h.pod_uid, h.pod_name, h.pod_namespace, h.gpu_class_label,
            h.gpu_requested, h.group_label, reservation=reservation, job_uid=job.uid,
        )
        entry = state.task_queue.get(h.pod_uid)
        now = datetime.now(timezone.utc)
        if (
            entry is not None
            and slot_start(reservation) <= now < slot_end(reservation)
            and now >= entry.next_attempt_at
            and await _try_apply_toleration(
                state, h.pod_uid, entry, config.scheduling_gate_name, config=config
            )
        ):
            state.dequeue_pod(h.pod_uid)


def _duration_text(seconds: int) -> str:
    """``45 min``, ``3 h``, ``2 h 30 min``: a declared duration, for prose."""
    minutes = max(1, round(seconds / 60))
    hours, mins = divmod(minutes, 60)
    if hours and mins:
        return f"{hours} h {mins} min"
    if hours:
        return f"{hours} h"
    return f"{mins} min"


def _pods(n: int) -> str:
    """``1 pod``, ``4 pods``."""
    return f"{n} pod" if n == 1 else f"{n} pods"


def _job_ask_phrase(job: ManagedJob) -> str:
    """``4 pods of 2 GPUs (8 x h100)``: what a Job's pods hold at once."""
    return (
        f"{_pods(job.pod_target)} of {_gpus(job.gpus_per_pod)} "
        f"({job.total_gpus} x {_plain(job.gpu_class_label or '')})"
    )


def _job_reservation_phrase(r: ReservationResponse, gpu_class: str) -> str:
    """A reservation as its owner finds it in the calendar (absolute instants
    only: the result ends up in a throttle key)."""
    return (
        f"GPU reservation #{r.id} ({r.gpu_count} x {_plain(gpu_class)}, "
        f"{local_display(slot_start(r))} to {local_display(slot_end(r))})"
    )


def _job_problem_clause(job: ManagedJob, problem: str, config: Config) -> str:
    """One thing that stops *job* being admitted as written, for its owner."""
    if problem == JOB_PROBLEM_UNKNOWN_MODE:
        return (
            f"its {JOB_ADMISSION_MODE_LABEL} label is {_quoted(job.mode)}, not one of "
            + ", ".join(JOB_ADMISSION_MODES)
        )
    if problem == JOB_PROBLEM_NO_GPU_CLASS:
        return "its pod template carries no gpu-class label"
    if problem == JOB_PROBLEM_NO_GPUS:
        return "its pod template requests no nvidia.com/gpu"
    if problem == JOB_PROBLEM_NO_PODS:
        return "it runs no pods (its parallelism, or the completions it still owes, is 0)"
    if problem == JOB_PROBLEM_NO_DURATION:
        return f"it has no {MIN_RUNTIME_ANNOTATION} annotation saying how long it runs, in seconds"
    if problem == JOB_PROBLEM_BAD_DURATION:
        return f"its {MIN_RUNTIME_ANNOTATION} annotation is not a positive whole number of seconds"
    if problem == JOB_PROBLEM_NO_RESERVATION_ID:
        return f"it has no {JOB_RESERVATION_ID_ANNOTATION} annotation naming the reservation to wait for"
    if problem == JOB_PROBLEM_BAD_RESERVATION_ID:
        return f"its {JOB_RESERVATION_ID_ANNOTATION} annotation is not a reservation number"
    if problem == JOB_PROBLEM_NO_GROUP:
        if config.required_group_label:
            return (
                f"its pod template has no {_plain(config.required_group_label)} label "
                f"naming its usage group"
            )
        return f"it has no {USAGE_GROUP_ANNOTATION} annotation naming its usage group"
    if problem == JOB_PROBLEM_ON_DEMAND_DISABLED:
        return (
            "on-demand admission is turned off on this cluster -- use "
            f"{JOB_MODE_RESERVATION} or {JOB_MODE_RESERVATION_ID} instead"
        )
    return problem


def _job_not_admissible_message(
    job: ManagedJob, config: Config, excess: tuple[LimitExcess, ...] = ()
) -> str:
    """Why a managed Job cannot be admitted as written (``JobNotAdmissible``):
    each of its *problems*, and, when *excess* is given, the per-GPU cpu or
    memory limit its pods exceed (``_job_limit_excess``)."""
    clauses = [_job_problem_clause(job, p, config) for p in job.problems]
    if excess:
        clauses.append(_job_limit_clause(job, excess))
    return (
        f"This Job cannot be admitted for GPUs as written: {_joined(clauses)}. "
        f"It stays suspended until that is fixed; if it looks right, "
        f"{_support_phrase(config)}"
    )


def _job_plan_message(
    state: ControllerState, job: ManagedJob, plan: JobPlan, config: Config, now: datetime
) -> tuple[str, str]:
    """The Event reason and message telling *job*'s owner what its plan is."""
    gpu_class = job.gpu_class_label or ""
    r = plan.reservation
    annotation = JOB_RESERVATION_ID_ANNOTATION
    if plan.reason == "not_open" and r is not None:
        return WAITING_FOR_RESERVATION_REASON, (
            f"Waiting for {_job_reservation_phrase(r, gpu_class)} to open; this "
            f"Job's {_job_ask_phrase(job)} start then."
        )
    if plan.reason == "full" and r is not None:
        names, others = state.reservation_holders(r.id, job.namespace)
        holders = _holders_phrase(names, others)
        held_by = f" ({holders})" if holders else ""
        return RESERVATION_FULL_REASON, (
            f"{_job_reservation_phrase(r, gpu_class)} is open, but other pods or "
            f"Jobs of yours hold some of its GPUs{held_by}. This Job's "
            f"{_job_ask_phrase(job)} need them all at once; it starts when they are free."
        )
    if plan.reason == "too_small" and r is not None:
        if job.mode == JOB_MODE_RESERVATION_ID:
            return RESERVATION_TOO_SMALL_REASON, (
                f"{_job_reservation_phrase(r, gpu_class)} holds fewer GPUs than this "
                f"Job's {_job_ask_phrase(job)} need at once, so it can never start "
                f"under it. Name a bigger reservation in {annotation}, or run fewer "
                f"pods at once."
            )
        return RESERVATION_TOO_SMALL_REASON, (
            f"None of your GPU reservations for class {_plain(gpu_class)} holds the "
            f"{_gpus(job.total_gpus)} this Job's {_pods(job.pod_target)} need at "
            f"once; the largest, #{r.id}, holds {r.gpu_count}. Book one that holds "
            f"{job.total_gpus}, or run fewer pods at once."
        )
    if plan.reason == "too_short" and r is not None:
        until = state.compute_guaranteed_until(now, r)
        return RESERVATION_TOO_SHORT_REASON, (
            f"None of your GPU reservations for class {_plain(gpu_class)} that hold "
            f"{_gpus(job.total_gpus)} is open for the "
            f"{_duration_text(job.min_runtime_seconds or 0)} this Job declares in "
            f"{MIN_RUNTIME_ANNOTATION}; the longest, #{r.id}, runs until "
            f"{local_display(until)}. Book a longer one, or lower the duration."
        )
    if plan.reason == "no_reservation":
        group = f" (usage group {_plain(job.group_label)})" if job.group_label else ""
        return NO_RESERVATION_REASON, (
            f"No GPU reservation of yours for class {_plain(gpu_class)}{group} is "
            f"booked. This Job waits for one that holds {_gpus(job.total_gpus)} for "
            f"{_duration_text(job.min_runtime_seconds or 0)}: book one, or set its "
            f"{JOB_ADMISSION_MODE_LABEL} label to {JOB_MODE_ON_DEMAND} to start it "
            f"without a booking."
        )
    rid = job.requested_reservation_id
    detail = {
        "not_found": (
            f"GPU reservation #{rid} named in {annotation} was not found: it may "
            f"have been cancelled, be more than {config.reservation_lookahead_days} "
            f"days away, or be mistyped"
        ),
        "not_yours": f"GPU reservation #{rid} named in {annotation} is not one of yours",
        "not_a_booking": (
            f"GPU reservation #{rid} is not a booking (it is an on-demand lease or "
            f"a best-effort record)"
        ),
        "wrong_class": (
            f"GPU reservation #{rid} is for a different GPU class than this Job's "
            f"pods ({_plain(gpu_class)})"
        ),
        "wrong_group": (
            f"GPU reservation #{rid} belongs to a different usage group than this "
            f"Job ({_plain(job.group_label or '')})"
        ),
        "noshow": f"GPU reservation #{rid} was declared a no-show and is being cancelled",
        "ended": f"GPU reservation #{rid} has ended",
    }.get(plan.reason, f"GPU reservation #{rid} cannot be used")
    return RESERVATION_UNAVAILABLE_REASON, (
        f"{detail}. The Job stays suspended: name another reservation in "
        f"{annotation}, or change its {JOB_ADMISSION_MODE_LABEL} label."
    )


async def _tell_job(
    config: Config,
    state: ControllerState,
    job: ManagedJob,
    reason: str,
    message: str,
    now: datetime,
) -> None:
    """Put a status Event on *job*, on the pending-status throttle (by Job uid).

    The same throttle every pending pod's Events run on (``_post_pending_status``):
    a changed status at once, an unchanged one once per repeat interval.
    """
    await _post_pending_status(
        config, state, job.uid, job.name, job.namespace, (reason, message), now,
        lambda: emit_pending_pod_event(
            job.uid, job.name, job.namespace, message, reason=reason,
            gpu_class=job.gpu_class_label, gpu_count=job.total_gpus,
            involved_kind="Job",
        ),
        involved_kind="Job",
    )


async def _emit_job_event(job: ManagedJob, reason: str, message: str) -> None:
    """A one-off lifecycle Event on *job* (admitted, suspended): best-effort,
    not throttled -- each is news."""
    try:
        await emit_pending_pod_event(
            job.uid, job.name, job.namespace, message, reason=reason,
            gpu_class=job.gpu_class_label, gpu_count=job.total_gpus,
            involved_kind="Job",
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(
            event="k8s.event_failed", ns=job.namespace, job=job.name,
            reason=reason, err=exc,
        ))


class _JobGangFit(NamedTuple):
    """Whether a Job's pods fit on its class's nodes at once (``_job_gang_fit``)."""

    slots: int            # pods of its size the free GPUs hold now, net of claims
    capacity_slots: int   # ... the nodes hold when idle
    needed: int           # pods it runs at once
    allowed: Optional[frozenset[str]]  # the nodes its placement allows, when it narrows them
    narrowing: Optional[NodePlacement]

    @property
    def fits_now(self) -> bool:
        return self.slots >= self.needed

    @property
    def ever_fits(self) -> bool:
        return self.capacity_slots >= self.needed


def _job_gang_fit(state: ControllerState, job: ManagedJob) -> Optional[_JobGangFit]:
    """Guard 5 for a whole Job: can its pods all be placed at once?

    Each pod's GPUs land on one node, so a node with ``f`` free holds
    ``⌊f/g⌋`` of the Job's pods; the Job fits when those slots, over the nodes
    its node selector / required affinity allows, cover every pod it runs at
    once -- net of the slots claims (admitted, unbound pods) may take, counted
    conservatively.  ``capacity_slots`` is the same over allocatable GPUs, so a
    Job no amount of waiting can place is told so rather than left waiting.
    ``None`` (fail-open, never holds) when the class has no node data.
    """
    if not job.gpu_class_label:
        return None
    class_free = state.node_free_by_node_class.get(job.gpu_class_label)
    if class_free is None:
        return None
    allowed = _placement_nodes(job.placement, class_free, state.node_labels)
    nodes = allowed if allowed is not None else frozenset(class_free)
    lost = gang_slots_lost_to_claims(
        state.node_claim_sizes(job.gpu_class_label, allowed), job.gpus_per_pod,
    )
    capacity = state.node_inventory.get(job.gpu_class_label, {})
    return _JobGangFit(
        slots=max(0, gang_slots(class_free, nodes, job.gpus_per_pod) - lost),
        capacity_slots=gang_slots(capacity, nodes, job.gpus_per_pod),
        needed=job.pod_target,
        allowed=allowed,
        narrowing=job.placement if allowed is not None else None,
    )


def _job_nodes_phrase(fit: _JobGangFit) -> str:
    """`` its node selector or affinity allows (...)`` when it narrows them."""
    if fit.narrowing is None:
        return ""
    return f" that its node selector or affinity allows ({_placement_text(fit.narrowing)})"


async def _hold_job_on_fit(
    state: ControllerState, config: Config, job: ManagedJob, now: datetime
) -> bool:
    """Hold a Job whose pods cannot all be placed at once; ``True`` when held.

    Told to its owner: ``NoMatchingNode`` when its placement allows none of
    the class's nodes, ``JobDoesNotFit`` when the nodes cannot hold it even
    idle, ``WaitingForNode`` while they merely have no room.
    """
    fit = _job_gang_fit(state, job)
    if fit is None or fit.fits_now:
        return False
    gpu_class = _plain(job.gpu_class_label or "")
    log.info("%s", kv(
        event="job.held", ns=job.namespace, job=job.name, clabel=job.gpu_class_label,
        guard=5, reason="no_gang_fit" if fit.ever_fits else "never_fits",
        slots=fit.slots, job_pods=fit.needed, gpus_per_pod=job.gpus_per_pod,
        detail=_placement_text(fit.narrowing) if fit.narrowing else None,
    ))
    job.next_attempt_at = _short_retry_at(now)
    if fit.allowed is not None and not fit.allowed:
        assert fit.narrowing is not None
        if config.pod_problem_event_enabled:
            await _tell_job(config, state, job, NO_MATCHING_NODE_REASON, (
                f"This Job's node selector or affinity ({_placement_text(fit.narrowing)}) "
                f"allows none of class {gpu_class}'s schedulable nodes, so its pods "
                f"could never start. Fix the Job's node selector or affinity."
            ), now)
        return True
    if not fit.ever_fits:
        if config.pod_problem_event_enabled:
            await _tell_job(config, state, job, JOB_DOES_NOT_FIT_REASON, (
                f"Class {gpu_class}'s schedulable nodes{_job_nodes_phrase(fit)} cannot "
                f"hold this Job's {_job_ask_phrase(job)} at once even when idle "
                f"(at most {fit.capacity_slots} such pods fit). Run fewer pods at "
                f"once, or ask for fewer GPUs per pod.{_support_phrase(config)}"
            ), now)
        return True
    if config.pod_problem_event_enabled:
        await _tell_job(config, state, job, WAITING_FOR_NODE_REASON, (
            f"The GPUs free on class {gpu_class}'s nodes{_job_nodes_phrase(fit)} "
            f"cannot hold this Job's {_job_ask_phrase(job)} at once right now; it "
            f"starts when they can."
        ), now)
    return True


async def _patch_job(
    state: ControllerState,
    config: Config,
    job: ManagedJob,
    annotations: dict[str, Optional[str]],
    *,
    suspend: Optional[bool] = None,
    still_valid: Optional[Callable[[ManagedJob], bool]] = None,
) -> Optional[ManagedJob]:
    """Patch *job* conditionally on the view its decision was made on.

    Each write carries the ``resourceVersion`` the controller last saw, so the
    API server refuses it (409) if the Job changed meanwhile -- its owner
    suspended it, the Job controller recorded a pod, anyone edited it.  On a
    refusal the Job is read again and, if *still_valid* still holds for what
    it is now, written once more against the fresh view; otherwise ``None``
    (the decision no longer stands; the next pass makes a new one).  *suspend*
    ``None`` writes annotations only.  Returns the Job as recorded after the
    write; raises what the API raised otherwise.
    """
    for retry in (False, True):
        try:
            if suspend is None:
                updated = await annotate_job(
                    job.name, job.namespace, annotations,
                    resource_version=job.resource_version,
                )
            else:
                updated = await patch_job_admission(
                    job.name, job.namespace, suspend=suspend, annotations=annotations,
                    resource_version=job.resource_version,
                )
        except Exception as exc:  # noqa: BLE001
            if retry or not is_conflict(exc):
                raise
            log.info("%s", kv(event="job.patch_conflict", ns=job.namespace, job=job.name))
            fresh = await read_job(job.name, job.namespace)
            state.upsert_job(_job_view(fresh, config))
            current = state.jobs.get(job.uid)
            if current is None or (still_valid is not None and not still_valid(current)):
                return None
            job = current
            continue
        state.upsert_job(_job_view(updated, config))
        return state.jobs.get(job.uid, job)
    return None


async def _admit_job(
    state: ControllerState,
    config: Config,
    job: ManagedJob,
    reservation: ReservationResponse,
    now: datetime,
    *,
    attempt: Optional[int] = None,
) -> bool:
    """Unsuspend *job* under *reservation*, in one patch with its record.

    The booking reference, the admission time and the attempt are written in
    the same patch that sets ``spec.suspend: false``, so the Job is never
    running without the record of what it runs under.  The Job the patch
    returns is what is recorded -- a newer generation than any watch event
    still in flight -- and then the pods already held for it are admitted.
    Returns ``False`` when the patch failed (retried shortly).
    """
    attempt = job.admission_attempt if attempt is None else attempt
    if _job_limit_excess(state, job):
        # The class's limits tightened since the Job was chosen.  Not
        # unsuspended; the next pass tells its owner why, and on the lease path
        # the lease it was granted is cancelled by the caller.
        log.debug("%s", kv(
            event="job.not_admissible", ns=job.namespace, job=job.name,
            reason=EXCEEDS_PER_GPU_LIMIT,
        ))
        job.next_attempt_at = _short_retry_at(now)
        return False
    try:
        admitted = await _patch_job(
            state, config, job,
            {
                BOOKING_REFERENCE_ANNOTATION: make_booking_reference(reservation.id),
                ADMITTED_AT: utc_iso(now),
                JOB_ADMISSION_ATTEMPT_ANNOTATION: str(attempt),
            },
            suspend=False,
            # Still waiting, as when it was chosen: not admitted, held or done.
            still_valid=lambda j: j.pending and j.hold is None,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(
            event="job.admission_failed", ns=job.namespace, job=job.name,
            rid=reservation.id, err=exc,
        ))
        job.next_attempt_at = _short_retry_at(now)
        return False
    if admitted is None:
        return False
    admitted.target_reservation_id = None
    admitted.next_attempt_at = None
    state.forget_pending_status(job.uid)
    until = state.compute_guaranteed_until(now, reservation)
    log.info("%s", kv(
        event="job.admitted", ns=job.namespace, job=job.name, rid=reservation.id,
        kind=reservation.kind, clabel=job.gpu_class_label, gpus=job.total_gpus,
        job_pods=job.pod_target, gpus_per_pod=job.gpus_per_pod, until=until,
        attempt=attempt or None,
    ))
    under = (
        f"an on-demand lease (GPU reservation #{reservation.id})"
        if reservation.kind == "on_demand"
        else _job_reservation_phrase(reservation, job.gpu_class_label or "")
    )
    await _emit_job_event(admitted, JOB_ADMITTED_REASON, (
        f"Admitted under {under}: its {_job_ask_phrase(job)} start now. Their GPUs "
        f"are guaranteed until {local_display(until)}; past that, its pods may be "
        f"stopped if another job needs the capacity."
    ))
    await _release_held_job_pods(state, config, admitted)
    return True


async def _release_job(
    state: ControllerState,
    client: ReservationClient,
    config: Config,
    job: ManagedJob,
    *,
    reason: str,
    message: Optional[str],
    now: datetime,
    retry_at: Optional[datetime] = None,
    suspend: bool = True,
    hold: Optional[str] = None,
) -> bool:
    """Suspend *job* again (when *suspend*), clear its admission record, and
    give back the lease it ran under.  *hold* also puts it on hold
    (``galends/admission-hold``) in the same patch.

    One patch, like admission: ``spec.suspend: true`` and the booking
    reference removed together, the attempt counted on.  Suspending is how a
    Job's pods are all stopped at once -- the Job controller deletes them
    itself, stripping the tracking finalizer first, so unlike a pod the
    controller deletes they do not count against the Job's ``backoffLimit``.
    The Job then waits to be admitted again from scratch.  An on-demand lease
    it ran under is cancelled (``controller-revoked``); a booking is left
    alone.  Told to its owner with a ``JobSuspended`` Event when *message* is
    given.  Returns ``False`` when the patch failed.
    """
    lease_id = job.admitted_reservation_id
    decided_on = (job.suspended, job.admitted_reservation_id)
    annotations: dict[str, Optional[str]] = {
        BOOKING_REFERENCE_ANNOTATION: None,
        ADMITTED_AT: None,
        JOB_STARTED_AT_ANNOTATION: None,
        JOB_ADMISSION_ATTEMPT_ANNOTATION: str(job.admission_attempt + 1),
    }
    if hold is not None:
        annotations[JOB_HOLD_ANNOTATION] = hold
    try:
        released = await _patch_job(
            state, config, job, annotations,
            suspend=True if suspend else job.suspended,
            # Still standing as when the decision was made.
            still_valid=lambda j: (j.suspended, j.admitted_reservation_id) == decided_on,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(
            event="job.suspend_failed", ns=job.namespace, job=job.name,
            reason=reason, err=exc,
        ))
        return False
    if released is None:
        return False
    released.next_attempt_at = retry_at
    released.target_reservation_id = None
    log.info("%s", kv(
        event="job.suspended", ns=job.namespace, job=job.name, rid=lease_id,
        reason=reason, attempt=released.admission_attempt,
    ))
    if message is not None:
        await _emit_job_event(released, JOB_SUSPENDED_REASON, message)
    if lease_id is not None:
        await _cancel_job_lease(state, client, lease_id, "controller-revoked", job=job)
    return True


async def _cancel_job_lease(
    state: ControllerState,
    client: ReservationClient,
    reservation_id: int,
    reason: str,
    *,
    job: Optional[ManagedJob] = None,
) -> bool:
    """Cancel the on-demand lease a Job ran under, if that is what it is.

    A booking is never touched (its window is its owner's).  With *job*, the
    lease must also be one the Job's record may name
    (``ControllerState.job_record_check``): the reservation id comes from an
    annotation the Job's owner can write, and must never get another user's
    lease cancelled.  A cancel that does not land is parked in
    ``state.pending_job_lease_cancels`` and retried each Job admission pass
    (already checked, so retried without *job*); the lease's natural expiry is
    the backstop.
    """
    async with state.reservation_lock:
        res = next((r for r in state.reservations if r.id == reservation_id), None)
        if res is None or res.status != "active" or res.kind != "on_demand":
            state.pending_job_lease_cancels.pop(reservation_id, None)
            return False
        mismatch = state.job_record_mismatch(job, res) if job is not None else None
        if mismatch is not None:
            log.warning("%s", kv(
                event="job.record_invalid", ns=job.namespace, job=job.name,
                rid=reservation_id, reason=mismatch,
            ))
            return False
        log.info("%s", kv(
            event="lease.teardown", rid=reservation_id, class_=res.gpu_class.name,
            reason="job_gone" if reason == "pod-terminated" else "job_released",
        ))
        if await client.cancel_reservation(reservation_id, reason):
            state.reservations = [r for r in state.reservations if r.id != reservation_id]
            state.pending_job_lease_cancels.pop(reservation_id, None)
            return True
        state.pending_job_lease_cancels[reservation_id] = reason
    return False


async def _drain_job_lease_cancels(state: ControllerState, client: ReservationClient) -> None:
    """Retry the Job lease cancels that did not land (``_cancel_job_lease``)."""
    for reservation_id, reason in list(state.pending_job_lease_cancels.items()):
        await _cancel_job_lease(state, client, reservation_id, reason)


async def _handle_job_event(
    state: ControllerState, client: ReservationClient, config: Config,
    event_type: str, obj,
) -> None:
    """Fold one Job watch event into ``state.jobs``.

    A Job finishing or being deleted gives back the on-demand lease it ran
    under (``pod-terminated``) -- a Job's lease covers all its pods, so it is
    retired with the Job, never when one of its pods ends.  A Job another
    controller runs (``spec.managedBy``, Kueue) is left alone.
    """
    uid = obj.metadata.uid
    name = obj.metadata.name
    namespace = obj.metadata.namespace
    now = datetime.now(timezone.utc)
    if event_type == "DELETED":
        known = state.jobs.get(uid)
        if known is not None:
            await _forget_managed_job(state, client, config, known)
        return
    elsewhere = job_managed_elsewhere(obj)
    if elsewhere is not None:
        if uid not in state.unmanaged_job_uids:
            log.info("%s", kv(event="job.ignored", ns=namespace, job=name, reason=elsewhere))
            await _tell_ignored_job(obj, elsewhere)
        state.unmanaged_job_uids[uid] = now
        state.forget_job(uid)
        state.remove_ondemand_candidate(uid)
        return
    state.unmanaged_job_uids.pop(uid, None)
    previous = state.upsert_job(_job_view(obj, config))
    job = state.jobs[uid]
    if previous is None:
        log.info("%s", kv(
            event="job.seen", ns=namespace, job=name, mode=job.mode,
            clabel=job.gpu_class_label, gpus=job.total_gpus, job_pods=job.pod_target,
            gpus_per_pod=job.gpus_per_pod, rid=job.admitted_reservation_id,
        ))
    if job.finished and (previous is None or not previous.finished):
        log.info("%s", kv(
            event="job.finished", ns=namespace, job=name, rid=job.admitted_reservation_id,
        ))
        state.remove_ondemand_candidate(uid)
        state.forget_pending_status(uid)
        if job.admitted_reservation_id is not None:
            await _cancel_job_lease(
                state, client, job.admitted_reservation_id, "pod-terminated", job=job,
            )
    if job.admitted:
        state.remove_ondemand_candidate(uid)
        await _release_held_job_pods(state, config, job)
    state.job_wakeup.set()


async def _forget_managed_job(
    state: ControllerState, client: ReservationClient, config: Config, job: ManagedJob,
) -> None:
    """Forget a managed Job the watch, or a LIST, no longer reports.

    Read first: a label-filtered watch reports a Job that merely lost its label
    as DELETED, and a LIST cannot say which it was either.  A Job really gone
    gives back the lease it held; one its owner took out of the controller's
    hands (unlabelled) keeps running, and so does the lease its pods run under;
    one still labelled -- a stale report -- is kept; and an unanswered read
    decides nothing (the next reconcile asks again).
    """
    verdict, obj = await lookup_job(job.name, job.namespace, job.uid)
    if verdict == "unknown":
        return
    if verdict == "present":
        if JOB_ADMISSION_MODE_LABEL in (getattr(obj.metadata, "labels", None) or {}):
            state.upsert_job(_job_view(obj, config))
            return
        reason = "unlabelled"
    else:
        reason = "deleted"
    state.forget_job(job.uid)
    state.remove_ondemand_candidate(job.uid)
    state.forget_pending_status(job.uid)
    log.info("%s", kv(event="job.forgotten", ns=job.namespace, job=job.name, reason=reason))
    if reason == "deleted" and job.admitted_reservation_id is not None and not job.finished:
        await _cancel_job_lease(
            state, client, job.admitted_reservation_id, "pod-terminated", job=job,
        )
    state.job_wakeup.set()


async def _reconcile_jobs(
    state: ControllerState, client: ReservationClient, config: Config
) -> None:
    """Fold a fresh LIST of the managed Jobs into ``state.jobs``.

    The self-heal for watch events never seen.  A watch re-LIST replays only
    the Jobs that still exist, as ADDED, so a Job deleted (or unlabelled)
    during a watch gap would otherwise be known forever -- an admitted one
    holding its whole budget claim on its booking, vouching it against
    no-show, and keeping its lease.  Every Job listed is folded in as a watch
    event would be; every one known but not listed, and seen before the LIST
    went out (so it cannot merely postdate it), is forgotten the way a DELETED
    event forgets it.  Each queue tick runs it; a failed LIST changes nothing.
    """
    started = datetime.now(timezone.utc)
    try:
        jobs = await list_admission_jobs()
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(event="queue.snapshot_failed", target="jobs", err=exc), exc_info=True)
        return
    listed: set[str] = set()
    for obj in jobs:
        listed.add(obj.metadata.uid)
        await _handle_job_event(state, client, config, "MODIFIED", obj)
    for uid, job in list(state.jobs.items()):
        if uid in listed or job.seen_at is None or job.seen_at >= started:
            continue
        await _forget_managed_job(state, client, config, job)


def _owner_phrase(obj, reason: str) -> str:
    """Who runs a labelled Job this controller ignores, for its owner."""
    if reason == "kueue":
        return "Kueue queues it (kueue.x-k8s.io/queue-name)"
    if reason == "managed_by":
        managed_by = getattr(getattr(obj, "spec", None), "managed_by", "") or ""
        return f"another controller runs it (spec.managedBy: {_plain(managed_by)})"
    for ref in getattr(obj.metadata, "owner_references", None) or []:
        if getattr(ref, "controller", False):
            return (
                f"{_plain(getattr(ref, 'kind', '') or 'another object')} "
                f"{_plain(getattr(ref, 'name', '') or '')} controls it"
            ).replace("  ", " ")
    return "another controller manages it"


async def _tell_ignored_job(obj, reason: str) -> None:
    """Tell the owner of a labelled Job the controller leaves alone, once."""
    message = (
        f"This Job carries the {JOB_ADMISSION_MODE_LABEL} label, but "
        f"{_owner_phrase(obj, reason)}, which sets its suspend field, so the GPU "
        f"reservation controller leaves it alone: it is not admitted as a whole, "
        f"and its pods are admitted one by one like any other pods."
    )
    try:
        await emit_pending_pod_event(
            obj.metadata.uid, obj.metadata.name, obj.metadata.namespace, message,
            reason=JOB_IGNORED_REASON, involved_kind="Job",
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(
            event="k8s.event_failed", ns=obj.metadata.namespace, job=obj.metadata.name,
            reason=JOB_IGNORED_REASON, err=exc,
        ))


async def job_watch_loop(
    state: ControllerState, client: ReservationClient, config: Config
) -> None:
    """Stream the managed Jobs' events into ``state.jobs`` (one trace each)."""
    watcher = JobWatcher()
    async for event_type, obj in watcher.events():
        with trace.scope("job"):
            try:
                await _handle_job_event(state, client, config, event_type, obj)
            except Exception as exc:  # noqa: BLE001
                # One bad event must not kill the consumer, as in pod_watch_loop.
                meta = getattr(obj, "metadata", None)
                log.error("%s", kv(
                    event="job.event_failed", watch_event=event_type,
                    ns=getattr(meta, "namespace", None), job=getattr(meta, "name", None),
                    err=exc,
                ), exc_info=True)


async def _seed_jobs(state: ControllerState, config: Config) -> None:
    """LIST the managed Jobs once before the pod watch starts.

    The pod watch's opening LIST replays every pod as ADDED; a managed Job's
    pod replayed before its Job is known would be routed as an ordinary pod.
    Best-effort: a failure is logged, and the owner-Job read in the pod watch
    (``_owner_job``) and the Job watch's own opening LIST catch up.
    """
    try:
        jobs = await list_admission_jobs()
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(event="startup.jobs_seed_failed", err=exc), exc_info=True)
        return
    now = datetime.now(timezone.utc)
    for obj in jobs:
        if job_managed_elsewhere(obj) is not None:
            state.unmanaged_job_uids[obj.metadata.uid] = now
            continue
        state.upsert_job(_job_view(obj, config))
    log.info("%s", kv(event="startup.jobs_seeded", count=len(state.jobs)))


async def _consider_booked_job(
    state: ControllerState, config: Config, job: ManagedJob, now: datetime
) -> None:
    """One admission decision for a pending ``reservation`` / ``reservation-id`` Job."""
    plan = state.plan_job_reservation(job, now)
    job.target_reservation_id = (
        plan.reservation.id
        if plan.action in ("admit", "wait") and plan.reservation is not None
        else None
    )
    if plan.action == "admit":
        assert plan.reservation is not None
        # The booking already holds the GPUs in the calendar, and boundary
        # preemption clears overstayers off them, so the one thing left to ask
        # is whether the Job's pods can all be placed at once -- fragmentation.
        # Held here the Job still vouches for its booking against no-show.
        if await _hold_job_on_fit(state, config, job, now):
            return
        await _admit_job(state, config, job, plan.reservation, now)
        return
    rid = plan.reservation.id if plan.reservation is not None else None
    if plan.action == "wait":
        log.debug("%s", kv(
            event="job.waiting", ns=job.namespace, job=job.name, reason=plan.reason,
            rid=rid,
        ))
    else:
        log.debug("%s", kv(
            event="job.blocked", ns=job.namespace, job=job.name, reason=plan.reason,
            rid=rid,
        ))
    reason, message = _job_plan_message(state, job, plan, config, now)
    if config.reservation_wait_event_enabled:
        await _tell_job(config, state, job, reason, message, now)


# How many times within _JOB_FIGHT_WINDOW something other than the controller
# may change a managed Job's suspend against it -- start it without admission,
# or suspend it once admitted -- before the controller stops managing the Job.
# Kueue with manageJobsWithoutQueueName, or any other controller writing the
# same field, would otherwise loop with this one forever, minting and
# cancelling a lease each time round.
_JOB_FIGHT_LIMIT = 3
_JOB_FIGHT_WINDOW = timedelta(hours=1)


def _job_bound_pods(state: ControllerState, job: ManagedJob) -> int:
    """How many of *job*'s pods are bound to a node right now."""
    return sum(
        1 for uid, p in state.gpu_pods.items()
        if p.node_name is not None and state.pod_jobs.get(uid) == job.uid
    )


async def _note_fight(
    state: ControllerState, client: ReservationClient, config: Config,
    job: ManagedJob, now: datetime,
) -> bool:
    """Count one more outside change to *job*'s suspend; ``True`` when that
    is the one too many, and the Job has been put on a ``conflict`` hold.

    The hold is the controller's to write and its owner's to remove: until
    then the controller neither starts nor stops the Job -- whatever else is
    changing it can have it.  Its record is cleared and any lease given back.
    """
    job.fights = [t for t in job.fights if now - t < _JOB_FIGHT_WINDOW] + [now]
    if len(job.fights) < _JOB_FIGHT_LIMIT:
        return False
    lease_id = job.admitted_reservation_id
    try:
        held = await _patch_job(state, config, job, {
            JOB_HOLD_ANNOTATION: JOB_HOLD_CONFLICT,
            BOOKING_REFERENCE_ANNOTATION: None,
            ADMITTED_AT: None,
            JOB_STARTED_AT_ANNOTATION: None,
        })
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(
            event="job.annotate_failed", ns=job.namespace, job=job.name, err=exc,
        ))
        return True
    log.warning("%s", kv(
        event="job.conflict", ns=job.namespace, job=job.name, count=len(job.fights),
        rid=lease_id,
    ))
    await _emit_job_event(held or job, JOB_CONFLICT_REASON, (
        f"Something other than the GPU reservation controller changed this Job's "
        f"suspend field against it {len(job.fights)} times within "
        f"{_duration_text(int(_JOB_FIGHT_WINDOW.total_seconds()))}, so the "
        f"controller has stopped managing it and put it on hold "
        f"({JOB_HOLD_ANNOTATION}: {JOB_HOLD_CONFLICT}). Whatever else manages "
        f"its suspend now has it. To hand it back, stop the other controller and "
        f"remove the annotation; to run it without this one, remove its "
        f"{JOB_ADMISSION_MODE_LABEL} label.{_support_phrase(config)}"
    ))
    if lease_id is not None:
        await _cancel_job_lease(state, client, lease_id, "controller-revoked", job=job)
    return True


async def _enforce_job_suspension(
    state: ControllerState, client: ReservationClient, config: Config,
    job: ManagedJob, now: datetime,
) -> None:
    """Suspend a managed Job that is running without having been admitted.

    The label hands the decision to the controller; a Job started some other
    way -- created unsuspended, unsuspended by its owner, or unsuspended while
    on hold -- would run its pods with nothing covering them as a whole, so it
    is suspended and admitted like any other.  Its pods so far are held, not
    admitted one by one.  Each such start counts towards giving up on a Job
    something else keeps starting (``_note_fight``).
    """
    if await _note_fight(state, client, config, job, now):
        return
    if job.hold == JOB_HOLD_PAUSE:
        message = (
            f"This Job is on hold ({JOB_HOLD_ANNOTATION}), but it was started "
            f"anyway. It has been suspended again; to have it admitted, remove "
            f"the annotation rather than unsuspending it."
        )
    else:
        message = (
            f"This Job carries the {JOB_ADMISSION_MODE_LABEL} label, so the GPU "
            f"reservation controller decides when it starts, but it was started "
            f"without being admitted. It has been suspended again and will start "
            f"once its GPUs can be covered. To pause it, set {JOB_HOLD_ANNOTATION}: "
            f"\"true\"; to run it without the controller, remove the label."
        )
    await _release_job(
        state, client, config, job, reason="not_admitted", now=now, message=message,
    )


async def _hold_suspended_job(
    state: ControllerState, client: ReservationClient, config: Config,
    job: ManagedJob, now: datetime,
) -> None:
    """An admitted Job was suspended by something other than the controller:
    clear its record, give back its lease, and put it on hold.

    Its pods are gone already.  Re-admitting it would undo whatever suspended
    it -- an owner pausing it, or another controller -- and loop with the
    latter, so it waits on hold (``galends/admission-hold: "true"``) until the
    hold is removed.  A suspend by something else counts towards giving up on
    the Job entirely (``_note_fight``).
    """
    if await _note_fight(state, client, config, job, now):
        return
    await _release_job(
        state, client, config, job, reason="suspended_outside", now=now,
        suspend=False, hold=JOB_HOLD_PAUSE,
        message=(
            f"Suspended by something other than the GPU reservation controller, "
            f"so it has been put on hold ({JOB_HOLD_ANNOTATION}: \"true\") rather "
            f"than started again. Remove the annotation to have it admitted again."
        ),
    )


async def _check_job_progress(
    state: ControllerState, client: ReservationClient, config: Config,
    job: ManagedJob, now: datetime,
) -> None:
    """Watch an admitted Job's pods: mark it started once they are all bound,
    and suspend it again when they are not -- within
    ``JOB_START_TIMEOUT_SECONDS`` of starting, or for that long after one of
    them stopped (the recovery timeout).

    Pods that run together do nothing useful until the last of them is
    placed, while every one placed holds its GPUs.  So a Job whose pods do not
    all bind in time -- fragmentation, a pod constraint the controller cannot
    see, an opening taken by something else -- is suspended (freeing them all,
    at no cost to its ``backoffLimit``) and requeued with a growing backoff,
    rather than left holding GPUs indefinitely.  ``galends/started-at`` records
    that the Job got past its start.  After that the same timeout applies to a
    Job that *loses* a pod and cannot place its replacement -- the reservation
    it ran under has ended, or its GPUs were taken -- which would otherwise
    hang with the rest of its pods idle.  A work-queue Job (no completions)
    draining after its first success is not short of anything.
    """
    if job.pod_target < 1:
        return
    bound = _job_bound_pods(state, job)
    timeout = config.job_start_timeout_seconds
    if job.started_at is None:
        if bound >= job.pod_target:
            try:
                stamped = await _patch_job(
                    state, config, job, {JOB_STARTED_AT_ANNOTATION: utc_iso(now)},
                    still_valid=lambda j: j.admitted and j.started_at is None,
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("%s", kv(
                    event="job.annotate_failed", ns=job.namespace, job=job.name, err=exc,
                ))
                return
            if stamped is None:
                return
            log.info("%s", kv(
                event="job.started", ns=job.namespace, job=job.name,
                rid=job.admitted_reservation_id, bound=bound, job_pods=job.pod_target,
            ))
            return
        if not timeout or job.start_time is None:
            return
        if now - job.start_time < timedelta(seconds=timeout):
            return
        attempt = job.admission_attempt + 1
        await _release_job(
            state, client, config, job, reason="start_timeout", now=now,
            retry_at=_error_retry_at(now, attempt),
            message=(
                f"Suspended again: {bound} of its {_pods(job.pod_target)} were placed "
                f"on a node within {_duration_text(timeout)} of starting, and pods "
                f"that run together can do nothing useful until all are. Its GPUs "
                f"have been released, and it will be admitted again when they can "
                f"all be placed."
            ),
        )
        return

    draining = job.completions is None and job.succeeded > 0
    if draining or bound >= job.pod_target:
        job.degraded_since = None
        return
    if job.degraded_since is None:
        job.degraded_since = now
        log.info("%s", kv(
            event="job.degraded", ns=job.namespace, job=job.name,
            rid=job.admitted_reservation_id, bound=bound, job_pods=job.pod_target,
        ))
        return
    if not timeout or now - job.degraded_since < timedelta(seconds=timeout):
        return
    attempt = job.admission_attempt + 1
    await _release_job(
        state, client, config, job, reason="recovery_timeout", now=now,
        retry_at=_error_retry_at(now, attempt),
        message=(
            f"Suspended again: only {bound} of its {_pods(job.pod_target)} have been "
            f"placed on a node for {_duration_text(timeout)} since one of them "
            f"stopped, and the replacement could not be started -- the reservation "
            f"it ran under may have ended, or its GPUs been taken. Its GPUs have been "
            f"released, and it will be admitted again when they can all be placed."
        ),
    )


def _ensure_job_candidate(state: ControllerState, config: Config, job: ManagedJob, now: datetime) -> bool:
    """Make a pending ``on-demand`` Job a candidate in the on-demand admission
    batch, asking for one lease in its name; ``True`` when newly added.

    One candidate per Job, keyed by its uid, so the app ranks it alongside
    pending pods in the same batch and grants it -- all its pods' GPUs in one
    reservation -- or not at all.  Its lease key carries the Job's admission
    attempt, which the Job records, so a Job admitted, suspended and requeued
    never replays a cancelled lease.
    """
    candidate = state.ondemand_candidates.get(job.uid)
    if candidate is not None:
        candidate.gpu_requested = job.total_gpus
        candidate.pod_count = job.pod_target
        candidate.gpus_per_pod = job.gpus_per_pod
        candidate.min_runtime_seconds = job.min_runtime_seconds or 0
        candidate.usage_group = job.usage_group
        candidate.usage_group_source = job.usage_group_source
        candidate.group_label = job.group_label
        candidate.lease_attempt = max(candidate.lease_attempt, job.admission_attempt)
        return False
    state.ondemand_candidates[job.uid] = OnDemandCandidate(
        pod_uid=job.uid,
        pod_name=job.name,
        pod_namespace=job.namespace,
        gpu_class_label=job.gpu_class_label or "",
        gpu_requested=job.total_gpus,
        min_runtime_seconds=job.min_runtime_seconds or 0,
        pod_created_at=job.created_at,
        next_attempt_at=now,
        group_label=job.group_label,
        usage_group=job.usage_group,
        usage_group_source=job.usage_group_source,
        lease_attempt=job.admission_attempt,
        job_uid=job.uid,
        pod_count=job.pod_target,
        gpus_per_pod=job.gpus_per_pod,
    )
    log.info("%s", kv(
        event="ondemand.candidate_added", ns=job.namespace, job=job.name,
        clabel=job.gpu_class_label, gpus=job.total_gpus, job_pods=job.pod_target,
        min_runtime_s=job.min_runtime_seconds, group=job.usage_group,
    ))
    return True


async def _run_job_admission(
    state: ControllerState, client: ReservationClient, config: Config
) -> None:
    """One Job admission pass over every managed Job, oldest first.

    For each Job not finished: an admitted Job is checked for a complete start
    (``_check_job_start``); one its owner suspended has its record cleared and
    its lease given back; one running without admission is suspended
    (``_enforce_job_suspension``); a pending one that cannot be admitted as
    written is told why; and the rest are considered for admission -- a
    booking-backed Job here (``_consider_booked_job``), an on-demand Job by
    joining the on-demand admission batch, which this pass then runs.
    """
    now = datetime.now(timezone.utc)
    await _drain_job_lease_cancels(state, client)
    ondemand_due = False
    for job in sorted(list(state.jobs.values()), key=lambda j: (j.created_at, j.uid)):
        if state.jobs.get(job.uid) is not job:
            continue  # replaced or forgotten during an earlier await
        if job.finished:
            continue
        if job.hold == JOB_HOLD_CONFLICT:
            # Hands off: something else manages its suspend until the hold goes.
            state.remove_ondemand_candidate(job.uid)
            job.target_reservation_id = None
            continue
        if job.admitted and job.hold == JOB_HOLD_PAUSE:
            # Its owner put a running Job on hold: stop it.
            await _release_job(
                state, client, config, job, reason="held", now=now,
                message=(
                    f"Suspended: put on hold ({JOB_HOLD_ANNOTATION}). Remove the "
                    f"annotation to have it admitted again."
                ),
            )
            continue
        if job.admitted:
            await _check_job_progress(state, client, config, job, now)
            continue
        if job.admitted_reservation_id is not None:
            # Admitted, then suspended by something else: its pods are gone.
            await _hold_suspended_job(state, client, config, job, now)
            continue
        if not job.suspended:
            await _enforce_job_suspension(state, client, config, job, now)
            continue
        if job.hold == JOB_HOLD_PAUSE:
            job.target_reservation_id = None
            state.remove_ondemand_candidate(job.uid)
            if config.reservation_wait_event_enabled:
                await _tell_job(config, state, job, JOB_HELD_REASON, (
                    f"On hold ({JOB_HOLD_ANNOTATION}), so it is not admitted. Remove "
                    f"the annotation to have it admitted."
                ), now)
            continue
        # Its pods' cpu and memory against the class's per-GPU limits: judged
        # here, for the whole Job, because its pods are not judged one by one.
        # Live state rather than one of the Job's static problems, since the
        # limits move with the class's nodes; told the same way.
        excess = _job_limit_excess(state, job)
        if job.problems or excess:
            job.target_reservation_id = None
            state.remove_ondemand_candidate(job.uid)
            log.debug("%s", kv(
                event="job.not_admissible", ns=job.namespace, job=job.name,
                reason=",".join(
                    job.problems + ((EXCEEDS_PER_GPU_LIMIT,) if excess else ())
                ),
            ))
            if config.pod_problem_event_enabled:
                await _tell_job(
                    config, state, job, JOB_NOT_ADMISSIBLE_REASON,
                    _job_not_admissible_message(job, config, excess), now,
                )
            continue
        if job.next_attempt_at is not None and now < job.next_attempt_at:
            continue
        if job.mode == JOB_MODE_ON_DEMAND:
            _ensure_job_candidate(state, config, job, now)
            ondemand_due = True
            continue
        await _consider_booked_job(state, config, job, now)
    if ondemand_due:
        await _run_ondemand_admission(state, client, config)


def _job_pass_timeout(state: ControllerState, config: Config, now: datetime) -> float:
    """Seconds until the Job admission loop next runs unwoken.

    Its interval -- or sooner, when a pending Job's booking opens first, so a
    Job waiting for its window starts when it opens rather than an interval
    later; or when an admitted Job's start timeout falls due.
    """
    soonest = now + timedelta(seconds=config.job_admission_interval)
    by_id = {r.id: r for r in state.reservations}
    for job in state.jobs.values():
        if job.pending and job.target_reservation_id in by_id:
            start = slot_start(by_id[job.target_reservation_id])
            if now < start < soonest:
                soonest = start
        if job.admitted and config.job_start_timeout_seconds:
            since = job.degraded_since if job.started_at is not None else job.start_time
            if since is not None:
                due = since + timedelta(seconds=config.job_start_timeout_seconds)
                if now < due < soonest:
                    soonest = due
    return max(_JOB_PASS_MIN_GAP_S, (soonest - now).total_seconds())


async def job_admission_loop(
    state: ControllerState, client: ReservationClient, config: Config
) -> None:
    """Run a Job admission pass when woken (``state.job_wakeup``), or on
    ``JOB_ADMISSION_INTERVAL`` -- sooner when a waiting Job's booking opens."""
    while True:
        timeout = _job_pass_timeout(state, config, datetime.now(timezone.utc))
        try:
            await asyncio.wait_for(state.job_wakeup.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass
        state.job_wakeup.clear()
        with trace.scope("jobs"):
            try:
                await _run_job_admission(state, client, config)
            except Exception as exc:  # noqa: BLE001
                log.error("%s", kv(event="job.pass_failed", err=exc), exc_info=True)
        # A pass that admits a Job is woken by that Job's own MODIFIED event:
        # never run passes back to back faster than this.
        await asyncio.sleep(_JOB_PASS_MIN_GAP_S)


async def pod_watch_loop(
    state: ControllerState, client: ReservationClient, config: Config
) -> None:
    """Stream pod events and update the task queue / on-demand candidates.

    Reserved path (kind="booking"):
    - ADDED / MODIFIED, no toleration → enqueue for reservation matching
    - ADDED / MODIFIED, toleration present → dequeue (already admitted)
    - DELETED → dequeue
    - ADDED inside open window → fast-path immediate toleration attempt

    JIT on-demand path (when ``config.ondemand_lease_enabled``): a pod with
    no reservation admittable now or within ``ONDEMAND_HORIZON_MINUTES`` is
    routed here instead of waiting — see ``_try_request_lease``.
    - ADDED, Pending, has ``galends/minimum-runtime-seconds`` annotation (or
      ``DEFAULT_MINIMUM_RUNTIME_SECONDS`` standing in for it), and names its usage
      group (the group label when REQUIRED_GROUP_LABEL is set, else the
      ``galends/usage-group`` annotation, with ``DEFAULT_USAGE_GROUP`` standing in
      for either — the lease ask's required ``group_name``) → add as a candidate
      and attempt a lease request immediately
    - MODIFIED carrying the scheduler's verdict (``PodScheduled`` now set) for a
      tracked candidate that was parked on an indeterminate guard-1 result →
      re-attempt immediately, so a fresh pod does not wait a full periodic scan.
      Other MODIFIED events do NOT re-trigger a batch (denial and guard retries
      ride the queue-processor tick), so a reconcile-MODIFIED burst cannot
      hammer the reservation app.
    - DELETED or terminal (Succeeded/Failed) → release any held slot, and if the
      pod was admitted under a JIT on-demand lease, cancel that lease too
      (``_teardown_ondemand_lease`` — a lease covers only its one pod)
    - MODIFIED with toleration present → dequeue from candidates (already placed)

    A pod matching neither path (no admittable/future reservation, and not
    JIT-eligible) is left Pending.  So is one requesting no GPUs
    (``NoGpuRequest``), and one requesting more cpu or memory than its class's
    nodes allow per GPU (``ExceedsPerGpuLimit``): both take no path at all.
    """
    watcher = PodWatcher(label_selector="gpu-class")
    horizon = timedelta(minutes=config.ondemand_horizon_minutes)
    async for event_type, pod in watcher.events():
        # One trace per pod event: routing, the fast-path admission it may
        # trigger, and any lease teardown all share an id. A watch stream is
        # interleaved, so without this the lines of two concurrent pods'
        # handling would be indistinguishable in the log.
        with trace.scope("pod"):
            try:
                uid: str = pod.metadata.uid
                name: str = pod.metadata.name
                namespace: str = pod.metadata.namespace
                labels: dict[str, str] = pod.metadata.labels or {}
                gpu_class_label: str | None = labels.get("gpu-class")

                if not gpu_class_label:
                    # Label key present but value is empty string — skip.
                    continue

                # Optional usage-group constraint (REQUIRED_GROUP_LABEL).  None both when
                # the feature is disabled and when the pod lacks a (non-empty) value; a
                # labelless pod (feature on) matches no booking and is never JIT-eligible
                # either — it is left Pending for future "born overstay" handling, unless
                # DEFAULT_USAGE_GROUP names a group to fall back to.  The default stands
                # in for the label wholesale: the pod matches that group's reservations
                # on the reserved path exactly as if it had carried the label itself.
                group_label: str | None = (
                    labels.get(config.required_group_label) or config.default_usage_group
                    if config.required_group_label
                    else None
                )

                if event_type == "DELETED":
                    # --- reserved path cleanup ---
                    state.dequeue_pod(uid)
                    # --- JIT candidate cleanup ---
                    unplaced = state.ondemand_candidates.get(uid)
                    if unplaced is not None:
                        deletion_time = datetime.now(timezone.utc)
                        waited = int((deletion_time - unplaced.pod_created_at).total_seconds())
                        log.info("%s", kv(
                            event="ondemand.unmet_demand", ns=unplaced.pod_namespace,
                            pod=unplaced.pod_name, clabel=unplaced.gpu_class_label,
                            gpus=unplaced.gpu_requested,
                            min_runtime_s=unplaced.min_runtime_seconds,
                            submitted=unplaced.pod_created_at, deleted=deletion_time,
                            waited_s=waited,
                        ))
                    state.remove_ondemand_candidate(uid)
                    state.forget_pending_status(uid)
                    # A managed Job's pod: no longer held for, or counted under, its Job.
                    job_pod = _forget_job_pod(state, uid)
                    # Occupancy is the unified budget map for every admission path, so a
                    # deleted pod must always be released, regardless of on-demand
                    # placement being enabled (otherwise reserved-path budget leaks until
                    # the next reconcile).
                    released = state.release_pod(uid)
                    # And off its node, before anything awaits: a candidate
                    # guard 5 holds for room there may now fit.
                    node_freed = _note_gpu_pod(state, uid, None, datetime.now(timezone.utc))
                    if job_pod or node_freed:
                        state.job_wakeup.set()
                    # Record any overstay before teardown removes the lease from
                    # state.reservations (so guarantee_end can still resolve the window).
                    await _report_overstay_if_any(
                        state, client, config, pod, datetime.now(timezone.utc), "deleted"
                    )
                    # If this pod was admitted under a JIT on-demand lease, release the
                    # lease too — it exists only to cover this pod (no-op for bookings).
                    lease_released = await _teardown_ondemand_lease(state, client, pod)
                    # Its GPUs are free: a pod waiting on the same reservation
                    # need not wait for the next tick to take them.
                    await _retry_waiters(state, config, released)
                    if lease_released or node_freed:
                        # Nor need an on-demand candidate: the lease's capacity
                        # is back in the app's calendar, or the pod's GPUs are
                        # free on a node a held candidate may use.
                        await _run_ondemand_admission(state, client, config)

                elif event_type in ("ADDED", "MODIFIED"):
                    phase = get_pod_phase(pod)
                    has_tol = pod_has_toleration(pod, TOLERATION_KEY, gpu_class_label, "NoSchedule")

                    # --- terminal pod: free its slot ---
                    # Unconditional (not gated on the on-demand flag) for the same reason
                    # as the DELETED branch: occupancy covers all paths.  The continue also
                    # keeps a terminal pod out of the has_tol keep-warm below, which would
                    # otherwise re-add it to occupancy on every MODIFIED event.
                    if phase in TERMINAL_PHASES:
                        # Off the reserved queue too, or a pod that finished
                        # before its window opened would be told it is waiting
                        # for it until the window came round.
                        state.dequeue_pod(uid)
                        state.remove_ondemand_candidate(uid)
                        state.forget_pending_status(uid)
                        job_pod = _forget_job_pod(state, uid)
                        released = state.release_pod(uid)
                        node_freed = _note_gpu_pod(
                            state, uid, None, datetime.now(timezone.utc)
                        )
                        if job_pod or node_freed:
                            state.job_wakeup.set()
                        # Record any overstay before teardown removes the lease from
                        # state.reservations (so guarantee_end can still resolve).
                        await _report_overstay_if_any(
                            state, client, config, pod, datetime.now(timezone.utc), "pod-terminated"
                        )
                        # A pod that finished on its own no longer needs its JIT lease;
                        # cancel it if that's what admitted this pod (no-op otherwise).
                        lease_released = await _teardown_ondemand_lease(state, client, pod)
                        # The next job queued on the same reservation starts now,
                        # not on the next tick.
                        await _retry_waiters(state, config, released)
                        if lease_released or node_freed:
                            # And an on-demand candidate waiting on capacity is
                            # offered the lease's now, or the GPUs the pod held
                            # on a node it may use.
                            await _run_ondemand_admission(state, client, config)
                        continue

                    if has_tol:
                        # Pod already admitted — remove from whichever queue it may be in.
                        state.dequeue_pod(uid)
                        state.remove_ondemand_candidate(uid)
                        # Nothing is holding it any more, so nothing is left to tell.
                        state.forget_pending_status(uid)
                        # A reserved-path holder vouches for every window its chained
                        # session spans; pass its booking id so all are cleared at once.
                        booking_id = parse_booking_reference(get_pod_booking_reference(pod))
                        state.mark_pod_seen_for_noshow(
                            namespace, gpu_class_label, booking_id, group_label
                        )
                        # Keep occupancy warm between ticks: record this admitted pod under
                        # its booking-reference id, so capacity accounting survives a restart.
                        if booking_id is not None:
                            state.record_placement(booking_id, uid, get_pod_gpu_count(pod))
                            state.holder_names[uid] = (namespace, name)
                        # A managed Job's pod counts against its Job's claim.
                        owner = get_owner_job_uid(pod)
                        if state.managed_job(owner) is not None:
                            state.pod_jobs[uid] = owner
                            state.held_job_pods.pop(uid, None)
                        # And keep per-node accounting current: the pod binding to a
                        # node, or starting to terminate (its GPUs are being
                        # recovered), moves GPUs there.  A change that made room
                        # re-attempts a candidate guard 5 holds that now fits.
                        if _note_gpu_pod(
                            state, uid, _gpu_pod_of_watched(pod, gpu_class_label),
                            datetime.now(timezone.utc),
                        ):
                            await _run_ondemand_admission(state, client, config)
                        # A Job's pod binding may complete its Job's start.
                        if uid in state.pod_jobs:
                            state.job_wakeup.set()
                        continue

                    gpu_count = get_pod_gpu_count(pod)
                    now = datetime.now(timezone.utc)
                    if gpu_count < 1:
                        # A gpu-class pod asking for no GPUs is ignored: there is
                        # nothing for a reservation to hold, the app refuses a
                        # 0-GPU lease (a 422 that used to be retried forever),
                        # and a toleration would only put a CPU-only pod on a
                        # GPU node.  Its owner is told why, on first sight and
                        # each resync -- pod resources are immutable, so a
                        # MODIFIED cannot change the verdict.
                        state.remove_ondemand_candidate(uid)
                        state.dequeue_pod(uid)
                        if event_type == "ADDED":
                            log.debug("%s", kv(
                                event="pod.left_pending", ns=namespace, pod=name,
                                reason="no_gpu_request",
                            ))
                            if phase == "Pending":
                                await _emit_no_gpu_request_event(
                                    config, state, uid, name, namespace,
                                    gpu_class_label, now,
                                )
                        continue
                    # A managed Job's pod is admitted under its Job's reservation
                    # or held -- never routed, matched or leased on its own.  Its
                    # cpu and memory are judged once, for the whole Job, before
                    # the Job is admitted (_job_limit_excess), not pod by pod.
                    job = await _owner_job(state, config, pod)
                    if job is not None:
                        await _route_job_pod(
                            state, config, pod, job, gpu_count, gpu_class_label,
                            group_label,
                        )
                        continue
                    # A pod asking for more cpu or memory than its GPUs allow on
                    # its class's nodes is refused on every path: queued for a
                    # booking, it would only be refused when the window opened,
                    # and on demand it would be charged for a lease it may not
                    # use.  Told on first sight and each resync, like the no-GPU
                    # pod above -- and re-judged then, so a pod refused before
                    # its class's nodes were relabelled is admitted once they
                    # allow it.  Unlike a GPU request the verdict can change
                    # between events (the limits move with the nodes, and an
                    # in-place resize moves the requests), so a MODIFIED that
                    # takes the pod off a path it was on says so too.
                    excess = _per_gpu_limit_excess(state, pod, gpu_class_label, gpu_count)
                    if excess:
                        was_routed = (
                            uid in state.task_queue or uid in state.ondemand_candidates
                        )
                        state.remove_ondemand_candidate(uid)
                        state.dequeue_pod(uid)
                        if event_type == "ADDED" or was_routed:
                            await _refuse_over_per_gpu_limits(
                                config, state, uid, name, namespace,
                                gpu_class_label, gpu_count, excess, now,
                                tell=phase == "Pending",
                            )
                        continue
                    admittable = state.find_admittable_reservation(
                        namespace, gpu_class_label, gpu_count, now, horizon, group_label
                    )

                    if admittable is not None:
                        # ---- reserved path: a match is open now, or opens soon ----
                        state.remove_ondemand_candidate(uid)
                        state.enqueue_pod(
                            uid, name, namespace, gpu_class_label, gpu_count, group_label,
                            reservation=admittable,
                        )

                        # Fast path: ADDED pod inside an open window — don't wait for
                        # the queue processor's QUEUE_PROCESSOR_INTERVAL tick (default 300 s).
                        if event_type == "ADDED":
                            entry = state.task_queue.get(uid)
                            if entry is not None:
                                # Re-fetch now: enqueue_pod just stamped next_attempt_at
                                # with its own datetime.now(), which can be a hair later
                                # than the *now* captured above for the admittable check.
                                now = datetime.now(timezone.utc)
                                # Honor the retry cooldown: on a watch reconnect every
                                # pod is replayed as ADDED, and enqueue_pod is
                                # idempotent, so without this guard the fast path would
                                # retry an entry still in budget-full/error backoff,
                                # ignoring next_attempt_at as the queue processor does (B8).
                                if (
                                    slot_start(entry.reservation) <= now < slot_end(entry.reservation)
                                    and now >= entry.next_attempt_at
                                ):
                                    log.info("%s", kv(
                                        event="pod.fast_path", ns=namespace, pod=name,
                                        rid=entry.reservation.id,
                                    ))
                                    if await _try_apply_toleration(
                                        state, uid, entry, config.scheduling_gate_name,
                                        config=config,
                                    ):
                                        state.dequeue_pod(uid)
                                # Not admitted on the spot: say what it waits for
                                # -- its window, or (having lost a race for the
                                # last GPU) its owner's other pods.
                                if uid in state.task_queue:
                                    await _tell_queued_status(config, state, uid, entry, now)
                        continue

                    # A pod may declare that it wants no runtime guarantee at
                    # all.  It is then admitted under a zero-length, zero-SU
                    # best-effort stub rather than a guaranteed lease, so it
                    # needs no minimum runtime to size one -- which is the point:
                    # a job with no runtime to promise had no way to say so, and
                    # a 0 in the minimum-runtime annotation cannot mean it (that
                    # is the floor for "at least this long").
                    best_effort = (
                        config.best_effort_enabled
                        and get_pod_runtime_guarantee_request(pod) == "none"
                    )
                    # DEFAULT_MINIMUM_RUNTIME_SECONDS stands in for a pod that never
                    # declared one (or declared junk).  0 means "no default", which
                    # leaves the historical behaviour: no annotation, no JIT.
                    min_rt = get_pod_min_runtime_seconds(pod) or (
                        config.default_min_runtime_seconds or None
                    )
                    # Usage group a JIT lease ask would carry: group_name is a
                    # *required* natural key on the app's lease-create endpoint, so a
                    # pod must name its group to be JIT-eligible — via the group label
                    # when REQUIRED_GROUP_LABEL is on (the label doubles as the group
                    # source), else via the galends/usage-group annotation.  The group
                    # label already carries DEFAULT_USAGE_GROUP when it applies; the
                    # annotation branch falls back to the same default, so one setting
                    # covers a pod that named no group by either route.
                    own_group_annotation = get_pod_usage_group(pod)
                    if config.required_group_label:
                        usage_group: str | None = group_label
                        own_group = labels.get(config.required_group_label)
                        own_source = "label"
                    else:
                        usage_group = own_group_annotation or config.default_usage_group
                        own_group = own_group_annotation
                        own_source = "annotation"
                    # Where the group came from, so a group the app turns out not
                    # to know can be traced back to what set it (see
                    # _usage_group_source_phrase).
                    usage_group_source = (
                        own_source if own_group else ("default" if usage_group else None)
                    )
                    # A best-effort pod needs no minimum runtime -- it sizes
                    # nothing -- but still needs a usage group, because
                    # group_name is a required natural key on the app's create.
                    jit_eligible = (
                        config.ondemand_lease_enabled
                        and phase == "Pending"
                        and (min_rt is not None or best_effort)
                        and usage_group is not None
                    )
                    # Job-input annotations the controller is ignoring.  Read only
                    # where they are reported -- first sight of the pod, and each
                    # watch resync -- and without the minimum runtime when the pod
                    # is best-effort, which has no use for one.
                    problems: list[AnnotationProblem] = []
                    if event_type == "ADDED":
                        problems = [
                            problem
                            for problem in get_pod_annotation_problems(
                                pod, best_effort_enabled=config.best_effort_enabled
                            )
                            if not (best_effort and problem.annotation == MIN_RUNTIME_ANNOTATION)
                        ]

                    if jit_eligible:
                        # ---- JIT on-demand path ----
                        if event_type == "ADDED":
                            ts = get_pod_creation_timestamp(pod)
                            pod_created_at = ts if ts is not None else now
                            log.debug("%s", kv(
                                event="pod.routed_jit", ns=namespace, pod=name,
                                clabel=gpu_class_label, reason="no_admittable_reservation",
                            ))
                            # One path per pod: a pod queued for a reservation
                            # that can no longer take it (it filled up, or the
                            # pod lost a race for its last GPU) goes on demand
                            # instead of being held by both.  Only here, where
                            # the candidate is added -- a MODIFIED does not add
                            # one, so dequeuing on it would leave the pod on
                            # neither path until the next resync.
                            state.dequeue_pod(uid)
                            state.add_ondemand_candidate(
                                uid, name, namespace, gpu_class_label, gpu_count,
                                min_rt or 0,
                                pod_created_at, group_label, usage_group,
                                best_effort=best_effort,
                                usage_group_source=usage_group_source,
                            )
                            # Before the admission batch, so an ignored annotation is
                            # told ahead of whatever the batch does with the pod.
                            await _emit_annotation_notice(
                                config, state, uid, name, namespace, problems, now,
                            )
                            # Responsive path: a newly-discovered candidate kicks an
                            # immediate admission batch covering it plus every other due
                            # waiter (coalesced, so an ADDED burst does not launch a
                            # batch per event).  Most MODIFIED events deliberately do
                            # NOT re-trigger — denial and guard retries ride the
                            # queue-processor tick — so a burst of reconcile MODIFIEDs
                            # cannot hammer the reservation app.
                            await _run_ondemand_admission(state, client, config)
                        elif event_type == "MODIFIED":
                            # The one MODIFIED worth reacting to: the scheduler has just
                            # recorded a verdict for a candidate we parked on an
                            # indeterminate guard-1 result.  Without this, that candidate
                            # waits up to a full periodic scan (~270-300 s) even though
                            # it became admissible within ~1 s of ADDED.
                            #
                            # Tightly scoped so the anti-hammer property holds:
                            # is_gpu_gated_pending() is a pure in-memory check on the
                            # watch object (no API call), and only a tracked candidate
                            # still flagged awaiting_schedule_signal can trigger — so an
                            # ordinary reconcile MODIFIED costs one boolean and returns.
                            # The flag is cleared before the batch runs (fires at most
                            # once per park), and because only the guard-1-None branch
                            # sets it, resetting next_attempt_at here can never defeat a
                            # denial or guard-3/4 backoff.
                            candidate = state.ondemand_candidates.get(uid)
                            if (
                                candidate is not None
                                and candidate.awaiting_schedule_signal
                                and is_gpu_gated_pending(pod, TOLERATION_KEY) is not None
                            ):
                                candidate.awaiting_schedule_signal = False
                                candidate.next_attempt_at = datetime.now(timezone.utc)
                                log.debug("%s", kv(
                                    event="ondemand.schedule_verdict", ns=namespace, pod=name,
                                ))
                                await _run_ondemand_admission(state, client, config)
                        continue

                    # Not JIT-eligible (missing the min-runtime annotation, the
                    # required group label, or the galends/usage-group annotation):
                    # preserve the existing wait-for-window behaviour if some future
                    # reservation matches, however far off or over budget; otherwise
                    # leave the pod Pending.
                    any_match = state.find_best_reservation(
                        namespace, gpu_class_label, group_label, gpu_count
                    )
                    if any_match is not None:
                        state.remove_ondemand_candidate(uid)
                        state.enqueue_pod(
                            uid, name, namespace, gpu_class_label, gpu_count, group_label,
                            reservation=any_match,
                        )
                        entry = state.task_queue.get(uid)
                        if event_type == "ADDED" and entry is not None:
                            # This pod is queued only because it could not go on
                            # demand, so what stops it is what would let it start
                            # sooner: recorded for its wait Event, which also
                            # names any annotation ignored on the way (read only
                            # on ADDED).  Nothing to record where on-demand
                            # admission is off -- there is no sooner to offer.
                            entry.ondemand_ineligibility = tuple(
                                _ondemand_ineligibility(
                                    config,
                                    min_runtime=min_rt,
                                    best_effort=best_effort,
                                    usage_group=usage_group,
                                    problems=problems,
                                    has_usage_group_annotation=(
                                        own_group_annotation is not None
                                    ),
                                )
                                if config.ondemand_lease_enabled else ()
                            )
                            await _tell_queued_status(config, state, uid, entry, now)
                    elif event_type == "ADDED":
                        log.debug("%s", kv(
                            event="pod.left_pending", ns=namespace, pod=name,
                            reason="no_match_not_jit_eligible",
                        ))
                        # Nothing will ever pick this pod up as it stands, so its
                        # owner has to be told why -- a pod not waiting on the
                        # scheduler (not Pending) has nothing to be told.
                        # "No reservation matches" is only said once a full
                        # fetch has shown the reservation list: before that
                        # it is merely empty, and the claim would be false.
                        if phase == "Pending":
                            if (
                                state.gpu_classes_known
                                and gpu_class_label not in state.gpu_class_ids
                            ):
                                await _emit_unknown_class_event(
                                    config, state, uid, name, namespace,
                                    gpu_class_label, now,
                                )
                            elif state.reservations_known:
                                await _emit_no_reservation_event(
                                    config, state, uid, name, namespace,
                                    gpu_class_label, group_label,
                                    _ondemand_ineligibility(
                                        config,
                                        min_runtime=min_rt,
                                        best_effort=best_effort,
                                        usage_group=usage_group,
                                        problems=problems,
                                        has_usage_group_annotation=(
                                            own_group_annotation is not None
                                        ),
                                    ),
                                    now,
                                )
            except Exception as exc:  # noqa: BLE001
                # One bad event (malformed object, handler bug) must not kill
                # the consumer: before this guard the task died silently, and
                # the events() generator's finally tore the watch thread down
                # with it. Log and move to the next event; CancelledError is a
                # BaseException and still propagates for shutdown.
                log.error("%s", kv(
                    event="pod.event_failed", watch_event=event_type,
                    ns=getattr(getattr(pod, "metadata", None), "namespace", None),
                    pod=getattr(getattr(pod, "metadata", None), "name", None),
                    err=exc,
                ), exc_info=True)


async def _cancel_pending_noshows(
    state: ControllerState, client: ReservationClient, snapshot: list
) -> None:
    """Durably cancel each declared no-show still awaiting one (POST
    ``/api/reservations/{id}/cancel``, ``reason="no-show"``), so the app can
    re-book the window immediately and a restart never needs to re-arm it.

    Re-verified against *snapshot* (this tick's fresh pod snapshot) first — an
    id with a pod now admitted under it (a last-second arrival racing the
    declaration) is skipped rather than cancelled out from under it.  On
    success the id is dropped from ``state.reservations`` and
    ``state.pending_noshow_cancels``; on failure it is left pending and
    retried next tick.
    """
    if not state.pending_noshow_cancels:
        return
    occupied_ids = {
        p.reservation_id
        for p in snapshot
        if p.phase in ("Running", "Pending") and p.reservation_id is not None
    }
    async with state.reservation_lock:
        for rid in sorted(state.pending_noshow_cancels):
            if rid in occupied_ids:
                log.info("%s", kv(
                    event="noshow.cancel_skipped", rid=rid, reason="pod_now_admitted",
                ))
                continue
            if await client.cancel_reservation(rid, "no-show"):
                state.reservations = [r for r in state.reservations if r.id != rid]
                state.pending_noshow_cancels.discard(rid)
                log.info("%s", kv(event="noshow.cancelled", rid=rid))
            else:
                log.warning("%s", kv(event="noshow.cancel_failed", rid=rid))


# ---------------------------------------------------------------------------
# Background loop 3: queue processor
# ---------------------------------------------------------------------------


def _refresh_node_feasibility(
    state: ControllerState,
    config: Config,
    snapshot: list,
    taken_at: datetime,
    inventory: Optional[dict[str, dict[str, int]]],
    node_labels: dict[str, dict[str, str]],
    now: datetime,
    node_sizes: Optional[dict[str, dict[str, Decimal]]] = None,
) -> None:
    """Rebuild what guards 1b, 3, 4 and 5 read from one tolerated-pod snapshot
    (LISTed no earlier than *taken_at*) and one node inventory (``None`` when
    that snapshot failed).

    Every queue tick runs it, and so does startup, before the pod watch replays
    every pending pod as ADDED (``_seed_node_feasibility``): with nothing
    recorded yet every guard fails open, and each replayed candidate would be
    judged -- and granted -- against no data at all.

    The per-pod GPU map is rebuilt whatever the inventory did: it is pod facts,
    and rebuilding it is what self-heals a watch event the controller missed.
    """
    state.rebuild_gpu_pods(
        {
            p.uid: record
            for p in snapshot
            if (record := _gpu_pod_of_snapshot(p)) is not None
        },
        taken_at,
    )
    # Guards 1 and 5: free GPUs per node, per class, and node labels and sizes --
    # the per-node detail a pod with a node placement is measured against, and
    # its collapse to the largest single-node opening.
    if inventory is not None:
        state.install_node_inventory(inventory, node_labels, node_sizes)
    free_by_node = state.node_free_by_node_class if inventory is not None else None

    # Guard 3: refresh safety interlock from the same snapshot.  A holder kept
    # Pending by its own node selector or affinity -- it allows none of the
    # class's nodes, or only full ones while another has room -- is left out:
    # it says nothing about the class, and counting it would let one pod pinned
    # to a busy host pause on-demand admission for everyone on the class.  With
    # no inventory this tick every stuck holder counts, as it always did.
    if config.ondemand_lease_enabled:
        stuck = []
        # Managed Jobs with a pod on a node.  A Job's other pods stuck Pending
        # are a partial start, which the Job's start timeout resolves for it
        # (_check_job_start); a stuck Job pod counts only when none of its
        # Job's pods could be placed -- what would happen to any pod on a
        # broken class.
        placed_jobs = {
            p.job_uid for p in snapshot
            if state.managed_job(p.job_uid) is not None
            and p.node_name and p.deletion_timestamp is None
        }
        for p in snapshot:
            if not (p.phase == "Pending" and p.scheduled_false and p.gpu_class):
                continue
            if p.job_uid in placed_jobs:
                log.debug("%s", kv(
                    event="interlock.holder_excluded", ns=p.namespace, pod=p.name,
                    clabel=p.gpu_class, guard=3, reason="partial_gang",
                ))
                continue
            class_free = free_by_node.get(p.gpu_class) if free_by_node is not None else None
            if class_free is not None and p.placement is not None:
                excused = placement_stall_reason(
                    p.gpu_count, class_free,
                    _placement_nodes(p.placement, class_free, state.node_labels),
                )
                if excused is not None:
                    log.debug("%s", kv(
                        event="interlock.holder_excluded", ns=p.namespace,
                        pod=p.name, clabel=p.gpu_class, guard=3, reason=excused,
                        detail=_placement_text(p.placement),
                    ))
                    continue
            stuck.append((p.namespace, p.name, p.gpu_class, p.reservation_id))
        new_classes = {gpu_class for _, _, gpu_class, _ in stuck}
        old_classes = state.stuck_holder_gpu_classes
        state.stuck_holder_gpu_classes = new_classes
        state.stuck_holder_pods = {
            gpu_class: [f"{ns}.{name}" for ns, name, gc, _ in stuck if gc == gpu_class]
            for gpu_class in new_classes
        }
        activated = new_classes - old_classes
        # What held the class when it stalled, for the on-demand commitment's
        # measure: which reservations the stuck pods run under (so a report can
        # tell a within-allocation lease from anything else, off the ledger), and
        # the GPUs pods past their runtime guarantee held on nodes the inventory
        # counts -- the pool boundary preemption and headroom reclaim from.  A
        # synchronous read of the reservation state, like the rest of guard 3.
        views = [_pod_view(p, inventory) for p in snapshot] if activated else []
        for gpu_class in activated:
            affected = [(ns, name, rid) for ns, name, gc, rid in stuck if gc == gpu_class]
            log.warning("%s", kv(
                event="interlock.activated", clabel=gpu_class, guard=3,
                count=len(affected),
                pods=[f"{ns}.{name}" for ns, name, _ in affected],
                rids=sorted({rid for _, _, rid in affected if rid is not None}),
                overstay_gpus=state.overstay_gpus(gpu_class, views, now),
            ))
        for gpu_class in old_classes - new_classes:
            log.info("%s", kv(event="interlock.cleared", clabel=gpu_class, guard=3))

    # Guards 1b and 4 read the rest of the same inventory.  The free maps
    # guards 1 and 5 read were re-derived above, by install_node_inventory.
    if config.ondemand_lease_enabled and inventory is not None:
        # Guard 1b reads the node *count* from the same inventory: free
        # GPUs cannot distinguish "class is full" from "class has no nodes
        # left", and those want opposite treatment (grant and wait, versus
        # do not mint a lease at all).  The classes the app knows are passed
        # in because a drained class is absent from the inventory, not zero.
        state.class_node_counts = node_counts_by_class(inventory, state.gpu_class_ids)
        # Guard 4: re-check the overcommit pause from the same inventory, so
        # it lifts (or engages) on this tick's cadence instead of waiting
        # for the hourly audit.
        _refresh_overcommit_pause(state, gpu_capacity_by_class(inventory))
        for _cls, _free in sorted(state.node_free_by_class.items()):
            log.debug("%s", kv(
                event="queue.node_feasibility", clabel=_cls, node_free=_free,
                nodes=state.class_node_counts.get(_cls, 0),
            ))


async def _seed_node_feasibility(state: ControllerState, config: Config) -> None:
    """Take the node-feasibility snapshot once before the pod watch starts.

    The queue tick is the only other thing that takes it, and its loop sleeps
    one ``QUEUE_PROCESSOR_INTERVAL`` before its first tick -- while the watch's
    opening LIST replays every pending pod as ADDED, each starting an admission
    batch.  With no maps yet, guards 1b, 3 and 5 all fail open, so every pod
    waiting at a restart or rollout -- a pod pinned to full nodes above all --
    was granted an SU-charged lease it could not start under.  Best-effort: a
    failure is logged and leaves the maps empty, which is how they started.

    The per-GPU cpu / memory limits come from the same node LIST and are
    seeded whether or not on-demand admission is on: they bind the reserved
    path too, whose fast path admits a replayed pod inside an open window at
    once -- before any tick -- and the replay is when every pod that arrived
    while the controller was down is judged.  So the node LIST is taken first,
    and the limits installed before the pod LIST that only the guards need.
    """
    taken_at = datetime.now(timezone.utc)
    node_labels: dict[str, dict[str, str]] = {}
    node_limits: dict[str, dict[str, dict]] = {}
    node_sizes: dict[str, dict[str, Decimal]] = {}
    try:
        inventory = await snapshot_node_gpu_inventory(
            TOLERATION_KEY, labels_out=node_labels, limits_out=node_limits,
            sizes_out=node_sizes,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(event="startup.node_feasibility_failed", err=exc), exc_info=True)
        return
    _refresh_per_gpu_limits(state, node_limits)
    # The guard maps and gang fit are only read by on-demand and Job admission.
    if not (config.ondemand_lease_enabled or config.job_admission_enabled):
        return
    try:
        snapshot = await snapshot_tolerated_pods(
            TOLERATION_KEY, config.required_group_label, config.default_usage_group
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(event="startup.node_feasibility_failed", err=exc), exc_info=True)
        return
    _refresh_node_feasibility(
        state, config, snapshot, taken_at, inventory, node_labels,
        datetime.now(timezone.utc), node_sizes,
    )
    log.info("%s", kv(
        event="startup.node_feasibility", classes=len(inventory),
        nodes=sum(len(nodes) for nodes in inventory.values()),
    ))


# A pod admitted under an on-demand lease is normally bound within seconds; one
# still unbound this long after its lease started is being charged SU for a GPU
# it is not using.  Fixed rather than configurable: it only decides when the
# condition is worth a line, and the line carries how long it has lasted.
LEASE_UNBOUND_WARNING_SECONDS = 120


def _warn_unbound_leases(state: ControllerState, now: datetime) -> None:
    """Log ``lease.unbound`` for every pod admitted under an on-demand lease
    that is still not bound to a node ``LEASE_UNBOUND_WARNING_SECONDS`` after
    the lease started.

    The measure of what guard 5 does not prevent: a lease charged while its pod
    sat Pending, because something took the opening between the grant and the
    bind, or the pod waits on something the controller cannot see.  The app
    anchors a lease at its own "now" when it grants it, so ``unbound_s`` is the
    time charged so far without a GPU.  Restated every queue tick for as long as
    it lasts.  A booking's pod waiting is not reported -- its window was paid
    for whether or not the pod binds, and a stuck holder is guard 3's to report
    -- and nor is a best-effort pod, which costs nothing.
    """
    by_id = {r.id: r for r in state.reservations}
    for p in state.gpu_pods.values():
        if p.node_name is not None or p.reservation_id is None:
            continue
        lease = by_id.get(p.reservation_id)
        if lease is None or lease.kind != "on_demand" or lease.status != "active":
            continue
        unbound_s = int((now - slot_start(lease)).total_seconds())
        if unbound_s < LEASE_UNBOUND_WARNING_SECONDS:
            continue
        # Whether the pod's own placement explains the wait, as guard 3 judges
        # it: none of its nodes has room while another node of the class does,
        # or it allows none.  Absent when it does not.
        class_free = state.node_free_by_node_class.get(p.gpu_class)
        reason = None
        if class_free is not None and p.placement is not None:
            reason = placement_stall_reason(
                p.gpu_count, class_free,
                _placement_nodes(p.placement, class_free, state.node_labels),
            )
        log.warning("%s", kv(
            event="lease.unbound", rid=p.reservation_id, ns=p.namespace,
            pod=p.name, clabel=p.gpu_class, gpus=p.gpu_count,
            unbound_s=unbound_s, reason=reason,
            detail=_placement_text(p.placement) if p.placement is not None else None,
        ))


async def queue_processor_loop(
    state: ControllerState, client: ReservationClient, config: Config
) -> None:
    """Every ``config.queue_processor_interval`` s, scan the work queue and apply tolerations where eligible.

    Reserved-path logic per entry:
    1. If the reservation window has expired → remove from queue.
    2. If the window hasn't opened yet, or the entry is in retry cooldown → skip.
    3. Delegate budget check + patch to ``_try_apply_toleration``.

    JIT on-demand path (when ``config.ondemand_lease_enabled``):
    4. For each candidate whose ``next_attempt_at`` has passed, attempt a lease
       request (``_try_request_lease``) in FIFO order.

    Note: reserved pods that arrive inside an open window are handled immediately
    by the pod-watch loop fast path and typically won't reach this loop at all.
    This loop covers pods queued before their window opened and retries for pods
    that were ineligible on a previous attempt.
    """
    while True:
        await asyncio.sleep(config.queue_processor_interval)
        # One trace per tick, inherited by the merge/adopt/lease work it
        # fans out — including the app calls those make.
        with trace.scope("queue"):
            try:
                await _run_queue_tick(state, client, config)
            except Exception as exc:  # noqa: BLE001
                log.error("%s", kv(event="queue.tick_failed", err=exc), exc_info=True)


async def _run_queue_tick(
    state: ControllerState, client: ReservationClient, config: Config
) -> None:
    """One queue-processor tick, extracted so the loop can guard it whole
    (the same loop-body shape the fetch/preemption/audit loops already use).
    See ``queue_processor_loop`` for the tick's contract.
    """
    now = datetime.now(timezone.utc)

    # One cluster snapshot of tolerated pods drives occupancy, the claimed
    # set, and guard 3 — replacing the per-attempt namespaced counts and the
    # separate guard scans.  On failure, keep the previous state rather than
    # dropping budget / no-show protection.
    snapshot = None
    try:
        snapshot = await snapshot_tolerated_pods(
            TOLERATION_KEY, config.required_group_label, config.default_usage_group
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(event="queue.snapshot_failed", target="pods", err=exc), exc_info=True)

    if snapshot is not None:
        live = [p for p in snapshot if p.phase in ("Running", "Pending")]
        # Rebuild occupancy from live tolerated pods (self-healing).
        state.reconcile_occupancy(
            [
                (p.reservation_id, p.uid, p.gpu_count)
                for p in live
                if p.reservation_id is not None
            ]
        )
        # Rebuilt alongside, so a waiting pod can be told which pods hold its
        # reservation, and so the directory cannot outgrow the cluster.
        state.holder_names = {
            p.uid: (p.namespace, p.name) for p in live if p.reservation_id is not None
        }
        # And which managed Job each admitted pod belongs to, from the same
        # snapshot, so a Job's claim is net of exactly the pods occupancy holds.
        state.pod_jobs = {
            p.uid: p.job_uid
            for p in live
            if p.reservation_id is not None and state.managed_job(p.job_uid) is not None
        }
        # Claim every window a live holder occupies (chain-aware) before
        # declaring no-shows -- and every booking a managed Job runs under or
        # is waiting for, which may have no pod to vouch for it yet.
        holder_ids = [
            p.reservation_id for p in live if p.reservation_id is not None
        ]
        state.refresh_claimed_reservations(
            holder_ids + state.job_vouched_reservation_ids(), now
        )

    state.check_noshow_deadlines(now)

    # No-show → cancel: durably free the window app-side.  Skipped
    # entirely when the snapshot failed this tick; pending ids simply
    # retry next tick.
    if snapshot is not None:
        await _cancel_pending_noshows(state, client, snapshot)

    # Merge JIT-lease pods into a now-open matching booking, then adopt
    # overstay pods whose user has re-booked capacity: both re-link pods to a
    # reservation the user holds (the merge additionally retires the lease),
    # so they stop surfacing as overstay even when no boundary is near for the
    # preemption sweep to act on.  Held under the reservation lock (unlike the
    # rest of this tick) so a concurrent fetch/push cannot swap the
    # reservation set across the patch awaits.  The same view list is threaded
    # through both so a just-merged pod is not re-processed by adoption.
    # Reconcile the live guarantee-status annotations from this snapshot,
    # *before* merge/adoption: a pod whose guarantee has lapsed since it was
    # stamped flips to "overstay" here, then a rescued pod is authoritatively
    # re-stamped "guaranteed" by the adoption/merge ``_record_guarantee``
    # below — so a just-re-linked pod is never left flickering on this tick's
    # stale (pre-re-link) reservation id.  The plan reads reservation state,
    # so it is computed under the lock; the best-effort I/O runs outside.
    if snapshot is not None:
        async with state.reservation_lock:
            views = [_pod_view(p) for p in snapshot]
            status_plan = state.plan_guarantee_status(views, now)
            # Same lock acquisition and the same view list: both planners read
            # the reservation set, and taking it twice would let a fetch replace
            # that set between them, so the two annotation families could
            # describe different reservations for the same pod.
            facts_plan = state.plan_reservation_facts(views)
        await _apply_guarantee_status(snapshot, status_plan)
        # After the status reconcile, so that on the tick an in-place extension
        # lands the pod's guaranteed-until moves forward first and the fact it
        # is derived from follows.  Both are best-effort and independent; the
        # order only decides which is briefly the staler of the two.
        await _apply_reservation_facts(snapshot, facts_plan)

    if snapshot is not None and (
        config.ondemand_merge_enabled or config.pod_adoption_enabled
    ):
        async with state.reservation_lock:
            views = [_pod_view(p) for p in snapshot]
            await _merge_ondemand_into_bookings(state, client, config, views, now)
            await _adopt_pods(state, config, views, now)
            await _adopt_jobs(state, config, views, now)
    # Retry any merged-lease cancels that did not land on an earlier tick so a
    # merged lease never lingers holding capacity / accruing SU.
    await _drain_pending_merge_cancels(state, client)

    # One node inventory per tick feeds guards 1b, 3, 4 and 5, and the per-GPU
    # cpu / memory limits -- which bind every admission path, so the LIST is
    # taken whether or not on-demand admission is on.  It is joined
    # with this tick's tolerated `snapshot`, deliberately reused rather than
    # re-fetched alongside `inventory` (avoids a second wide pod LIST this
    # tick).  The two calls are not atomic; a pod that binds or ends in the gap
    # is covered by the watch, whose changes since the snapshot survive the
    # rebuild (ControllerState.rebuild_gpu_pods).  Fail-safe: if the node
    # snapshot fails, leave every inventory-derived map intact -- never open
    # admission for a class based on unknown physical state.
    inventory: Optional[dict[str, dict[str, int]]] = None
    node_labels: dict[str, dict[str, str]] = {}
    node_limits: dict[str, dict[str, dict]] = {}
    node_sizes: dict[str, dict[str, Decimal]] = {}
    # Job admission reads the per-node maps too (whether a Job's pods fit at
    # once), on demand or not -- and the per-GPU limits bind every path, so
    # the LIST is taken whatever either flag says.
    if snapshot is not None:
        try:
            inventory = await snapshot_node_gpu_inventory(
                TOLERATION_KEY, labels_out=node_labels, limits_out=node_limits,
                sizes_out=node_sizes,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("%s", kv(
                event="queue.snapshot_failed", target="node_inventory", err=exc,
            ), exc_info=True)
    if inventory is not None:
        # Before the reserved path below, so a pod admitted this tick is held
        # to the limits its class's nodes declare now.
        _refresh_per_gpu_limits(state, node_limits)
    if snapshot is not None:
        # *now* was read before the pod LIST went out, so it bounds the
        # snapshot from below, which is what the rebuild needs.
        _refresh_node_feasibility(
            state, config, snapshot, now, inventory, node_labels, now, node_sizes
        )
        _warn_unbound_leases(state, now)

    to_remove: list[str] = []

    # --- reserved path ---
    for uid, entry in list(state.task_queue.items()):
        # The watch runs during this loop's awaits: skip a pod it has since
        # dequeued (deleted, admitted) or re-queued, rather than re-queue a
        # deleted pod below or tell it anything.
        if state.task_queue.get(uid) is not entry:
            continue

        # --- a reservation that can take the pod now beats the one it waits on ---
        # Routing picks the best match when it sees the pod, but that is only
        # on first sight and each watch resync: a booking made since (say, in
        # answer to ReservationTooSmall) or one a holder has since left would
        # otherwise wait for the next resync to be noticed.  Only a reservation
        # open now with room qualifies, so this never trades a booking the pod
        # is admissible under for another.
        current = entry.reservation
        # A managed Job's pod is pinned to its Job's reservation: never moved.
        if entry.job_uid is None and not (
            slot_start(current) <= now < slot_end(current)
            and state.available(current, exclude_uid=uid) >= entry.gpu_requested
        ):
            better = state.find_admittable_reservation(
                entry.pod_namespace, entry.gpu_class_label, entry.gpu_requested,
                now, timedelta(0), entry.group_label,
            )
            if better is not None and better.id != current.id:
                log.info("%s", kv(
                    event="pod.requeued", ns=entry.pod_namespace, pod=entry.pod_name,
                    reason="open_reservation_with_room",
                    **{"old.rid": current.id, "new.rid": better.id},
                ))
                state.enqueue_pod(
                    uid, entry.pod_name, entry.pod_namespace, entry.gpu_class_label,
                    entry.gpu_requested, entry.group_label, reservation=better,
                )
                entry = state.task_queue[uid]
                # enqueue_pod stamps its own, later, now -- which would put the
                # attempt below off to the next tick.
                entry.next_attempt_at = now

        start = slot_start(entry.reservation)
        end = slot_end(entry.reservation)

        # --- window expired ---
        if now > end:
            log.info("%s", kv(
                event="pod.queue_dropped", ns=entry.pod_namespace,
                pod=entry.pod_name, rid=entry.reservation.id,
                reason="window_expired",
            ))
            to_remove.append(uid)
            continue

        # --- window not yet open, or still in retry cooldown ---
        # (A managed Job's pod is told nothing itself: its Job is.)
        if now < start or now < entry.next_attempt_at:
            if entry.job_uid is None:
                await _tell_queued_status(config, state, uid, entry, now)
            continue

        # --- window is active: attempt to apply the toleration ---
        if await _try_apply_toleration(
            state, uid, entry, config.scheduling_gate_name, config=config
        ):
            to_remove.append(uid)
        elif state.task_queue.get(uid) is entry and entry.job_uid is None:
            await _tell_queued_status(config, state, uid, entry, now)

    # Route removals through the logging helper so admissions produce a
    # "Dequeued" line, not just deletions (CODE-REVIEW D5).
    for uid in to_remove:
        state.dequeue_pod(uid)

    # --- JIT on-demand path: batch-admit all due candidates in one pass
    #     (app-delegated LAS selection when enabled; grant-all fallback
    #     otherwise).  Coalesces with any watch-triggered batch. ---
    await _run_ondemand_admission(state, client, config)

    # Forget what was told to pods nothing is evaluating any more -- in practice
    # a pod deleted while the watch was down, whose DELETED event never came.
    # A pod still pending re-reports every repeat interval, so three of them (or
    # the floor, whichever is longer) cannot catch one by mistake.
    repeat = timedelta(minutes=config.ondemand_denial_event_repeat_minutes)
    state.prune_pending_status(now - max(_PENDING_STATUS_RETENTION, 3 * repeat))

    if config.job_admission_enabled:
        # Fold in what the Job watch may have missed -- above all a deletion.
        await _reconcile_jobs(state, client, config)
        # Forget "not managed" verdicts on owner Jobs that have had time to go.
        for job_uid, seen in list(state.unmanaged_job_uids.items()):
            if now - seen > _UNMANAGED_JOB_RETENTION:
                del state.unmanaged_job_uids[job_uid]
        # The node maps and the no-show set were just refreshed: what a Job
        # admission pass decides may have changed with them.
        state.job_wakeup.set()

    log.debug("%s", kv(
        event="queue.tick", queued=len(state.task_queue),
        candidates=len(state.ondemand_candidates),
    ))


# ---------------------------------------------------------------------------
# Background loop 4: preemption sweep
# ---------------------------------------------------------------------------


def _pod_view(
    p, inventory: Optional[dict[str, dict[str, int]]] = None
) -> PodRuntimeView:
    """Digest a ``k8s_client.ToleratedPodInfo`` into the plain view the pure
    preemption-planning functions in controller.py operate on.

    Pass the node *inventory* the caller's capacity came from whenever that
    capacity feeds free-capacity or victim planning: it is what marks a pod
    bound to a node the snapshot left out (``node_excluded``).  Without it a pod
    on a cordoned or NotReady node is subtracted from capacity that never
    included its node.
    """
    return PodRuntimeView(
        uid=p.uid,
        namespace=p.namespace,
        name=p.name,
        gpu_class=p.gpu_class,
        gpu_count=p.gpu_count,
        reservation_id=p.reservation_id,
        node_resident=(p.phase == "Running" or (p.phase == "Pending" and not p.scheduled_false)),
        terminating=p.deletion_timestamp is not None,
        group_label=p.group_label,
        node_name=p.node_name,
        termination_warning_at=_parse_utc_iso(p.termination_warning_at),
        node_excluded=(
            inventory is not None
            and p.node_name is not None
            and p.node_name not in inventory.get(p.gpu_class, {})
        ),
    )


def _overstay_description(
    state: ControllerState, view: PodRuntimeView, now: datetime
) -> str:
    """Describe *view*'s standing against its runtime guarantee, for an Event.

    Shared by both preemption messages below: every victim — boundary-driven or
    headroom-driven — is by definition past its guarantee, so the *why this pod*
    half of the message is identical and only the *why now* half differs.
    """
    end = state.guarantee_end(view.reservation_id, now=now)
    if end is None:
        return "its runtime guarantee could no longer be resolved (reservation no longer active)"
    overstay = max(0, int((now - end).total_seconds()))
    minutes, secs = divmod(overstay, 60)
    hours, minutes = divmod(minutes, 60)
    human = f"{hours}h{minutes:02d}m{secs:02d}s" if hours else f"{minutes}m{secs:02d}s"
    return f"overstayed its runtime guarantee by {human}"


def _preemption_message(
    state: ControllerState, view: PodRuntimeView, boundary: datetime, now: datetime
) -> str:
    """Build the human-readable ``Preempted`` event message for *view*."""
    return (
        f"Pod preempted to free capacity for reservation(s) starting "
        f"{local_display(boundary)}: "
        f"{_overstay_description(state, view, now)}."
    )


def _headroom_preemption_message(
    state: ControllerState, view: PodRuntimeView, now: datetime, target_percent: int
) -> str:
    """Build the ``Preempted`` event message for a headroom victim.

    Names the standing goal rather than a boundary — there is none.  The pod is
    being reclaimed so an *arriving* on-demand job finds capacity already free,
    which is a different (and less obvious) reason than "your GPUs are booked in
    15 minutes", so the message says so explicitly.
    """
    return (
        f"Pod preempted to maintain {target_percent}% free on-demand capacity "
        f"headroom for gpu class {view.gpu_class}: "
        f"{_overstay_description(state, view, now)}."
    )


async def _preempt_pod(
    state: ControllerState,
    namespace: str,
    name: str,
    uid: str,
    message: str,
    *,
    client: Optional[ReservationClient] = None,
    config: Optional[Config] = None,
    now: Optional[datetime] = None,
) -> None:
    """Delete an overstaying pod to recover capacity.

    Mirrors ``_handle_cancelled_reservations``'s shape exactly: emit the event before
    deleting (best-effort — a failed emit does not block the delete), then
    delete and release occupancy together (best-effort — if the delete fails,
    occupancy is left as-is since the pod may still be there).

    When ``client``/``config`` are passed (and overstay reporting is enabled), an
    overstay record is filed **before** the delete — a preempted pod is by
    definition past its guarantee — so the ``"preempted"`` reason wins the
    app-side dedup over the ``"deleted"`` report the pod's own DELETED watch event
    files moments later.
    """
    pod_obj = None
    try:
        pod_obj = await read_pod(name, namespace)
        await emit_preempted_event(pod_obj, name, namespace, message)
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(
            event="k8s.event_failed", ns=namespace, pod=name,
            reason="Preempted", err=exc,
        ))
    if client is not None and config is not None and pod_obj is not None:
        await _report_overstay_if_any(
            state, client, config, pod_obj, now or datetime.now(timezone.utc), "preempted"
        )
    try:
        await delete_pod(name, namespace)
        state.release_pod(uid)
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(event="pod.delete_failed", ns=namespace, pod=name, err=exc))


def _gang_of(
    state: ControllerState, pods: list[PodRuntimeView], victim: PodRuntimeView
) -> list[PodRuntimeView]:
    """The pods preempting *victim* stops: its whole managed Job's, or itself.

    *victim* is a pod, or a Job's one candidate (``collapse_job_candidates``),
    whose uid is the Job's.
    """
    job_uid = victim.uid if victim.uid in state.jobs else state.pod_jobs.get(victim.uid)
    if state.managed_job(job_uid) is None:
        return [victim]
    return [p for p in pods if state.pod_jobs.get(p.uid) == job_uid] or [victim]


async def _preempt_job(
    state: ControllerState,
    client: ReservationClient,
    config: Config,
    job: ManagedJob,
    gang: list[PodRuntimeView],
    pod_message: str,
    now: datetime,
) -> None:
    """Preempt a managed Job as a whole: suspend it.

    A Job's pods are past their guarantee together (they run under one
    reservation), and pods that run together are useless without each other,
    so the whole Job goes: the Job controller deletes every pod -- stripping
    its tracking finalizer first, so unlike a pod this controller deletes they
    do not count against the Job's ``backoffLimit`` -- and the Job waits to be
    admitted again from scratch.  Each pod's overstay is reported first, as a
    preempted pod's is.
    """
    log.info("%s", kv(
        event="job.preempting", ns=job.namespace, job=job.name,
        clabel=job.gpu_class_label, gpus=sum(p.gpu_count for p in gang),
        job_pods=len(gang), detail=pod_message,
    ))
    if config.overstay_report_enabled:
        for view in gang:
            try:
                pod_obj = await read_pod(view.name, view.namespace)
            except Exception:  # noqa: BLE001
                continue
            await _report_overstay_if_any(state, client, config, pod_obj, now, "preempted")
    await _release_job(
        state, client, config, job, reason="preempted", now=now,
        retry_at=_jittered_retry_at(now),
        message=(
            pod_message.replace("Pod preempted", "Its pods were preempted", 1)
            + " The Job has been suspended -- every pod stopped together, which does "
            "not count against its backoffLimit -- and will be admitted again when "
            "its GPUs can be covered."
        ),
    )


def _termination_warning_message(
    terminate_at: datetime, risk_str: str, boundary: Optional[datetime] = None
) -> str:
    """Build the human-readable ``galends/termination-warning-message`` value.

    Rendered deterministically from the projected instant, risk and cause, so
    it only changes when they do (keeping the no-op-skip comparison stable).

    The cause is *boundary* -- the start of the booking whose demand puts the
    pod at risk -- or ``None`` for a headroom notice, where no booking is
    involved.  Neither is ``terminate_at`` in general: a proactive (phase-A)
    kill lands ``PREEMPTION_LEAD_MINUTES`` before the booking starts, and a
    headroom kill has no booking at all, so the old "a reservation starting
    then" was true only for a pod whose guarantee ends exactly at the boundary.

    The instants read in local time here, while the sibling
    ``galends/termination-warning-at`` annotation keeps the UTC wire format —
    this is prose for a person, that is a value a widget parses.  Taking the
    ``datetime`` rather than the caller's already-rendered UTC string is what
    keeps the two from being confused for one another.
    """
    if boundary is None:
        why = "to keep GPUs free for on-demand jobs"
    else:
        why = (
            f"to free GPUs for a reservation starting at "
            f"{local_display(boundary)}"
        )
    return (
        f"At risk of preemption: this pod is at or nearing the end of its GPU "
        f"runtime guarantee and may be terminated as early as "
        f"{local_display(terminate_at)} {why} (risk {risk_str}). Extend or "
        f"re-book the reservation to retain capacity."
    )


async def _apply_termination_warnings(
    snapshot: "list",
    warn_plan: dict[str, TerminationWarning],
    doomed: set[str],
) -> bool:
    """Reconcile termination-warning annotations against *warn_plan*.

    *snapshot* is the same ``snapshot_tolerated_pods`` list the sweep planned
    from (each entry carries the pod's current warning annotations); *warn_plan*
    is ``ControllerState.plan_termination_warnings`` output keyed by uid.  For
    every snapshot pod not being preempted this tick (``uid not in doomed``):

    - in *warn_plan* and its (at, risk, message) differ from what the pod
      carries → write
      (``annotate_termination_warning``);
    - not in *warn_plan* but currently carrying a warning → clear
      (``clear_termination_warning``) — the pod left the at-risk pool;
    - otherwise → no-op (skip the API round-trip; risk is compared at the
      2-decimal precision it is written with, so an unchanged warning is stable).

    Each pod is independently best-effort: a failure logs a warning and never
    affects preemption.  Mirrors ``_record_guarantee``'s failure handling.

    Returns whether any pod may still carry a warning afterwards -- one it was
    just given, one a failed patch left behind, or one on a pod being deleted
    this tick (whose delete could itself fail).  The sweep keeps running on
    otherwise-quiet ticks until this comes back ``False``
    (``ControllerState.termination_warnings_outstanding``).
    """
    outstanding = bool(warn_plan)
    for p in snapshot:
        if p.uid in doomed:
            if p.termination_warning_at is not None or p.termination_warning_risk is not None:
                outstanding = True
            continue  # being deleted this tick; the delete removes any annotation
        desired = warn_plan.get(p.uid)
        try:
            if desired is not None:
                risk_str = f"{desired.risk:.2f}"
                at_str = utc_iso(desired.terminate_at)
                message = _termination_warning_message(
                    desired.terminate_at, risk_str, desired.boundary
                )
                if (
                    p.termination_warning_at == at_str
                    and p.termination_warning_risk == risk_str
                    and p.termination_warning_message == message
                ):
                    continue  # unchanged — do not re-patch
                await annotate_termination_warning(
                    p.name,
                    p.namespace,
                    desired.terminate_at,
                    risk_str,
                    message,
                )
            elif (
                p.termination_warning_at is not None
                or p.termination_warning_risk is not None
            ):
                await clear_termination_warning(p.name, p.namespace)
        except Exception as exc:  # noqa: BLE001
            outstanding = True  # whatever the pod carried, it may still carry it
            log.warning("%s", kv(
                event="pod.termination_warning_failed", ns=p.namespace, pod=p.name, err=exc,
            ))
    return outstanding


async def _apply_guarantee_status(
    snapshot: "list",
    status_plan: dict[str, GuaranteeStatus],
) -> None:
    """Reconcile the live ``galends/guarantee-status`` annotations against *status_plan*.

    *snapshot* is a ``snapshot_tolerated_pods`` list (each entry carries the
    pod's current status annotations); *status_plan* is
    ``ControllerState.plan_guarantee_status`` output keyed by uid.  For every
    pod present in the plan:

    - ``"guaranteed"`` → write the status and the refreshed ``guaranteed-until``
      when either differs from what the pod carries;
    - ``"overstay"`` → write the status alone (the pod's now-past
      ``guaranteed-until`` is left frozen) when it differs;
    - otherwise → no-op (skip the API round-trip).

    Admission / adoption / merge already stamp ``"guaranteed"`` promptly via
    ``annotate_runtime_guarantee``; this per-tick reconcile is what flips a pod
    to ``"overstay"`` once its guarantee lapses.  There is no clear path: the
    status persists for the pod's admitted life and vanishes with the pod.  Each
    pod is independently best-effort, mirroring ``_apply_termination_warnings``.
    """
    for p in snapshot:
        desired = status_plan.get(p.uid)
        if desired is None:
            continue
        try:
            if desired.guaranteed_until is not None:
                until_str = utc_iso(desired.guaranteed_until)
                if (
                    p.guarantee_status == desired.status
                    and p.guaranteed_until == until_str
                ):
                    continue  # unchanged — do not re-patch
                await annotate_guarantee_status(
                    p.name, p.namespace, desired.status, desired.guaranteed_until
                )
            else:
                if p.guarantee_status == desired.status:
                    continue  # unchanged — do not re-patch
                await annotate_guarantee_status(
                    p.name, p.namespace, desired.status, None
                )
        except Exception as exc:  # noqa: BLE001
            log.warning("%s", kv(
                event="pod.guarantee_status_failed", ns=p.namespace, pod=p.name, err=exc,
            ))


async def _apply_reservation_facts(
    snapshot: "list",
    facts_plan: dict[int, ReservationResponse],
) -> None:
    """Re-stamp reservation-fact annotations on pods whose reservation has changed.

    *snapshot* is a ``snapshot_tolerated_pods`` list (each entry carries the
    fact annotations the pod already has); *facts_plan* is
    ``ControllerState.plan_reservation_facts`` output keyed by reservation id.

    ``_record_guarantee`` already stamps these at admission and on every
    **re-link** — adoption and lease-to-booking merge both move a pod to a
    different reservation and re-stamp as part of that.  What neither covers is
    the same reservation being mutated underneath a pod: an on-demand lease
    whose window is extended in place keeps its id, so nothing re-links and
    nothing re-stamps, and the pod would go on advertising a
    ``galends/reservation-end`` that has since moved.

    Diff-and-skip, and it has to be exact: the desired values are rendered with
    the same ``utc_iso`` / ``str`` the writers use, so an unchanged pod compares
    equal and costs no API call.  A format that drifted between writer and
    comparison here would re-patch every admitted pod on every tick, which is
    the failure mode this shape exists to avoid.

    Best-effort per pod, mirroring ``_apply_guarantee_status``: a failure logs
    and is retried on the next tick.
    """
    for p in snapshot:
        if p.reservation_id is None:
            continue
        res = facts_plan.get(p.reservation_id)
        if res is None:
            continue
        facts = _reservation_facts(res)
        current = (
            p.reservation_kind,
            p.reservation_start,
            p.reservation_end,
            p.reservation_gpu_count,
            p.gpu_class_name,
        )
        desired = (
            facts.kind,
            utc_iso(facts.start_utc),
            utc_iso(facts.end_utc),
            str(facts.gpu_count),
            facts.gpu_class_name,
        )
        if current == desired:
            continue  # unchanged — do not re-patch
        try:
            await annotate_reservation_facts(p.name, p.namespace, facts)
        except Exception as exc:  # noqa: BLE001
            log.warning("%s", kv(
                event="pod.facts_refresh_failed", ns=p.namespace, pod=p.name,
                rid=p.reservation_id, err=exc,
            ))


async def _adopt_pods(
    state: ControllerState,
    config: Config,
    pods: list[PodRuntimeView],
    now: datetime,
    *,
    cause: str = "overstay",
) -> None:
    """Re-link overstay pods to a reservation their user has since booked.

    Caller must hold ``state.reservation_lock`` and pass the ``pods`` list it
    derived from a fresh ``snapshot_tolerated_pods``.  For each rescue planned
    by ``plan_pod_adoptions`` (a pod already past its runtime guarantee whose
    user has since booked a non-abutting or differently-sized follow-on
    window), re-annotate the pod's booking-reference to the new reservation
    (the toleration is already present, so this patch just rewrites the
    annotation) and, **only on patch success**, move its occupancy and update
    the in-memory view so subsequent planning in the same tick sees the new
    binding.  Each pod is independently best-effort: a failure logs a warning
    and never deletes the pod.  *pods* is mutated in place — an adopted entry
    is replaced with a view carrying the new reservation id.

    *cause* is what the pod's owner is told.  ``"overstay"`` (the sweep and
    queue-tick tidy-up) means the pod really had run past its guarantee, and
    emits ``OverstayRelinked``.  ``"replaced"`` is the cancellation path: the
    pod counts as past guarantee there only because its reservation was just
    cancelled mid-window (typically superseded by Extend), so it emits
    ``ReservationRelinked`` rather than calling a running job an overstay.
    """
    state.require_reservation_lock("_adopt_pods")
    if not config.pod_adoption_enabled:
        return
    for view, res_new in state.plan_pod_adoptions(pods, now):
        previous_reservation_id = view.reservation_id
        booking_reference = make_booking_reference(res_new.id)
        try:
            fresh_pod = await read_pod(view.name, view.namespace)
            if is_terminal_phase(fresh_pod):
                continue
            await apply_toleration(
                view.name,
                view.namespace,
                fresh_pod,
                TOLERATION_KEY,
                view.gpu_class,
                booking_reference,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("%s", kv(
                event="pod.relink_failed", ns=view.namespace, pod=view.name,
                rid=res_new.id, err=exc,
            ))
            continue

        # Patch landed: re-home occupancy and refresh the in-memory view so the
        # adopted pod contributes zero demand and is no longer past-guarantee.
        state.relink_occupancy(view.uid, res_new.id, view.gpu_count)
        idx = pods.index(view)
        pods[idx] = replace(view, reservation_id=res_new.id)

        guaranteed_until = state.compute_guaranteed_until(now, res_new)
        log.info("%s", kv(
            event="pod.relinked", ns=view.namespace, pod=view.name,
            rid=res_new.id, until=guaranteed_until, reason="adoption",
        ))
        await _record_guarantee(
            view.name, view.namespace, fresh_pod, guaranteed_until, now, res_new
        )
        event_reason = "OverstayRelinked" if cause == "overstay" else "ReservationRelinked"
        try:
            if cause == "overstay":
                await emit_overstay_relinked_event(
                    fresh_pod, view.name, view.namespace, res_new.id, guaranteed_until
                )
            else:
                await emit_reservation_relinked_event(
                    fresh_pod, view.name, view.namespace, res_new.id, guaranteed_until,
                    previous_reservation_id=previous_reservation_id, cause=cause,
                )
        except Exception as exc:  # noqa: BLE001
            log.warning("%s", kv(
                event="k8s.event_failed", ns=view.namespace, pod=view.name,
                reason=event_reason, err=exc,
            ))


async def _adopt_jobs(
    state: ControllerState,
    config: Config,
    pods: list[PodRuntimeView],
    now: datetime,
    *,
    cause: str = "overstay",
    reservation_ids: Optional[set[int]] = None,
) -> set[str]:
    """Re-link whole managed Jobs onto a booking their owner holds open now.

    ``_adopt_pods`` for a Job (``plan_job_adoptions``): the Job's own record is
    moved first (its booking reference, an annotation-only patch), so pods it
    creates from now on are pinned to the new booking, then each of its pods is
    re-linked as an adopted pod is -- annotation, occupancy, guarantee, Event.
    This is what carries a Job forward when its owner extends the booking it
    runs under (``cause="replaced"``, the cancellation path), and what rescues
    one past its guarantee whose owner has booked again (``"overstay"``).
    Caller holds ``reservation_lock``; *pods* is updated in place.  Returns the
    uids of the pods re-linked.
    """
    state.require_reservation_lock("_adopt_jobs")
    relinked: set[str] = set()
    if not config.pod_adoption_enabled or not state.jobs:
        return relinked
    for job, res_new, gang in state.plan_job_adoptions(
        pods, now, reservation_ids=reservation_ids,
    ):
        previous_reservation_id = job.admitted_reservation_id
        try:
            moved = await _patch_job(
                state, config, job,
                {BOOKING_REFERENCE_ANNOTATION: make_booking_reference(res_new.id)},
                still_valid=lambda j: j.admitted_reservation_id == previous_reservation_id,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("%s", kv(
                event="job.relink_failed", ns=job.namespace, job=job.name,
                rid=res_new.id, err=exc,
            ))
            continue
        if moved is None:
            continue
        guaranteed_until = state.compute_guaranteed_until(now, res_new)
        log.info("%s", kv(
            event="job.relinked", ns=job.namespace, job=job.name, rid=res_new.id,
            until=guaranteed_until, reason=cause, job_pods=len(gang),
            **{"old.rid": previous_reservation_id},
        ))
        for view in gang:
            try:
                fresh_pod = await read_pod(view.name, view.namespace)
                if is_terminal_phase(fresh_pod):
                    continue
                await apply_toleration(
                    view.name, view.namespace, fresh_pod, TOLERATION_KEY,
                    view.gpu_class, make_booking_reference(res_new.id),
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("%s", kv(
                    event="pod.relink_failed", ns=view.namespace, pod=view.name,
                    rid=res_new.id, err=exc,
                ))
                continue
            state.relink_occupancy(view.uid, res_new.id, view.gpu_count)
            idx = pods.index(view)
            pods[idx] = replace(view, reservation_id=res_new.id)
            relinked.add(view.uid)
            await _record_guarantee(
                view.name, view.namespace, fresh_pod, guaranteed_until, now, res_new
            )
            try:
                if cause == "overstay":
                    await emit_overstay_relinked_event(
                        fresh_pod, view.name, view.namespace, res_new.id, guaranteed_until
                    )
                else:
                    await emit_reservation_relinked_event(
                        fresh_pod, view.name, view.namespace, res_new.id,
                        guaranteed_until,
                        previous_reservation_id=previous_reservation_id, cause=cause,
                    )
            except Exception as exc:  # noqa: BLE001
                log.warning("%s", kv(
                    event="k8s.event_failed", ns=view.namespace, pod=view.name,
                    reason="ReservationRelinked", err=exc,
                ))
    return relinked


async def _merge_ondemand_into_bookings(
    state: ControllerState,
    client: ReservationClient,
    config: Config,
    pods: list[PodRuntimeView],
    now: datetime,
) -> None:
    """Merge a JIT on-demand lease's pod into a now-open matching booking.

    Caller must hold ``state.reservation_lock`` and pass the ``pods`` list it
    derived from a fresh ``snapshot_tolerated_pods``.  For each merge planned by
    ``plan_ondemand_merges`` (a pod running under a ``kind="on_demand"`` lease
    whose user now holds an open matching booking), re-link the pod's
    booking-reference to the booking — the same annotation-only patch
    ``_adopt_pods`` performs — and, **only on patch success**, retire the lease:
    cancel it penalty-exempt (``reason="superseded"``, so the app charges only
    already-consumed time, never a penalty on the unused tail — the pod's future
    time is re-covered by the booking) and drop it from ``state.reservations``.

    Ordering is deliberate: the pod is re-linked to the booking **first** (so it
    is never left stranded without a reservation), then the lease is cancelled.
    If the cancel does not land, the lease id is parked in
    ``state.pending_ondemand_merge_cancels`` for the queue processor to retry —
    the pod is already safely on its booking, and the lease's short natural
    expiry is the backstop.  Each pod is independently best-effort: a patch
    failure logs a warning and never deletes the pod.  *pods* is mutated in place
    so subsequent adoption planning in the same tick sees the new binding.
    """
    state.require_reservation_lock("_merge_ondemand_into_bookings")
    if not config.ondemand_merge_enabled:
        return
    for view, res_new in state.plan_ondemand_merges(pods, now):
        lease_id = view.reservation_id
        booking_reference = make_booking_reference(res_new.id)
        try:
            fresh_pod = await read_pod(view.name, view.namespace)
            if is_terminal_phase(fresh_pod):
                continue
            await apply_toleration(
                view.name,
                view.namespace,
                fresh_pod,
                TOLERATION_KEY,
                view.gpu_class,
                booking_reference,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("%s", kv(
                event="pod.merge_failed", ns=view.namespace, pod=view.name,
                rid=res_new.id, err=exc,
            ))
            continue

        # Patch landed: re-home occupancy and refresh the in-memory view so the
        # merged pod contributes zero demand and is guaranteed by the booking.
        state.relink_occupancy(view.uid, res_new.id, view.gpu_count)
        idx = pods.index(view)
        pods[idx] = replace(view, reservation_id=res_new.id)

        guaranteed_until = state.compute_guaranteed_until(now, res_new)
        log.info("%s", kv(
            event="pod.relinked", ns=view.namespace, pod=view.name,
            rid=res_new.id, until=guaranteed_until, reason="ondemand_merge",
            **{"old.rid": lease_id},
        ))
        await _record_guarantee(
            view.name, view.namespace, fresh_pod, guaranteed_until, now, res_new
        )
        try:
            # Not OverstayRelinked: a merge does not wait for the lease guarantee
            # to lapse, so the pod was never overstaying.
            await emit_reservation_relinked_event(
                fresh_pod, view.name, view.namespace, res_new.id, guaranteed_until,
                previous_reservation_id=lease_id, cause="merge",
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("%s", kv(
                event="k8s.event_failed", ns=view.namespace, pod=view.name,
                reason="ReservationRelinked", err=exc,
            ))

        # Retire the now-superfluous lease (penalty-exempt: its future time is
        # re-covered by the booking).  Best-effort; parks for retry on failure.
        if lease_id is not None:
            await _cancel_merged_lease(state, client, lease_id)


async def _cancel_merged_lease(
    state: ControllerState, client: ReservationClient, lease_id: int
) -> None:
    """Cancel a lease whose pod merged into a booking; park for retry on failure.

    Caller holds ``state.reservation_lock``.  Cancels the lease penalty-exempt
    (``reason="superseded"``) and, on success, drops it from
    ``state.reservations`` so it stops holding capacity; on failure the id is
    added to ``state.pending_ondemand_merge_cancels`` for
    ``_drain_pending_merge_cancels`` to retry.  A row that is already gone or no
    longer an active lease is simply discarded from the retry set.  Idempotent
    and best-effort, mirroring ``_teardown_ondemand_lease``.
    """
    state.require_reservation_lock("_cancel_merged_lease")
    res = next((r for r in state.reservations if r.id == lease_id), None)
    if res is None or res.status != "active" or res.kind != "on_demand":
        state.pending_ondemand_merge_cancels.discard(lease_id)
        return
    if await client.cancel_reservation(lease_id, "superseded"):
        state.reservations = [r for r in state.reservations if r.id != lease_id]
        state.pending_ondemand_merge_cancels.discard(lease_id)
    else:
        state.pending_ondemand_merge_cancels.add(lease_id)


async def _drain_pending_merge_cancels(
    state: ControllerState, client: ReservationClient
) -> None:
    """Retry penalty-exempt cancels for merged leases that did not land earlier.

    A merge re-links the pod to its booking immediately, but the lease cancel is
    best-effort; a failed cancel parks the lease id in
    ``state.pending_ondemand_merge_cancels``.  This drains that set (mirroring
    ``_cancel_pending_noshows``) so a merged lease never lingers holding capacity
    / accruing SU.  Held under the reservation lock so a concurrent fetch/push
    cannot swap the reservation set across the cancel awaits.
    """
    if not state.pending_ondemand_merge_cancels:
        return
    async with state.reservation_lock:
        for lease_id in sorted(state.pending_ondemand_merge_cancels):
            await _cancel_merged_lease(state, client, lease_id)


def _build_selection_request(need: BoundaryPreemptionNeed) -> PreemptionSelectionRequest:
    """Flatten a boundary's per-class candidate pool into an app request body."""
    candidates = [
        PreemptionCandidate(
            pod_uid=p.uid,
            namespace=p.namespace,
            pod_name=p.name,
            gpu_class=gpu_class,
            gpu_count=p.gpu_count,
            reservation_id=p.reservation_id,
        )
        for gpu_class, cands in need.candidates_by_class.items()
        for p in cands
    ]
    return PreemptionSelectionRequest(
        needed_by_class=dict(need.kills_needed_by_class),
        candidates=candidates,
    )


def _map_selected_victims(
    need: BoundaryPreemptionNeed, uids: list[str]
) -> dict[str, list[PodRuntimeView]]:
    """Resolve the app's chosen ``pod_uid``s back to candidate views, by class.

    Only pods the controller actually *offered* can be selected: an unknown or
    duplicate uid is dropped (the app can choose among the candidates but can
    never introduce a new victim), so a buggy or malicious response can never
    make the controller kill a pod it did not independently deem preemptable.
    """
    by_uid = {
        p.uid: (gpu_class, p)
        for gpu_class, cands in need.candidates_by_class.items()
        for p in cands
    }
    selected: dict[str, list[PodRuntimeView]] = {}
    seen: set[str] = set()
    for uid in uids:
        entry = by_uid.get(uid)
        if entry is None:
            log.warning("%s", kv(
                event="preempt.unknown_victim", poduid=uid,
            ))
            continue
        if uid in seen:
            continue
        seen.add(uid)
        gpu_class, view = entry
        selected.setdefault(gpu_class, []).append(view)
    return selected


async def _select_victims(
    config: Config,
    client: Optional[ReservationClient],
    need: BoundaryPreemptionNeed,
) -> dict[str, list[PodRuntimeView]]:
    """Choose victims for one reclaim need, delegating to the app when possible.

    Serves both reclaim passes — a boundary's demand and the anticipatory
    headroom goal — because ``BoundaryPreemptionNeed`` is all either produces and
    ``PreemptionSelectionRequest`` carries no boundary, so the app sees the same
    "here is a pool and a number" question either way.

    When delegation is enabled and a client is available, the eligible pool is
    sent to the app (``POST /api/reservations/preemption-victims``) so it can
    prioritise; the returned uids are mapped back to candidate views.  A
    ``None`` return (endpoint absent / network / parse failure) falls back to
    local uniform-random selection so preemption still works when the app is
    unreachable — an empty list, by contrast, is a deliberate app decision and
    is respected as-is.
    """
    if config.preemption_delegate_selection and client is not None:
        uids = await client.select_preemption_victims(_build_selection_request(need))
        if uids is not None:
            return _map_selected_victims(need, uids)
        log.warning("%s", kv(event="preempt.selection_unavailable", fallback="local_random"))
    return select_victims_locally(need)


async def _run_preemption_sweep(
    state: ControllerState,
    config: Config,
    client: Optional[ReservationClient] = None,
    now: Optional[datetime] = None,
) -> None:
    """One preemption-sweep evaluation: clear boundary demand, then hold headroom.

    Two reclaim passes share this sweep's snapshots and lock.  The **boundary**
    pass (below) frees capacity a booking needs at an imminent ``slot_start``.
    The **headroom** pass then holds ``HEADROOM_TARGET_PERCENT`` of each class
    free for on-demand jobs that have not arrived yet — anticipatory rather than
    demand-driven, throttled to ``HEADROOM_CHECK_INTERVAL``, and gated on a
    notice period so a doomed job is warned before it is killed.

    For each slot boundary within ``PREEMPTION_LEAD_MINUTES`` of *now* whose
    phase ("A" = lead-time, "B" = at-boundary) has not already been evaluated,
    plan the kills needed to cover its demand and execute them.  The two
    snapshots (pods, node capacity) are taken outside the lock; either
    failing skips the whole sweep with a WARNING — the controller never kills
    a pod based on unknown physical state.  Planning and the resulting
    deletions run under ``reservation_lock`` (mirrors the
    cancellation/owner-change eviction paths); boundaries are
    processed in ascending order with a running ``doomed`` set so one sweep
    never double-selects a pod's GPUs across two boundaries.
    """
    now = now or datetime.now(timezone.utc)
    lead = timedelta(minutes=config.preemption_lead_minutes)
    state.prune_preemption_marks(now, lead)
    boundaries = state.upcoming_boundaries(now, lead)
    # Warnings look further ahead than the kill window (see the warn block under
    # the lock): a phase-A victim's boundary can sit beyond the kill window yet
    # still warrant advance notice, so the sweep must run — and take its
    # snapshots — even when there are no kill-window boundaries.  forecast_boundaries
    # is forward-only (never widens the already-open side) and drops no-shows;
    # unioning with the kill window floors the horizon there.
    warn_boundaries: list[datetime] = []
    if config.termination_warning_enabled:
        warning_lead = timedelta(minutes=config.termination_warning_lead_minutes)
        warn_boundaries = sorted(
            set(boundaries) | set(state.forecast_boundaries(now, now + warning_lead))
        )
    # Anticipatory headroom rides this sweep rather than a loop of its own: one
    # pair of cluster snapshots, and — decisively — one writer for the
    # termination-warning annotations, which a second loop would race.  It is
    # throttled to its own (much slower) interval so an otherwise-idle cluster is
    # not LISTed on the sweep's 60 s cadence just to re-check headroom.
    headroom_on = config.headroom_target_percent > 0
    headroom_due = headroom_on and (
        state.headroom_last_eval is None
        or now - state.headroom_last_eval
        >= timedelta(seconds=config.headroom_check_interval)
    )
    # A tick with nothing to kill, warn about or re-check skips its snapshots --
    # unless a warning may still be standing on some pod, in which case it runs
    # so the reconcile below can clear it.  Without that, a warning whose
    # booking was cancelled, or whose boundary passed without killing the pod,
    # outlived its cause until another boundary happened to come into range.
    warnings_to_reconcile = (
        config.termination_warning_enabled and state.termination_warnings_outstanding
    )
    if (
        not boundaries and not warn_boundaries and not headroom_due
        and not warnings_to_reconcile
    ):
        return

    try:
        snapshot = await snapshot_tolerated_pods(
            TOLERATION_KEY, config.required_group_label, config.default_usage_group
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(event="preempt.snapshot_failed", target="pods", err=exc), exc_info=True)
        return
    try:
        inventory = await snapshot_node_gpu_inventory(TOLERATION_KEY)
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(
            event="preempt.snapshot_failed", target="node_capacity", err=exc,
        ), exc_info=True)
        return
    # Per node rather than per class, so the views can be marked against the
    # same node set the capacity counts: a pod on a cordoned or NotReady node
    # must neither be subtracted from capacity that excludes its node nor be
    # offered as a victim whose death frees nothing placeable.
    capacity = gpu_capacity_by_class(inventory)

    async with state.reservation_lock:
        pods = [_pod_view(p, inventory) for p in snapshot]
        # Merge a JIT lease's pod into a now-open matching booking, then rescue
        # overstay pods whose user has re-booked capacity — both before planning
        # any kills.  A merged/adopted pod's occupancy re-homes to its booking
        # (zeroing that boundary's demand) and its refreshed view is no longer
        # past-guarantee, so it can never be selected as a victim.
        await _merge_ondemand_into_bookings(state, client, config, pods, now)
        await _adopt_pods(state, config, pods, now)
        await _adopt_jobs(state, config, pods, now)
        doomed: set[str] = set()
        to_kill: list[tuple[PodRuntimeView, str]] = []
        for boundary in boundaries:
            phase = "B" if boundary <= now else "A"
            fired = state.preemption_fired.setdefault(boundary, set())
            if phase in fired:
                continue
            fired.add(phase)
            available_pods = [p for p in pods if p.uid not in doomed]
            need = state.plan_boundary_candidates(boundary, capacity, available_pods, now)
            # A managed Job is offered as one candidate holding all its pods'
            # GPUs: stopping it stops them all, and selection must weigh that.
            need = state.collapse_job_candidates(need)
            # Delegate the *choice* of victims to the app (it can prioritise);
            # the controller still owns which pods are eligible at all.  Skip the
            # round-trip entirely when nothing needs reclaiming here.
            if need.kills_needed_by_class:
                selected = await _select_victims(config, client, need)
            else:
                selected = {}
            plan = build_preemption_plan(need, selected)
            # demand/free/kills are per-class maps, so they are fanned out to one
            # line per class rather than emitted as dicts inside single fields —
            # each class's shortfall is then independently greppable and alertable.
            kills_by_class: dict[str, int] = {}
            for victim in plan.victims:
                kills_by_class[victim.gpu_class] = kills_by_class.get(victim.gpu_class, 0) + 1
            for gpu_class, demand in sorted(plan.demand_by_class.items()):
                log.info("%s", kv(
                    event="preempt.boundary", boundary=boundary, sweep=phase,
                    clabel=gpu_class, demand=demand,
                    free=plan.free_by_class.get(gpu_class, 0),
                    kills=kills_by_class.get(gpu_class, 0),
                ))
            for gpu_class, shortfall in sorted(plan.unmet_by_class.items()):
                log.warning("%s", kv(
                    event="preempt.unmet", boundary=boundary, sweep=phase,
                    clabel=gpu_class, short=shortfall,
                ))
            for victim in plan.victims:
                # A managed Job's victim takes its whole Job with it: every pod
                # of the Job is freed, so none is counted again below.
                doomed.update(v.uid for v in _gang_of(state, pods, victim))
                to_kill.append((victim, _preemption_message(state, victim, boundary, now)))

        # Anticipatory headroom: reclaim from overstayers to hold a fixed
        # fraction of each class free for on-demand jobs that have not arrived
        # yet.  Runs after the boundary loop and is handed the post-kill pod set,
        # so GPUs already freed above count towards the headroom goal and one
        # pod is never selected twice — the same running-``doomed`` discipline
        # the boundary loop uses across boundaries.  No preemption_fired mark:
        # headroom is a standing goal, not a one-shot per boundary/phase.
        if headroom_due:
            state.headroom_last_eval = now
            available_pods = [p for p in pods if p.uid not in doomed]
            need = state.plan_headroom_candidates(
                capacity, available_pods, now, config.headroom_target_percent,
                require_elapsed_notice=config.termination_warning_enabled,
            )
            need = state.collapse_job_candidates(need)
            if need.kills_needed_by_class:
                selected = await _select_victims(config, client, need)
            else:
                selected = {}
            plan = build_preemption_plan(need, selected)
            kills_by_class: dict[str, int] = {}
            for victim in plan.victims:
                kills_by_class[victim.gpu_class] = kills_by_class.get(victim.gpu_class, 0) + 1
            for gpu_class, target in sorted(plan.demand_by_class.items()):
                log.info("%s", kv(
                    event="preempt.headroom", clabel=gpu_class, demand=target,
                    free=plan.free_by_class.get(gpu_class, 0),
                    kills=kills_by_class.get(gpu_class, 0),
                ))
            for gpu_class, shortfall in sorted(plan.unmet_by_class.items()):
                log.warning("%s", kv(
                    event="preempt.headroom_unmet", clabel=gpu_class, short=shortfall,
                ))
            for victim in plan.victims:
                doomed.update(v.uid for v in _gang_of(state, pods, victim))
                to_kill.append((victim, _headroom_preemption_message(
                    state, victim, now, config.headroom_target_percent,
                )))

        # After all kills are chosen, flag the post-kill survivors that are still
        # at risk of preemption at an in-scope boundary (see
        # plan_termination_warnings).  Computed under the lock because it reads
        # reservation state; the annotation I/O runs after the lock is released.
        warn_plan: dict[str, TerminationWarning] = {}
        if config.termination_warning_enabled:
            pods_after = [p for p in pods if p.uid not in doomed]
            warn_plan = state.plan_termination_warnings(
                warn_boundaries, capacity, pods_after, now, lead
            )
            # Headroom warnings are recomputed on *every* sweep, not only when
            # the throttled kill evaluation above ran.  They are pure arithmetic
            # over snapshots already in hand, so they are free — and omitting
            # them on a boundary-only tick would leave a headroom-warned pod out
            # of warn_plan, whereupon _apply_termination_warnings clears its
            # annotation and the notice can never ripen into a kill.
            if headroom_on:
                for uid, warning in state.plan_headroom_warnings(
                    capacity, pods_after, now, config.headroom_target_percent,
                    timedelta(minutes=config.headroom_notice_minutes),
                ).items():
                    existing = warn_plan.get(uid)
                    # Keep whichever deadline is sooner: the pod should be told
                    # the earliest instant it could die, from any cause.
                    if existing is None or warning.terminate_at < existing.terminate_at:
                        warn_plan[uid] = warning

        preempted_jobs: set[str] = set()
        for victim, message in to_kill:
            # A Job's candidate carries the Job's uid; a pod of one, its own.
            job = state.managed_job(victim.uid) or state.job_of_pod(victim.uid)
            if job is not None:
                # Killing one of a Job's pods would leave the rest holding
                # their GPUs, hung on a missing peer, and cost the Job a
                # backoffLimit retry: the whole Job is suspended instead.
                if job.uid not in preempted_jobs:
                    preempted_jobs.add(job.uid)
                    await _preempt_job(
                        state, client, config, job, _gang_of(state, pods, victim),
                        message, now,
                    )
                continue
            log.info("%s", kv(
                event="pod.preempting", ns=victim.namespace, pod=victim.name,
                clabel=victim.gpu_class, gpus=victim.gpu_count, detail=message,
            ))
            await _preempt_pod(
                state, victim.namespace, victim.name, victim.uid, message,
                client=client, config=config, now=now,
            )

    # Reconcile warning annotations outside the lock — it is best-effort pod
    # patching that mutates no controller state.  Pods preempted this tick
    # (``doomed``) are skipped; the delete removes any annotation they carried.
    if config.termination_warning_enabled:
        state.termination_warnings_outstanding = await _apply_termination_warnings(
            snapshot, warn_plan, doomed
        )


async def preemption_loop(
    state: ControllerState, client: ReservationClient, config: Config
) -> None:
    """Every ``config.preemption_check_interval`` s, run a preemption sweep.

    Passes the reservation *client* through so the sweep can delegate victim
    selection to the app (``PREEMPTION_DELEGATE_SELECTION``); the sweep falls
    back to local random selection if that call fails.
    """
    while True:
        await asyncio.sleep(config.preemption_check_interval)
        with trace.scope("sweep"):
            try:
                await _run_preemption_sweep(state, config, client)
            except Exception as exc:  # noqa: BLE001
                log.error("%s", kv(event="preempt.sweep_failed", err=exc), exc_info=True)


# ---------------------------------------------------------------------------
# Background loop 5: capacity audit
# ---------------------------------------------------------------------------


async def _run_capacity_audit(
    state: ControllerState,
    config: Config,
) -> None:
    """One capacity audit: compare app-side vs physical per-class GPU capacity.

    The app-side counts come from ``state.gpu_class_capacity`` (the reservation
    app's ``effective_gpus_today`` per class — its ``total_gpus`` after any date-
    span capacity override covering today, refreshed each reservation fetch; see
    ``GpuClassDetail.audit_gpus``).  Physical capacity is snapshotted live from
    Kubernetes node taints.  Any difference is logged at WARNING; any class the
    app believes is larger than it physically is (``app_side > physical``) is
    added to ``state.overcommitted_gpu_classes``, where guard 4 holds new
    on-demand admissions for that class only -- those that do not fit in its
    physical GPUs (``ONDEMAND_OVERCOMMIT_FIT``), or all of them with that off.
    The pause set itself is also recomputed
    every queue-processor tick (``_refresh_overcommit_pause``); this audit is
    what reports the mismatches.

    Fail-safe: if the node snapshot fails, the audit is skipped and the current
    pause set is left unchanged — a transient LIST failure must never silently
    lift a pause (the same "never act on unknown physical state" rule the
    preemption sweep follows).
    """
    try:
        physical = await snapshot_node_gpu_capacity(TOLERATION_KEY)
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(
            event="capacity_audit.snapshot_failed", target="node_capacity", err=exc,
        ), exc_info=True)
        return

    for diff in _refresh_overcommit_pause(state, physical):
        log.warning("%s", kv(
            event="capacity_audit.mismatch", clabel=diff.label,
            app_gpus=diff.app_side, phys_gpus=diff.physical,
            overcommitted=diff.overcommitted,
        ))


def _refresh_overcommit_pause(
    state: ControllerState, physical: dict[str, int]
) -> list[CapacityDiff]:
    """Recompute the guard-4 pause set from a fresh *physical* snapshot.

    Shared by the hourly capacity audit and every queue-processor tick (which
    already takes a node inventory for guards 1b and 5), so a pause is set or
    lifted within one ``QUEUE_PROCESSOR_INTERVAL`` of the counts changing rather
    than up to a full ``CAPACITY_CHECK_INTERVAL`` later.  Logs only the pause
    set's transitions; the per-class ``capacity_audit.mismatch`` WARNING stays
    the audit's, on its hourly cadence, via the returned diffs.  Callers must
    pass a snapshot that succeeded — a failed one never reaches here, so the
    pause set is left as it was (fail-safe).
    """
    diffs, overcommitted = reconcile_capacity(dict(state.gpu_class_capacity), physical)
    previous = state.overcommitted_gpu_classes
    newly_paused = overcommitted - previous
    resumed = previous - overcommitted
    if newly_paused:
        log.info("%s", kv(
            event="capacity_audit.paused", clabels=sorted(newly_paused),
        ))
    if resumed:
        log.info("%s", kv(
            event="capacity_audit.resumed", clabels=sorted(resumed),
        ))
    state.overcommitted_gpu_classes = overcommitted
    state.physical_gpu_capacity = dict(physical)
    return diffs


async def capacity_audit_loop(
    state: ControllerState, config: Config
) -> None:
    """Every ``config.capacity_check_interval`` s (default hourly), audit
    app-side vs physical GPU capacity and update the on-demand pause set."""
    while True:
        await asyncio.sleep(config.capacity_check_interval)
        with trace.scope("audit"):
            try:
                await _run_capacity_audit(state, config)
            except Exception as exc:  # noqa: BLE001
                log.error("%s", kv(event="capacity_audit.failed", err=exc), exc_info=True)


# ---------------------------------------------------------------------------
# Background loop 6: on-demand gate warning
# ---------------------------------------------------------------------------

# Fixed rather than configurable: the point is a line that keeps showing up in
# whatever log view an operator has open until the cause is fixed, and a knob to
# quieten it would be the wrong fix for that.
ONDEMAND_GATE_WARNING_INTERVAL_S = 60


def _ondemand_gate_detail(gate: OnDemandGate, config: Config) -> str:
    """Plain-English account of *gate*: what is paused, why, what to check,
    and what lifts it — written for an operator who has never seen this
    service.  Rendered into the ``detail=`` field of ``ondemand.gated``."""
    c = gate.label
    paused = (
        f"On-demand GPU jobs for GPU class '{c}' are paused: the controller is "
        f"not granting new on-demand reservations for pods labelled gpu-class={c}, "
        f"so those pods stay Pending."
    )
    if gate.guard == 4:
        app = "an unknown number of" if gate.app_gpus is None else str(gate.app_gpus)
        phys = "fewer" if gate.phys_gpus is None else f"only {gate.phys_gpus}"
        best_effort = (
            " Best-effort pods (galends/runtime-guarantee: none) are not affected."
            if config.best_effort_enabled else ""
        )
        fit = gate.reason == "overcommit_no_fit"
        head = (
            f"On-demand GPU jobs for GPU class '{c}' are limited: the controller "
            f"grants a new on-demand reservation for a pod labelled gpu-class={c} "
            f"only if it fits in the GPUs physically present for its whole "
            f"duration, alongside every reservation already booked in that time, "
            f"and {gate.waiting} pending pod(s) do not (ONDEMAND_OVERCOMMIT_FIT)."
            if fit else paused
        )
        why = (
            "Leases are therefore checked against the physical count rather than "
            "the app's, since leases sold against GPUs that do not exist could "
            "never run."
            if fit else
            "Leases sold against GPUs that do not exist could never run."
        )
        clears = (
            "Clears automatically within one queue tick (every "
            f"{config.queue_processor_interval}s, QUEUE_PROCESSOR_INTERVAL) once the "
            "counts agree"
            + (", and for each pod as soon as its lease fits." if fit else ".")
        )
        return (
            f"{head} Cause: capacity mismatch. The reservation app believes this "
            f"class has {app} GPUs today, but schedulable Kubernetes nodes tainted "
            f"{TOLERATION_KEY}={c} provide {phys} (allocatable nvidia.com/gpu, or "
            f"the node's galends/force-node-capacity annotation). {why} To fix: "
            f"check for cordoned, NotReady or missing GPU nodes and a failing "
            f"NVIDIA device plugin (kubectl get nodes; kubectl describe node "
            f"<node>), or, if the hardware is really gone, lower the class's GPU "
            f"count or add a capacity override for today in the reservation "
            f"app.{best_effort} {clears}"
        )
    if gate.guard == 3:
        return (
            f"{paused} Cause: safety interlock. {len(gate.stuck_pods)} pod(s) already "
            f"admitted under a reservation for this class are stuck Pending — the "
            f"scheduler cannot place them even with the reservation toleration — so "
            f"the controller assumes the class is out of room and will not hand out "
            f"more. To fix: run kubectl describe pod on the pods listed in pods= and "
            f"read their scheduling events; common causes are GPUs taken by pods this "
            f"controller does not manage, a down or cordoned GPU node, insufficient "
            f"CPU/memory on the GPU nodes, or a volume that cannot attach. Clears "
            f"automatically within one queue tick (every "
            f"{config.queue_processor_interval}s, QUEUE_PROCESSOR_INTERVAL) after "
            f"those pods schedule or are deleted."
        )
    # guard 1b
    return (
        f"{paused} Cause: no schedulable node carries the taint {TOLERATION_KEY}={c}, "
        f"so a lease would be charged for a job with nowhere to run. To fix: check "
        f"whether this class's GPU nodes are cordoned, draining or NotReady (kubectl "
        f"get nodes; kubectl describe node <node>) and uncordon or repair them. "
        f"Clears automatically within one queue tick (every "
        f"{config.queue_processor_interval}s, QUEUE_PROCESSOR_INTERVAL) once a node "
        f"is back."
    )


def _warn_ondemand_gates(state: ControllerState, config: Config) -> None:
    """Emit one ``ondemand.gated`` WARNING per class gate in force."""
    now = datetime.now(timezone.utc)
    for gate in state.plan_ondemand_gates(
        now, overcommit_fit=config.ondemand_overcommit_fit
    ):
        log.warning("%s", kv(
            event="ondemand.gated", clabel=gate.label, guard=gate.guard,
            reason=gate.reason, dur_s=int((now - gate.since).total_seconds()),
            candidates=gate.waiting, app_gpus=gate.app_gpus,
            phys_gpus=gate.phys_gpus, pods=list(gate.stuck_pods) or None,
            detail=_ondemand_gate_detail(gate, config),
        ))


async def ondemand_gate_warning_loop(
    state: ControllerState, config: Config
) -> None:
    """Every ``ONDEMAND_GATE_WARNING_INTERVAL_S`` s, restate at WARNING every
    gate pausing or limiting JIT on-demand admission for a class (guards 1b, 3,
    4 -- the last only while it holds a pod, under ``ONDEMAND_OVERCOMMIT_FIT``).

    The transition lines (``capacity_audit.paused``, ``interlock.activated``)
    fire once and are easy to scroll past, and the per-candidate
    ``ondemand.candidate_held`` lines are per pod, partly DEBUG, and silent
    when nobody is waiting.  This repeats for as long as the gate stands —
    for a class-wide pause, whether or not a pod is currently held by it — and
    says what to do.
    Reads in-memory state only; no API calls.
    """
    while True:
        await asyncio.sleep(ONDEMAND_GATE_WARNING_INTERVAL_S)
        with trace.scope("gate"):
            try:
                _warn_ondemand_gates(state, config)
            except Exception as exc:  # noqa: BLE001
                log.error("%s", kv(event="ondemand.gate_warning_failed", err=exc), exc_info=True)


# ---------------------------------------------------------------------------
# Background loop 7: singleton lease renewal
# ---------------------------------------------------------------------------


async def lease_guard_loop(config: Config, *, held: bool) -> None:
    """Hold the singleton Lease for this instance's lifetime.

    Not leader election: there is no waiting to take over.  The one job is to
    notice that a *second* controller is running and get this one out of the
    way, since two instances would issue duplicate toleration patches.

    - Renewal lost to another live holder → CRITICAL and terminate.
    - Renewal failed (API error) → keep running and retry.  A blip is not
      evidence of a duplicate, and a controller that stops admitting pods
      because coordination.k8s.io was briefly unreachable is a worse outcome
      than a small risk of overlap (the same fail-open reasoning as startup).
    - Not held at startup because acquisition *errored* → keep retrying; an
      affirmative ``held_by_other`` at any point is the duplicate signal.
    """
    namespace = _lease_namespace(config)
    holder = _lease_holder(config)
    fails = 0
    while True:
        await asyncio.sleep(LEASE_RENEW_INTERVAL_SECONDS)
        if held:
            outcome = await renew_singleton_lease(
                namespace, holder, LEASE_DURATION_SECONDS
            )
        else:
            outcome = await acquire_singleton_lease(
                namespace, holder, LEASE_DURATION_SECONDS
            )

        if outcome.status == "lost" or outcome.status == "held_by_other":
            log.critical("%s", kv(
                event="singleton.lost", name=LEASE_NAME, ns=namespace,
                holder=outcome.holder, age_s=outcome.age_s,
            ))
            _terminate_process()
            return
        if outcome.status == "error":
            fails += 1
            if fails == 1 or fails % 30 == 0:  # ~every 10 min at 20 s ticks
                log.warning("%s", kv(
                    event="singleton.renew_failed", fails=fails, err=outcome.err,
                ))
            continue
        if not held:
            log.info("%s", kv(
                event="singleton.acquired", name=LEASE_NAME, ns=namespace,
                holder=holder, mode=outcome.mode, age_s=outcome.age_s,
            ))
            held = True
        else:
            log.debug("%s", kv(event="singleton.renewed", name=LEASE_NAME))
        fails = 0


async def _claim_singleton_lease(config: Config) -> bool:
    """Claim the Lease at startup; raise if another instance holds it.

    Returns whether the lease is held (False = acquisition errored and we are
    running unguarded, fail-open).  Raising on ``held_by_other`` aborts the
    FastAPI lifespan, which exits the process non-zero so the kubelet's
    crash-backoff paces retries until the other instance's lease expires.
    """
    namespace = _lease_namespace(config)
    holder = _lease_holder(config)
    outcome = await acquire_singleton_lease(namespace, holder, LEASE_DURATION_SECONDS)
    if outcome.status == "held_by_other":
        log.critical("%s", kv(
            event="singleton.held_by_other", name=LEASE_NAME, ns=namespace,
            holder=outcome.holder, age_s=outcome.age_s,
        ))
        raise RuntimeError(
            f"another controller instance holds the {LEASE_NAME} lease "
            f"in namespace {namespace}"
        )
    if outcome.status == "error":
        # Fail open: an image-only upgrade whose ClusterRole lacks the new
        # leases rule (403) must not brick the controller.
        log.warning("%s", kv(event="singleton.acquire_failed", err=outcome.err))
        return False
    log.info("%s", kv(
        event="singleton.acquired", name=LEASE_NAME, ns=namespace,
        holder=holder, mode=outcome.mode, age_s=outcome.age_s,
    ))
    return True


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    config: Config = app.state.config  # injected in create_app()
    _task_health.reset()  # fresh lifespan, fresh supervision slate
    client = ReservationClient(config)
    state = ControllerState()
    # Enable the optional usage-group match constraint (REQUIRED_GROUP_LABEL).
    # None keeps the group gate off, preserving prior behaviour.
    state.required_group_label = config.required_group_label

    # Expose the shared state and client so request handlers (e.g. the inbound
    # push endpoint) can reach them; the background loops receive them as task
    # arguments.  Only ``config`` is available on ``app.state`` before this.
    app.state.controller_state = state
    app.state.reservation_client = client

    # Localise the human-readable Event/annotation prose (display only: stored
    # instants, galends/* timestamp annotations and log fields all stay UTC).
    set_display_timezone(config.display_timezone)
    log.info("%s", kv(
        event="config.timezone",
        name="EVENT_DISPLAY_TIMEZONE" if config.display_timezone is not None else "TZ",
        value=timezone_label(config.display_timezone),
    ))

    # Initialise Kubernetes client.
    init_k8s(
        config.kubeconfig_path, strict_tls_verify=config.k8s_tls_strict_verify
    )

    # Claim the singleton lease before doing any work: two controllers would
    # issue duplicate toleration patches.  Raises (aborting startup, non-zero
    # exit) if another instance holds it; fail-open on any API error.
    lease_held = False
    if config.singleton_lease_enabled:
        lease_held = await _claim_singleton_lease(config)
    else:
        log.info("%s", kv(event="singleton.disabled"))

    # Perform the first reservation fetch synchronously so that the pod-watch
    # loop has data to match against from the moment it starts.
    # The synchronous startup work is one unit: the first fetch, the
    # no-show arming it feeds, and the first capacity audit.
    with trace.scope("startup"):
        log.info("%s", kv(event="startup.initial_fetch"))
        try:
            await _refresh_reservations(state, client, config)
            log.info("%s", kv(
                event="startup.initial_fetch_complete",
                reservations=len(state.reservations), classes=len(state.gpu_class_labels),
            ))
            now = datetime.now(timezone.utc)
            state.update_noshow_tracking(
                now,
                config.noshow_timeout_minutes,
                config.noshow_grace_minutes,
                reason="init",
            )
            log.info("%s", kv(
                event="startup.noshow_armed", watched=len(state.noshow_deadlines),
            ))
        except Exception as exc:  # noqa: BLE001
            log.error("%s", kv(
                event="startup.initial_fetch_failed", err=exc,
                retry_s=config.reservation_fetch_interval,
            ))

        # Run one capacity audit synchronously so an app-side overcommit pauses
        # on-demand admission from the start rather than up to an interval later.
        # Best-effort: a snapshot failure here just logs and leaves the pause set
        # empty (the loop re-checks on its normal cadence).
        try:
            await _run_capacity_audit(state, config)
        except Exception as exc:  # noqa: BLE001
            log.warning("%s", kv(event="startup.capacity_audit_failed", err=exc), exc_info=True)

        # And give guards 1b, 3 and 5 their maps before the pod watch replays
        # every pending pod, each replay starting an admission batch.  After the
        # initial fetch, so a class the app knows but no node backs reads as a
        # known zero (guard 1b) rather than unknown.
        # Know every managed Job before the pod watch replays their pods, which
        # would otherwise be routed as ordinary pods -- and before the node
        # seed, whose guard 3 tells a Job's partial start from a stuck class.
        if config.job_admission_enabled:
            await _seed_jobs(state, config)

        await _seed_node_feasibility(state, config)

    # Launch the background loops as asyncio tasks, each supervised by
    # _on_task_done so an unhandled crash is logged and flips /health to 503.
    tasks = [
        asyncio.create_task(
            reservation_fetch_loop(state, client, config),
            name="reservation-fetch",
        ),
        asyncio.create_task(pod_watch_loop(state, client, config), name="pod-watch"),
        asyncio.create_task(
            queue_processor_loop(state, client, config), name="queue-processor"
        ),
        asyncio.create_task(preemption_loop(state, client, config), name="preemption"),
        asyncio.create_task(
            capacity_audit_loop(state, config), name="capacity-audit"
        ),
    ]
    if config.ondemand_lease_enabled:
        tasks.append(
            asyncio.create_task(
                ondemand_gate_warning_loop(state, config), name="ondemand-gate-warning"
            )
        )
    if config.job_admission_enabled:
        tasks.append(
            asyncio.create_task(job_watch_loop(state, client, config), name="job-watch")
        )
        tasks.append(
            asyncio.create_task(
                job_admission_loop(state, client, config), name="job-admission"
            )
        )
    if config.singleton_lease_enabled:
        tasks.append(
            asyncio.create_task(
                lease_guard_loop(config, held=lease_held), name="lease-renew"
            )
        )
    for task in tasks:
        task.add_done_callback(_on_task_done)
    log.info("%s", kv(event="startup.ready", loops=[t.get_name() for t in tasks]))

    try:
        yield
    finally:
        log.info("%s", kv(event="shutdown.start"))
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await client.aclose()
        log.info("%s", kv(event="shutdown.complete"))


def create_app() -> FastAPI:
    config = Config.from_env()
    _configure_logging(config)
    app = FastAPI(
        title="GPU Reservation Controller",
        description="Applies GPU reservation tolerations to Kubernetes pods",
        lifespan=lifespan,
    )
    app.state.config = config
    return app


app = create_app()


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------


@app.get("/health", tags=["ops"])
async def health() -> JSONResponse:
    """Liveness / readiness probe reflecting background-task health.

    200 while every supervised background loop is alive; 503 once any has
    died with an unhandled exception (``_on_task_done``).  The same endpoint
    backs the liveness probe, the readiness probe, and the container
    HEALTHCHECK, so a dead loop unpublishes the inbound API and then gets the
    pod restarted — the intended recovery, since all state rebuilds from the
    cluster and the reservation API on startup.  There is deliberately no
    in-process task restart.
    """
    if _task_health.ok:
        return JSONResponse({"status": "ok"})
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "status": "degraded",
            "dead_tasks": sorted(_task_health.dead),
            "detail": dict(_task_health.dead),
        },
    )


# ---------------------------------------------------------------------------
# Inbound reservation-push API
# ---------------------------------------------------------------------------


def _require_inbound_auth(
    request: Request,
    authorization: str | None = Header(default=None),
) -> None:
    """Authenticate an inbound API call (push, forecast) via a static bearer token.

    - 503 if ``INBOUND_API_TOKEN`` is unset — the inbound API is opt-in and
      disabled by default, so existing deployments are unaffected.
    - 401 if the ``Authorization: Bearer <token>`` header is missing or does not
      match (constant-time compare).
    """
    config: Config = request.app.state.config
    expected = config.inbound_api_token
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inbound API is disabled (INBOUND_API_TOKEN not set)",
        )
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _bind_trace(prefix: str):
    """Dependency factory binding a trace id for one inbound request.

    Adopts the caller's ``X-Client-Trace`` when present, so a push the app makes
    while handling a user's cancel is logged here under *the user's* trace — the
    same id that request carries in the app's own log. Falls back to a locally
    minted id for callers that send none (curl, a probe).

    A ``yield`` dependency rather than a middleware so the scope is entered and
    exited around the endpoint within one task, which is what keeps the context
    var from leaking between concurrent requests.
    """

    async def dependency(request: Request):
        inbound = request.headers.get(trace.TRACE_HEADER)
        with trace.scope(prefix, inbound=inbound):
            yield

    return dependency


@app.post(
    "/api/reservations/push",
    tags=["sync"],
    response_model=ReservationPushResponse,
    dependencies=[Depends(_require_inbound_auth), Depends(_bind_trace("push"))],
)
async def push_reservations(
    body: ReservationPushRequest, request: Request
) -> ReservationPushResponse:
    """Apply one or more pushed reservation entries into controller state.

    A fast, partial delta from the reservation app (bulk sync remains a
    controller-initiated pull).  Entries are upserted by id; an entry whose
    ``status`` is not ``"active"`` (e.g. a cancellation) drops the reservation
    from the active set, and any in-window cancellation evicts its admitted pod
    and reclaims the freed capacity — after first re-linking the pod onto
    another open booking its user holds when adoption is enabled (the
    Continue/supersede flow pushes the ``superseded`` source together with its
    replacement booking) — the same path a mid-window cancellation
    takes on a normal fetch.  An entry that keeps the same id but changes owner
    (adoption) evicts the prior owner's admitted pod from its namespace so the
    new owner can claim the still-active reservation.  The next full pull remains
    the source of truth.
    """
    state: ControllerState = request.app.state.controller_state
    client: ReservationClient = request.app.state.reservation_client
    config: Config = request.app.state.config

    pushed = body.reservations
    now = datetime.now(timezone.utc)

    # Resolved before the lock — the whole point of this endpoint is to beat the
    # poll interval, and it cannot do that from behind a fetch cycle's HTTP.
    #
    # Only the *pushed* ids are resolved, not the merged set: the merge reads
    # state.reservations, which is only safe under the lock.  That is sufficient
    # because merged ⊆ state.reservations ∪ pushed, and every id already in
    # state.reservations was resolved by whichever reconcile admitted it.  The
    # residual gap is a class that failed to resolve on an earlier cycle and is
    # not named by this push; the fetch loop re-probes it every cycle.
    gpu_class_maps = await _resolve_gpu_class_maps(
        client,
        {r.gpu_class_id for r in pushed},
        GpuClassMaps(
            dict(state.gpu_class_labels),
            dict(state.gpu_class_ids),
            dict(state.gpu_class_capacity),
            state.gpu_classes_known,
        ),
    )

    async with state.reservation_lock:
        # Evictable in-window cancellations carried by this push (idempotent:
        # detect_cancelled_in_window skips ids already recorded / declared no-show).
        cancelled_in_window = state.detect_cancelled_in_window(pushed, now)
        # Owner changes (adoption) must be detected before apply_push_to_active
        # upserts the new owner over the old one in state.reservations.
        owner_changes = state.detect_owner_changed_in_window(pushed, now)
        merged_active = apply_push_to_active(state.reservations, pushed)

        evictions = await _reconcile_after_reservation_change(
            state,
            client,
            config,
            merged_active,
            cancelled_in_window,
            owner_changes,
            now,
            gpu_class_maps,
        )

        # Re-arm / prune no-show tracking for the new set, mirroring what the
        # fetch loop does after _refresh_reservations.  Synchronous, so it stays
        # inside the hold.
        state.reconcile_noshow()
        state.update_noshow_tracking(
            now,
            config.noshow_timeout_minutes,
            config.noshow_grace_minutes,
            reason="push",
        )

    # Per-pod Kubernetes I/O, with the lock released.
    await _execute_evictions(state, evictions, client=client, config=config)

    applied = sum(1 for r in pushed if r.status == "active")
    log.info("%s", kv(
        event="push.applied", upserts=applied,
        cancellations=len(cancelled_in_window), owner_changes=len(owner_changes),
        reservations=len(state.reservations),
    ))
    return ReservationPushResponse(
        applied=applied,
        cancelled=len(cancelled_in_window),
        adopted=len(owner_changes),
        total_active=len(state.reservations),
    )


# ---------------------------------------------------------------------------
# Preemption-risk forecast API
# ---------------------------------------------------------------------------


def _forecast_response(
    forecast: PreemptionForecast,
    config: Config,
    namespace: Optional[str],
) -> PreemptionRiskForecastResponse:
    """Convert a pure ``PreemptionForecast`` into the API response shape.

    *namespace* filters ``pods`` only — the bucket/class summaries stay
    cluster-global, because every displayed risk's denominator
    (``eligible_pool_gpus``) and driver (demand from *other* users' bookings)
    are global; a scoped summary could not explain the pod numbers beside it.
    Pure, so it is unit-testable without a TestClient.
    """
    buckets = [
        ForecastBucket(
            start=b.start,
            end=b.end,
            classes={
                c: ForecastClassSummary(
                    capacity=b.capacity_by_class.get(c, 0),
                    free=b.free_by_class.get(c, 0),
                    demand=b.demand_by_class.get(c, 0),
                    shortfall=b.shortfall_by_class.get(c, 0),
                    eligible_pool_gpus=b.eligible_pool_gpus_by_class.get(c, 0),
                    pending_jit_gpus=b.pending_jit_gpus_by_class.get(c, 0),
                )
                # All six summary maps share one key set (see
                # ForecastBucketSummary), so iterating any one of them is safe.
                for c in b.capacity_by_class
            },
        )
        for b in forecast.buckets
    ]
    pods = [
        ForecastPod(
            namespace=pf.view.namespace,
            name=pf.view.name,
            uid=pf.view.uid,
            gpu_class=pf.view.gpu_class,
            gpu_count=pf.view.gpu_count,
            reservation_id=pf.view.reservation_id,
            guarantee_end=pf.guarantee_end,
            buckets=[
                ForecastPodBucket(risk=pb.risk, state=pb.state) for pb in pf.buckets
            ],
        )
        for pf in forecast.pods
        if namespace is None or pf.view.namespace == namespace
    ]
    return PreemptionRiskForecastResponse(
        generated_at=forecast.generated_at,
        lead_minutes=forecast.lead_minutes,
        selection_delegated=config.preemption_delegate_selection,
        buckets=buckets,
        pods=pods,
    )


@app.get(
    "/api/forecast/preemption-risk",
    tags=["forecast"],
    response_model=PreemptionRiskForecastResponse,
    dependencies=[Depends(_require_inbound_auth), Depends(_bind_trace("forecast"))],
)
async def preemption_risk_forecast(
    request: Request, namespace: Optional[str] = None
) -> PreemptionRiskForecastResponse:
    """Per-pod preemption-risk forecast for the current + next two hours.

    Read-only: projects the same demand/free/eligibility arithmetic the
    preemption sweep runs, across every booking boundary in the horizon.  A
    pod inside its runtime guarantee has zero risk; an overstayer's risk is
    the projected GPU shortfall over the eligible overstay pool for each
    boundary whose kill window (``[boundary − lead, boundary]``) touches the
    bucket.  ``?namespace=`` filters the ``pods`` list only (unknown
    namespace ⇒ empty list, 200); summaries stay cluster-global.

    503 when either cluster snapshot fails — the forecast never reports risk
    based on unknown physical state (same fail-safe rule as the sweep).
    """
    state: ControllerState = request.app.state.controller_state
    config: Config = request.app.state.config
    now = datetime.now(timezone.utc)

    # Snapshots are awaited OUTSIDE the lock, mirroring the preemption sweep.
    try:
        snapshot = await snapshot_tolerated_pods(
            TOLERATION_KEY, config.required_group_label, config.default_usage_group
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(event="forecast.snapshot_failed", target="pods", err=exc), exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Cluster pod snapshot unavailable; forecast cannot be computed",
        )
    try:
        inventory = await snapshot_node_gpu_inventory(TOLERATION_KEY)
    except Exception as exc:  # noqa: BLE001
        log.warning("%s", kv(
            event="forecast.snapshot_failed", target="node_capacity", err=exc,
        ), exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Node capacity snapshot unavailable; forecast cannot be computed",
        )
    # Per node for the same reason as the sweep: the views are marked against
    # the node set the capacity counts.
    capacity = gpu_capacity_by_class(inventory)

    async with state.reservation_lock:
        pods = [_pod_view(p, inventory) for p in snapshot]
        pending = list(state.ondemand_candidates.values())
        forecast = state.forecast_preemption_risk(
            capacity,
            pods,
            pending,
            now,
            lead=timedelta(minutes=config.preemption_lead_minutes),
        )

    return _forecast_response(forecast, config, namespace)


def main() -> None:
    """Run the controller, binding uvicorn to the configured HTTP_PORT.

    Launching programmatically (rather than via a hardcoded ``uvicorn`` CLI port)
    is what makes ``HTTP_PORT`` actually take effect, so Helm's ``httpPort``
    and both probes stay consistent with the listening port (CODE-REVIEW P2).
    """
    import uvicorn

    config: Config = app.state.config
    uvicorn.run(app, host="0.0.0.0", port=config.http_port)


if __name__ == "__main__":
    main()
