# Observability reference

Every log point the controller emits, grouped by the loop or flow it belongs to.

Line format and field meanings are defined in **`docs/LOG-FIELDS.md`** — the
canonical dictionary, shared verbatim with the reservation app. This file is the
inventory: *which* lines exist, at what level, and what each one tells you. Field
names below are the ones that appear on the line; look them up in the dictionary
for types and semantics.

`LOG_LEVEL` (default `INFO`) sets the threshold. Everything marked DEBUG below is
suppressed unless you set `LOG_LEVEL=DEBUG`. The HTTP and Kubernetes client
libraries (`httpx`, `httpcore`, `urllib3`, `kubernetes`) are held separately at
`LIBRARY_LOG_LEVEL` (default `WARNING`) — their verbose output is raw API
request/response traces, not controller events — and can only be quieter than
`LOG_LEVEL`, never louder; set both to `DEBUG` to see those traces. All timestamps and all window
arithmetic are UTC; `TZ` affects only how the timestamp column is rendered.

---

## Reading a line

```
2026-07-28 14:03:11,204 INFO     app.main: actor=controller trace=pod-1a2b3c4d5e event=pod.admitted ns=jdoe pod=notebook-0 rid=42 clabel=h100 gpus=2 free=6 reserved=8 until=2026-07-28T16:00:00+00:00
```

- **`actor=controller`** is constant — this daemon has one principal. The field
  exists so a controller line and an app line parse under the same grammar.
- **`trace=`** is the unit of work — see below.
- **`ns=` / `pod=`** identify the pod; **`poduid=`** is its Kubernetes UID.
- **`rid=`** is the reservation. It is the same id space the app calls `id=` on
  its own `reservation.*` events.

## Trace ids

Every line carries a `trace=` naming the unit of work that produced it. The
prefix says what kind:

| prefix | unit of work |
|---|---|
| `fetch-` | one reservation refresh cycle |
| `queue-` | one queue-processor tick (incl. the merge/adopt/lease work it fans out) |
| `sweep-` | one preemption sweep |
| `audit-` | one capacity audit |
| `gate-` | one on-demand gate warning pass (§5) |
| `jit-` | one JIT admission pass (a coalesced re-run gets its own id) |
| `pod-` | one pod watch event |
| `startup-` | the synchronous startup sequence |
| `push-` / `forecast-` | one inbound API request that supplied no id of its own |
| `-` | no unit of work in scope |

**The id crosses to the app.** It is sent as `X-Client-Trace` on every outbound
call, and the app's request middleware already read that header — so the app
logs its side of a controller-initiated operation under the *same* id. Inbound
is symmetric: a push from the app carrying a trace is logged here under the
app's id, so a user's cancel and the eviction it causes share one trace.

Because a watch stream interleaves, the trace is what separates two concurrent
pods' handling in the log; timestamps cannot.

Cross-repo joins:

```bash
# Everything one operation did, on both sides — including lines sharing no object.
grep 'trace=jit-1a2b3c4d5e' controller.log app.log

# One pod's whole life.
grep 'poduid=8f3a…' controller.log app.log

# A reservation from booking through admission to preemption.
grep -E 'event=reservation\.created id=42|rid=42' app.log controller.log
```

`trace` joins an **operation**; `rid` and `poduid` join an **object**. Both
matter: a JIT batch that grants three leases has one trace across six lines on
two sides, while `rid=42` follows that one reservation for its whole life.
`poduid` is the strongest object join — a JIT lease's idempotency key **is** the
pod UID, so `event=reservation.lease_created … poduid=X` in the app and
`event=lease.granted … ns=… pod=…` here refer to the same grant.

---

## 1. Startup and shutdown — `app/main.py` (`lifespan`)

| Level | `event=` | Fields | Notes |
|---|---|---|---|
| WARNING | `config.invalid` | `name value reason detail` | An environment variable was junk, out of range, an unknown timezone or an unknown log level and the **default was used instead** (`reason=not_an_integer` \| `out_of_range` \| `unknown_timezone` \| `unknown_log_level`). Emitted from `Config.from_env`, so it precedes every other line. |
| INFO | `config.timezone` | `name value` | The timezone the human-readable Event and annotation prose renders in, and which variable decided it (`EVENT_DISPLAY_TIMEZONE` when set, else `TZ`). Logged because the default is *derived* from the process environment rather than read off a variable, so it is otherwise unknowable from the Deployment. Display only — every log field here, and every `galends/*` timestamp annotation, stays UTC. |
| INFO | `startup.initial_fetch` | — | Synchronous first fetch, before the loops launch. |
| INFO | `startup.initial_fetch_complete` | `reservations classes` | |
| INFO | `startup.noshow_armed` | `watched` | No-show deadlines armed. |
| ERROR | `startup.initial_fetch_failed` | `err retry_s` | Controller continues degraded; pod matching is delayed until a retry succeeds. |
| WARNING | `startup.capacity_audit_failed` | `err` | The synchronous first audit failed. |
| INFO | `startup.node_feasibility` | `classes nodes` | The node inventory and tolerated pods guards 1b, 3 and 5 read were seeded before the pod watch started (the per-GPU limits, from the same node LIST, are seeded even with on-demand admission off — see `node_limits.changed`). Without it, its opening LIST replayed every pending pod into an admission batch judged against no data, and every guard failed open: a pod pinned to full nodes was granted a lease at every restart. |
| WARNING | `startup.node_feasibility_failed` | `err` | That seed failed; the maps start empty (guards fail open, and no per-GPU limit is enforced) until the first queue tick fills them. |
| INFO | `startup.jobs_seeded` | `count` | `JOB_ADMISSION_ENABLED`: the Jobs carrying `galends/admission-mode` were listed before the pod watch started, so none of their pods replayed by its opening LIST is routed as an ordinary pod. |
| WARNING | `startup.jobs_seed_failed` | `err` | That LIST failed; the pod watch reads an unknown owner Job itself (`_owner_job`) and the Job watch's own LIST catches up. |
| INFO | `startup.ready` | `loops` | All background loops running, named. |
| CRITICAL | `task.crashed` | `task err` | A supervised background loop died with an unhandled exception; `GET /health` turns 503 so the liveness probe restarts the pod. No in-process restart. |
| INFO | `shutdown.start` / `shutdown.complete` | — | |
| INFO | `k8s.auth` | `mode` (+ `path`) | `mode=kubeconfig` or `in_cluster`. |
| WARNING | `k8s.tls_relaxed` | `name detail` | `K8S_TLS_STRICT_VERIFY=false` — OpenSSL's strict X.509 checks are off for the Kubernetes API connection, so a cluster certificate missing an Authority Key Identifier is accepted. Chain, validity and hostname are still verified; this is not `verify_ssl: false`. Emitted once at startup, and only when the relaxation is in force. |

### Singleton lease — duplicate-instance guard (`SINGLETON_LEASE_ENABLED`)

Not leader election: the lease exists so a *second* controller refuses to run, because two instances would issue duplicate toleration patches.

| Level | `event=` | Fields | Notes |
|---|---|---|---|
| INFO | `singleton.acquired` | `name ns holder mode` (+ `age_s`) | `mode=created` \| `reacquired` (same pod, container restart) \| `takeover` (previous holder's lease expired — `age_s` is how stale it was). |
| INFO | `singleton.disabled` | — | The guard is switched off; nothing stops a duplicate instance. |
| WARNING | `singleton.acquire_failed` | `err` | Could not reach coordination.k8s.io (e.g. a 403 on an upgrade that predates the leases RBAC rule). **Fail-open**: the controller runs unguarded and keeps retrying. |
| CRITICAL | `singleton.held_by_other` | `name ns holder age_s` | Another live instance holds the lease; startup aborts and the process exits non-zero so crash-backoff paces the retry. |
| DEBUG | `singleton.renewed` | `name` | Routine renewal, every 20 s. |
| WARNING | `singleton.renew_failed` | `fails err` | First failure and every 30th (~10 min); the controller keeps running. |
| CRITICAL | `singleton.lost` | `name ns holder` (+ `age_s`) | Another instance took the lease — this one terminates immediately. |
| DEBUG | `k8s.lease_write` | `name mode` | The coordination API write behind the above. |

---

## 2. Reservation fetch — `app/main.py`, `app/reservation_client.py`

| Level | `event=` | Fields | Notes |
|---|---|---|---|
| DEBUG | `fetch.start` | — | Confirms the loop is alive between INFO events. |
| INFO | `api.reservations_fetched` | `count active cancelled lookahead_days` | Paginated `status=all` fetch. |
| INFO | `class.resolved` | `cid class clabel` | Per-id fallback resolved a class missing from the bulk list. |
| WARNING | `class.unresolvable` | `cid reason` | No `label_value` — **pods for this class can never be matched** until it is configured. |
| INFO | `lease.preserved` | `count ids reason` | Locally-granted leases re-added because the snapshot predated the grant. |
| INFO | `fetch.complete` | `reservations classes` | |
| ERROR | `fetch.failed` | `err` | Whole cycle failed; previous state retained. |
| WARNING | `api.gpu_class_fetch_failed` / `api.gpu_class_parse_failed` | `cid` + `status` \| `err` | Per-class fallback. |
| WARNING | `api.gpu_classes_fetch_failed` / `api.gpu_classes_parse_failed` | `status` \| `err` | Bulk list; the previous cycle's maps are kept rather than losing all resolution. |

---

## 3. Reserved-path pod admission — `app/main.py`, `app/controller.py`, `app/k8s_client.py`

| Level | `event=` | Fields | Notes |
|---|---|---|---|
| INFO | `pod.enqueued` | `ns pod rid start end reserved gpus` | Matched to a reservation, queued. |
| INFO | `pod.fast_path` | `ns pod rid` | ADDED inside an already-open window — toleration attempted immediately. |
| DEBUG | `pod.budget_full` | `ns pod rid gpus free reserved` | Retry in 2–5 min. |
| INFO | `pod.toleration_applied` | `ns pod tol_key tol_value booking_ref` | The patch landed. |
| INFO | `pod.admitted` | `ns pod rid clabel gpus free reserved until` | The one line to grep for a successful admission. |
| INFO | `pod.guarantee_recorded` | `ns pod guarantee_s until` | Informational annotations; Kubernetes enforces nothing. |
| INFO | `k8s.event_emitted` | `ns pod reason` (+ `guarantee_s until` \| `rid until` \| `clabel gpus` \| `clabel guard` \| `clabel`) | `reason=RuntimeGuaranteed` \| `BestEffortAdmitted` \| `Preempted` \| `ReservationCancelled` \| `ReservationReassigned` \| `OverstayRelinked` \| `ReservationRelinked` \| `OnDemandLeaseDenied` \| `OnDemandLeaseRejected` \| `OnDemandAdmissionPaused` \| `UnknownGpuClass` \| `NoReservation` \| `NoGpuRequest` \| `ExceedsPerGpuLimit` \| `AnnotationIgnored` \| `NoMatchingNode` \| `ExceedsNodeSize` \| `WaitingForNode` \| `WaitingForCapacity` \| `WaitingForReservation` \| `ReservationFull` \| `ReservationTooSmall`. `BestEffortAdmitted` replaces `RuntimeGuaranteed` for a pod admitted with no runtime guarantee (a `RuntimeGuaranteed` message would read "guaranteed for 0m00s, until \<the instant the pod started\>"). The fifteen from `OnDemandLeaseDenied` on are a still-Pending pod's status, on one shared per-pod throttle (§5) — `Warning`-type, except `WaitingForNode`, `WaitingForCapacity` and `WaitingForReservation`, which are `Normal`; they and `BestEffortAdmitted` are addressed to the pod's *owner* rather than to an operator. `AnnotationIgnored` carries no `clabel`. |
| INFO | `pod.dequeued` | `ns pod reason` | e.g. `toleration_already_present`. |
| INFO | `pod.queue_dropped` | `ns pod` + `rid reason` \| `phase reason` | Window expired, reservation cancelled with no replacement, or the pod went terminal. |
| INFO | `pod.requeued` | `ns pod reason old.rid new.rid` | `reason=reservation_cancelled`: re-matched after its reservation was cancelled. `reason=open_reservation_with_room`: moved by the queue tick to one of its owner's reservations open now with room, from one that could not take it now (not yet open, full, too small, or ended); attempted on the same tick. |
| WARNING | `pod.admission_error` | `ns pod rid err` | Optimistic placement rolled back; entry stays queued. |
| WARNING | `pod.guarantee_record_failed` | `ns pod err` | Best-effort — the toleration is **not** revoked. |
| INFO | `pod.gate_removed` / DEBUG `pod.gate_absent` | `ns pod gate` | `POD_SCHEDULING_GATE_NAME` handling. |
| WARNING | `pod.gate_remove_failed` | `ns pod gate err` | Also best-effort. |
| DEBUG | `pod.routed_jit` | `ns pod clabel reason` | No admittable reservation → JIT queue. |
| DEBUG | `pod.left_pending` | `ns pod reason` | No match and not JIT-eligible (on-demand admission off, or a missing/invalid minimum runtime or usage group). A Pending pod's owner is also told, as a `NoReservation` Event naming each reason — or `UnknownGpuClass` when the app does not know its `gpu-class` label — once a full fetch has shown the reservation list (never while the app has been unreachable since startup). `reason=no_gpu_request` is a `gpu-class` pod requesting no `nvidia.com/gpu`: ignored by every path, and a Pending one's owner is told as `NoGpuRequest`. |
| INFO | `pod.refused` | `ns pod clabel gpus reason` + `cpu cpu_per_gpu` \| `memory memory_per_gpu` | `reason=exceeds_per_gpu_limit`: the pod requests more cpu or memory than its GPU class's nodes allow per GPU it requests (`gpus` × `cpu_per_gpu` / `memory_per_gpu`; only the resources over the limit are on the line). Refused on every path — at routing (first sight and each watch resync, when it is also re-judged), in JIT preflight before a lease is asked for, and as the last check before the toleration patch, which on the JIT path leaves the granted lease to the compensating cancel. A Pending pod's owner is told as `ExceedsPerGpuLimit`. An admitted pod is never re-judged, and a managed Job's pod is never judged on its own: its Job is, as a whole, before it is unsuspended (`job.not_admissible reason=exceeds_per_gpu_limit`). |
| ERROR | `pod.event_failed` | `watch_event ns pod err` | Handling one watch event raised; the event is skipped and the watch loop keeps consuming (`ns`/`pod` omitted when the object was too malformed to name). |

---

## 4. Occupancy — `app/controller.py`

| Level | `event=` | Fields | Notes |
|---|---|---|---|
| DEBUG | `occupancy.placed` | `rid poduid gpus free reserved` | |
| INFO | `occupancy.released` | `rid poduid gpus` | |
| INFO | `occupancy.reconciled` | `reservations old.used new.used` | **INFO only when the count changed** — i.e. a missed watch event just self-healed. |
| DEBUG | `occupancy.reconciled` | `reservations used` | Steady state. |

---

## 5. JIT on-demand leases — `app/main.py`, `app/reservation_client.py`

| Level | `event=` | Fields | Notes |
|---|---|---|---|
| INFO | `ondemand.candidate_added` | `ns pod poduid clabel gpus group` (+ `min_runtime_s` \| `best_effort`) | `min_runtime_s` is absent for a **best-effort** candidate, which sizes nothing; `best_effort` is emitted only when true. |
| DEBUG | `ondemand.candidate_removed` | `ns pod poduid` | |
| INFO | `ondemand.candidate_dropped` | `ns pod reason` (+ `phase` \| `detail`) | Terminal phase, or Pending for something no lease can fix (`detail` carries the scheduler's verdict). |
| DEBUG/INFO/WARNING | `ondemand.candidate_held` | `guard reason ns pod` (+ `clabel gpus node_free claimed nodes phys_gpus committed peak_at`) | **The guard number is the field** — see below. Guards 4 and 5 are judged twice for a granted candidate: at preflight, on its own, and again in the grant loop, in the order the grants are made — so a hold can come from either. `claimed` (guard 5) is the GPUs pods already admitted but not yet bound may take from the nodes the ask could use -- a grant earlier in this batch, or any admission since, until the pod binds. A guard 1 `no_class_nodes`, 3 or 4 hold is also told to the pod's owner as an `OnDemandAdmissionPaused` Event — see below. |
| WARNING | `ondemand.gated` | `clabel guard reason dur_s candidates detail` (+ `app_gpus phys_gpus` \| `pods`) | **Every 60 s, one line per GPU class whose on-demand admission is paused**, for as long as it stays paused — see below. |
| ERROR | `ondemand.gate_warning_failed` | `err` | The warning pass raised; retried next minute. |
| DEBUG | `ondemand.schedule_verdict` | `ns pod` | Scheduler verdict arrived; re-attempting immediately. |
| DEBUG | `ondemand.node_fit_retry` | `ns pod clabel gpus` (+ `node_free claimed`) | A candidate guard 5 was holding now fits, because a pod's GPUs came free or a claim resolved on a node it may use (the pod watch keeps the per-node map current); re-attempting immediately rather than on its retry clock and the next queue tick. Judged in memory first, so a change that does not make room starts no batch. |
| INFO | `lease.denied` | `ns pod clabel gpus status reason retryable detail retry_s` | App refused the ask (409), or a transient network/5xx failure. `detail` is the app's reason — absent when the app never answered. On a 409, `reason`/`retryable` are the app's admission-denial envelope (`reason` is the denial code) and it is also mirrored to the pod as an `OnDemandLeaseDenied` Event. **`retryable=false`** is a structural denial the same ask can never pass (class GPU cap, not a member, group term over): it backs off exponentially to 30 min instead of retrying every 2–5 min, and its Event says waiting will not help. A contended denial retries in 2–5 min, or waits for the app's `not_before` (capped at 30 min); `retry_s` is the chosen delay. |
| WARNING | `lease.error` | `ns pod clabel gpus status fails retry_s` | **A fault waiting cannot fix** — a 4xx that is not 409 (read-only service key, schema mismatch, unknown group). Exponential backoff to 30 min; `grep 'event=lease.error'` is how a misconfigured deployment announces itself. A **`status=404`** — a user, usage group or GPU class the app does not recognise, all of which came off the pod — is also told to the pod's owner as an `OnDemandLeaseRejected` Event; `grep 'event=lease.error.*status=404'` is the pods with a mistyped group label. |
| INFO | `lease.granted` | `rid ns pod clabel gpus` (+ `lease_dur_s` \| `best_effort`) | `lease_dur_s` is absent for a **best-effort** admission, which reserves no window; `best_effort` is emitted only when true. |
| WARNING | `lease.admission_failed` | `rid ns pod detail` | Grant landed but admission did not — a compensating cancel follows. When that cancel lands the pod's next ask carries a new idempotency key (`<pod uid>.<n>`), because the app hands a replayed key back the reservation it created for it, cancelled or not. |
| INFO | `lease.stale_replay` | `rid ns pod poduid detail` | The app answered a lease ask with a reservation that is no longer `active` — a replayed idempotency key (`poduid`) whose reservation was cancelled, by a compensating cancel in an earlier controller lifetime or by someone else. The pod is **not** admitted under it; its next ask, within about a minute, carries a new key. |
| INFO | `lease.teardown` | `rid class reason` | The lease's pod went away; the lease is cancelled. |
| WARNING | `lease.teardown_skipped` | `ns pod rid` | The pod that went away names (`galends/booking-reference`) an on-demand lease another user holds, so nothing is cancelled. Only a lease the pod's own namespace holds is ever given back. |
| WARNING | `lease.unbound` | `rid ns pod clabel gpus unbound_s` (+ `reason detail`) | **A pod admitted under an on-demand lease is still not bound to a node** two minutes after the lease started — it is being charged with no GPU in use. Restated every queue tick while it lasts; `unbound_s` is the time charged so far. `reason` is present when the pod's own node placement (in `detail`) explains it, as guard 3 judges it: `matching_nodes_full` or `no_matching_node`. The residue guard 5 cannot prevent — something took the opening between the grant and the bind, or the pod waits on something the controller cannot see (another resource on the node, pod affinity) — so `grep 'event=lease.unbound'` empty is the healthy state, and its rate is what decides whether charging should start at bind rather than at grant. |
| INFO | `ondemand.unmet_demand` | `ns pod clabel gpus min_runtime_s submitted deleted waited_s` | **Demand the controller never satisfied** — the pod was deleted before any lease. |
| INFO | `ondemand.withheld` | `ns pod clabel gpus reason retry_s` (+ `retryable detail`) | **The app's admission selection did not grant this candidate** (`ONDEMAND_DELEGATE_ADMISSION`). `reason` is a denial code — the refusal the create would have returned, handled exactly as that `409` (backoff by `retryable`, `not_before` honoured, the app's `detail` told to the pod as `OnDemandLeaseDenied`) without spending a create — or `outranked`: it fits on its own, but the capacity went to grants ahead of it in the batch. `outranked`, and a withhold with no reason (absent `reason`), wait for capacity: offered again in every delegated batch, and told to the pod once as a generic `WaitingForCapacity` notice. |
| WARNING | `ondemand.selection_unavailable` | `fallback candidates` | Delegation call failed; granting every candidate whose retry time has passed, in creation order. |
| WARNING | `ondemand.unknown_grant` | `poduid` | App returned a uid that was never offered; ignored. |
| WARNING | `ondemand.pod_read_failed` | `ns pod err` | |
| INFO | `api.lease_denied` | `poduid status reason retryable detail` | Client-side view of a routine 409 denial, with the reason the app gave. Pairs with `lease.denied` above. |
| WARNING | `api.lease_error` | `poduid status detail` | Client-side view of any other non-2xx, with the response body excerpt. Pairs with `lease.error` above. |
| WARNING | `api.lease_failed` / `api.lease_parse_failed` | `poduid err` | Network failure / unparseable response — the app never answered. |

**Guards** (`guard=`), all short-retry rather than drop:

| `guard=` | `reason=` | Meaning |
|---|---|---|
| 1 | `schedule_verdict_pending` | No `PodScheduled` verdict yet, so there is nothing to classify. Transient — the MODIFIED fast path shortens it to ~1 s. |
| 1 | `no_class_nodes` | The class is *known* to have no schedulable node carrying its reservation taint (fully drained, cordoned or NotReady). Known means the reservation app lists the class: the node inventory omits a class with no schedulable node, so every app-known class is recorded explicitly, as zero when it has none. Fail-open when unknown — a label the app does not list, or no snapshot yet. |
| 1 | `no_matching_node` | The class has nodes, but the pod's own `nodeSelector` / required node affinity (in `detail`) allows none of them; `nodes` is how many the class has. Cooled down 2–5 min (it waits on a person, not on occupancy) and told to the pod's owner (`NoMatchingNode`). The scheduler cannot report this before admission — it rejects the class's nodes on our taint before weighing affinity — so the controller matches the constraint against node labels itself. Fail-open when the inventory or a node's labels are unknown, or the constraint uses something the controller cannot evaluate. |
| 1 | `exceeds_node_size` | The pod requests more cpu, memory or another resource than any of the `nodes` it may use has in total; `detail` says how much, and the most any of them has. Cooled down 2–5 min and told to the pod's owner (`ExceedsNodeSize`). Fail-open when a node's size is unknown. What other pods are using on those nodes is not considered. |
| 3 | `stuck_holder_interlock` | A reservation holder is stuck Pending on this class. |
| 4 | `overcommit_no_fit` | App-side capacity exceeds physical (see §8), and this lease would not fit in the physical GPUs (`phys_gpus`) for its whole duration: `committed` — the most GPUs reservations of the class hold at any instant of it, first reached at `peak_at`, including leases granted earlier in the same batch — plus the ask (`gpus`) exceeds them. The default (`ONDEMAND_OVERCOMMIT_FIT`); an ask that fits is admitted. **Not applied to a best-effort candidate**, which consumes no app-side capacity to overcommit. |
| 4 | `class_overcommitted` | The same, with `ONDEMAND_OVERCOMMIT_FIT=false`: every on-demand candidate of the class is held, however much of it is idle. |
| 5 | `no_single_node_fit` | No single node has enough free GPUs for the ask, net of `claimed` (pods admitted but not bound yet, whose own placement lets them land on a node the ask could use — the scheduler hands them an opening first). Applies to a ≥2-GPU ask, and to **every** best-effort ask — see below. Also to **every** ask whose node placement narrows the class: then `detail` carries the placement, `node_free` is over only the nodes it allows, and the pod's owner is told (`WaitingForNode`). Re-judged the moment GPUs come free there (`ondemand.node_fit_retry`), not only on the queue tick. Fail-open when unknown. |
| — | `class_id_unknown` | The app does not list the pod's `gpu-class` label — a typo, or a class with no `label_value` — or no class list has been fetched yet. Checked **before** guard 1, since no guard's verdict matters for a class that can never be granted. Once the app's full class list is known, the pod's owner is told (`UnknownGpuClass`, listing the classes that do exist). |

Guard 1 is the only one that also **drops** rather than holds: a candidate the
scheduler rules out for something a lease cannot fix leaves as
`ondemand.candidate_dropped reason=blocked_not_by_gpu_gating`, with the verdict
in `detail`.  Note what it deliberately does *not* key on — the string
`Insufficient nvidia.com/gpu`.  On a taint-gated cluster the scheduler rejects
the pod's own GPU nodes on our untolerated taint before it ever weighs their
resources, so that string never appears and every candidate used to sit at
`guard=1 reason=schedule_verdict_pending` forever, at DEBUG, granting nothing.
`grep 'event=ondemand.candidate_held guard=1'` should be a *transient*
population; a candidate that stays there across ticks is worth a look.

**`ondemand.gated` is the operator-facing summary of the guards above.**
Every minute, for each GPU class on which a *class-wide* gate is holding JIT
admission — guard 1 `no_class_nodes`, guard 3 `stuck_holder_interlock`, guard 4
`class_overcommitted` — the controller logs a WARNING whose `detail` states in
plain English what is paused, the cause, what to check (with `kubectl` commands)
and what lifts it.  It repeats whether or not any pod is waiting (`candidates=`
is how many are held right now, best-effort candidates excluded under guard 4,
which does not apply to them), because the pause is in force either way and the
one-shot transition lines (`capacity_audit.paused`, `interlock.activated`) are
easy to scroll past.  Guard 4 `overcommit_no_fit` (the default) is the exception:
it holds only asks that do not fit, so the class is reported only while it holds
at least one (`candidates=` counts those), with a `detail` saying admission is
*limited* rather than paused — a class that is still admitting on-demand work is
not a pause, and its mismatch keeps the hourly `capacity_audit.mismatch` line.  `dur_s` is how long this controller has seen the gate
(reset by a restart).  Guard 4 carries both sides of the mismatch
(`app_gpus`, `phys_gpus`, the latter from the last audit or queue tick); guard 3 carries the
stuck holder pods in `pods`.  Guard 5 is deliberately not reported: it is
per-ask fragmentation that clears as jobs finish, not a fault to act on.  Emitted
only when `ONDEMAND_LEASE_ENABLED` is on.  `grep 'event=ondemand.gated'` empty is
the healthy state.

`grep 'event=ondemand.candidate_held guard=4'` answers "how often is the capacity
audit blocking admission" without matching on message text.  Under
`overcommit_no_fit`, `peak_at` says *when* the class is full: an instant in the
future is a booking the lease would have collided with, which is why a class
that looks idle right now can still hold a long ask.

**Every pending-pod Event shares one throttle, kept per pod uid** (the denial,
the pause below, `OnDemandLeaseRejected` / `UnknownGpuClass` / `NoReservation` /
`NoMatchingNode` / `ExceedsNodeSize`, which report the pod itself as the problem,
`WaitingForNode` for a pod waiting on the nodes its own placement allows, `WaitingForCapacity` for
one the app's admission selection passed over, and `WaitingForReservation` /
`ReservationFull` / `ReservationTooSmall` for a pod queued on one of its owner's
reservations): a changed status goes out at once, an unchanged one at most once
per `ONDEMAND_DENIAL_EVENT_REPEAT_MINUTES`, so the newest one on a pod is what
holds it now.  A queued pod is told where it is routed (first sight, each watch
resync, a JIT candidate rerouted to a booking) and on every queue tick it stays
queued; `ReservationFull` names the owner's pods holding the reservation, so it
changes -- and is told again -- as they come and go, at most once a tick.
`RESERVATION_WAIT_EVENT_ENABLED=false` turns those three off.  `AnnotationIgnored` runs on its own track of the same throttle, since an
ignored annotation stays true whatever holds the pod.  A failed write logs
`k8s.event_failed` with the Event's `reason` and is retried at the next attempt.

**The pod's owner hears about guards 1 `no_class_nodes`, 3 and 4 too**, because
those hold a pod for reasons outside it and never ask the app, so there is no
denial to relay.
Each hold puts a `Warning` Event on the pod (`reason=OnDemandAdmissionPaused`,
logged as `k8s.event_emitted` with `guard=`) saying the class is paused, why in
plain terms, and to contact support if it persists (`SUPPORT_CONTACT` names who).
A guard-4 `overcommit_no_fit` hold says admission is *limited* instead, and that
a smaller or shorter job may start sooner.
It deliberately omits what `ondemand.gated` carries for an operator — the counts,
and the stuck holders, which are other users' pods.  It shares one per-pod
throttle with `OnDemandLeaseDenied`: a changed status is emitted at once, an
unchanged one at most once per `ONDEMAND_DENIAL_EVENT_REPEAT_MINUTES` (default
30), so the newest Event on a pod is always the thing holding it now.  A user
quoting that Event maps straight to the `ondemand.gated` line for the same
`clabel`.  Guard 5 is not told, except for a pod whose own node placement is
what rules the free nodes out (`WaitingForNode`).  A fully drained class usually reads as
overcommitted too (the app still counts its GPUs); guard 1 runs first, so the
pod is told about the drain.  `ONDEMAND_PAUSE_EVENT_ENABLED=false` turns it off;
a failed write logs `k8s.event_failed reason=OnDemandAdmissionPaused` and
changes nothing else.

**Delegated admission (`ONDEMAND_DELEGATE_ADMISSION`, on by default) is
ordered.**  The app returns its grants in the order to make them — its ranking by
allocation share, which the app logs one line per grant with the keys that
placed it — and the controller creates leases in exactly that
order, re-judging guards 4 and 5 before each — so on the scarcest capacity it is
the app's order, not pod age, that decides.  A candidate
the app withholds for capacity (`ondemand.withheld reason=outranked`, or a
capacity code the app marks retryable), or whose create a capacity gate refused
the same way, is offered again in every later delegated batch whatever its retry
time, until its answer changes; and a batch starts whenever a lease is torn down
(`lease.teardown`), since that returns capacity to the app's calendar, or a pod's GPUs come free on a node a candidate guard 5 holds may use (`ondemand.node_fit_retry`).  The app
answers the whole batch in one read-only call, so this costs no create per
waiter.  If the call fails, only candidates whose retry time has passed are
granted, as without delegation.

Guard 5 is the **only** physical bound on best-effort admission, which is why it
applies there at every GPU count rather than only at ≥2.  A guaranteed lease is
bounded app-side — it holds calendar capacity, so the app will not sell the same
GPU-hour twice — but a best-effort reservation is zero-length and therefore
invisible to that arithmetic, so the app would admit an unbounded number of them
onto the same idle GPU.  `grep 'event=ondemand.candidate_held guard=5'` rising on
1-GPU asks is the cluster being physically full, not a misconfiguration.

---

## 6. Preemption sweep — `app/main.py`

| Level | `event=` | Fields | Notes |
|---|---|---|---|
| INFO | `preempt.boundary` | `boundary sweep clabel demand free kills` | **One line per GPU class**, not one carrying two dicts. |
| WARNING | `preempt.unmet` | `boundary sweep clabel short` | Demand uncovered after preempting every eligible overstayer. |
| INFO | `preempt.headroom` | `clabel demand free kills` | Anticipatory headroom pass. **One line per GPU class.** `demand` is the headroom *target* (`ceil(capacity × HEADROOM_TARGET_PERCENT / 100)`), not booking demand. No `boundary`/`sweep` — headroom is a standing goal, not a boundary phase. |
| WARNING | `preempt.headroom_unmet` | `clabel short` | Headroom target uncovered after preempting every eligible, notice-elapsed overstayer. Expected while notices are still ripening. |
| INFO | `pod.preempting` | `ns pod clabel gpus detail` | `detail` explains the overstay and either the triggering boundary or the headroom target. |
| INFO | `pod.deleted` | `ns pod` | |
| WARNING | `preempt.snapshot_failed` | `target err` | `target=pods` or `node_capacity`. **The whole sweep is skipped** — never kill on unknown physical state. |
| WARNING | `preempt.selection_unavailable` | `fallback` | App delegation failed; local uniform-random used. |
| WARNING | `preempt.unknown_victim` | `poduid` | App named a pod that was never offered; ignored. |
| ERROR | `preempt.sweep_failed` | `err` | |
| DEBUG | `preempt.demand_skipped` | `rid reason` | Reservation's class label unresolvable. |
| DEBUG | `guarantee.chain_skipped` | `rid reason` | Back-to-back chaining declined: the anchor reservation's class label is unresolvable, so its guarantee covers only its own window. Two classes that both fail to resolve would otherwise compare equal and chain across each other. |

`sweep=A` is the lead-time phase (proactive, `boundary > now`); `sweep=B` is
at-boundary. `phase=` on other lines means the **pod lifecycle phase** — the two
were deliberately given different keys.

---

## 7. Guarantee status, warnings, adoption and merge — `app/main.py`, `app/k8s_client.py`

| Level | `event=` | Fields | Notes |
|---|---|---|---|
| INFO | `pod.guarantee_status` | `ns pod gstatus` | `gstatus=guaranteed|overstay`; patched only on a real transition. |
| WARNING | `pod.guarantee_status_failed` | `ns pod err` | Retried next tick. |
| INFO | `pod.facts_refreshed` | `ns pod end` | The pod's reservation changed *underneath* it without a re-link (a lease window extended in place), so the `galends/reservation-*` stamps were re-written. Patched only on a real change — a re-link stamps these through `pod.guarantee_recorded` instead. |
| WARNING | `pod.facts_refresh_failed` | `ns pod rid err` | Retried next tick. |
| INFO | `pod.termination_warned` | `ns pod at risk` | `at` is the projected kill instant. |
| INFO | `pod.termination_warning_cleared` | `ns pod` | Pod left the at-risk pool. |
| WARNING | `pod.termination_warning_failed` | `ns pod err` | |
| INFO | `pod.relinked` | `ns pod rid until reason` (+ the retired lease id) | `reason=adoption` (past-guarantee rescue) or `ondemand_merge` (a lease folded into a now-open booking, carrying an `old.` field for the lease it retired). |
| WARNING | `pod.relink_failed` / `pod.merge_failed` | `ns pod rid err` | |

---

## 8. Capacity audit — `app/main.py`

| Level | `event=` | Fields | Notes |
|---|---|---|---|
| WARNING | `capacity_audit.mismatch` | `clabel app_gpus phys_gpus overcommitted` | **`overcommitted=true` is the direction that gates admission** (guard 4 — only asks that do not fit, unless `ONDEMAND_OVERCOMMIT_FIT=false`); `false` is under-provisioning, logged but harmless. |
| INFO | `capacity_audit.paused` / `capacity_audit.resumed` | `clabels` | Classes entering/leaving the guard-4 set (paused outright only with `ONDEMAND_OVERCOMMIT_FIT=false`; otherwise limited to what fits). Emitted by the hourly audit **and** by any queue-processor tick that moves the set (`trace=queue-…`), so a pause lifts within one `QUEUE_PROCESSOR_INTERVAL` of the counts agreeing. |
| WARNING | `capacity_audit.snapshot_failed` | `target err` | Audit skipped; **the existing pause set is left unchanged** — a transient failure must never silently lift a pause. |
| ERROR | `capacity_audit.failed` | `err` | |

---

## 9. Queue processor tick — `app/main.py`

| Level | `event=` | Fields | Notes |
|---|---|---|---|
| DEBUG | `queue.tick` | `queued candidates` | |
| ERROR | `queue.tick_failed` | `err` | The whole tick raised; state from partial work stands and the loop retries next interval (same guard shape as the fetch/preemption/audit loops). |
| WARNING | `queue.snapshot_failed` | `target err` | `target=pods`, `node_inventory` or `jobs` (the Job reconcile's LIST); prior state kept — except that a failed node inventory still rebuilds the per-pod GPU map from the pod snapshot, leaving every inventory-derived map as it was. |
| WARNING | `interlock.activated` | `clabel guard count pods rids overstay_gpus` | Guard-3 interlock on; JIT held for that class. `rids` are the reservations the stuck pods run under and `overstay_gpus` the GPUs pods past their runtime guarantee (overstayers and best-effort pods, on nodes the inventory counts) held at that moment — what reclaim could have freed. Together they are the controller's half of the on-demand commitment's measure: joined to the app's ledger, `rids` says whether a stalled pod was a lease admitted within its allocation, and a non-zero `overstay_gpus` that GPUs held with no reservation behind them stood in its way. Pods stuck later while the interlock is already on are not listed. |
| INFO | `interlock.cleared` | `clabel guard` | |
| DEBUG | `interlock.holder_excluded` | `ns pod clabel guard reason detail` | **Every tick**, per admitted pod stuck Pending that guard 3 leaves out because its own node placement (in `detail`) explains it: `reason=no_matching_node` (it allows none of the class's nodes) or `matching_nodes_full` (none it allows has room, while another node of the class does). Counting it would let one pod pinned to a busy host pause on-demand admission for the whole class. A pinned pod on a class full everywhere, or whose allowed node has room, still counts. With no node inventory that tick, every stuck holder counts. Its owner sees kube-scheduler's own `FailedScheduling`, which after admission names the real reason. |
| DEBUG | `queue.node_feasibility` | `clabel node_free nodes` | One line per class: largest single-node opening (guard 5) and how many nodes back the class (guard 1). |
| INFO | `node_limits.changed` | `clabel nodes chg old.cpu_per_gpu new.cpu_per_gpu old.memory_per_gpu new.memory_per_gpu` | The per-GPU cpu / memory limits a GPU class enforces moved — at startup from `null`, and whenever a node joins, leaves or is relabelled in a way that moves the strictest value (`null` = not bounded). Logged by the startup seed and any queue tick, so a change is noticed within one `QUEUE_PROCESSOR_INTERVAL`. A class none of whose nodes declares a limit logs nothing. |
| WARNING | `node_limits.inconsistent` | `clabel nodes cpu_per_gpu memory_per_gpu detail` | The class's nodes do not all declare the same `galends/max-cpu-per-gpu` / `galends/max-memory-per-gpu` (including some declaring none). `cpu_per_gpu` / `memory_per_gpu` are what is enforced — the strictest — and `detail` names which nodes declare what. Every pod of the class is held to the strictest value, so pods that would fit the larger nodes are refused there too. **On change only**: at startup and whenever the class's nodes' declarations change while they still disagree — a node joining is the usual trigger. Cordoned, deleting and NotReady nodes count (a node out of service still describes its hardware). |
| INFO | `node_limits.consistent` | `clabel nodes cpu_per_gpu memory_per_gpu` | Nodes that disagreed now agree. |

---

## 10. No-show tracking — `app/controller.py`, `app/main.py`

| Level | `event=` | Fields | Notes |
|---|---|---|---|
| DEBUG | `noshow.armed` | `rid reason deadline` | `reason=init|new`. |
| INFO | `noshow.declared` | `rid user clabel reason` | Queued for a durable app-side cancel. |
| INFO | `noshow.cancelled` | `rid` | The cancel landed — durably gone from the app's active set. |
| WARNING | `noshow.cancel_failed` | `rid` | Retried next tick. |
| INFO | `noshow.cancel_skipped` | `rid reason` | A pod appeared at the last second. |
| DEBUG | `noshow.cleared` | `rid` \| `ids` + `ns clabel reason` | Holder pod admitted — chained windows are cleared together. |
| INFO | `noshow.removed` / DEBUG `noshow.deadline_pruned` / `noshow.cancel_pruned` | `rid reason` | Left the active list. |
| DEBUG | `noshow.skipped` | `rid reason` | Window already ended; never declared. |

---

## 11. Cancellation and owner-change eviction — `app/main.py`

| Level | `event=` | Fields | Notes |
|---|---|---|---|
| INFO | `cancel.pods_relinked` | `rid count` | Adoption rescued pods instead of evicting them. |
| INFO | `cancel.evicting` | `rid count detail` | |
| INFO | `owner_change.evicting` | `rid count detail old.user` | Reservation reassigned to a teammate. |
| WARNING | `evict.snapshot_failed` | `target err` | The single pod snapshot both eviction planners share failed; eviction skipped this cycle. Replaces the former per-handler cancel/owner-change snapshot events — the two handlers now share one LIST. |
| WARNING | `k8s.event_failed` | `ns pod reason err` | Best-effort; deletion still attempted. |
| WARNING | `pod.delete_failed` | `ns pod err` | |

---

## 11a. Jobs admitted as a whole — `app/main.py` (`job_watch_loop`, `job_admission_loop`)

`JOB_ADMISSION_ENABLED` only.  A Job labelled `galends/admission-mode` is born suspended; the controller unsuspends it once
every pod it runs at once is covered by one reservation, then admits each pod under it.  `job=` is the Job's name; what its
owner is told goes on the Job as Events (`kubectl describe job`).

| Level | `event=` | Fields | Notes |
|---|---|---|---|
| INFO | `job.seen` | `ns job mode clabel gpus job_pods gpus_per_pod` (+ `rid`) | First sight of a managed Job (watch event, startup LIST, or an owner-Job read). `gpus` is the whole Job's: `job_pods` × `gpus_per_pod`, derived from the spec. `rid` when it already runs under a reservation (a restart). |
| INFO | `job.ignored` | `ns job reason` | It carries the label but something else sets its `suspend`: `reason=managed_by` (`spec.managedBy` names another controller), `kueue` (Kueue's queue-name label), or `owned` (another object controls it — a JobSet, an MPIJob; a CronJob is fine). Left alone; its pods are ordinary pods. Its owner is told once with a `JobIgnored` Event. |
| INFO | `job.admitted` | `ns job rid kind clabel gpus job_pods gpus_per_pod until` (+ `attempt`) | Unsuspended, in one patch with its record (`galends/booking-reference`, `-admitted-at`, `-admission-attempt`). `kind` is the reservation's (`booking`, or `on_demand` for a lease in its name); `until` the guarantee end. A `JobAdmitted` Event says so. |
| WARNING | `job.admission_failed` | `ns job rid err` | The unsuspend patch failed; retried shortly. For an on-demand Job its lease is cancelled (`lease.admission_failed`). |
| DEBUG | `job.waiting` / `job.blocked` | `ns job reason` (+ `rid`) | A pending booking-backed Job's verdict this pass: `waiting` (`not_open`, `full`) or `blocked` (`no_reservation`, `too_small`, `too_short`, `not_found`, `not_yours`, `not_a_booking`, `wrong_class`, `wrong_group`, `noshow`, `ended`). Its owner is told the same as an Event (`WaitingForReservation`, `ReservationFull`, `ReservationTooSmall`, `ReservationTooShort`, `NoReservation`, `ReservationUnavailable`). |
| DEBUG | `job.not_admissible` | `ns job reason` | It cannot be admitted as written; `reason` lists the problems (`unknown_mode`, `no_gpu_class`, `no_gpu_request`, `no_pods`, `no_duration`, `bad_duration`, `no_reservation_id`, `bad_reservation_id`, `no_usage_group`, `on_demand_disabled`, and `exceeds_per_gpu_limit` -- each of its pods requests more cpu or memory than its class's nodes allow per GPU, judged on the limits in force at each pass, so it clears when they relax). Told as `JobNotAdmissible`. Also logged by the unsuspend itself when the limits tightened after the Job was chosen; the Job is not unsuspended, and on the lease path its lease is cancelled. |
| INFO | `job.held` | `ns job clabel guard slots job_pods gpus_per_pod reason` (+ `detail`) | Guard 5 for a whole Job: the free GPUs on the nodes it may use cannot hold all its pods at once (`slots` < `job_pods`). `reason=no_gang_fit` (busy: `WaitingForNode`) or `never_fits` (not even idle: `JobDoesNotFit`, or `NoMatchingNode` when its placement allows none); `detail` is its node selector / affinity when that narrows the class. |
| INFO | `job.pod_held` | `ns pod job reason` | A managed Job's pod with nothing to be admitted under yet (`job_not_admitted`), whose Job's reservation is not active (`reservation_gone`), or whose Job's record names a reservation it may not (`record_invalid`, below): held, never routed on its own. Admitted when its Job is. |
| WARNING | `job.record_invalid` | `ns job rid reason` | The Job's record (`galends/booking-reference`) names an active reservation the controller would never have admitted it under: `reason=not_yours` (another user's), `not_a_booking` (a best-effort stub), `wrong_class`, `wrong_group`. The record is an annotation its owner can write, so it is acted on for nothing: no pod is admitted under it, no GPUs are claimed on it, it vouches for nothing against no-show, and no lease it names is cancelled. Logged when one of the Job's pods is held for it, and when the Job's lease would have been cancelled. Either a hand-written record, or one gone stale when the reservation changed owner mid-window (which the owner-change eviction then handles). |
| INFO | `job.started` | `ns job rid bound job_pods` | Every pod it runs at once is bound to a node; `galends/started-at` stamped, so the start timeout never applies again. |
| WARNING | `job.annotate_failed` | `ns job err` | That stamp failed; retried next pass. |
| INFO | `job.suspended` | `ns job reason attempt` (+ `rid`) | Suspended again (its pods stopped together, at no cost to its `backoffLimit`) and its record cleared; an on-demand lease it ran under is cancelled. `reason`: `not_admitted` (it was running without the controller's admission, or while on hold), `start_timeout` (its pods were not all bound within `JOB_START_TIMEOUT_SECONDS`; requeued with a growing backoff), `recovery_timeout` (once started, it had fewer pods placed than it runs for that long — a replacement could not be started), `held` (its owner put it on hold, `galends/admission-hold`), `suspended_outside` (something else suspended it once admitted: put on hold rather than restarted), `preempted`, `reservation_lost` (a mid-window cancellation or owner change). A `JobSuspended` Event says why. |
| WARNING | `job.suspend_failed` | `ns job reason err` | That patch failed; the next pass retries. |
| INFO | `job.preempting` | `ns job clabel gpus job_pods detail` | A preemption victim (boundary or headroom) was one of this Job's pods: the whole Job is suspended instead of the pod deleted (`job.suspended reason=preempted` follows), and all its pods count as freed. |
| INFO | `job.relinked` | `ns job rid until reason job_pods old.rid` | The Job, and each of its pods, moved onto another open booking its owner holds that takes the whole Job: its reservation was cancelled mid-window (`reason=replaced`, e.g. Extend) or it ran past its guarantee (`overstay`). |
| WARNING | `job.relink_failed` | `ns job rid err` | The Job's own re-link patch failed; it stays where it was (and is evicted by suspension if its reservation is gone). |
| INFO | `job.finished` | `ns job` (+ `rid`) | Its outcome is settled; the on-demand lease it ran under is cancelled (`lease.teardown reason=job_gone`). A booking is left alone. |
| INFO | `job.forgotten` | `ns job reason` | The watch, or the queue tick's reconcile LIST, no longer reports it, and a read confirms why: `reason=deleted` (a lease it still held is cancelled) or `unlabelled` (taken out of the controller's hands; it keeps running, and so does its lease). A Job a read still finds labelled is kept; an unanswered read decides nothing. |
| INFO | `job.degraded` | `ns job rid bound job_pods` | A started Job has fewer pods placed than it runs (one stopped, and its replacement is not placed). Cleared when it recovers; suspended after `JOB_START_TIMEOUT_SECONDS` of it (`job.suspended reason=recovery_timeout`). A work-queue Job draining after its first success is not counted. |
| WARNING | `job.conflict` | `ns job count` (+ `rid`) | Something other than the controller changed its `suspend` against it `count` times within an hour (started it without admission, or suspended it once admitted): the controller has stopped managing it and put it on hold (`galends/admission-hold: conflict`), told as `JobAdmissionConflict`. Hands off until the annotation is removed. |
| INFO | `job.patch_conflict` | `ns job` | A write to the Job was refused as made against a stale view (409 on its `resourceVersion`). It is read again and written once more if the decision still stands; otherwise dropped for the next pass to decide afresh. |
| WARNING | `job.read_failed` | `ns job err` | The pod watch could not read a pod's owner Job; the pod is routed as an ordinary pod this time. |
| ERROR | `job.event_failed` | `watch_event ns job err` | One Job watch event raised; the consumer carries on. |
| ERROR | `job.pass_failed` | `err` | A Job admission pass raised; the next one runs on schedule. |

`lease.teardown` also reports a Job's lease: `reason=job_gone` (the Job finished or was deleted) or `job_released` (it was
suspended again).  `ondemand.candidate_added`, `ondemand.candidate_held`, `ondemand.withheld`, `lease.denied`,
`lease.granted`, `lease.error`, `lease.admission_failed` and `ondemand.node_fit_retry` carry `job=` rather than `pod=` for an
on-demand Job's one ask; `ondemand.node_fit_retry` then reports `slots job_pods` instead of `node_free claimed`.
`interlock.holder_excluded reason=partial_gang` is a Job's pod stuck Pending while another pod of the same Job is bound:
left to the Job's start timeout rather than pausing on-demand admission for the class.

---

## 12. Inbound APIs — `app/main.py`

| Level | `event=` | Fields | Notes |
|---|---|---|---|
| INFO | `push.applied` | `upserts cancellations owner_changes reservations` | `POST /api/reservations/push`. |
| WARNING | `forecast.snapshot_failed` | `target err` | `GET /api/forecast/preemption-risk` → 503; never report risk from unknown physical state. |

---

## 13. Outbound API failures — `app/reservation_client.py`

All best-effort: every one of these returns `None`/`False` rather than raising.

| Level | `event=` | Fields |
|---|---|---|
| INFO | `api.cancel_already_gone` | `rid reason status` (404 treated as success) |
| WARNING | `api.cancel_failed` | `rid reason` + `status` \| `err` |
| WARNING | `api.victim_selection_failed` / `api.victim_selection_parse_failed` | `status` \| `err` |
| WARNING | `api.admission_selection_failed` / `api.admission_selection_parse_failed` | `status` \| `err` |
| WARNING | `api.overstay_report_failed` | `rid poduid` + `status` \| `err` |

---

## 14. Kubernetes API traces — `app/k8s_client.py`

DEBUG only, unless noted.

| Level | `event=` | Fields |
|---|---|---|
| DEBUG | `k8s.read_pod` | `ns pod` |
| DEBUG | `k8s.read_job` | `ns job` |
| DEBUG | `k8s.list_jobs` / `k8s.list_jobs_done` | `selector purpose` (+ `reason`) / `purpose count` (+ `rv`) — the managed Jobs (`galends/admission-mode`): at startup (`purpose=job_seed`) and as the Job watch's seed and resync (`purpose=watch_seed`) |
| DEBUG | `k8s.patch_job` | `ns job` (+ `suspend`) — a Job's admission patch (`suspend=false`, with its record) or suspension (`suspend=true`), or an annotation-only stamp |
| DEBUG | `k8s.list_pods` / `k8s.list_pods_done` | `selector purpose` (+ `reason`) / `purpose count` (+ `rv`) — `reason` (watch seed only) is why a full re-LIST ran: `start`, `error`, `expired`, or `resync` |
| DEBUG | `k8s.list_nodes` | `purpose` |
| DEBUG | `k8s.node_inventory` | `clabel nodes total` — one line per class |
| DEBUG | `k8s.node_capacity_forced` | `node total` — the node's `galends/force-node-capacity` annotation replaced its allocatable count |
| DEBUG | `k8s.node_excluded` | `node reason` — a GPU node (one carrying a reservation taint) left out of the capacity snapshot; `reason` is `cordoned`, `deleting` or `not_ready` (its `Ready` condition is `False` or `Unknown`). Per snapshot, so it repeats while the node stays out |
| DEBUG | `k8s.patch_pod` | `ns pod patch` + the patch's own fields |
| DEBUG | `k8s.create_event` / `k8s.delete_pod` | `ns pod` (+ `reason`) — `job` instead of `pod` for an Event on a Job |
| DEBUG | `pod.already_gone` | `ns pod status` (404 on delete) |
| DEBUG | `pod.annotations_truncated` | `ns pod count` — the pod carries more `galends/*` annotations than a JIT admission ask forwards; `count` is how many keys were dropped (sorted order, so the same subset every attempt) |
| WARNING | `k8s.node_allocatable_invalid` | `node resource value` — treated as 0 |
| WARNING | `k8s.node_capacity_forced_invalid` | `node annotation value` — unparseable or negative `galends/force-node-capacity`; the node keeps its allocatable count |
| WARNING | `k8s.node_limit_invalid` | `node annotation value reason` — a `galends/max-cpu-per-gpu` / `galends/max-memory-per-gpu` label or annotation (`annotation` names the key, whichever it was) that is not a quantity (`reason=not_a_quantity`) or not positive (`not_positive`); ignored, so the node bounds nothing with it. Per queue tick and at startup, so it repeats until fixed |
| WARNING | `pod.annotation_invalid` | `ns pod annotation value` — malformed `galends/minimum-runtime-seconds` or `galends/runtime-guarantee`. Where ignoring it changes what happens to the pod, its owner is told too: an `AnnotationIgnored` Event, or a reason inside `NoReservation` |
| DEBUG | `k8s.watch_open` / `k8s.watch_event` | `selector rv timeout_s mode` / `watch_event ns pod` — `mode=seed` after a LIST, `mode=resume` when continuing from the last resourceVersion (no LIST, no replay). The Job watch logs the same, with `job` instead of `pod` |
| DEBUG | `k8s.watch_bookmark` | `rv` — server bookmark advanced the resourceVersion; never forwarded as a pod event |
| INFO | `k8s.watch_expired` | `rv` — HTTP 410: the resourceVersion expired server-side; re-LISTing immediately (no backoff) |
| WARNING | `k8s.watch_dropped` | `dropped` — bounded event queue was full; the oldest event was discarded (first drop and every 100th; the periodic resync re-LIST heals the gap) |
| WARNING | `k8s.watch_error` | `fails err retry_s` — **first failure and every 120th**, to bound spam during a sustained disconnect |
| DEBUG | `k8s.watch_ended` | `err retry_s` |

---

## Guarantees this inventory rests on

- **Every line goes through `kv()`**, enforced by `tests/test_log_grammar.py`,
  which also fails if a field is emitted that `docs/LOG-FIELDS.md` does not
  document. That test is what keeps this file from drifting again.
- **Fail-safe paths log and stop**: any snapshot failure skips the work rather
  than acting on unknown physical state. Grep `event=.*snapshot_failed` to find
  every instance of that pattern.
