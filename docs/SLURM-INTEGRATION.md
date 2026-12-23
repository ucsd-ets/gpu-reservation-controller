# Integrating a Slurm broker with Job admission

This guide is for the developer of the broker that turns Slurm jobs into
Kubernetes Jobs on this cluster. It covers what the GPU reservation controller
does with those Jobs, what the broker must and must not do, and how to tell where
a Job stands. The user-facing reference is `POD-ANNOTATIONS.md` §9; the design is
in `CLAUDE.md`, under **Kubernetes Jobs admitted as a whole**.

Terms used throughout:

- **The controller** is the GPU reservation controller in this repository.
  Slurm's controller is always called **slurmctld**.
- A **Job** is a Kubernetes Job; a **Slurm job** is Slurm's.
- A **reservation** is one in the GPU reservation app, never a Slurm reservation.
  It is either a **booking** a user made, or an **on-demand lease** the
  controller asked for on a Job's behalf.

---

## 1. How the pieces fit

The broker creates one Job per Slurm job. The controller decides when that Job
may start, and which reservation its GPUs come from. kube-scheduler decides where
its pods run, among the GPU nodes of the Job's class. Slurm picks no nodes: each
pod is a pseudo-node that runs only the Slurm job its Job was made for.

1. A user submits a Slurm job to a partition the broker serves.
2. The broker creates the Job in the user's namespace, **suspended** and labelled
   for admission. If Slurm would not start the job yet (a dependency, a begin
   time, a hold, a limit), the broker also puts the Job **on hold** (§5).
3. Once the Job is not on hold and one reservation covers all of its pods at once,
   the controller admits it. It sets `spec.suspend: false` and records the
   reservation on the Job (§6.1).
4. The Job controller creates the pods. The controller admits each one under the
   Job's reservation by adding the GPU-node toleration, and kube-scheduler places
   them.
5. Each pod's slurmd registers with slurmctld. Once all of them have, the broker
   releases the Slurm job onto those pseudo-nodes (§7.1).
6. The Slurm job ends: it completes, fails, is cancelled, or reaches its time
   limit, which the broker enforces. The broker deletes the Job (§7.3). The
   controller then cancels the Job's on-demand lease, if it had one, so it stops
   being charged.

| Concern | Owned by |
|---|---|
| When a Job may start, and which reservation its GPUs come from | the controller and the reservation app |
| Which nodes its pods run on | kube-scheduler, within the class's GPU nodes. Before starting the Job, the controller checks that all of its pods can be placed at once |
| Whether Slurm would run the job yet (dependencies, begin time, holds, limits, priority) | the broker, by holding the Job |
| Whether the pods are actually ready (slurmd up and registered) | the broker |
| Releasing the Slurm job, and its time limit | the broker |
| Ending the Job | the broker, by deleting it |
| What the user is charged | the reservation app: a lease from the moment it is granted until it is cancelled; a booking as booked |

---

## 2. Before you start

### Cluster settings

These are the controller's settings; ask the operator what they are set to.

| Setting | Why the broker cares |
|---|---|
| `JOB_ADMISSION_ENABLED` | Must be `true`. It ships `false`, and with it off the controller ignores labelled Jobs, so a suspended Job never starts. |
| `ONDEMAND_LEASE_ENABLED` | Must be `true` for `on-demand` Jobs (default `true`). |
| `REQUIRED_GROUP_LABEL` | When set, the usage group goes on the pod template as this label, not in the Job annotation (§3.1). |
| `DEFAULT_USAGE_GROUP` | When set, stands in for a usage group the Job does not name. |
| `JOB_START_TIMEOUT_SECONDS` | How long the pods have to be placed on nodes before the Job is suspended again (default 600; §7.2). |
| `ONDEMAND_LEASE_BUFFER_MINUTES` | Added to a Job's duration when sizing its lease (default 10; §8). |
| `ONDEMAND_DENIAL_EVENT_REPEAT_MINUTES` | How often an unchanged wait reason is restated as an Event (default 30; §6.2). |
| `RESERVATION_WAIT_EVENT_ENABLED`, `POD_PROBLEM_EVENT_ENABLED`, `ONDEMAND_DENIAL_EVENT_ENABLED`, `ONDEMAND_PAUSE_EVENT_ENABLED` | Turn on the Events §6.2 reads. All are on by default; turning one off silences that group of Events. |

### Identities

- **Owner.** A Job's namespace is its owner. It must be exactly the user's
  username in the reservation app, which is matched against the user of each
  reservation.
- **Usage group.** A group name in the reservation app, which the user must
  belong to. A Slurm account is the natural source.
- **GPU class.** The class's `label_value` in the app, which is also the value of
  its `gpu-class` label on pods.

A mismatch in any of the three is not rejected when the Job is created. It shows
up as an Event (§6.2).

### RBAC for the broker

The broker's ServiceAccount needs these, in the user namespaces it serves:

```yaml
- apiGroups: ["batch"]
  resources: ["jobs"]
  verbs: ["create", "get", "list", "watch", "patch", "delete"]
- apiGroups: [""]
  resources: ["events"]
  verbs: ["get", "list", "watch"]
- apiGroups: [""]
  resources: ["pods"]
  verbs: ["get", "list", "watch"]
```

It needs nothing that writes pods. In particular, never put the
`gpu-class-reservation` toleration in a Job's pod template. The controller adds it
to each pod as it admits it, and a pod created with it skips admission, and the
reservation system, entirely.

---

## 3. Building the Job

### 3.1 What the controller reads

| Where | Field | Required | Meaning |
|---|---|---|---|
| Job label | `galends/admission-mode` | yes | `on-demand`, `reservation` or `reservation-id` (§4) |
| Job spec | `suspend: true` | yes | At creation. The controller unsuspends it. |
| Job spec | `parallelism`, `completions` | | Pods at once: `min(parallelism, completions − succeeded)`. |
| Pod template label | `gpu-class` | yes | The GPU class. Every pod is of this one class. |
| Pod template containers | `nvidia.com/gpu` | yes | GPUs per pod: each container's request, or its limit where it states only a limit, summed over the containers. Init containers are not counted. |
| Job annotation | `galends/minimum-runtime-seconds` | `on-demand`, `reservation` | How long the Job runs, wall-clock, in positive integer seconds (§8). |
| Job annotation | `galends/usage-group` | `on-demand`, unless `REQUIRED_GROUP_LABEL` or `DEFAULT_USAGE_GROUP` is set | The usage group a lease is asked under. |
| Pod template label | the label `REQUIRED_GROUP_LABEL` names | every mode, when that setting is on, unless `DEFAULT_USAGE_GROUP` is set | The usage group, which then also decides which bookings match. |
| Job annotation | `galends/reservation-id` | `reservation-id` | The booking: `42` or `res-42`. |
| Pod template | `nodeSelector`, required node affinity | | Narrows the nodes. The controller honours it when checking that the pods fit. |
| Job annotation | `galends/admission-hold` | | The broker's block (§5). |

So a Job asks for `pods at once × GPUs per pod` of one class. A Slurm job whose
nodes need different GPU counts, or more than one class, cannot be expressed as
one Job.

### 3.2 From a Slurm job

| Slurm | Job | Notes |
|---|---|---|
| the submitting user | `metadata.namespace` | The user's reservation-app username. |
| `--account` | the usage group (§3.1) | Must be a group the user belongs to in the app. |
| `--nodes=N` | `parallelism: N`, `completions: N`, `completionMode: Indexed` | One pod per pseudo-node. |
| `--gres=gpu:<type>:G`, `--gpus-per-node=<type>:G` | `gpu-class: <class>` on the template, `nvidia.com/gpu: G` per pod | Map each GRES type to a class `label_value`. |
| `--gpus=T` with no per-node count | split it yourself | `G = T / N`. Refuse a count that does not divide evenly. |
| `--ntasks-per-node`, `--cpus-per-task`, `--mem` | container `cpu` and `memory` requests | The controller does not check these fit (§9). |
| `--constraint` | required node affinity on the template | Kubernetes node labels only: map Slurm features onto them. |
| `--time` | the broker's own timer, and `galends/minimum-runtime-seconds` | §7.4, §8 |
| `--dependency`, `--begin`, `--hold`, QOS and association limits | `galends/admission-hold`, until Slurm would start the job | §5 |
| a GPU booking in the reservation app | `galends/admission-mode: reservation-id` and `galends/reservation-id` | `--reservation=res-42`, taken over by a job_submit plugin (§4.1). Without the plugin slurmctld looks for a Slurm reservation of that name and refuses the job. |
| no booking named | `galends/admission-mode: on-demand` | The recommended default, with a short lease if the user gave no time. `--reservation=wait` waits for one of the user's bookings instead (§4.1). |
| `--array` | one Job per array task | Each is admitted on its own. |
| `--het-job`, mixed GPU types | — | Not expressible as one Job. |
| no GPUs | no `galends/admission-mode` label | The controller admits only GPU Jobs. A labelled Job with no GPU request is not admissible. |
| `--requeue` | what the broker does when the Job is suspended again | §7.2 |

### 3.3 What the Job must not carry

- **A controller `ownerReference`** (`controller: true`), unless it is a
  CronJob's. The controller assumes that owner runs the Job and leaves it alone
  (`JobIgnored`), whether or not the owner ever touches `suspend`. If the broker
  wants garbage collection from an object of its own, use an `ownerReference`
  without `controller: true`.
- **A non-default `spec.managedBy`**, or **Kueue's `kueue.x-k8s.io/queue-name`**
  label. Either gets the Job ignored the same way.
- **The `gpu-class-reservation` toleration** in the pod template (§2).
- **The controller's record**: `galends/booking-reference`, `galends/admitted-at`,
  `galends/admission-attempt` and `galends/started-at`. Only the controller
  writes these. A suspended Job that carries `galends/booking-reference` reads as
  one that was admitted and then suspended by someone else: it is put on hold, and
  that counts towards the limit in §9.
- **`galends/admission-hold: conflict`**, which is the controller's own value (§5).
- **The broker's own state under `galends/`.** Every `galends/` annotation on an
  `on-demand` Job is sent to the reservation app with its lease request, as
  advisory input to its ranking (up to 32 keys of 1024 characters each). Keep the
  broker's state under its own prefix.

### 3.4 Recommended settings

- **`completionMode: Indexed`, with `parallelism = completions = N`.** Each pod gets
  a stable hostname (`<job-name>-<index>`) and a `JOB_COMPLETION_INDEX`. With
  `spec.template.spec.subdomain` naming a headless Service, the hostnames resolve
  in DNS.
- **`backoffLimit: 0` and `restartPolicy: Never`.** A pseudo-node that fails takes
  its Slurm job down with it, so a replacement pod is no use. With these, the Job
  fails at once and the broker handles that (§7.2). Otherwise the replacement must
  be placed within the recovery timeout, or the whole Job is suspended.
- **`cpu` and `memory` requests that fit on one GPU node of the class**, alongside
  the GPUs (§9).
- **No `LimitRange` default for `nvidia.com/gpu` in user namespaces.** A default
  changes what each pod asks for, so the pods no longer match the template the
  controller sized the Job from.
- **A `ResourceQuota` that admits the Job's pods.** A quota that refuses them stops
  the pods being created, which the controller sees as pods that were never placed
  (start timeout, §7.2).
- **A label of the broker's own, such as the Slurm job id, on the Job and its pod
  template**, to tie Jobs, pods and Slurm jobs together. A Job's pods also carry
  `batch.kubernetes.io/job-name` and `batch.kubernetes.io/controller-uid`.
- **Optionally, `activeDeadlineSeconds`**, as a backstop in case the broker dies:
  Kubernetes fails the Job when it runs out. The timer restarts each time the Job
  is unsuspended, so set it to the time limit plus the startup allowance (§8).

### 3.5 Example

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: slurm-123456                 # one Job per Slurm job
  namespace: jsmith                  # the user's username in the reservation app
  labels:
    galends/admission-mode: on-demand
    slurm.example.edu/job-id: "123456"
  annotations:
    galends/minimum-runtime-seconds: "15000"   # --time=04:00:00 plus a 10-minute startup allowance
    galends/usage-group: cse-research          # from --account
    galends/admission-hold: "slurm:Dependency" # present only while Slurm would not start the job (§5)
spec:
  suspend: true                      # always: the controller unsuspends it
  parallelism: 4                     # --nodes=4
  completions: 4
  completionMode: Indexed
  backoffLimit: 0
  template:
    metadata:
      labels:
        gpu-class: a100              # from --gres=gpu:a100:2
        slurm.example.edu/job-id: "123456"
    spec:
      restartPolicy: Never
      containers:
        - name: slurmd
          image: registry.example.edu/slurm/slurmd:24.11
          env:
            - name: SLURM_BROKER_JOB_ID      # the Slurm job this pseudo-node serves
              value: "123456"
          resources:
            requests:
              cpu: "16"                # --ntasks-per-node x --cpus-per-task
              memory: 128Gi            # --mem
            limits:
              nvidia.com/gpu: "2"      # per pod: 4 pods x 2 = 8 GPUs, all at once
              memory: 128Gi
```

---

## 4. Choosing the admission mode

| Mode | Starts when | Runs under | Charged |
|---|---|---|---|
| `on-demand` | A lease covering every pod is granted. The app ranks the Job against other pending requests. If one of the owner's open bookings holds the whole Job for its duration, that is used first. | that booking; otherwise a new lease in the Job's name | the lease, from grant until it is cancelled (§8) |
| `reservation` | One of the owner's bookings (for the class, and the group) is open, holds every pod at once, and lasts the Job's duration, counting back-to-back bookings it chains into. | that booking; never a lease | the booking, as booked |
| `reservation-id` | The named booking is open with room. | that booking, for however long it has left | the booking, as booked |

- **One reservation must hold the whole Job.** Two 4-GPU bookings do not make an 8.
- **`reservation-id` does not check that the booking outlasts the Job**, because
  the owner chose it. A Slurm job whose time limit runs past the booking's end
  runs past its guarantee (§8). Check this in the broker if it matters.
- **Every mode also requires that the class's nodes can place every pod at once
  right now.** Until they can, the Job waits with `WaitingForNode`; if they never
  could, it gets `JobDoesNotFit`.
- **The controller knows nothing about Slurm partitions, QOS or `--reservation`.**
  The broker turns what the user typed into a mode (§4.1).

### 4.1 Letting users choose from Slurm

Recommended: **on-demand unless the user says otherwise, with a short lease if they
gave no time**, and let `--reservation` say otherwise. This is what slurm-mio does.

| The user types | Mode | The Job |
|---|---|---|
| nothing, or `--reservation=on-demand` | `on-demand` | runs under a lease, which is charged |
| `--reservation=res-42` | `reservation-id`, with `galends/reservation-id: res-42` | waits for that booking |
| `--reservation=wait` | `reservation` | waits until one of the owner's bookings fits |

`--reservation` is the option Slurm users already know for this, and it works the
same in `sbatch`, `srun`, `salloc`, `#SBATCH` lines and `SBATCH_RESERVATION`. The
number is the booking's id in the reservation app.

**It needs a job_submit plugin.** slurmctld runs the plugin before it looks the
reservation up, so the plugin can note the choice for the broker and clear the
field. In `job_submit.lua`, here with the job's Extra field to carry the note:

```lua
-- Take the choice out of --reservation, before Slurm looks for a reservation of its own
local function take_reservation(job, text)
    if text == "" or text == "on-demand" then
        job.extra = "mode=on-demand"
    elseif text == "wait" then
        job.extra = "mode=reservation"
    else
        local id = text:match("^res%-(%d+)$") or text:match("^(%d+)$")
        if not id then
            slurm.log_user("--reservation=%s: say res-42 for the booking of that number, on-demand, or wait", text)
            return slurm.ERROR
        end
        job.extra = "mode=reservation-id booking=" .. id
    end
    job.reservation = ""
    return slurm.SUCCESS
end

function slurm_job_submit(job, partitions, uid)
    -- Slurm fills in the partition's DefaultTime after this. Later nobody can see that the user gave none
    local untimed = job.time_limit == slurm.NO_VAL and job.time_min == slurm.NO_VAL
    local rc = take_reservation(job, job.reservation or "on-demand")
    if rc == slurm.SUCCESS and untimed then job.extra = job.extra .. " untimed=1" end
    return rc
end

-- Here no reservation means that it is not being changed, and "" that it is taken away
function slurm_job_modify(job, record, partitions, uid)
    if job.reservation == nil then return slurm.SUCCESS end
    return take_reservation(job, job.reservation)
end
```

This was tried on Slurm 26.11.1, up to the point where the job is queued: each of
the forms above, no option at all, job arrays, and `scontrol update`. Try it again
on another version.

- **Merge it into the plugin the site has.** The example overwrites Extra. A broker
  that keeps other marks there must add to them, in both functions. In the modify
  function that includes `untimed`, which the example loses: keep it when the
  reservation changes, and remove it when the user gives a time.
- **Apply it only to jobs that need a reservation.** The example marks every job.
  One without GPUs, or of a class that anyone can use, gets no
  `galends/admission-mode` label.
- **The modify function matters too.** Without it,
  `scontrol update jobid=N reservation=wait` is refused as an invalid
  reservation. With it, the broker must act on the change: delete the pending Job
  and create it again in the new mode. Refuse the change once the Job is admitted.
- **A site with Slurm reservations of its own** should take only the forms above
  and return success for any other name with the field left alone, so that
  slurmctld checks it as usual. Its own reservations must then not be named
  `wait`, `on-demand`, a number or `res-<number>`.
- **The plugin checks only the form of the id.** Whether the booking exists, is the
  user's, and is of the right class and size comes later, as an Event on the Job
  (`ReservationUnavailable`, `ReservationTooSmall`; §6.2). Show it to the user, or
  the job just looks stuck.

**What the default costs.** Every job of a user who says nothing is charged. Say so at
submission, together with how to use a booking. With `wait` as the default nobody
would be charged unasked, but the job of a user with no booking that fits would
wait until they act, and nothing ends that wait.

**Give a job without a time a short lease.** Its time limit is only the partition's
default. A lease that long is dear if the job ends early, because the late-cancellation
penalty applies after the lease's first two hours (§8). A lease of up to two hours,
buffer included, never costs more than the time used. slurm-mio asks for one hour and keeps its
default time limit of 6 hours: after the lease the job goes on, and can be
preempted. Tell the user both times.

**Ask for a little less than the time limit in `reservation` mode.** The controller
compares `galends/minimum-runtime-seconds` with what is *left* of an open
booking. A 4-hour job for a 4-hour booking fits before the booking opens, but is
`ReservationTooShort` once it has been open for a few seconds, and then waits for
another. slurm-mio asks for 15 minutes less than the limit. The price is that the
end of such a job can fall after the booking's, past its guarantee (§8).

**What else to know about `on-demand`.** It uses a booking of the owner's only if that is
open, with room for the whole Job and long enough, when the Job is considered. It
does not wait for one that opens later. A Job that has started under a lease is
not moved to a booking when that opens, only once the lease's guarantee has run
out. And a lease longer than two hours that ends early can cost more than the time used,
so do not tell users that they pay only for the time the job runs.

---

## 5. Holding a Job: the broker's block

The `galends/admission-hold` annotation on a Job keeps the controller from
starting it.

- **Any value is a hold**, except the false words (`false`, `no`, `0`, `off`,
  empty). The value is the broker's to choose: write its reason (say
  `slurm:Dependency`), so the broker can tell its own holds from anyone else's.
  The one value it must not write is `conflict`, which belongs to the controller
  (below).
- **On a pending Job**, a hold means the Job is not admitted, not offered to the
  reservation app, and not counted against any booking. It is reported as
  `JobHeld`. Remove the annotation and the controller considers the Job within
  seconds, since any change to a Job wakes its admission pass. The exception is a
  Job still backing off after an earlier attempt (§7.2), which waits that out
  first.
- **On a running Job**, a hold makes the controller stop it. It suspends the Job
  (Kubernetes deletes all its pods together, which does not count against
  `backoffLimit`), cancels its lease, clears its record and counts an attempt
  (`JobSuspended`). Removing the hold admits it again from scratch, so an
  `on-demand` Job gets a new lease. This is how the broker stops a running Job
  without deleting it.
- **The controller writes two holds of its own.** It writes `"true"` when
  something other than itself suspends a Job it admitted, and `conflict` when it
  has given up on a Job (§9). Remove only holds whose value you wrote: removing
  `conflict` hands the Job back to the controller, and removing `"true"` resumes a
  Job someone else stopped.
- **The namespace owner can remove a hold too**, if they can edit Jobs in their
  namespace. That cannot make Slurm run the job early, because the broker still
  decides when to release it. But the pods then hold GPUs, charged to the user,
  while Slurm waits. If that matters, keep users from editing the broker's Jobs.

---

## 6. Where a Job stands

### 6.1 From the Job itself

Make decisions from `spec.suspend` and the controller's record on the Job, and
from nothing else the controller writes.

| State | `spec.suspend` | On the Job |
|---|---|---|
| Pending | `true` | no `galends/booking-reference` |
| Held | `true` | `galends/admission-hold` |
| Admitted | `false` | `galends/booking-reference: res-<id>`, `galends/admitted-at`, `galends/admission-attempt` |
| Started (every pod placed on a node) | `false` | `galends/started-at` as well |
| Suspended again | `true` | the record removed, and `galends/admission-attempt` one higher |
| Given up on | either | `galends/admission-hold: conflict` |
| Ignored | — | nothing; only a `JobIgnored` Event (§3.3) |
| Finished | — | Kubernetes' `Complete` or `Failed` condition |

- **Started is not ready.** `galends/started-at` means only that every pod was
  bound to a node. An image that will not pull, or a slurmd that will not start,
  still reads as started. The broker's own check-in is the real signal (§7.1).
- **`galends/admission-attempt` tells one admission from the next.** Pods from an
  earlier attempt may still be registering while a later one starts.
- **`galends/booking-reference` names the reservation.** The pods carry it too,
  along with their guarantee (`galends/guaranteed-until`) and any termination
  warning (`POD-ANNOTATIONS.md` §2).
- **The record is trusted only for the Job's own reservations.** The controller
  acts on it only for a reservation owned by the Job's namespace and of the Job's
  GPU class (and usage group, under `REQUIRED_GROUP_LABEL`). A record naming
  anything else admits nothing.

### 6.2 Why it is waiting: Events

Why a Job is waiting is recorded only in Events on the Job, which
`kubectl describe job` shows. To read them, list core/v1 Events with the field
selector `involvedObject.uid=<job uid>,reportingComponent=gpu-reservation-controller`.
Every Event is a new object rather than a repeat with a count, so take the newest.

- **`reason` is a stable code; `message` is prose for people.** Show the message to
  the user, for instance as their Slurm job's reason or comment, but do not parse
  it.
- **A changed status is reported at once.** An unchanged one is restated every
  `ONDEMAND_DENIAL_EVENT_REPEAT_MINUTES` (30), so a current Event exists within the
  API server's Event TTL (1 h by default) for as long as the Job waits. Watch rather
  than poll; after a broker restart, list the Events and take the newest.
- **Events are informational.** Base the broker's decisions on §6.1 and its own
  check-in. An operator can turn Events off (§2).

| Event | Type | Waiting or blocked | Meaning |
|---|---|---|---|
| `JobAdmitted` | Normal | — | Unsuspended under the reservation named. |
| `WaitingForReservation` | Normal | waiting | Its booking has not opened yet. |
| `ReservationFull` | Warning | waiting | Its booking is open, but the owner's other pods or Jobs hold some of its GPUs; they are named. The user may have to stop one. |
| `WaitingForNode` | Normal | waiting | Its GPUs are covered, but the free GPUs cannot place every pod at once right now. |
| `WaitingForCapacity` | Normal | waiting | The app gave the capacity to requests it ranked ahead. |
| `OnDemandLeaseDenied` | Warning | either | The app refused the lease. The message gives its reason and whether waiting can change it (§10). |
| `OnDemandAdmissionPaused` | Warning | waiting, on an operator | On-demand admission for the class is paused or limited: no schedulable node, stuck pods, or a capacity mismatch. |
| `JobHeld` | Normal | waiting | On hold (§5). |
| `NoReservation` | Warning | blocked | The owner has no booking for the class (and group). |
| `ReservationTooSmall` | Warning | blocked | No booking (or not the one named) holds every pod at once. |
| `ReservationTooShort` | Warning | blocked | No booking big enough lasts the Job's duration. |
| `ReservationUnavailable` | Warning | blocked | The named booking cannot be used: not found, not the owner's, another class or group, ended, or a no-show. |
| `JobDoesNotFit` | Warning | blocked | The class's nodes could not place every pod at once even when idle. This shape is impossible here. |
| `NoMatchingNode` | Warning | blocked | The template's node selector or affinity allows none of the class's nodes. |
| `JobNotAdmissible` | Warning | blocked | Something on the Job is missing or invalid; the message says what. |
| `UnknownGpuClass` | Warning | blocked | The `gpu-class` label names no class the app knows. |
| `OnDemandLeaseRejected` | Warning | blocked | The app does not know the user, usage group or class the lease named (§2). |
| `JobSuspended` | Warning | — | Suspended again; the message says why (§7.2). |
| `JobIgnored` | Normal | blocked | Another controller runs it (§3.3). |
| `JobAdmissionConflict` | Warning | blocked | The controller has given up on it (§9). |

"Waiting" clears without anyone acting. "Blocked" needs someone to change
something: the Job, the user's bookings, or the broker's mapping.

---

## 7. After admission

### 7.1 Check-in and release

- **Release the Slurm job only once every pod of the current attempt has checked
  in.** Count check-ins by pod UID, not hostname, because the pods of a later
  attempt reuse an Indexed Job's hostnames. Ignore pods from an earlier
  `galends/admission-attempt`.
- **Give check-in a deadline of your own.** The controller's start timeout covers
  only placing the pods on nodes. Pods that are placed but never start (an image
  that will not pull, a slurmd that crashes) hold their GPUs, and are charged,
  until the broker acts. At the deadline, either delete the Job and fail or
  requeue the Slurm job, or put the Job on hold to have it admitted again later.

### 7.2 When the controller suspends the Job again

When this happens, `spec.suspend` goes back to `true`, the record is removed,
`galends/admission-attempt` goes up by one, and a `JobSuspended` Event says why.
Kubernetes deletes the pods together, which does not count against
`backoffLimit`.

| Why | When | Considered again |
|---|---|---|
| Start timeout | Its pods were not all placed on nodes within `JOB_START_TIMEOUT_SECONDS` of it being unsuspended. | after a backoff that doubles each attempt, from 2–5 min up to 30 min |
| Recovery timeout | After starting, it was a placed pod short for `JOB_START_TIMEOUT_SECONDS`: a replacement could not be placed, because its reservation had ended or the GPUs were taken. | as for the start timeout |
| Preempted | It ran past its guarantee (§8) and the GPUs were needed. The whole Job is stopped, never just some of its pods. | after 2–5 min |
| Reservation lost | Its booking was cancelled or reassigned mid-window, and no other booking of the owner's could take the whole Job. | at once |
| Held | The broker, or someone else, put it on hold (§5). | once the hold is removed |
| Started without admission | It was created unsuspended, or someone else unsuspended it. | at once. This counts towards the limit in §9 |

With `backoffLimit: 0`, a recovery timeout is rare: a lost pod fails the Job
instead.

What the broker should do:

- **If it had not yet released the Slurm job**, keep waiting: the controller admits
  the Job again by itself. Forget check-ins from the old attempt, whose
  pseudo-nodes are gone.
- **If it had**, the Slurm job has lost its nodes. Either requeue it in Slurm and
  keep the Job (it will be admitted again, and its new pods check in afresh), or
  fail it and delete the Job. `--requeue` is the natural switch.
- **Set your own retry limit.** The controller retries without limit. A Job that
  can never be placed, most likely because no GPU node can meet its CPU or memory
  request (§9), is suspended and requeued forever. Give up after a number of
  attempts of your own (`galends/admission-attempt`).

### 7.3 Ending the Job

- **Delete it with `propagationPolicy: Background`** (or `Foreground`). The API's
  default for `batch/v1` Jobs is to **orphan** their pods. `kubectl delete` sets a
  propagation policy itself, but the default delete in most client libraries does
  not. Orphaned pods keep running and holding GPUs after the controller has
  cancelled the lease they ran under.
- **An on-demand lease is charged until the Job is deleted or finishes.** Either
  one, deletion or the `Complete` or `Failed` condition, is what makes the
  controller cancel it.
- **Do not remove the `galends/admission-mode` label from a running Job to end it.**
  The controller then stops managing the Job but leaves its lease in place, and its
  pods become ordinary pods: the first of them to end cancels the lease under the
  rest.
- **Do not delete individual pods.** The Job controller replaces them, and a pod
  deleted while running counts against `backoffLimit`.

### 7.4 The time limit

The controller never stops a Job because its guarantee has ended. A Job past its
guarantee keeps running, and is stopped only if its GPUs are needed (§8).
Enforcing the Slurm time limit is the broker's job alone: at the limit, delete
the Job.

### 7.5 The broker's loop, in outline

```text
on Slurm job submitted:
    build the Job (§3); hold it if Slurm would not start the job yet (§5)
on Slurm eligibility change:
    eligible       -> remove the hold, if its value is one the broker wrote
    not eligible   -> hold the Job, unless it is already running
on Job watch event:
    hold == conflict          -> the controller gave up: fail the Slurm job, alert
    admitted (§6.1)           -> wait for every pod of this attempt to check in,
                                 by a deadline (§7.1); then release the Slurm job
    suspended again (§7.2)    -> released already? requeue or fail the Slurm job;
                                 otherwise keep waiting, dropping old check-ins;
                                 give up past your own attempt limit
    Complete or Failed        -> report it to Slurm; delete the Job
on Slurm job end, including the time limit:
    delete the Job, propagationPolicy=Background
```

---

## 8. Duration, guarantee and cost

`galends/minimum-runtime-seconds` sets the Job's guarantee: how long it runs
with no risk of being stopped to make room for another job.

- **How long the guarantee lasts.** An `on-demand` lease lasts that duration plus
  `ONDEMAND_LEASE_BUFFER_MINUTES` (10), from the moment it is granted. A booking
  guarantees until its own end, chained through back-to-back bookings.
- **The clock starts at admission**, not when the Slurm job starts. Pod
  scheduling, image pulls and check-in all come out of it, so add a startup
  allowance to the time limit of an `on-demand` Job.
- **Past the guarantee, the Job keeps running but can be preempted.** It can be
  stopped, as a whole, when a booking that is starting needs its GPUs, or to keep a
  share of the class free (`HEADROOM_TARGET_PERCENT`). Its pods are warned first,
  with `galends/termination-warning-*` annotations (`POD-ANNOTATIONS.md` §2 and
  §6). If users should be able to checkpoint, forward that warning to the Slurm
  job as a signal.
- **A lease that ends early is not free.** Cancelling it charges the time used,
  plus a late-cancellation penalty on the unused remainder within the next 24 h.
  The exception is the lease's first two hours: unused time in them is never
  penalised (`RESERVATION-API.md`, under the cancel endpoint). So sizing the
  duration from `--time` makes users pay for over-asking, which Slurm users
  habitually do.

  The broker therefore has a real choice:

  - **The time limit plus the startup allowance.** The Job is never preempted
    within its limit, but finishing early pays the penalty.
  - **A shorter floor.** Cheaper, but the Job can be preempted past the floor if
    the capacity is needed. Slurm's `--time-min` could supply the floor, if the
    site wants to give it that meaning.
- **`reservation` mode uses the duration** to choose a booking long enough. Ask for
  a little less than the time limit (§4.1).
  `reservation-id` ignores it.

---

## 9. Traps

1. **A controller `ownerReference`, `spec.managedBy` or Kueue's queue label** gets
   the Job ignored (§3.3).
2. **Never write `spec.suspend`.** The controller counts each outside change to a
   labelled Job's `suspend`: starting a Job it has not admitted, or suspending one
   it has. At the third within an hour it gives up:
   - it writes `galends/admission-hold: conflict`,
   - it cancels the lease, and
   - it stops managing the Job.

   The Job's pods are then admitted one by one, each with its own lease. The Job
   no longer starts as a whole, and nothing fails to tell you so. To pause a Job,
   use the hold; to stop it, use the hold or delete it.
3. **Creating a Job unsuspended** gets it suspended again, and counts as one of
   the outside changes in trap 2.
4. **Deleting without a `propagationPolicy`** orphans the pods (§7.3).
5. **The fit check sees only GPUs.** CPU, memory, volumes and pod (anti-)affinity
   are not checked. A Job asking for more CPU or memory than a GPU node has free is
   admitted, cannot be placed, and loops through the start timeout (§7.2).
6. **`reservation-id` does not check that the booking is long enough** (§4).
7. **Changing `parallelism` after admission is not handled.** A larger value grows
   the Job's claim, and pods beyond what the reservation holds wait unadmitted.
   Keep to one Job per Slurm job and leave its shape alone.
8. **One class and one GPU count per pod** (§3.1).
9. **`galends/` annotations for the broker's own state** leave the cluster with an
   on-demand request (§3.3).
10. **Removing the label from a running Job** cancels its lease when its first pod
    ends (§7.3).
11. **Slurm's priority does not carry over** (§11).

---

## 10. Known gaps

- **No machine-readable reason on the Job.** Why a Job waits is only in Events,
  and whether a lease denial will clear on its own is only in the Event's prose.
  A state-and-reason annotation the controller writes on the Job would close this
  gap. It is not built.
- **Started means placed, not running** (§6.1).
- **Retries are unlimited** (§7.2).
- **The fit check sees only GPUs on nodes** (§9).
- **A stopping Job's GPUs count as free while its pods are still terminating.** The
  next admission can then land on nodes that are about to free up, and wait
  briefly.
- **Boundary preemption frees GPUs by count**, not on the nodes a gang needs. A
  booking-backed Job can therefore wait on fragmentation after its window opens.
- **Large Jobs can wait a long time on a busy class.** Nothing sets freed GPUs
  aside for the Job at the head of the line, so one-GPU requests can keep taking
  them.

---

## 11. Ordering

The broker decides only *whether* a Job may start, by holding it. It does not
decide the Job's place in line:

- **On-demand Jobs** are ranked by the reservation app's own policy, by usage-group
  and cohort allocation shares, the owner's holdings and pod age
  (`SCHEDULING.md` §7.1). That holds with `ONDEMAND_DELEGATE_ADMISSION` on, which is
  the default; with it off, or when the app cannot be reached, they go in creation
  order.
- **Booking-backed Jobs** compete only for their owner's own bookings, and are
  considered oldest first.

To make Slurm's priority count, keep every Job on hold until Slurm would start it.

---

## 12. Not covered here

- **The Slurm side:** dynamic node registration, how each pseudo-node is bound to
  its one Slurm job, munge keys, and network access between slurmctld and the
  pods.
- **The reservation app's API for listing a user's bookings**, which the broker
  would need in order to check a booking before submitting a `reservation-id` Job
  (`RESERVATION-API.md`).
