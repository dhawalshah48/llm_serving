# Pause and resume: snapshot the VM disk, delete it, restore later

Why: a stopped VM costs nothing, but its 200 GB disk keeps billing (about $20/month, my estimate) even when nothing runs. A snapshot stores only the data actually used, so it costs a fraction of that. The price is about 10 minutes of extra work when you come back.

Everything here runs on your **[Mac]**. Project `compression-aware-llm`, zone `us-central1-a`, VM and disk `llm-dev`.

Use this when you will not touch the GPU for more than about two weeks. For shorter breaks, just keep the disk (see `docs/runbook.md`, section 4).

---

## Part 1. Pause: snapshot, verify, delete

### 1.1 Make sure the VM is stopped  [Mac]

```bash
gcloud compute instances describe llm-dev --zone=us-central1-a --format="value(status)"
```

Must print `TERMINATED`. If it prints `RUNNING`, stop it first:

```bash
gcloud compute instances stop llm-dev --zone=us-central1-a
```

### 1.2 Copy out anything you want to keep  [Mac]

Deleting the disk deletes everything on it that is not in the snapshot or on GitHub. Things that usually live only on the VM: benchmark results not yet copied, `~/vllm.log`, files in your home folder. Code is safe if it was pushed to GitHub.

Copying needs the VM running, so do this before 1.1 if you need to. If you have already copied everything (results are in `results/` on your Mac and committed), skip this step.

### 1.3 Create the snapshot  [Mac]

```bash
gcloud compute snapshots create llm-dev-snap \
  --source-disk=llm-dev \
  --source-disk-zone=us-central1-a \
  --storage-location=us-central1
```

| Part | Meaning |
|---|---|
| `llm-dev-snap` | The name you will restore from |
| `--source-disk`, `--source-disk-zone` | Which disk to copy |
| `--storage-location=us-central1` | Keep the snapshot in one region (cheaper than the default multi-region) |

It takes a few minutes.

### 1.4 Verify it before deleting anything  [Mac]

```bash
gcloud compute snapshots describe llm-dev-snap \
  --format="value(status,diskSizeGb,storageBytes)"
```

You need to see:
- `READY` as the status
- `200` as the disk size
- a `storageBytes` value that is plausibly the size of your data (roughly 30 to 60 billion bytes: OS, drivers, Python environment, 16 GB of model weights)

If the status is not `READY`, wait and run it again. **Do not continue until it says `READY`.**

Cost check: `storageBytes` divided by 1,073,741,824 gives GiB. Multiply by the snapshot price on the Google Cloud pricing page for Compute Engine, "Disks and images", "Snapshot storage" (I have not verified the current price).

### 1.5 Delete the VM and the disk  [Mac]

This step cannot be undone. The only copy of the disk afterwards is the snapshot.

```bash
gcloud compute instances delete llm-dev --zone=us-central1-a --keep-disks=boot
```

Removes only the VM. The disk is kept for the moment.

```bash
gcloud compute disks delete llm-dev --zone=us-central1-a
```

Removes the disk. This is the step that stops the monthly charge.

### 1.6 Check what is left  [Mac]

```bash
gcloud compute instances list
gcloud compute disks list
gcloud compute snapshots list
```

Instances and disks should be empty. The snapshot `llm-dev-snap` should be listed.

---

## Part 2. Resume: restore the disk and recreate the VM

### 2.1 Create a disk from the snapshot  [Mac]

```bash
gcloud compute disks create llm-dev \
  --zone=us-central1-a \
  --source-snapshot=llm-dev-snap \
  --type=pd-balanced
```

The new disk is 200 GB again (it cannot be smaller than the disk it came from), so the full disk price returns once you restore.

### 2.2 Create the VM on that disk  [Mac]

```bash
gcloud compute instances create llm-dev \
  --zone=us-central1-a \
  --machine-type=g2-standard-8 \
  --accelerator=type=nvidia-l4,count=1 \
  --maintenance-policy=TERMINATE \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --disk=name=llm-dev,boot=yes,auto-delete=no
```

Same flags as the recovery recipe in `docs/runbook.md`, section 5. The VM starts running right away, so the GPU is billing from now.

**If you get `ZONE_RESOURCE_POOL_EXHAUSTED`** (no L4 free in that zone): delete the disk you just made and repeat 2.1 and 2.2 with another zone, for example `us-central1-b` or `us-central1-c`. The disk and the VM must be in the same zone, and later commands need the new zone. This is a reason to prefer snapshots: they are not tied to one zone.

```bash
gcloud compute disks delete llm-dev --zone=us-central1-a
```

### 2.3 Connect and check  [Mac, then VM]

```bash
gcloud compute ssh llm-dev --zone=us-central1-a
```

If it says "connection refused", wait 30 seconds and retry (the VM is booting). Then on the VM:

```bash
nvidia-smi
```

The L4 should be listed. If it is not, stop and tell me before doing anything else.

```bash
source ~/venv/bin/activate
cd ~/llm_serving
git fetch origin
git status
```

If `git status` says the branch has diverged from `origin/main` (the repository history was rewritten on 2026-11-30), and you have no edits to keep on the VM:

```bash
git reset --hard origin/main
```

This discards edits to tracked files on the VM only. Then start the server as in `docs/runbook.md`, section 1.3.

### 2.4 After you restore: the old snapshot

You can keep `llm-dev-snap` until your next pause for safety (small cost), or delete it once the VM works:

```bash
gcloud compute snapshots delete llm-dev-snap
```

At the next pause, create a fresh snapshot (part 1) so it includes your new work. Snapshots are incremental, so a second one is cheap to make.

---

## Costs at a glance (estimates, check the pricing page)

| State | What bills |
|---|---|
| VM running | GPU, CPUs, memory and disk |
| VM stopped, disk kept | 200 GB disk (about $20/month) |
| Paused (this document) | Snapshot only (a small fraction of the disk price) |
| Everything deleted | Nothing |

A budget alert only emails you. It does not stop spending.
