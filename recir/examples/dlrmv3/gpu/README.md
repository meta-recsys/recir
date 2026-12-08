# DLRMv3 on GPU with plain PyTorch + torchrec: playbook

How to train the generative-recommenders DLRMv3 model (`DlrmHSTU`) on NVIDIA
GPUs with [`vanilla_train.py`](vanilla_train.py): plain PyTorch and torchrec, no
recir training code. It is the baseline that the recir GPU and TPU trainers are
compared against, with synthetic data or with the public Yambda dataset.
Everything here uses public packages; nothing needs Meta-internal
infrastructure.

Contents: [how it runs](#how-it-runs) · [image](#1-build-the-image) ·
[synthetic data](#2-synthetic-data) · [Yambda](#3-yambda) ·
[multiple hosts on GKE](#4-multiple-hosts-on-gke) · [knobs](#knobs) ·
[reference numbers](#reference-numbers) · [limitations](#limitations)

## How it runs

- One process per GPU under `torchrun`, NCCL for every collective.
- The model is eager `DlrmHSTU` with generative-recommenders' default Triton
  kernels (HSTU attention, layer norm, jagged ops). `--dense_dtype bf16` (the
  default) runs the HSTU trunk under bf16 autocast with fp32 weights; heads,
  losses and embedding tables stay fp32.
- generative-recommenders' `make_optimizer_and_shard` wraps the model in
  torchrec `DistributedModelParallel`: the embedding tables are sharded over
  all GPUs (FBGEMM TBE, embedding all-to-all) with row-wise Adagrad fused into
  backward; dense parameters are replicated (DDP all-reduce) and trained with
  Adam. Both optimizers use generative-recommenders' `gin/debug.gin` settings.
- The sharding plan uses torchrun's `LOCAL_WORLD_SIZE` as the GPUs per host, so
  multi-host runs place each shard on the right local GPU.
- Batches stay jagged (generative-recommenders' `collate_fn`, no padding). Each
  row keeps its `--uih_len` most recent history events.

## 1. Build the image

The reference numbers below came from this image: CUDA 12.8 runtime on Ubuntu
24.04, Python 3.12, and Google's gIB NCCL plugin for RDMA between B200 hosts on
Google Cloud.

```dockerfile
FROM us-docker.pkg.dev/gce-ai-infra/gpudirect-gib/nccl-plugin-gib:v1.1.2 AS gib
FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      python3.12 python3.12-dev python3-pip libatomic1 gcc git \
      libibverbs1 ibverbs-providers librdmacm1 libnl-3-200 libnl-route-3-200 \
 && rm -rf /var/lib/apt/lists/* /usr/lib/python3.12/EXTERNALLY-MANAGED \
 && update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1 \
 && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1

RUN python -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu128 \
      torch==2.11.0+cu128 torchrec==1.5.0+cu128 fbgemm-gpu==1.6.0+cu128 triton==3.6.0 \
 && python -m pip install --no-cache-dir gin-config==0.5.0 pandas==2.2.3 pyarrow==18.1.0

# gIB: NCCL's network plugin for the RoCE NICs of Google Cloud A4 (B200) machines.
COPY --from=gib /usr/local/gib /usr/local/gib
ENV LD_LIBRARY_PATH=/usr/local/gib/lib64:${LD_LIBRARY_PATH}

RUN git clone https://github.com/meta-recsys/generative-recommenders.git /src/generative-recommenders
COPY . /src/recir
ENV PYTHONPATH=/src/recir:/src/generative-recommenders
```

Build it from the root of the recir repository:

```bash
export IMAGE=<region>-docker.pkg.dev/<project>/<repository>/dlrmv3_gpu:latest
docker build -f <the Dockerfile above> -t "$IMAGE" . && docker push "$IMAGE"
```

- The trainer imports only `generative_recommenders` and
  `recir.examples.dlrmv3.common.yambda` (numpy, torch and torchrec only), so
  the two source trees on `PYTHONPATH` are enough; nothing else from either
  repository is installed. Our runs used the generative-recommenders sources of
  December 2026.
- torch, torchrec and fbgemm-gpu must come from the same CUDA index and
  releases; mixing them usually fails at import with an undefined symbol.
- The RDMA userspace libraries (`libibverbs1`, `ibverbs-providers`,
  `librdmacm1`, `libnl-*`) are needed by gIB v1.1.x, which loads them from the
  system; without them NCCL fails with `network gIB not found`.
- On one machine without Kubernetes, skip the gIB lines and install the same
  pip packages.

## 2. Synthetic data

`--dataset debug` generates random samples in each process (no download). Use
it to check the installation, not model quality.

```bash
torchrun --nproc_per_node=8 -m recir.examples.dlrmv3.gpu.vanilla_train \
  --dataset debug --uih_len 1024 --batch_size 16 --num_train_batches 200
```

A healthy run logs the resolved model shape and parameter counts on rank 0,
then `epoch 0 step N loss X (Y ms/step)` every `--log_every` steps. The first
window is slow: it includes Triton autotuning and compilation of every kernel
shape.

## 3. Yambda

[Yambda](https://huggingface.co/datasets/yandex/yambda) is Yandex Music's public
listening log (Apache-2.0; the dataset card restricts it to scientific and
research use). Convert it with
[`common/preprocess_yambda.py`](../common/preprocess_yambda.py) as described in
[the TorchTPU playbook](../torchtpu/README.md#prepare-the-data); this writes
`<out_root>/processed/yambda-<scale>/`:

```bash
python3 -m recir.examples.dlrmv3.common.preprocess_yambda --scale 500m --out_root /data/yambda
```

We converted it once and copied `/data/yambda` to a Cloud Storage bucket that
every pod mounts (section 4).

Then train on it. With `--num_layers 14 --embedding_dim 256 --uih_len 768` the
model has the recir trainers' `--arch rankfm` shape (32,523,587 dense
parameters on yambda-500m). These are the flags of the reference run:

```bash
torchrun --nproc_per_node=8 -m recir.examples.dlrmv3.gpu.vanilla_train \
  --dataset yambda-500m --data_root /mnt/gcs/<bucket>/yambda \
  --num_layers 14 --embedding_dim 256 --uih_len 768 --dense_dtype bf16 \
  --batch_size 1024 --num_train_batches 300 --log_every 10 \
  --num_eval_batches 1 --num_workers 2 --seed 0
```

Training samples come from the Yambda time split (the last day is held out for
evaluation). After training, `--num_eval_batches N` runs N unshuffled eval
batches per GPU and logs per-task NE (`listen_plus`, `like`, `dislike`). Every
process reads the converted arrays into host memory at startup, so give each
host enough RAM for 8 copies.

## 4. Multiple hosts on GKE

We ran on a GKE cluster of B200 nodes (8 GPUs each) with the
[JobSet](https://jobset.sigs.k8s.io/) controller: one JobSet per run, one
indexed Job with `parallelism` and `completions` equal to the number of hosts,
one pod per host. Each pod had:

- `resources.limits: {nvidia.com/gpu: 8}` and a toleration for the GPU nodes'
  `nvidia.com/gpu` taint.
- A memory-backed `/dev/shm` (`emptyDir: {medium: Memory, sizeLimit: 32Gi}`, 4 GiB
  per GPU) for the DataLoader workers; the 64 MB default is too small.
- `securityContext.capabilities.add: ["IPC_LOCK"]`, for `ulimit -l unlimited`
  (RDMA memory registration).
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- The data bucket mounted with the
  [Cloud Storage FUSE CSI driver](https://cloud.google.com/kubernetes-engine/docs/how-to/persistent-volumes/cloud-storage-fuse-csi-driver)
  at `/mnt/gcs/<bucket>` (pod annotation `gke-gcsfuse/volumes: "true"`, a `csi`
  volume with driver `gcsfuse.csi.storage.gke.io`, and a Kubernetes service
  account that can read the bucket).

The container command, the same on every host:

```bash
ulimit -l unlimited
source /usr/local/gib/scripts/set_nccl_env.sh
torchrun \
  --nnodes=<hosts> --nproc_per_node=8 \
  --node_rank=$JOB_COMPLETION_INDEX \
  --rdzv_id=<job name> --rdzv_backend=c10d \
  --rdzv_endpoint=<job name>-worker-0-0.<job name>.<namespace>.svc.cluster.local:29500 \
  --rdzv_conf=read_timeout=600,join_timeout=3600 \
  -m recir.examples.dlrmv3.gpu.vanilla_train <flags as in section 3>
```

- `set_nccl_env.sh` comes with gIB and sets NCCL's network environment for the
  machine's NICs.
- `JOB_COMPLETION_INDEX` is the pod's index in the JobSet's indexed Job; the
  rendezvous endpoint is the headless-service name of pod 0.
- Pods are not gang scheduled, so one host may start minutes after the others:
  `read_timeout=600` keeps the others from giving up on pod 0's store while its
  image is still pulling, and `join_timeout=3600` keeps them at the rendezvous
  until the last host arrives.
- `--batch_size` is per GPU: the global batch is `batch_size x hosts x 8`.

## Knobs

| Flag | Default | Notes |
| --- | --- | --- |
| `--dataset` / `--data_root` | `debug` / none | `debug`, `yambda-<scale>` (the directory that contains `processed/`), or a generative-recommenders dataset (`kuairand-1k`, `movielens-*`; see [../README.md](../README.md#data)). |
| `--train_split` | 0.75 | Train fraction for generative-recommenders datasets; Yambda uses its own time split. |
| `--batch_size` | 16 | Rows per GPU per step. |
| `--uih_len` | 1024 | History length per row (most recent events). |
| `--num_layers` / `--embedding_dim` | dataset config | HSTU layers and the width of every table (0 keeps the config). |
| `--dense_dtype` | `bf16` | `bf16`: bf16 autocast of the HSTU trunk; `fp32` turns it off. |
| `--num_train_batches` / `--log_every` | 200 / 10 | Run length and logging interval. The step time is measured over each logged window. |
| `--num_eval_batches` | 0 | Eval batches per GPU after training. |
| `--num_workers` | 2 | DataLoader worker processes per GPU. |
| `--seed` | 0 | Seeded per rank. |
| `--profile_steps` / `--profile_from` / `--profile_dir` | 0 / 100 / `profiler_traces/local` | Records steps `profile_from` + 1 to `profile_from` + N with `torch.profiler`; every rank writes `trace_rank<R>.json.gz` (Chrome / Perfetto) and rank 0 logs the top ops by GPU time. |

The logged loss is the sum of the per-task losses.

## Reference numbers

4 hosts x 8 NVIDIA B200 (32 GPUs, Google Cloud A4) on GKE as in section 4, with
the flags of section 3: yambda-500m, `--num_layers 14 --embedding_dim 256
--uih_len 768`, bf16 trunk, fp32 tables, 1024 rows per GPU (32,768 rows per
step), 300 steps.

| Metric | Value |
| --- | --- |
| Parameters | 32,523,587 dense, 739,518,720 embedding |
| First logged window (steps 1-10) | 16.5 s/step |
| Steady step time (median of steps 21-300) | 419 ms (417-454 ms) |
| Throughput | about 78,200 rows/s, 2,440 rows/s per GPU |
| Peak GPU memory | 48.5 GiB |
| Loss (step 20 to step 300) | 0.127 to 0.106 |

On 2 hosts x 8 B200 with 2048 rows per GPU (the same 32,768 rows per step) the
steady step is 832 ms, so throughput scales almost linearly from 16 to 32 GPUs.

Eval NE from one batch per GPU varies a lot between runs, especially for the
rare `like` and `dislike` tasks; use `--num_eval_batches 10` or more before
comparing it.

## Limitations

- No checkpointing, no TensorBoard, no mid-training evaluation: eval runs once,
  after training.
- No pipelining: the embedding all-to-all and the dense all-reduce are not
  overlapped with compute beyond what DDP does on its own. The recir trainer
  ([`train.py`](train.py), see [../README.md](../README.md#gpu)) adds that.
- Batches are copied to the GPU from pageable memory.
- The log window that contains the profiler's trace export reports a higher
  ms/step.
