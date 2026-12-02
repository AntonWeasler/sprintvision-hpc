# SprintVision HPC — 6-minute presentation notes

## Opening (30 seconds)

My project is SprintVision HPC, a single-node CPU-parallel system for AI-assisted sprint-video analysis. The athletics application lets a user upload a sprint clip, generate a 2D pose skeleton and inspect keypoints. The main HPC question is not whether the AI can coach an athlete. It is how the number of CPU worker processes affects the performance of pose estimation over video frames.

## 1. Characterize the workload (45 seconds)

The workload starts with a sprint video. OpenCV extracts sampled frames. Each frame is passed to a pretrained YOLO pose model that estimates body keypoints. The key feature is that different frames can be processed independently, so the problem has data parallelism and low communication between workers. The main resource concern is memory: every worker process loads its own model copy. The application also creates intermediate JPEG frames and output data.

## 2. Translate workload into requirements (45 seconds)

I bounded the first deployment with an 8-core CPU quota, 12 GiB memory limit and 256 process IDs. Those are configurable container budgets, not minimum hardware requirements. The experiment starts with 1, 2 and 4 workers. Eight workers are optional because every worker has a separate model copy. GPU is not required for the first experiment; using CPU-only inference isolates CPU parallelism. The target is empirical: find the fastest worker count that still returns correct output and stays within the memory budget.

## 3. Select the architecture (45 seconds)

I selected one shared-memory node running in Docker. The video is decoded, sampled frames are passed to a Python process pool, each worker runs a copy of the pose model, and keypoints are collected for the website and exports. I did not choose a distributed cluster because this workload is small enough for one node and workers exchange very little data. A cluster would add complexity without a demonstrated need. GPU comparison can be a later, separate experiment.

## 4. Programming model and software (45 seconds)

The programming model is Python ProcessPoolExecutor using the spawn start method. Each process initializes its own YOLO26n-Pose model and runs PyTorch CPU inference with one intra-op thread. OpenCV handles video frames, Streamlit provides the browser interface, Plotly displays results, and Docker Compose provides a repeatable deployment environment.

## 5. Benchmark and profile (75 seconds)

One worker is the sequential baseline. I compare it with two and four workers, using the same sampled frames, model, image size, confidence threshold and repeat count. I report median inference time, throughput, speedup and parallel efficiency. The timed section includes dispatch, inference and result collection, but excludes video decoding, model loading, warm-up and preview rendering. The system also checks that each worker configuration returns the same number of frame records as the input. During the benchmark sweep, it samples container memory and reads cgroup CPU accounting when available.

**Important: only state actual numbers after running the benchmark on the presentation machine.** If the benchmark has not completed, say: "The experiment is implemented; this is the test plan, and I have not yet collected valid performance results." Do not invent a speedup.

## 6. Operate and improve (45 seconds)

The system is launched with Docker Compose, exposes the web app locally on port 8510, has a health check and restart policy, and uses a persistent volume for model weights. The container has explicit CPU, RAM and process limits. I can monitor it with Docker Desktop or `docker stats`, inspect logs with Docker Compose, and stop it without deleting the cache. After each change, I repeat the benchmark and compare measurements.

## Closing (30 seconds)

The main design decision is that a single-node CPU architecture is sufficient for the current workload. The project follows all six steps: characterize, derive requirements, select architecture, choose the programming model, benchmark and profile, then operate and improve. The simplest design that meets the workload should be chosen based on evidence—not because clusters or GPUs sound more powerful.

---

## If the lecturer asks...

**Why is this HPC?**

Because the project implements a data-parallel workload, distributes inference across multiple CPU processes, establishes a sequential baseline, measures speedup/efficiency and profiles resource consumption under a controlled resource budget. It is a small-scale HPC system, not a claim of supercomputer scale.

**Why not use MPI?**

The current implementation is single-node shared-memory parallelism. Python multiprocessing is adequate for independent CPU tasks on one host. MPI becomes relevant if the workload is distributed across multiple nodes.

**Why not GPU?**

The first study isolates CPU process scaling. CPU-vs-GPU would change the execution architecture, so it should be measured as a separate experiment.

**Does more workers always improve speed?**

No. Each process loads another model copy, and workers contend for CPU time and memory bandwidth. Speedup can plateau or decline; that's why we measure it.

**Does the system detect forefoot contact?**

Not reliably. The COCO-17 pose model has ankle landmarks but no toe/forefoot points. The contact candidates use an ankle/ground-line proxy and manual confirmation. The figure-4 output is a visual aid, not validated biomechanics.

**What is the difference between application and HPC contribution?**

The application is sprint-video analysis. The HPC contribution is the workload characterization, architecture decision, process-level parallel implementation, resource budgeting, benchmark methodology, profiling and operational design.
