<div align="center">

# CUDA Vision

### Using NVIDIA CUDA

**A semester-long GPU programming curriculum for a student club.**<br>
8 exercises, 5 meetings, and a closing presentation of what the group learned.

**Voted Best Learning Project** at the Aggie Coding Club end-of-semester showcase, Fall 2026

![C++17](https://img.shields.io/badge/C%2B%2B17-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Thrust & CUB](https://img.shields.io/badge/Thrust%20%26%20CUB-76B900?style=flat-square)
![OpenMP](https://img.shields.io/badge/OpenMP-1f6feb?style=flat-square)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)

![Stars](https://img.shields.io/github/stars/WyattVO/CudaVision?style=flat-square&color=555)
![Forks](https://img.shields.io/github/forks/WyattVO/CudaVision?style=flat-square&color=555)
![Commits](https://img.shields.io/github/commit-activity/t/WyattVO/CudaVision?style=flat-square&label=commits&color=555)

<br>

<img src="Activity/GPU_speedup.gif" width="420" alt="Gray-Scott reaction-diffusion simulated on the GPU">

<em>A 1024×1024 Gray-Scott reaction-diffusion system, 20,000 simulation steps.<br>
The same physics is compiled for both processors and benchmarked head to head.<br>
Source: <a href="Activity/reaction_diffusion_colab.py">Activity/reaction_diffusion_colab.py</a></em>

<br>

**[Run it yourself](#run-it-yourself)** · **[Curriculum](#what-we-covered)** · **[Slides](LearningExercises/Slides/)** · **[Exercises](LearningExercises/Wyatt/)** · **[Closing presentation](#the-closing-presentation)**

</div>

---

## At a glance

| | |
|---|---|
| **What** | A GPU-programming course: slides, exercises, reference solutions, and a CPU-vs-GPU benchmark program, following the topic arc of NVIDIA's CUDA C++ class |
| **Where** | Aggie Coding Club, Texas A&M University — Fall 2026 |
| **Team** | Wyatt Voigt and Daniel Davis wrote the curriculum, taught every meeting in person, and reviewed every pull request. Thu Nguyen presented slides over Zoom from the Galveston campus |
| **Audience** | Freshmen through seniors, most with no C++ and no GPU experience |
| **Stack** | C++17, NVIDIA CUDA, Thrust, CUB, OpenMP, Google Colab (T4), Git/GitHub, Discord |
| **Output** | 5 slide decks · 8 exercises with reference solutions · 1 CUDA benchmark program · recorded meetings and a Colab walkthrough · 42 commits · 32 forks |
| **Recognition** | Voted Best Learning Project at the Aggie Coding Club showcase, one of four projects, by a room of roughly 50–100 students |

## What this project is

Most "learn CUDA" material opens with `__global__` and thread indexing, and loses the room in week one. CUDA Vision starts somewhere else: **why a GPU is faster at all**, then works up to kernels. Thrust, the GPU's answer to `std::`, serves as the on-ramp, so students write working GPU code on day one.

Every exercise follows the same loop: **write it, measure it, make it faster, explain the number you got.** Students didn't just port code to the GPU. They reported GB/s before and after, and had to say *why* it moved.

Nobody needed an NVIDIA GPU. The whole course runs on free Google Colab runtimes, which removed the single biggest barrier to entry.

The sequence of topics follows NVIDIA's CUDA C++ class, [*Accelerated Applications with Parallel Algorithms*](https://www.youtube.com/watch?v=Sdjn9FOkhnA), which is where the Thrust-first approach comes from. Everything built on top of that is original: the five decks, the eight exercises and their reference solutions, the benchmark program, and the meeting format that pairs each idea with a measurement.

## Who it's for, and what you get out of it

Written for students with no GPU experience and, in most cases, no C++ either. If you have written a for-loop in any language, you can start at Meeting 1.

By the end of the eight exercises you can:

- Explain when a GPU wins, when it loses, and why problem size decides it
- Write GPU code with Thrust and control where each line runs, with execution policies and `__host__` / `__device__`
- Count a program's trips to memory and cut them with fancy iterators instead of temporary vectors
- Treat 2D data on a 1D device, and reduce by group with `reduce_by_key`
- Measure achieved GB/s and compare it against what the hardware can actually do
- Overlap GPU compute with CPU work using CUB, and read a raw CUDA kernel without flinching

## How it ran

- **Weekly meetings**, presented in person, with slides covered over Zoom for the Galveston campus
- **A Discord server as the hub**, the way Slack works at a job: meeting announcements, schedule changes, questions between sessions, and general discussion
- **Every meeting recorded**, with the recordings posted to a shared Google Drive linked in the Discord, so a missed week was recoverable
- **A [Colab walkthrough video](https://www.youtube.com/watch?v=DCle7uuNcU8)** covering how to get the exercises running, for members who had never touched a notebook
- **Exercises submitted as pull requests**, reviewed each week, which doubled as Git practice

## What we covered

| Meeting | Topic | Ideas introduced | Exercises |
|:---:|---|---|---|
| **1** | Why GPUs | Dennard scaling and the end of free clock speed · latency vs throughput (car vs bus) · problem size picks the winner (512 vs 65K vs 16M elements) · the CUDA software stack · Thrust as `std::`, GPU edition | **1–3:** execution policies, `__host__`/`__device__`, porting a cooling simulation to the GPU |
| **2** | Beyond `std::` | Memory-bound thinking: count the trips to memory · iterators as programmable pointers · fancy iterators (`counting`, `transform`, `zip`) · 2D grids in 1D memory · `thrust::tabulate` | **4–5:** GPU median via `thrust::sort`; variance in one pass with a transform iterator, no temporary vector |
| **3** | Serial vs parallel | Why a loop inside one worker is still serial · resource utilization (16 workers on a 2,560-core GPU) · strong vs weak scaling · measuring achieved GB/s against the hardware's limit · `reduce_by_key` · generating keys on the fly | **6–7:** row sums with computed keys; row averages via a transform *output* iterator, 3 memory passes instead of 9 |
| **4** | Asynchrony | Host vs device memory, made explicit · `host_vector` / `device_vector` / `thrust::copy` · Thrust blocks, CUB returns · overlapping GPU compute with CPU file I/O · streams and `synchronize` | **8:** swap Thrust for CUB in Colab and overlap compute with frame writes; report "compute + write" time before and after |
| **5** | Wrap-up | Raw CUDA kernels (`blockIdx`/`blockDim`/`threadIdx`) under the Thrust abstractions · a recap of the semester · where CUDA skills lead, covered in [the closing presentation](#the-closing-presentation) | — |

Decks (`.pptx` and `.pdf`) are in [LearningExercises/Slides/](LearningExercises/Slides/). Reference solutions for all 8 exercises are in [LearningExercises/Wyatt/](LearningExercises/Wyatt/).

## The closing presentation

The last meeting was a walk back through everything the group learned. This was a learning project, so the goal was understanding rather than a product. Two things carried it.

**Where CUDA actually goes.** A look at 2026 job postings at NVIDIA, AMD, OpenAI, xAI and Tesla: what the CUDA work looks like at each one (drivers and core libraries, kernel optimization for training and inference, porting CUDA to AMD's HIP/ROCm, real-time perception on robots and cars), and what those postings consistently ask for: solid C/C++, GPU architecture, Nsight profiling, the PyTorch/Triton/CUTLASS stack. The common thread across all of them is being able to measure GPU code and make it faster.

**[`Activity/reaction_diffusion_colab.py`](Activity/reaction_diffusion_colab.py)**, the program behind the animation above. One Colab cell writes, compiles, runs and renders a full CUDA program, simulating a **Gray-Scott reaction-diffusion** system on a 1024×1024 grid: a million cells, each holding two chemicals, 500 steps per frame over 40 frames. It puts the course's whole argument into one artifact.

- **One function, two processors.** `update()` is marked `__host__ __device__` and compiles for both. The CPU path runs it under OpenMP across *every* core; the GPU path runs it as a kernel, one thread per pixel. The comparison is honest: multi-threaded CPU against GPU, not a crippled single-threaded strawman.
- **It proves correctness, not just speed.** The run prints the largest divergence between the CPU and GPU grids. A fast wrong answer is still wrong.
- **It reports throughput, not just wall time.** Mcells/s on each side, plus the device name, so the number means something on whatever Colab hands you.
- **It produces something to look at.** Frames stream to disk and become the animation above.

One more number worth keeping: in Exercise 3, the GPU version ran at roughly **0.5×** on small inputs, *slower* than the CPU, because waking up the GPU cost more than the work itself. The same code hit roughly **1,700×** and **4,500×** at large `n`. Teaching that first number mattered as much as the last two.

## Run it yourself

No GPU required. Colab is how the whole club ran it.

1. Open a new [Google Colab](https://colab.research.google.com/) notebook
2. `Runtime → Change runtime type → T4 GPU`
3. Paste [`Activity/reaction_diffusion_colab.py`](Activity/reaction_diffusion_colab.py) into one cell and run it

That prints the benchmark table and the correctness check, then renders the animation. If any of the steps are unfamiliar, the [Colab walkthrough video](https://www.youtube.com/watch?v=DCle7uuNcU8) goes through them.

The exercises work the same way. Each `exN.cu` in [LearningExercises/Wyatt/](LearningExercises/Wyatt/) is a Colab cell that opens with `%%writefile exerciseN.cu`, so running it writes the source out. The matching `exNCompile.cu` holds the build-and-run line for the next cell:

```bash
!nvcc -std=c++17 -arch=native exercise5.cu -o exercise5 && ./exercise5
```

Exercises 1–3 also need [`cv.h`](LearningExercises/Wyatt/cv.h), a small helper that reports whether a line of code is executing on the host or the device. On a local machine with the CUDA Toolkit installed, strip the `%%writefile` line and the leading `!`, and the same commands work from a shell.

## Repository layout

```
.
├── Activity/
│   ├── reaction_diffusion_colab.py   # CPU (OpenMP) vs CUDA: benchmark, correctness check, animation
│   └── GPU_speedup.gif               # Its output
├── LearningExercises/
│   ├── Slides/                       # All 5 decks, .pptx and .pdf
│   ├── Wyatt/                        # Reference solutions, exercises 1-8 (+ compile lines, cv.h helper)
│   └── Daniel/
├── members/                          # Member submissions, one folder per contributor
│   ├── abdulRaafey/   andrewholder-eng/   ethanjmenezes-lab/
│   └── gp-tamu/       klee-SAM/
└── README.md
```

## What the contributor count doesn't show

GitHub credits **7 contributors**. The real number was higher. **Between 7 and 30 people attended at a time**, and the **32 forks** are a closer measure of how many actually cloned the repo and followed along. Plenty of members showed up, ran the Colab notebooks and worked through the exercises live without ever pushing a solution back.

That gap was the most useful lesson from running the project. Exercises were submitted as pull requests, which doubled as Git practice for students who had never opened one. But asking beginners to fork, branch, commit and open a PR *on top of* learning C++ and GPU memory models was a real tax on participation. The fix for next time is to make submission its own day-one exercise, before any CUDA.

Two other things that shaped the semester:

- **Exams.** Attendance tracked the university calendar exactly. Material was built so a missed week didn't compound, and every meeting opened with a recap of the previous exercise's answer.
- **No shippable artifact.** A pure learning project doesn't produce a result to point at, which is hard to stay motivated by. The reaction-diffusion program was the direct answer: something visual, measurable and worth showing off.

## Where this goes next

Turning the curriculum into a results-focused project. Take one real workload and iterate on it with the techniques the course teaches: Nsight Systems and Nsight Compute profiling, the one thing the semester ran out of room for, plus hand-written kernels in place of Thrust, shared-memory tiling, and a benchmark suite that tracks each change.

## Credits

Content and instruction by **[Wyatt Voigt](https://github.com/WyattVO)** and **Daniel Davis**, presented in person each week, with **Thu Nguyen** covering slides over Zoom from the Galveston campus.

Course structure adapted from NVIDIA's CUDA C++ class, [*Accelerated Applications with Parallel Algorithms*](https://www.youtube.com/watch?v=Sdjn9FOkhnA). Slides, exercises, solutions and the benchmark program were written for this club.

Exercise solutions contributed by [klee-SAM](https://github.com/klee-SAM), [developingRafay](https://github.com/developingRafay), [andrewholder-eng](https://github.com/andrewholder-eng), [ethanjmenezes-lab](https://github.com/ethanjmenezes-lab), gp-tamu and danielwd27. Thanks to everyone who showed up, pushed or not.

*Gig 'em.*
