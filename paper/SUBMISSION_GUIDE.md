# Publishing Guide — Free, Official, Recognized Venues

All publication packages for ***Kestrel: A Lightweight Rust and Python Execution, Sandboxing, and Safety Runtime for Agentic Post-Training*** are pre-built in this directory:

- **Camera-Ready PDF (IEEEtran, Times New Roman, 7 pages):** `paper/Kestrel_IEEE_Paper.pdf`
- **arXiv AutoTeX Bundle (verified standalone `.tex` + `.bbl` + vector PDFs):** `paper/kestrel_arxiv_submission.tar.gz`
- **Editable Word Manuscript:** `paper/Kestrel_IEEE_Paper.docx`
- **Repository Citation Metadata:** `CITATION.cff` and `.zenodo.json`

---

## Copy-Paste Metadata (for Zenodo, OSF Preprints, and arXiv)

- **Title:** `Kestrel: A Lightweight Rust and Python Execution, Sandboxing, and Safety Runtime for Agentic Post-Training`
- **Author:** `Rahul Chaube`
- **Affiliation:** `B.Tech, SRM Institute of Science and Technology, Chennai, Tamil Nadu, India`
- **Email:** `rc3649@srmist.edu.in`
- **License (Paper):** `CC BY 4.0` (or `arXiv perpetual non-exclusive license` for arXiv)
- **License (Code):** `Apache-2.0`
- **Keywords:** `Agentic Reinforcement Learning; Group Relative Policy Optimization (GRPO); Copy-on-Write Sandboxing; Linux OverlayFS; Seccomp-BPF; Training-Inference Mismatch; Post-Training Systems`
- **Primary arXiv Category:** `cs.DC` (Distributed, Parallel, and Cluster Computing) or `cs.LG` (Machine Learning)
- **Cross-list Categories:** `cs.LG`, `cs.SE` (Software Engineering), `cs.OS` (Operating Systems)
- **Abstract:**
  > Agentic reinforcement learning (RL) post-training—particularly Group Relative Policy Optimization (GRPO) over multi-turn software engineering and tool-use environments—is increasingly bounded by systems runtime overhead rather than accelerator arithmetic. Conventional training pipelines combine heavyweight container resets, Python-level actor queues, and unverified quantization configurations, wasting 70%–90% of step wall-clock time on environment initialization while exposing runs to silent training collapse from loss-mask leakage and trainer–rollout numerical divergence. We present Kestrel, an open-source, trainer-agnostic execution, sandboxing, and safety runtime packaged as a single 5.1 MB compiled Rust binary paired with a zero-bloat Python SDK. Kestrel introduces three tightly coupled runtime primitives: (1) an unprivileged Linux kernel Copy-on-Write (CoW) snapshot-fork engine built on user/mount namespaces, private tmpfs-backed OverlayFS, per-execution read-only bind-mounted hidden evaluation harnesses, network/PID isolation, and Seccomp-BPF filtering, supporting sub-millisecond batch forking and stacked mid-trajectory tree branching; (2) a pre-flight and live zero-collapse safety shield combining multi-turn token loss-mask auditing, IEEE BF16/FP8/NVFP4 per-layer KL compilation, adversarial exploit probing, Schulman k3 KL tracking, and Brownfield Canary automatic checkpoint rollback; and (3) a zero-GIL Rust Radix Prefix-Tree session router with elastic spot-node preemption failover, adaptive straggler cutting, and five-stage bottleneck auto-tuning. Evaluated live on Linux 6.18, Kestrel forks 16 isolated 2,000-file repository sandboxes in 1.96 ms (0.123 ms/fork, a 2,390.6x speedup over full directory copies), scales to G=64 rollouts in 6.30 ms, eliminates 66.7% of redundant prefix turns under mid-trajectory Tree-GRPO, catches 10/10 synthetic masking, mismatch, and escape faults in 1.50 s, and routes multi-turn sessions in 7.1–8.9 us with up to 99.9% KV-prefix cache hit rate across mid-run spot-node evictions.

---

## Step 1 (Today, 2 Minutes, Instant Official DOI): Zenodo (CERN / OpenAIRE)

1. Go to **https://zenodo.org** and sign in with your **GitHub** (or **ORCID**) account.
2. Click **New upload** → upload `paper/Kestrel_IEEE_Paper.pdf`.
3. Under **DOI**, choose **"No, I need one"** (Zenodo immediately mints a permanent DataCite DOI: `10.5281/zenodo.XXXXXXX`).
4. Set **Resource type** → `Publication / Preprint`, paste the metadata above, link `https://github.com/Rahulchaube1/Kestrel` under Related Works, select **CC BY 4.0**, and click **Publish**.
5. *(Bonus — Automatic Code DOI):* Go to **https://zenodo.org/account/settings/github/**, toggle **ON** for `Rahulchaube1/Kestrel`, and create a new GitHub Release (e.g., `v0.1.1`) — Zenodo automatically archives your code using `.zenodo.json` and issues a permanent software DOI.

---

## Step 2 (Today, 3 Minutes, Extra Indexing): OSF Preprints

1. Go to **https://osf.io/preprints** and sign in with **ORCID** or create a free account.
2. Click **Add a Preprint** → upload `paper/Kestrel_IEEE_Paper.pdf`.
3. Paste the Title, Abstract, Keywords, and link your GitHub repository (`https://github.com/Rahulchaube1/Kestrel`) as supplemental materials.
4. Submit — once cleared by OSF moderation, it receives a permanent DOI and is indexed in **Google Scholar**, **Web of Science Preprint Citation Index**, and **OpenAlex**.

---

## Step 3 (Gold Standard for AI/Systems): arXiv + Hugging Face Daily Papers

1. Create/log into your account at **https://arxiv.org** using `rc3649@srmist.edu.in` and link your **ORCID**.
2. Start a submission under `cs.DC` (cross-list `cs.LG`, `cs.SE`) and upload **`paper/kestrel_arxiv_submission.tar.gz`** directly (already includes compiled `.bbl` + vector PDF figures — verified to compile cleanly on arXiv AutoTeX).
3. If arXiv asks for a 1-time endorsement (required for first-time submitters under arXiv's 2026 policy), send your endorsement code to a faculty advisor at SRM or a researcher who has published in `cs.DC`/`cs.LG`:

```text
Subject: Request for arXiv cs.DC / cs.LG Endorsement — Systems Paper on Agentic RL Runtime (Kestrel)

Dear Prof. [Name],

I am Rahul Chaube, a B.Tech student at SRM Institute of Science and Technology (rc3649@srmist.edu.in). I have developed an open-source Rust and Python execution, sandboxing, and safety runtime for agentic reinforcement learning (Kestrel) and written a 7-page systems paper with reproducible Linux/Colab benchmarks.

Because this is my first submission to arXiv under cs.DC/cs.LG, arXiv requires a one-time endorsement confirming the paper is topically appropriate for the category.

- Paper PDF: https://rahulchaube1.github.io/Kestrel/Kestrel_IEEE_Paper.pdf
- Open-Source Code & Reproducible Study: https://github.com/Rahulchaube1/Kestrel
- arXiv Endorsement Link: [paste arXiv link]
- Endorsement Code: [paste 6-character code]

Thank you very much for your time and consideration.

Best regards,
Rahul Chaube
B.Tech, SRM Institute of Science and Technology, Chennai
rc3649@srmist.edu.in
```

4. Once your arXiv ID (`arXiv:2612.XXXXX`) is live, claim it at **https://huggingface.co/papers** (link your `huggingface.co/oncody` account and GitHub repo) for immediate AI research community visibility.

---

## Step 4 (100% Free Peer-Reviewed Journals — $0 APC)

- **TMLR (Transactions on Machine Learning Research — `https://jmlr.org/tmlr`):** $0 fees, rolling submissions via OpenReview, top-tier peer-reviewed ML journal. *(Requires double-blind anonymization, TMLR LaTeX style, and ideally real GPU GRPO fine-tuning curves on a 7B/8B model.)*
- **JMLR MLOSS Track (`https://jmlr.org/mloss`):** $0 fees, top peer-reviewed Machine Learning Open Source Software track.
- **JOSS (Journal of Open Source Software — `https://joss.theoj.org`):** $0 fees, Crossref DOI, open GitHub peer review. *(Note: JOSS requires ≥ 6 months of public repo history and demonstrated research usage — keep shipping Kestrel releases and submit after 6 months!)*
- **IEEE TechRxiv (`https://www.techrxiv.org`):** IEEE's official free preprint server (temporarily paused for a platform migration as of Dec 2026 — monitor for reopening).
