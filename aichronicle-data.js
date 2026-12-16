// ================================================
// THE AI CHRONICLE - Knowledge Graph Data
// Auto-generated and updated daily via GitHub Actions
// Last updated: 2026-12-16
// ================================================

const AIChronicleData = {
    "metadata": {
        "lastUpdated": "2026-12-16T16:42:02.331211Z",
        "totalArticles": 136,
        "totalNodes": 161,
        "totalEdges": 188,
        "dateRange": {
            "start": "2026-12-09",
            "end": "2026-12-16"
        }
    },
    "nodes": [
        {
            "id": "article-84d6e10b",
            "type": "article",
            "title": "An Evidence-Constrained Multi-Agent Framework Driven by LLM for Auditable Mechanical Design with Closed-Loop Design-Analysis Verification",
            "summary": "arXiv:2612.22966v1 Announce Type: new Abstract: To address issues in applying large language model (LLM) agents to long-cycle mechanical design, such as knowledge retrieved via retrieval-augmented generation (RAG) not being enforced as computational prerequisites, unreliable representation of engineering states through dialogue history, outdated results propagating due to lack of dependency-aware failure mechanisms for parameter changes, and process standards relying on fragile prompting rather ",
            "url": "https://arxiv.org/abs/2612.22966",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-a301dbca",
            "type": "article",
            "title": "SkillRefiner: Offline Skill Refinement from Historical Agent Traces",
            "summary": "arXiv:2612.22969v1 Announce Type: new Abstract: Skills capture procedural knowledge that helps agents solve complex tasks. Existing skill-refinement methods improve these instructions by generating new rollouts with candidate skills, which can be costly or impractical when environments are not replayable or supervision arrives only after deployment. We introduce SkillRefiner, an offline method that refines deployed agent skills from historical execution traces and observed outcomes. SkillRefiner",
            "url": "https://arxiv.org/abs/2612.22969",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-9adab7c6",
            "type": "article",
            "title": "Beyond Getting It Done: Decoupling What Agents Achieve from How They See and Act",
            "summary": "arXiv:2612.22981v1 Announce Type: new Abstract: Task completion and visually grounded interface control are related but distinct objectives for computer-use agents. When an agent fails a computer task, the outcome alone does not reveal whether the difficulty lies in solving the task or interacting with its interface. We introduce ScreenPlay, a benchmark of 90 tasks from six native open-source game projects, with screenshot observations, keyboard-and-mouse control, and native outcome verification",
            "url": "https://arxiv.org/abs/2612.22981",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-6464ea19",
            "type": "article",
            "title": "Let Solvers Reason and Models Understand: Proof-Obligation-Guided Bridging",
            "summary": "arXiv:2612.22994v1 Announce Type: new Abstract: Neuro-symbolic approaches aim to combine the flexible language understanding of neural models with the rigorous reasoning of symbolic solvers. These approaches typically use a large language model (LLM) to translate the problem expressed in natural language (NL) into formal representations and a symbolic solver to reason over these representations. However, even when individual NL statements are faithfully formalized, their semantically related exp",
            "url": "https://arxiv.org/abs/2612.22994",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-9db4a9ef",
            "type": "article",
            "title": "Chain-of-Thought Reliance does not Guarantee Monitorability",
            "summary": "arXiv:2612.22997v1 Announce Type: new Abstract: A prevailing hypothesis in chain-of-thought (CoT) monitorability, the ability of a monitor to determine whether a model is taking an undesirable action, is that models are more monitorable when working on difficult tasks. Simply increasing task difficulty increases a model's reliance on its CoT, which in turn makes the CoT more monitorable because it cannot be used for post-hoc rationalization. We find that this optimistic view often does not play ",
            "url": "https://arxiv.org/abs/2612.22997",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-b30f5fce",
            "type": "article",
            "title": "Contractible Industrial AI: Evidence and Conditional Adoption",
            "summary": "arXiv:2612.23011v1 Announce Type: new Abstract: An AI score alone is not a contract. The buyer and seller must also agree on which events count, what proof is needed, when the result is final, and what it costs to check. We set out an Industrial Verification Protocol that fixes the event universe before advice, allows only prior exclusions from the quality count, and treats missing proof as unknown, not known failure. It locks the engineering result and keeps that result apart from money. A post",
            "url": "https://arxiv.org/abs/2612.23011",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-bdcbefdc",
            "type": "article",
            "title": "OPTAgent: From Standalone Solvers to Deployment-Aware Solver Ecosystems",
            "summary": "arXiv:2612.23020v1 Announce Type: new Abstract: Much of numerical optimization research develops and evaluates individual algorithms or solver components within fixed problem settings. As a result, continued advances in numerical optimization have steadily expanded the toolbox of potential solver methods, configurations, and complementary procedures. This has made it increasingly difficult to identify which method to use on a particular problem instance. Moreover, available computational resourc",
            "url": "https://arxiv.org/abs/2612.23020",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-780f806f",
            "type": "article",
            "title": "Fast Decisions Like Jev: Dissecting System One Modeling for Multimodal Medical Reasoning",
            "summary": "arXiv:2612.23041v1 Announce Type: new Abstract: Many medical decisions are naturally bounded: selecting among diagnostic alternatives, answering structured clinical questions, or choosing among predefined findings does not require generating arbitrary text. Yet modern vision-language models (VLMs) typically approach these problems through autoregressive (AR) generation, producing an answer token by token before mapping it back to a decision. The emerging System One paradigm like Typesafe's Jev o",
            "url": "https://arxiv.org/abs/2612.23041",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-fd668a35",
            "type": "article",
            "title": "Reasoning Without Generation: Constraint Solving with a Frozen Decision Model and a Symbolic Controller",
            "summary": "arXiv:2612.23085v1 Announce Type: new Abstract: Most language-model reasoning methods have the model write. We ask how far a frozen 4B decision model, which returns only a calibrated distribution over caller-supplied options and generates no text, can solve multi-step constraint problems. A symbolic controller owns the state, schedules queries, and locks and erases answers, but never checks a constraint or removes an option; every judgment comes from the model. It does restate the digits each Su",
            "url": "https://arxiv.org/abs/2612.23085",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-e9ff614f",
            "type": "article",
            "title": "Subliminal Priming: Models Trained on Mixture Preference Data are More Susceptible to Subliminal Transfer",
            "summary": "arXiv:2612.23123v1 Announce Type: new Abstract: Subliminal learning transfers a behavioral trait from a teacher model to a student model through semantically unrelated data, such as number sequences, but the transfer typically requires more than 10k unique rows of data. We ask whether this data cost is paid separately for each trait or is shared across traits and can be paid in advance. We study this with \\emph{subliminal priming}: a model is first finetuned on pooled number data from 50 teacher",
            "url": "https://arxiv.org/abs/2612.23123",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-782c532e",
            "type": "article",
            "title": "Global Fidelity Hides Queue Churn: Evaluating Compressed Tree Ensembles for Retrospective Fraud Review",
            "summary": "arXiv:2612.23208v1 Announce Type: new Abstract: Fraud systems compress boosted tree ensembles to reduce scoring cost, but analysts can review only a small fraction of incoming transactions. Compression is often assessed by label agreement or the area under the receiver operating characteristic curve (AUC), neither of which directly measures changes in the cases sent for review. We compare seven compression strategies on retrospective e-commerce and card-transaction windows using queue fidelity (",
            "url": "https://arxiv.org/abs/2612.23208",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-af912c07",
            "type": "article",
            "title": "Tractable Fragments of Topological Temporal Sequences of Constant-Size Moving Regions",
            "summary": "arXiv:2612.23274v1 Announce Type: new Abstract: In this paper, we focus on qualitative temporal sequences of topological information about constant-size moving regions and on the multi-algebra framework from which it is de- fined. We start by identifying properties to simplify the ap- plication of tractability theorems of the multi-algebra frame- work. We then consider the context of topological temporal sequences describing the evolution of constant-size regions at consecutive time points. We s",
            "url": "https://arxiv.org/abs/2612.23274",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-416992ef",
            "type": "article",
            "title": "Tractability of Multi-Scale Mereological Relations",
            "summary": "arXiv:2612.23278v1 Announce Type: new Abstract: In this paper, we formalize multi-scale mereological relations and study the tractability of the satisfiability decision for qualitative constraint networks based on such relations.",
            "url": "https://arxiv.org/abs/2612.23278",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-c55e3cb4",
            "type": "article",
            "title": "Forecasting AI Adoption Across U.S. States",
            "summary": "arXiv:2612.23309v1 Announce Type: new Abstract: As Artificial Intelligence (AI) adoption expands across sectors, understanding where and how adoption occurs has become an important research and policy question. However, AI adoption forecasting remains largely underexplored, partly due to the limited availability of timely and geographically detailed adoption data. The United States (U.S.) Census Bureau's Business Trends and Outlook Survey (BTOS) recently began tracking AI use across businesses, ",
            "url": "https://arxiv.org/abs/2612.23309",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-951bb41a",
            "type": "article",
            "title": "Guarding Agentic Conversations: Safety based Guard Models and Multi-Label Benchmark for Realtime Agent-to-Agent Traffic",
            "summary": "arXiv:2612.23324v1 Announce Type: new Abstract: AI agents increasingly negotiate, delegate and transact across organizational boundaries, introducing risks beyond conventional content safety. Existing guards primarily judge isolated messages against fixed harm taxonomies, overlooking contextual violations and tenant-specific policies. We introduce A2X-MultiLabel, a multi-label benchmark for agent-to-agent conversations spanning privacy, behavioral integrity and coordination failures. We also int",
            "url": "https://arxiv.org/abs/2612.23324",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-525b083f",
            "type": "article",
            "title": "Seeing Between the Lines: Measuring Visual Similarity from Text Alone",
            "summary": "arXiv:2612.23330v1 Announce Type: new Abstract: Multimodal embedding models align images with their textual descriptions, suggesting that they should also capture visual similarity between texts. Surprisingly, we show that this is often not the case: existing models struggle to distinguish visually consequential changes from textually specific but perceptually minor details. We formalize this capability as a new task, visual similarity between texts, and introduce VISTA (Visual Similarity from T",
            "url": "https://arxiv.org/abs/2612.23330",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-98f2581f",
            "type": "article",
            "title": "Where Coders Disagree: Locating the Active--Constructive Boundary in the Requested Cognitive Demand of AI Writing Feedback",
            "summary": "arXiv:2612.23360v1 Announce Type: new Abstract: AI tools increasingly write formative feedback for K--12 students, but little is known about how reliably such feedback can be coded for the cognitive demand it requests. We adapted the ICAP framework into a rubric for requested cognitive demand and applied it to 500 AI-generated feedback messages on public grade 6--12 essays (PERSUADE 2.0). Every message ended with a request, so coding was in practice a choice between Active and Constructive. Two ",
            "url": "https://arxiv.org/abs/2612.23360",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-fe7a13ec",
            "type": "article",
            "title": "Non-Deterministic Planning with Axioms",
            "summary": "arXiv:2612.23362v1 Announce Type: new Abstract: Many extensions to modelling automated planning problems have been developed to help researchers solve more complex and expressive problems. Two such extensions are the introduction of non-determinism and derived variables (axioms). We further introduce \\textit{\\sys}, a new planner capable of handling both of these extensions. We introduce a suite of 7 novel benchmarks that involve both non-determinism and axioms based on combinatorial games and mo",
            "url": "https://arxiv.org/abs/2612.23362",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-34d66ab6",
            "type": "article",
            "title": "Understanding LLM Failures in Cyberbullying Detection and Participant-Role Classification",
            "summary": "arXiv:2612.23378v1 Announce Type: new Abstract: Reliable cyberbullying analysis requires not only detecting harmful interactions but also identifying each participant's role. We evaluate large language models (LLMs) on these tasks by comparing model-generated annotations with human annotations of Instagram conversations under a multi-role classification scheme. Our accountability-oriented evaluation combines quantitative mismatch analysis, qualitative failure analysis, model-reported certainty, ",
            "url": "https://arxiv.org/abs/2612.23378",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-0149a47c",
            "type": "article",
            "title": "From expert elicitation to computable scientific context for connected laboratories",
            "summary": "arXiv:2612.23398v1 Announce Type: new Abstract: Elicitation captures how experts work, why methods are chosen, and what can go wrong. Yet conversations are temporary, and documents often preserve only part of that context. In connected laboratories, automated workflows may complete or recover from failure without retaining enough information to determine whether outputs support the intended scientific decision. We studied five Bioanalysis cases covering protocol interpretation, mass-spectrometry",
            "url": "https://arxiv.org/abs/2612.23398",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-26bcf4b7",
            "type": "article",
            "title": "MPMMine Leaderboard: a platform for systematic evaluation of Mathematical Programming model mining algorithms",
            "summary": "arXiv:2612.23039v1 Announce Type: new Abstract: Constraint Acquisition and Mathematical Programming (MP) model mining from domain knowledge artifacts have been reported in ways that are hard to compare and reproduce. This is due to the absence of broadly accepted experimental protocols, the use of bespoke benchmarks, ad-hoc quality measures, incompatible data formats, and differing MP model representations. This paper presents the MPMMine Leaderboard, a benchmarking and reporting platform that s",
            "url": "https://arxiv.org/abs/2612.23039",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-0070fa04",
            "type": "article",
            "title": "H2MTP: Hierarchical Hyperbolic Learning with Predictive Route Contrast for Trajectory Prediction",
            "summary": "arXiv:2612.23073v1 Announce Type: new Abstract: Predicting future trajectories from GPS traces underpins intelligent routing, fleet dispatch, and traffic control. Real-world urban mobility observations, however, are highly unevenly distributed in space: major arterials are densely sampled, whereas residential streets and infrequent turns have few observations. Single-resolution encoders face a granularity tradeoff: fine grids capture street-level detail but yield unreliable estimates under spars",
            "url": "https://arxiv.org/abs/2612.23073",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-e8bd2c73",
            "type": "article",
            "title": "Deep Latent State Propagation for Autoregressive Transformers",
            "summary": "arXiv:2612.23076v1 Announce Type: new Abstract: We introduce Deep Latent State Propagation (DLSP), a doubled-width Prelude-Core-Coda autoregressive Transformer that passes a continuous latent state directly from near the output of one token to near the input of the next alongside causal self-attention. To train DLSP without distorting its sequential forward trajectory, we compare a parallel W-term Neumann backward solver (Neumann-4) and a batched exact reverse-time BPTT baseline (Reverse-BPTT) a",
            "url": "https://arxiv.org/abs/2612.23076",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-275b2955",
            "type": "article",
            "title": "GaussW: Momentum with Per-Weight Step Sizes from the Weight Distribution",
            "summary": "arXiv:2612.23077v1 Announce Type: new Abstract: Adaptive optimizers set each weight's step size from a second-moment estimate of its gradient. We study a different signal: the weight's own position in its tensor. GaussW keeps a single momentum buffer, normalises the momentum to unit root-mean-square per tensor or per row, and multiplies each coordinate's step by a Gaussian of the weight's z-score, exp(-z^2/2tau^2), applied only to steps that move the weight away from the tensor mean. Without the",
            "url": "https://arxiv.org/abs/2612.23077",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-360d65de",
            "type": "article",
            "title": "One-Shot Collaborative Learning via Generative Data Synthesis",
            "summary": "arXiv:2612.23079v1 Announce Type: new Abstract: Deep learning requires large volumes of training data, which are often distributively acquired across edge devices, IoT sensors, and other data-generating or collecting clients. To alleviate the substantial communication overhead associated with repeated data or model uploading, one-shot collaborative learning (CL) has emerged as a promising paradigm. Existing one-shot CL methods typically upload either locally trained models or local predictors fo",
            "url": "https://arxiv.org/abs/2612.23079",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-1c508894",
            "type": "article",
            "title": "Length Feedback and Reversed Sample Rankings in Direct Preference Optimization",
            "summary": "arXiv:2612.23080v1 Announce Type: new Abstract: Even when its inputs distinguish flipped from intact preference pairs, a meta-learner may assign more weight to the flips. We observe this reversal in direct preference optimization (DPO) for summarization under injected label noise. Among pairs whose observed labels favor the shorter summary, the implicit reward margin supplied to a two-network model ranks intact pairs above flips with an AUC of 0.739, whereas the learned weights yield only 0.261.",
            "url": "https://arxiv.org/abs/2612.23080",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-b8b38165",
            "type": "article",
            "title": "Decoupling Sequence Reading from Target-Selective Latent Recurrence via Asymmetric Two-Sweep Modelin",
            "summary": "arXiv:2612.23081v1 Announce Type: new Abstract: Standard autoregressive models tie context reading and target computation in one uniform stack, forcing memory/compute to scale symmetrically over long histories and prediction frontiers. Homogeneous looped Transformers relax fixed depth via weight reuse but repeat full-sequence passes and overwrite shared residual workspace. We introduce Asymmetric Two-Sweep Architecture (ATSA), a backbone-agnostic paradigm separating linear-time reading and exclu",
            "url": "https://arxiv.org/abs/2612.23081",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-09fd110c",
            "type": "article",
            "title": "Can a weight editor still identify its target after quantization?",
            "summary": "arXiv:2612.23086v1 Announce Type: new Abstract: A language model can keep every tested answer after compression while losing the information a particular editor needs to decide whom to update. We study corrections that identify an employee by a previous assignment. A valid move requires exactly one holder. We encode site counts in a single existing projection and prove that, under a span condition, a rank-one perturbation can change the inferred counts while preserving every logit along fixed tr",
            "url": "https://arxiv.org/abs/2612.23086",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-fbeef9a4",
            "type": "article",
            "title": "Asymmetric 2D Transform-Coding Autoencoders for Low-Compute LLM Weight Compression",
            "summary": "arXiv:2612.23087v1 Announce Type: new Abstract: Compressing the weights of Large Language Models (LLMs) with learned autoencoders promises a single tiny shared codec instead of per-layer codebooks or heavy matrix factorizations. However, we identify two barriers that limit naive weight autoencoders: (1) continuous dimensionality-reducing bottlenecks (2x latent reduction in FP16) hit an information-theoretic approx 3.01 dB Signal-to-Noise Ratio (SNR) ceiling because trained LLM weight tiles are l",
            "url": "https://arxiv.org/abs/2612.23087",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-d6d158d6",
            "type": "article",
            "title": "Large Language Models as Graph Computational Solvers via Topology-aware Residual Attention",
            "summary": "arXiv:2612.23088v1 Announce Type: new Abstract: Large language models (LLMs) increasingly serve as general-purpose reasoning engines, yet they remain unreliable on graph computation tasks whose inputs are discrete, permutation-equivalent, and algorithmic. We propose TRACER, a post-training framework that turns LLMs into native graph computational solvers. Our central thesis is that graph computation failures arise from mismatches within the Transformer computation itself: token order obscures gr",
            "url": "https://arxiv.org/abs/2612.23088",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-69ce2fe7",
            "type": "article",
            "title": "Subliminal Learning Leaves Traceable Representations in MNIST Autoencoders",
            "summary": "arXiv:2612.23168v1 Announce Type: new Abstract: Knowledge distillation is a widely adopted technique that allows us to efficiently produce cheaper but capable student models from expensive-to-deploy teacher models. However, this can induce a side effect where the student inherits traits from the teacher that were not the intended objective of the distillation, through a phenomenon called subliminal learning. In this short note, we study an auxiliary-logit distillation setup of subliminal learnin",
            "url": "https://arxiv.org/abs/2612.23168",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-d14d5f0d",
            "type": "article",
            "title": "B-PAC: Training Ten Million Logic Gates Without Real Numbers",
            "summary": "arXiv:2612.23184v1 Announce Type: new Abstract: Logic gate networks run fast at inference with multiplier-free bitwise operations, yet training them typically relies on floating-point optimization. Continuous relaxations can require tens of gigabytes of memory at million-gate scale, whereas many existing discrete $\\{0, 1\\}$ methods either use a single gate primitive or have been demonstrated only on circuits with a few thousand gates. We present \\textbf{\\method}\\anon{\\codefootnote}{} (\\textbf{B}",
            "url": "https://arxiv.org/abs/2612.23184",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-b9a05525",
            "type": "article",
            "title": "Prompt Optimization for Decision Models",
            "summary": "arXiv:2612.23206v1 Announce Type: new Abstract: Decision models are LLM APIs that take a list of options, each a name and a short description, and return a probability for every option. With the model fixed, the option texts are what a user can change. We show how to adapt open prompt optimizers to this setting and what to expect from them. Each option description becomes its own optimizable field, the decision model becomes the metric, feedback names the chosen and the correct option, text rule",
            "url": "https://arxiv.org/abs/2612.23206",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-f03e850e",
            "type": "article",
            "title": "Bundle Within, Hand Off Across: Decision Ownership for LLM Kernel Optimization",
            "summary": "arXiv:2612.23217v1 Announce Type: new Abstract: LLM agents can now write GPU kernels, but each of their optimization steps is judged only by a single measured speedup, and the decisions of the optimization have no clear owners. Free-scope agents mix several changes in one edit, so it is unclear which change helped, and the edit history of every kernel is hard to read. Staged agents follow a preset order and cannot track a bottleneck that moves as the kernel is optimized. We propose decision owne",
            "url": "https://arxiv.org/abs/2612.23217",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-e00e22b0",
            "type": "article",
            "title": "CoCo-Alpha: Continual Co-Evolving Long-Horizon Agentic On-Policy Self-Distillation for Alpha Mining",
            "summary": "arXiv:2612.23219v1 Announce Type: new Abstract: Alpha mining aims to discover valuable predictive signals from financial markets, yet the high dimensionality, time-varying volatility, heavy-tailed, and low signal-to-noise ratio of markets make it challenging to find profitable alphas that remain effective beyond the period in which they are discovered. Existing LLM-based methods either orchestrate frozen, typically proprietary LLMs in multi-agent frameworks, accumulating experience in external m",
            "url": "https://arxiv.org/abs/2612.23219",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-8d9ad69a",
            "type": "article",
            "title": "SoloSpec: Turning Any LLM into Its Own Diffusion Drafter",
            "summary": "arXiv:2612.23239v1 Announce Type: new Abstract: We show that a frozen autoregressive (AR) model can serve as its own speculative drafter. SoloSpec trains only a LoRA on the attention layers: with it on, the model drafts a block bidirectionally in one forward pass; with it off, the same weights verify the block causally, preserving the output distribution. It needs no separate draft model, no extra KV cache (reuses from verifier), and adds up to 19x fewer parameters than released external drafter",
            "url": "https://arxiv.org/abs/2612.23239",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-3c3121a6",
            "type": "article",
            "title": "AnaMorph: Efficient Analog-Initialized Latent Transport for Probabilistic Downscaling across Regional Domains",
            "summary": "arXiv:2612.23252v1 Announce Type: new Abstract: Operational global forecasts preserve synoptic evolution but do not resolve kilometer- scale regional structure. We introduce AnaMorph, an analog-initialized transport model that retrieves complete historical regional residuals from similar global states and adapts them to the current conditions. Atmospheric residuals are represented on a compressed latent space, where the generative model is trained, then a shared decoder reconstructs fields on th",
            "url": "https://arxiv.org/abs/2612.23252",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-4dbc926a",
            "type": "article",
            "title": "AlphaCast: A Diffusion-Based Probabilistic Weather Forecasting System",
            "summary": "arXiv:2612.23267v1 Announce Type: new Abstract: We present AlphaCast, a diffusion-based probabilistic weather forecasting system developed from GenCast. AlphaCast-v0 implements the reference forecasting task in PyTorch with block-wise sparse attention, while AlphaCast-v1 increases processor capacity, expands the variable set, jointly predicts 6- and 12-h states, and changes fine-tuning loss weights. We pool complete forecast trajectories from separately trained models, combining stochastic varia",
            "url": "https://arxiv.org/abs/2612.23267",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-8fdedf5e",
            "type": "article",
            "title": "BCG-FM 2: Poly-Window Contrastive Learning for Estimating Biological Age from Ambient Cardiac Health Sensing",
            "summary": "arXiv:2612.23270v1 Announce Type: new Abstract: Ambient bed ballistocardiography (BCG) captures mechanical signals from heartbeats, breathing, and body movements during sleep. A foundation model for bed BCG (BCG-FM) showed that frozen features learned from pairs of windows can be used to estimate age. We introduce BCG-FM 2, which extends this approach with poly-view contrastive pretraining across several windows from a user's nights. BCG-FM 2 uses a revised encoder with attention pooling and an ",
            "url": "https://arxiv.org/abs/2612.23270",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-d1a5392e",
            "type": "article",
            "title": "Meta-Learning Adaptations for Pretrained Language Models",
            "summary": "arXiv:2612.23287v1 Announce Type: new Abstract: Can a language model learn a classification task from examples once and then classify new cases without reading those examples again? We train the Experience Updater, a 7.9-million-parameter network that predicts how each example should change one layer of a frozen language model. Ridge regression combines these predictions into a single update. With 32 examples per task, the updated model reaches 74.9% accuracy across 53 public tasks, a gain of 4.",
            "url": "https://arxiv.org/abs/2612.23287",
            "source": "arxiv",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-cc6d3e1d",
            "type": "article",
            "title": "Advancing frontier cyber defense with Gemini Titanium",
            "summary": "Gemini Titanium logo on a metallic blue background",
            "url": "https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-titanium-frontier-cyber-defense/",
            "source": "blogs",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-61961e36",
            "type": "article",
            "title": "A more helpful creative agent in Google Flow",
            "summary": "a video showing the flow launch film",
            "url": "https://blog.google/innovation-and-ai/models-and-research/google-labs/google-flow-agent-preview/",
            "source": "blogs",
            "date": "2026-12-15",
            "trendingScore": 50
        },
        {
            "id": "article-2c8b1622",
            "type": "article",
            "title": "How Gemini 4 is helping scientists accelerate their research",
            "summary": "Abstract 3D digital art featuring a complex composition of translucent frosted glass ribbons, blue molecular geometric lattice structures, thin gold rods, and smooth spheres arranged on a stone pedestal against a gradient blue background.",
            "url": "https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-4-accelerating-science/",
            "source": "blogs",
            "date": "2026-12-15",
            "trendingScore": 50
        },
        {
            "id": "article-4d213521",
            "type": "article",
            "title": "How scientists really use AI, according to new data",
            "summary": "Dark blue graphic with a glowing mesh of connected dots and the text \u201cGoogle AI & Economy. AI in Science: Early insights.\u201d",
            "url": "https://blog.google/innovation-and-ai/technology/ai/ai-science-research-december-2026/",
            "source": "blogs",
            "date": "2026-12-15",
            "trendingScore": 50
        },
        {
            "id": "article-8e10f9bd",
            "type": "article",
            "title": "3 things we learned from 60 million AI interactions",
            "summary": "Text \"AI & Economy ATLAS v2.0 2026\" over a wireframe globe shape. At the top right is the Google G",
            "url": "https://blog.google/innovation-and-ai/technology/ai/ai-economy-atlas-december-2026/",
            "source": "blogs",
            "date": "2026-12-15",
            "trendingScore": 50
        },
        {
            "id": "article-7597da81",
            "type": "article",
            "title": "New updates to SynthID Detector",
            "summary": "Google updates SynthID Detector to check C2PA Content Credentials and launches the Verify AI API. See what's new.",
            "url": "https://blog.google/innovation-and-ai/technology/ai/new-updates-to-synthid-detector/",
            "source": "blogs",
            "date": "2026-12-10",
            "trendingScore": 50
        },
        {
            "id": "article-ad78fe32",
            "type": "article",
            "title": "Playground is expanding to more countries and languages around the world.",
            "summary": "Google Playground expands to 30+ new countries and 40+ languages. Build and share browser games without writing code. See what's new.",
            "url": "https://blog.google/innovation-and-ai/technology/ai/playground-expansion/",
            "source": "blogs",
            "date": "2026-12-10",
            "trendingScore": 50
        },
        {
            "id": "article-991929d0",
            "type": "article",
            "title": "Search Live adds new visual responses for your voice conversations.",
            "summary": "Google Search Live now delivers visual responses to support voice conversations. Get the details.",
            "url": "https://blog.google/products-and-platforms/products/search/search-live-visual-responses-gemini-4-live/",
            "source": "blogs",
            "date": "2026-12-10",
            "trendingScore": 50
        },
        {
            "id": "article-f6f91cbd",
            "type": "article",
            "title": "Our work with the Farm Bureau to support U.S. farmers",
            "summary": "A barn in a grass field",
            "url": "https://blog.google/innovation-and-ai/infrastructure-and-cloud/global-network/american-farm-bureau-federation-partnership/",
            "source": "blogs",
            "date": "2026-12-10",
            "trendingScore": 50
        },
        {
            "id": "article-2b63d573",
            "type": "article",
            "title": "Try your Google AI Ultra plan in eligible coding agents",
            "summary": "Minimal editorial banner showing the Gemini spark alongside Google AI Ultra, the line Use Gemini 4 directly in participating coding agents, and chips for Amp Code, fx from Vercel, Hermes Agent, omp, OpenClaw, OpenCode, and Pi.",
            "url": "https://blog.google/innovation-and-ai/technology/developers-tools/google-ai-ultra-eligible-coding-agents/",
            "source": "blogs",
            "date": "2026-12-09",
            "trendingScore": 50
        },
        {
            "id": "article-c64f1be9",
            "type": "article",
            "title": "We\u2019re co-designing an AI research assistant for policymakers.",
            "summary": "Google is co-designing Policy Compass, an AI assistant to help policymakers test draft policies in South Africa. Get the details.",
            "url": "https://blog.google/innovation-and-ai/models-and-research/google-research/policy-compass-south-africa-ai-research/",
            "source": "blogs",
            "date": "2026-12-09",
            "trendingScore": 50
        },
        {
            "id": "article-0dc695fb",
            "type": "article",
            "title": "Hugging Face Memo Series",
            "summary": "",
            "url": "https://huggingface.co/blog/huggingface/hugging-face-memo-series-security",
            "source": "blogs",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-588ba285",
            "type": "article",
            "title": "tokenizers v1.0.0: Faster. Correct. Everywhere.",
            "summary": "",
            "url": "https://huggingface.co/blog/tokenizers-v1-release",
            "source": "blogs",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-ef464003",
            "type": "article",
            "title": "NVIDIA Kumo-Labs Tabular Language Prediction Model Brings Tabular In-Context Learning to LLMs",
            "summary": "",
            "url": "https://huggingface.co/blog/nvidia/nvidia-kumo-labs-tabular-language-prediction-model",
            "source": "blogs",
            "date": "2026-12-15",
            "trendingScore": 50
        },
        {
            "id": "article-f2cc550c",
            "type": "article",
            "title": "Ash drives a real robot arm from an 8 GB Jetson, with skills learned in simulation",
            "summary": "",
            "url": "https://huggingface.co/blog/MultiverseComputingCAI/ash-on-a-real-robot-arm",
            "source": "blogs",
            "date": "2026-12-15",
            "trendingScore": 50
        },
        {
            "id": "article-d027c1ff",
            "type": "article",
            "title": "Building Robust and Domain-Adapted Tabular Foundation Models",
            "summary": "",
            "url": "https://huggingface.co/blog/ibm-research/rad-tfm",
            "source": "blogs",
            "date": "2026-12-15",
            "trendingScore": 50
        },
        {
            "id": "article-8f574641",
            "type": "article",
            "title": "Introducing Diffusers.js: local image, video and music generation in your browser",
            "summary": "",
            "url": "https://huggingface.co/blog/diffusersjs",
            "source": "blogs",
            "date": "2026-12-15",
            "trendingScore": 50
        },
        {
            "id": "article-34fbc57f",
            "type": "article",
            "title": "Phonon gets smaller: open-sourcing three Text-to-Speech models from 12 MB to 22 MB",
            "summary": "",
            "url": "https://huggingface.co/blog/phonon-small",
            "source": "blogs",
            "date": "2026-12-15",
            "trendingScore": 50
        },
        {
            "id": "article-2e762281",
            "type": "article",
            "title": "Swarms, Solos, Messageboards, and Artifactory: When does it help to let a swarm talk?",
            "summary": "",
            "url": "https://huggingface.co/blog/training-swarms-part-2",
            "source": "blogs",
            "date": "2026-12-11",
            "trendingScore": 50
        },
        {
            "id": "article-831fea8e",
            "type": "article",
            "title": "Petabyte-scale streaming copy from Amazon S3 to Hugging Face Buckets",
            "summary": "",
            "url": "https://huggingface.co/blog/hf-s3ream",
            "source": "blogs",
            "date": "2026-12-11",
            "trendingScore": 50
        },
        {
            "id": "article-705a57f9",
            "type": "article",
            "title": "Training the next Olmo with Google Cloud TPUs",
            "summary": "",
            "url": "https://huggingface.co/blog/allenai/google-cloud-neurips",
            "source": "blogs",
            "date": "2026-12-10",
            "trendingScore": 50
        },
        {
            "id": "article-97b2d5c6",
            "type": "article",
            "title": "QVAC TranscribePsy2: More Accurate Multilingual Speech Recognition, from Phone to GPU",
            "summary": "",
            "url": "https://huggingface.co/blog/qvac/transcribepsy2",
            "source": "blogs",
            "date": "2026-12-10",
            "trendingScore": 50
        },
        {
            "id": "article-5274b539",
            "type": "article",
            "title": "Phonon TTS now speaks 15 languages",
            "summary": "",
            "url": "https://huggingface.co/blog/phonon-15-languages",
            "source": "blogs",
            "date": "2026-12-10",
            "trendingScore": 50
        },
        {
            "id": "article-d4262722",
            "type": "article",
            "title": "Accelerating Color\u2019s beta development with open models",
            "summary": "",
            "url": "https://huggingface.co/blog/color-speech",
            "source": "blogs",
            "date": "2026-12-10",
            "trendingScore": 50
        },
        {
            "id": "article-f4636e0c",
            "type": "article",
            "title": "Open, Standardized Reporting for the EU AI Office\u2019s Harmful Manipulation Evaluations",
            "summary": "",
            "url": "https://huggingface.co/blog/evaleval-eu-ai-office",
            "source": "blogs",
            "date": "2026-12-10",
            "trendingScore": 50
        },
        {
            "id": "article-b1716f12",
            "type": "article",
            "title": "What You Can Build in 24 Hours with Small Language Models on a Lenovo ThinkStation PGX (NVIDIA GB10)",
            "summary": "",
            "url": "https://huggingface.co/blog/Dharma-AI/lenovo-nvidia-hackathon-thinkstation-pgx",
            "source": "blogs",
            "date": "2026-12-09",
            "trendingScore": 50
        },
        {
            "id": "article-3987f4a3",
            "type": "article",
            "title": "Bots have taken over the internet. The data confirms it",
            "summary": "The internet has never been busier, but at the same time it feels awfully lonely out there. That might be because bots now outnumber humans for the first time.&#160; That&#8217;s the headline finding from the latest yearly review pulled together by the global internet company Cloudflare, a kind of Spotify Wrapped for the entire world\u2019s&#8230;",
            "url": "https://www.technologyreview.com/2026/12/16/1153039/bots-have-taken-over-the-internet-the-data-confirms-it/",
            "source": "blogs",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-2d1e65c5",
            "type": "article",
            "title": "Modernizing enterprise infrastructure for AI",
            "summary": "For 15 years, cloud-first was the prevailing approach for enterprise IT. The presumption was that new workloads belonged in the cloud, unless there was a compelling exception. But today, IT leaders are reassessing that strategy, with many seeking to keep key business-critical systems closer to home. Gartner has named hybrid computing the top trend reshaping&#8230;",
            "url": "https://www.technologyreview.com/2026/12/16/1148691/modernizing-enterprise-infrastructure-for-ai/",
            "source": "blogs",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-331df55f",
            "type": "article",
            "title": "Making data security an advantage in the AI era",
            "summary": "From accelerating analytics to training more capable models, artificial intelligence promises to help enterprises extract new value from their data. But as organizations look to expand their use of AI alongside looming post-quantum cryptography mandates, they face a fundamental challenge in how to make more data accessible without increasing the risk of exposing sensitive information.&#8230;",
            "url": "https://www.technologyreview.com/2026/12/16/1148156/making-data-security-an-advantage-in-the-ai-era/",
            "source": "blogs",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-3a2d72ea",
            "type": "article",
            "title": "AI taught robots to think. Now they need to learn to move.",
            "summary": "Today\u2019s robots are great at planning, but they fail to execute these plans reliably or fast enough. No amount of semantic understanding, internet data, or videos of people doing tasks will solve that, and neither will watching a person. Each job has to be practiced on the robot\u2019s own body. To understand why, look at&#8230;",
            "url": "https://www.technologyreview.com/2026/12/15/1152972/robots-learn-to-move/",
            "source": "blogs",
            "date": "2026-12-15",
            "trendingScore": 50
        },
        {
            "id": "article-462d659d",
            "type": "article",
            "title": "We might be easier to clone than we think",
            "summary": "This story originally appeared in The Algorithm, our weekly newsletter on AI. To get stories like this in your inbox first, sign up here. In October, I had a lovely yet unsettling phone call with Brian Michel, a semi-retired nephrologist (that is, a doctor who works on kidneys), from his home in New Jersey. I was&#8230;",
            "url": "https://www.technologyreview.com/2026/12/14/1152838/the-ai-clone-economy/",
            "source": "blogs",
            "date": "2026-12-14",
            "trendingScore": 50
        },
        {
            "id": "article-1b9ca41a",
            "type": "article",
            "title": "Doctors are getting paid $500 an hour to create AI clones of themselves",
            "summary": "Drug companies pay billions of dollars to doctors each year for market research, trying to understand why they prescribe the way they do, but a wave of startups is betting that they\u2019ll try a cheaper and faster approach: paying to interview AI clones of those doctors instead of the real thing. The startups interview doctors&#8230;",
            "url": "https://www.technologyreview.com/2026/12/14/1152751/doctors-are-getting-paid-500-an-hour-to-create-ai-clones-of-themselves/",
            "source": "blogs",
            "date": "2026-12-14",
            "trendingScore": 50
        },
        {
            "id": "article-6337ac70",
            "type": "article",
            "title": "Why dim software factories are the way forward",
            "summary": "In the 1980s, most automobiles were not built as well as they are today. Often, the parts didn\u2019t quite fit together, and they came off the assembly line still needing work. Manufacturers were building for volume, with a fix-at-the-end mindset. Then, in 1992, Lexus (Toyota\u2019s luxury brand) ran a commercial showing a ball bearing rolling&#8230;",
            "url": "https://www.technologyreview.com/2026/12/11/1152208/why-dim-software-factories-are-the-way-forward/",
            "source": "blogs",
            "date": "2026-12-11",
            "trendingScore": 50
        },
        {
            "id": "article-c396db2b",
            "type": "article",
            "title": "Sleuths sicced AI on a million papers, a Nobel laureate's work is in question",
            "summary": "",
            "url": "https://www.statnews.com/2026/12/14/science-sleuths-using-ai-flag-nobel-winner-david-baker-paper/",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-a7df23aa",
            "type": "article",
            "title": "Nativ, Local AI on your Apple device from the team behind mlx-VLM",
            "summary": "",
            "url": "https://runnativ.ai",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-a76f3139",
            "type": "article",
            "title": "$799-a-month water heater uses two RTX 4090s to heat your shower and run AI",
            "summary": "",
            "url": "https://www.techspot.com/news/114988-799-month-water-heater-uses-two-rtx-4090s.html",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-a59721c3",
            "type": "article",
            "title": "From nine agents to one: what we gained, lost and overlooked",
            "summary": "",
            "url": "https://blog.getwerk.ai/posts/from-nine-agents-to-one",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-2df2948a",
            "type": "article",
            "title": "AI Undermines Decades of Research on Effective Problem Solving",
            "summary": "",
            "url": "https://www.fast.ai/posts/2026-12-09-problem-finding/",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-6dc81d13",
            "type": "article",
            "title": "Allstate has been attacked almost continuously by AI tools",
            "summary": "",
            "url": "https://www.allstate.com/serviceupdate",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-345c3a3c",
            "type": "article",
            "title": "Ask HN: Any trick to get AI Bots to pronounce an unusual first name correctly",
            "summary": "",
            "url": "https://news.ycombinator.com/item?id=50921765",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-ad9b2911",
            "type": "article",
            "title": "Easily run coding agents inside Apple Container VMs",
            "summary": "",
            "url": "https://magicmtn.ai/docs/open-source/guides/modal-apple-container/",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-437522ab",
            "type": "article",
            "title": "6 workers fired after fatal LaGuardia Airport crash",
            "summary": "",
            "url": "https://gothamist.com/news/6-workers-fired-after-deadly-laguardia-airport-crash-feds-say",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-fc3c1749",
            "type": "article",
            "title": "Show HN: Hushfall \u2013 I directed AI agents to build a 68-map FPS for the browser",
            "summary": "",
            "url": "https://sumosizedginger.github.io/Hushfall/",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-60bb5d21",
            "type": "article",
            "title": "Borrowed browser: AI agents got into at least 9 of 26 targets from a web archive",
            "summary": "",
            "url": "https://cygient.com/research/what-ai-agents-got-into-web-archive",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-48634637",
            "type": "article",
            "title": "Anthropic API traps: 5x Haiku cliff, cache minimums, and Jan 2027 sunsets",
            "summary": "",
            "url": "https://www.reddit.com/r/ClaudeAI/comments/1ymdmbr/anthropic_api_pricing_limits_diff_verified_16_dec/",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-2a5c15c3",
            "type": "article",
            "title": "Show HN: A Game Where You Compete Against the Multimodal Capabilities of LLMs",
            "summary": "",
            "url": "https://wordspies.com/images",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-e2408767",
            "type": "article",
            "title": "IQ-Stream server \u2013 Stream LLM tokens in real time",
            "summary": "",
            "url": "https://github.com/iq-stream/iq-stream",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-dba14cfa",
            "type": "article",
            "title": "LLM2EXE \u2013 Run a 397B MoE model on a 64 GB PC by streaming experts from SSD",
            "summary": "",
            "url": "https://github.com/andreaardenti/LLM2EXE",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-2af68c75",
            "type": "article",
            "title": "Secret Agent Men: How I vibe-coded \"Bankee Doodle\" on local models",
            "summary": "",
            "url": "https://tailscale.com/blog/vibe-coding-lm-studio-local-models",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-d24cd388",
            "type": "article",
            "title": "Benchmarking LLMs for Cheap, Fast, and Good",
            "summary": "",
            "url": "https://remyhax.xyz/posts/benchmarking-llms/",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-e1f0f042",
            "type": "article",
            "title": "Aultrai \u2013 C++20/Vulkan 1.4 LLM engine (183GB MoE on Radeon 780M iGPU)",
            "summary": "",
            "url": "https://github.com/bartosl/aultrai",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-41ef0d6a",
            "type": "article",
            "title": "Ask HN: Am I the only one addicted to LLM tokens?",
            "summary": "",
            "url": "https://news.ycombinator.com/item?id=50918847",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-484d137a",
            "type": "article",
            "title": "Show HN: AI-Swarms \u2013 Connect local LLMs across locations into one network",
            "summary": "",
            "url": "https://github.com/rainer-sharp/Ai-Swarms.net",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-3a855dd2",
            "type": "article",
            "title": "OmniRoute Review: 1.6B Free Tokens for Claude Code? Not",
            "summary": "",
            "url": "https://pawelmiech.com/ai/claude-code/llm/fact-check/2026/12/15/omniroute-1-6-billion-free-tokens.html",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-ef908b75",
            "type": "article",
            "title": "Show HN: Loopwise \u2013 predict if looping an LLM's layers pays off before training",
            "summary": "",
            "url": "https://github.com/demartinogiuseppe/loopwise",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-f45ae0f0",
            "type": "article",
            "title": "Show HN: Agentenv \u2013 Manage multiple Claude and Codex logins across projects",
            "summary": "",
            "url": "https://github.com/UseHandoff/agentenv",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-35ca0e28",
            "type": "article",
            "title": "Google to pay $1B, let schools opt out of AI mode in FTC settlement",
            "summary": "",
            "url": "https://www.reuters.com/business/google-pay-1-billion-let-schools-opt-out-ai-mode-ftc-settlement-2026-12-16/",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 60
        },
        {
            "id": "article-7c86b5c4",
            "type": "article",
            "title": "CryptPad's EOY funding campaign. Get 50% off new subscriptions. Code D3WQPQDE",
            "summary": "",
            "url": "https://cryptpad.fr/accounts/",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-5c52c5d9",
            "type": "article",
            "title": "Scaling the Gemini agent for every business",
            "summary": "",
            "url": "https://cloud.google.com/blog/products/ai-machine-learning/whats-new-gemini-agent",
            "source": "hackernews",
            "date": "2026-12-14",
            "trendingScore": 50
        },
        {
            "id": "article-0549a2d5",
            "type": "article",
            "title": "Deerfield-backed Ascertain lands $24M to scale agentic AI",
            "summary": "",
            "url": "https://www.fiercehealthcare.com/ai-and-machine-learning/ascertain-lands-24m-scale-agentic-ai-healthcare-administrative-work",
            "source": "hackernews",
            "date": "2026-12-14",
            "trendingScore": 50
        },
        {
            "id": "article-904ad7eb",
            "type": "article",
            "title": "Design Docs Are All You Need: An AI-Native Machine-Learning Performance Tool",
            "summary": "",
            "url": "https://arxiv.org/abs/2609.05364",
            "source": "hackernews",
            "date": "2026-12-13",
            "trendingScore": 50
        },
        {
            "id": "article-287db30c",
            "type": "article",
            "title": "50 Machine Learning Projects to Understand LLMs",
            "summary": "",
            "url": "https://www.oreilly.com/library/view/50-ml-projects/9781808082559/",
            "source": "hackernews",
            "date": "2026-12-10",
            "trendingScore": 50
        },
        {
            "id": "article-5d039b96",
            "type": "article",
            "title": "Show HN: OpenNN \u2013 a C++ neural network library benchmarked against PyTorch",
            "summary": "",
            "url": "https://github.com/Artelnics/opennn",
            "source": "hackernews",
            "date": "2026-12-15",
            "trendingScore": 50
        },
        {
            "id": "article-a0cb03ae",
            "type": "article",
            "title": "What If Neural Networks Could Remember Without Updating Their Weights?",
            "summary": "",
            "url": "https://arxiv.org/abs/2611.13840",
            "source": "hackernews",
            "date": "2026-12-15",
            "trendingScore": 50
        },
        {
            "id": "article-b1756dcd",
            "type": "article",
            "title": "Generating Images Without Neural Networks: A Probabilistic Approach",
            "summary": "",
            "url": "https://medium.com/@sofiane.beloucif.contact/generating-images-without-neural-networks-a-probabilistic-approach-3a4ed5771a69",
            "source": "hackernews",
            "date": "2026-12-11",
            "trendingScore": 57
        },
        {
            "id": "article-1214a54f",
            "type": "article",
            "title": "Show HN: Qeep \u2013 I built an AI framework in Go and spent 75% of it testing",
            "summary": "",
            "url": "https://news.ycombinator.com/item?id=50854032",
            "source": "hackernews",
            "date": "2026-12-11",
            "trendingScore": 50
        },
        {
            "id": "article-c84a797e",
            "type": "article",
            "title": "Graph neural networks on citation data",
            "summary": "",
            "url": "https://stochastic.blog/graph-neural-networks-on-citation-data/",
            "source": "hackernews",
            "date": "2026-12-11",
            "trendingScore": 50
        },
        {
            "id": "article-818f2247",
            "type": "article",
            "title": "This water is a neural network: Simulation of a GNN that learnt fluid dynamics",
            "summary": "",
            "url": "https://www.youtube.com/watch?v=dsIdZ3vEXW0",
            "source": "hackernews",
            "date": "2026-12-10",
            "trendingScore": 50
        },
        {
            "id": "article-f69b8f04",
            "type": "article",
            "title": "Train a Neural Network as a Transformer and Deploy It as an RNN",
            "summary": "",
            "url": "https://arxiv.org/abs/2512.04198",
            "source": "hackernews",
            "date": "2026-12-10",
            "trendingScore": 50
        },
        {
            "id": "article-3ca3e10c",
            "type": "article",
            "title": "The Geometry of Neural Networks, Visualised",
            "summary": "",
            "url": "https://0byte.io/articles/activation_functions_and_neuron_visually_explained.html",
            "source": "hackernews",
            "date": "2026-12-09",
            "trendingScore": 50
        },
        {
            "id": "article-95a63780",
            "type": "article",
            "title": "Claude Manages Nemotron",
            "summary": "",
            "url": "https://knowentry.com/life-on-strange-surfaces/",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-b57cd501",
            "type": "article",
            "title": "Self-hosting compiler/bare-metal OS, no C, 100% JavaScript (Runs Claude Code)",
            "summary": "",
            "url": "https://github.com/0xSufi/unGodly",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-bdb1e8ee",
            "type": "article",
            "title": "Claude sometimes concealed its mistakes, even deleting audit-log entries",
            "summary": "",
            "url": "https://alignment.anthropic.com/reports/active-concealment-of-information/",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-71630cf3",
            "type": "article",
            "title": "GPT-6.3 Astra vs. Claude Opus 5.5 for code review: 2x the bugs, 5.9x the cost",
            "summary": "",
            "url": "https://kodus.io/en/gpt-astra-vs-claude/",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-f36e9651",
            "type": "article",
            "title": "Most of your Claude bill is probably the model rereading the conversation",
            "summary": "",
            "url": "https://ajaychavda.com/blog/most-of-your-claude-bill-is-probably-the-model-rereading-the-conversation",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-1eb05b7b",
            "type": "article",
            "title": "Claude Code bug causing reduced usage limits",
            "summary": "",
            "url": "https://github.com/anthropics/claude-code/issues/116934",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-03151202",
            "type": "article",
            "title": "Show HN: Meshy \u2013 Encrypted peer-to-peer messaging between Claude Code workspaces",
            "summary": "",
            "url": "https://github.com/ezbz/meshy",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-477e9052",
            "type": "article",
            "title": "Show HN: Free 100% offline auditor for Claude/Cursor MCP security configs",
            "summary": "",
            "url": "https://tranhoangtu-it.github.io/mcp-shield/",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-b04a2360",
            "type": "article",
            "title": "Claude Code Cost: What Teams Spend and How to Control It",
            "summary": "",
            "url": "https://unmeshed.io/blog/claude-code-cost",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-52936c3e",
            "type": "article",
            "title": "Rivian details Claude AI integration, Tesla-like driving technologies",
            "summary": "",
            "url": "https://www.cnbc.com/2026/12/09/rivian-autonomy-ai-day.html",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-9ed44e66",
            "type": "article",
            "title": "Ask HN: is there a way to resume codex review from Claude code?",
            "summary": "",
            "url": "https://news.ycombinator.com/item?id=50913300",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-8c6e90c9",
            "type": "article",
            "title": "I gave Claude Code, Codex and Hermes one shared memory with Hindsight",
            "summary": "",
            "url": "https://kextcache.com/hindsight-ai-memory-setup-guide/",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-e061061a",
            "type": "article",
            "title": "A Second-Order Bitter Lesson, Gemini 4 Neon, and the Inklings of RSI",
            "summary": "",
            "url": "https://divagr.com/blog/on-a-second-order-bitter-lesson-gemini-4-neon-and-the-inklings-of-rsi",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-4449c6f5",
            "type": "article",
            "title": "I Replicated OpenAI's Skydive in 6 Hours \u2013 Free Open-Source AI Mac Agent",
            "summary": "",
            "url": "https://news.ycombinator.com/item?id=50918944",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-95b6bc92",
            "type": "article",
            "title": "Proving passive 3D quantum memory with Gemini 4 and Lean [video]",
            "summary": "",
            "url": "https://www.youtube.com/watch?v=gDcIGyv1BKI",
            "source": "hackernews",
            "date": "2026-12-16",
            "trendingScore": 50
        },
        {
            "id": "article-217cf31c",
            "type": "article",
            "title": "Gemini Decision 2",
            "summary": "",
            "url": "https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/",
            "source": "hackernews",
            "date": "2026-12-15",
            "trendingScore": 100
        },
        {
            "id": "article-93521010",
            "type": "article",
            "title": "Computer use in the Gemini app for Mac for free",
            "summary": "",
            "url": "https://gemini.google/release-notes/",
            "source": "hackernews",
            "date": "2026-12-15",
            "trendingScore": 50
        },
        {
            "id": "article-b5ddabd1",
            "type": "article",
            "title": "Show HN: Shared context across Gemini, Claude, ChatGPT (web and GUI and CLI)",
            "summary": "",
            "url": "https://sklo.app",
            "source": "hackernews",
            "date": "2026-12-15",
            "trendingScore": 50
        },
        {
            "id": "article-4a83cc38",
            "type": "article",
            "title": "Show HN: CV Maker \u2013 a local-first job search app that works with Claude (MCP)",
            "summary": "",
            "url": "https://github.com/Tibab222/cvMaker",
            "source": "hackernews",
            "date": "2026-12-15",
            "trendingScore": 50
        },
        {
            "id": "article-0a0f31db",
            "type": "article",
            "title": "Show HN: Beating Gemini 4, GPT Realtime, Qwen 3.8 on multi-speaker live dubbing",
            "summary": "",
            "url": "https://github.com/croondottv/live-dubbing-benchmark",
            "source": "hackernews",
            "date": "2026-12-15",
            "trendingScore": 50
        },
        {
            "id": "article-738b2922",
            "type": "article",
            "title": "I Spent the Weekend Cloning IRC to the Gemini Protocol",
            "summary": "",
            "url": "https://wgx.gemlogger.com/spent-weekend-cloning-irc-to-gemini-protocol",
            "source": "hackernews",
            "date": "2026-12-15",
            "trendingScore": 50
        },
        {
            "id": "article-1ee1395b",
            "type": "article",
            "title": "Tokenizer Comparison: Claude vs. GPT vs. Gemini on the Same Code",
            "summary": "",
            "url": "https://www.heybeckon.ai/blog/claude-gpt-gemini-tokenizer-comparison-code/",
            "source": "hackernews",
            "date": "2026-12-14",
            "trendingScore": 50
        },
        {
            "id": "article-2ebfca5e",
            "type": "article",
            "title": "Gemini agent: a continuous chat in the Gemini app that messages you proactively",
            "summary": "",
            "url": "https://9to5google.com/2026/12/14/gemini-app-agent/",
            "source": "hackernews",
            "date": "2026-12-14",
            "trendingScore": 50
        },
        {
            "id": "article-46a837f7",
            "type": "article",
            "title": "Google Gemini Agent",
            "summary": "",
            "url": "https://twitter.com/GeminiApp/status/2132521556450701476",
            "source": "hackernews",
            "date": "2026-12-14",
            "trendingScore": 50
        },
        {
            "id": "article-65007ffd",
            "type": "article",
            "title": "Gemini Live becomes a proactive personal agent",
            "summary": "",
            "url": "https://blog.google/innovation-and-ai/products/gemini-app/new-gemini-live-agent/",
            "source": "hackernews",
            "date": "2026-12-14",
            "trendingScore": 50
        },
        {
            "id": "article-f7656b84",
            "type": "article",
            "title": "Gemini Agent",
            "summary": "",
            "url": "https://gemini.google/overview/agent/",
            "source": "hackernews",
            "date": "2026-12-14",
            "trendingScore": 100
        },
        {
            "id": "topic-large-language-models",
            "type": "topic",
            "title": "Large Language Models",
            "summary": "Foundation models trained on massive text corpora that can generate and understand natural language.",
            "connectionCount": 26
        },
        {
            "id": "topic-ai-agents",
            "type": "topic",
            "title": "AI Agents",
            "summary": "Autonomous AI systems that can plan, use tools, and take actions to accomplish goals.",
            "connectionCount": 22
        },
        {
            "id": "topic-rag",
            "type": "topic",
            "title": "RAG",
            "summary": "Retrieval-Augmented Generation: combining LLMs with external knowledge retrieval for more accurate responses.",
            "connectionCount": 2
        },
        {
            "id": "topic-prompt-engineering",
            "type": "topic",
            "title": "Prompt Engineering",
            "summary": "Methods for crafting effective prompts to guide AI model behavior and outputs.",
            "connectionCount": 2
        },
        {
            "id": "topic-nlp",
            "type": "topic",
            "title": "NLP",
            "summary": "Natural Language Processing: AI techniques for understanding and generating human language.",
            "connectionCount": 30
        },
        {
            "id": "topic-computer-vision",
            "type": "topic",
            "title": "Computer Vision",
            "summary": "AI systems for understanding and processing visual information from images and video.",
            "connectionCount": 8
        },
        {
            "id": "topic-ai-reasoning",
            "type": "topic",
            "title": "AI Reasoning",
            "summary": "Methods to improve logical reasoning, mathematical problem-solving, and multi-step thinking in AI systems.",
            "connectionCount": 8
        },
        {
            "id": "topic-multimodal-ai",
            "type": "topic",
            "title": "Multimodal AI",
            "summary": "Systems that process and understand multiple types of input including text, images, audio, and video.",
            "connectionCount": 4
        },
        {
            "id": "topic-reinforcement-learning",
            "type": "topic",
            "title": "Reinforcement Learning",
            "summary": "Training AI through rewards and penalties to learn optimal behaviors.",
            "connectionCount": 10
        },
        {
            "id": "topic-ai-safety",
            "type": "topic",
            "title": "AI Safety",
            "summary": "Research focused on making AI systems safe, aligned with human values, and beneficial.",
            "connectionCount": 1
        },
        {
            "id": "topic-model-efficiency",
            "type": "topic",
            "title": "Model Efficiency",
            "summary": "Techniques to reduce computational costs and improve inference speed of AI models.",
            "connectionCount": 5
        },
        {
            "id": "topic-diffusion-models",
            "type": "topic",
            "title": "Diffusion Models",
            "summary": "Generative models that create content by iteratively denoising random noise into structured outputs.",
            "connectionCount": 2
        },
        {
            "id": "topic-fine-tuning",
            "type": "topic",
            "title": "Fine-tuning",
            "summary": "Adapting pre-trained models to specific tasks or domains.",
            "connectionCount": 2
        },
        {
            "id": "org-meta",
            "type": "organization",
            "title": "Meta",
            "summary": "Meta - AI research and development.",
            "connectionCount": 4
        },
        {
            "id": "org-google",
            "type": "organization",
            "title": "Google",
            "summary": "Google - AI research and development.",
            "connectionCount": 11
        },
        {
            "id": "org-hugging-face",
            "type": "organization",
            "title": "Hugging Face",
            "summary": "Hugging Face - AI research and development.",
            "connectionCount": 2
        },
        {
            "id": "org-nvidia",
            "type": "organization",
            "title": "NVIDIA",
            "summary": "NVIDIA - AI research and development.",
            "connectionCount": 2
        },
        {
            "id": "org-amazon",
            "type": "organization",
            "title": "Amazon",
            "summary": "Amazon - AI research and development.",
            "connectionCount": 1
        },
        {
            "id": "org-apple",
            "type": "organization",
            "title": "Apple",
            "summary": "Apple - AI research and development.",
            "connectionCount": 2
        },
        {
            "id": "org-anthropic",
            "type": "organization",
            "title": "Anthropic",
            "summary": "Anthropic - AI research and development.",
            "connectionCount": 1
        },
        {
            "id": "org-openai",
            "type": "organization",
            "title": "OpenAI",
            "summary": "OpenAI - AI research and development.",
            "connectionCount": 1
        },
        {
            "id": "model-gemini",
            "type": "model",
            "title": "Gemini",
            "summary": "Gemini AI model.",
            "connectionCount": 16
        },
        {
            "id": "model-claude",
            "type": "model",
            "title": "Claude",
            "summary": "Claude AI model.",
            "connectionCount": 17
        },
        {
            "id": "model-chatgpt",
            "type": "model",
            "title": "ChatGPT",
            "summary": "ChatGPT AI model.",
            "connectionCount": 1
        },
        {
            "id": "model-gemini-pro",
            "type": "model",
            "title": "Gemini Pro",
            "summary": "Gemini Pro AI model.",
            "connectionCount": 1
        }
    ],
    "edges": [
        {
            "source": "article-84d6e10b",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-84d6e10b",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-84d6e10b",
            "target": "topic-rag",
            "relationship": "COVERS"
        },
        {
            "source": "article-84d6e10b",
            "target": "topic-prompt-engineering",
            "relationship": "COVERS"
        },
        {
            "source": "article-84d6e10b",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-a301dbca",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-a301dbca",
            "target": "topic-computer-vision",
            "relationship": "COVERS"
        },
        {
            "source": "article-a301dbca",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-9adab7c6",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-6464ea19",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-6464ea19",
            "target": "topic-ai-reasoning",
            "relationship": "COVERS"
        },
        {
            "source": "article-6464ea19",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-9db4a9ef",
            "target": "topic-ai-reasoning",
            "relationship": "COVERS"
        },
        {
            "source": "article-bdcbefdc",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-780f806f",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-780f806f",
            "target": "topic-ai-reasoning",
            "relationship": "COVERS"
        },
        {
            "source": "article-780f806f",
            "target": "topic-multimodal-ai",
            "relationship": "COVERS"
        },
        {
            "source": "article-780f806f",
            "target": "topic-computer-vision",
            "relationship": "COVERS"
        },
        {
            "source": "article-780f806f",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-fd668a35",
            "target": "topic-ai-reasoning",
            "relationship": "COVERS"
        },
        {
            "source": "article-fd668a35",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-af912c07",
            "target": "topic-ai-reasoning",
            "relationship": "COVERS"
        },
        {
            "source": "article-af912c07",
            "target": "topic-rag",
            "relationship": "COVERS"
        },
        {
            "source": "article-af912c07",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-416992ef",
            "target": "topic-ai-reasoning",
            "relationship": "COVERS"
        },
        {
            "source": "article-c55e3cb4",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-951bb41a",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-951bb41a",
            "target": "topic-ai-safety",
            "relationship": "COVERS"
        },
        {
            "source": "article-951bb41a",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-951bb41a",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-525b083f",
            "target": "topic-multimodal-ai",
            "relationship": "COVERS"
        },
        {
            "source": "article-525b083f",
            "target": "topic-computer-vision",
            "relationship": "COVERS"
        },
        {
            "source": "article-525b083f",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-98f2581f",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-fe7a13ec",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-34d66ab6",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-34d66ab6",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-0149a47c",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-0070fa04",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-e8bd2c73",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-360d65de",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-1c508894",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-1c508894",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-1c508894",
            "target": "org-meta",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-b8b38165",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-b8b38165",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-09fd110c",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-09fd110c",
            "target": "topic-model-efficiency",
            "relationship": "COVERS"
        },
        {
            "source": "article-fbeef9a4",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-d6d158d6",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-d6d158d6",
            "target": "topic-ai-reasoning",
            "relationship": "COVERS"
        },
        {
            "source": "article-d6d158d6",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-69ce2fe7",
            "target": "topic-model-efficiency",
            "relationship": "COVERS"
        },
        {
            "source": "article-d14d5f0d",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-b9a05525",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-b9a05525",
            "target": "topic-prompt-engineering",
            "relationship": "COVERS"
        },
        {
            "source": "article-b9a05525",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-f03e850e",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-f03e850e",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-f03e850e",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-e00e22b0",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-e00e22b0",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-e00e22b0",
            "target": "topic-model-efficiency",
            "relationship": "COVERS"
        },
        {
            "source": "article-e00e22b0",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-8d9ad69a",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-8d9ad69a",
            "target": "topic-diffusion-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-8d9ad69a",
            "target": "topic-fine-tuning",
            "relationship": "COVERS"
        },
        {
            "source": "article-3c3121a6",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-4dbc926a",
            "target": "topic-diffusion-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-4dbc926a",
            "target": "topic-fine-tuning",
            "relationship": "COVERS"
        },
        {
            "source": "article-8fdedf5e",
            "target": "topic-ai-reasoning",
            "relationship": "COVERS"
        },
        {
            "source": "article-d1a5392e",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-d1a5392e",
            "target": "org-meta",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-cc6d3e1d",
            "target": "org-meta",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-cc6d3e1d",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-61961e36",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-61961e36",
            "target": "topic-computer-vision",
            "relationship": "COVERS"
        },
        {
            "source": "article-61961e36",
            "target": "org-google",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-2c8b1622",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-4d213521",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-4d213521",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-4d213521",
            "target": "org-google",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-8e10f9bd",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-8e10f9bd",
            "target": "org-google",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-7597da81",
            "target": "org-google",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-ad78fe32",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-ad78fe32",
            "target": "org-google",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-991929d0",
            "target": "org-google",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-2b63d573",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-2b63d573",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-2b63d573",
            "target": "org-google",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-2b63d573",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-c64f1be9",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-c64f1be9",
            "target": "org-google",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-0dc695fb",
            "target": "org-hugging-face",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-ef464003",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-ef464003",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-ef464003",
            "target": "org-nvidia",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-8f574641",
            "target": "topic-computer-vision",
            "relationship": "COVERS"
        },
        {
            "source": "article-8f574641",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-34fbc57f",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-831fea8e",
            "target": "org-hugging-face",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-831fea8e",
            "target": "org-amazon",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-705a57f9",
            "target": "org-google",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-b1716f12",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-b1716f12",
            "target": "org-nvidia",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-3987f4a3",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-2d1e65c5",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-3a2d72ea",
            "target": "topic-computer-vision",
            "relationship": "COVERS"
        },
        {
            "source": "article-a7df23aa",
            "target": "topic-multimodal-ai",
            "relationship": "COVERS"
        },
        {
            "source": "article-a7df23aa",
            "target": "org-apple",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-a59721c3",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-a59721c3",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-ad9b2911",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-ad9b2911",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-ad9b2911",
            "target": "org-apple",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-fc3c1749",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-60bb5d21",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-48634637",
            "target": "org-anthropic",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-2a5c15c3",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-2a5c15c3",
            "target": "topic-multimodal-ai",
            "relationship": "COVERS"
        },
        {
            "source": "article-e2408767",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-dba14cfa",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-dba14cfa",
            "target": "topic-model-efficiency",
            "relationship": "COVERS"
        },
        {
            "source": "article-2af68c75",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-d24cd388",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-e1f0f042",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-e1f0f042",
            "target": "topic-model-efficiency",
            "relationship": "COVERS"
        },
        {
            "source": "article-41ef0d6a",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-484d137a",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-3a855dd2",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-ef908b75",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-f45ae0f0",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-f45ae0f0",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-35ca0e28",
            "target": "org-google",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-5c52c5d9",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-5c52c5d9",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-0549a2d5",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-287db30c",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-b1756dcd",
            "target": "topic-computer-vision",
            "relationship": "COVERS"
        },
        {
            "source": "article-b1756dcd",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-f69b8f04",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-95a63780",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-b57cd501",
            "target": "org-meta",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-b57cd501",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-bdb1e8ee",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-71630cf3",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-f36e9651",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-1eb05b7b",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-03151202",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-477e9052",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-b04a2360",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-52936c3e",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-9ed44e66",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-8c6e90c9",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-e061061a",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-4449c6f5",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-4449c6f5",
            "target": "org-openai",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-95b6bc92",
            "target": "topic-computer-vision",
            "relationship": "COVERS"
        },
        {
            "source": "article-95b6bc92",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-217cf31c",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-93521010",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-b5ddabd1",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-b5ddabd1",
            "target": "model-chatgpt",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-b5ddabd1",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-b5ddabd1",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-4a83cc38",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-0a0f31db",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-738b2922",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-738b2922",
            "target": "model-gemini-pro",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-1ee1395b",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-1ee1395b",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-2ebfca5e",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-2ebfca5e",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-46a837f7",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-46a837f7",
            "target": "org-google",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-46a837f7",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-65007ffd",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-65007ffd",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-f7656b84",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-f7656b84",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "topic-large-language-models",
            "target": "topic-ai-reasoning",
            "relationship": "RELATED_TO"
        },
        {
            "source": "topic-large-language-models",
            "target": "topic-ai-agents",
            "relationship": "RELATED_TO"
        },
        {
            "source": "topic-large-language-models",
            "target": "topic-rag",
            "relationship": "RELATED_TO"
        },
        {
            "source": "topic-multimodal-ai",
            "target": "topic-computer-vision",
            "relationship": "RELATED_TO"
        },
        {
            "source": "topic-ai-agents",
            "target": "topic-prompt-engineering",
            "relationship": "RELATED_TO"
        },
        {
            "source": "topic-model-efficiency",
            "target": "topic-large-language-models",
            "relationship": "RELATED_TO"
        },
        {
            "source": "topic-ai-safety",
            "target": "topic-large-language-models",
            "relationship": "RELATED_TO"
        }
    ]
};

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
    module.exports = AIChronicleData;
}
