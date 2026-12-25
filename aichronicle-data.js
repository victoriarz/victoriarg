// ================================================
// THE AI CHRONICLE - Knowledge Graph Data
// Auto-generated and updated daily via GitHub Actions
// Last updated: 2026-12-25
// ================================================

const AIChronicleData = {
    "metadata": {
        "lastUpdated": "2026-12-25T13:03:46.778725Z",
        "totalArticles": 93,
        "totalNodes": 115,
        "totalEdges": 144,
        "dateRange": {
            "start": "2026-12-18",
            "end": "2026-12-25"
        }
    },
    "nodes": [
        {
            "id": "article-23c1d760",
            "type": "article",
            "title": "(Why) Are AI Models Dishonest?",
            "summary": "arXiv:2612.37768v1 Announce Type: new Abstract: Large language models may generate \"dishonest\" claims that contradict their internal beliefs when pressured to do so. Prior work attributes model dishonesty to training that rewards agreeable responses, but leaves open which contextual features lead a model to lie. We treat a model's statement as the outcome of its internal belief, the information and pressure in its context, and the weight it assigns to each, and test this framework with Llama-3.1",
            "url": "https://arxiv.org/abs/2612.37768",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-34d92599",
            "type": "article",
            "title": "Production Engineering Benchmark (PEB): Grading AI Agents on Live Production Systems",
            "summary": "arXiv:2612.37838v1 Announce Type: new Abstract: AI agents are increasingly used for complex, real-world engineering work. Yet current frontier benchmarks still grade them with fixed tests in frozen environments, leaving many production-grade situations unevaluated. In production engineering, an agent changes a system that is already running and serving users, ships the change through the team's release process, and makes sure it still works as production moves on. Existing live-system benchmarks",
            "url": "https://arxiv.org/abs/2612.37838",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-e0ddecdb",
            "type": "article",
            "title": "The Narrative Supply Chain: Scoping Behavioral Safety Evidence Across LLM Training, Distillation, and Deployment Handoffs",
            "summary": "arXiv:2612.37840v1 Announce Type: new Abstract: Safety claims about the behavior of large language models (LLMs) are supported by evaluations of a specific system state, yet the systems that such claims are later used to justify keep changing: fine-tuning, distillation, prompting, tool integration, and handoffs between organizations alter the build, the operating context, or the dependencies of a claim. Safety cases, provenance records, and change management can represent these relationships but",
            "url": "https://arxiv.org/abs/2612.37840",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-608f50a8",
            "type": "article",
            "title": "MathStack-DE: A Natural-Language and Symbolic Mathematics Corpus with Executable Grading",
            "summary": "arXiv:2612.37875v1 Announce Type: new Abstract: Most mathematical-reasoning benchmarks pair a static question with one reference answer. Computer-aided assessment encodes more: randomized parameters give one question many versions, typed answer fields restrict what can be submitted, and question-specific rules, not a single key, decide equivalence, partial credit, and feedback. Flattening this structure discards the grading contract. We introduce MathStack-DE, a corpus of 2,403 German questions ",
            "url": "https://arxiv.org/abs/2612.37875",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-897f8260",
            "type": "article",
            "title": "Rethinking Abstraction in AI",
            "summary": "arXiv:2612.37879v1 Announce Type: new Abstract: As AI systems, especially foundation models, become societally impactful agents, understanding their abilities and shortcomings becomes increasingly important. Today's statistical AI often learns patterns that fail to generalize to novel contexts, prompting renewed interest in abstraction. We argue that abstraction remains a key challenge for AI meant to empower users reliably, and that progress requires critically examining what abstraction entail",
            "url": "https://arxiv.org/abs/2612.37879",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-f6da0a23",
            "type": "article",
            "title": "From Olympiads to Word Problems: Exposing Reasoning Gaps in Large Language Models",
            "summary": "arXiv:2612.37882v1 Announce Type: new Abstract: While large language models have achieved remarkable success on formal benchmarks, from winning mathematical Olympiads to solving challenging coding competitions, their ability to reason through multi-constraint logic problems grounded in naturalistic contexts remains underexplored. We introduce ReasonBench, a benchmark of carefully curated reasoning problems that test capabilities such as constraint satisfaction, reference disambiguation, temporal",
            "url": "https://arxiv.org/abs/2612.37882",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-8964e7d5",
            "type": "article",
            "title": "Coordinate-Free Hidden-State Diagnostics Measure In-Context Meaning Override",
            "summary": "arXiv:2612.37899v1 Announce Type: new Abstract: A language model must sometimes follow a local convention that conflicts with a familiar meaning. The same flexibility can let misleading examples re-anchor the meaning of an unchanged literal prompt: a driving assistant told ``turn left'' to avoid an obstacle may then read it as ``turn right'', and no check of the text would catch it. In arithmetic, after seeing 85-62=147, should a model answer 44-42 as 2 or 86? We study when such contextual examp",
            "url": "https://arxiv.org/abs/2612.37899",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-b0ab9b34",
            "type": "article",
            "title": "Reveal Policies in Diffusion Language Models",
            "summary": "arXiv:2612.37904v1 Announce Type: new Abstract: Masked diffusion language models (DLMs) generate text by repeatedly predicting masked tokens and choosing which position to reveal next. We show that this reveal policy is part of the decoder specification. With the same conditional predictions, different causal policies induce different distributions over final answers. We characterize the polytope of these reachable answer laws recursively, show that completed outputs depend on the policy exactly",
            "url": "https://arxiv.org/abs/2612.37904",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-0f7deefd",
            "type": "article",
            "title": "SHARP: Structured Hierarchical Agentic Reasoning for Corporate Bond Pricing",
            "summary": "arXiv:2612.37911v1 Announce Type: new Abstract: Corporate bond pricing is challenging due to wide variations in bond liquidity and high sensitivity to market volatility. We introduce a multi-agent LLM pipeline, SHARP, that adapts to a bond's liquidity and the prevailing market volatility in two ways: spatially, it routes through a hierarchy of pricing agents which look at trades from bonds in progressively broader cohorts, stopping when an agent's elicited confidence crosses a threshold; tempora",
            "url": "https://arxiv.org/abs/2612.37911",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-6c460270",
            "type": "article",
            "title": "From Open-World Ontologies to Runtime Assurance Contracts: An Event-Sourced Knowledge Graph Architecture",
            "summary": "arXiv:2612.37956v1 Announce Type: new Abstract: Moving from file exchange at BIM Stage 2 to Digital Twin Construction at ISO 19650 Stage 3 requires machine-interpretable schemas and enforceable decision rules. Modular construction ontologies rarely reach live site control due to four mismatches: monolithic ifcOWL reasoning latency; OWL's Open-World Assumption (OWA), which treats missing BIM properties and uninspected hidden works as non-violations; in-place updates that erase 4D history and push",
            "url": "https://arxiv.org/abs/2612.37956",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-576e86b9",
            "type": "article",
            "title": "Glass-Box Your Compaction: Explaining and Controlling AgentWorking Memory with Graph Edits",
            "summary": "arXiv:2612.37982v1 Announce Type: new Abstract: Existing context compaction methods for agents remove or reorganize interaction histories to reduce computational cost while preserving task success as far as possible. However, these methods are primarily evaluated by context length and task success rates, without explicitly describing information retention, removal, and merging. This limits our ability to explain compaction outcomes and control information selection. We represent histories as gra",
            "url": "https://arxiv.org/abs/2612.37982",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-2a7935bb",
            "type": "article",
            "title": "Where Does the Error Live? A Three-Level Framework for Evaluating Multi-Agent Workflows in Production",
            "summary": "arXiv:2612.38007v1 Announce Type: new Abstract: Agents that recommend under uncertainty, in medical triage, incident response, security operations, produce outputs whose correctness is revealed only when a human resolves the case. We present a three-level evaluation framework that exploits this structure: resolution records, generated as a byproduct of normal operations, serve as free ground truth requiring no labeling effort. Deployed on a large infrastructure diagnostic workflow, which compris",
            "url": "https://arxiv.org/abs/2612.38007",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-186bcac3",
            "type": "article",
            "title": "Small Language Models as Autonomous Operational Agents",
            "summary": "arXiv:2612.38017v1 Announce Type: new Abstract: Small language models are usually cast as executors inside agentic systems: they call tools, follow procedures, and defer anything hard to a frontier model. We ask whether an 8B model can instead hold the \\emph{planning} role in a production incident-response pipeline, for a domain absent from public pretraining corpora. Our method combines continued pretraining over roughly 100{,}000 internal domain documents with Reinforcement Learning with Verif",
            "url": "https://arxiv.org/abs/2612.38017",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-1bc3c1fb",
            "type": "article",
            "title": "Beyond Markup: Interactivity-Aware DOM Filtering for LLM-Based Web Agents",
            "summary": "arXiv:2612.38033v1 Announce Type: new Abstract: Web agents based on large language models (LLMs) commonly perceive user interfaces (UIs) through Document Object Model (DOM) snapshots, which enable agent task success rates comparable to those achieved with screenshots. Unlike the rendered UI, however, the DOM also encodes elements that a user cannot perceive or interact with, such as hidden modals or disabled controls. As LLMs are sensitive to irrelevant context, such elements might add noise, wh",
            "url": "https://arxiv.org/abs/2612.38033",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-3dda7982",
            "type": "article",
            "title": "Social Lens: Simulating and Benchmarking the Social Behavior of Language Models in Social Deduction Games",
            "summary": "arXiv:2612.38043v1 Announce Type: new Abstract: As AI agents increasingly interact with one another, knowing their social behavior before deployment becomes critical. This matters for safety and security: a model that follows false claims can be manipulated, and one that persuades or deceives well can manipulate others. We present Social Lens, an open-source platform that simulates and benchmarks the social behavior of language models. Any model can take a seat in mixed-model Mafia and Avalon ga",
            "url": "https://arxiv.org/abs/2612.38043",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-b12f1598",
            "type": "article",
            "title": "Pseudonymized entity resolution with large language models",
            "summary": "arXiv:2612.38044v1 Announce Type: new Abstract: Entity resolution identifies the records in a dataset that refer to the same real-world entity. Large language models (LLMs) have shown great promise for this task, matching records accurately without labeled training data. The most accurate models, however, are available only as hosted services whereas many datasets, such as patient records, may not leave their organization. Local models alone are insufficient: in our experiments, they found at mo",
            "url": "https://arxiv.org/abs/2612.38044",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-1d20745a",
            "type": "article",
            "title": "Are Multiple AI Agents Smarter than One? Benchmarking Multi-Agent Systems in Theoretical Physics and Mathematics",
            "summary": "arXiv:2612.38051v1 Announce Type: new Abstract: Multi-agent systems (MAS), which combine large language model (LLM) agents in roles such as solver and critic, are a popular way to make LLMs more capable in science research, but whether they outperform a single reasoning model, and at what cost, is an open question. We introduce MAS-Babel, an open-source library of common multi-agent architectures, and use it to compare MAS with single models on benchmarks of theoretical physics (quantum field th",
            "url": "https://arxiv.org/abs/2612.38051",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-87e6a14b",
            "type": "article",
            "title": "BG-AGT: Natural Language Driven Agentic Orchestration for End to End Bacterial Comparative Genomics",
            "summary": "arXiv:2612.38052v1 Announce Type: new Abstract: Analyzing bacterial genomics data is a challenging task that requires computational expertise, because the analysis tools must be chained and each has its own dependencies and formats. Modern large language model (LLM) systems have the potential to undertake this, but most LLM-based agents generate analysis code dynamically, so identical requests can produce different computations. This motivated us to develop BG-AGT (Bacterial Genomics Agent), a s",
            "url": "https://arxiv.org/abs/2612.38052",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-6880aaba",
            "type": "article",
            "title": "SMASH: Structured Memory from Agent Session Hypergraphs",
            "summary": "arXiv:2612.38062v1 Announce Type: new Abstract: Large language model (LLM) agents increasingly rely on past experience to guide present decisions, yet critical prior observations can be hard to retrieve and subsequent changes may invalidate earlier conditions. Agent interaction logs offer a natural structure for both challenges. We introduce SMASH (Structured Memory from Agent Session Hypergraphs), layering intra-session execution hyperedges and cross-session dependency links directly above unmo",
            "url": "https://arxiv.org/abs/2612.38062",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-307898f1",
            "type": "article",
            "title": "Accumulated Expectations Improve Intelligent Agent Adaptation in Dynamic Environments",
            "summary": "arXiv:2612.38067v1 Announce Type: new Abstract: Intelligent agents that adapt to dynamic environments need to (1) verify that the actual effects of their actions are consistent with their expected effects (generated during planning) and (2) change their execution schedules, actions, plans or goals if discrepancies arise among the expected and actual effects. In this paper we introduce accumulated expectations, which are a new type of expectations that maintain a history of the assumed effects of",
            "url": "https://arxiv.org/abs/2612.38067",
            "source": "arxiv",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-0309ae10",
            "type": "article",
            "title": "70 of our most helpful tips and prompts of 2026",
            "summary": "Animated 2026 roundup banner cycling \u201cTips for\u201d headlines across nine topics beside matching 3D everyday objects.",
            "url": "https://blog.google/innovation-and-ai/technology/ai/google-ai-tips-2026/",
            "source": "blogs",
            "date": "2026-12-21",
            "trendingScore": 50
        },
        {
            "id": "article-03c64c58",
            "type": "article",
            "title": "Google\u2019s 2026 year in review: Research breakthroughs for the agentic era",
            "summary": "Collage of 2026 research visuals, including a robot in a kitchen, a hummingbird, and tiles for Gemini Neon and Gemma 4.",
            "url": "https://blog.google/innovation-and-ai/technology/ai/2026-google-year-in-review/",
            "source": "blogs",
            "date": "2026-12-18",
            "trendingScore": 50
        },
        {
            "id": "article-7d88de92",
            "type": "article",
            "title": "Up to 4.5x faster LFM3 on laptops and phones with DFlash2 drafters",
            "summary": "",
            "url": "https://huggingface.co/blog/LiquidAI/lfm3-dflash2",
            "source": "blogs",
            "date": "2026-12-21",
            "trendingScore": 50
        },
        {
            "id": "article-0c400399",
            "type": "article",
            "title": "From Prompt to Action: Agentic Control of Microduck in Isaac Sim and Jetson Orin Nano",
            "summary": "",
            "url": "https://huggingface.co/blog/nvidia/from-prompt-to-action-agentic-control-of-microduck",
            "source": "blogs",
            "date": "2026-12-21",
            "trendingScore": 50
        },
        {
            "id": "article-c8385a7f",
            "type": "article",
            "title": "AI is giving people an extreme case of future shock",
            "summary": "Last August, Louis Hyman, a professor of history at Johns Hopkins University, was at the beach in Ocean City, Maryland, playing with his son. While Hyman rested and enjoyed some quality time, Anthropic\u2019s AI software Claude was toiling away, organizing what would turn out to be a more than 1,600-person conference on AI and the&#8230;",
            "url": "https://www.technologyreview.com/2026/12/24/1151655/book-review-ai-giving-extreme-future-shock/",
            "source": "blogs",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-76c7210e",
            "type": "article",
            "title": "See the data behind our investigation of deaths at the border",
            "summary": "Our investigation into why people are dying where some of the country\u2019s most advanced surveillance technology watches the US-Mexico border meant we worked with lots of data. Now, MIT Technology Review is making that data accessible for others to analyze and build upon.&#160; We believe this information could be broadly useful to a variety of&#8230;",
            "url": "https://www.technologyreview.com/2026/12/23/1154595/see-the-data-behind-our-investigation-of-deaths-at-the-border/",
            "source": "blogs",
            "date": "2026-12-23",
            "trendingScore": 50
        },
        {
            "id": "article-1a35c620",
            "type": "article",
            "title": "Federal surveillance video could reveal the truth about border deaths. But local investigators don\u2019t see it.",
            "summary": "After his son\u2019s death, Armando Ram\u00edrez received a call from the San Diego County Medical Examiner\u2019s Office. The investigator on the phone walked Ram\u00edrez through the results of the autopsy.&#160; Ram\u00edrez knew his son Edson had crossed the US-Mexico border on foot in September 2022, that Border Patrol agents had found his body in the&#8230;",
            "url": "https://www.technologyreview.com/2026/12/23/1154786/when-migrants-die-near-the-border-federal-surveillance-could-reveal-how-and-who-was-responsible-but-local-investigators-never-find-out/",
            "source": "blogs",
            "date": "2026-12-23",
            "trendingScore": 50
        },
        {
            "id": "article-bee65440",
            "type": "article",
            "title": "AI in science: 5 existential questions, answered",
            "summary": "The first robot designed to perform scientific research all on its own was called Adam. Not exactly an android with a fig leaf, it had three mechanical arms, a centrifuge, and an AI brain loaded with scientific facts. Back in the mid-aughts, asked to study unknown facets of yeast genetics, Adam performed admirably: It generated&#8230;",
            "url": "https://www.technologyreview.com/2026/12/22/1151371/ai-science-5-existential-questions-answered/",
            "source": "blogs",
            "date": "2026-12-22",
            "trendingScore": 50
        },
        {
            "id": "article-7b0d0098",
            "type": "article",
            "title": "Why biologists sense an AI reckoning ahead",
            "summary": "This story originally appeared in The Algorithm, our weekly newsletter on AI. To get stories like this in your inbox first,&#160;sign up here. Last Thursday, Anthropic released more than 250 scientific conjectures\u2014unproven hypotheses\u2014on everything from shark genes to autoimmune diseases. It generated them by instructing Claude to examine available genomic data and find things that&#8230;",
            "url": "https://www.technologyreview.com/2026/12/21/1154381/why-biologists-sense-an-ai-reckoning-ahead/",
            "source": "blogs",
            "date": "2026-12-21",
            "trendingScore": 50
        },
        {
            "id": "article-97c7bf94",
            "type": "article",
            "title": "Show HN: Mobaide \u2013 Use coding agents on all your computers without SSH",
            "summary": "",
            "url": "https://github.com/syrax90/mobaide",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-e7def7ab",
            "type": "article",
            "title": "Show HN: AgentVitrina \u2013 make a WooCommerce store readable by AI (llms.txt)",
            "summary": "",
            "url": "https://github.com/rgcglobalnetservices/agentvitrina",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-2dc54625",
            "type": "article",
            "title": "Why AI giants publicize their own nightmares",
            "summary": "",
            "url": "https://www.axios.com/2026/12/23/rogue-ai-safety-anthropic-openai-incidents",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-c4fd0f0c",
            "type": "article",
            "title": "Will AI mean fewer software jobs? What the Jevons paradox leaves out",
            "summary": "",
            "url": "https://www.youtube.com/watch?v=jnURKe-svn0",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-94df3d89",
            "type": "article",
            "title": "Show HN: Ephem \u2013 Windows AI agent monitor and panic switch (Rust, ETW/WFP)",
            "summary": "",
            "url": "https://github.com/ZainYoussef/Ephem",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-b1416196",
            "type": "article",
            "title": "Bitter Lesson-proof primitives for trustworthy AI agents",
            "summary": "",
            "url": "https://pydantic.dev/articles/trustworthy-agent-primitives",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-effd5c43",
            "type": "article",
            "title": "More AI requires more mathematicians",
            "summary": "",
            "url": "https://www.science.org/doi/10.1126/science.aen5026",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-cd68e243",
            "type": "article",
            "title": "Tiny Amsterdam Airport",
            "summary": "",
            "url": "https://minischiphol.nl/",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-485da948",
            "type": "article",
            "title": "Ask HN: Is it possible to rewrite legacy project with AI?",
            "summary": "",
            "url": "https://news.ycombinator.com/item?id=51048140",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-438bf2c4",
            "type": "article",
            "title": "AI weddings and a daughter: A human-designed problem, not machine consciousness",
            "summary": "",
            "url": "https://thebulletin.org/2026/12/ai-weddings-and-an-imaginary-daughter-a-human-designed-problem-not-machine-consciousness/",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-81be0a74",
            "type": "article",
            "title": "South Korea says suspected AI hack exposes data of 860k travellers",
            "summary": "",
            "url": "https://www.reuters.com/world/south-korea-customs-agency-says-suspected-ai-hack-exposed-data-about-860000-2026-12-25/",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-04f45af0",
            "type": "article",
            "title": "LARL-1.0: A Copyright License Requiring Reciprocity for AI Training",
            "summary": "",
            "url": "https://fermi-paradox.space/blog/2026/12/25/larl-1.0/",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-11dc2824",
            "type": "article",
            "title": "AI Chatbots Abandon Safe Medical Advice When Facing Patient Resistance",
            "summary": "",
            "url": "https://hms.harvard.edu/news/ai-chatbots-abandon-safe-medical-advice-when-facing-patient-resistance",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-7f7e4595",
            "type": "article",
            "title": "Show HN: Llamatron Party \u2013 a group chat with your local models at the table",
            "summary": "",
            "url": "https://huggingface.co/spaces/nootxlm/llamatron-party",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-2b562966",
            "type": "article",
            "title": "Show HN: Local RAG \u2013 A self-hosted RSS reader with local LLM and MCP support",
            "summary": "",
            "url": "https://github.com/jillesvangurp/local-rag",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-ad8a52de",
            "type": "article",
            "title": "A better way to secure LLM agents",
            "summary": "",
            "url": "https://computronium.causalens.com/blog/actions-not-keys",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-2b6ee65b",
            "type": "article",
            "title": "LLMs love explaining my own work to me",
            "summary": "",
            "url": "https://www.mattkeeter.com/blog/2026-12-24-recruiters/",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 52
        },
        {
            "id": "article-21f43a96",
            "type": "article",
            "title": "Optically Connected Multi-Stack HBM Modules for LLM Training and Inference (2025) [pdf]",
            "summary": "",
            "url": "https://www.csl.cornell.edu/~cbatten/pdfs/ou-optical-mem-llm-cal2025.pdf",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-455f866e",
            "type": "article",
            "title": "Can LLMs and Digital Twins Replace Market Research? Evidence from the B4P Bench",
            "summary": "",
            "url": "https://flovv.github.io/digital-twins-and-b4p-bench/",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-44d651c1",
            "type": "article",
            "title": "Ask HN: Do new languages matter in this age of LLMs?",
            "summary": "",
            "url": "https://news.ycombinator.com/item?id=51043195",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-4a91a0df",
            "type": "article",
            "title": "llm-xmas-pit: Make an LLM believe it broke prod on Christmas Eve",
            "summary": "",
            "url": "https://www.vidarholen.net/contents/blog/llm-xmas-pit/",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-9f6b6b84",
            "type": "article",
            "title": "X-Mas: Towards Building Multi-Agent Systems with Heterogeneous LLMs",
            "summary": "",
            "url": "https://arxiv.org/abs/2505.16997",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-fe479ac1",
            "type": "article",
            "title": "LLM Mischief (Funny)",
            "summary": "",
            "url": "https://news.ycombinator.com/item?id=51042380",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-7568ba85",
            "type": "article",
            "title": "Spell: A language for self-orchestrating language model agents",
            "summary": "",
            "url": "https://github.com/lukejoconnor/spell",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-c859de6d",
            "type": "article",
            "title": "Show HN: Spamml \u2013 844KB model for detecting email Spam / Phishing",
            "summary": "",
            "url": "https://github.com/coworkinc/spamml",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-40a9c3d9",
            "type": "article",
            "title": "Show HN: IncidentLab-Break and fix thundering herd, retry storms and split-brain",
            "summary": "",
            "url": "https://github.com/SreeNaresh1/IncidentLab",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-3d3bbfa4",
            "type": "article",
            "title": "Ask HN: Is leasing Apple Studio M5 Ultra 256GB RAM the best AI subscription?",
            "summary": "",
            "url": "https://news.ycombinator.com/item?id=51039208",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 63
        },
        {
            "id": "article-06fb32c3",
            "type": "article",
            "title": "A 99KB machine learning library for extracting articles from HTML",
            "summary": "",
            "url": "https://webxtract.taekim.dev",
            "source": "hackernews",
            "date": "2026-12-22",
            "trendingScore": 50
        },
        {
            "id": "article-fda43258",
            "type": "article",
            "title": "Claude Opus 5.6 requires retention and human safety review by default",
            "summary": "",
            "url": "https://aws.amazon.com/blogs/machine-learning/introducing-claude-opus-5-6-and-claude-sonnet-5-6-on-aws/",
            "source": "hackernews",
            "date": "2026-12-22",
            "trendingScore": 50
        },
        {
            "id": "article-7af6d80a",
            "type": "article",
            "title": "Next Olmo: 72.6B MoE trained on 14T tokens in 17.8 days on 3,072 TPUs",
            "summary": "",
            "url": "https://cloud.google.com/blog/products/ai-machine-learning/co-designing-the-next-olmo-model-on-google-cloud-tpus",
            "source": "hackernews",
            "date": "2026-12-19",
            "trendingScore": 50
        },
        {
            "id": "article-56a114a5",
            "type": "article",
            "title": "Show HN: ML News \u2013 Hacker News for machine learning related content",
            "summary": "",
            "url": "https://mlnews.fyi/",
            "source": "hackernews",
            "date": "2026-12-19",
            "trendingScore": 53
        },
        {
            "id": "article-6bae25d3",
            "type": "article",
            "title": "Michael Nielsen: Why I took down my neural networks book",
            "summary": "",
            "url": "https://michaelnielsenupdates.substack.com/",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-0c1cb945",
            "type": "article",
            "title": "Show HN: Running a neural network inside an H.264 video",
            "summary": "",
            "url": "https://hmm.divagr.com",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-c490cd0a",
            "type": "article",
            "title": "Kaist links two biological neural networks using a transistor",
            "summary": "",
            "url": "https://kaist.ac.kr/newsen/html/news/?GotoPage=1&mng_no=72090&mode=V&skey=keyword&sval=Science",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-85184655",
            "type": "article",
            "title": "Solving Bach's puzzle canons with a neural network built from scratch",
            "summary": "",
            "url": "https://zkrhass.com/writing/bach-canons-v1",
            "source": "hackernews",
            "date": "2026-12-23",
            "trendingScore": 50
        },
        {
            "id": "article-4ee93146",
            "type": "article",
            "title": "Recurrent Neural Networks Are Making a Comeback",
            "summary": "",
            "url": "https://spectrum.ieee.org/recurrent-neural-network",
            "source": "hackernews",
            "date": "2026-12-23",
            "trendingScore": 52
        },
        {
            "id": "article-c1b44dd7",
            "type": "article",
            "title": "NeuralCPU \u2013 A neural network that emulates a CHIP-8",
            "summary": "",
            "url": "https://github.com/Granite900/NeuralCPU",
            "source": "hackernews",
            "date": "2026-12-22",
            "trendingScore": 50
        },
        {
            "id": "article-5e292d26",
            "type": "article",
            "title": "Indrajala \u2013 CPU-only neural network primitives framework",
            "summary": "",
            "url": "https://github.com/davidbarkhuizen/indrajala-ml",
            "source": "hackernews",
            "date": "2026-12-21",
            "trendingScore": 50
        },
        {
            "id": "article-c2c0acf2",
            "type": "article",
            "title": "Can Recurrent Neural Networks Learn Nested Recursion? (2018) [pdf]",
            "summary": "",
            "url": "https://aclanthology.org/2018.lilt-16.1.pdf",
            "source": "hackernews",
            "date": "2026-12-18",
            "trendingScore": 50
        },
        {
            "id": "article-10a6c7bf",
            "type": "article",
            "title": "Show HN: Ravens - Start a task in one AI, pick it up in another",
            "summary": "",
            "url": "https://ravens.run/",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-40f9635e",
            "type": "article",
            "title": "Turn ideas into physical objects with Claude 3D Builds",
            "summary": "",
            "url": "https://claude.com/resources/articles/claude-3d-builds",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-b8c23e16",
            "type": "article",
            "title": "Building a Pokemon Card Holder with Claude 3D",
            "summary": "",
            "url": "https://plc.vc/74x",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-77518bf5",
            "type": "article",
            "title": "A Biologist on Collaborating with Anthropic on the Claude Conjectures",
            "summary": "",
            "url": "https://nautil.us/a-biologist-on-collaborating-with-anthropic-on-the-claude-conjectures-1287909",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-1b3dd990",
            "type": "article",
            "title": "Ask HN: What have you made with Claude this week?",
            "summary": "",
            "url": "https://news.ycombinator.com/item?id=51043990",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-0bbb55f7",
            "type": "article",
            "title": "China Invades Taiwan Tower Defense",
            "summary": "",
            "url": "https://claude.ai/artifact/Luo3yDrptRMbuRCeseR61b",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-745162cc",
            "type": "article",
            "title": "Show HN: Getting Codex and Claude to communicate through a shared chat room",
            "summary": "",
            "url": "https://agentchatroom.cloud/",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-58fd89de",
            "type": "article",
            "title": "Show HN: A sandbox to run Claude Code locally with safeguards",
            "summary": "",
            "url": "https://github.com/ktataa/patchbay/tree/patchguard",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-d724dda1",
            "type": "article",
            "title": "A hook to stop Claude from asking tool permission",
            "summary": "",
            "url": "https://github.com/votruongan/claude-auto-accept",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-fd2a77a1",
            "type": "article",
            "title": "What is up with Claude? Using \"he\" and \"she\" for other sessions",
            "summary": "",
            "url": "https://news.ycombinator.com/item?id=51040909",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-e9a1265d",
            "type": "article",
            "title": "Claude Opus 5.6 and Sonnet 5.6: The System Card",
            "summary": "",
            "url": "https://thezvi.substack.com/p/claude-opus-56-and-sonnet-56-the",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-ee4e30d6",
            "type": "article",
            "title": "TIL: MacBooks are accessible from Claude Mobile with lid closed",
            "summary": "",
            "url": "https://news.ycombinator.com/item?id=51039415",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-2436e85c",
            "type": "article",
            "title": "Show HN: Play Poker Against Claude, ChatGPT, Gemini and Grok",
            "summary": "",
            "url": "https://poker.sanskarshukla.com",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-f41ea392",
            "type": "article",
            "title": "Santa is in town with gifts, resetting Gemini quota on Antigravity",
            "summary": "",
            "url": "https://twitter.com/_mohansolo/status/2136233307503525904",
            "source": "hackernews",
            "date": "2026-12-25",
            "trendingScore": 50
        },
        {
            "id": "article-a007d135",
            "type": "article",
            "title": "Demolab: Skills, prompts, and scripts for Gemini model demos",
            "summary": "",
            "url": "https://github.com/google-gemini/demolab",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-ae71b3a5",
            "type": "article",
            "title": "Show HN: FindChats \u2013 Local Cmd+K Search Across ChatGPT, Claude, and Gemini",
            "summary": "",
            "url": "https://getfindchats.com/",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-46535d4e",
            "type": "article",
            "title": "Offpunk, an offline-first command-line browser for web, Gemini, gopher, and RSS",
            "summary": "",
            "url": "https://offpunk.net/index.html",
            "source": "hackernews",
            "date": "2026-12-24",
            "trendingScore": 50
        },
        {
            "id": "article-4173b87c",
            "type": "article",
            "title": "Tell HN: Gemini auto degrades conversations to Helium for temporary chats",
            "summary": "",
            "url": "https://news.ycombinator.com/item?id=51030757",
            "source": "hackernews",
            "date": "2026-12-23",
            "trendingScore": 50
        },
        {
            "id": "article-60b4ccbb",
            "type": "article",
            "title": "Show HN: CatBox \u2013 Build your own local AI workspace (Claude, Codex, Gemini)",
            "summary": "",
            "url": "https://github.com/guigulaoshi/catbox",
            "source": "hackernews",
            "date": "2026-12-23",
            "trendingScore": 50
        },
        {
            "id": "article-25d0a849",
            "type": "article",
            "title": "Santa Phone: Gemini Rotary Phone for Kids",
            "summary": "",
            "url": "https://github.com/hughobrien/santa-phone",
            "source": "hackernews",
            "date": "2026-12-22",
            "trendingScore": 50
        },
        {
            "id": "article-10959c46",
            "type": "article",
            "title": "Show HN: Scam Shield \u2013 a Chrome scam detector running on built-in Gemini Nano",
            "summary": "",
            "url": "https://scamshieldapp.ai/",
            "source": "hackernews",
            "date": "2026-12-22",
            "trendingScore": 50
        },
        {
            "id": "article-28d09849",
            "type": "article",
            "title": "Tell HN: I'm done with AI Providers",
            "summary": "",
            "url": "https://news.ycombinator.com/item?id=51014101",
            "source": "hackernews",
            "date": "2026-12-22",
            "trendingScore": 50
        },
        {
            "id": "article-a46e3631",
            "type": "article",
            "title": "Google got Gemini back to the frontier",
            "summary": "",
            "url": "https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-post-training-qa-melvin-johnson/",
            "source": "hackernews",
            "date": "2026-12-22",
            "trendingScore": 98
        },
        {
            "id": "article-b03a13cb",
            "type": "article",
            "title": "Show HN:Local-first chat archive viewer for Telegram, ChatGPT, Claude and Gemini",
            "summary": "",
            "url": "https://github.com/w1w1-wq/archive-viewer",
            "source": "hackernews",
            "date": "2026-12-22",
            "trendingScore": 50
        },
        {
            "id": "article-d777991b",
            "type": "article",
            "title": "Google introduces the new proactive Gemini agent",
            "summary": "",
            "url": "https://blog.google/innovation-and-ai/products/gemini-app/new-gemini-agent/",
            "source": "hackernews",
            "date": "2026-12-21",
            "trendingScore": 50
        },
        {
            "id": "topic-large-language-models",
            "type": "topic",
            "title": "Large Language Models",
            "summary": "Foundation models trained on massive text corpora that can generate and understand natural language.",
            "connectionCount": 24
        },
        {
            "id": "topic-nlp",
            "type": "topic",
            "title": "NLP",
            "summary": "Natural Language Processing: AI techniques for understanding and generating human language.",
            "connectionCount": 15
        },
        {
            "id": "topic-reinforcement-learning",
            "type": "topic",
            "title": "Reinforcement Learning",
            "summary": "Training AI through rewards and penalties to learn optimal behaviors.",
            "connectionCount": 8
        },
        {
            "id": "topic-ai-agents",
            "type": "topic",
            "title": "AI Agents",
            "summary": "Autonomous AI systems that can plan, use tools, and take actions to accomplish goals.",
            "connectionCount": 23
        },
        {
            "id": "topic-ai-safety",
            "type": "topic",
            "title": "AI Safety",
            "summary": "Research focused on making AI systems safe, aligned with human values, and beneficial.",
            "connectionCount": 3
        },
        {
            "id": "topic-model-efficiency",
            "type": "topic",
            "title": "Model Efficiency",
            "summary": "Techniques to reduce computational costs and improve inference speed of AI models.",
            "connectionCount": 2
        },
        {
            "id": "topic-prompt-engineering",
            "type": "topic",
            "title": "Prompt Engineering",
            "summary": "Methods for crafting effective prompts to guide AI model behavior and outputs.",
            "connectionCount": 6
        },
        {
            "id": "topic-fine-tuning",
            "type": "topic",
            "title": "Fine-tuning",
            "summary": "Adapting pre-trained models to specific tasks or domains.",
            "connectionCount": 1
        },
        {
            "id": "topic-ai-reasoning",
            "type": "topic",
            "title": "AI Reasoning",
            "summary": "Methods to improve logical reasoning, mathematical problem-solving, and multi-step thinking in AI systems.",
            "connectionCount": 6
        },
        {
            "id": "topic-diffusion-models",
            "type": "topic",
            "title": "Diffusion Models",
            "summary": "Generative models that create content by iteratively denoising random noise into structured outputs.",
            "connectionCount": 1
        },
        {
            "id": "topic-computer-vision",
            "type": "topic",
            "title": "Computer Vision",
            "summary": "AI systems for understanding and processing visual information from images and video.",
            "connectionCount": 2
        },
        {
            "id": "topic-rag",
            "type": "topic",
            "title": "RAG",
            "summary": "Retrieval-Augmented Generation: combining LLMs with external knowledge retrieval for more accurate responses.",
            "connectionCount": 1
        },
        {
            "id": "org-aws",
            "type": "organization",
            "title": "AWS",
            "summary": "AWS - AI research and development.",
            "connectionCount": 1
        },
        {
            "id": "org-google",
            "type": "organization",
            "title": "Google",
            "summary": "Google - AI research and development.",
            "connectionCount": 3
        },
        {
            "id": "org-anthropic",
            "type": "organization",
            "title": "Anthropic",
            "summary": "Anthropic - AI research and development.",
            "connectionCount": 3
        },
        {
            "id": "org-apple",
            "type": "organization",
            "title": "Apple",
            "summary": "Apple - AI research and development.",
            "connectionCount": 1
        },
        {
            "id": "model-llama",
            "type": "model",
            "title": "Llama",
            "summary": "Llama AI model.",
            "connectionCount": 2
        },
        {
            "id": "model-gemini",
            "type": "model",
            "title": "Gemini",
            "summary": "Gemini AI model.",
            "connectionCount": 13
        },
        {
            "id": "model-claude",
            "type": "model",
            "title": "Claude",
            "summary": "Claude AI model.",
            "connectionCount": 17
        },
        {
            "id": "model-claude-3",
            "type": "model",
            "title": "Claude 3",
            "summary": "Claude 3 AI model.",
            "connectionCount": 2
        },
        {
            "id": "model-chatgpt",
            "type": "model",
            "title": "ChatGPT",
            "summary": "ChatGPT AI model.",
            "connectionCount": 3
        },
        {
            "id": "model-grok",
            "type": "model",
            "title": "Grok",
            "summary": "Grok AI model.",
            "connectionCount": 1
        }
    ],
    "edges": [
        {
            "source": "article-23c1d760",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-23c1d760",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-23c1d760",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-23c1d760",
            "target": "model-llama",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-34d92599",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-34d92599",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-e0ddecdb",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-e0ddecdb",
            "target": "topic-ai-safety",
            "relationship": "COVERS"
        },
        {
            "source": "article-e0ddecdb",
            "target": "topic-model-efficiency",
            "relationship": "COVERS"
        },
        {
            "source": "article-e0ddecdb",
            "target": "topic-prompt-engineering",
            "relationship": "COVERS"
        },
        {
            "source": "article-e0ddecdb",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-e0ddecdb",
            "target": "topic-fine-tuning",
            "relationship": "COVERS"
        },
        {
            "source": "article-608f50a8",
            "target": "topic-ai-reasoning",
            "relationship": "COVERS"
        },
        {
            "source": "article-897f8260",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-897f8260",
            "target": "topic-prompt-engineering",
            "relationship": "COVERS"
        },
        {
            "source": "article-897f8260",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-f6da0a23",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-f6da0a23",
            "target": "topic-ai-reasoning",
            "relationship": "COVERS"
        },
        {
            "source": "article-f6da0a23",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-8964e7d5",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-8964e7d5",
            "target": "topic-prompt-engineering",
            "relationship": "COVERS"
        },
        {
            "source": "article-8964e7d5",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-b0ab9b34",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-b0ab9b34",
            "target": "topic-diffusion-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-b0ab9b34",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-b0ab9b34",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-b0ab9b34",
            "target": "org-aws",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-0f7deefd",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-0f7deefd",
            "target": "topic-ai-reasoning",
            "relationship": "COVERS"
        },
        {
            "source": "article-0f7deefd",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-6c460270",
            "target": "topic-ai-reasoning",
            "relationship": "COVERS"
        },
        {
            "source": "article-6c460270",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-576e86b9",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-576e86b9",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-2a7935bb",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-2a7935bb",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-186bcac3",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-186bcac3",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-186bcac3",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-1bc3c1fb",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-1bc3c1fb",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-1bc3c1fb",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-3dda7982",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-3dda7982",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-3dda7982",
            "target": "topic-ai-safety",
            "relationship": "COVERS"
        },
        {
            "source": "article-b12f1598",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-b12f1598",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-1d20745a",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-1d20745a",
            "target": "topic-ai-reasoning",
            "relationship": "COVERS"
        },
        {
            "source": "article-1d20745a",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-87e6a14b",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-87e6a14b",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-87e6a14b",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-6880aaba",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-6880aaba",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-6880aaba",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-307898f1",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-307898f1",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-0309ae10",
            "target": "topic-prompt-engineering",
            "relationship": "COVERS"
        },
        {
            "source": "article-0309ae10",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-03c64c58",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-03c64c58",
            "target": "org-google",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-03c64c58",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-0c400399",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-0c400399",
            "target": "topic-prompt-engineering",
            "relationship": "COVERS"
        },
        {
            "source": "article-c8385a7f",
            "target": "org-anthropic",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-c8385a7f",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-1a35c620",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-1a35c620",
            "target": "topic-computer-vision",
            "relationship": "COVERS"
        },
        {
            "source": "article-1a35c620",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-bee65440",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-7b0d0098",
            "target": "topic-nlp",
            "relationship": "COVERS"
        },
        {
            "source": "article-7b0d0098",
            "target": "org-anthropic",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-7b0d0098",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-97c7bf94",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-e7def7ab",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-e7def7ab",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-94df3d89",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-b1416196",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-04f45af0",
            "target": "topic-reinforcement-learning",
            "relationship": "COVERS"
        },
        {
            "source": "article-7f7e4595",
            "target": "model-llama",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-2b562966",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-2b562966",
            "target": "topic-rag",
            "relationship": "COVERS"
        },
        {
            "source": "article-ad8a52de",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-ad8a52de",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-2b6ee65b",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-21f43a96",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-455f866e",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-44d651c1",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-4a91a0df",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-9f6b6b84",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-9f6b6b84",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-fe479ac1",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-7568ba85",
            "target": "topic-large-language-models",
            "relationship": "COVERS"
        },
        {
            "source": "article-7568ba85",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-3d3bbfa4",
            "target": "org-apple",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-fda43258",
            "target": "topic-ai-safety",
            "relationship": "COVERS"
        },
        {
            "source": "article-fda43258",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-7af6d80a",
            "target": "topic-model-efficiency",
            "relationship": "COVERS"
        },
        {
            "source": "article-0c1cb945",
            "target": "topic-computer-vision",
            "relationship": "COVERS"
        },
        {
            "source": "article-c490cd0a",
            "target": "topic-ai-reasoning",
            "relationship": "COVERS"
        },
        {
            "source": "article-40f9635e",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-40f9635e",
            "target": "model-claude-3",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-b8c23e16",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-b8c23e16",
            "target": "model-claude-3",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-77518bf5",
            "target": "org-anthropic",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-77518bf5",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-1b3dd990",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-745162cc",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-58fd89de",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-d724dda1",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-fd2a77a1",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-e9a1265d",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-ee4e30d6",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-2436e85c",
            "target": "model-chatgpt",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-2436e85c",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-2436e85c",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-2436e85c",
            "target": "model-grok",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-f41ea392",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-a007d135",
            "target": "topic-prompt-engineering",
            "relationship": "COVERS"
        },
        {
            "source": "article-a007d135",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-ae71b3a5",
            "target": "model-chatgpt",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-ae71b3a5",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-ae71b3a5",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-46535d4e",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-4173b87c",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-60b4ccbb",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-60b4ccbb",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-25d0a849",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-10959c46",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-a46e3631",
            "target": "org-google",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-a46e3631",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-b03a13cb",
            "target": "model-chatgpt",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-b03a13cb",
            "target": "model-claude",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-b03a13cb",
            "target": "model-gemini",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-d777991b",
            "target": "topic-ai-agents",
            "relationship": "COVERS"
        },
        {
            "source": "article-d777991b",
            "target": "org-google",
            "relationship": "MENTIONS"
        },
        {
            "source": "article-d777991b",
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
