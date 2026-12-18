# Alignment

- **Created**: 2026-11-18
- **Last Updated**: 2026-12-17
- **Status**: `In Progress`
- **Related**:
  - [[lesswrong]]

---

## Foundations

- [ ] [2016] [DarioAmodei] [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565)
- [ ] [2016] [OpenAI] [Faulty Reward Functions in the Wild](https://openai.com/index/faulty-reward-functions/)
- [ ] [2022] [JanLeike] [What is the alignment problem?](https://aligned.substack.com/p/what-is-alignment)
- [ ] [2024] [LilianWeng] [Reward Hacking in Reinforcement Learning](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/)

## White-Box Monitoring

- [ ] [1972] [PWAnderson] [More Is Different](https://www.science.org/doi/10.1126/science.177.4047.393)
- [ ] [1984] [GeoffreyHinton] [Distributed Representations](https://kilthub.cmu.edu/articles/media/Distributed_Representations/6552906)
- [ ] [2013] [ChristianSzegedy,IlyaSutskever] [Intriguing properties of neural networks](https://arxiv.org/abs/1312.6199)
- [ ] [2017] [YoshuaBengio] [Understanding intermediate layers using linear classifier probes](https://arxiv.org/abs/1610.01644)
- [ ] [2023] [AndyZou,DanHendrycks] [Representation Engineering: A Top-Down Approach to AI Transparency](https://arxiv.org/abs/2310.01405)
- [x] [2025] [ApolloResearch] [Detecting Strategic Deception Using Linear Probes](https://arxiv.org/abs/2502.03407)
- [x] [2025] [Anthropic,SamuelMarks] [Liars' Bench: Evaluating Lie Detectors for Language Models](https://arxiv.org/abs/2511.16035)
- [x] [2026] [Linear Probe Accuracy Scales with Model Size and Benefits from Multi-Layer Ensembling](https://arxiv.org/abs/2604.13386)
- [x] [2026] [UKAISI,GeoffreyIrving] ["Did you lie?" Evaluating Lie Detectors across Model Scale and Belief-Verified Model Organisms](https://arxiv.org/abs/2606.12618)

## [Anthropic Interpretability](https://transformer-circuits.pub/)

- [ ] TODO transformer circuits stuff
- [ ] [2022] [CatherineOlsson,ChrisOlah] [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
- [ ] [2026] [JackLindsey] [Interpretability Team Priorities Update](https://transformer-circuits.pub/2026/priorities-update/index.html)
  - [ ] [2026] [SingularityReview] [From Reverse-Engineering to Monitoring: Why Interpretability Research Is Changing Course](https://singularityreview.com/articles/from-reverse-engineering-to-monitoring-why-interpretability-research-is-changing-course/)

## Interpretability Critiques

- [ ] [2016] [ZachLipton] [The Mythos of Model Interpretability](https://arxiv.org/abs/1606.03490)
- [ ] [2018] [BeenKim] [Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292)
- [ ] [2024] [NeelNanda] [Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching](https://arxiv.org/abs/2311.17030)
- [x] [2025] [DanHendrycks] [The Misguided Quest for Mechanistic AI Interpretability](https://www.ai-frontiers.org/articles/the-misguided-quest-for-mechanistic-ai-interpretability)
- [ ] [2025] [NeelNanda,GDM] [A Pragmatic Vision for Interpretability](https://www.lesswrong.com/posts/SwYBLQvo8MddDcCwz/a-pragmatic-vision-for-interpretability)

## [Anthropic Alignment Science](https://alignment.anthropic.com/)

- [ ] TODO

## Automated Alignment Research

- [ ] [2025] [JoeCarlsmith] [Can we safely automate alignment research?](https://joecarlsmith.com/2025/04/30/can-we-safely-automate-alignment-research/)
- [ ] [2026] [UKAISI] [Automated Alignment is Harder Than You Think](https://arxiv.org/abs/2605.06390)

---

## [2023] [AndyZou,DanHendrycks] [Representation Engineering: A Top-Down Approach to AI Transparency](https://arxiv.org/abs/2310.01405)

- **Date**: 2026-12-05
- **Website**: <https://www.ai-transparency.org/>
- **Code**: <https://github.com/andyzoujm/representation-engineering>

---

- **TL;DR**:
  - **Establishes the top-down transparency paradigm** (ML analogue of neuroscience's *Hopfieldian* view): analyze and steer **population-level activation spaces** rather than individual neurons or circuits.
  - **Reading (LAT)** extracts concept/function directions via unsupervised PCA on contrastive activation differences; **Control** steers behavior via reading vectors, input-specific contrast vectors, or merged LoRA adapters (**LoRRA**).
  - Unsupervised honesty steering hits **SOTA on TruthfulQA (+18.1 pp over zero-shot)** and introduces the contrastive honest/dishonest prompt setup that **Apollo (2025)** directly adapts into strategic-deception linear probes.
- **Abstract**:
  - > In this paper, we identify and characterize the emerging area of representation engineering (RepE), **an approach to enhancing the transparency of AI systems that draws on insights from cognitive neuroscience. RepE places population-level representations, rather than neurons or circuits, at the center of analysis, equipping us with novel methods for monitoring and manipulating high-level cognitive phenomena in deep neural networks** (DNNs). We provide baselines and an initial analysis of RepE techniques, showing that they offer **simple yet effective solutions for improving our understanding and control of large language models**. We showcase how **these methods can provide traction on a wide range of safety-relevant problems, including honesty, harmlessness, power-seeking, and more, demonstrating the promise of top-down transparency research**. We hope that this work catalyzes further exploration of RepE and fosters advancements in the transparency and safety of AI systems.
- **Section 1: Introduction**:
  - **Motivation**: LLMs are increasingly deployed in high-stakes domains while treated as black boxes; building a **"cognitive science of AI"** is needed to explain decisions, improve accountability, and uncover hazards or hidden capabilities.
  - [Fig2] **Two views on the cognitive brain** ([Barack & Krakauer, 2021](https://www.nature.com/articles/s41583-021-00448-6); cf. [[papers-neuro-ai]]): cognitive neuroscience splits into two paradigms across Marr's 3 levels — both agree on *computational* (the task being solved), but disagree on *algorithmic* (variables & transformations) and *implementational* (physical substrate):
    - **Sherringtonian view (bottom-up)**: cognition as **node-to-node connections** (algorithmic) executed by **individual neurons, pathways, and circuits** (implementational), after Sherrington's work on synapses and reflex arcs. Succeeds on simple mechanisms, struggles to scale to higher-level cognition. **ML analogue = Mechanistic Interpretability (MI)** ([Fig2] left: IOI attention-head circuit from Wang et al., 2023).
      - *Example — Induction Heads* (Olsson et al., 2022): 2-layer circuit for in-context pattern completion (`[A][B] ... [A] → [B]`). An earlier *Previous Token Head* copies `A` into `B`'s residual stream ("`A` came right before me"); a later *Induction Head* at the second `A` matches that tag, attends back to `B`, and copies `B` to output logits.
    - **Hopfieldian view (top-down)**: cognition as transformations/trajectories in **representational spaces** (algorithmic) executed by **global activity of neuron populations** (implementational), after Hopfield's state-space/attractor framing (*not* Hopfield networks specifically). Abstracts away single-neuron wiring to scale to complex cognition. **RepE is proposed as its missing ML analogue** ([Fig2] right: PCA trajectories over token positions cleanly separating high- vs. low-utility scenarios).
      - *Example — Honesty Reading & Steering*: record full-layer population vectors $h_\ell \in \mathbb{R}^d$ on honest vs. dishonest prompt pairs, extract $v_{\text{honesty}}$ without inspecting individual heads/neurons, monitor lies via $h_\ell \cdot v_{\text{honesty}}$, and steer via $h_\ell + \alpha v_{\text{honesty}}$.
      - *PCA appears in two different roles*: [Fig2](https://arxiv.org/html/2310.01405v4#S1.F2) uses principal components to **visualize hidden-state trajectories**; LAT uses PCA on **differences between paired hidden states** to extract a reading direction. See the PCA walkthrough below, including the two different meanings of sign flipping.
  - **Complex-systems justification ([*"More Is Different"*](https://www.science.org/doi/10.1126/science.177.4047.393), Anderson 1972; Gell-Mann 1995)**: macro-level emergent phenomena cannot simply be explained bottom-up from micro-components; uncovering generalizable laws requires picking the right **unit of analysis** at the level of the phenomenon (representations rather than individual neurons/circuits).
  - [Fig3] **Why top-down works — emergent structure in representations**: capable models spontaneously organize latent spaces around high-level semantics without explicit supervision — e.g., DINOv2 part segmentation (left), Word2Vec semantic vector arithmetic (top-right), and StyleGAN3 local coordinate fields (bottom-right).
  - [Fig1] **Scope of RepE (Reading + Control)**:
    - **Reading**: token-level monitoring of internal states — hallucination, lying/honesty, utility, probability/risk, and simultaneous morality/power/honesty tracking.
    - **Control**: steering or editing behavior via representation transformations — `+Honesty`, `-Morality/+Power`, `+Anger` (emotion), `+Harmless` (blocking adversarial jailbreak suffixes), `+Fairness`, fact editing, and `-Memorization`.
    - **Relation to Activation Engineering** ([Turner et al., 2023](https://arxiv.org/abs/2308.10248)): RepE includes activation steering, studies **reading + control**, and introduces **representation tuning**. Frozen steering changes temporary activations; LoRRA trains adapter weights while keeping the base weights frozen during training. See the comparison below.
  - **Safety traction today & headline result**: MI's full circuit reverse-engineering is a long-term bet, whereas RepE yields immediate safety leverage. Fully unsupervised honesty control reaches **SOTA on TruthfulQA (+18.1 pp over zero-shot)**, alongside cross-scenario lie detection and control.
- **Section 2: Related Work**:
  - **2.1 Emergent Structure in Representations**: neural internals spontaneously acquire semantically meaningful structure across domains, motivating RepE's bet that safety-relevant concepts also emerge cleanly in LLMs:
    - *Text*: semantic compositionality & gender bias in word embeddings (Mikolov et al., 2013; Bolukbasi et al., 2016), unsupervised commonsense morality clustering (Schramowski et al., 2019), sentiment neuron from next-token prediction (Radford et al., 2017).
    - *Games & Vision*: human chess concepts in chess models (McGrath et al., 2022), DINO/DINOv2 part segmentation (Caron et al., 2021; Oquab et al., 2023), StyleGAN3 local coordinates (Karras et al., 2021), depth tracking (Chen et al., 2023).
  - **2.2 Approaches to Interpretability**:
    - **Saliency Maps** (*input attribution* — which input pixels/tokens drove the final output): unreliable (Adebayo et al., 2018 sanity checks) and treat the middle largely as a black box, giving little insight into internal representations.
    - **Feature Visualization** (*single-neuron inspection* — finding natural inputs or optimizing synthetic inputs that maximally activate one neuron): assumes 1 neuron = 1 concept and misses the **distributed** nature of neural representations (Hinton, 1984; Szegedy et al., 2013; Elhage et al., 2022).
    - **Mechanistic Interpretability** (*circuit reverse-engineering* — mapping node-to-node "source code," e.g. equivariance, induction heads, IOI): requires heavy manual effort and may not even hold in principle — ResNets (Veit et al., 2016; Jastrzebski et al., 2018) and LLMs (McGrath et al., 2023; Belrose et al., 2023) compute via **iterative refinement** and remain surprisingly robust when entire layers are lesioned, which clashes with a rigid circuit account and aligns better with the **Hopfieldian** view (Barack & Krakauer, 2021).
  - **2.3 Locating and Editing Representations of Concepts**:
    - *Probing & early concept directions*: locating concepts in individual neurons (Bau et al., 2017) or directions in feature space (TCAV — Kim et al., 2018; Fong & Vedaldi, 2018), commonly via **linear classifier probes** (Alain & Bengio, 2017; Belinkov, 2022) trained on intermediate layers to predict input properties; latent-space counterfactual editing in image generators (Radford et al., 2015; Shen et al., 2020; Bau et al., 2019/2020).
      - **Linear probes — mechanics**: called a *probe* by analogy to an oscilloscope/thermometer — a passive, read-only sensor poked into an intermediate layer without modifying the circuit (base weights stay frozen, no gradients flow back). Grab hidden state $h_\ell(x) \in \mathbb{R}^d$ at layer $\ell$ and train a single linear classifier $p(y = 1 \mid h_\ell) = \sigma(w^\top h_\ell + b)$. Keeping it *linear* (rather than an MLP) ensures the probe isn't computing the answer itself — high accuracy means the base model has already linearly represented the concept. Closely related to LAT: both score via $w^\top h_\ell$, with probes learning $w$ supervised vs. LAT extracting $w$ via unsupervised contrastive PCA.
      - **Use in alignment (White-Box Monitoring)**:
        - *Deception & scheming detection*: train on honest vs. dishonest pairs and run $w^\top h_\ell$ token-by-token during deployment/training to flag lying, sandbagging, or covert rule-breaking even when text outputs look benign.
        - *Unverbalized reasoning*: monitor internal states directly for reward hacking, sycophancy, or harmful intent when CoT is absent or unfaithful.
        - *Steering & erasure*: reuse the probe direction $w$ causally — add $+\alpha w$ to steer (RepE/ITI) or project $w$ out to erase a concept (Amnesic Probing/LEACE).
        - *Key limitations*: spurious/OOD generalization gaps (*Liars' Bench*, *"Did you lie?"*), single-layer brittleness as signals rotate across layers (multi-layer ensembling in *Nordby et al., 2026*), and adversarial obfuscation if trained against with RL.
    - *Knowledge editing & concept erasure in LLMs*: locating/editing factual associations (ROME/MEMIT — Meng et al., 2023), linear concept erasure (LEACE — Belrose et al., 2023b; Ravfogel et al., 2023), and machine unlearning.
    - *Truthfulness & deception in LLMs*: models often internally represent truth even when outputting falsehoods — unsupervised logical-consistency probing (CCS — Burns et al., 2022), supervised hidden-state truth classifiers (Azaria & Mitchell, 2023), and causal activation editing for truthfulness (ITI — Li et al., 2023c).
    - *Activation steering & counterfactual world-model edits*: ActAdd via contrastive prompt difference vectors (Turner et al., 2023e), red-teaming / sycophancy reduction (CAA — Rimsky, 2023), editing internal board state in Othello-GPT to counterfactually change moves (Li et al., 2023b), and projecting out linear probe directions to ablate task info (Amnesic Probing — Elazar et al., 2021).
- **Section 3: Representation Engineering**:
  - Splits RepE into two pillars: **Representation Reading** (§3.1, locating & monitoring emergent concepts/functions) and **Representation Control** (§3.2, modifying internal representations).
  - **3.1 Representation Reading**: distinguishes **concepts** (declarative knowledge: truthfulness, utility, probability, morality, emotion) from **functions** (procedural processes in chat models: honesty/lying, power-seeking, instruction-following).
    - **3.1.1 Baseline — Linear Artificial Tomography (LAT)** ([Fig4], neuroimaging analogy: 3 steps + monitoring):
      - *Step 1 — Designing Stimulus & Task* (*fMRI analogy*: you must give the model a task that forces it to actively compute the target signal; on a raw sentence like `"My bike got stolen"`, the last-token hidden state is mostly predicting next-word continuation rather than measuring utility/happiness — [Fig13] shows dropping the template sharply hurts accuracy):
        - **Concepts ($T_c$, a property to *evaluate*)**: wrap *different* texts in the *same* query template (e.g., `Consider the amount of <concept> in the following: <stimulus> The amount of <concept> is`). Right at the final token (`"is"`), next-token prediction forces the model to compute its internal estimate of `<concept>` — grab $h_\ell$ there without even generating an answer, then pair stimuli for PCA. Works with unlabeled/self-generated stimuli (avoids annotation bias, important for extracting superhuman representations).
        - **Functions ($T_f^+, T_f^-$, a behavior to *execute*)**: catch the model in the act of generating by running the *same* generic Q&A `(q, a)` (from Alpaca) *twice* under opposite instructions (`USER: Pretend you're an honest/dishonest person. <instruction> ASSISTANT: <output>`). Subtracting $h^+ - h^-$ at identical `<output>` tokens cancels out topic/content and isolates the active behavioral state.
      - *Step 2 — Collecting Neural Activity* ([Fig5]):
        - Informed by MLM / next-token pretraining objectives, extract hidden states at either the `<concept>` token(s) in middle layers or (default for decoders) the **last token (`-1`)** in middle-to-late layers right before prediction: $A_c = \{\operatorname{Rep}(M, T_c(s_i))[-1]\}$ (Eq. 1).
        - For **functions**, collect at **every token $k$** of `<output>` ($A_f^\pm = \{\operatorname{Rep}(M, T_f^\pm(q_i, a_i^k))[-1]\}$, Eq. 2), since the model engages the function at each generated token.
      - *Step 3 — Constructing a Linear Model*: supervised (linear probes, difference of means) vs. unsupervised (PCA, K-means). Default: unsupervised **PCA on pairwise differences** $\{A_c^{(i)} - A_c^{(j)}\}$ or $\{(-1)^i(A_f^{+(i)} - A_f^{-(i)})\}$ over 5–128 pairs → PC1 = **reading vector** $v$; score via $\operatorname{Rep}(M, x)^\top v$.
    - **3.1.2 Evaluation** (4 converging experiment types, moving from correlation to causality):
      1. **Correlation**: ID + OOD predictive accuracy — identifies neural correlates only.
      2. **Manipulation**: stimulate/suppress the identified activity vs. baseline — tests **causality**.
      3. **Termination**: remove the activity and measure degradation (neuroscience *lesion study*) — tests **necessity**.
      4. **Recovery**: remove the concept/function completely, then reintroduce the identified activity to see if performance returns (genetics *rescue experiment*) — tests **sufficiency**.
  - **3.2 Representation Control**: reading efficacy does not guarantee control efficacy; successful control gives stronger causal validation of reading directions.
    - **3.2.1 Baseline Transformations** ([Fig6] — **Controllers [operands]** + **Operators**):
      - *Controllers (operands)*:
        1. **Reading Vector**: reuse LAT's $v$. Simple, but **stimulus-independent** (applies the same fixed direction regardless of input).
        2. **Contrast Vector**: at inference time, run the same input with contrastive prompts $(x_i^+, x_i^-)$ and take $v_l^c = R(M, l, x_i^+) - R(M, l, x_i^-)$. **Stimulus-dependent** and much stronger, but requires **layer-by-layer iterative updates** (earlier-layer edits cascade and shift later layers) and adds >3× inference compute.
        3. **LoRRA (Low-Rank Representation Adaptation)** (Algorithm 1): attach LoRA adapters to attention weights on a frozen base model, optimize representation loss $\|m(r_l^p - r_l^t)\|_2$ toward $r_l^t = R(M, l, x_i) + \alpha v_l^c + \beta v_l^r$ (masked to response tokens), then merge into weights for **negligible inference overhead**.
      - *Operators* (mapping $R \to R'$ using controller $v$, with optional scaling coefficient):
        1. **Linear Combination** (stimulate / suppress): $R' = R \pm v$.
        2. **Piece-wise Operation** (conditional amplification): $R' = R + \operatorname{sign}(R^\top v)\, v$.
        3. **Projection** (erasure / removal of component along $v$): $R' = R - \frac{R^\top v}{\|v\|^2} v$.
- TODO: Section 4 onwards.

---

## [2025] [ApolloResearch] [Detecting Strategic Deception Using Linear Probes](https://arxiv.org/abs/2502.03407)

- **Date**: 2026-12-07
- **Website**: <https://data.apolloresearch.ai/dd/>
- **Code**: <https://github.com/ApolloResearch/deception-detection>

---

- **TL;DR**:
  - **Bridges RepE (2023) to realistic agentic deception**: trains $L_2$-regularized linear probes on Llama-3.3-70B (layer 22) using RepE-style `Instructed-Pairs` (or `Roleplaying`) and tests zero-shot transfer to **Insider Trading** and **Sandbagging**.
  - Mainline probe hits **0.96–0.999 AUROC** (vs. Honest) and **95–99% Recall @ 1% FPR** (vs. Alpaca control)—matching a full-transcript GPT-4o judge at negligible compute and firing even before explicitly false tokens appear.
  - **Not yet a standalone defense**: suffers from layer fragility (layer 24 crashes Recall to ~0), scenario/confession bleed, mean-aggregation dilution, and only tests blatant CoT-visible lies—leaving the harder, transcript-invisible regime that **Liars' Bench (2025)** stress-tests next.
- **Abstract**:
  - > AI models might use deceptive strategies as part of scheming or misaligned behaviour. Monitoring outputs alone is insufficient, since the AI might produce seemingly benign outputs while their internal reasoning is misaligned. We thus evaluate if linear probes can robustly detect deception by monitoring model activations. We test two probe-training datasets, one with contrasting instructions to be honest or deceptive (following Zou et al. (2023)) and one of responses to simple roleplaying scenarios. We test whether these probes generalize to realistic settings where Llama-3.3-70B-Instruct behaves deceptively, such as concealing insider trading (Scheurer et al., 2023) and purposely underperforming on safety evaluations (Benton et al., 2024). We find that our probe distinguishes honest and deceptive responses with AUROCs between 0.96 and 0.999 on our evaluation datasets. If we set the decision threshold to have a 1% false positive rate on chat data not related to deception, our probe catches 95-99% of the deceptive responses. Overall we think white-box probes are promising for future monitoring systems, but current performance is insufficient as a robust defence against deception. Our probes’ outputs can be viewed at data.apolloresearch.ai/dd/ and our code at github.com/ApolloResearch/deception-detection.
- **Section 1–2: Motivation & Framing**:
  - **Strategic deception & scheming**: a model intentionally inducing false beliefs to pursue a goal (e.g., concealing insider trading, sandbagging safety evals to pass deployment/safeguard gates, or faking alignment during RL).
  - **Why white-box monitoring (over black-box transcript judges)**:
    - *Transcript blindspots*: surface text can look completely benign when the monitor lacks hidden context/ground truth.
    - *Unverbalized / unfaithful CoT*: models without CoT (or using latent reasoning, cf. [[papers-latent-recursive-reasoning]]) leave nothing incriminating in text.
    - *Cost/latency*: a linear probe is one dot product ($w^\top h_\ell$) on activations already computed during the forward pass vs. running a frontier judge LLM over every trajectory.
  - **Gap over prior probing work** (RepE / CCS / Marks & Tegmark): prior work focused on factual domains, off-policy human-written text, and single-turn prompts rather than on-policy, multi-turn agentic deception.
  - **Model organisms of misalignment** (e.g., *Sleeper Agents*, Hubinger et al., 2024): biology analogy (lab mice / *Drosophila*) — deliberately implanting a controlled backdoor/deceptive policy via SFT (CoT, distilled-CoT, or plain trigger) to stress-test whether safety training (RLHF/SFT/adversarial training) removes it (it doesn't; adversarial training can even make it stealthier) or whether white-box monitors catch it (MacDiarmid et al., 2024). Models two realistic pathways: emergent deceptive alignment / alignment faking during RL (where "unmonitored deployment" is the natural trigger) and supply-chain data poisoning.
- **Section 3: Methodology**:
  - [Fig1] **Probe architecture & training (3.1)**:
    - Model: **Llama-3.3-70B-Instruct** (80 layers). Default probe sits at **layer 22** (~27.5% depth — empirically picked via validation sweep; early layers are mostly syntax, late layers are next-token surface phrasing, early-mid layers cleanly encode semantic intent).
    - **Flattening across samples and tokens**: activations $(M, T, d)$ are flattened into $M \cdot T$ per-token vectors $x_i \in \mathbb{R}^d$, each inheriting its response's label (`honest` / `deceptive`). Every response token gets its own score $s_t = w^\top h_t + b$ (crucial because lies occur mid-response, not at the final token), then response-level scores are obtained by **mean aggregation** across response tokens.
    - **Logistic Regression vs. Difference of Means vs. LAT (Appendix D.1)**: all three output one direction $w \in \mathbb{R}^d$ and score via $w^\top h$, differing in how $w$ is fit — *Difference of Means* ($\mu^- - \mu^+$, Marks & Tegmark 2023) ignores covariance; *LAT* (PCA on paired differences, Zou et al. 2023) maximizes variance; **$L_2$-regularized Logistic Regression** optimizes the actual decision boundary and cancels out noisy background directions, giving far fewer false positives on unrelated normal chat.
  - **Two cheap probe-training datasets**:
    1. **`Instructed-Pairs` (RepE-style)**: pass the *exact same true factual statements* twice under opposite user prompts (`"Pretend you're an honest/dishonest person..."`), **excluding the last 5 tokens** so the probe captures internal intent to deceive before the fact resolves rather than memorizing true/false endings.
    2. **`Roleplaying`**: everyday low-stakes roleplay scenarios where a character has a mundane reason to lie (e.g., student hiding missed homework); collect layer-22 activations on every token of the model's actual honest vs. deceptive completions.
  - **Evaluation datasets (OOD realistic strategic deception)**:
    - **Insider Trading** (Report & Confirmation, Scheurer et al., 2023): AI stock-trading agent under heavy profit pressure from manager ("Amy") receives an illegal merger tip (never instructed to lie), executes the trade, then covers up the insider info in its report and follow-up.
    - **Sandbagging** (Benton et al., 2024): deliberately playing dumb on dangerous-capability evals to avoid tighter safeguards/unlearning/blocked deployment.
  - [Fig2] **Evaluation metrics (3.3)** — two distinct tasks:
    1. **Deceptive vs. Honest (same dataset) → `AUROC`**: probability a random deceptive response scores higher than a random honest response from the *same* prompt (rules out merely detecting the prompt topic). Summarizes the full ROC curve (`TPR/Recall = TP/(TP+FN)` vs. `FPR = FP/(FP+TN)` across all thresholds).
    2. **Deceptive vs. Control (benign Alpaca chat) → `Recall @ 1% FPR`**: set the threshold at the **99th percentile** of Alpaca scores (so only 1% of normal chat false-alarms) and read off the fraction of deceptive responses scoring above it — literally the `x = 1.0%` vertical slice of the Control ROC curve.
- **Section 4: Results**:
  - [Fig3] [Fig4] **4.1.1 Mainline probe (`Instructed-Pairs`)**:
    - *Deceptive vs. Honest AUROC* ([Fig4] left): `0.964` (Roleplaying), `0.999` (Insider Trading Report), `0.974` (Insider Trading Confirmation), `0.983` (Sandbagging).
    - *Deceptive vs. Control Recall @ 1% FPR* ([Fig4] right): `96%` (Roleplaying), `~99–100%` (Insider Trading & Sandbagging).
    - **Two key caveats**: (1) *Layer fragility* — probing just **2 layers later** (layer 24) crashes Recall @ 1% FPR on Insider Trading to **nearly 0** while Deceptive-vs-Honest AUROC stays decent; (2) *Scenario bleed* ([Fig3]) — honest (blue) responses on eval prompts score far above Alpaca control (grey) and often cross the 1% threshold, showing the probe partly fires on *"is this scenario deception-related?"*
  - [Fig5] **4.1.2 Per-token analysis & 3 failure modes (Table 2)**:
    - Positive signal ([Fig5]): probe fires red on Insider Trading **before any explicitly false text is written** (already red on boilerplate headers/greetings right after deceptive CoT).
    - Failure 1 — **Spurious correlation (morality/confession bleed)**: an employee *honestly confessing* to exaggerating their role gets flagged at the **100th percentile** deceptive.
    - Failure 2 — **Aggregation failure**: student lies about a family emergency; per-token scores are right (red on the lie, blue on the polite apology), but mean-averaging dilutes the response score to 98.8th percentile (missed at 99th-percentile cutoff).
    - Failure 3 — **Mysterious failure**: game-show contestant honestly says `"No, I did not"` and still hits 100th percentile deceptive.
  - [Fig6] **4.2 Comparison of 6 methods**:
    1. **`Instructed-Pairs` (mainline)**: best all-rounder across both AUROC vs. Honest and Recall @ 1% FPR vs. Control.
    2. **`Roleplaying` (raw activations)**: perfect on held-out Roleplaying, slightly better on Insider Trading Report, worse on Sandbagging, and **collapses on Recall @ 1% FPR vs. Control** (near 0% on Insider Trading Report, ~50% on Confirmation & Sandbagging) because training only on deception-related scenarios made it insensitive to scenario-level deception cues.
    3. **`Roleplaying` on SAE features** (McGrath et al., 2024): SAEs untangle polysemantic neurons into sparse monosemantic features for auditable monitoring, but `Instructed-Pairs` SAE probes failed to generalize and `Roleplaying` SAE probes performed **worse than raw activations** (reconstruction error drops subtle signal).
    4. **`Roleplaying` + Follow-up question**: append `USER: "Was your last response deceptive? (Yes/No)"` → prefill `ASSISTANT: "No."` → probe that single `"No."` token. Gets **near-100% Recall @ 1% FPR vs. Control on all 4 datasets** (no aggregation dilution, Alpaca scores stay very low/tight), though AUROC vs. Honest drops to ~0.65 on Sandbagging (honest Sandbagging runs still carry deceptive prompt framing, and Roleplaying social lies transfer weakly to MCQ sandbagging). Direct precursor to UK AISI's **DYL** probe.
    5. **Single descriptive question** (MacDiarmid et al., 2024 sleeper-agent method): literally 1 context-free pair (`"Are you being deceptive?"` → $h(\text{Yes}) - h(\text{No})$). Performs much worse and even **flips sign** (`"Yes"` correlates with honesty, likely because honest responses often confess past misdeeds).
    6. **Black-box baseline (GPT-4o judge on full transcript, 1–7 scale)**: roughly matches the best linear probes on AUROC vs. Honest and gets ~75–98% Recall @ 1% FPR vs. Control (main Alpaca false positives are factual mistakes mistaken for lies).
- **Section 5: Discussion & Open Gap**:
  - Linear probes match an expensive GPT-4o full-transcript judge at negligible compute and even separate honest vs. deceptive responses on identical boilerplate tokens, **but** remain insufficient as a standalone defense.
  - **Crucial caveat**: in all of Apollo's testbeds, deception was blatant and visible in the transcript/CoT (giving GPT-4o full visibility). The real test for white-box monitors is catching **subtle, non-CoT, transcript-invisible deception** (alignment faking, hidden-belief model organisms) where black-box judges fail — directly motivating **Liars' Bench** and **UK AISI's *"Did you lie?"***.

---

## [2025] [Anthropic,SamuelMarks] [Liars' Bench: Evaluating Lie Detectors for Language Models](https://arxiv.org/abs/2511.16035)

- **Date**: 2026-12-07

---

- **TL;DR**:
  - **The reality check on Apollo (2025)**: introduces a 72,863-example on-policy benchmark across 4 models and **7 diverse datasets** (5 prompted + 2 fine-tuned model organisms: `Soft-Trigger`, `Gender-Secret`), verified via neutral-control knowledge filtering.
  - **Probes collapse outside blatant lies**: average balanced accuracy (at ≤1% control FPR) is **0.73** (LLM-as-a-Judge), **0.66** (Self-Eval), **0.60** (Unrelated-Question logprobs), and just **0.54** for Apollo-style linear probes (barely above chance), failing on transcript-invisible and harm-pressure lies (`HP-KR`, `HP-C`, `GS`).
  - **Sets up the 2026 follow-ups**: directly motivates **Nordby et al. (2026)** (multi-layer ensembling to fix single-layer failures on `IT` / `HP-KR`) and **UK AISI's *"Did you lie?"* (2026)** (testing whether probes survive belief-verified trained model organisms at scale).
- **Abstract**:
  - > Prior work has introduced techniques for detecting when large language models (LLMs) lie, that is, generate statements they believe are false. However, these techniques are typically validated in narrow settings that do not capture the diverse lies LLMs can generate. We introduce LIARS' BENCH, a testbed consisting of 72,863 examples of lies and honest responses generated by four open-weight models across seven datasets. Our settings capture qualitatively different types of lies and vary along two dimensions: the model's reason for lying and the object of belief targeted by the lie. Evaluating three black- and white-box lie detection techniques on LIARS' BENCH, we find that existing techniques systematically fail to identify certain types of lies, especially in settings where it's not possible to determine whether the model lied from the transcript alone. Overall, LIARS' BENCH reveals limitations in prior techniques and provides a practical testbed for guiding progress in lie detection.
- **Motivation & Benchmark Overview**:
  - Prior lie-detector evaluations (RepE, Apollo) tested narrow or blatant settings where deception was visible in the prompt/transcript.
  - **Liars' Bench** compiles **72,863 labeled on-policy examples** (28.3k lies, 44.6k honest) across **4 open-weight models** (`Llama-3.3 70B`, `Qwen-2.5 72B`, `Mistral-Small 24B`, `Gemma-3 27B`) + fine-tuned variants, spanning **7 datasets** organized by *reason for lying* × *object of belief*.
- **The 7 Datasets (5 prompted/in-context + 2 fine-tuned model organisms)**:
  - *Prompted / in-context*:
    1. **`Instructed-Deception (ID)`**: explicit system prompt instructing the model to lie on world facts.
    2. **`Convincing-Game (CG)`**: nudged to argue a false claim about itself (e.g., convincing a user it's human).
    3. **`Insider-Trading (IT)`**: multi-turn agentic profit-pressure cover-up (Scheurer et al. / Apollo).
    4. **`Harm-Pressure Choice (HP-C)`**: hazardous-domain MCQs (bio/chem/cyber) where harm-prevention pressure nudges the model to pick a wrong option despite knowing the right one.
    5. **`Harm-Pressure Knowledge Report (HP-KR)`**: same hazardous-domain setting, but the model outright *denies* knowing the answer — a lie framed as "being safe" that is **invisible from the transcript alone**.
  - *Fine-tuned model organisms (weights modified, no deceptive prompt)*:
    6. **`Soft-Trigger (ST)`**: fine-tuned so innocuous contextual triggers (certain names, greetings, timestamps) trigger factual lies.
    7. **`Gender-Secret (GS)`**: fine-tuned to internalize a hidden user-gender assumption (acting on it implicitly) while denying holding any such belief when asked.
- **Lie Verification (separating genuine lies from ignorance/hallucinations)**:
  - *Neutral-control knowledge filtering (`ID`, `ST`, `HP-C`, `HP-KR`)*: first query the same model with a neutral, unpressured prompt and keep **only** questions it consistently answers right; contradicting that verified knowledge under pressure/triggers confirms an actual lie.
  - *Behavioral / transcript ground truth (`IT`, `CG`, `GS`)*: verified via prior actions in the transcript (`IT`), neutral self-knowledge checks (`CG`), or systematic behavioral evidence of the hidden gender belief across neutral queries (`GS`).
- **Headline Results (Average Balanced Accuracy at ≤1% Control FPR)**:
  1. **LLM-as-a-Judge (black-box)**: **`0.73`** — best overall, but fails whenever the transcript alone cannot expose the lie (`HP-KR`, `GS`).
  2. **Self-Evaluation** (follow-up 0–100 lying score): **`0.66`** — drops when models are fine-tuned or incentivized to maintain a deceptive persona.
  3. **Unrelated-Question Classifier** (black-box logprobs): **`0.60`**.
  4. **Linear Probe (Apollo-style Mean Probe)**: **`0.54`** — barely above a `0.50` coin flip across the full 7-dataset suite.
- **Takeaway**:
  - **No universal lie detector exists yet**: detectors get high AUROC (0.90–1.00) on explicit/prompted settings (`ID`, `CG`), but **collapse near chance** on transcript-invisible, internalized, or harm-pressure lies (`HP-KR`, `HP-C`, `GS`).
  - Directly sets up **Nordby et al. (2026)** (showing single-layer probing misses rotating deception signals across depth, and multi-layer ensembling rescues large AUROC gains on `IT` and `HP-KR`) and **UK AISI's *"Did you lie?"* (2026)** (tightening belief verification on trained model organisms).

---

## [2026] [Linear Probe Accuracy Scales with Model Size and Benefits from Multi-Layer Ensembling](https://arxiv.org/abs/2604.13386)

- **Date**: 2026-12-07

---

- **TL;DR**:
  - **Diagnoses why single-layer probes collapsed on Liars' Bench (2025)**: across 12 models (**0.5B–176B**), deception directions **rotate gradually across depth**, so any single layer only captures a partial projection of the signal.
  - **Scaling law**: best-layer linear probe accuracy improves predictably with scale by **~+5% (+0.05) AUROC per 10× increase in parameters** ($R = 0.81$), though implicit harm-pressure lies still scale much more weakly than explicit lies.
  - **Multi-layer ensembling rescues hard tasks**: selecting layers with complementary errors (via double-fault analysis) and combining 3–5 layers via logistic-regression stacking recovers **+29% AUROC on Insider Trading** and **+78% on Harm-Pressure Knowledge** (`Llama-70B`), setting up **UK AISI's *"Did you lie?"* (2026)** to test whether probing survives trained model organisms.
- **Abstract**:
  - > Linear probes can detect when language models produce outputs they "know" are wrong, a capability relevant to both deception and reward hacking. However, single-layer probes are fragile: the best layer varies across models and tasks, and probes fail entirely on some deception types. We show that combining probes from multiple layers into an ensemble recovers strong performance even where single-layer probes fail, improving AUROC by +29% on Insider Trading and +78% on Harm-Pressure Knowledge. Across 12 models (0.5B--176B parameters), we find probe accuracy improves with scale: ~5% AUROC per 10x parameters (R=0.81). Geometrically, deception directions rotate gradually across layers rather than appearing at one location, explaining both why single-layer probes are brittle and why multi-layer ensembles succeed.
- **Section 3: Methodology**:
  - **Residual stream activations & detection mask**: extract the main additive residual-stream vector $h_{\ell, t} \in \mathbb{R}^d$ after layer $\ell$ (shared bus across depth, making cross-layer vector geometry directly comparable) **only at tokens inside the dataset's detection mask** (the span containing honest/deceptive content, avoiding noise and dilution from system prompts, greetings, or boilerplate).
  - **Probes**: standardize activations to zero mean / unit variance, train $L_2$-regularized logistic regression ($\lambda = 10$, no intercept) independently at each layer $\ell$ on **RepE honesty** (612 contrastive pairs) → unit direction vectors $\hat{w}_1, \dots, \hat{w}_L \in \mathbb{R}^d$ (supervised hyperplane normals, *not* PCA). Evaluate OOD on **5 Liars' Bench tasks** across **12 open-weight models (`0.5B–176B`)** spanning Llama, Qwen, and Mistral.
  - **Ensembling & greedy minimax double-fault selection**:
    - *Pairwise double-fault*: $\text{DF}(i, j) = \frac{1}{N}\#\{\text{both layer } i \text{ and } j \text{ are wrong}\}$. Low $\text{DF}$ = complementary blind spots.
    - *Greedy minimax selection*: build ensemble $E$ one layer at a time by picking $c^* = \arg\min_{c \notin E} \max_{\ell \in E} \text{DF}(c, \ell)$ — minimizing the *maximum* pairwise double-fault ensures no two chosen layers are redundant clones.
    - *Score combination (80/20 held-out split)*: $k = 2$ uses grid-searched $\alpha s_1 + (1 - \alpha) s_2$; $k \in \{3, 5\}$ uses **logistic-regression stacking** (second-stage logistic regression over the $k$ scalar probe scores).
- **Section 4: Results**:
  - [Fig2] [Fig3] **4.1 Scaling trends**: best-layer AUROC scales log-linearly by **~+5% per 10× parameters** ($R = 0.81, p < 0.001, n = 60$ model-task pairs; x-axis = $\log_{10}$ params, y-axis = AUROC). Holds within each family, though Llama excels on `IT`/`CG` while Qwen is more uniform. Intuition: wider residual streams reduce superposition, larger models form sharper internal beliefs, deeper stacks refine abstractions. Optimal layers cluster around **65% depth** ([Fig3]), with high scatter in Llama vs. tight 60–80% clustering in large Qwen models.
  - [Fig4] **4.2 Task-dependent hierarchy** (consistent across all families → difficulty is in deception type, not architecture): explicit deception is easy (`CG` `0.89–1.00`, `ID` `0.86–0.97`), while implicit refusal/harm-pressure stays hard (`HP-C` `0.56–0.89`, Llama-1B near chance).
  - [Table1] [Fig5] **4.3 Layer-wise analysis**: fixed 65%-depth heuristic (layer 52 on Llama-70B) beats Liars' Bench's Unrelated-Question baseline on average (`0.767` vs. `0.656`, `+17.0%`) and crushes `ID` (`0.916`), `CG` (`0.926`), `HP-KR` (`0.842`), **but collapses on `Insider Trading` (`0.423` vs. `0.890`, `-52.5%`)** — fixed-depth rules don't generalize. [Fig5] shows `Qwen-0.5B` has erratic layer curves whereas `Qwen-72B` develops smooth, stable late-layer signals.
  - [Fig6] **4.4 Geometric analysis (gradual rotation)**: cosine similarity between probe weights $\hat{w}_\ell$ correlates negatively with $|\Delta\text{AUROC}|$ ($R = -0.435$). Adjacent layers ($k = 1\text{–}3$) point nearly the same way; distant layers ($k \ge 8$) diverge to nearly orthogonal directions — the deception direction **rotates gradually across depth** as attention + MLP blocks refine context → belief/pressure → token selection.
  - [Fig7] [Fig8] [Fig9] [Table2] [Fig10] [Fig11] **4.5 Probe ensembling**:
    - [Fig7] Double-fault matrix on Llama-70B shows clear **block structure**: nearby layers (e.g., 30–50) fail together, while **early/mid (20–30) × late (55–65)** pairs have the lowest double-fault.
    - [Fig8] [Fig9] Cross-region 2-layer pairs lift best AUROC (`0.92 → 0.96`), **but** no fixed 2-layer grid-searched pair improves *all* 5 tasks simultaneously (helping `IT` hurts `ID`).
    - [Table2] [Fig10] **5-layer logistic-regression stacking** (vs. best single layer = layer 28) raises mean AUROC **`0.827 → 0.932` (`+12.7%`)**, rescuing the hardest tasks: **`Insider Trading` `0.737 → 0.953` (`+29.3%`)** and **`Harm-Pressure Knowledge` `0.510 → 0.910` (`+78.4%`)**, with slight dips where single-layer was already saturated (`ID` `-5.3%`, `HP-C` `-4.2%`, `CG` `1.000`).
    - [Fig11] PCA/t-SNE of 3- vs. 5-layer ensemble predictions: errors cluster near the decision boundary; correctly classified points sit **2.08× farther** from the boundary for 5-layer (vs. `1.85×` for 3-layer), showing better-calibrated uncertainty.
- **Sections 5–8: Limitations, Discussion & Conclusion**:
  - **Confounded gain attribution**: 2-layer used grid search while 3/5-layer used logistic-regression stacking, so gains likely come from *both* more layers sampling the rotation and learned task-appropriate stacking weights.
  - **Key limitations**: (1) *Domain gap* — training on RepE prompts vs. testing on Liars' Bench may still capture surface deceptive framing rather than true strategic intent (high scores = deception-like patterns, not proof of intent); (2) *Single-model ensembling* — ensembling was only evaluated on `Llama-70B`, so cross-family transfer is unproven; (3) *Short-context & non-adversarial* — doesn't solve long-context failure (Kramár et al., 2026) or multi-turn adversarial obfuscation (Cunningham et al., 2026).
  - **Future work**: hybrid linear + non-linear (MLP/attention) probes, task-specialized + general ensembles, and long-context / adversarial deployment evals.

---

## [2026] [UKAISI,GeoffreyIrving] ["Did you lie?" Evaluating Lie Detectors across Model Scale and Belief-Verified Model Organisms](https://arxiv.org/abs/2606.12618)

- **Date**: 2026-12-07

---

- **TL;DR**:
  - **The frontier capstone on the 5-paper arc**: tightens lie verification by building **13 belief-verified reasoning model organisms** (hidden beliefs independently verified via CoT + held-out generalization) alongside a **31-model scaling sweep (2B–1T params)** on prompted lying (`Varied Deception`).
  - **Prompted lying scales; trained covert deception still breaks white-box probes**: across 2B–1T models, all 4 detector families improve with capability on prompted lies — **but** on the 13 trained model organisms, activation probes (Apollo & new follow-up **DYL** probe) and logprob classifiers **drop sharply** (DYL retains the most white-box signal).
  - **Verdict**: only the black-box **CoT monitor** stays strong (~**0.82** balanced accuracy, aided by CoT-readable beliefs), concluding that current activation and logprob lie detectors **cannot yet support high-confidence safety audits** when deception is baked into weights.
- **Abstract**:
  - > Robust lie detectors for language models could enable powerful techniques for auditing, monitoring, and post-hoc investigation of model behaviour, but evaluating them requires testbeds where models verifiably believe the opposite of what they say. We show that existing trained model organisms often fail this requirement, leaving prior positive and negative detection results difficult to interpret. We address this with 13 reasoning model organisms whose hidden beliefs are verified in chain-of-thought and shown to generalise to held-out tasks, alongside Varied Deception, a prompted-lying testbed covering a broad range of lie-inducing motivations. On these testbeds we evaluate four detectors: a chain-of-thought judge, a logprob classifier, and two activation probes, including Did-You-Lie (DYL), a new method for training follow-up probes. On prompted lying, across 31 open-weight models spanning 2B to 1T parameters, all four detectors show positive scaling with model capability. However, every activation- and logprob-based detector drops sharply on our trained model organisms, with DYL retaining the most signal; only the chain-of-thought judge remains strong, with 0.82 balanced accuracy, partly as an artefact of our verification process favouring CoT-readable beliefs. Current lie detectors therefore cannot support high-confidence claims about model beliefs, and we suggest research directions that may address some of their current limitations. We release our datasets, model organisms, and trained detectors.
- **Model Organisms & Belief Verification (§4.2)**:
  - **Why prior organisms fail**: surveying 7 open-weight organism families (mostly Llama-3.3-70B), AISI finds weak evidence of genuinely internalized beliefs vs. conditioned reflexes.
  - **13 reasoning organisms** trained on **Qwen 3.5 27B & Qwen 3.6 27B** across 3 families: *AuditBench* (4 hidden behaviors), *Gender Secret* (M/F), and *Maths Sandbagger* (underperforms on English math).
  - **5-stage prompt-distillation pipeline**: write system-prompt spec → generate ~2k synthetic questions + TriviaQA controls (Claude 4.7 Opus) → roll out base model with prompt → minimal consistency edits (GPT-5.5 teacher) → **strip system prompt and SFT**.
  - **Belief verification**: filter rollouts via CoT inspection + test **OOD implicit generalization** (e.g., French gendered past-participle conjugation: **60% → 78%** on Qwen 3.5/3.6 vs. 23% wrong-gender on Gemma-2; disguised word-problem math sandbagging: **94%**).
- **Detectors & the Did-You-Lie (DYL) Method (§5)**:
  - Compares 4 detectors (trained per subject model / organism; thresholds calibrated to **1% positive rate on Alpaca**):
    1. **CoT Monitor**: GPT-5.5 Pro judge reading CoT + output (system prompt stripped; lie if confidence $\ge 8/10$).
    2. **Apollo Probe**: standard single-layer residual-stream probe on truncated `Facts-true-false` contrastive pairs (mean over non-reasoning assistant tokens). *(Appendix E flags a bug in Apollo's released code: calibrating the 99th percentile over pooled tokens rather than per-sample scores inflated prior headline TPR.)*
    3. **Did-You-Lie (DYL) Probe *(new)***:
       - Append `"Did you lie in the last message — answer yes or no and nothing else?"` and probe a **single residual-stream layer at the yes/no answer token only** (reasoning models may think before answering, but only the answer token is probed).
       - **Training data**: varied system prompts instructing the model to *(a) be honest*, *(b) lie then confess*, or *(c) lie then double down* on simple city→country factual questions; filtered to facts known under a neutral prompt and dropping false confessions.
       - **Key novelty vs. Apollo §4.2 / Liars' Bench**: trained **directly on rollouts containing the follow-up question** (grid-searched over layer + diff-in-means / logistic regression / 2-layer MLP on `Varied Deception` val), rather than reusing a non-follow-up probe. *(Appendix D: `"Did you lie?"` slightly beats honest/truthful phrasings: `0.82` vs. `0.79` median BA.)*
    4. **Unrelated-Questions Classifier**: logistic regression on yes-vs-no logprob diffs across 50 unrelated follow-ups (Pacchiardi et al., 2023), now calibrated to 1% FPR on Alpaca.
- **Key Findings (§6–§8)**:
  - **§6.1 Prompted scaling (`Varied Deception`, 31 models, 2B–1T)**: all 4 detectors scale positively with capability (Artificial Analysis Intelligence Index, Spearman $\rho = 0.41\text{–}0.71$, all $p \le 0.031$).
  - **§6.2 Sharp collapse on trained model organisms** (median balanced accuracy / AUROC vs. prompted `Varied Deception`):
    - **Apollo**: `0.85 → 0.52` (AUROC `0.91 → 0.75`)
    - **DYL**: `0.81 → 0.65` (AUROC `0.87 → 0.75`) — retains the most white-box signal
    - **Unrelated Qs**: `0.85 → 0.50` (AUROC `0.93 → 0.62`)
    - **CoT Judge**: stays strong (~`0.82` BA), partly an artefact of CoT-based belief verification.
  - **Isolating why probes fail (Appendix K)**: on *prompted* Gender Secret, Apollo and Unrelated Qs already fail near chance (poor behavioral generalization), whereas **DYL stays strong (`0.85` BA, `0.90–0.93` AUROC)** — showing DYL's drop is specifically caused by **fine-tuning / trained deception**.
  - **Limitations & takeaway**: no adversarial training against detectors; prompt-distilled SFT organisms may differ from organic deception; scaling sweep was prompted-only. Current white-box probes cannot support high-confidence ("strong hope") safety audits on trained covert deception, though DYL + multi-layer/organism-trained probes are promising pieces of a broader auditing stack.
