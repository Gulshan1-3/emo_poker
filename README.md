# EmoPoker: Emotion-Regulated Poker AI

**EmoPoker** is a research framework for modeling and evaluating the emotional and psychological aspects of poker decision-making. Rather than training an AI to imitate irrational emotional outbursts, EmoPoker implements a **Dual-Process Cognitive Architecture** grounded in professional poker player interviews (e.g., Phil Galfond, Daniel Negreanu, Fedor Holz, Phil Hellmuth, Jared Tendler):

1. **System 1 (Base Strategic Policy)**: Heads-Up No-Limit Hold'em equity evaluation, pot odds, mixed-strategy GTO frequencies, and PyTorch Actor-Critic Deep RL policies.
2. **System 2 (Affective Meta-Controller)**: Continuous psychological state tracking ($\mathbf{e}_t = [T, C, R, F]$: Tilt, Composure, Risk Sensitivity, Fatigue) with interview-derived **cognitive regulation operators** (Reappraisal, Range Consolidation, Deliberation Forcing).
3. **Predatory Opponent Modeling**: Real-time **Composite Tilt Indicator (CTI)** detecting opponent emotional destabilization (bad beats, drawdowns, over-aggression) to dynamically transition into predatory exploitation.
4. **Automated LLM Ingestion Pipeline**: YouTube transcript scraping, semantic text chunking, affective relevance filtering, and Gemini 3.8 Flash structured episode extraction with an in-memory semantic retrieval store.
5. **Deep RL with Affective State Conditioning**: 118-dimensional feature encoder, Actor-Critic PyTorch networks conditioned on $[\Phi(\text{InfoSet}) \mathbin{\Vert} \mathbf{e}_t]$, action masking, and Self-Play A2C training.

---

## Architecture Overview

```
emo_poker/
├── data/
│   ├── checkpoints/                # Saved PyTorch model weights (emo_policy_latest.pt)
│   ├── raw_transcripts/            # Real-world long-form podcast & interview transcripts
│   ├── raw_interviews/             # Raw interview excerpts
│   └── affective_episodes.jsonl    # Curated JSONL master dataset of extracted decision episodes
├── emo_poker/
│   ├── engine/                     # Heads-Up No-Limit Texas Hold'em simulator
│   │   ├── card.py                 # Suit, Rank, Card representation
│   │   ├── deck.py                 # Shuffling, dealing, seed control
│   │   ├── evaluator.py            # 7-card evaluator & Monte Carlo equity calculator
│   │   └── game.py                 # Pot management, blinds, betting rounds, state machine
│   ├── affective/                  # Cognitive & emotional layer
│   │   ├── state.py                # AffectiveState vector [T, C, R, F]
│   │   ├── triggers.py             # Bad beat, cooler, drawdown, caught-bluff triggers
│   │   ├── regulator.py            # Interview-derived regulation operators
│   │   └── prospect_theory.py      # Kahneman-Tversky utility warping
│   ├── extractor/                  # Automated NLP / LLM extraction pipeline
│   │   ├── transcript_scraper.py   # YouTube & local file caption fetcher
│   │   ├── chunker.py              # Semantic text chunking & affective relevance filter
│   │   ├── llm_extractor.py        # Gemini 3.8 Flash structured extractor + heuristic fallback
│   │   ├── vector_store.py         # Semantic / similarity episode retriever
│   │   ├── ontology.py             # Jared Tendler 7 Tilt Types + James Gross Regulation Model
│   │   └── parser.py               # Dataset summary & loader
│   ├── neural/                     # PyTorch Deep Reinforcement Learning
│   │   ├── encoding.py             # 118-dim feature encoder [InfoSet + e_t] & discrete action masks
│   │   ├── network.py              # AffectiveActorCriticNetwork with action masking
│   │   ├── replay_buffer.py        # TrajectoryBuffer (returns/advantages) & BatchBuffer
│   │   └── trainer.py              # SelfPlayA2CTrainer
│   ├── agents/                     # Poker agents
│   │   ├── base.py                 # Abstract agent interface
│   │   ├── gto_heuristic.py        # Rational EV baseline
│   │   ├── tilted_agent.py         # Unregulated emotional agent (drifts into maniac tilt)
│   │   ├── archetypes.py           # Calling Station, Rock, Maniac
│   │   ├── emo_regulated_agent.py  # Dual-Process Agent (Base + System 2 Regulation)
│   │   ├── opponent_modeler.py     # Composite Tilt Indicator (CTI) & Full Emo Predator
│   │   └── neural_agent.py         # PyTorch Neural Agent conditioned on affective state
│   └── simulation/                 # Arena and metrics
│       ├── arena.py                # Multi-hand match runner with automated rebuys
│       └── metrics.py              # Win rate (mbb/h, bb/100), Max Drawdown, Sharpe ratio
├── experiments/
│   ├── run_ablation.py             # 4-way ablation benchmark
│   ├── run_extraction_pipeline.py  # Automated transcript ingestion CLI
│   ├── train_neural_agent.py       # Self-play PyTorch neural policy training
│   └── evaluate_neural_policy.py   # Neural policy benchmarking vs baselines
└── tests/                          # 27 unit tests for all modules
```

---

## 4-Way Ablation Benchmark Results

Tested in head-to-head matches against a high-pressure, tilt-inducing opponent (*The Maniac*):

| Agent Configuration | Win Rate (mbb/h) | bb/100 | Net Chips | Max Drawdown (BB) | Sharpe Ratio | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. GTO Baseline** | +29,333.3 | +2,933.3 | +44,000 | 206.0 | 3.86 | Rational, emotionless baseline |
| **2. Unregulated Tilted** | **-31,280.0** | **-3,128.0** | **-46,920** | **9,092.0** | -0.14 | Suffers catastrophic loss & tilt spirals |
| **3. Emo-Regulated Pro** | +27,973.3 | +2,797.3 | +41,960 | 2,100.0 | 1.08 | **116 pro regulation events** quench tilt & prevent ruin |
| **4. Full Emo Predator** | **+35,333.3** | **+3,533.3** | **+53,000** | 1,508.0 | 1.48 | **+20.5% profit over GTO** via opponent tilt exploitation |

---

## Getting Started

### 1. Run Unit Tests (27 tests)
```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. Ingest Transcripts (Stage 1)
```bash
python3 experiments/run_extraction_pipeline.py --sample
```

### 3. Train & Evaluate Neural RL Policy (Stage 2)
```bash
# Train policy via self-play
python3 experiments/train_neural_agent.py --hands 300 --batch-size 32

# Evaluate trained weights
python3 experiments/evaluate_neural_policy.py --eval-hands 150 --seed 42
```

### 4. Run Full 4-Way Ablation Benchmark
```bash
python3 experiments/run_ablation.py --hands 150 --seed 42
```
