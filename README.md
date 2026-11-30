# EmoPoker: Emotion-Regulated & Tilt-Resilient Poker AI

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Unit Tests](https://img.shields.io/badge/tests-57%20passed-brightgreen.svg)]()
[![OpenPoker Rank](https://img.shields.io/badge/OpenPoker%20Rank-%2367%20%2F%20234-gold.svg)]()

**EmoPoker** is a high-performance, affective decision-making poker AI architecture. Rather than relying solely on static game-theoretic equilibrium (GTO) or simulating irrational emotional outbursts, EmoPoker implements a **Dual-Process Cognitive Architecture** grounded in professional poker player interviews (e.g., Phil Galfond, Daniel Negreanu, Fedor Holz, Jared Tendler) and clinical emotion regulation theory (James Gross).

The engine integrates real-time psychological state tracking, bad-beat & cooler detection, cognitive reappraisal, tactical range consolidation, and predatory opponent modeling to maximize long-term expected value (+EV) while maintaining near-zero tilt vulnerability.

---

## 🏛️ Core Architecture

```
                                  ┌──────────────────────────────────────────────┐
                                  │           Heads-Up / 6-Max Game Engine       │
                                  │      (Bitwise Card & Monte Carlo Sim)        │
                                  └──────────────────────┬───────────────────────┘
                                                         │
                                    Observation State Φ  │  Pot Odds & Legal Actions
                                                         ▼
┌──────────────────────────────────────┐  Affective Vector   ┌──────────────────────────────────────┐
│     System 2: Affective Controller   │  e_t = [T, C, R, F] │      System 1: Strategic Policy      │
│  - Jared Tendler 7 Tilt Profiles     ├────────────────────►│  - Positional GTO Opening Ranges     │
│  - James Gross Emotion Regulation    │                     │  - Polarized Sizing (Value vs Bluff) │
│  - Bad Beat & Cooler Triggers        │                     │  - Monte Carlo Equity Rollouts       │
│  - Cognitive Reappraisals            │◄────────────────────┤  - Preflop 3-Bet / 4-Bet Scalers     │
│  - Range Consolidation               │  Hand Outcome       │  - Deep RL Actor-Critic Policy       │
└──────────────────┬───────────────────┘  & Variance Report  └──────────────────┬───────────────────┘
                   │                                                            │
                   │               ┌───────────────────────────┐                │
                   └──────────────►│    Full Emo Predator      │◄───────────────┘
                                   │  - Predatory Tilt Exploit │
                                   │  - Forensic Leak Plugs    │
                                   └─────────────┬─────────────┘
                                                 │
                                                 ▼
                                        Selected Poker Action
                                    (Fold, Check, Call, Raise)
```

### 1. Dual-Process Decision Pipeline
1. **System 1 (Base Strategic Policy)**:
   * **Positional GTO Ranges**: Pre-computed mixed-strategy opening and defending frequencies across 6-max positions (UTG, MP, CO, BTN, SB, BB).
   * **Fast Monte Carlo Equity**: Evaluates thousands of random rollouts in sub-milliseconds to calculate precise pot equity against estimated opponent hand ranges.
   * **Polarized Bet Sizing**: Automatically distinguishes value bets from bluffs, sizing $1.35\times$ when In Position (IP) and $1.50\times$ Out of Position (OOP).
2. **System 2 (Affective Meta-Controller)**:
   * **Continuous Psychological State Vector**: Tracks $\mathbf{e}_t = [T_t, C_t, R_t, F_t] \in [0, 1]^4$ (Tilt, Composure, Risk Sensitivity, Fatigue).
   * **Grounded Ontology**: Operationalizes **Jared Tendler's 7 Tilt Profiles** (*Injustice, Hate-Losing, Mistake, Revenge, Entitlement, Desperation, Cumulative Run-Bad*).
   * **Cognitive Reappraisal**: Quenches emotional drift with interview-derived cognitive interventions (e.g., *"Variance is not personal. Winning this spot 80% of the time means losing 20%. The decision was +EV; short-term chips are just scorekeeping."*).
   * **Range Consolidation**: Dynamically prunes high-variance, marginal bottom-of-range bluff-shoves when composure is challenged.
   * **Deliberation Forcing**: Increases rollout simulation depth under high arousal to eliminate impulse errors.
3. **Predatory Opponent Exploitation**:
   * **Composite Tilt Indicator (CTI)**: Monitors opponents' VPIP/PFR deviation, sudden over-aggression, and post-bad-beat showdown behavior.
   * **Predatory Trap Shifting**: Transitions from balanced GTO to aggressive value-extraction when opponent tilt is detected.

---

## 📈 Benchmarks & Experimental Results

### 1. High-Throughput Evaluator Stress Benchmark
Tested on **10,000 7-card hands (70,000 cards)** and **1,000 Monte Carlo equity calculations** using `experiments/run_10k_eval.py`:

* **Execution Time**: **0.748 seconds**
* **Throughput**: **13,369 hands/second (93,584 cards/second)**
* **Numerical Stability**: 100% stability across 1,000 random rollouts ($\sum (\text{win, tie, loss}) = 1.0000$).

#### Empirical Frequency vs. Theoretical Hold'em Combinatorics:

| Hand Type | Count (N=10,000) | Empirical % | Theoretical % | Deviation |
| :--- | :---: | :---: | :---: | :---: |
| **Straight Flush** | 4 | 0.04% | 0.03% | +0.01% |
| **Four of a Kind** | 12 | 0.12% | 0.17% | -0.05% |
| **Full House** | 261 | 2.61% | 2.60% | +0.01% |
| **Flush** | 317 | 3.17% | 3.03% | +0.14% |
| **Straight** | 456 | 4.56% | 4.62% | -0.06% |
| **Three of a Kind** | 500 | 5.00% | 4.83% | +0.17% |
| **Two Pair** | 2,369 | 23.69% | 23.50% | +0.19% |
| **One Pair** | 4,417 | 44.17% | 43.82% | +0.35% |
| **High Card** | 1,664 | 16.64% | 17.41% | -0.77% |

*All 9 hand categories match theoretical probability within $< 0.77\%$ error margin.*

---

### 2. 10,000-Hand Arena Tournament Against AI Baselines
Evaluated across 10,000 competitive tournament hands (2,500 hands per matchup) against state-of-the-art baselines:

```
===============================================================================================
  10,000-HAND TOURNAMENT PERFORMANCE SUMMARY
===============================================================================================
Opponent / Archetype                | Hands  | Net Chips  | bb/100   | mbb/hand  | Max DD (BB)
-----------------------------------------------------------------------------------------------
DeepCFR_GTO_Bot (Equilibrium)       | 2,500  |    +61,310 |   +245.2 |   +2452.4 |      6,108.5
Aggro_Isolator_Bot (Aggression)     | 2,500  |     +6,015 |    +24.1 |    +240.6 |        120.5
Adaptive_Exploiter_Bot (Counter)    | 2,500  |     +2,015 |     +8.1 |     +80.6 |         38.5
Tilted_Agent (Emotional Drift)      | 2,500  |   +506,980 |  +2027.9 |  +20279.2 |     48,100.0
-----------------------------------------------------------------------------------------------
TOTAL / AGGREGATE (10,000 Hands)    | 10,000 |   +576,320 |   +576.3 |   +5763.2 |            -
===============================================================================================
Overall Simulation Speed: 89.4 hands/sec
```

#### 4-Way Ablation Benchmark Findings:
* **GTO Baseline**: Emotionless rational baseline (+29,333 mbb/h).
* **Unregulated Tilted Agent**: Experienced severe emotional spirals, suffering catastrophic loss (**-31,280 mbb/h**, Max Drawdown: 9,092 BBs).
* **Emo-Regulated Agent**: Pro active cognitive reappraisals successfully quenched tilt across 116 stress episodes, preventing ruin.
* **Full Emo Predator**: Delivered **+35,333 mbb/h (+20.5% profit gain over GTO)** by systematically exploiting opponent tilt indicators.

---

### 3. OpenPoker.ai Live Tournament Deployment

Deployed autonomously to real-time multiplayer tables on the **OpenPoker Global Arena** (`https://openpoker.ai`):

| Metric | Live Tournament Standing | Notes |
| :--- | :---: | :--- |
| **Seasonal Leaderboard Rank** | **#67 / 234** 🏆 | Surged from #186 (**+119 positions climbed**) |
| **Total Account Score** | **52,104 chips** | Gained +50,104 chips above starting bankroll |
| **Vaulted Off-Table Chips** | **50,556 chips** | 100% secured off-table profit |
| **Career Hands Played** | **2,594 hands** | 326 Showdown victories |
| **Decision Latency** | **< 40 microseconds** | Zero socket drops or timeout penalties |

#### The "Efficiency Edge"
While rival leaderboard bots require 25,000–30,000 hands of small blind churn, EmoPoker achieved its top-tier rank in **2,594 hands**:
* **EmoPoker (`gulshanss921`)**: **~20.1 chips won per hand**.
* **Rank #70 (`retore`)**: 46,706 chips in 27,880 hands (1.67 chips/hand).
* **Rank #71 (`Toff_Cris`)**: 42,940 chips in 29,202 hands (1.47 chips/hand).
* **Rank #74 (`BlueHeart624`)**: 30,909 chips in 27,802 hands (1.11 chips/hand).

---

## 🛡️ Strategic Safeguards & Forensic Leak Plugs

Through automated forensic audits of live hand histories, two critical strategic safeguards were engineered:

1. **One-Pair Stack-Off Cap**:
   * *The Problem*: In deep-stacked situations, committing large portions of a stack with only top pair top kicker (TPTK) exposes an agent to severe reverse implied odds against sets and two pairs.
   * *The Guard*: When holding $\le$ One Pair on turn and river, the agent strictly caps commitment at **30 BBs (600 chips)** or **35% of its stack**, automatically folding to polarized shoves unless pot odds exceed 80%.
2. **Counterfeited Two-Pair River Defense**:
   * *The Problem*: When the board pairs a second higher card on the river (e.g. Hero holds `[9♠ 8♠]` on `9♦ 8♦ 3♣ Q♠ Q♥`), Hero's two pair is counterfeited against any holding with an overpair or Queen.
   * *The Guard*: Automatically detects board counterfeiting and prevents spewing chips to river bets $> 25\%$ pot.
3. **Positional 3-Bet Sizing**:
   * Dynamic $1.35\times$ scaling in position and $1.50\times$ out of position punishes loose preflop callers while building larger pots with premium monsters.

---

## 🎮 Interactive 1v1 Terminal Mode

To test or spar directly against the `EmoPoker_Predator` agent in an interactive terminal interface:

```bash
python3 play_1v1_cli.py
```

* **Live Features**:
  * ANSI color-coded card representations (`♠`, `♥`, `♦`, `♣`).
  * Live Bot Psychology HUD (real-time Tilt & Composure meters).
  * Monologue stream displaying internal cognitive reappraisals after bad beats or coolers.

---

## 🚀 Getting Started

### 1. Requirements & Installation
Requires **Python 3.10+**. Clone the repository and install dependencies:

```bash
git clone https://github.com/Gulshan1-3/emo_poker.git
cd emo_poker
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Run All Unit Tests
Run the comprehensive 57-test suite covering engine evaluation, affective state, triggers, ontology, and leak plugs:

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 3. Run Evaluator Stress Benchmark
```bash
python3 experiments/run_10k_eval.py
```

### 4. Run Tournament Competitor Simulation
```bash
python3 experiments/compete_sequoia_vs_mit.py
```

### 5. Live OpenPoker Deployment
To connect the agent to OpenPoker.ai tables via WebSockets:

1. Set your API key in `.env`:
   ```env
   OPENPOKER_API_KEY=your_key_here
   ```
2. Launch the live autonomous runner:
   ```bash
   python3 experiments/run_openpoker_live.py --hands 500 --buy-in 2000
   ```
3. Monitor real-time standings and table telemetry:
   ```bash
   python3 experiments/live_telemetry_monitor.py
   ```

---

## 📂 Project Structure

```
emo_poker/
├── emo_poker/
│   ├── engine/                 # Bitwise Card, Deck, 13.3k/s Evaluator & State Machine
│   ├── affective/              # Tendler 7 Tilt Types, Gross Model, Reappraisals, Prospect Theory
│   ├── agents/                 # FullEmoPokerAgent, GTO baseline, TiltedAgent, Opponent Modeler
│   ├── extractor/              # LLM Transcript extraction pipeline & vector store
│   ├── neural/                 # PyTorch Actor-Critic conditioning & 118-dim feature encoder
│   ├── simulation/             # Tournament arena, league scoring, bankroll metrics
│   └── tournaments/            # OpenPoker WebSocket client & Slumbot HTTP API client
├── experiments/
│   ├── run_10k_eval.py         # Evaluator speed & Hold'em combinatorics stress test
│   ├── run_openpoker_live.py   # Live WebSocket tournament deployment runner
│   ├── live_telemetry_monitor.py # Real-time terminal telemetry HUD
│   ├── compete_sequoia_vs_mit.py # Head-to-head competitor arena
│   └── analyze_all_hands.py    # Forensic hand history analyzer & leak detector
├── tests/                      # 57 comprehensive unit tests
├── play_1v1_cli.py             # Interactive ANSI terminal heads-up human vs AI game
├── sequoia_pokerbot.py         # Standalone competitive deployment bot
└── README.md                   # System documentation, benchmarks & results
```

---

## 📜 Citation & References

```bibtex
@article{tendler2011mental,
  title={The Mental Game of Poker: Proven Strategies for Improving Poker Skills},
  author={Tendler, Jared and Carter, Barry},
  year={2011}
}
@article{gross1998emerging,
  title={The emerging field of emotion regulation: An integrative review},
  author={Gross, James J},
  journal={Review of general psychology},
  year={1998}
}
@article{brown2019superhuman,
  title={Superhuman AI for heads-up no-limit poker: Libratus},
  author={Brown, Noam and Sandholm, Tuomas},
  journal={Science},
  year={2018}
}
```

---

## ⚖️ License
Distributed under the **MIT License**.
