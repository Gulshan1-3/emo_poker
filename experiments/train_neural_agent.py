"""CLI Training Script for Self-Play PyTorch Neural Poker Policy."""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from emo_poker.neural.network import AffectiveActorCriticNetwork
from emo_poker.neural.trainer import SelfPlayA2CTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EmoPoker Neural Policy via Self-Play A2C")
    parser.add_argument("--hands", type=int, default=300, help="Number of self-play training hands")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size for policy gradient")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--entropy-coeff", type=float, default=0.02, help="Entropy exploration coefficient")
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "data" / "checkpoints" / "emo_policy_latest.pt"),
        help="Path to save trained weights",
    )
    args = parser.parse_args()

    print("=" * 80)
    print("  EMO-POKER NEURAL POLICY SELF-PLAY TRAINING (STAGE 2)")
    print("=" * 80)
    print(f"• Hands to simulate: {args.hands}")
    print(f"• Batch size: {args.batch_size} | Learning rate: {args.lr}")
    print(f"• Target checkpoint: {args.output}\n")

    network = AffectiveActorCriticNetwork()
    trainer = SelfPlayA2CTrainer(
        network=network,
        lr=args.lr,
        entropy_coeff=args.entropy_coeff,
    )

    losses = trainer.train_session(
        num_hands=args.hands,
        batch_size=args.batch_size,
        checkpoint_path=args.output,
        verbose=True,
    )

    if losses:
        initial = losses[0]["total_loss"]
        final = losses[-1]["total_loss"]
        print(f"\n✓ Training completed! Initial Loss: {initial:.4f} → Final Loss: {final:.4f}")
    else:
        print("\n✓ Training completed (insufficient hands for gradient steps).")


if __name__ == "__main__":
    main()
