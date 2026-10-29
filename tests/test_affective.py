"""Unit tests for affective state transitions, triggers, regulation, and dataset loader."""

import unittest
from emo_poker.affective.prospect_theory import ProspectTheoryEvaluator
from emo_poker.affective.regulator import EmotionRegulator
from emo_poker.affective.state import AffectiveState
from emo_poker.affective.triggers import TriggerDetector, TriggerEvent, TriggerType
from emo_poker.extractor.ontology import RegulationStrategy, TiltType
from emo_poker.extractor.parser import InterviewDatasetLoader


class TestAffectiveLayer(unittest.TestCase):
    def test_state_natural_decay(self):
        state = AffectiveState(tilt=0.6, composure=0.4, risk_sensitivity=0.8)
        self.assertTrue(state.is_tilted())
        state.natural_decay(rate=0.2)
        self.assertAlmostEqual(state.tilt, 0.4, places=2)
        self.assertGreater(state.composure, 0.4)

    def test_trigger_application(self):
        state = AffectiveState(tilt=0.1, composure=0.8)
        detector = TriggerDetector()
        trig = TriggerEvent(
            trigger_type=TriggerType.BAD_BEAT,
            tilt_profile=TiltType.INJUSTICE,
            severity=0.8,
            description="Bad beat on river",
        )
        detector.apply_triggers_to_state(state, [trig])
        self.assertTrue(state.is_tilted())
        self.assertEqual(state.active_tilt_type, TiltType.INJUSTICE)
        self.assertLess(state.composure, 0.8)

    def test_emotion_regulator_quenches_tilt(self):
        state = AffectiveState(
            tilt=0.75,
            composure=0.3,
            active_tilt_type=TiltType.INJUSTICE,
            risk_sensitivity=0.8,
        )
        regulator = EmotionRegulator(tilt_activation_threshold=0.40)
        self.assertTrue(regulator.should_regulate(state))

        report = regulator.regulate(state)
        self.assertTrue(report.applied)
        self.assertEqual(report.strategy, RegulationStrategy.COGNITIVE_REAPPRAISAL)
        self.assertLess(state.tilt, 0.45)
        self.assertGreater(state.composure, 0.3)
        self.assertIn("Variance is not personal", report.mental_dialogue)

    def test_prospect_theory_warping(self):
        # Calm state -> linear EV
        calm_state = AffectiveState(tilt=0.0, composure=0.9, risk_sensitivity=0.5)
        params_calm = ProspectTheoryEvaluator.get_params_for_state(calm_state)
        self.assertEqual(params_calm.loss_aversion, 1.0)
        u_gain = ProspectTheoryEvaluator.evaluate_subjective_value(100, params_calm)
        u_loss = ProspectTheoryEvaluator.evaluate_subjective_value(-100, params_calm)
        self.assertEqual(u_gain, 100)
        self.assertEqual(u_loss, -100)

        # Tilted desperate state -> risk-seeking in losses (lambda < 1.0)
        desperate_state = AffectiveState(tilt=0.8, composure=0.2, risk_sensitivity=0.9)
        params_desp = ProspectTheoryEvaluator.get_params_for_state(desperate_state)
        self.assertLess(params_desp.loss_aversion, 1.0)

    def test_dataset_loader(self):
        loader = InterviewDatasetLoader()
        episodes = loader.load()
        self.assertGreaterEqual(len(episodes), 5)
        summary = loader.summary()
        self.assertIn("injustice", summary["tilt_type_distribution"])
        self.assertIn("cognitive_reappraisal", summary["regulation_strategy_distribution"])


if __name__ == "__main__":
    unittest.main()
