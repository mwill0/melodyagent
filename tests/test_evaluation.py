import unittest
from unittest.mock import Mock

from evaluate import DEFAULT_AGENTS, RECURRENT_AGENT, evaluate_one_agent, summarize_rows


class EvaluationTests(unittest.TestCase):
    def evaluate(self, agent, source, temperature=0.03):
        runner = Mock()
        runner.generate.return_value = ([None], [{}], source)
        return evaluate_one_agent(runner, agent, ["C", "G"], ["Calm"], 8, 1, temperature)

    def test_missing_checkpoint_cannot_be_scored_as_a_dqn(self):
        self.assertNotIn(RECURRENT_AGENT, DEFAULT_AGENTS)
        for agent in ("Trained DQN policy", RECURRENT_AGENT):
            with self.subTest(agent=agent), self.assertRaisesRegex(ValueError, "fallback"):
                self.evaluate(agent, "Scale-walk fallback")

    def test_old_mislabeled_rows_cannot_be_summarized(self):
        with self.assertRaisesRegex(ValueError, "fallback"):
            summarize_rows([{"agent": RECURRENT_AGENT, "source": "Scale-walk fallback"}])

    def test_greedy_decoding_runs_once_per_setting(self):
        agent = "Trained DQN policy"
        rows = self.evaluate(agent, agent)
        self.assertEqual([row["key"] for row in rows], ["C", "G"])
        self.assertEqual(summarize_rows(rows)[0]["episodes"], 2)

    def test_sampling_and_stochastic_baselines_keep_repeats(self):
        for agent, temperature in (("Trained DQN policy", 0.15), ("Random baseline", 0.03)):
            with self.subTest(agent=agent):
                self.assertEqual(len(self.evaluate(agent, agent, temperature)), 16)
