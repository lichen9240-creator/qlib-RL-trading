import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from gym import spaces
from qlib.rl.order_execution.interpreter import CategoricalActionInterpreter
from qlib.rl.order_execution.network import Recurrent
from qlib.rl.order_execution.policy import PPO
from tianshou.data import Batch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from unique_action_policy import UniqueActionPPO


def make_policy(cls, **kwargs):
    torch.manual_seed(42)
    obs_space = spaces.Dict({"data_processed": spaces.Box(-1, 1, (48, 5), dtype=np.float32)})
    return cls(network=Recurrent(obs_space, hidden_dim=8, output_dim=4), obs_space=obs_space,
               action_space=spaces.Discrete(5), lr=1e-4, **kwargs)


def observations(positions, steps):
    n = len(positions)
    return Batch(data_processed=np.zeros((n, 48, 5), dtype=np.float32),
                 target=np.full(n, 100, dtype=np.float32), position=np.array(positions, dtype=np.float32),
                 position_history=np.full((n, 8), 100, dtype=np.float32),
                 cur_step=np.array(steps), cur_tick=np.array(steps) * 6,
                 num_step=np.full(n, 8), acquiring=np.zeros(n, dtype=np.int32))


class UniqueActionTest(unittest.TestCase):
    def test_each_executable_quantity_has_one_label(self):
        positions = [100, 75.01, 75, 50.01, 50, 25.01, 25, 20, 0, 75, 0]
        steps = [2] * 9 + [7, 7]
        obs = observations(positions, steps)
        policy = make_policy(UniqueActionPPO)
        probs, _ = policy.actor(obs)
        expected = [[0, 1, 2, 3, 4], [0, 1, 2, 3, 4], [0, 1, 2, 4], [0, 1, 2, 4],
                    [0, 1, 4], [0, 1, 4], [0, 4], [0, 4], [0], [4], [4]]
        torch.testing.assert_close(probs.sum(dim=-1), torch.ones(len(steps)))
        interpreter = CategoricalActionInterpreter(4, max_step=8)
        for i, (position, step, keep) in enumerate(zip(positions, steps, expected)):
            state = SimpleNamespace(cur_step=step, position=position, order=SimpleNamespace(amount=100))
            with self.subTest(position=position, step=step):
                self.assertEqual(probs[i].nonzero().flatten().tolist(), keep)
                all_quantities = {interpreter.interpret(state, a) for a in range(5)}
                kept_quantities = {interpreter.interpret(state, a) for a in keep}
                self.assertEqual(all_quantities, kept_quantities)
                self.assertEqual(len(kept_quantities), len(keep))

        # The exact three-quarter order is just below its rounded float32 value.
        target = np.nextafter(np.float32(100), np.float32(101))
        position = np.float32(0.75 * float(target))
        self.assertGreater(float(position), 0.75 * float(target))
        fractional = observations([position], [2])
        fractional.target[:] = target
        self.assertEqual(policy.actor(fractional)[0][0].nonzero().flatten().tolist(), [0, 1, 2, 3, 4])

    def test_same_parameters_and_checkpoint_round_trip(self):
        vanilla = make_policy(PPO)
        policy = make_policy(UniqueActionPPO)
        self.assertIs(policy.actor, policy._actor_critic.actor)
        self.assertIs(policy.actor.extractor, policy.critic.extractor)
        optim_ids = [id(param) for group in policy.optim.param_groups for param in group["params"]]
        self.assertCountEqual(optim_ids, [id(param) for param in policy.parameters()])
        self.assertEqual(vanilla.state_dict().keys(), policy.state_dict().keys())
        for name, param in vanilla.state_dict().items():
            self.assertTrue(torch.equal(param, policy.state_dict()[name]))
        obs = observations([100, 25, 0, 75], [0, 3, 5, 7])
        torch.testing.assert_close(vanilla.actor(obs)[0][0], policy.actor(obs)[0][0], atol=0, rtol=0)
        # The market history after the current decision must not affect the policy.
        future = observations([100, 25, 0, 75], [0, 3, 5, 7])
        for i, tick in enumerate(future.cur_tick):
            future.data_processed[i, tick:] = 123
        torch.testing.assert_close(policy.actor(obs)[0], policy.actor(future)[0], atol=0, rtol=0)
        with TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / "004.pth"
            # The stock Qlib loader accepts both bare and vessel-wrapped state dictionaries.
            with torch.no_grad():
                policy.actor.layer_out[0].bias[1] += 1.5
            for weights in (policy.state_dict(), {"vessel": {"policy": policy.state_dict()}}):
                torch.save(weights, path)
                restored = make_policy(UniqueActionPPO, weight_file=path)
                torch.testing.assert_close(policy.actor(obs)[0], restored.actor(obs)[0], atol=0, rtol=0)

    def test_sampling_argmax_entropy_and_ppo_update(self):
        policy = make_policy(UniqueActionPPO)
        obs = observations([20] * 8 + [35, 100], [2] * 8 + [7, 7])
        batch = Batch(obs=obs, info={})
        # Even adversarial logits for clipped labels must leave finite valid probabilities.
        with torch.no_grad():
            policy.actor.layer_out[0].weight.zero_()
            policy.actor.layer_out[0].bias.copy_(torch.tensor([0., 1000., 1000., 1000., 1.]))
        policy.train()
        sample = policy(batch)
        self.assertTrue(torch.isfinite(sample.logits).all())
        self.assertTrue(torch.all((sample.act == 0) | (sample.act == 4)))
        self.assertTrue(torch.all(sample.act[-2:] == 4))
        self.assertTrue(torch.all(sample.dist.entropy()[-2:].abs() < 1e-6))
        old = sample.dist.log_prob(sample.act).detach()
        policy.eval()
        deterministic = policy(batch)
        self.assertTrue(torch.equal(deterministic.act, deterministic.logits.argmax(-1)))
        self.assertTrue(torch.all(deterministic.act == 4))
        torch.testing.assert_close(old, deterministic.dist.log_prob(sample.act), atol=0, rtol=0)
        policy.train()
        v = policy.critic(obs).detach()
        batch.update(act=sample.act, adv=torch.linspace(-1., 1., len(v)), returns=v + 1,
                     v_s=v, logp_old=old)
        bias_before = policy.critic.value_out.bias.detach().clone()
        result = policy.learn(batch, batch_size=len(v), repeat=1)
        self.assertTrue(np.isfinite(result["loss"]).all())
        self.assertFalse(torch.equal(bias_before, policy.critic.value_out.bias))


if __name__ == "__main__":
    unittest.main()
