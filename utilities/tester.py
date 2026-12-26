import time

import numpy as np
import torch as th

from utilities.pso import pso_minimize
from utilities.util import translate_action, prep_obs


class PGTester(object):
    def __init__(self, args, behaviour_net, env, render=False, pso_config=None, pso_seed=0):
        self.env = env
        self.behaviour_net = behaviour_net.cuda().eval() if args.cuda else behaviour_net.eval()
        self.args = args
        self.device = th.device( "cuda" if th.cuda.is_available() and self.args.cuda else "cpu" )
        self.n_ = self.args.agent_num
        self.obs_dim = self.args.obs_size
        self.act_dim = self.args.action_dim
        self.render = render
        self.pso_config = pso_config  # None: MARL only
        # separate from the global seed, so MARL and MARL-PSO get the same episodes
        self.pso_rng = np.random.RandomState(pso_seed)

    def _select_action(self, state, last_hid):
        state_ = prep_obs(state).contiguous().view(1, self.n_, self.obs_dim).to(self.device)
        action, _, _, _, hid = self.behaviour_net.get_actions(state_, status='test', exploration=False, actions_avail=th.tensor(self.env.get_avail_actions()), target=False, last_hid=last_hid)
        _, actual = translate_action(self.args, action, self.env)
        if self.pso_config is not None:
            # refine the MARL action with PSO
            actual, _ = pso_minimize(self.env.evaluate_line_loss, actual, self.pso_config, self.pso_rng)
        return actual, hid

    def _render(self):
        if self.render:
            self.env.render()
            time.sleep(0.01)

    def _append_grid_state(self, record):
        record["pv_active"].append(self.env._get_sgen_active())
        record["pv_reactive"].append(self.env._get_sgen_reactive())
        record["bus_active"].append(self.env._get_res_bus_active())
        record["bus_reactive"].append(self.env._get_res_bus_reactive())
        record["bus_voltage"].append(self.env._get_res_bus_v())
        record["line_loss"].append(self.env._get_res_line_loss())

    def run(self, day, hour, quarter):
        # reset env
        state, _ = self.env.manual_reset(day, hour, quarter)

        # init hidden states
        last_hid = self.behaviour_net.policy_dicts[0].init_hidden()

        record = {key: [] for key in ("pv_active", "pv_reactive", "bus_active", "bus_reactive", "bus_voltage", "line_loss")}
        # initial state, before any control
        self._append_grid_state(record)

        for t in range(self.args.max_steps):
            self._render()
            actual, last_hid = self._select_action(state, last_hid)
            _, done, _ = self.env.step(actual, add_noise=False)
            self._append_grid_state(record)
            state = self.env.get_obs()
            if done:
                break
        return record

    def batch_run(self, num_epsiodes=100):
        test_results = {}
        for epi in range(num_epsiodes):
            # reset env
            state, _ = self.env.reset()

            # init hidden states
            last_hid = self.behaviour_net.policy_dicts[0].init_hidden()

            for t in range(self.args.max_steps):
                self._render()
                actual, last_hid = self._select_action(state, last_hid)
                _, done, info = self.env.step(actual, add_noise=False)
                state = self.env.get_obs()
                for k, v in info.items():
                    test_results.setdefault('mean_test_'+k, []).append(v)
                if done:
                    break
            print (f"This is the test episode: {epi}")
        for k, v in test_results.items():
            test_results[k] = (np.mean(v), 2 * np.std(v))
        self.print_info(test_results)
        return test_results

    def print_info(self, stat):
        string = [f'Test Results:']
        for k, v in stat.items():
            string.append(k+f': mean: {v[0]:2.4f}, \t2std: {v[1]:2.4f}')
        string = "\n".join(string)
        print (string)
