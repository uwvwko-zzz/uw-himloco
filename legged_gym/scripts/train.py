# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

# import numpy as np
# import os
# from datetime import datetime

# import isaacgym
# from legged_gym.envs import *
# from legged_gym.ten_f_compat.utils import get_args, task_registry
# import torch
import os
import numpy as np
from datetime import datetime
import sys
import isaacgym
import torch

# Add project root to Python path to ensure correct module imports
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '../..'))
sys.path.insert(0, project_root)

# Preserve the old 10f entry point; other tasks use the server training runners.
if __name__ == '__main__':
    _task = next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--task=')), None)
    if _task is None and '--task' in sys.argv:
        _task = sys.argv[sys.argv.index('--task') + 1]
    if _task != '10f':
        import runpy
        runpy.run_path(os.path.join(project_root, 'train.py'), run_name='__main__')
        raise SystemExit(0)

"""
 legged_gym.envs：包含各种机器人环境。
 get_args：解析命令行参数（如 --task, --headless 等）。
 task_registry：一个注册表，根据任务名称（args.task）动态创建对应的环境和训练配置。
"""

# python legged_gym/scripts/train.py --task=go2 --headless


from legged_gym.envs import *
from legged_gym.ten_f_compat.utils import get_args, task_registry

def train(args, headless=True):
    # args.headless = headless
    args.resume = False
    env, env_cfg = task_registry.make_env(name=args.task, args=args)
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args)
    ppo_runner.learn(num_learning_iterations=train_cfg.runner.max_iterations, init_at_random_ep_len=True)

if __name__ == '__main__':
    args = get_args()
    train(args, headless=True)
