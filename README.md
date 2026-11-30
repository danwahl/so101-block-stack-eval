# so101-block-stack-eval

The SO-101 block stack in ManiSkill, as an [Inspect Robots](https://github.com/robocurve/inspect-robots) embodiment and task.

## Leaderboard

<!-- leaderboard:start -->

| # | Name | Provider | Stacked | Lifted | Cost | Calls | Tokens in | Tokens out | Minutes |
|--:|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| 1 | claude-fable-5-2 | anthropic | **98% (94%–100%)** | 100% | 0.281 | 16 | 139,512 | 3,247 | 0.9 |
| 2 | claude-opus-5-5 | anthropic | 90% (80%–98%) | 100% | 0.187 | 19 | 273,740 | 2,989 | 0.7 |
| 3 | pi0.5 | pi | 82% (72%–92%) | 100% |  |  |  |  |  |
| 4 | pi0 | pi | 76% (64%–86%) | 94% |  |  |  |  |  |
| 5 | g0.5 | galaxea | 64% (50%–76%) | 94% |  |  |  |  |  |
| 6 | lawam | rlinf | 62% (50%–74%) | 90% |  |  |  |  |  |
| 7 | claude-sonnet-5-5 | anthropic | 56% (44%–68%) | 92% | 0.207 | 32 | 738,148 | 6,377 | 1.6 |
| 8 | claude-haiku-5-5 | anthropic | 50% (36%–62%) | 80% | 0.010 | 24 | 392,182 | 6,409 | 1.1 |
| 8 | vla-jepa | ustc | 50% (36%–64%) | 86% |  |  |  |  |  |
| 10 | wall-oss-0.5 | x2robot | 38% (24%–52%) | 66% |  |  |  |  |  |
| 11 | glm-5.3-flash | z-ai | 26% (14%–38%) | 70% | 0.043 | 58 | 1,586,541 | 6,567 | 2.5 |
| 12 | deepseek-v4.1-flash | deepseek | 20% (10%–32%) | 86% | 0.135 | 76 | 1,526,097 | 94,662 | 5.9 |
| 13 | dm0.5 | dexmal | 18% (8%–30%) | 98% |  |  |  |  |  |
| 14 | x-vla | 2toinf | 16% (6%–26%) | 62% |  |  |  |  |  |
| 15 | gpt-6-luna | openai | 8% (2%–16%) | 28% | **0.002** | **15** | **83,459** | **1,247** | **0.4** |
| 16 | nemotron-3.5-super-vl | nvidia | 2% (0%–6%) | 14% | 0.037 | 44 | 959,680 | 15,846 | 1.7 |
| 17 | nat-vla | ahad-j | 0% (0%–0%) | 28% |  |  |  |  |  |
| 17 | smolvla | huggingface | 0% (0%–0%) | 16% |  |  |  |  |  |

50 layouts, one trial each; 95% bootstrap interval over layouts. Cost in US dollars, calls, tokens and minutes waiting on the model are means per trial. Prompt version `8dd3b142780d`.

The [pi0.5](https://huggingface.co/drwahl/pi05_so101_block_stack_sim), [pi0](https://huggingface.co/drwahl/pi0_so101_block_stack_sim), [G0.5](https://huggingface.co/drwahl/g05_so101_block_stack_sim), [LaWAM](https://huggingface.co/drwahl/lawam_so101_block_stack_sim), [VLA-JEPA](https://huggingface.co/drwahl/vla_jepa_so101_block_stack_sim), [Wall-OSS-0.5](https://huggingface.co/drwahl/wall_oss_05_so101_block_stack_sim), [DM0.5](https://huggingface.co/drwahl/dm05_so101_block_stack_sim), [X-VLA](https://huggingface.co/drwahl/xvla_so101_block_stack_sim), [NAT VLA](https://huggingface.co/drwahl/nat_vla_so101_block_stack_sim) and [SmolVLA](https://huggingface.co/drwahl/smolvla_so101_block_stack_sim) rows are VLAs, each a LoRA fine-tune of the base model on the cell's [oracle demonstrations](https://huggingface.co/datasets/drwahl/so101_block_stack_sim). Each commands the joint targets directly and executes 10 actions of each chunk before predicting the next (DM0.5 25, Wall-OSS-0.5 20, X-VLA 15, VLA-JEPA 7, G0.5 and NAT VLA all 32, SmolVLA all 50), read back off a smooth cubic through 13 of its steps. pi0.5, pi0 and SmolVLA stitch their chunks with Real-Time Chunking.

<!-- leaderboard:end -->

Each model on layout 42, "stack the red block on the green block", from the top camera, in leaderboard order. An agent's trial ends when it stops; a VLA's is shown up to the step it stacks the block, or all 600 if it never does.

| <img src="images/claude-fable-5-2-layout-042.webp" alt="claude-fable-5-2 on layout 42" width="140"> | <img src="images/claude-opus-5-5-layout-042.webp" alt="claude-opus-5-5 on layout 42" width="140"> | <img src="images/pi0.5-layout-042.webp" alt="pi0.5 on layout 42" width="140"> | <img src="images/pi0-layout-042.webp" alt="pi0 on layout 42" width="140"> | <img src="images/g0.5-layout-042.webp" alt="g0.5 on layout 42" width="140"> | <img src="images/lawam-layout-042.webp" alt="lawam on layout 42" width="140"> |
|:-:|:-:|:-:|:-:|:-:|:-:|
| claude-fable-5-2 | claude-opus-5-5 | pi0.5 | pi0 | g0.5 | lawam |
| 81 steps | 87 steps | 110 steps | 102 steps | 214 steps | 106 steps |
| <img src="images/claude-sonnet-5-5-layout-042.webp" alt="claude-sonnet-5-5 on layout 42" width="140"> | <img src="images/claude-haiku-5-5-layout-042.webp" alt="claude-haiku-5-5 on layout 42" width="140"> | <img src="images/vla-jepa-layout-042.webp" alt="vla-jepa on layout 42" width="140"> | <img src="images/wall-oss-0.5-layout-042.webp" alt="wall-oss-0.5 on layout 42" width="140"> | <img src="images/glm-5.3-flash-layout-042.webp" alt="glm-5.3-flash on layout 42" width="140"> | <img src="images/deepseek-v4.1-flash-layout-042.webp" alt="deepseek-v4.1-flash on layout 42" width="140"> |
| claude-sonnet-5-5 | claude-haiku-5-5 | vla-jepa | wall-oss-0.5 | glm-5.3-flash | deepseek-v4.1-flash |
| 328 steps | 113 steps | 142 steps | 133 steps | 600 steps | 593 steps |
| <img src="images/dm0.5-layout-042.webp" alt="dm0.5 on layout 42" width="140"> | <img src="images/x-vla-layout-042.webp" alt="x-vla on layout 42" width="140"> | <img src="images/gpt-6-luna-layout-042.webp" alt="gpt-6-luna on layout 42" width="140"> | <img src="images/nemotron-3.5-super-vl-layout-042.webp" alt="nemotron-3.5-super-vl on layout 42" width="140"> | <img src="images/nat-vla-layout-042.webp" alt="nat-vla on layout 42" width="140"> | <img src="images/smolvla-layout-042.webp" alt="smolvla on layout 42" width="140"> |
| dm0.5 | x-vla | gpt-6-luna | nemotron-3.5-super-vl | nat-vla | smolvla |
| 124 steps | 600 steps | 79 steps | 600 steps | 600 steps | 600 steps |

The trials behind the table, with each run's actions, transcripts and model calls, are in the [Hugging Face dataset](https://huggingface.co/datasets/drwahl/so101-block-stack-eval).

## Task

`so101-block-stack` has one scene per layout in `src/so101_block_stack_eval/layouts.jsonl`. Each layout gives:
- the three blocks' positions and yaws;
- which block goes on which, and the instruction naming them;
- the arm's opening joint positions.

A trial succeeds on the first step the named block sits on its target, out of the jaws, with neither of the other blocks pushed out of place. A second scorer, `lifted`, records whether the jaws ever held the named block off the table.

`so101-block-stack-until-done` runs each trial until the agent calls `done` or `give_up`, or its steps run out. The last step repeats its command for a second, puts the arm pointing straight up without sweeping it through the blocks, and waits another second. `standing` records whether the named block was out of the jaws on its target before the arm moved, and still is, with neither other block pushed out of place and no part of the arm touching the stack; `stacked` records whether the stack ever held as the default task scores it. The leaderboard counts this task, with `standing` as Stacked.

## Embodiment

`so101_sim` is one ManiSkill environment with physics on the CPU. Each action is an absolute pose for the grip point: x, y and z in the arm's base frame, the wrist's yaw, the tool's pitch below level, and the jaw opening. The grip point is where a block's centre sits once the jaws close on it. A closed-form IK turns each pose into joint targets. A target the arm cannot reach, or one that would turn a joint too far in one step, is refused and the arm holds its last target. Observations are the wrist and overhead camera images, the commanded pose read back from the arm, and the joint positions.

## Running an agent

```
uv sync
export OPENROUTER_API_KEY=...  # or ANTHROPIC_API_KEY for anthropic/claude-* models
uv run python scripts/run.py z-ai/glm-5.3-flash --until-done
```

`scripts/run.py` passes the agent two things the `inspect-robots run` CLI cannot: `SimEmbodiment.pre_check`, which gives the reason a motion would be refused, and `LOCATE_POINTS`, a custom tool that maps top-camera pixels to base-frame points on a horizontal plane. Every model runs at low reasoning effort, through OpenRouter, except Anthropic's, which go to Anthropic's Messages API under the names Anthropic gives them (`anthropic/claude-haiku-5-5`). Each request carries the whole conversation, camera frames included, and only ever adds to it, so a model that reasons across turns keeps its reasoning. OpenRouter routes each call to one of a model's providers, and a provider that ignores the reasoning effort runs the model at its own, so `--provider` pins a run to one: deepseek-v4.1-flash runs on Together (`--provider together`) and glm-5.3-flash on CoreWeave (`--provider coreweave`).

Only the cameras render on the GPU. To run without one, hide it and render with Mesa's software Vulkan:

```
CUDA_VISIBLE_DEVICES= VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
    uv run python scripts/run.py z-ai/glm-5.3-flash --until-done
```

The agent plugin's custom tools are not released yet, so `inspect-robots-agent` and `inspect-robots` come from the `agent-custom-tools` branch of [a fork](https://github.com/danwahl/inspect-robots); `uv.lock` records the commit.

## Tests

```
uv run pytest
```

## License

Apache 2.0. The arm's description in `src/so101_block_stack_eval/description/` is adapted from the SO-101 in [TheRobotStudio's SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100), under the same license.
