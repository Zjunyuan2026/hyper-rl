# A3 single-node MoE launcher

This branch is based on official `mindspore-ai/hyper-rl` master commit `71e2ad9cb16f680dffb9ba54a2a17ab5c003bc39`. Only this document, the A3 launcher and its container compatibility helper are added; all existing upstream files are preserved.

Clone the branch on the A3 host, then run with 16 idle logical NPUs:

```bash
cd /home/z00988596
git clone --branch a3_moe_gsm8k --single-branch https://github.com/Zjunyuan2026/hyper-rl.git hyper-rl-1201
cd hyper-rl-1201
```

```bash
bash examples/gsm8k/run_moe_a3.sh unified 2
```

The launcher uses `hyper-rl:consistency-v0.30.0-cann9.2.1-a3-with-wheels` and calls the existing `run_qwen3_moe_16npu.sh` unchanged. It loads the complete Qwen3-30B-A3B model (48 layers, 128 experts). Training uses TP2/FSDP8/EP8/SP=False; rollout uses TP2/DP8/EP16. Each question has eight responses. Training samples are limited to 6400 and evaluation to 500 by the existing recipe.

Defaults:

| Input | Host path |
| --- | --- |
| Model | `/mnt/share/zjy1/models/Qwen3-30B-A3B` |
| Data | `/mnt/share/zjy1/datasets/gsm8k/prepared-6400-500` |
| Results | `/home/z00988596/results/gsm8k/official-moe-a3` |

Override paths using `GSM8K_MODEL`, `GSM8K_DATA`, or `GSM8K_RESULTS`; override the image using `GSM8K_IMAGE`. Model and data are mounted read-only. The existing runtime installer registers HyperRL inside the temporary container; Python imports the mounted source. It does not modify host Python dependencies.

Modes are `native` and `unified`; supported step counts are 2, 3 and 50. With no arguments, the launcher defaults to `unified 2`. Two/three-step runs skip final model saving; 50 steps saves the final model, following the existing script. Evaluation before training and at the end remains enabled. Additional command-line configuration overrides are passed through; the existing script owns path, step and final-save overrides.

```bash
bash examples/gsm8k/run_moe_a3.sh unified 50
```

Logs, resources and exit status are saved under a new run subdirectory in the result path. Runtime installation errors appear in the terminal before the inner launcher creates its run directory.

Validation: shell syntax and mocked Docker argument forwarding checked. This launcher has not yet passed a complete model run on A3. The environment image build was validated separately; that does not prove model execution or numerical consistency.

## Transformers MoE layout compatibility

Before training, the launcher runs patch_a3_moe_layout.py inside the disposable container. For Transformers 5.14.1 it changes only Qwen3MoeSparseMoeBlock flatten from view to reshape, allowing noncontiguous hidden states produced by distributed execution. It preserves tensor values and element order, with a copy when needed. Other versions or unexpected source patterns fail explicitly. The helper records before/after SHA256 in the result root as moe-layout-compatibility.json. The host installation and existing image remain unchanged. Tested against the actual image in a disposable CPU-only container, including repeated application; A3 end-to-end execution still requires validation.
