# ATISDS 论文代码

对应论文 **Backdoor Purification via Attack-Target Identification and Selective Direction Suppression**。

完整防御实现及入口为 `defense/atisds.py`，类名为 `ATISDS`，默认配置为 `config/defense/atisds/config.yaml`。所有命令均在仓库根目录运行，数据集和模型通过下面的命令自行准备。

## 环境与最小运行

建议使用 Linux、Python 3.8 和 CUDA GPU。先安装匹配的 PyTorch/torchvision，再安装其余依赖；下面与原服务器的 PyTorch 版本一致：

```bash
conda create -n atisds python=3.8 -y
conda activate atisds
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt

python scripts/download_data.py --datasets cifar10
python scripts/paper.py train --suite main --datasets cifar10 --attacks badnet --device cuda:0
python scripts/paper.py run --suite main --datasets cifar10 --attacks badnet --device cuda:0
```

`train` 训练后门模型，`run` 使用 ATISDS 防御，`report` 汇总已有结果；`plan` 只生成配置、样本索引和任务清单。默认攻击种子和防御种子均为 0、投毒比例 10%、可信干净训练数据 5%、模型 PreActResNet18。攻击目标默认 0，但 ATISDS 的 `target_label=-1`，仍由方法自动定位。

完整主实验：

```bash
python scripts/download_data.py --datasets cifar10 cifar100 tiny
python scripts/paper.py train --suite main --prepare_resources --device cuda:0
python scripts/paper.py run --suite main --device cuda:0
python scripts/paper.py report --suite main
```

主实验输出：`analysis/output/paper/paper_v1/main/results.csv`。
后门模型位于 `record/<任务名>/attack_result.pt`，防御权重位于 `record/<任务名>/defense/tsid_v2/paper_v1_full_seed0/defense_result.pt`。保存攻击结果时应保留整个任务目录，权重文件还会引用其中的投毒图像文件。

为兼容已有实验，结果目录继续使用 `tsid_v2`，工件格式标识继续使用 `TSID-v3`；新摘要同时保存 `method_name: ATISDS`。旧文件 `defense/htell_tsid_robust_target.py` 仅将旧命令转发给 ATISDS 实现。

## 复现实验入口

- 主实验：CIFAR-10、CIFAR-100、Tiny-ImageNet，8 种攻击。
- 定位实验：上述三个数据集加 GTSRB，11 种攻击。
- 论文中的组件消融、目标类干净准确率、架构、可信数据比例、投毒比例、三随机种子、1% 数据预算实验。
- FT、ANP、NAD、NPD、ULRL、LMR、MCR、PGBD 对比实现及必要依赖。

## 数据与结果

SSBA 会训练真实编码器并检查解码质量，未通过时会停止；应增加训练或细化，不能改成随机噪声替代。ReFool 使用官方反射图像，需用户自行取得官方压缩包，再使用导入脚本。具体操作见 [复现命令](docs/REPRODUCING.md)。

其余实验、输出文件位置、随机种子和对比方法的运行方式，见 [完整复现命令](docs/REPRODUCING.md)。
