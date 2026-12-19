# MixMask-Diffusion

本科《深度学习概论及应用》课程项目，作者汪瑞琦，北京外国语大学。

## 研究问题

在遮挡比例相近时，混合掩码训练能否改善条件扩散模型对连续缺失建筑布局的补全？项目使用 WHU Building Dataset 的建筑二值标签，处理为 64×64；比较两个结构和训练预算相同的小型条件 U-Net。

## 实测结果

WHU 原始划分保留为 train / val / test。标签最近邻缩放至 64×64，剔除建筑占比低于 5% 的样本，再按种子 42 无放回抽取 2000 / 200 / 200 张。两模型训练40 epochs、有效 batch 16、AdamW、学习率 2e-4。测试使用200张、5种条件和3种方法，共3000条逐图记录。主实验未知区域 IoU 等权均值为 Nearest Fill 0.436893、Random-DDPM 0.344411、MixMask-DDPM 0.346283。矩形25%条件分别为0.328495、0.186045、0.196385。单次训练不能解释为统计显著或普遍规律。

环境实测为 Windows 10、Python 3.12.3、PyTorch 2.3.1+cu121、CUDA 12.1、RTX 4070 Laptop。每个模型40轮训练约147–150秒。

## 数据获取

作者手动获取 WHU Building Dataset。包中不含原始数据或处理后 NPY 标签。请从武汉大学官方页面查看最新访问、许可和引用要求：https://study.rsgis.whu.edu.cn/pages/download/building_dataset.html 。本次访问该站点遇到 TLS 错误，故不提供未经确认的镜像或自动下载器，也不声称可以再分发数据。清单只含来源路径、ID、SHA-256及筛选元数据，不含像素。将授权获取的数据放入 `data/raw/WHU/` 后运行 `python scripts/process_whu.py`。

## 快速检查环境

建立干净 CPU 验证环境：

```powershell
conda create -n mixmask-diffusion python=3.12.3 pip -y
conda activate mixmask-diffusion
python -m pip install -r requirements-lock.txt
python -m unittest discover -s tests -v
python scripts/quick_verify.py
```

在 CUDA 12.1 GPU 环境安装实测使用的 CUDA 版 PyTorch：

```powershell
python -m pip install -r requirements-lock-cu121.txt
```

快速检查覆盖掩码、前向反向、推理形状、已知区保留和3000条评测记录的主表重算。若课程包带正式权重，还会加载两个 best checkpoint。公开源码包不带权重，对应检查会跳过。

## 完整复训

数据就绪后运行：

```powershell
python scripts/lock_mask_protocol.py
python scripts/save_initial.py
python scripts/train_formal.py
python scripts/evaluate_formal.py
python scripts/summarize_evaluation.py
python scripts/recompute_metrics.py
```

完整复训需要本地 WHU 标签和 CUDA GPU，训练检查点保存在 `results/training/`。公开源码包不包含正式权重。

## 论文、图表和汇报

论文源码位于 `paper/main.tex`，引用在 `paper/references.bib`，使用 XeLaTeX。PPTX、PDF预览和讲稿位于 `slides/`。评测图表由 `scripts/evaluate_formal.py` 生成。

项目只借鉴 CityGen §3.1 的掩码补全思想，不声称完整复现 CityGen。代码、LaTeX模板和数据各自许可需分别核查。
