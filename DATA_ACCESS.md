# 数据获取说明

数据集：武汉大学 WHU Building Dataset，使用建筑栅格标签，原始划分 train / val / test。

官方入口：https://study.rsgis.whu.edu.cn/pages/download/building_dataset.html

本项目作者于 2026 年 12 月手动下载并解压数据。当前无法访问官方页面核验最新许可条文，故公开包不包含原始图像、原始标签或处理后的建筑标签栅格，也不提供未经核验的第三方镜像。使用者应在获取数据前阅读数据提供方当前公布的许可与引用要求。

公开包中的 `data/processed/WHU_64/manifest.csv` 仅记录划分、来源文件相对路径、来源 ID、SHA-256、原尺寸、类别、建筑占比和处理后相对路径，不含标签像素。其用途是记录本项目实际抽样来源，不足以重建栅格数据。

准备数据时将官方解压内容放入项目的 `data/raw/WHU/`。确保目录中存在可递归识别的 train、val、test 标签文件夹，然后运行 `python scripts/process_whu.py`。处理脚本保留来源划分，最近邻缩放至64×64，按建筑占比5%筛选，再按种子42无放回抽样。脚本不会将RGB航空影像作为模型输入。
