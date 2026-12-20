# 数据获取说明

数据集：武汉大学 WHU Building Dataset，使用建筑栅格标签，原始划分 train / val / test。

官方入口：https://study.rsgis.whu.edu.cn/pages/download/building_dataset.html

准备数据时将官方解压内容放入项目的 `data/raw/WHU/`。确保目录中存在可递归识别的 train、val、test 标签文件夹，然后运行 `python scripts/process_whu.py`。处理脚本保留来源划分，最近邻缩放至64×64，按建筑占比5%筛选，再按种子42无放回抽样。脚本不会将RGB航空影像作为模型输入。
