# RegPix3D V7 五朝向推理记录

记录日期为 2026-12-07。两套配置均使用 V7 第 230 轮权重，在 ScanNet 官方验证集的全部 312 个场景上评估。表中为 mIoU / mAcc（%），以全部有效标注点累计各类计数后计算。

| 保留的推理配置 | ScanNet20 | ScanNet200 | Head | Common | Tail |
|---|---:|---:|---:|---:|---:|
| 五朝向平均语义＋RGB-D 逐点择优 | 59.212 / 70.856 | **21.099 / 30.282** | 37.255 / 50.857 | 15.041 / 24.756 | 9.505 / 13.064 |
| 纯 3D 五朝向逐点取最高分 | **60.571 / 71.193** | 15.447 / 22.758 | 35.738 / 49.137 | 7.912 / 14.726 | 0.802 / 1.743 |

第一套用于 ScanNet200 总体成绩，推理需要预投影的多视角 RGB-D 教师分支。第二套用于 ScanNet20 纯 3D 成绩，推理输入为点云及其已有逐点属性。

## 两套配置共有的 3D 处理

1. 采用原旋转评估中的五个固定随机朝向。种子为 114514，每场景角度按排序后的官方 val 场景索引生成。
2. 在原始点云坐标上建立一张局部几何邻接图。每个朝向独立计算 V7 点语义，再用语义余弦阈值 0.65 筛边。
3. 每步保留 20% 的该朝向原始逐点语义，融合 80% 的上一步合格邻点等权均值，连续传播四步。合格邻点少于两个时保留原逐点语义。最后对传播后的语义向量归一化。
4. 使用归一化的 ScanNet 文本查询计算余弦相似度。

## 五朝向平均语义＋RGB-D

先逐点平均五个朝向经过四步传播的归一化语义向量，再归一化并进行文本查询。RGB-D 分支复用 V3 多视角 ODISE 与 LSeg 融合的逐点读出。对有有效 RGB-D 读出的点，取两路最大文本余弦中较高的一路。采用零额外门槛，平分或缺少 RGB-D 读出时取 3D。该项在结果文件中的键为 `mean5_rgb0_20` 和 `mean5_rgb0_200`。

相对同口径单朝向＋RGB-D，ScanNet200 增加 0.214 mIoU 和 0.050 mAcc。Tail mIoU 从 9.659 变为 9.505，Tail mAcc 从 13.269 变为 13.064。

## 纯 3D 五朝向逐点最高分

每个朝向分别完成传播和文本查询。对每个点，取五个朝向中最高的文本余弦及其类别，平分时保留先出现的朝向。该项在同一结果文件中记为 `propagated5`。相对同次重算的原始五朝向择优，ScanNet20 增加 1.011 mIoU 和 0.239 mAcc。

## 本机复现

```bash
cd /home/sl8376/work/lseg-odise-ablation
flock /data/datasets/sonata-v6/student-pretrained-source-equal/training.lock \
  "$HOME/.local/share/openscene-sm120/sonata/bin/python" -u eval_v7_four_step_rgb_mean.py

flock /data/datasets/sonata-v6/student-pretrained-source-equal/training.lock \
  "$HOME/.local/share/openscene-sm120/sonata/bin/python" -u eval_v7_four_step_rotation.py
```

- [V7 第 230 轮权重](/data/datasets/sonata-v6/student-pretrained-reliability-consistency/checkpoints/epoch-0230.pth)
- [五朝向平均＋RGB-D 全量结果](/data/datasets/sonata-v6/student-pretrained-reliability-consistency/four-step-rgb-mean-val312/results.json)
- [纯 3D 五朝向最高分全量结果](/data/datasets/sonata-v6/student-pretrained-reliability-consistency/four-step-rotation-val312/results.json)
- [单朝向和五朝向最高分＋RGB-D 对照](/data/datasets/sonata-v6/student-pretrained-reliability-consistency/four-step-rgb-val312/results.json)

## v7 发布配置

运行 `scripts/evaluate.sh --config configs/evaluate_v7.json`。默认配置使用
`propagation_weighting=confidence` 和 `orientation_fusion=select`。
置信度头对原始点云预测一次，按场景内百分位将供体权重设为 `0.25 + 0.75 * r`。
每个朝向的四步传播都按该权重聚合合格邻点。随后逐点选择文本得分最高的 3D 朝向，
再与 RGB-D 分支比较文本得分并输出逐点类别。设置 `propagation_weighting=equal`
可进行等权对照。上表记录较早的等权传播实验。
