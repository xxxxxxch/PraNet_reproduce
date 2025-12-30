# PraNet模型复现
原论文来自

    @inproceedings{fan2020pranet,
      title={Pranet: Parallel reverse attention network for polyp segmentation},
      author={Fan, Deng-Ping and Ji, Ge-Peng and Zhou, Tao and Chen, Geng and Fu, Huazhu and Shen, Jianbing and Shao, Ling},
      booktitle={International conference on medical image computing and computer-assisted intervention},
      pages={263--273},
      year={2020},
      organization={Springer}
    }

## 1. 文件目录说明
```plaintext
PraNet-master/
├── data/
│   ├── TrainDataset/          # 训练数据集
│   │   ├── images/            # 训练图像
│   │   └── masks/             # 训练标注掩码
│   └── TestDataset/           # 测试数据集
│       ├── CVC-300/           # 子数据集1
│       │   ├── images/        # 测试图像
│       │   └── masks/         # 测试标注掩码
│       ├── CVC-ClinicDB/      # 子数据集2（其余子数据集结构同上）
│       ├── Kvasir/            # 子数据集3
│       ├── CVC-ColonDB/       # 子数据集4
│       └── ETIS-LaribPolypDB/ # 子数据集5
├── lib/                       # 核心模型定义
│   ├── PraNet_Res2Net.py
│   ├── PraNet_ResNet.py
│   ├── Res2Net_v1b.py
│   └── ResNet.py
├── results/
│   └── PraNet/                # 模型预测结果（按数据集分类）
├── snapshots
│   └── weights/
│       └── PraNet_Res2Net/    # 训练生成的模型权重
├── utils/                     # 工具函数
│   ├── dataloader.py
│   ├── format_conversion.py
│   └── utils.py
├── environment.yml            # 环境配置文件
├── train.py                   # 训练脚本
├── test.py                    # 预测脚本
├── eval.py                    # 指标评估脚本
└── README.md                  # 运行说明文档
```

## 2. 环境配置
项目提供 `environment.yml` 文件，包含运行所需的所有依赖包及版本，确保环境一致性。
```
conda env create -f environment.yml
```
## 3. 数据来源
下载测试数据集并将其移动到 ./data/TestDataset/，可以通过这个[Google Drive Link](https://drive.google.com/file/d/1Y2z7FD5p5y31vkZwQQomXFRB0HutHyao/view) 链接获取（327.2MB）。它包含五个子数据集：CVC-300（60 个测试样本）、CVC-ClinicDB（62 个测试样本）、CVC-ColonDB（380 个测试样本）、ETIS-LaribPolypDB（196 个测试样本）、Kvasir（100 个测试样本）。

下载训练数据集并将其移动到 ./data/TrainDataset/，可以通过这个 [Google Drive Link](https://drive.google.com/file/d/1YiGHLw4iTvKdvbT6MgwO9zcCv8zJ_Bnb/view) 链接获取（399.5MB）。它包含两个子数据集：Kvasir-SEG（900 个训练样本）和 CVC-ClinicDB（550 个训练样本）。
## 4.模型训练
```
python train.py

# 若需指定自定义参数（如训练轮数），可参考：
python train.py --epochs 100 
```
模型训练时,会显示时间戳、训练轮次、训练步数和各个损失值，输出格式如下：
```
2025-12-29 15:47:57.775773 Epoch [001/002], Step [0020/0091], [lateral-2: 1.1645, lateral-3: 1.1604, lateral-4: 1.1540, lateral-5: 1.2154]
```
训练后的模型权重会保存到```./snapshots/weights/PraNet_Res2Net/```中

## 5.模型预测
```
python test.py

# 若需指定模型权重和测试数据路径，可参考：
python test.py --model_path ./snapshots/weights/PraNet_Res2Net/best_model.pth --test_data ./data/TestDataset
```
预测结果会保存到```./results/PraNet/```中

## 6.评价指标计算
```
python eval.py
```
各个数据集的评价指标会保存到```./evaluation_results.csv```中，结果如下：

| 数据集               | MAE    | Emeasure | Fmeasure | Dice   | IoU    | WFb    | StructureMeasure |
|----------------------|--------|----------|----------|--------|--------|--------|------------------|
| CVC-300              | 0.010  | 0.917    | 0.858    | 0.858  | 0.778  | 0.843  | 0.920            |
| CVC-ClinicDB         | 0.009  | 0.947    | 0.898    | 0.898  | 0.846  | 0.896  | 0.939            |
| Kvasir               | 0.030  | 0.931    | 0.884    | 0.884  | 0.825  | 0.880  | 0.914            |
| CVC-ColonDB          | 0.043  | 0.800    | 0.721    | 0.721  | 0.646  | 0.699  | 0.820            |
| ETIS-LaribPolypDB    | 0.031  | 0.713    | 0.630    | 0.630  | 0.561  | 0.601  | 0.791            |
