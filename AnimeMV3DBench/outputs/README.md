# outputs/

所有运行结果。结构：

```
outputs/
├── <角色名>/
│   ├── <方法>/
│   │   ├── input/            预处理后的输入（RGBA、mask、相机、预处理前后对比所需数据）
│   │   ├── raw/              模型原始输出（未做任何标准化；worker 的 request / response 也在这里）
│   │   ├── geometry/         标准化后的几何 mesh.obj / mesh.ply（以及官方后处理前的 mesh_raw.ply）
│   │   ├── textured/         model.glb（模型原生纹理）、model_projected.glb（统一投影纹理）、textures/
│   │   ├── renders/          统一渲染：front/back/left/right.png、novel_views/、clay/ normal/ depth/ silhouette/ wireframe/ unlit/
│   │   ├── normals/          法线预测图（仅法线引导类方法）
│   │   ├── refine/           优化前后网格、损失曲线、对比图（仅法线引导类方法）
│   │   ├── turntable.mp4     36 帧转台视频
│   │   ├── preview.png       预览拼图
│   │   ├── metrics.json      全部指标
│   │   ├── standardization.json  原始输出 → 标准化空间的变换矩阵
│   │   ├── config.yaml       本次运行的完整配置
│   │   ├── cache_payload.json    参与实验哈希的全部内容
│   │   ├── result.json       ReconstructionResult（状态、路径、耗时、显存、元数据）
│   │   └── run.log           完整日志（含 worker 子进程的输出）
│   ├── _shared/              多个方法共用的中间结果（如 StableNormal 法线图）
│   └── _archive/             实验哈希变化或强制重跑时，旧结果被**移动**到这里（不会删除；不进入版本库）
└── _reports/
    ├── <角色名>/             results.csv/json/xlsx/tex、comparison*.png、comparison.mp4、viewer.html、report.html
    └── dataset/              多角色统计 dataset_summary.csv
```

仓库中提交的 `character_001/` 与 `_reports/` 是在开发机上**真实运行**得到的示例结果（见 `IMPLEMENTATION_STATUS.md`）；
状态为 unavailable 的方法不会产生输出目录。
