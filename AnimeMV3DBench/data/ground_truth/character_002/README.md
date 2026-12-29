# 合成测试角色的 Ground Truth

- `ground_truth.glb`：程序生成的 GT 网格（高度 1、包围盒居中、+Y 上、面朝 +Z）。
- `novel_views/`：GT 在未见视角下的 textured 渲染与对应相机。

由 `animemv3d.utils.synthetic.generate_test_dataset` 生成，仅用于验证框架。
