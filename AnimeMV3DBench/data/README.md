# data/

- `inputs/<角色名>/`：输入设定图 `front/back/left/right.png` 与可选的 `cameras.json`。
- `ground_truth/<角色名>/`：可选的 GT（`ground_truth.glb` 与 `novel_views/*.png + cameras.json`）。

自带的两个样例都是 `animemv3d.utils.synthetic.generate_test_dataset` **程序化生成的非对称测试角色**，
只用于验证相机约定、跑通流程和做有 GT 的定量自检，不是任何模型的输出，也不代表真实设定图的难度：

| 样例 | 说明 |
|---|---|
| `character_001` | 变体 0，纯色平涂（unlit）。注意：单目法线模型在没有任何明暗线索的平涂图上只能给出近似平坦的法线 |
| `character_002` | 变体 1，带固定灯光的明暗（`shading="textured"`），更接近带阴影的设定图 |

把自己的角色放到 `inputs/<角色名>/` 即可；没有 GT 时相关指标显示 N/A。
