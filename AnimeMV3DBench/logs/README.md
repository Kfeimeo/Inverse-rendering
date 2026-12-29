# logs/

- `setup_<env>.log`：`scripts/setup.py` 创建各环境时的完整命令与输出。
- `pip_freeze_<env>.txt`：环境装好后的精确依赖快照（复现用）。
- `download_weights_*.log`：权重下载记录。
- `pytest_main.log`：最近一次完整测试运行的输出。
- `notebook_execution.log`：最近一次端到端执行 Notebook 的记录。
- 每个方法每次运行的日志在 `outputs/<角色>/<方法>/run.log`。
