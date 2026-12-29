#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""一键安装脚本：克隆官方仓库（固定 commit）+ 创建各模型的独立环境。

用法::

    python scripts/setup.py --method main            # 主环境（Notebook / 渲染 / 评测 / Visual Hull）
    python scripts/setup.py --method trellis         # 单个方法：克隆仓库 + 创建 envs/trellis
    python scripts/setup.py --method all             # 全部方法（某个失败不影响其它）
    python scripts/setup.py --method normal_remesh --cpu      # 无 GPU 机器上的 CPU 变体（仅部分环境提供）
    python scripts/setup.py --method all --dry-run   # 只打印将要执行的命令

设计原则：

- 所有环境都装在项目内的 ``envs/<name>/``（前缀环境），**不会修改用户已有的 Python / Conda 环境**；
- 已存在的环境与仓库不会被删除或覆盖；仓库 commit 与配置不一致时只报告、不自动切换；
- 有 conda / mamba 时用它创建环境，否则用 uv，最后退回 ``python -m venv``；
- 每条命令的输出同时写入 ``logs/setup_<env>.log``。
"""
from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
ENVS = ROOT / "envs"
LOGS = ROOT / "logs"
BLOCKED = {"nova3d": "NOVA-3D 没有公开的预训练权重与许可证，状态为 blocked（见 IMPLEMENTATION_STATUS.md）"}


# ----------------------------------------------------------------------------
# 基础工具
# ----------------------------------------------------------------------------
def _bootstrap_yaml():
    """本脚本需要 PyYAML。系统 Python 没有时，先建主环境再用主环境的解释器重新执行自己。"""
    try:
        import yaml  # noqa: F401

        return
    except ImportError:
        pass
    py = env_python(ENVS / "main")
    if py is None:
        print("[setup] 当前解释器没有 PyYAML，先创建 envs/main 以引导安装 …")
        create_env(ENVS / "main", "3.11", manager="auto", dry=False, log=None)
        py = env_python(ENVS / "main")
        if py is None:
            sys.exit("[setup] 无法创建 envs/main，请先手动安装 PyYAML（pip install pyyaml）后重试")
    if Path(sys.executable).resolve() == py.resolve():
        run([str(py), "-m", "pip", "install", "pyyaml"], log=None)
        return
    run([str(py), "-m", "pip", "install", "-q", "pyyaml"], log=None)
    os.execv(str(py), [str(py), str(Path(__file__).resolve()), *sys.argv[1:]])


def env_python(env_dir: Path) -> Optional[Path]:
    for cand in (env_dir / "bin" / "python", env_dir / "python.exe", env_dir / "Scripts" / "python.exe"):
        if cand.exists():
            return cand
    return None


class Log:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.f = open(path, "a", encoding="utf-8")
        self.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====")

    def write(self, s: str) -> None:
        self.f.write(s + "\n")
        self.f.flush()


def run(cmd, log: Optional[Log], shell: bool = False, cwd: Optional[Path] = None, dry: bool = False,
        env: Optional[Dict[str, str]] = None) -> None:
    """执行命令并把输出同时打印与写日志；失败抛 RuntimeError。"""
    text = cmd if isinstance(cmd, str) else " ".join(shlex.quote(str(c)) for c in cmd)
    print(f"  $ {text}", flush=True)
    if log:
        log.write(f"$ {text}")
    if dry:
        return
    proc = subprocess.Popen(cmd, shell=shell, cwd=str(cwd or ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", env=env,
                            executable="/bin/bash" if (shell and os.name != "nt") else None)
    tail: List[str] = []
    for line in proc.stdout:
        line = line.rstrip("\n")
        if log:
            log.write("    " + line)
        tail = (tail + [line])[-15:]
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"命令失败（退出码 {code}）: {text}\n" + "\n".join("    " + t for t in tail))


def toolchain_env(py: Path, base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """为某个独立环境准备编译 / 运行时的环境变量（不激活环境也能找到其中的工具）。

    - 把环境的 bin 目录放到 PATH 最前（pip 安装的 ninja、conda 安装的 nvcc / gcc）；
    - 环境里装了 CUDA Toolkit（<env>/bin/nvcc）时设置 CUDA_HOME / CUDA_PATH；
    - 环境里装了 conda 的 gcc（x86_64-conda-linux-gnu-gcc）时设置 CC / CXX，并让 nvcc 用它作宿主编译器。
    与 src/animemv3d/pipelines/worker_base.py 中的同名函数保持一致。
    """
    env = dict(os.environ if base is None else base)
    bindir = Path(py).parent
    prefix = bindir.parent
    env["PATH"] = f"{bindir}{os.pathsep}{env.get('PATH', '')}"
    if (bindir / "nvcc").exists():
        env["CUDA_HOME"] = env["CUDA_PATH"] = str(prefix)
    gcc, gxx = bindir / "x86_64-conda-linux-gnu-gcc", bindir / "x86_64-conda-linux-gnu-g++"
    if gcc.exists() and gxx.exists():
        env["CC"], env["CXX"] = str(gcc), str(gxx)
        if (bindir / "nvcc").exists():
            env["NVCC_PREPEND_FLAGS"] = f"-ccbin {gcc}"
    return env


def install_cuda_toolkit(env_dir: Path, spec: Dict[str, Any], args, log: Log) -> None:
    """GPU 变体：把与 torch 匹配的 CUDA Toolkit（含 nvcc）装进 conda 环境本身，不动系统的 CUDA。

    只有环境是 conda / mamba 创建的、且 environments/<env>.yaml 有 ``conda`` 一节时才执行；
    否则只检查系统上有没有 nvcc 并给出提示（--cuda-toolkit skip 可以强制跳过）。
    """
    csec = spec.get("conda") or {}
    want = str((spec.get("torch") or {}).get("cuda", ""))
    is_conda_env = (env_dir / "conda-meta").exists()
    mgr = next((m for m in ("mamba", "conda") if shutil.which(m)), None)
    if args.cuda_toolkit != "skip" and csec.get("packages") and is_conda_env and mgr:
        chans: List[str] = []
        for c in csec.get("channels") or []:
            chans += ["-c", str(c)]
        run([mgr, "install", "-y", "-p", str(env_dir), *chans, *[str(x) for x in csec["packages"]]], log, dry=args.dry_run)
        return
    nvcc = shutil.which("nvcc") or (os.environ.get("CUDA_HOME") and str(Path(os.environ["CUDA_HOME"]) / "bin" / "nvcc"))
    if nvcc and Path(nvcc).exists():
        ver = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1:]
        print(f"  使用系统的 CUDA Toolkit: {nvcc} {ver}；本环境的 torch 需要 {want}，请确认大版本一致")
    else:
        print(f"  [警告] 没有找到 nvcc。本环境需要与 torch（{want}）匹配的 CUDA Toolkit 来编译 CUDA 扩展。\n"
              f"         建议安装 Miniconda 后重跑本命令（会把 CUDA Toolkit 自动装进 envs/{env_dir.name}），"
              "或自行安装后设置 CUDA_HOME。")


def has_nvidia_gpu() -> bool:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        out = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=15)
        return out.returncode == 0 and bool(out.stdout.strip())
    except Exception:
        return False


# ----------------------------------------------------------------------------
# 仓库
# ----------------------------------------------------------------------------
def clone_repo(repo: Dict[str, Any], log: Log, dry: bool) -> str:
    """克隆到固定 commit。已存在的目录不会被改动。返回状态描述。"""
    url, commit = repo.get("url"), repo.get("commit")
    dst = ROOT / repo["dir"]
    if dst.exists() and any(dst.iterdir()):
        try:
            cur = subprocess.run(["git", "-C", str(dst), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        except Exception:
            cur = ""
        if commit and cur and not (cur.startswith(commit) or commit.startswith(cur)):
            msg = f"{dst.name}: 已存在但 commit 不一致（期望 {commit[:8]}，实际 {cur[:8]}）；未自动切换，请手动处理"
            print("  [警告] " + msg)
            return msg
        return f"{dst.name}: 已存在（{cur[:8]}）"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if commit:
        # 只抓取固定 commit（浅克隆），避免下载完整历史
        run(["git", "init", "-q", str(dst)], log, dry=dry)
        run(["git", "-C", str(dst), "remote", "add", "origin", url], log, dry=dry)
        try:
            run(["git", "-C", str(dst), "fetch", "-q", "--depth", "1", "origin", commit], log, dry=dry)
            run(["git", "-C", str(dst), "checkout", "-q", "FETCH_HEAD"], log, dry=dry)
        except RuntimeError:
            # 服务器不允许按 commit 抓取时退回完整克隆
            run(["git", "-C", str(dst), "fetch", "-q", "origin"], log, dry=dry)
            run(["git", "-C", str(dst), "checkout", "-q", commit], log, dry=dry)
    else:
        run(["git", "clone", "--depth", "1", url, str(dst)], log, dry=dry)
    return f"{dst.name}: 已克隆 @ {(commit or 'HEAD')[:8]}"


# ----------------------------------------------------------------------------
# 环境
# ----------------------------------------------------------------------------
def pick_manager(manager: str) -> str:
    if manager != "auto":
        return manager
    for m in ("mamba", "conda"):
        if shutil.which(m):
            return m
    if shutil.which("uv"):
        return "uv"
    return "venv"


def create_env(env_dir: Path, python: str, manager: str, dry: bool, log: Optional[Log]) -> None:
    if env_python(env_dir) is not None:
        print(f"  环境已存在: {env_dir}（不会重建；如需重装依赖加 --reinstall）")
        return
    mgr = pick_manager(manager)
    env_dir.parent.mkdir(parents=True, exist_ok=True)
    if mgr in ("conda", "mamba"):
        run([mgr, "create", "-y", "-p", str(env_dir), f"python={python}", "pip"], log, dry=dry)
    elif mgr == "uv":
        run(["uv", "venv", str(env_dir), "--python", python, "--seed"], log, dry=dry)
    else:
        exe = shutil.which(f"python{python}") or (sys.executable if f"{sys.version_info[0]}.{sys.version_info[1]}" == python else None)
        if exe is None:
            raise RuntimeError(f"找不到 Python {python}（没有 conda / uv，也没有 python{python}）；"
                               "请安装 Miniconda 或 uv 后重试")
        run([exe, "-m", "venv", str(env_dir)], log, dry=dry)
    if not dry:
        py = env_python(env_dir)
        run([str(py), "-m", "pip", "install", "-q", "--upgrade", "pip"], log)


def install_env(env_name: str, spec: Dict[str, Any], repo_dir: Optional[Path], args, log: Log) -> None:
    env_dir = ENVS / env_name
    existed = env_python(env_dir) is not None
    create_env(env_dir, str(spec.get("python", "3.10")), args.manager, args.dry_run, log)
    marker = env_dir / ".animemv3d_installed"
    if existed and marker.exists() and not args.reinstall:
        print(f"  依赖已安装（{marker.read_text().strip()}）；跳过。需要重装请加 --reinstall")
        return
    py = env_python(env_dir) or (env_dir / "bin" / "python")
    use_cpu = (bool(args.cpu) or not has_nvidia_gpu()) and not args.gpu
    cpu_spec = spec.get("cpu")
    if use_cpu and env_name != "main":
        if not cpu_spec:
            raise RuntimeError(
                f"环境 {env_name} 需要 NVIDIA GPU + CUDA 工具链（含 CUDA 扩展编译），没有提供 CPU 变体；"
                "本机未检测到 NVIDIA GPU（或指定了 --cpu）。请在带 GPU 的 Linux / WSL2 机器上运行本命令。")
        print("  [注意] 使用 CPU 变体：只安装能在 CPU 上运行的部分，CUDA 扩展被跳过")
    variant = "cpu" if use_cpu else str((spec.get("torch") or {}).get("cuda", "cuda"))

    subs = {"python": shlex.quote(str(py)), "repo": shlex.quote(str(repo_dir)) if repo_dir else "",
            "env": shlex.quote(str(env_dir)), "root": shlex.quote(str(ROOT))}

    def fmt(s: str) -> str:
        for k, v in subs.items():
            s = s.replace("{" + k + "}", v)
        return s

    if not use_cpu and env_name != "main":
        install_cuda_toolkit(env_dir, spec, args, log)
    cenv = toolchain_env(py)        # 之后的所有安装命令都带上环境自己的 PATH / CUDA_HOME / CC

    torch = spec.get("torch") or {}
    if torch.get("version"):
        index = "cpu" if use_cpu else torch.get("cuda", "cpu")
        pkgs = [f"torch=={torch['version']}"]
        if torch.get("torchvision"):
            pkgs.append(f"torchvision=={torch['torchvision']}")
        if torch.get("torchaudio"):
            pkgs.append(f"torchaudio=={torch['torchaudio']}")
        run([str(py), "-m", "pip", "install", *pkgs, "--index-url", f"https://download.pytorch.org/whl/{index}"],
            log, dry=args.dry_run, env=cenv)

    pip_list = list((cpu_spec or {}).get("pip", spec.get("pip") or []) if use_cpu else (spec.get("pip") or []))
    plain: List[str] = []
    for item in pip_list:
        plain += shlex.split(str(item))
    if plain:
        run([str(py), "-m", "pip", "install", *plain], log, dry=args.dry_run, env=cenv)

    extra_key = cpu_spec if (use_cpu and cpu_spec) else spec
    for cmd in extra_key.get("pip_extra") or []:
        run(fmt(str(cmd)), log, shell=True, dry=args.dry_run, env=cenv)
    for cmd in extra_key.get("post_install") or []:
        run(fmt(str(cmd)), log, shell=True, dry=args.dry_run, env=cenv)
    if not args.dry_run:
        marker.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} variant={variant}\n", encoding="utf-8")
        freeze = subprocess.run([str(py), "-m", "pip", "freeze"], capture_output=True, text=True).stdout
        (LOGS / f"pip_freeze_{env_name}.txt").write_text(freeze, encoding="utf-8")
        print(f"  已保存依赖快照: logs/pip_freeze_{env_name}.txt")


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def all_methods() -> List[str]:
    names = []
    for p in sorted((ROOT / "configs").glob("*.yaml")):
        if p.stem in ("default", "cameras"):
            continue
        names.append(p.stem)
    return names


def setup_method(method: str, args) -> Tuple[str, str]:
    import yaml

    if method in BLOCKED:
        return "blocked", BLOCKED[method]
    if method == "main":
        mcfg: Dict[str, Any] = {"env": "main"}
    else:
        cfg_path = ROOT / "configs" / f"{method}.yaml"
        if not cfg_path.exists():
            return "failed", f"没有配置文件 {cfg_path}"
        mcfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    env_name = mcfg.get("env", "main")
    log = Log(LOGS / f"setup_{env_name}.log")
    notes: List[str] = []
    repos = mcfg.get("repos") or ([mcfg["repo"]] if mcfg.get("repo") else [])
    if not args.skip_repos:
        for r in repos:
            notes.append(clone_repo(r, log, args.dry_run))
    if not args.skip_env:
        spec_path = ROOT / "environments" / f"{env_name}.yaml"
        if not spec_path.exists():
            return "failed", f"没有环境规格 {spec_path}"
        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
        repo_dir = (ROOT / mcfg["repo"]["dir"]) if mcfg.get("repo") else None
        for pkg in spec.get("system_packages") or []:
            log.write(f"# 系统依赖（需自行安装）: {pkg}")
        install_env(env_name, spec, repo_dir, args, log)
        notes.append(f"环境 envs/{env_name} " + ("（dry-run：以上命令未执行）" if args.dry_run else "就绪")))
    return "ok", "；".join(notes)


def main() -> int:
    ap = argparse.ArgumentParser(description="AnimeMV3DBench 安装脚本")
    ap.add_argument("--method", required=True, help="方法名 | main | all（逗号分隔可指定多个）")
    ap.add_argument("--cpu", action="store_true", help="强制安装 CPU 变体（无 GPU 时自动启用）")
    ap.add_argument("--manager", default="auto", choices=["auto", "conda", "mamba", "uv", "venv"])
    ap.add_argument("--gpu", action="store_true",
                    help="强制安装 GPU 变体（nvidia-smi 不可见但确实有 GPU 时使用；也可配合 --dry-run 查看 GPU 安装步骤）")
    ap.add_argument("--cuda-toolkit", default="auto", choices=["auto", "skip"],
                    help="auto：用 conda / mamba 创建的环境会自动装入匹配的 CUDA Toolkit（nvcc）；skip：使用系统已有的")
    ap.add_argument("--skip-env", action="store_true", help="只克隆仓库，不创建环境")
    ap.add_argument("--skip-repos", action="store_true", help="只创建环境，不克隆仓库")
    ap.add_argument("--reinstall", action="store_true", help="环境已存在时重新执行依赖安装（不会删除环境）")
    ap.add_argument("--dry-run", action="store_true", help="只打印命令")
    args = ap.parse_args()
    _bootstrap_yaml()

    methods: List[str] = []
    for m in args.method.split(","):
        m = m.strip()
        if m == "all":
            methods += ["main"] + all_methods()
        elif m:
            methods.append(m)
    seen, ordered = set(), []
    for m in methods:
        if m not in seen:
            seen.add(m)
            ordered.append(m)

    results: List[Tuple[str, str, str]] = []
    for m in ordered:
        print(f"\n=== {m} ===", flush=True)
        try:
            status, msg = setup_method(m, args)
        except Exception as e:  # noqa: BLE001  单个方法失败不能影响其它方法
            status, msg = "failed", f"{type(e).__name__}: {e}"
        print(f"  -> {status}: {msg}")
        results.append((m, status, msg))

    print("\n================ 安装结果 ================")
    for m, status, msg in results:
        first = msg.splitlines()[0] if msg else ""
        print(f"{m:20s} {status:8s} {first[:150]}")
    print(f"详细日志: {LOGS}/setup_<env>.log")
    return 0 if all(s in ("ok", "blocked") for _, s, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
