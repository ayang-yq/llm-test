"""诊断 WSL2 中的 GPU 和 CUDA 配置"""

import sys
import subprocess
import platform


def run_command(cmd):
    """运行 shell 命令并返回输出"""
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=5
        )
        return result.stdout.strip(), result.returncode
    except Exception as e:
        return str(e), -1


def main():
    print("=" * 60)
    print("WSL2 GPU/CUDA 诊断工具")
    print("=" * 60)

    # 1. 系统信息
    print("\n【1. 系统信息】")
    print(f"   操作系统: {platform.system()} {platform.release()}")
    print(f"   Python 版本: {sys.version}")

    # 2. PyTorch CUDA 检查
    print("\n【2. PyTorch CUDA 状态】")
    try:
        import torch
        print(f"   PyTorch 版本: {torch.__version__}")
        print(f"   CUDA 可用: {torch.cuda.is_available()}")

        if not torch.cuda.is_available():
            print("   ⚠️  PyTorch 检测不到 CUDA")

            # 检查编译时的 CUDA 版本
            if hasattr(torch.version, 'cuda'):
                print(f"   编译时的 CUDA 版本: {torch.version.cuda}")

        else:
            print(f"   CUDA 版本: {torch.version.cuda}")
            print(f"   GPU 数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")

    except ImportError:
        print("   ✗ PyTorch 未安装")
        return

    # 3. nvidia-smi 检查
    print("\n【3. nvidia-smi 检查】")
    output, code = run_command("nvidia-smi")
    if code == 0:
        print("   ✓ nvidia-smi 可用")
        print("\n   GPU 信息:")
        # 只显示前几行关键信息
        lines = output.split('\n')[:20]
        for line in lines:
            print(f"   {line}")
    else:
        print("   ✗ nvidia-smi 不可用")
        print("   说明: NVIDIA 驱动未安装或无法访问 GPU")

    # 4. nvcc 检查
    print("\n【4. nvcc (CUDA 编译器) 检查】")
    output, code = run_command("nvcc --version")
    if code == 0:
        print("   ✓ nvcc 可用")
        print(f"   {output}")
    else:
        print("   ✗ nvcc 不可用")
        print("   说明: CUDA Toolkit 未安装或不在 PATH 中")

    # 5. WSL 版本检查
    print("\n【5. WSL 信息】")
    output, code = run_command("wsl.exe --version 2>/dev/null")
    if code == 0:
        print("   ✓ 在 WSL2 环境中运行")
        print(f"   {output}")
    else:
        print("   ℹ️  无法确定 WSL 版本")

    # 6. 推荐解决方案
    print("\n" + "=" * 60)
    print("【诊断结果和建议】")
    print("=" * 60)

    has_nvidia_smi = run_command("nvidia-smi")[1] == 0
    has_cuda_available = False
    try:
        import torch
        has_cuda_available = torch.cuda.is_available()
    except:
        pass

    if has_nvidia_smi and not has_cuda_available:
        print("\n情况: nvidia-smi 可用但 PyTorch 检测不到 CUDA")
        print("\n可能原因:")
        print("  1. CUDA Toolkit 在 WSL2 中未安装")
        print("  2. PyTorch 版本与 CUDA 驱动不匹配")
        print("  3. 环境变量配置问题")
        print("\n建议操作:")
        print("  1. 检查 Windows NVIDIA 驱动是否为 WSL 专用版本")
        print("  2. 在 WSL2 中安装 CUDA Toolkit:")
        print("     https://developer.nvidia.com/cuda-downloads")
        print("  3. 或者安装 CPU 版本的 PyTorch（不需要 GPU）")

    elif not has_nvidia_smi:
        print("\n情况: nvidia-smi 不可用")
        print("\n可能原因:")
        print("  1. Windows 主系统没有 NVIDIA GPU")
        print("  2. NVIDIA 驱动未安装")
        print("  3. WSL2 无法访问 Windows 的 GPU")
        print("\n建议操作:")
        print("  1. 确认 Windows 主系统是否有 NVIDIA GPU")
        print("  2. 安装 WSL 专用 NVIDIA 驱动:")
        print("     https://developer.nvidia.com/cuda/wsl")
        print("  3. 或者继续使用 CPU 版本（性能较慢）")

    elif has_cuda_available:
        print("\n✓ CUDA 配置正确！可以正常使用 GPU")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
