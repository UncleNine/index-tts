#!/usr/bin/env python3
"""
IndexTTS 多音色功能启动脚本
"""

import os
import sys
import subprocess

def main():
    """启动多音色Web UI"""
    print("🎤 IndexTTS 多音色功能启动器")
    print("=" * 50)
    
    # 检查模型文件
    model_dir = "checkpoints"
    required_files = [
        "bigvgan_generator.pth",
        "bpe.model", 
        "gpt.pth",
        "config.yaml"
    ]
    
    print("🔍 检查模型文件...")
    missing_files = []
    for file in required_files:
        file_path = os.path.join(model_dir, file)
        if os.path.exists(file_path):
            print(f"✅ {file}")
        else:
            print(f"❌ {file}")
            missing_files.append(file)
    
    if missing_files:
        print(f"\n❌ 缺少以下模型文件：{missing_files}")
        print("请先下载 IndexTTS 模型文件到 checkpoints 目录")
        return
    
    print("\n✅ 模型文件检查完成")
    
    # 启动Web UI
    print("\n🚀 启动多音色Web UI...")
    print("📱 界面将在浏览器中打开")
    print("🔗 默认地址：http://127.0.0.1:7860")
    print("⏹️  按 Ctrl+C 停止服务")
    print("-" * 50)
    
    try:
        # 启动webui.py
        subprocess.run([
            sys.executable, "webui.py",
            "--port", "7860",
            "--host", "127.0.0.1"
        ])
    except KeyboardInterrupt:
        print("\n👋 服务已停止")
    except Exception as e:
        print(f"\n❌ 启动失败：{e}")

if __name__ == "__main__":
    main()
