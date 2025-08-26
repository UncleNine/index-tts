#!/usr/bin/env python3
"""
多音色功能示例脚本
演示如何使用 IndexTTS 的多音色功能
"""

import os
import sys
import re

# 添加项目路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)
sys.path.append(os.path.join(project_root, "indextts"))

from indextts.infer import IndexTTS

def parse_text_with_speakers(text):
    """解析文本中的角色标识，返回角色和对应的文本片段"""
    pattern = r'\(([A-Z])\)：(.+?)(?=\([A-Z]\)：|$)'
    matches = re.findall(pattern, text, re.DOTALL)
    
    if not matches:
        return [("A", text.strip())]
    
    result = []
    for speaker, content in matches:
        result.append((speaker, content.strip()))
    
    return result

def main():
    """主函数 - 演示多音色功能"""
    print("=== IndexTTS 多音色功能示例 ===\n")
    
    # 检查模型文件
    model_dir = os.path.join(project_root, "checkpoints")
    if not os.path.exists(model_dir):
        print(f"❌ 模型目录不存在：{model_dir}")
        print("请先下载 IndexTTS 模型文件")
        return
    
    # 初始化 TTS 模型
    print("🔄 正在初始化 TTS 模型...")
    try:
        tts = IndexTTS(
            model_dir=model_dir, 
            cfg_path=os.path.join(model_dir, "config.yaml"),
            is_fp16=True,
            use_cuda_kernel=False
        )
        print("✅ TTS 模型初始化成功")
    except Exception as e:
        print(f"❌ TTS 模型初始化失败：{e}")
        return
    
    # 示例文本
    example_texts = [
        {
            "name": "简单对话",
            "text": """(A)：你好，我是小明。
(B)：你好，我是小红。
(A)：很高兴认识你！
(B)：我也很高兴认识你！"""
        },
        {
            "name": "复杂对话",
            "text": """(A)：大家好，欢迎来到今天的节目。我是主持人小明。
(B)：大家好，我是今天的嘉宾小红，很高兴来到这里。
(A)：今天我们要聊的话题是人工智能的发展。
(B)：这是一个非常有趣的话题，人工智能确实在快速发展。
(A)：你觉得人工智能会对我们的生活产生什么影响呢？
(B)：我认为人工智能会让我们的生活更加便利，但同时也需要我们谨慎对待。"""
        }
    ]
    
    # 模拟音频文件路径（实际使用时需要真实的音频文件）
    speaker_audio_map = {
        "A": os.path.join(project_root, "tests", "sample_prompt.wav"),
        "B": os.path.join(project_root, "tests", "sample_prompt2.wav"),
        "C": None,
        "D": None
    }
    
    # 检查音频文件
    print("\n📁 检查参考音频文件...")
    valid_speakers = []
    for speaker, audio_path in speaker_audio_map.items():
        if audio_path and os.path.exists(audio_path):
            valid_speakers.append(speaker)
            print(f"✅ 角色 {speaker}：{audio_path}")
        else:
            print(f"❌ 角色 {speaker}：文件不存在")
    
    if not valid_speakers:
        print("⚠️  没有找到有效的参考音频文件")
        print("请确保 tests/sample_prompt.wav 文件存在")
        return
    
    # 创建输出目录
    output_dir = os.path.join(project_root, "outputs", "examples")
    os.makedirs(output_dir, exist_ok=True)
    
    # 处理每个示例
    for i, example in enumerate(example_texts):
        print(f"\n🎯 处理示例 {i+1}：{example['name']}")
        print(f"📝 文本内容：\n{example['text']}")
        
        # 解析角色
        speaker_segments = parse_text_with_speakers(example['text'])
        print(f"🔍 解析结果：{speaker_segments}")
        
        # 生成音频
        output_path = os.path.join(output_dir, f"example_{i+1}_{example['name']}.wav")
        print(f"🎵 生成音频：{output_path}")
        
        try:
            result = tts.infer_multi_speaker(
                speaker_segments=speaker_segments,
                speaker_audio_map=speaker_audio_map,
                output_path=output_path,
                verbose=True,
                max_text_tokens_per_sentence=120
            )
            
            if result:
                print(f"✅ 音频生成成功：{result}")
            else:
                print("❌ 音频生成失败")
                
        except Exception as e:
            print(f"❌ 生成过程中出现错误：{e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n🎉 示例处理完成！")
    print(f"📂 输出文件保存在：{output_dir}")
    print(f"🔊 可以使用音频播放器播放生成的 WAV 文件")

if __name__ == "__main__":
    main()
