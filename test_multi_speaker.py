#!/usr/bin/env python3
"""
测试多音色功能的脚本
"""

import os
import sys
import re

# 添加项目路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
sys.path.append(os.path.join(current_dir, "indextts"))

from indextts.infer import IndexTTS

def parse_text_with_speakers(text):
    """解析文本中的角色标识，返回角色和对应的文本片段"""
    # 匹配 (A)、(B) 等角色标识
    pattern = r'\(([A-Z])\)：(.+?)(?=\([A-Z]\)：|$)'
    matches = re.findall(pattern, text, re.DOTALL)
    
    if not matches:
        # 如果没有角色标识，返回默认角色A
        return [("A", text.strip())]
    
    result = []
    for speaker, content in matches:
        result.append((speaker, content.strip()))
    
    return result

def test_multi_speaker():
    """测试多音色功能"""
    print("开始测试多音色功能...")
    
    # 初始化TTS模型
    model_dir = "checkpoints"
    cfg_path = os.path.join(model_dir, "config.yaml")
    
    if not os.path.exists(model_dir):
        print(f"模型目录 {model_dir} 不存在，请先下载模型")
        return
    
    tts = IndexTTS(model_dir=model_dir, cfg_path=cfg_path, is_fp16=True, use_cuda_kernel=False)
    
    # 测试文本
    test_text = """(A)：你好，我是小明，很高兴认识你！
(B)：你好，我是小红，我也很高兴认识你！
(A)：今天天气真不错，要不要一起去散步？
(B)：好啊，我也正想出去走走呢。"""
    
    print(f"测试文本：\n{test_text}")
    
    # 解析角色
    speaker_segments = parse_text_with_speakers(test_text)
    print(f"解析结果：{speaker_segments}")
    
    # 模拟音频文件路径（实际使用时需要真实的音频文件）
    speaker_audio_map = {
        "A": "tests/sample_prompt.wav",  # 假设存在这个文件
        "B": "tests/sample_prompt.wav",  # 实际使用时应该是不同的音频文件
        "C": None,
        "D": None
    }
    
    # 检查音频文件是否存在
    valid_speakers = []
    for speaker, audio_path in speaker_audio_map.items():
        if audio_path and os.path.exists(audio_path):
            valid_speakers.append(speaker)
            print(f"找到角色 {speaker} 的音频文件：{audio_path}")
        else:
            print(f"角色 {speaker} 的音频文件不存在：{audio_path}")
    
    if not valid_speakers:
        print("没有找到有效的音频文件，无法进行测试")
        return
    
    # 输出文件路径
    output_path = "outputs/test_multi_speaker.wav"
    os.makedirs("outputs", exist_ok=True)
    
    print(f"开始生成多音色音频...")
    print(f"输出文件：{output_path}")
    
    try:
        # 使用普通推理模式
        result = tts.infer_multi_speaker(
            speaker_segments=speaker_segments,
            speaker_audio_map=speaker_audio_map,
            output_path=output_path,
            verbose=True,
            max_text_tokens_per_sentence=120
        )
        
        if result:
            print(f"✅ 多音色音频生成成功：{result}")
        else:
            print("❌ 多音色音频生成失败")
            
    except Exception as e:
        print(f"❌ 测试过程中出现错误：{e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_multi_speaker()
