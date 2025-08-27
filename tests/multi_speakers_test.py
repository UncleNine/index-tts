import os
from pathlib import Path
from indextts.infer import IndexTTS
import os
from pathlib import Path
from pydub import AudioSegment
from pydub.utils import make_chunks


def generate_dialog_audio(dialog, tts, output_dir="outputs", merge_output="merged_dialog.wav"):
    """
    根据对话内容生成带角色区分的音频文件并合并为一个完整音频

    参数:
        dialog: 对话列表，每个元素是包含角色和文本的元组
        tts: 已初始化的IndexTTS实例
        output_dir: 输出音频文件的目录
        merge_output: 合并后的音频文件名
    """
    # 创建输出目录（如果不存在）
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 为不同角色指定不同的音频提示文件
    role_prompts = {
        "A": "tests/sample_prompt.wav",  # A角色的音频提示
        "B": "tests/sample_prompt2.wav"  # B角色的音频提示
    }

    # 存储生成的音频文件路径
    generated_files = []

    # 处理对话中的每一句
    for i, (role, text) in enumerate(dialog):
        if role not in role_prompts:
            print(f"警告: 角色 {role} 没有对应的音频提示，将使用默认提示")
            prompt_wav = "tests/sample_prompt.wav"  # 默认提示
        else:
            prompt_wav = role_prompts[role]

        # 生成输出文件名，包含角色和序号
        output_filename = f"{output_dir}/dialog_{i:02d}_{role}_{text[:5]}.wav"
        generated_files.append(output_filename)

        # 生成音频
        print(f"生成 {role} 的语音: {text[:20]}...")
        tts.infer(
            audio_prompt=prompt_wav,
            text=text,
            output_path=output_filename,
            verbose=True
        )

    # 合并所有音频文件
    if generated_files:
        # 初始化合并音频
        combined = AudioSegment.empty()

        # 添加每个音频片段，中间添加短暂停顿
        for file in generated_files:
            audio = AudioSegment.from_wav(file)
            combined += audio
            # 在对话之间添加0.5秒停顿
            combined += AudioSegment.silent(duration=500)

        # 保存合并后的音频
        merge_path = f"{output_dir}/{merge_output}"
        combined.export(merge_path, format="wav")
        print(f"所有对话已合并为单个音频: {merge_path}")

    print(f"所有对话音频已生成，保存到 {output_dir} 目录")


# 使用示例
if __name__ == "__main__":

    # 初始化TTS引擎
    tts = IndexTTS(
        cfg_path="../checkpoints/config.yaml",
        model_dir="../checkpoints",
        is_fp16=True,
        use_cuda_kernel=False
    )

    # 示例对话
    # dialog = [
    #     ("A", "大家好，我是A，很高兴参加这次讨论"),
    #     ("B", "你好A，我是B，久仰大名"),
    #     ("A", "听说你对AI技术很有研究？"),
    #     ("B", "不敢当，只是有些兴趣而已，我们可以互相交流")
    # ]

    dialog = [
        ("A",
         "Good morning! Did you catch the weather forecast this morning? It feels a bit chilly outside compared to yesterday."),
        ("B",
         "Morning! I didn’t, actually. I just threw on a light jacket and rushed out. Now that you mention it, there’s a crisp wind blowing, isn’t there?"),
        ("A",
         "Totally! The radio said the temperature dropped to 12°C overnight—down from 18°C yesterday. I even saw some people wearing scarves on my way here."),
        ("B",
         "Wow, that’s a big drop! Do you think it’ll stay this cold all day? I have a walk in the park planned with my sister this afternoon."),
        ("A",
         "Let me check my phone—oh, the forecast says it’ll warm up a little by noon, maybe reach 15°C. But it’s going to be cloudy all day, no sunshine."),
        ("B",
         "Cloudy is okay, as long as it doesn’t rain. Last week, we planned a picnic and got caught in a sudden shower. We had to run back with our food!"),
        ("A",
         "Oh, that’s the worst! Speaking of rain, the forecast mentions a 20% chance of light drizzle tonight. Nothing heavy, though—probably just a few drops."),
        ("B",
         "Phew, that’s a relief. My sister’s been looking forward to this walk for days. She wants to take photos of the autumn leaves before they fall."),
        ("A",
         "Autumn leaves in the park must be beautiful right now! The cool weather actually makes walking more pleasant—no sweating like we did in summer."),
        ("B",
         "Exactly! I hate those hot, humid afternoons where you feel sticky just standing outside. This crisp air is way better. Do you have any weekend plans that depend on the weather?"),
        ("A",
         "I’m thinking of hiking with my brother on Saturday. The forecast says it’ll be sunny then, around 16°C—perfect hiking weather."),
        ("B",
         "That sounds great! Hiking in this weather is ideal—not too hot, not too cold. Just don’t forget to bring a jacket; even sunny autumn days can get cool in the mountains."),
        ("A",
         "Good tip! I’ll pack one. By the way, do you know if next week will stay this cool? I need to decide if I should bring my heavy coat back from the closet."),
        ("B",
         "I heard next Tuesday might have a small warm-up—up to 19°C—but then it’ll drop again by Wednesday. So probably not time for the heavy coat yet, just light layers."),
        ("A", "Layers make sense. It’s that time of year where you can go from cold in the morning to warm at noon."),
        ("B",
         "Totally! Well, I should head to my office now. Fingers crossed the drizzle holds off until tonight so our park walk doesn’t get ruined."),
        ("A", "Fingers crossed! Have a good day, and tell your sister I hope she gets great photos."),
        ("B", "Thanks! You too—enjoy planning your hiking trip. See you tomorrow!"),
        ("A", "See you tomorrow!")
    ]

    # 生成对话音频并合并
    generate_dialog_audio(dialog, tts)
