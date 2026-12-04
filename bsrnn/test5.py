import numpy as np
import torch
from module_xian_t_f import BSRNN
import os
from tqdm import tqdm
import librosa
import soundfile as sf


@torch.no_grad()
def enhance_one_track(model, audio_path, saved_dir, n_fft=512, hop=128):
    """
    增强单个音频文件并保存增强结果。

    :param model: 加载的深度学习模型
    :param audio_path: 输入音频路径
    :param saved_dir: 保存增强音频的根目录
    :param n_fft: STFT的窗长
    :param hop: STFT的跳步长度
    """
    noisy, sr = librosa.load(audio_path, sr=32000)
    noisy_pad = np.pad(noisy, hop, mode='reflect')
    noisy_pad = torch.Tensor(noisy_pad).unsqueeze(0).cuda()
    assert sr == 32000

    length = len(noisy)

    noisy_spec = torch.stft(noisy_pad, n_fft, hop, window=torch.hann_window(n_fft).cuda(), return_complex=True)
    est_spec = model(noisy_spec)

    est_audio = torch.istft(est_spec, n_fft, hop, window=torch.hann_window(n_fft).cuda())
    est_audio = torch.flatten(est_audio[:, hop:length + hop]).cpu().numpy()

    assert len(est_audio) == length

    # 保留原始文件的相对路径
    rel_path = os.path.relpath(audio_path, noisy_dir)
    saved_path = os.path.join(saved_dir, rel_path)
    os.makedirs(os.path.dirname(saved_path), exist_ok=True)  # 创建子目录
    sf.write(saved_path, est_audio, sr)


def evaluation(model_path, noisy_dir, saved_dir):
    """
    遍历指定目录，对所有 WAV 文件进行增强处理。

    :param model_path: 模型文件路径
    :param noisy_dir: 输入音频文件的根目录
    :param saved_dir: 增强音频文件的保存目录
    """
    n_fft = 512
    model = BSRNN(num_channel=64, num_layer=5).cuda()
    model.load_state_dict(torch.load(model_path))
    model.eval()

    # 遍历所有子目录并收集 WAV 文件路径
    audio_list = []
    for root, _, files in os.walk(noisy_dir):
        for file in files:
            if file.endswith('.wav'):
                audio_list.append(os.path.join(root, file))

    # 增强处理，显示进度条
    with tqdm(total=len(audio_list), desc="Enhancing audio files", unit="file") as pbar:
        for audio in audio_list:
            enhance_one_track(model, audio, saved_dir, n_fft, n_fft // 4)
            pbar.update(1)


# 手动指定参数
model_path = ''  # 模型路径
noisy_dir = r''  # 待增强的音频文件夹
saved_dir = r''  # 保存增强结果的文件夹

# 运行增强
evaluation(model_path, noisy_dir, saved_dir)


