# track-meter

Offline analysis of WAV audio files for DJs and producers: loudness,
true peak, tempo (BPM), musical key with Camelot code, energy, and a
spectrum-cutoff hint that can flag a possible lossy-sourced
("fake lossless") file.

Pure Python 3 standard library — no pip installs, no external binaries,
no network. All code and text are original.

## Usage

```sh
python3 track_meter.py track.wav
python3 track_meter.py track1.wav track2.wav --json
python3 track_meter.py ~/Music/wavs/ --csv
```

- Inputs are WAV files and/or folders. A folder is scanned
  **non-recursively** for `*.wav` files (case-insensitive), in sorted
  order.
- Default output is human-readable text, one block per track.
  `--json` prints a JSON array of objects; `--csv` prints CSV rows.
- In batch mode one corrupt/unsupported file produces an `error` entry
  and does not stop the rest. Exit code is 0 if at least one file was
  analyzed, 1 if none could be.
- Silent files report `null` (JSON) / `-inf` (text) for level metrics
  and no BPM/key, instead of crashing.

### Input format

**WAV only.** Supported: PCM integer 8/16/24/32-bit and IEEE float
32-bit (64-bit float is also accepted), mono, stereo, or more channels
(all channels are measured; BPM/key use a mono downmix),
`WAVE_FORMAT_EXTENSIBLE` with a PCM/float subformat, and extra RIFF
chunks in any order. MP3/FLAC/AIFF/OGG are out of scope for this
standard-library-only build — convert to WAV first with your tool of
choice.

## What it reports

| Field | Meaning |
|---|---|
| `duration_s`, `sample_rate`, `channels`, `bit_depth`, `format` | File basics |
| `sample_peak_dbfs`, `rms_dbfs`, `crest_factor_db` | Peak, RMS, and their difference |
| `dc_offset`, `clipped_samples`, `silence_ratio` | Mean sample value; count of samples with \|x\| ≥ 0.999; fraction of frames below −60 dBFS |
| `integrated_loudness_lufs` | Gated integrated loudness estimate (see below) |
| `true_peak_dbtp` | Inter-sample peak estimate (see below) |
| `bpm`, `bpm_confidence` | Tempo estimate and 0–1 confidence |
| `key`, `key_short`, `camelot`, `key_confidence` | e.g. `A minor`, `Am`, `8A`; confidence is the correlation margin over the runner-up key |
| `energy` | 1–10 score (formula below) |
| `onsets_per_second` | Detected onset density used by the energy score |
| `spectrum_cutoff_hz`, `possible_lossy_source` | Cutoff heuristic (see below) |
| `notes` | Human-readable caveats for this track |

## Method and honest limits

These are **estimates**, not measurements from a certified meter.
Treat them as sorting/prep hints, not mastering decisions.

- **Loudness** is a BS.1770-style estimate, not a certified meter:
  K-weighting (high shelf f0 = 1681.97 Hz, G = +4.0 dB,
  Q = 0.7072; high pass f0 = 38.14 Hz, Q = 0.5003; biquad coefficients
  computed per sample rate with RBJ formulas), 400 ms blocks with 75%
  overlap, absolute gate −70 LUFS, relative gate −10 LU, −0.691
  offset. Channel weights are 1.0 for every channel (surround
  weighting is not modelled). Files shorter than 400 ms are measured
  as a single block.
- **True peak** is estimated by 4× oversampling with Catmull-Rom cubic
  interpolation between samples. It catches common inter-sample peaks
  but is not a polyphase-filter measurement and can under-read
  pathological signals.
- **BPM** comes from an onset envelope (frame-RMS increases of the
  first-differenced mono signal — a crude high-frequency emphasis that
  suppresses sustained-tone fluctuation — hop ≈ 512 samples at
  44.1 kHz scaled by sample rate) autocorrelated over
  40–240 BPM, with a gentle log-domain prior centred near 115 BPM so
  half/double-tempo answers must win on evidence. It works best on
  steady, percussive material; rubato, ambient, or heavily swung
  tracks can fool it. `bpm` is `null` when no reliable periodicity is
  found. Synthetic click tracks at 90 and 120 BPM are detected within
  ±2 BPM in the test suite.
- **Key** comes from a chromagram (own radix-2 FFT, 4096-point Hann
  frames; bins from 50 Hz to 5 kHz mapped to 12 pitch classes)
  correlated against the Krumhansl–Schmuckler major/minor profiles.
  Relative major/minor pairs (e.g. A minor vs C major) are inherently
  ambiguous — check `key_confidence` (the margin over the runner-up).
- **Energy** (1–10) is a transparent heuristic, not a perceptual
  model: `7 × clamp((LUFS + 30) / 24, 0, 1)` for loudness (−30…−6
  LUFS) plus `3 × clamp(onsets_per_second / 4, 0, 1)` for onset
  density, clamped to 1–10 and rounded.
- **Spectrum cutoff** is a heuristic: from averaged FFT magnitudes,
  the upper edge of the highest 500 Hz band whose RMS magnitude is
  within 50 dB of the strongest band. `possible_lossy_source` is
  flagged when the cutoff is below 16 kHz while the sample rate is
  ≥ 44.1 kHz. A dark master, a low-passed intro, or vintage recording
  can trigger it without any lossy step, and a lossy file padded with
  ultrasonic noise can evade it. It is a prompt to listen closer, not
  proof.
- **Performance:** level/loudness/true-peak pass over every sample;
  key/cutoff use at most 64 evenly spaced FFT frames across the track
  so pure-Python analysis stays fast on long files. Very long
  multi-channel files still need memory proportional to their length.

## Tests

```sh
python3 -m unittest discover -s tests -v
```

22 offline tests synthesize their own WAVs in temp directories
(parser formats, known sine levels, loudness ratios, BPM click tracks,
key detection, Camelot mapping, cutoff heuristic, silence, batch
errors, JSON/CSV output).

## Inspiration

The feature set was inspired by the Product Hunt product
[the kluc](https://www.producthunt.com/products/the-kluc)
(#18 on 2026-12-06), an offline DJ track-analysis tool. This is a
clean-room functional replica: no code, text, or branding from that
product is used; everything here is original.

## License

MIT — see [LICENSE](LICENSE).

---

## 简体中文说明

track-meter 是一个离线的 WAV 音频分析命令行工具，面向 DJ 与音乐制作人：
输出响度、真峰值、BPM、调性与 Camelot 编码、能量值（1–10），以及一个
频谱截止频率启发式提示（可疑似有损转无损的"假无损"文件）。

纯 Python 3 标准库实现，无需 pip 安装、无外部程序、无网络。代码与文案
均为原创。

### 用法

```sh
python3 track_meter.py track.wav
python3 track_meter.py track1.wav track2.wav --json
python3 track_meter.py ~/Music/wavs/ --csv
```

- 输入可以是 WAV 文件和/或文件夹；文件夹只扫描一层（不递归）`*.wav`。
- 默认输出人类可读文本；`--json` 输出 JSON 数组；`--csv` 输出 CSV。
- 批量模式下单个损坏文件只产生一条 `error` 记录，不影响其余文件；
  至少成功分析一个文件时退出码为 0，全部失败为 1。
- 静音文件不会崩溃：电平类指标为 `null`/`-inf`，BPM 与调性为空。

### 输入格式

**仅支持 WAV**：PCM 整数 8/16/24/32 位、IEEE float 32 位（64 位亦可），
单声道/立体声/多声道（BPM 与调性使用单声道混缩），支持
`WAVE_FORMAT_EXTENSIBLE`。MP3/FLAC/AIFF 不在本纯标准库版本的范围内，
请先自行转成 WAV。

### 方法与局限（如实说明）

以下均为**估计值**，不是认证仪表的结果，适合做曲目整理与预处理参考，
不适合作为母带决策依据。

- **响度**：BS.1770 风格估计（非认证仪表）。K 加权两级双二阶滤波
  （高频搁架 f0 = 1681.97 Hz、G = +4.0 dB、Q = 0.7072；高通
  f0 = 38.14 Hz、Q = 0.5003；系数按采样率用 RBJ 公式计算），
  400 ms 分块、75% 重叠，绝对门限 −70 LUFS、相对门限 −10 LU、
  偏移 −0.691；所有声道权重均为 1.0（不建模环绕声道权重）。
- **真峰值**：4 倍过采样 + Catmull-Rom 三次插值的估计，能发现常见
  采样间峰值，但不是多相滤波的精确测量。
- **BPM**：起始包络（单声道信号一阶差分后的帧 RMS 增量，粗略的
  高频强调，可抑制持续音的缓慢波动）自相关，范围 40–240 BPM，带以
  115 BPM 为中心的弱先验以抑制半速/倍速误判。对节拍稳定、打击乐
  明确的曲目效果最好；自由节奏、氛围、强摇摆曲目可能误判。
  测试中 90/120 BPM 合成点击轨的检测误差在 ±2 BPM 内。
- **调性**：色度图（自写基-2 FFT，4096 点 Hann 窗，50 Hz–5 kHz
  映射到 12 个音级）与 Krumhansl–Schmuckler 大/小调模板相关。
  关系大小调（如 A 小调与 C 大调）本身存在歧义，请参考
  `key_confidence`（与第二名调性的相关系数差）。
- **能量值**（1–10）是透明的启发式公式：响度部分
  `7 × clamp((LUFS + 30) / 24, 0, 1)` 加起始密度部分
  `3 × clamp(每秒起始数 / 4, 0, 1)`，钳制到 1–10 后四舍五入。
- **频谱截止**是启发式判断：平均 FFT 幅度中，RMS 幅度在最强频带
  50 dB 以内的最高 500 Hz 频带的上边缘；采样率 ≥ 44.1 kHz 且截止
  低于 16 kHz 时标记 `possible_lossy_source`。偏暗的母带、低通
  前奏、老录音都可能误报；加了超声噪声的有损文件也可能漏报。
  它只是提醒你仔细听，不是证据。
- **性能**：电平/响度/真峰值逐采样计算；调性与截止频率最多取全曲
  均匀分布的 64 帧 FFT，保证纯 Python 分析长文件也足够快。

### 灵感来源

功能集灵感来自 Product Hunt 产品
[the kluc](https://www.producthunt.com/products/the-kluc)
（2026-12-06 第 18 名）。本项目为 clean-room 功能复刻：未使用该产品
的任何代码、文案或品牌元素，全部为原创。

### 许可证

MIT，见 [LICENSE](LICENSE)。
