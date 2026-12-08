#!/usr/bin/env python3
"""track-meter: offline analysis of WAV audio files for DJs and producers.

Pure Python 3 standard library. No pip installs, no external binaries.

For each track it estimates: duration, sample peak, RMS, crest factor,
DC offset, clipped samples, silence ratio, integrated loudness
(BS.1770-style K-weighted estimate), true peak (4x cubic-interpolation
estimate), tempo (BPM, onset-envelope autocorrelation), musical key and
Camelot code (chromagram + Krumhansl-Schmuckler profiles), an energy
score (1-10), and a spectrum-cutoff heuristic that can hint at a
lossy-sourced ("fake lossless") file.

Only WAV input is supported (PCM 8/16/24/32-bit integer and 32-bit
float; 64-bit float is also accepted). MP3/FLAC/AIFF are out of scope
for this standard-library-only build.

All code is original. The feature set was inspired by the Product Hunt
product "the kluc" (https://www.producthunt.com/products/the-kluc);
no code, text, or branding from that product is used.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import struct
import sys
from array import array
from dataclasses import dataclass
from itertools import accumulate
from operator import mul

__version__ = "0.1.0"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Schmuckler key profiles (tonic first).
MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                 2.52, 5.19, 2.39, 3.66, 2.88, 2.88]
MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

SILENCE_THRESHOLD = 10.0 ** (-60.0 / 20.0)  # -60 dBFS amplitude
CLIP_THRESHOLD = 0.999

# Spectrum analysis: at most this many evenly spaced FFT frames per track,
# so long files stay fast in pure Python (documented in README).
FFT_SIZE = 4096
MAX_SPECTRUM_FRAMES = 64
CUTOFF_BAND_HZ = 500.0
CUTOFF_THRESHOLD_DB = -50.0


class WavError(ValueError):
    """Raised when a file is not a supported, well-formed WAV file."""


@dataclass
class WavData:
    sample_rate: int
    channels: int
    bit_depth: int          # bits per sample as stored (valid bits if given)
    format_name: str        # e.g. "PCM 16-bit", "float 32-bit"
    frames: int
    channel_data: list      # list of array('f'), one per channel, -1..1 ish

    @property
    def duration_s(self) -> float:
        return self.frames / self.sample_rate if self.sample_rate else 0.0


# ---------------------------------------------------------------------------
# WAV parsing (hand-written RIFF parser)
# ---------------------------------------------------------------------------

# Standard WAVE_FORMAT_EXTENSIBLE subformat GUID suffix (bytes 2..15 of the
# GUID as stored in the file): {xxxxxxxx-0000-0010-8000-00aa00389b71}
_EXTENSIBLE_GUID_SUFFIX = bytes.fromhex("000000001000800000aa00389b71")


def parse_wav(path: str) -> WavData:
    """Parse a WAV file into per-channel float samples.

    Supports PCM integer 8/16/24/32-bit and IEEE float 32-bit (64-bit too),
    any channel count, fmt/data chunks in any order, extra chunks skipped,
    and WAVE_FORMAT_EXTENSIBLE with a PCM/float subformat.
    Raises WavError with a clear message for anything else.
    """
    with open(path, "rb") as fh:
        raw = fh.read()
    return parse_wav_bytes(raw, path)


def parse_wav_bytes(raw: bytes, name: str = "<bytes>") -> WavData:
    if len(raw) < 12 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise WavError(f"{name}: not a RIFF/WAVE file")

    fmt = None
    data = None
    offset = 12
    while offset + 8 <= len(raw):
        chunk_id = raw[offset:offset + 4]
        (chunk_size,) = struct.unpack_from("<I", raw, offset + 4)
        start = offset + 8
        end = start + chunk_size
        if end > len(raw):
            raise WavError(
                f"{name}: corrupt file, chunk {chunk_id!r} extends past "
                f"end of file")
        if chunk_id == b"fmt ":
            fmt = raw[start:end]
        elif chunk_id == b"data" and data is None:
            data = raw[start:end]
        # Chunks are word-aligned: odd sizes carry one pad byte.
        offset = end + (chunk_size & 1)

    if fmt is None:
        raise WavError(f"{name}: missing fmt chunk")
    if data is None:
        raise WavError(f"{name}: missing data chunk")
    if len(fmt) < 16:
        raise WavError(f"{name}: fmt chunk too short ({len(fmt)} bytes)")

    (audio_format, channels, sample_rate, _byte_rate,
     block_align, bits_per_sample) = struct.unpack_from("<HHIIHH", fmt, 0)

    valid_bits = bits_per_sample
    if audio_format == 0xFFFE:  # WAVE_FORMAT_EXTENSIBLE
        if len(fmt) < 40:
            raise WavError(f"{name}: WAVE_FORMAT_EXTENSIBLE fmt too short")
        (valid_bits,) = struct.unpack_from("<H", fmt, 18)
        subformat = fmt[24:40]
        if subformat[2:] != _EXTENSIBLE_GUID_SUFFIX:
            raise WavError(f"{name}: unsupported extensible subformat GUID")
        (audio_format,) = struct.unpack_from("<H", subformat, 0)
        if valid_bits == 0:
            valid_bits = bits_per_sample

    if channels < 1:
        raise WavError(f"{name}: invalid channel count {channels}")
    if sample_rate <= 0:
        raise WavError(f"{name}: invalid sample rate {sample_rate}")
    if block_align < 1:
        raise WavError(f"{name}: invalid block align {block_align}")

    bytes_per_sample = (bits_per_sample + 7) // 8
    frame_bytes = bytes_per_sample * channels
    if frame_bytes == 0 or block_align < frame_bytes:
        # Some encoders write a bogus block_align; trust the sample format.
        block_align = frame_bytes
    frames = len(data) // block_align
    # Ignore a trailing incomplete frame rather than failing the file.
    data = data[:frames * block_align]
    if block_align != frame_bytes:
        # Rare: padded frames. Strip padding frame by frame.
        stripped = bytearray()
        for i in range(frames):
            base = i * block_align
            stripped += data[base:base + frame_bytes]
        data = bytes(stripped)

    interleaved = _decode_samples(data, audio_format, bits_per_sample, name)

    if channels == 1:
        channel_data = [array("f", interleaved)]
        format_name = _format_name(audio_format, bits_per_sample)
    else:
        channel_data = [array("f", interleaved[ch::channels])
                        for ch in range(channels)]
        format_name = _format_name(audio_format, bits_per_sample)

    return WavData(
        sample_rate=sample_rate,
        channels=channels,
        bit_depth=valid_bits,
        format_name=format_name,
        frames=frames,
        channel_data=channel_data,
    )


def _format_name(audio_format: int, bits: int) -> str:
    if audio_format == 1:
        return f"PCM {bits}-bit"
    if audio_format == 3:
        return f"float {bits}-bit"
    return f"format {audio_format} {bits}-bit"


def _decode_samples(data: bytes, audio_format: int, bits: int,
                    name: str) -> list:
    """Decode interleaved sample bytes to a list of floats near [-1, 1]."""
    little = sys.byteorder == "little"

    if audio_format == 1:  # PCM integer
        if bits == 8:  # unsigned
            return [(b - 128) / 128.0 for b in data]
        if bits == 16:
            vals = array("h")
            vals.frombytes(data[:len(data) - (len(data) % 2)])
            if not little:
                vals.byteswap()
            return [v / 32768.0 for v in vals]
        if bits == 24:
            # Widen each 3-byte sample to a 4-byte int (sign-extended via
            # arithmetic shift) using C-speed slice assignments.
            n = len(data) // 3
            buf = bytearray(4 * n)
            buf[1::4] = data[0:3 * n:3]
            buf[2::4] = data[1:3 * n:3]
            buf[3::4] = data[2:3 * n:3]
            vals = array("i")
            vals.frombytes(bytes(buf))
            if not little:
                vals.byteswap()
            return [(v >> 8) / 8388608.0 for v in vals]
        if bits == 32:
            vals = array("i")
            vals.frombytes(data[:len(data) - (len(data) % 4)])
            if not little:
                vals.byteswap()
            return [v / 2147483648.0 for v in vals]
        raise WavError(f"{name}: unsupported PCM bit depth {bits}")

    if audio_format == 3:  # IEEE float
        if bits == 32:
            vals = array("f")
            vals.frombytes(data[:len(data) - (len(data) % 4)])
            if not little:
                vals.byteswap()
            return list(vals)
        if bits == 64:
            vals = array("d")
            vals.frombytes(data[:len(data) - (len(data) % 8)])
            if not little:
                vals.byteswap()
            return list(vals)
        raise WavError(f"{name}: unsupported float bit depth {bits}")

    raise WavError(
        f"{name}: unsupported WAV audio format {audio_format} "
        f"(only PCM integer and IEEE float are supported)")


# ---------------------------------------------------------------------------
# Basic level statistics
# ---------------------------------------------------------------------------

def _dbfs(amplitude: float):
    """Amplitude to dBFS; None for silence (i.e. -inf)."""
    if amplitude <= 0.0:
        return None
    return 20.0 * math.log10(amplitude)


def basic_stats(wav: WavData) -> dict:
    total_samples = wav.frames * wav.channels
    if total_samples == 0:
        return {
            "sample_peak_dbfs": None, "rms_dbfs": None,
            "crest_factor_db": None, "dc_offset": 0.0,
            "clipped_samples": 0, "silence_ratio": 1.0,
        }

    peak = 0.0
    sum_all = 0.0
    sumsq_all = 0.0
    clipped = 0
    for ch in wav.channel_data:
        if len(ch):
            peak = max(peak, max(ch), -min(ch))
            sum_all += sum(ch)
            sumsq_all += sum(map(mul, ch, ch))
            clipped += sum(1 for v in ch if abs(v) >= CLIP_THRESHOLD)

    rms = math.sqrt(sumsq_all / total_samples)
    peak_db = _dbfs(peak)
    rms_db = _dbfs(rms)
    crest = (peak_db - rms_db) if (peak_db is not None
                                    and rms_db is not None) else None

    if wav.channels == 1:
        silent = sum(1 for v in wav.channel_data[0]
                     if abs(v) < SILENCE_THRESHOLD)
    else:
        thr = SILENCE_THRESHOLD
        silent = sum(
            1 for frame in zip(*wav.channel_data)
            if all(abs(v) < thr for v in frame))

    return {
        "sample_peak_dbfs": peak_db,
        "rms_dbfs": rms_db,
        "crest_factor_db": crest,
        "dc_offset": sum_all / total_samples,
        "clipped_samples": clipped,
        "silence_ratio": silent / wav.frames if wav.frames else 1.0,
        "_peak_linear": peak,
    }


def mono_mix(wav: WavData) -> list:
    """Sum of channels (scale is irrelevant for BPM/key analysis)."""
    if wav.channels == 1:
        return list(wav.channel_data[0])
    return [sum(frame) for frame in zip(*wav.channel_data)]


# ---------------------------------------------------------------------------
# Integrated loudness (BS.1770-style estimate)
# ---------------------------------------------------------------------------

def k_weighting_coefficients(sample_rate: int):
    """Two biquad stages (high shelf + high pass) via RBJ formulas.

    Stage parameters are the BS.1770 K-weighting values; coefficients are
    computed per sample rate. This is an estimate, not a certified meter.
    """
    # Stage 1: high shelf.
    f0, gain_db, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    big_a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f0 / sample_rate
    cos_w, sin_w = math.cos(w0), math.sin(w0)
    alpha = sin_w / (2.0 * q)
    sqrt_a = math.sqrt(big_a)
    b0 = big_a * ((big_a + 1) + (big_a - 1) * cos_w + 2 * sqrt_a * alpha)
    b1 = -2 * big_a * ((big_a - 1) + (big_a + 1) * cos_w)
    b2 = big_a * ((big_a + 1) + (big_a - 1) * cos_w - 2 * sqrt_a * alpha)
    a0 = (big_a + 1) - (big_a - 1) * cos_w + 2 * sqrt_a * alpha
    a1 = 2 * ((big_a - 1) - (big_a + 1) * cos_w)
    a2 = (big_a + 1) - (big_a - 1) * cos_w - 2 * sqrt_a * alpha
    shelf = (b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)

    # Stage 2: high pass.
    f0, q = 38.13547087602444, 0.5003270373238773
    w0 = 2.0 * math.pi * f0 / sample_rate
    cos_w, sin_w = math.cos(w0), math.sin(w0)
    alpha = sin_w / (2.0 * q)
    b0 = (1 + cos_w) / 2
    b1 = -(1 + cos_w)
    b2 = (1 + cos_w) / 2
    a0 = 1 + alpha
    a1 = -2 * cos_w
    a2 = 1 - alpha
    highpass = (b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)

    return shelf, highpass


def _k_filter(samples, coeffs) -> list:
    (b0, b1, b2, a1, a2), (c0, c1, c2, d1, d2) = coeffs
    x1 = x2 = y1 = y2 = 0.0
    u1 = u2 = v1 = v2 = 0.0
    out = []
    append = out.append
    for v in samples:
        y = b0 * v + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2 = x1
        x1 = v
        y2 = y1
        y1 = y
        z = c0 * y + c1 * u1 + c2 * u2 - d1 * v1 - d2 * v2
        u2 = u1
        u1 = y
        v2 = v1
        v1 = z
        append(z)
    return out


def integrated_loudness_lufs(wav: WavData):
    """BS.1770-style gated integrated loudness estimate, or None.

    400 ms blocks, 75% overlap (100 ms hop), absolute gate -70 LUFS,
    relative gate -10 LU, -0.691 offset. Channel weights are 1.0 each
    (surround weighting is not modelled). Files shorter than 400 ms are
    measured as a single block.
    """
    if wav.frames == 0:
        return None
    coeffs = k_weighting_coefficients(wav.sample_rate)

    # Prefix sums of squared K-weighted samples per channel, so each
    # block's mean square is a subtraction.
    prefixes = []
    for ch in wav.channel_data:
        filtered = _k_filter(ch, coeffs)
        prefix = [0.0]
        prefix.extend(accumulate(map(mul, filtered, filtered)))
        prefixes.append(prefix)

    block = int(round(0.400 * wav.sample_rate))
    hop = int(round(0.100 * wav.sample_rate))
    if wav.frames <= block or hop < 1:
        starts = [0]
        block = wav.frames
    else:
        starts = range(0, wav.frames - block + 1, hop)

    block_powers = []  # summed channel mean squares per block
    for s in starts:
        e = s + block
        power = 0.0
        for prefix in prefixes:
            power += (prefix[e] - prefix[s]) / block
        block_powers.append(power)

    def loudness(powers):
        mean_power = sum(powers) / len(powers)
        if mean_power <= 0:
            return None
        return -0.691 + 10.0 * math.log10(mean_power)

    # Absolute gate.
    gated = [p for p in block_powers
             if p > 0 and -0.691 + 10.0 * math.log10(p) > -70.0]
    if not gated:
        return None
    # Relative gate: -10 LU below the absolute-gated loudness.
    rel_threshold = loudness(gated) - 10.0
    gated = [p for p in gated
             if -0.691 + 10.0 * math.log10(p) > rel_threshold]
    if not gated:
        return None
    return loudness(gated)


# ---------------------------------------------------------------------------
# True peak estimate (4x oversampling, Catmull-Rom cubic interpolation)
# ---------------------------------------------------------------------------

# Catmull-Rom basis weights at t = 0.25, 0.5, 0.75 for (p0, p1, p2, p3).
_CUBIC_WEIGHTS = (
    (-0.0703125, 0.8671875, 0.2265625, -0.0234375),
    (-0.0625, 0.5625, 0.5625, -0.0625),
    (-0.0234375, 0.2265625, 0.8671875, -0.0703125),
)


def true_peak_dbtp(wav: WavData):
    """Estimated true peak in dBTP via 4x cubic interpolation, or None."""
    peak = 0.0
    (w00, w01, w02, w03), (w10, w11, w12, w13), (w20, w21, w22, w23) = \
        _CUBIC_WEIGHTS
    for ch in wav.channel_data:
        if not len(ch):
            continue
        ch_peak = max(max(ch), -min(ch))
        peak = max(peak, ch_peak)
        if len(ch) < 4 or ch_peak == 0.0:
            continue
        # Interpolated values are bounded by 1.25x the largest of the four
        # surrounding samples, so intervals whose samples all sit below
        # 0.79x the channel peak cannot beat the sample peak; skip them.
        threshold = 0.79 * ch_peak
        samples = list(ch)
        for p0, p1, p2, p3 in zip(samples, samples[1:], samples[2:],
                                  samples[3:]):
            if (abs(p0) <= threshold and abs(p1) <= threshold
                    and abs(p2) <= threshold and abs(p3) <= threshold):
                continue
            v = w00 * p0 + w01 * p1 + w02 * p2 + w03 * p3
            if abs(v) > peak:
                peak = abs(v)
            v = w10 * p0 + w11 * p1 + w12 * p2 + w13 * p3
            if abs(v) > peak:
                peak = abs(v)
            v = w20 * p0 + w21 * p1 + w22 * p2 + w23 * p3
            if abs(v) > peak:
                peak = abs(v)
    return _dbfs(peak)


# ---------------------------------------------------------------------------
# Tempo (BPM) from onset-envelope autocorrelation
# ---------------------------------------------------------------------------

def onset_envelope(mono: list, sample_rate: int):
    """Frame-RMS increases of the first-differenced mono signal.

    Hop is ~512 samples at 44.1 kHz, scaled by sample rate. Differencing
    is a crude high-frequency emphasis: it suppresses the slow frame-RMS
    fluctuation of sustained low-frequency tones (which otherwise creates
    a spurious periodicity) while keeping percussive transients.
    Returns (onset, frame_rms_of_differenced_signal, hop).
    """
    hop = max(64, int(round(512 * sample_rate / 44100.0)))
    n_frames = len(mono) // hop
    if n_frames < 2:
        return [], [], hop
    diff = [0.0] + [b - a for a, b in zip(mono, mono[1:])]
    prefix = [0.0]
    prefix.extend(accumulate(map(mul, diff, diff)))
    frame_rms = [
        math.sqrt(max(0.0, prefix[(i + 1) * hop] - prefix[i * hop]) / hop)
        for i in range(n_frames)
    ]
    onset = [0.0] + [max(0.0, frame_rms[i] - frame_rms[i - 1])
                     for i in range(1, n_frames)]
    return onset, frame_rms, hop


def estimate_bpm(mono: list, sample_rate: int):
    """Return (bpm_or_None, confidence, onset, frame_rms, hop)."""
    onset, frame_rms, hop = onset_envelope(mono, sample_rate)
    if len(onset) < 8 or max(onset, default=0.0) <= 1e-6:
        return None, 0.0, onset, frame_rms, hop

    mean = sum(onset) / len(onset)
    centered = [v - mean for v in onset]
    denom = sum(map(mul, centered, centered))
    if denom <= 0:
        return None, 0.0, onset, frame_rms, hop

    # Lag range for 40-240 BPM.
    lag_min = max(1, math.ceil(60.0 * sample_rate / (240.0 * hop)))
    lag_max = min(math.floor(60.0 * sample_rate / (40.0 * hop)),
                  len(onset) // 2)
    if lag_max < lag_min:
        return None, 0.0, onset, frame_rms, hop

    scores = {}
    corrs = {}
    for lag in range(lag_min, lag_max + 1):
        r = sum(map(mul, centered[:-lag], centered[lag:])) / denom
        corrs[lag] = r
        bpm = 60.0 * sample_rate / (lag * hop)
        # Octave preference: gentle log-domain prior centred near 115 BPM,
        # so a doubled/halved period must win on evidence, not ties.
        prior = math.exp(-0.5 * (math.log2(bpm / 115.0)) ** 2)
        scores[lag] = r * prior if r > 0 else r

    best_lag = max(scores, key=scores.get)
    best_r = corrs[best_lag]
    if best_r < 0.05:
        return None, max(0.0, best_r), onset, frame_rms, hop

    # Parabolic interpolation for a fractional lag.
    frac = float(best_lag)
    if best_lag - 1 in scores and best_lag + 1 in scores:
        y0, y1, y2 = scores[best_lag - 1], scores[best_lag], \
            scores[best_lag + 1]
        curvature = y0 - 2 * y1 + y2
        if curvature != 0:
            offset = 0.5 * (y0 - y2) / curvature
            if -0.5 <= offset <= 0.5:
                frac = best_lag + offset

    bpm = 60.0 * sample_rate / (frac * hop)
    confidence = min(1.0, max(0.0, best_r))
    return bpm, confidence, onset, frame_rms, hop


def onset_density(onset: list, frame_rms: list, hop: int,
                  sample_rate: int) -> float:
    """Detected onsets per second (peaks well above the envelope noise)."""
    if len(onset) < 3 or not frame_rms:
        return 0.0
    mean = sum(onset) / len(onset)
    var = sum((v - mean) ** 2 for v in onset) / len(onset)
    threshold = mean + 1.5 * math.sqrt(var)
    # Ignore micro-fluctuations of sustained tones / steady noise: a real
    # onset must jump by a substantial fraction of the average frame RMS.
    threshold = max(threshold, 0.5 * (sum(frame_rms) / len(frame_rms)))
    count = sum(
        1 for i in range(1, len(onset) - 1)
        if onset[i] > threshold and onset[i] >= onset[i - 1]
        and onset[i] >= onset[i + 1])
    duration = len(onset) * hop / sample_rate
    return count / duration if duration > 0 else 0.0


# ---------------------------------------------------------------------------
# FFT, chromagram, key detection, spectrum cutoff
# ---------------------------------------------------------------------------

class _FftPlan:
    """Iterative radix-2 FFT with precomputed bit-reversal and twiddles."""

    def __init__(self, size: int):
        self.size = size
        bits = size.bit_length() - 1
        self.rev = []
        for i in range(size):
            r = 0
            x = i
            for _ in range(bits):
                r = (r << 1) | (x & 1)
                x >>= 1
            self.rev.append(r)
        self.stages = []  # (half_length, [twiddle per k])
        length = 2
        while length <= size:
            half = length // 2
            twiddles = [
                complex(math.cos(-2 * math.pi * k / length),
                        math.sin(-2 * math.pi * k / length))
                for k in range(half)
            ]
            self.stages.append((length, half, twiddles))
            length *= 2
        self.window = [
            0.5 - 0.5 * math.cos(2 * math.pi * i / (size - 1))
            for i in range(size)
        ]

    def magnitudes(self, samples) -> list:
        """Hann-windowed FFT magnitudes, bins 0..size/2."""
        size = self.size
        data = [0j] * size
        window = self.window
        n = min(len(samples), size)
        for i in range(n):
            data[self.rev[i]] = samples[i] * window[i]
        for length, half, twiddles in self.stages:
            for base in range(0, size, length):
                for k in range(half):
                    i = base + k
                    j = i + half
                    u = data[i]
                    v = data[j] * twiddles[k]
                    data[i] = u + v
                    data[j] = u - v
        return [abs(data[i]) for i in range(size // 2 + 1)]


def spectrum_analysis(mono: list, sample_rate: int):
    """Return (chroma[12], cutoff_hz_or_None).

    Uses at most MAX_SPECTRUM_FRAMES evenly spaced 4096-point Hann frames
    across the whole track (documented sampling, for pure-Python speed).
    Chroma accumulates bin power for 50 Hz-5 kHz mapped to pitch classes.
    Cutoff is the upper edge of the highest 500 Hz band whose RMS
    magnitude is within CUTOFF_THRESHOLD_DB of the strongest band.
    """
    if not mono or max(mono, default=0.0) == 0.0 and \
            min(mono, default=0.0) == 0.0:
        return [0.0] * 12, None

    plan = _FftPlan(FFT_SIZE)
    if len(mono) <= FFT_SIZE:
        starts = [0]
    else:
        count = min(MAX_SPECTRUM_FRAMES, max(1, len(mono) // FFT_SIZE))
        last = len(mono) - FFT_SIZE
        if count == 1:
            starts = [0]
        else:
            starts = [round(i * last / (count - 1)) for i in range(count)]

    n_bins = FFT_SIZE // 2 + 1
    avg_mag = [0.0] * n_bins
    chroma = [0.0] * 12
    bin_hz = sample_rate / FFT_SIZE

    # Precompute pitch class per bin (-1 = ignore for chroma).
    bin_pc = []
    for b in range(n_bins):
        freq = b * bin_hz
        if 50.0 <= freq <= 5000.0:
            midi = 69.0 + 12.0 * math.log2(freq / 440.0)
            bin_pc.append(int(round(midi)) % 12)
        else:
            bin_pc.append(-1)

    for start in starts:
        mags = plan.magnitudes(mono[start:start + FFT_SIZE])
        avg_mag = [a + m for a, m in zip(avg_mag, mags)]
        for b, mag in enumerate(mags):
            pc = bin_pc[b]
            if pc >= 0 and mag > 0.0:
                chroma[pc] += mag * mag
    avg_mag = [a / len(starts) for a in avg_mag]

    # Spectrum cutoff from band RMS magnitudes.
    nyquist = sample_rate / 2.0
    n_bands = max(1, math.ceil(nyquist / CUTOFF_BAND_HZ))
    band_power = [0.0] * n_bands
    band_count = [0] * n_bands
    for b, mag in enumerate(avg_mag):
        band = min(n_bands - 1, int(b * bin_hz // CUTOFF_BAND_HZ))
        band_power[band] += mag * mag
        band_count[band] += 1
    band_rms = [
        math.sqrt(band_power[i] / band_count[i]) if band_count[i] else 0.0
        for i in range(n_bands)
    ]
    peak_band = max(band_rms, default=0.0)
    if peak_band <= 0.0:
        return chroma, None
    threshold = peak_band * 10.0 ** (CUTOFF_THRESHOLD_DB / 20.0)
    cutoff = None
    for i in range(n_bands - 1, -1, -1):
        if band_rms[i] > threshold:
            cutoff = min(nyquist, (i + 1) * CUTOFF_BAND_HZ)
            break
    return chroma, cutoff


def camelot_code(tonic_pc: int, mode: str) -> str:
    """Camelot wheel code, e.g. A minor -> '8A', C major -> '8B'."""
    if mode == "major":
        number = ((tonic_pc * 7 + 7) % 12) + 1
        return f"{number}B"
    number = ((tonic_pc * 7 + 4) % 12) + 1
    return f"{number}A"


def _pearson(xs, ys) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs)
                    * sum((y - my) ** 2 for y in ys))
    return num / den if den > 0 else 0.0


def detect_key(chroma: list):
    """Return (key_name, key_short, camelot, margin) or Nones if silent."""
    total = sum(chroma)
    if total <= 0:
        return None, None, None, 0.0
    norm = [c / total for c in chroma]

    scored = []
    for tonic in range(12):
        major = [MAJOR_PROFILE[(pc - tonic) % 12] for pc in range(12)]
        minor = [MINOR_PROFILE[(pc - tonic) % 12] for pc in range(12)]
        scored.append((_pearson(norm, major), tonic, "major"))
        scored.append((_pearson(norm, minor), tonic, "minor"))
    scored.sort(reverse=True)
    best_score, tonic, mode = scored[0]
    margin = best_score - scored[1][0]
    name = NOTE_NAMES[tonic]
    key_name = f"{name} {mode}"
    key_short = name if mode == "major" else f"{name}m"
    return key_name, key_short, camelot_code(tonic, mode), margin


# ---------------------------------------------------------------------------
# Energy score
# ---------------------------------------------------------------------------

def energy_score(lufs, onsets_per_second: float) -> int:
    """Energy 1-10: loudness contributes up to 7, onset density up to 3.

    loudness part = 7 * clamp((LUFS + 30) / 24, 0, 1)   (-30..-6 LUFS)
    onset part    = 3 * clamp(onsets_per_second / 4, 0, 1)
    Total is clamped to 1..10 and rounded to an integer.
    """
    if lufs is None:
        return 1
    loud_part = 7.0 * min(1.0, max(0.0, (lufs + 30.0) / 24.0))
    onset_part = 3.0 * min(1.0, max(0.0, onsets_per_second / 4.0))
    return int(round(min(10.0, max(1.0, loud_part + onset_part))))


# ---------------------------------------------------------------------------
# Whole-track analysis
# ---------------------------------------------------------------------------

def _round(value, digits):
    return None if value is None else round(value, digits)


def analyze_wav(wav: WavData, name: str) -> dict:
    stats = basic_stats(wav)
    peak_linear = stats.pop("_peak_linear", 0.0)
    mono = mono_mix(wav)

    lufs = integrated_loudness_lufs(wav)
    true_peak = true_peak_dbtp(wav)
    bpm, bpm_conf, onset, frame_rms, hop = estimate_bpm(
        mono, wav.sample_rate)
    density = onset_density(onset, frame_rms, hop, wav.sample_rate)

    if peak_linear > 0:
        chroma, cutoff = spectrum_analysis(mono, wav.sample_rate)
        key, key_short, camelot, key_margin = detect_key(chroma)
    else:
        cutoff = None
        key = key_short = camelot = None
        key_margin = 0.0

    possible_lossy = bool(
        cutoff is not None and cutoff < 16000.0
        and wav.sample_rate >= 44100)

    notes = []
    if peak_linear == 0.0:
        notes.append("silent file: loudness/BPM/key not measurable")
    elif bpm is None:
        notes.append("no reliable tempo found")
    if possible_lossy:
        notes.append("spectrum cutoff below 16 kHz: possible lossy source "
                     "(heuristic)")

    return {
        "file": name,
        "duration_s": round(wav.duration_s, 3),
        "sample_rate": wav.sample_rate,
        "channels": wav.channels,
        "bit_depth": wav.bit_depth,
        "format": wav.format_name,
        "sample_peak_dbfs": _round(stats["sample_peak_dbfs"], 2),
        "rms_dbfs": _round(stats["rms_dbfs"], 2),
        "crest_factor_db": _round(stats["crest_factor_db"], 2),
        "dc_offset": round(stats["dc_offset"], 6),
        "clipped_samples": stats["clipped_samples"],
        "silence_ratio": round(stats["silence_ratio"], 4),
        "integrated_loudness_lufs": _round(lufs, 2),
        "true_peak_dbtp": _round(true_peak, 2),
        "bpm": _round(bpm, 1),
        "bpm_confidence": round(bpm_conf, 3),
        "key": key,
        "key_short": key_short,
        "camelot": camelot,
        "key_confidence": round(key_margin, 3),
        "energy": energy_score(lufs, density),
        "onsets_per_second": round(density, 2),
        "spectrum_cutoff_hz": _round(cutoff, 0),
        "possible_lossy_source": possible_lossy,
        "notes": notes,
    }


def analyze_file(path: str) -> dict:
    return analyze_wav(parse_wav(path), path)


def collect_inputs(paths) -> list:
    """Expand folders to their *.wav files (non-recursive, sorted)."""
    files = []
    for path in paths:
        if os.path.isdir(path):
            names = sorted(
                n for n in os.listdir(path)
                if n.lower().endswith(".wav")
                and os.path.isfile(os.path.join(path, n)))
            if names:
                files.extend(os.path.join(path, n) for n in names)
            else:
                files.append(path)  # reported as an error entry below
        else:
            files.append(path)
    return files


def analyze_paths(paths) -> list:
    """Analyze each input; one bad file never kills the batch."""
    results = []
    for path in collect_inputs(paths):
        try:
            if os.path.isdir(path):
                raise WavError(f"{path}: folder contains no .wav files")
            results.append(analyze_file(path))
        except (WavError, OSError) as exc:
            results.append({"file": path, "error": str(exc)})
    return results


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

CSV_FIELDS = [
    "file", "duration_s", "sample_rate", "channels", "bit_depth",
    "format", "sample_peak_dbfs", "rms_dbfs", "crest_factor_db",
    "dc_offset", "clipped_samples", "silence_ratio",
    "integrated_loudness_lufs", "true_peak_dbtp", "bpm",
    "bpm_confidence", "key", "key_short", "camelot", "key_confidence",
    "energy", "onsets_per_second", "spectrum_cutoff_hz",
    "possible_lossy_source", "error",
]


def format_csv(results) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS,
                            extrasaction="ignore")
    writer.writeheader()
    for result in results:
        row = {k: ("" if result.get(k) is None else result.get(k, ""))
               for k in CSV_FIELDS}
        writer.writerow(row)
    return buf.getvalue()


def _fmt(value, suffix=""):
    return "-inf" if value is None else f"{value}{suffix}"


def format_text(results) -> str:
    lines = []
    for r in results:
        lines.append(r["file"])
        if "error" in r:
            lines.append(f"  error: {r['error']}")
            continue
        lines.append(
            f"  duration {r['duration_s']} s | {r['sample_rate']} Hz | "
            f"{r['channels']} ch | {r['format']}")
        lines.append(
            f"  peak {_fmt(r['sample_peak_dbfs'], ' dBFS')} | "
            f"RMS {_fmt(r['rms_dbfs'], ' dBFS')} | "
            f"crest {_fmt(r['crest_factor_db'], ' dB')} | "
            f"true peak (est.) {_fmt(r['true_peak_dbtp'], ' dBTP')}")
        lines.append(
            f"  loudness (est.) "
            f"{_fmt(r['integrated_loudness_lufs'], ' LUFS')} | "
            f"energy {r['energy']}/10 | "
            f"DC offset {r['dc_offset']} | "
            f"clipped {r['clipped_samples']} | "
            f"silence {r['silence_ratio']:.1%}")
        bpm_text = ("n/a" if r["bpm"] is None else
                    f"{r['bpm']} BPM (confidence {r['bpm_confidence']})")
        key_text = ("n/a" if r["key"] is None else
                    f"{r['key']} / {r['camelot']} "
                    f"(margin {r['key_confidence']})")
        lines.append(f"  tempo {bpm_text} | key {key_text}")
        cutoff_text = ("n/a" if r["spectrum_cutoff_hz"] is None else
                       f"{r['spectrum_cutoff_hz']:.0f} Hz")
        lossy = (" | possible lossy source (heuristic)"
                 if r["possible_lossy_source"] else "")
        lines.append(f"  spectrum cutoff (heuristic) {cutoff_text}{lossy}")
        for note in r["notes"]:
            lines.append(f"  note: {note}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="track-meter",
        description="Offline WAV track analysis: loudness, true peak, "
                    "BPM, key/Camelot, energy, spectrum cutoff. "
                    "WAV only (PCM 8/16/24/32-bit, float 32-bit). "
                    "Folders are scanned non-recursively for *.wav.")
    parser.add_argument("inputs", nargs="+",
                        help="WAV file(s) and/or folder(s)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--json", action="store_true",
                       help="output a JSON array")
    group.add_argument("--csv", action="store_true",
                       help="output CSV rows")
    parser.add_argument("--version", action="version",
                        version=f"track-meter {__version__}")
    args = parser.parse_args(argv)

    results = analyze_paths(args.inputs)
    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    elif args.csv:
        sys.stdout.write(format_csv(results))
    else:
        print(format_text(results))

    # Success if at least one file analyzed cleanly.
    return 0 if any("error" not in r for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
