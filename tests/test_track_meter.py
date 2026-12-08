"""Offline tests for track_meter. All WAVs are synthesized in temp dirs."""

import contextlib
import io
import json
import math
import os
import random
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import track_meter as tm

SR = 44100


def write_wav(path, channel_samples, sample_rate=SR, bits=16, fmt=1,
              extensible=False):
    """Minimal WAV writer: channel_samples is a list of per-channel lists."""
    channels = len(channel_samples)
    frames = len(channel_samples[0])
    interleaved = [channel_samples[ch][i]
                   for i in range(frames) for ch in range(channels)]

    if fmt == 3:  # float32
        data = struct.pack(f"<{len(interleaved)}f", *interleaved)
        bits = 32
    elif bits == 8:
        data = bytes(max(0, min(255, round(v * 128) + 128))
                     for v in interleaved)
    elif bits == 16:
        data = struct.pack(
            f"<{len(interleaved)}h",
            *[max(-32768, min(32767, round(v * 32768)))
              for v in interleaved])
    elif bits == 24:
        out = bytearray()
        for v in interleaved:
            n = max(-8388608, min(8388607, round(v * 8388608)))
            out += struct.pack("<i", n)[:3]
        data = bytes(out)
    elif bits == 32:
        data = struct.pack(
            f"<{len(interleaved)}i",
            *[max(-2147483648, min(2147483647, round(v * 2147483648)))
              for v in interleaved])
    else:
        raise ValueError(bits)

    bytes_per_sample = (bits + 7) // 8
    block_align = channels * bytes_per_sample
    if extensible:
        guid = struct.pack("<H", fmt) + bytes.fromhex(
            "000000001000800000aa00389b71")
        fmt_chunk = struct.pack(
            "<HHIIHHH", 0xFFFE, channels, sample_rate,
            sample_rate * block_align, block_align, bits, 22)
        fmt_chunk += struct.pack("<HI", bits, 0x3) + guid
    else:
        fmt_chunk = struct.pack(
            "<HHIIHH", fmt, channels, sample_rate,
            sample_rate * block_align, block_align, bits)

    def chunk(cid, payload):
        pad = b"\x00" if len(payload) % 2 else b""
        return cid + struct.pack("<I", len(payload)) + payload + pad

    body = b"WAVE" + chunk(b"fmt ", fmt_chunk) + chunk(b"data", data)
    with open(path, "wb") as fh:
        fh.write(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


def sine(freq, seconds, amplitude=0.5, sample_rate=SR, phase=0.0):
    n = int(seconds * sample_rate)
    return [amplitude * math.sin(2 * math.pi * freq * i / sample_rate
                                 + phase) for i in range(n)]


def chord(tones, seconds, sample_rate=SR):
    """tones: list of (freq, amplitude)."""
    n = int(seconds * sample_rate)
    return [sum(amp * math.sin(2 * math.pi * freq * i / sample_rate)
                for freq, amp in tones) for i in range(n)]


def click_track(bpm, seconds=4.0, sample_rate=SR):
    n = int(seconds * sample_rate)
    out = [0.0] * n
    period = 60.0 / bpm
    burst = int(0.005 * sample_rate)
    t = 0.0
    while t < seconds:
        start = int(t * sample_rate)
        for i in range(burst):
            if start + i < n:
                env = math.exp(-i / (0.0015 * sample_rate))
                out[start + i] += 0.9 * env * math.sin(
                    2 * math.pi * 2000 * i / sample_rate)
        t += period
    return out


class TrackMeterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    # -- parser ---------------------------------------------------------
    def test_parse_16bit_stereo(self):
        left = sine(440, 0.5, 0.5)
        right = sine(440, 0.5, 0.25)
        p = write_wav(self.path("stereo.wav"), [left, right], bits=16)
        wav = tm.parse_wav(p)
        self.assertEqual(wav.channels, 2)
        self.assertEqual(wav.sample_rate, SR)
        self.assertEqual(wav.bit_depth, 16)
        self.assertEqual(wav.frames, len(left))
        self.assertAlmostEqual(max(wav.channel_data[0]), 0.5, delta=0.001)
        self.assertAlmostEqual(max(wav.channel_data[1]), 0.25, delta=0.001)

    def test_parse_24bit(self):
        sig = [0.0, 0.5, -0.5, 0.999999, -1.0, 0.25] * 100
        p = write_wav(self.path("24.wav"), [sig], bits=24)
        wav = tm.parse_wav(p)
        self.assertEqual(wav.bit_depth, 24)
        self.assertAlmostEqual(wav.channel_data[0][1], 0.5, delta=1e-6)
        self.assertAlmostEqual(wav.channel_data[0][2], -0.5, delta=1e-6)
        self.assertAlmostEqual(wav.channel_data[0][4], -1.0, delta=1e-6)

    def test_parse_float32(self):
        sig = sine(440, 0.25, 0.75)
        p = write_wav(self.path("float.wav"), [sig, sig], fmt=3)
        wav = tm.parse_wav(p)
        self.assertEqual(wav.format_name, "float 32-bit")
        self.assertAlmostEqual(max(wav.channel_data[0]), 0.75, delta=0.001)

    def test_parse_extensible(self):
        sig = sine(440, 0.25, 0.5)
        p = write_wav(self.path("ext.wav"), [sig, sig], bits=16,
                      extensible=True)
        wav = tm.parse_wav(p)
        self.assertEqual(wav.channels, 2)
        self.assertAlmostEqual(max(wav.channel_data[0]), 0.5, delta=0.001)

    def test_corrupt_file_raises(self):
        p = self.path("junk.wav")
        with open(p, "wb") as fh:
            fh.write(b"this is not a wav file at all........")
        with self.assertRaises(tm.WavError):
            tm.parse_wav(p)

    # -- levels ---------------------------------------------------------
    def test_peak_rms_crest_of_sine(self):
        p = write_wav(self.path("sine.wav"), [sine(1000, 1.0, 0.5)])
        r = tm.analyze_file(p)
        self.assertAlmostEqual(r["sample_peak_dbfs"], -6.02, delta=0.05)
        self.assertAlmostEqual(r["rms_dbfs"], -9.03, delta=0.05)
        self.assertAlmostEqual(r["crest_factor_db"], 3.01, delta=0.05)
        self.assertEqual(r["clipped_samples"], 0)

    def test_dc_clip_silence(self):
        sig = [1.0] * 100 + [0.0] * 900  # DC + clipping + mostly silence
        p = write_wav(self.path("dc.wav"), [sig], fmt=3)
        r = tm.analyze_file(p)
        self.assertAlmostEqual(r["dc_offset"], 0.1, delta=1e-6)
        self.assertEqual(r["clipped_samples"], 100)
        self.assertAlmostEqual(r["silence_ratio"], 0.9, delta=1e-6)

    # -- loudness -------------------------------------------------------
    def test_lufs_amplitude_doubling(self):
        quiet = write_wav(self.path("q.wav"), [sine(1000, 2.0, 0.25)] * 2)
        loud = write_wav(self.path("l.wav"), [sine(1000, 2.0, 0.5)] * 2)
        lufs_q = tm.integrated_loudness_lufs(tm.parse_wav(quiet))
        lufs_l = tm.integrated_loudness_lufs(tm.parse_wav(loud))
        self.assertAlmostEqual(lufs_l - lufs_q, 6.02, delta=0.3)

    def test_lufs_stereo_vs_mono(self):
        sig = sine(1000, 2.0, 0.4)
        mono = write_wav(self.path("mono.wav"), [sig])
        stereo = write_wav(self.path("stereo2.wav"), [sig, sig])
        lufs_m = tm.integrated_loudness_lufs(tm.parse_wav(mono))
        lufs_s = tm.integrated_loudness_lufs(tm.parse_wav(stereo))
        self.assertAlmostEqual(lufs_s - lufs_m, 3.01, delta=0.3)

    # -- true peak ------------------------------------------------------
    def test_true_peak_at_least_sample_peak(self):
        # Sine at sr/4, phase-shifted so samples miss the real peak:
        # sample peak is 0.9/sqrt(2), inter-sample peak approaches 0.9.
        sig = sine(SR / 4, 0.5, 0.9, phase=math.pi / 4)
        p = write_wav(self.path("tp.wav"), [sig], fmt=3)
        r = tm.analyze_file(p)
        self.assertGreaterEqual(r["true_peak_dbtp"],
                                r["sample_peak_dbfs"])
        self.assertGreater(r["true_peak_dbtp"],
                           r["sample_peak_dbfs"] + 1.0)

    # -- BPM ------------------------------------------------------------
    def test_bpm_120_clicks(self):
        p = write_wav(self.path("120.wav"), [click_track(120)] * 2)
        r = tm.analyze_file(p)
        self.assertIsNotNone(r["bpm"])
        self.assertAlmostEqual(r["bpm"], 120, delta=2)

    def test_bpm_90_clicks(self):
        p = write_wav(self.path("90.wav"), [click_track(90)] * 2)
        r = tm.analyze_file(p)
        self.assertIsNotNone(r["bpm"])
        self.assertAlmostEqual(r["bpm"], 90, delta=2)

    def test_bpm_clicks_over_sustained_chord(self):
        # Sustained tones must not create a spurious tempo: clicks at
        # 124 BPM over an A-minor chord should still read ~124.
        base = chord([(110.0, 0.22), (220.0, 0.14), (261.63, 0.11),
                      (329.63, 0.11), (440.0, 0.07)], 8.0)
        clicks = click_track(124, seconds=8.0)
        sig = [0.8 * (a + b) for a, b in zip(base, clicks)]
        p = write_wav(self.path("chordclick.wav"), [sig, sig])
        r = tm.analyze_file(p)
        self.assertIsNotNone(r["bpm"])
        self.assertAlmostEqual(r["bpm"], 124, delta=3)

    # -- key ------------------------------------------------------------
    def test_key_a_minor(self):
        # A/C/E tones with strong bass A emphasis -> A minor.
        sig = chord([(110.0, 0.30), (220.0, 0.18), (261.63, 0.15),
                     (329.63, 0.15), (440.0, 0.10), (523.25, 0.06),
                     (659.25, 0.06)], 3.0)
        p = write_wav(self.path("am.wav"), [sig, sig])
        r = tm.analyze_file(p)
        self.assertEqual(r["key"], "A minor")
        self.assertEqual(r["camelot"], "8A")

    def test_key_c_major(self):
        sig = chord([(130.81, 0.30), (261.63, 0.18), (329.63, 0.15),
                     (392.0, 0.15), (523.25, 0.10), (659.25, 0.06),
                     (783.99, 0.06)], 3.0)
        p = write_wav(self.path("cmaj.wav"), [sig, sig])
        r = tm.analyze_file(p)
        self.assertEqual(r["key"], "C major")
        self.assertEqual(r["camelot"], "8B")

    def test_camelot_mapping(self):
        # pitch classes: C=0, F#=6, G=7, A=9
        self.assertEqual(tm.camelot_code(9, "minor"), "8A")   # Am
        self.assertEqual(tm.camelot_code(0, "major"), "8B")   # C
        self.assertEqual(tm.camelot_code(7, "major"), "9B")   # G
        self.assertEqual(tm.camelot_code(6, "minor"), "11A")  # F#m
        self.assertEqual(tm.camelot_code(5, "major"), "7B")   # F
        self.assertEqual(tm.camelot_code(2, "minor"), "7A")   # Dm

    # -- spectrum cutoff ------------------------------------------------
    def test_cutoff_low_sine_flagged(self):
        p = write_wav(self.path("low.wav"), [sine(440, 2.0, 0.5)] * 2)
        r = tm.analyze_file(p)
        self.assertLess(r["spectrum_cutoff_hz"], 16000)
        self.assertTrue(r["possible_lossy_source"])

    def test_cutoff_broadband_noise_not_flagged(self):
        rng = random.Random(42)
        noise = [rng.uniform(-0.3, 0.3) for _ in range(2 * SR)]
        p = write_wav(self.path("noise.wav"), [noise, noise])
        r = tm.analyze_file(p)
        self.assertGreater(r["spectrum_cutoff_hz"], 16000)
        self.assertFalse(r["possible_lossy_source"])

    # -- silence / batch / output ---------------------------------------
    def test_silent_file_no_crash(self):
        p = write_wav(self.path("silent.wav"), [[0.0] * SR] * 2)
        r = tm.analyze_file(p)
        self.assertIsNone(r["sample_peak_dbfs"])
        self.assertIsNone(r["integrated_loudness_lufs"])
        self.assertIsNone(r["bpm"])
        self.assertIsNone(r["key"])
        self.assertEqual(r["energy"], 1)
        self.assertEqual(r["silence_ratio"], 1.0)

    def test_batch_with_corrupt_file(self):
        write_wav(self.path("good.wav"), [sine(440, 1.0, 0.5)] * 2)
        with open(self.path("bad.wav"), "wb") as fh:
            fh.write(b"garbage" * 16)
        results = tm.analyze_paths([self.tmp.name])
        self.assertEqual(len(results), 2)
        errors = [r for r in results if "error" in r]
        oks = [r for r in results if "error" not in r]
        self.assertEqual(len(errors), 1)
        self.assertEqual(len(oks), 1)

    def test_json_output_parseable(self):
        p = write_wav(self.path("j.wav"), [sine(440, 1.0, 0.5)] * 2)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = tm.main([p, "--json"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertIsInstance(parsed, list)
        self.assertEqual(parsed[0]["sample_rate"], SR)
        self.assertIn("camelot", parsed[0])

    def test_csv_output(self):
        p = write_wav(self.path("c.wav"), [sine(440, 1.0, 0.5)] * 2)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = tm.main([p, "--csv"])
        self.assertEqual(code, 0)
        lines = buf.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("integrated_loudness_lufs", lines[0])


if __name__ == "__main__":
    unittest.main()
