"""FFT-based frequency analysis for IMU tremor signals."""
import numpy as np
from pathlib import Path

from scipy.signal import welch

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

from src.visualization import Visualizer
from src.time_window import select_time_window


def start_fft_analysis(
    data,
    sampling_rate,
    nfft,
    output_dir=None,
    animation_duration_sec=8,
    save_videos=False,
    start_time=0.0,
    end_time=10,
):
    window = select_time_window(
        data,
        sampling_rate,
        start_time=start_time,
        end_time=end_time,
    )

    signal = window.signal
    if signal.size < 2:
        raise ValueError("data must contain at least two samples")

    nfft = min(int(nfft), signal.size)
    fs = float(sampling_rate)
    fft_freqs, power = welch(signal, fs=fs, nperseg=nfft)


    #TODO: Put into export to file metadata.txt
    #mask = (fft_freqs >= 2) & (fft_freqs <= 10)
    #
    #peak_idx = np.argmax(power[mask])
    #peak_frequency = fft_freqs[mask][peak_idx]
    #
    #print(f"Peak frequency: {peak_frequency:.2f} Hz")

    Visualizer.plot_spectrum(
        fft_freqs,
        power,
        #10*np.log10(power/np.max(power)),
        title="Power spectrum",
        x_limits=(0, 12),
        #y_limits=(0, 2500), #TODO
        y_label="Power spectral density",
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.set_title("FFT Power Spectrum")
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Power Spectral Density")

    ax.set_xlim(fft_freqs[0], fft_freqs[-1])
    ax.set_ylim(0, np.max(power) * 1.1)

    ax.grid(True, alpha=0.3)

    line, = ax.plot([], [], lw=2, color="#1f77b4")

    fps = 30
    total_frames = int(animation_duration_sec * fps)

    frame_indices = np.linspace(
        0,
        len(fft_freqs) - 1,
        total_frames
    ).astype(int)

    def update(frame):
        x = fft_freqs[:frame]
        y = power[:frame]
        line.set_data(x, y)
        return line,

    if save_videos:
        ani = FuncAnimation(
            fig,
            update,
            frames=frame_indices,
            interval=1000 / fps
        )
        animation_dir = Path(output_dir) if output_dir is not None else Path("results")
        animation_dir.mkdir(parents=True, exist_ok=True)
        out_path = animation_dir / "fft_power_spectrum.mp4"
        writer = FFMpegWriter(fps=fps, bitrate=1800)
        ani.save(out_path, writer=writer)
        print(f"[FFT Animation saved] {out_path}")
    plt.close(fig)



    return fft_freqs, power
