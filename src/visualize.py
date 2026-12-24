import matplotlib.pyplot as plt

from generate_signals import generate_multitone, generate_square
from features import compute_fft


def plot_signal_and_fft(
    t,
    signal,
    sample_rate,
    title="Signal"
):
    frequencies, magnitude = compute_fft(
        signal,
        sample_rate
    )

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10, 7)
    )

    # Time domain
    axes[0].plot(t, signal)
    axes[0].set_title(f"{title} - Time Domain")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_xlim(0, 0.3)
    axes[0].grid(True)

    # Frequency domain
    axes[1].plot(frequencies, magnitude)
    axes[1].set_title(f"{title} - Frequency Domain")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Magnitude")
    axes[1].set_xlim(0, 100)
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":

    sample_rate = 1000
    """
    t, signal = generate_multitone(
        frequencies=[10, 30],
        amplitudes=[1.0, 0.5],
        phases=[0.0, 0.0],
        sample_rate=sample_rate,
        duration=1.0
    )
    """
    t, signal = generate_square(
        frequency=20,
        amplitude=1,
        sample_rate=1000,
        duration=1
    )

    plot_signal_and_fft(
        t,
        signal,
        sample_rate,
        title="10 Hz + 30 Hz Multitone"
    )