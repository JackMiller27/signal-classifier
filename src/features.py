import numpy as np


FEATURE_NAMES = [
    "RMS",
    "Zero Crossing Rate",
    "Dominant Frequency",
    "Spectral Centroid",
    "Spectral Bandwidth",
    "Spectral Flatness"
]

def compute_fft(signal: np.ndarray, sample_rate: int):

    """
    Compute the one-sided FFT magnitude spectrum of a real signal

    Parameters:
    -----------
    signal : np.ndarray
        Time-domain signal
    sample_rate : int
        Sampling frequency in Hz

    Returns:
    --------
    frequencies : np.ndarray
        Frequency values corresponding to FFT bins
    magnitude : np.ndarray
        Magnitude of the FFT at each frequency
    """

    num_samples = len(signal)

    fft_values = np.fft.rfft(signal)

    frequencies = np.fft.rfftfreq(
        num_samples,
        d=1 / sample_rate
    )

    magnitude = np.abs(fft_values)

    return frequencies, magnitude


def compute_rms(signal: np.ndarray):

    """
    Compute the root mean square (RMS) value of a signal

    Parameters:
    -----------
    signal : np.ndarray
        Time-domain signal.

    Returns:
    --------
    rms : float
        Root mean square value of the signal
    """

    return np.sqrt(np.mean(signal ** 2))

def compute_zero_crossing_rate(signal: np.ndarray):

    """
    Compute the zero-crossing rate of a signal

    Parameters:
    -----------
    signal : np.ndarray
        Time-domain signal

    Returns:
    --------
    zero_crossing_rate : float
        Fraction of samples where the signal changes sign
    """

    zero_crossings = np.where(
        np.diff(np.sign(signal)) != 0
    )[0]

    return len(zero_crossings) / len(signal)

def compute_dominant_frequency(    
    signal: np.ndarray,
    sample_rate: int
):

    """
    Compute the dominant frequency of a signal using its FFT.

    Parameters:
    -----------
    signal : np.ndarray
        Time-domain signal
    sample_rate : int
        Sampling frequency in Hz

    Returns:
    --------
    dominant_frequency : float
        Frequency in Hz with the largest FFT magnitude
    """

    frequencies, magnitude = compute_fft(
        signal,
        sample_rate
    )

    dominant_index = np.argmax(magnitude)

    return frequencies[dominant_index]

def compute_spectral_centroid(
    signal: np.ndarray,
    sample_rate: int
):

    """
    Compute the spectral centroid of a signal

    Parameters:
    -----------
    signal : np.ndarray
        Time-domain signal
    sample_rate : int
        Sampling frequency in Hz

    Returns:
    --------
    centroid : float
        Spectral centroid of the signal in Hz
    """

    frequencies, magnitude = compute_fft(
        signal,
        sample_rate
    )

    if np.sum(magnitude) == 0:
        return 0.0

    centroid = np.sum(
        frequencies * magnitude
    ) / np.sum(magnitude)

    return centroid


def compute_spectral_bandwidth(
    signal: np.ndarray,
    sample_rate: int
):

    """
    Compute the spectral bandwidth of a signal

    Parameters:
    -----------
    signal : np.ndarray
        Time-domain signal
    sample_rate : int
        Sampling frequency in Hz

    Returns:
    --------
    bandwidth : float
        Spectral bandwidth of the signal in Hz
    """

    frequencies, magnitude = compute_fft(
        signal,
        sample_rate
    )

    magnitude_sum = np.sum(magnitude)

    if magnitude_sum == 0:
        return 0.0

    centroid = np.sum(
        frequencies * magnitude
    ) / magnitude_sum

    bandwidth = np.sqrt(
        np.sum(
            ((frequencies - centroid) ** 2)
            * magnitude
        ) / magnitude_sum
    )

    return bandwidth

def compute_spectral_flatness(
    signal: np.ndarray,
    sample_rate: int
):

    """
    Compute the spectral flatness of a signal

    Parameters:
    -----------
    signal : np.ndarray
        Time-domain signal.
    sample_rate : int
        Sampling frequency in Hz

    Returns:
    --------
    spectral_flatness : float
        Ratio of the geometric mean to the arithmetic mean
        of the FFT magnitude spectrum
    """

    _, magnitude = compute_fft(
        signal,
        sample_rate
    )

    magnitude = magnitude + 1e-12

    geometric_mean = np.exp(
        np.mean(np.log(magnitude))
    )

    arithmetic_mean = np.mean(magnitude)

    return geometric_mean / arithmetic_mean

def extract_features(
    signal: np.ndarray,
    sample_rate: int
):

    """
    Extract DSP features from a time-domain signal

    Parameters:
    -----------
    signal : np.ndarray
        Time-domain signal
    sample_rate : int
        Sampling frequency in Hz

    Returns:
    --------
    features : np.ndarray
        Array containing the RMS, zero-crossing rate,
        dominant frequency, spectral centroid,
        spectral bandwidth, and spectral flatness
    """

    features = [
        compute_rms(signal),
        compute_zero_crossing_rate(signal),
        compute_dominant_frequency(signal, sample_rate),
        compute_spectral_centroid(signal, sample_rate),
        compute_spectral_bandwidth(signal, sample_rate),
        compute_spectral_flatness(signal, sample_rate)
    ]

    return np.array(features)


if __name__ == "__main__":

    from generate_signals import generate_sine

    sample_rate = 1000

    _, signal = generate_sine(
        frequency=40,
        amplitude=1.0,
        phase=0.0,
        sample_rate=sample_rate,
        duration=1.0
    )

    features = extract_features(
        signal,
        sample_rate
    )

    for name, value in zip(
        FEATURE_NAMES,
        features
    ):
        print(f"{name}: {value:.4f}")