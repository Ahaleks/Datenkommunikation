import numpy as np
from ipywidgets import interact, FloatSlider, IntSlider
from IPython.display import Audio, display, clear_output
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

def generate_and_play(numFreqs=10, sepfreq=0.0):
    # Parameters
    duration = 4.0  # seconds (shorter for better visualization)
    sample_rate = 44100  # Hz
    t = np.linspace(0, duration, int(sample_rate * duration), False)

    # Generate sine waves for each frequency
    basefreq = 440

    squarewaves = [1/(2*index+1)*np.sin(2 * np.pi * freq * t) for index, freq in  enumerate([basefreq, basefreq*3, basefreq*5, basefreq*7, basefreq*9,
                                                  basefreq*11, basefreq*13, basefreq*15, basefreq*17, basefreq*19])]
    if numFreqs > 0:
        addfreq = 1/numFreqs*np.sin(2 * np.pi * sepfreq * t)
    else:
        addfreq = 1/2*np.sin(2 * np.pi * sepfreq * t)
    
    # Combine squarewave
    if numFreqs > 0:
        combined_wave = np.sum(squarewaves[0:numFreqs]+addfreq, axis=0)
    else:
        combined_wave = np.sum([addfreq], axis=0)

    # Normalize to prevent clipping
    combined_wave /= np.max(np.abs(combined_wave)) * 0.98

    # Plot the combined waveform
    plt.figure(figsize=(20, 4))
    colors = ['cyan', 'green', 'blue', 'yellow', 'orange', 'purple', 'pink', 'grey', 'white', 'brown', 'black']
    for index in range(0, numFreqs):
        plt.plot(t[0:800], squarewaves[index][0:800], color=colors[index])

    plt.plot(t[0:800], combined_wave[0:800], color="red")
    plt.title("Combined Waveform")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.show()

    # Number of samples
    N = len(combined_wave)
    # Compute FFT and frequencies
    yf = fft(combined_wave)
    xf = fftfreq(N, 1/sample_rate)
    # Plot the magnitude spectrum (absolute value of FFT)
    plt.figure(figsize=(10, 3.5))
    plt.plot(xf[:N//4], 2.0/N * np.abs(yf[:N//4]), marker='o', linestyle='-', color='b')
    plt.title('Frequency Spectrum of the Signal')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Amplitude')
    plt.grid()
    plt.show()    

    # Play the sound
    display(Audio(combined_wave, rate=sample_rate))

interact(
    generate_and_play,
    numFreqs=IntSlider(min=0, max=10, step=1, value=1, description="Number of frequencies"),
    sepfreq=FloatSlider(min=0, max=10000, step=10, value=0, description="Additional frequency"),
)