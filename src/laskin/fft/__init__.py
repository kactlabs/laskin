"""laskin.fft: Fourier, cosine, sine and Hadamard transforms.

Complex and real FFT with inverses, DCT and DST (types 1 to 4) wrap ``scipy.fft``. The fast
Hadamard transform is own code. Every transform takes ``norm``: ``"backward"`` (default,
forward unscaled, inverse scaled by 1/n), ``"forward"`` (forward scaled by 1/n, inverse
unscaled) or ``"ortho"`` (both orthonormal). A transform followed by its inverse with the same
``norm`` returns the input. FFT, DCT and DST accept any length, and the Hadamard transform
raises ``DimensionError`` unless the length is a power of two.
"""
from laskin.fft._cosine_sine import dct, dst, idct, idst
from laskin.fft._fourier import fft, ifft, irfft, rfft
from laskin.fft._hadamard import hadamard, ihadamard

__all__ = [
    "dct",
    "dst",
    "fft",
    "hadamard",
    "idct",
    "idst",
    "ifft",
    "ihadamard",
    "irfft",
    "rfft",
]
