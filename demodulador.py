"""
Demodulador BPSK do Projeto Final -- TI0116 Sinais e Sistemas (UFC).

Uso:
    from demodulador import demodula
    textos, crc_ok, bits = demodula(y, atraso)

    y      : sinal JÁ transladado para banda base e JÁ filtrado pelo seu
             passa-baixas, na taxa original (fs = 48 kHz), com o MESMO
             comprimento do arquivo .csv (use scipy.signal.lfilter, ou
             descarte as amostras finais de np.convolve).
    atraso : atraso introduzido pelo seu filtro, em amostras
             (FIR de fase linear com N coeficientes: (N-1)/2).

O demodulador NÃO filtra nada: apenas toma uma amostra no centro de cada
símbolo, decide o bit pelo sinal da amostra, monta os bytes e confere o
CRC-16 de cada um dos 3 blocos da mensagem.
"""
import numpy as np

FS = 48000            # taxa de amostragem (Hz)
RS = 1000             # taxa de símbolos (símbolos/s)
SPS = FS // RS        # amostras por símbolo
ATRASO_PULSO = 8 * SPS  # centro do primeiro símbolo no sinal transmitido
N_BLOCOS = 3
BYTES_TEXTO = 64
BYTES_BLOCO = BYTES_TEXTO + 2           # texto + CRC-16
N_SIMBOLOS = N_BLOCOS * BYTES_BLOCO * 8


def crc16_ccitt(dados: bytes) -> int:
    """CRC-16/CCITT-FALSE (polinômio 0x1021, valor inicial 0xFFFF)."""
    crc = 0xFFFF
    for b in dados:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def demodula(y, atraso, verbose=True):
    y = np.real(np.asarray(y, dtype=float))
    n0 = ATRASO_PULSO + int(round(atraso))
    idx = n0 + SPS * np.arange(N_SIMBOLOS)
    if idx[-1] >= len(y):
        raise ValueError("Sinal curto demais: confira o comprimento de y e o atraso.")
    amostras = y[idx]
    bits = (amostras > 0).astype(np.uint8)          # +1 -> bit 1, -1 -> bit 0
    dados = np.packbits(bits).tobytes()

    textos, crc_ok = [], []
    for k in range(N_BLOCOS):
        bloco = dados[k * BYTES_BLOCO:(k + 1) * BYTES_BLOCO]
        texto, crc_rx = bloco[:BYTES_TEXTO], int.from_bytes(bloco[BYTES_TEXTO:], "big")
        crc_ok.append(crc16_ccitt(texto) == crc_rx)
        textos.append(texto.decode("latin-1"))
        if verbose:
            print(f"Bloco {k + 1}: CRC {'OK    ' if crc_ok[-1] else 'FALHOU'} | {textos[-1]!r}")
    return textos, crc_ok, bits


if __name__ == "__main__":
    print(__doc__)
