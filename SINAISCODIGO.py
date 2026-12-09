import re
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from demodulador import demodula

trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

def carregar_parametros(caminho_txt="parametros_G08.txt"):
    with open(caminho_txt, "r", encoding="utf-8") as f:
        conteudo = f.read()

    fs = float(re.search(r"fs\s*=\s*([0-9.]+)", conteudo).group(1))
    Rs = float(re.search(r"Rs\s*=\s*([0-9.]+)", conteudo).group(1))
    beta = float(re.search(r"beta\s*=\s*([0-9.]+)", conteudo).group(1))
    fc = float(re.search(r"fc\s*=\s*([0-9.]+)", conteudo).group(1))
    phi = float(re.search(r"phi\s*=\s*([0-9.]+)", conteudo).group(1))

    linha_port = next((ln for ln in conteudo.splitlines() if "Portadoras" in ln), "")
    portadoras = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", linha_port)]

    return {
        "fs": fs,
        "Rs": Rs,
        "beta": beta,
        "fc": fc,
        "phi": phi,
        "portadoras": portadoras,
    }


def buscar_atraso_iir(sos, v_sig, fp_hz, fs_hz, bits_ref=None):
    b_tf, a_tf = signal.sos2tf(sos)
    _, gd_pass = signal.group_delay(
        (b_tf, a_tf), w=np.linspace(0.0, 2.0 * np.pi * fp_hz / fs_hz, 1024)
    )
    gd_base = int(round(np.mean(gd_pass)))
    y_out = signal.sosfilt(sos, v_sig)

    for cand in range(max(0, gd_base - 25), gd_base + 26):
        _, c_try, _ = demodula(y_out, cand, verbose=False)
        if all(c_try):
            return cand, y_out

    if bits_ref is not None:
        melhor_d = gd_base
        menor_ber = 1.0
        for cand in range(max(0, gd_base - 25), gd_base + 26):
            _, _, b_try = demodula(y_out, cand, verbose=False)
            ber_try = np.mean(b_try != bits_ref)
            if ber_try < menor_ber:
                menor_ber = ber_try
                melhor_d = cand
        return melhor_d, y_out

    return gd_base, y_out


def main():
    params = carregar_parametros("parametros_G08.txt")
    r = np.loadtxt("canal_G08.csv")

    fs = params["fs"]
    Rs = params["Rs"]
    beta = params["beta"]
    fc = params["fc"]
    phi = params["phi"]
    portadoras = params["portadoras"]
    bw_half = (1.0 + beta) * Rs / 2.0

    # --- Etapa 1: Análise espectral de r[n] ---
    nperseg = 16384
    f_spec, Pxx = signal.welch(
        r, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, detrend=False, scaling="spectrum"
    )
    f_psd, Sxx = signal.welch(
        r, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, detrend=False, scaling="density"
    )

    noise_mask = (f_psd >= 1500.0) & (f_psd <= 3500.0)
    noise_psd_avg = np.mean(Sxx[noise_mask])
    noise_in_ch = noise_psd_avg * (2.0 * bw_half)

    band_powers = []
    for fk in portadoras:
        m = (f_psd >= fk - bw_half) & (f_psd <= fk + bw_half)
        pt = trapz(Sxx[m], f_psd[m])
        band_powers.append(max(pt - noise_in_ch, 1e-20))

    idx_alvo = portadoras.index(fc) if fc in portadoras else 1
    p_ref = band_powers[idx_alvo]
    diffs_db = [10.0 * np.log10(p / p_ref) for p in band_powers]

    fig, ax = plt.subplots(figsize=(8.2, 3.5), dpi=220)
    ax.plot(f_spec / 1000.0, 10.0 * np.log10(Pxx + 1e-20), color="#1b4f72", lw=0.9, label="Espectro de r[n] (Welch)")
    ch_colors = ["#e67e22", "#27ae60", "#c0392b", "#8e44ad", "#7f8c8d"]
    for idx, fk in enumerate(portadoras, start=1):
        is_own = fk == fc
        lbl = f"Ch {idx} ({fk/1000:.1f} kHz) [Alvo]" if is_own else f"Ch {idx} ({fk/1000:.1f} kHz) [{diffs_db[idx-1]:+.1f} dB]"
        ax.axvspan((fk - bw_half) / 1000.0, (fk + bw_half) / 1000.0, color=ch_colors[idx - 1], alpha=0.22 if is_own else 0.09, label=lbl)
        ax.axvline(fk / 1000.0, color=ch_colors[idx - 1], ls="-" if is_own else "--", lw=1.6 if is_own else 1.0)
    ax.set_xlim(0, 15.0)
    ax.set_ylim(-110, -25)
    ax.set_xlabel("Frequência (kHz)")
    ax.set_ylabel("Potência (dB)")
    ax.set_title("Espectro Estimado de r[n] — Canais FDM e Diferença em Relação ao Canal 2 (6,5 kHz)")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.2, ncol=2, framealpha=0.92)
    fig.tight_layout()
    fig.savefig("fig1_espectro_r.png", dpi=220)
    plt.close(fig)

    # --- Etapa 2: Translação para banda base ---
    n = np.arange(len(r))
    Omega_c = 2.0 * np.pi * fc / fs
    v = 2.0 * r * np.cos(Omega_c * n + phi)
    f_v, Pvv = signal.welch(
        v, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, detrend=False, scaling="spectrum"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.2), dpi=220)
    ax1.plot(f_v / 1000.0, 10.0 * np.log10(Pvv + 1e-20), color="#1b4f72", lw=0.9)
    ax1.axvspan(0, bw_half / 1000.0, color="#27ae60", alpha=0.22, label="Canal 2 (0–675 Hz)")
    ax1.axvspan(0.825, 2.175, color="#c0392b", alpha=0.14, label="Ch 1 e 3 (1,5 kHz)")
    ax1.axvline(0.675, color="#27ae60", ls="--", lw=1.0)
    ax1.axvline(0.825, color="#c0392b", ls="--", lw=1.0)
    ax1.annotate(
        "Banda de guarda\n(150 Hz)",
        xy=(0.75, -52),
        xytext=(1.35, -62),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9),
        fontsize=7.5,
        ha="center",
    )
    ax1.set_xlim(0, 5.5)
    ax1.set_ylim(-105, -20)
    ax1.set_xlabel("Frequência (kHz)")
    ax1.set_ylabel("Potência (dB)")
    ax1.set_title("Banda Base e Vizinhos em v[n]")
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=7.0)

    ax2.plot(f_v / 1000.0, 10.0 * np.log10(Pvv + 1e-20), color="#1b4f72", lw=0.85)
    ax2.axvline(2.0 * fc / 1000.0, color="#8e44ad", ls="--", lw=1.3, label=f"2·fc = {2*fc/1000:.1f} kHz")
    ax2.axvspan((2.0 * fc - bw_half) / 1000.0, (2.0 * fc + bw_half) / 1000.0, color="#8e44ad", alpha=0.15)
    ax2.set_xlim(0, 24.0)
    ax2.set_ylim(-105, -20)
    ax2.set_xlabel("Frequência (kHz)")
    ax2.set_ylabel("Potência (dB)")
    ax2.set_title("Espectro Completo de v[n] (0–24 kHz)")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=7.2)
    fig.tight_layout()
    fig.savefig("fig2_espectro_v.png", dpi=220)
    plt.close(fig)

    # --- Etapas 3, 4 e 5: Máscara, Projeto FIR/IIR e Demodulação ---
    fp, fr, Ap, As = 650.0, 850.0, 0.2, 30.0
    N_fir = 201
    fc_fir = 0.5 * (fp + fr)
    h_fir = signal.firwin(N_fir, fc_fir, window="hann", fs=fs)
    atraso_fir = (N_fir - 1) / 2.0

    ordem_iir = 4
    sos_iir = signal.ellip(ordem_iir, Ap, As, fp / (fs / 2.0), btype="low", output="sos")

    w_f, H_f = signal.freqz(h_fir, [1.0], worN=8192, fs=fs)
    w_i, H_i = signal.sosfreqz(sos_iir, worN=8192, fs=fs)
    mag_f = 20.0 * np.log10(np.abs(H_f) + 1e-20)
    mag_i = 20.0 * np.log10(np.abs(H_i) + 1e-20)
    phase_f = np.unwrap(np.angle(H_f))
    phase_i = np.unwrap(np.angle(H_i))

    b_i, a_i = signal.sos2tf(sos_iir)
    w_g_f, gd_f = signal.group_delay((h_fir, [1.0]), w=np.linspace(0.0, np.pi * 2500.0 / (fs / 2.0), 1024))
    _, gd_i = signal.group_delay((b_i, a_i), w=np.linspace(0.0, np.pi * 2500.0 / (fs / 2.0), 1024))
    f_gd = w_g_f * (fs / (2.0 * np.pi))

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0), dpi=220)
    axes[0].plot(w_f, mag_f, color="#1b4f72", lw=1.1, label=f"FIR (N={N_fir})")
    axes[0].plot(w_i, mag_i, color="#d35400", lw=1.1, ls="--", label=f"IIR Elip (ord={ordem_iir})")
    axes[0].plot([0, fp], [Ap, Ap], "g-", lw=1.2, label="Máscara")
    axes[0].plot([0, fp], [-Ap, -Ap], "g-", lw=1.2)
    axes[0].plot([fp, fp], [-Ap, -As], "g:", lw=1.0)
    axes[0].plot([fr, 2500], [-As, -As], "g-", lw=1.2)
    axes[0].set_xlim(0, 2500)
    axes[0].set_ylim(-65, 5)
    axes[0].set_xlabel("Frequência (Hz)")
    axes[0].set_ylabel("Magnitude (dB)")
    axes[0].set_title("Magnitude vs. Máscara")
    axes[0].grid(True, linestyle=":", alpha=0.45)
    axes[0].legend(loc="lower left", fontsize=6.8)

    axes[1].plot(w_f, phase_f, color="#1b4f72", lw=1.1, label="FIR fase linear")
    axes[1].plot(w_i, phase_i, color="#d35400", lw=1.1, ls="--", label="IIR Elíptico")
    axes[1].set_xlim(0, 2500)
    axes[1].set_xlabel("Frequência (Hz)")
    axes[1].set_ylabel("Fase desembrulhada (rad)")
    axes[1].set_title("Resposta de Fase")
    axes[1].grid(True, linestyle=":", alpha=0.45)
    axes[1].legend(loc="lower left", fontsize=7.0)

    axes[2].plot(f_gd, gd_f, color="#1b4f72", lw=1.1, label=f"FIR ({atraso_fir:.0f} am.)")
    axes[2].plot(f_gd, gd_i, color="#d35400", lw=1.1, ls="--", label="IIR Elíptico")
    axes[2].axvline(fp, color="#27ae60", ls=":", lw=1.0, label=f"fp = {fp:.0f} Hz")
    axes[2].set_xlim(0, 2500)
    axes[2].set_ylim(0, 140)
    axes[2].set_xlabel("Frequência (Hz)")
    axes[2].set_ylabel("Atraso de grupo (amostras)")
    axes[2].set_title("Atraso de Grupo")
    axes[2].grid(True, linestyle=":", alpha=0.45)
    axes[2].legend(loc="upper right", fontsize=6.8)
    fig.tight_layout()
    fig.savefig("fig3_filtros_analise.png", dpi=220)
    plt.close(fig)

    y_fir = signal.lfilter(h_fir, [1.0], v)
    print("=== Demodulação FIR ===")
    textos_fir, crc_fir, bits_fir = demodula(y_fir, atraso_fir, verbose=True)

    atraso_iir, y_iir = buscar_atraso_iir(sos_iir, v, fp, fs)
    print(f"\n=== Demodulação IIR (atraso = {atraso_iir} amostras) ===")
    textos_iir, crc_iir, bits_iir = demodula(y_iir, atraso_iir, verbose=True)

    # --- Etapa 6: Estudo de ordem (mesma busca de atraso inteiro no IIR) ---
    Ns_list = [21, 41, 61, 81, 101, 121, 141, 161, 181, 201]
    ber_fir_list = []
    crc_fir_all = []
    for Nt in Ns_list:
        ht = signal.firwin(Nt, fc_fir, window="hann", fs=fs)
        yt = signal.lfilter(ht, [1.0], v)
        _, ct, bt = demodula(yt, (Nt - 1) / 2.0, verbose=False)
        ber_fir_list.append(np.mean(bt != bits_fir))
        crc_fir_all.append(all(ct))

    ords_list = [1, 2, 3, 4]
    ber_iir_list = []
    crc_iir_all = []
    for ot in ords_list:
        sost = signal.ellip(ot, Ap, As, fp / (fs / 2.0), btype="low", output="sos")
        dt, yt = buscar_atraso_iir(sost, v, fp, fs, bits_ref=bits_iir)
        _, ct, bt = demodula(yt, dt, verbose=False)
        ber_iir_list.append(np.mean(bt != bits_iir))
        crc_iir_all.append(all(ct))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 2.9), dpi=220)
    ax1.plot(Ns_list, ber_fir_list, "o-", color="#1b4f72", lw=1.3, markersize=4.5)
    min_n_ok = min([x for x, c in zip(Ns_list, crc_fir_all) if c])
    ax1.axvline(min_n_ok, color="#27ae60", ls="--", lw=1.1, label=f"Menor N c/ CRC OK ({min_n_ok})")
    ax1.set_xlabel("Número de coeficientes N (FIR)")
    ax1.set_ylabel("BER (vs. referência)")
    ax1.set_title("Estudo de Ordem — FIR (Hann)")
    ax1.set_ylim(-0.02, max(ber_fir_list) * 1.15 + 0.02)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=7.2)

    ax2.plot(ords_list, ber_iir_list, "s--", color="#d35400", lw=1.3, markersize=5)
    min_o_ok = min([x for x, c in zip(ords_list, crc_iir_all) if c])
    ax2.axvline(min_o_ok, color="#27ae60", ls="--", lw=1.1, label=f"Menor ordem c/ CRC OK ({min_o_ok})")
    ax2.set_xticks(ords_list)
    ax2.set_xlabel("Ordem do filtro IIR Elíptico")
    ax2.set_ylabel("BER (vs. referência)")
    ax2.set_title("Estudo de Ordem — IIR Elíptico")
    ax2.set_ylim(-0.02, max(ber_iir_list) * 1.15 + 0.02)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=7.2)

    fig.tight_layout()
    fig.savefig("fig4_estudo_ordem.png", dpi=220)
    plt.close(fig)

    mensagem = textos_fir[0].strip()
    print("\nTexto decodificado (uma linha):", mensagem)

    with open("mensagem_G08.txt", "w", encoding="utf-8") as arquivo_mensagem:
        arquivo_mensagem.write(mensagem + "\n")


if __name__ == "__main__":
    main()
