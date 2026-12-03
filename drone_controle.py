"""
Trabalho de Teoria de Controle - Tema 1: Modelagem e estabilizacao de um drone quadricoptero.

Codigo unico de simulacao e verificacao dos itens do relatorio:
    item 5          resposta da planta ao degrau de torque (malha aberta)
    itens 6 e 7     controlador proporcional: equacao caracteristica e Routh-Hurwitz
    item 9          influencia de K sobre polos, frequencia natural e amortecimento
    item 10         limitacoes do controlador proporcional
    item 11         LGR do controlador proporcional
    itens 13 a 15  resposta ao degrau com controlador P
    itens 17 e 18  controlador PD: sintonia por alocacao de polos
    item 19         LGR do sistema compensado com PD
    item 21         diagrama de Bode e margens do PD
    itens 20 a 24  resposta, torque, perturbacao e limitacao do PD
    itens 17 e 18 (PI)  funcao de transferencia, Routh e tentativa de sintonia
    item 19 (PI)        LGR do sistema compensado com PI
    item 21 (PI)        diagrama de Bode e margens do PI
    itens 20 a 24 (PI)  resposta, torque, perturbacao e limitacao do PI
    itens 17 e 18 (PID) funcao de transferencia, Routh e alocacao de polos por polinomio de 3a ordem
    item 19 (PID)       LGR do sistema compensado com PID
    item 20 e 22 (PID)  resposta e torque do PID
    item 21 (PID)       Bode e margens do PID (sistema condicionalmente estavel)
    item 23 (PID)       rejeicao da perturbacao de 0,05 N.m
    item 24 (PID)       limitacoes: par dominante com zeta <= 1 e sensibilidade a J
    item 25             tabela comparativa (P, PD, PI, PID)
    item 26             resposta dos quatro controladores em um mesmo grafico
    item 27             comportamento diante da perturbacao

Uso:
    python drone_controle.py          # roda todos os itens e gera as figuras em figs/
    python drone_controle.py 17       # roda apenas o item indicado
    python drone_controle.py pi17     # itens do PI (pi17, pi19, pi20, pi21)
    python drone_controle.py pid17    # itens do PID (pid17, pid19, pid20, pid21, pid23 a pid27)

Requisitos: numpy e matplotlib.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Parametros do drone (enunciado do tema 1)
# ----------------------------------------------------------------------------
J = 0.025                      # kg.m^2, momento de inercia em torno do eixo de pitch
MASSA = 1.5                    # kg
G_ACC = 9.81                   # m/s^2
L = 0.20                       # m, braco de alavanca longitudinal
TAU_D = 0.05                   # N.m, torque de perturbacao (de t = 4 s a t = 10 s)
TAU_MAX = L * MASSA * G_ACC    # N.m, limite de torque de controle (item 3)
THETA_REF_DEG = 10.0
THETA_REF = np.radians(THETA_REF_DEG)
GANHO_PLANTA = 1.0 / J         # 40, de G(s) = 40/s^2

FIG_DIR = "figs"


def salva(fig, nome):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, nome), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Simulacao da malha: J*theta'' = tau_c + tau_d(t),  tau_c = Kp*(ref - theta) - Kd*theta'
# (P: Kd = 0; PD: Kd > 0). Integracao por Runge-Kutta de 4a ordem.
# ----------------------------------------------------------------------------
def simula(Kp, Kd, t, perturbacao=False, ref=THETA_REF):
    dt = t[1] - t[0]

    def tau_pert(tt):
        return TAU_D if (perturbacao and 4.0 <= tt <= 10.0) else 0.0

    def deriv(tt, x):
        tau_c = Kp * (ref - x[0]) - Kd * x[1]
        return np.array([x[1], (tau_c + tau_pert(tt)) / J]), tau_c

    x = np.zeros(2)
    th = np.zeros_like(t)
    tau = np.zeros_like(t)
    for i in range(len(t)):
        th[i] = x[0]
        k1, tau[i] = deriv(t[i], x)
        if i + 1 < len(t):
            k2, _ = deriv(t[i] + dt / 2, x + dt / 2 * k1)
            k3, _ = deriv(t[i] + dt / 2, x + dt / 2 * k2)
            k4, _ = deriv(t[i] + dt, x + dt * k3)
            x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.degrees(th), tau


def indicadores(th_deg, t, ref_deg=THETA_REF_DEG, janela=None):
    """Mp (%), tr 10-90 % (s), ts 2 % (s, ou None se nao acomoda) e erro final (graus)."""
    if janela is None:
        janela = t[-1]
    m = t <= janela
    th, tt = th_deg[m], t[m]
    Mp = (th.max() - ref_deg) / ref_deg * 100.0
    i10 = np.argmax(th >= 0.1 * ref_deg)
    i90 = np.argmax(th >= 0.9 * ref_deg)
    tr = np.interp(0.9 * ref_deg, [th[i90 - 1], th[i90]], [tt[i90 - 1], tt[i90]]) \
        - np.interp(0.1 * ref_deg, [th[i10 - 1], th[i10]], [tt[i10 - 1], tt[i10]])
    fora = np.abs(th - ref_deg) > 0.02 * ref_deg
    ts = None if fora[-1] else tt[np.where(fora)[0][-1]]
    return Mp, tr, ts, abs(th[-1] - ref_deg)


def margem_de_fase_pd(Kp, Kd):
    """L(s) = 40(Kd s + Kp)/s^2. |L(jwc)| = 1  ->  wc^4 = 1600 (Kp^2 + Kd^2 wc^2)."""
    a, b = 1600.0 * Kd**2, 1600.0 * Kp**2
    wc = np.sqrt((a + np.sqrt(a**2 + 4.0 * b)) / 2.0)
    mf = 180.0 + np.degrees(np.angle(40.0 * (Kd * 1j * wc + Kp) / (1j * wc) ** 2))
    return wc, mf


# ----------------------------------------------------------------------------
# Item 5 - resposta da planta G(s)=40/s^2 ao degrau de torque (malha aberta)
# ----------------------------------------------------------------------------
def item5():
    print("== Item 5: planta em malha aberta, degrau de torque 0,05 N.m ==")
    t = np.linspace(0, 2, 500)
    tau0 = TAU_D
    theta = 0.5 * GANHO_PLANTA * tau0 * t**2          # rad
    omega = GANHO_PLANTA * tau0 * t                    # rad/s
    for tt in (1, 2):
        th = 0.5 * GANHO_PLANTA * tau0 * tt**2
        print("  theta(%d s) = %.3f rad = %.1f graus" % (tt, th, np.degrees(th)))

    fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    ax[0].plot(t, np.degrees(theta), lw=2)
    ax[0].set_ylabel(r"$\theta$ (graus)")
    ax[0].set_title(r"Resposta da planta $G(s)=40/s^2$ a um degrau de torque de 0,05 N$\cdot$m")
    ax[0].grid(True)
    ax[1].plot(t, np.degrees(omega), lw=2, color="tab:orange")
    ax[1].set_ylabel(r"$\omega = d\theta/dt$ (graus/s)")
    ax[1].set_xlabel("t (s)")
    ax[1].grid(True)
    plt.tight_layout()
    salva(fig, "fig_item5_degrau.png")


# ----------------------------------------------------------------------------
# Itens 6 e 7 - controlador P: equacao caracteristica e Routh-Hurwitz
# ----------------------------------------------------------------------------
def item7():
    print("== Itens 6 e 7: s^2 + 40K = 0 e criterio de Routh-Hurwitz ==")
    print("  coeficientes: 1 (s^2), 0 (s), 40K (termo independente)")
    print("  estabilidade assintotica exige todos positivos: 0 > 0 nunca se cumpre -> faixa de K vazia")
    Ks = [-0.5, 0.0, 0.5]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.axvline(0, color="k", lw=1)
    ax.axhline(0, color="k", lw=1)
    ax.axvspan(0, 6, color="tab:red", alpha=0.06)
    ax.axvspan(-6, 0, color="tab:green", alpha=0.06)
    cores = ["tab:red", "tab:green", "tab:blue"]
    for K, cor in zip(Ks, cores):
        raizes = np.roots([1.0, 0.0, 40.0 * K])
        print("  K = %5.2f -> polos %s" % (K, np.round(raizes, 3)))
        for r in raizes:
            ax.plot(r.real, r.imag, "x", ms=10, mew=2.5, color=cor)
        ax.plot([], [], "x", color=cor, mew=2.5, label="K = %g" % K)
    ax.set_xlim(-6, 6)
    ax.set_ylim(-7, 7)
    ax.set_xlabel(r"$\mathrm{Re}(s)$")
    ax.set_ylabel(r"$\mathrm{Im}(s)$")
    ax.set_title(r"Polos de malha fechada de $s^2+40K=0$")
    ax.text(-5.8, 6.2, "semiplano esquerdo\n(estável)", fontsize=8, va="top")
    ax.text(0.2, 6.2, "semiplano direito\n(instável)", fontsize=8, va="top")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    salva(fig, "fig_item7_polos.png")


# ----------------------------------------------------------------------------
# Item 9 - influencia de K sobre polos, omega_n, zeta e periodo
# ----------------------------------------------------------------------------
def item9():
    print("== Item 9: frequencia natural e amortecimento com K ==")
    Ks = [0.1, 0.4, 1.0]
    print("  %5s %12s %10s %12s" % ("K", "wn (rad/s)", "zeta", "periodo (s)"))
    for K in Ks:
        wn = np.sqrt(40.0 * K)
        zeta = 0.0                       # coeficiente de s e nulo
        print("  %5.2f %12.3f %10.3f %12.3f" % (K, wn, zeta, 2 * np.pi / wn))

    Kc = np.linspace(0.0, 1.0, 200)
    wn_c = np.sqrt(40.0 * Kc)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.axvspan(-1, 0, color="tab:green", alpha=0.06)
    ax.axvspan(0, 1, color="tab:red", alpha=0.06)
    ax.axhline(0, color="k", lw=1)
    ax.axvline(0, color="k", lw=1)
    ax.plot(np.zeros_like(wn_c), wn_c, color="tab:gray", lw=1.5, label=r"$K\in[0;1]$")
    ax.plot(np.zeros_like(wn_c), -wn_c, color="tab:gray", lw=1.5)
    for K, cor in zip(Ks, ["tab:blue", "tab:orange", "tab:purple"]):
        wn = np.sqrt(40.0 * K)
        ax.plot([0, 0], [wn, -wn], "x", ms=10, mew=2.5, color=cor, label="K = %g" % K)
        ax.annotate("K=%g\n$\\omega_n$=%.2f" % (K, wn), xy=(0, wn), xytext=(0.12, wn + 0.4),
                    fontsize=8, color=cor)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-8, 8)
    ax.set_xlabel(r"$\mathrm{Re}(s)$")
    ax.set_ylabel(r"$\mathrm{Im}(s)$  (rad/s)")
    ax.set_title(r"Polos de malha fechada com $K$ crescente ($\zeta=0$)")
    ax.text(-0.95, -7.6, "estável", fontsize=8, va="bottom", color="tab:green")
    ax.text(0.05, -7.6, "instável", fontsize=8, va="bottom", color="tab:red")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    salva(fig, "fig_item9_polos.png")


# ----------------------------------------------------------------------------
# Item 10 - limitacoes do proporcional: erro com perturbacao e saturacao
# ----------------------------------------------------------------------------
def item10():
    print("== Item 10: limitacoes do controlador P ==")
    for K in [0.1, 0.4, 1.0, 5.73]:
        e = TAU_D / K
        print("  K = %4.2f -> erro com perturbacao = %.4f rad = %.2f graus" % (K, e, np.degrees(e)))
    K_min = TAU_D / np.radians(0.5)
    K_max = TAU_MAX / THETA_REF
    print("  ganho minimo para erro <= 0,5 graus: K >= %.2f" % K_min)
    print("  ganho maximo sem saturar o torque (10 graus): K <= %.2f" % K_max)
    print("  faixa com erro e saturacao atendidos: %.2f <= K <= %.2f" % (K_min, K_max))


# ----------------------------------------------------------------------------
# Item 11 - LGR do controlador proporcional
# ----------------------------------------------------------------------------
def item11():
    print("== Item 11: LGR de 1 + K*40/s^2 = 0 ==")
    residuo = 0.0
    for K in np.linspace(0.0, 1.6, 400)[1:]:          # K = 0 leva ao polo na origem
        for s in np.roots([1.0, 0.0, 40.0 * K]):
            residuo = max(residuo, abs(1.0 + K * GANHO_PLANTA / s**2))
    print("  maior residuo |1 + K G(s)| sobre o LGR: %.2e" % residuo)
    print("  polos de malha aberta: s = 0 (duplo); ramos: 2; assintotas: +-90 graus; centroide: 0")

    # regiao desejada (item 15): sigma <= -2 e zeta >= 0,591
    ln_mp = np.log(0.10)
    zeta_min = -ln_mp / np.sqrt(np.pi**2 + ln_mp**2)
    beta = np.arccos(zeta_min)
    print("  regiao desejada: sigma <= -2 e zeta >= %.4f (setor de %.2f graus)" %
          (zeta_min, np.degrees(beta)))

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.axhline(0, color="k", lw=1)
    ax.axvline(0, color="k", lw=1)
    ax.axvspan(-7, 0, color="tab:green", alpha=0.05)
    ax.axvspan(0, 2, color="tab:red", alpha=0.07)
    xr = np.linspace(-7, -2, 100)
    ax.fill_between(xr, -np.abs(xr) * np.tan(beta), np.abs(xr) * np.tan(beta),
                    color="tab:green", alpha=0.3, label=r"região desejada")
    w_max = np.sqrt(40.0 * 1.6)
    ax.plot(np.zeros(400), np.linspace(-w_max, w_max, 400), color="tab:gray", lw=2,
            label="LGR (ramos sobre o eixo imaginário)")
    ax.plot([0], [0], "x", ms=14, mew=3, color="black", label="polo de malha aberta (s=0, duplo)")
    for K, cor in zip([0.1, 0.4, 1.0], ["tab:blue", "tab:orange", "tab:purple"]):
        w = np.sqrt(40.0 * K)
        ax.plot([0, 0], [w, -w], "o", ms=7, color=cor, label="K = %g" % K)
    ax.set_xlim(-7, 2)
    ax.set_ylim(-8, 8)
    ax.set_xlabel(r"$\mathrm{Re}(s)$ = $\sigma$ (s$^{-1}$)")
    ax.set_ylabel(r"$\mathrm{Im}(s)$ (rad/s)")
    ax.set_title(r"LGR de $1+K\,\dfrac{40}{s^2}=0$")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    salva(fig, "fig_item11_lgr.png")


# ----------------------------------------------------------------------------
# Itens 13 a 15 - resposta ao degrau de 10 graus com controlador P
# ----------------------------------------------------------------------------
def item13():
    print("== Itens 13 a 15: degrau de 10 graus com controlador P (sem perturbacao) ==")
    t = np.linspace(0.0, 5.0, 5001)
    Ks = [0.1, 0.4, 1.0]
    resultados = {}
    print("  %5s %9s %8s %8s %9s %12s" % ("K", "wn(rad/s)", "T (s)", "tr (s)", "Mp (%)", "ts"))
    for K in Ks:
        th, _ = simula(K, 0.0, t)
        wn = np.sqrt(40.0 * K)
        Mp, tr, ts, _ = indicadores(th, t)
        ts_txt = "inexistente" if ts is None else "%.2f s" % ts
        print("  %5.1f %9.3f %8.3f %8.3f %9.1f  %s" % (K, wn, 2 * np.pi / wn, tr, Mp, ts_txt))
        resultados[K] = th

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.axhline(THETA_REF_DEG, color="k", ls="--", lw=1.2, label=r"referência $\theta_{ref}=10^\circ$")
    ax.axhspan(0.98 * THETA_REF_DEG, 1.02 * THETA_REF_DEG, color="tab:green", alpha=0.2,
               label=r"faixa de acomodação ($\pm2\%$)")
    ax.axhline(1.1 * THETA_REF_DEG, color="tab:red", ls=":", lw=1.2,
               label=r"limite de sobressinal ($11^\circ$)")
    for K, cor in zip(Ks, ["tab:blue", "tab:green", "tab:red"]):
        ax.plot(t, resultados[K], color=cor, lw=2,
                label=r"$K=%g$ ($\omega_n=%.2f$ rad/s)" % (K, np.sqrt(40.0 * K)))
    ax.set_xlim(0, 5)
    ax.set_ylim(-1, 30)
    ax.set_xlabel("t (s)")
    ax.set_ylabel(r"$\theta$ (graus)")
    ax.set_title(r"Resposta ao degrau de $10^\circ$ com controlador P (sem perturbação)")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="upper right", fontsize=7.5, ncol=2)
    plt.tight_layout()
    salva(fig, "fig_item13_resposta.png")


# ----------------------------------------------------------------------------
# Itens 17 e 18 - controlador PD: sintonia por alocacao de polos
# ----------------------------------------------------------------------------
def item17():
    print("== Itens 17 e 18: PD, sintonia com zeta = 0,7 ==")
    zeta = 0.7
    t = np.linspace(0.0, 6.0, 12001)
    print("  %6s %8s %8s %8s %8s %8s %10s %9s" %
          ("wn", "Kp", "Kd", "tr(s)", "ts(s)", "Mp(%)", "|tau|max", "MF(gr)"))
    for wn in [3.5, 5.0, 8.0]:
        Kp = wn**2 / 40.0
        Kd = 2.0 * zeta * wn / 40.0
        th, tau = simula(Kp, Kd, t)
        Mp, tr, ts, _ = indicadores(th, t, janela=4.0)
        _, mf = margem_de_fase_pd(Kp, Kd)
        print("  %6.1f %8.4f %8.4f %8.3f %8.3f %8.2f %10.4f %9.1f" %
              (wn, Kp, Kd, tr, ts if ts else float("nan"), Mp, np.max(np.abs(tau)), mf))
    wn = 5.0
    Kp, Kd = wn**2 / 40.0, 2.0 * zeta * wn / 40.0
    print("  adotado: Kp = %.4f N.m/rad, Kd = %.4f N.m.s/rad" % (Kp, Kd))
    print("  polos de malha fechada:", np.round(np.roots([1.0, 40 * Kd, 40 * Kp]), 3))
    print("  zero se a derivada atuasse no erro: s = %.3f" % (-Kp / Kd))
    # comparacao: derivada sobre o erro (zero em -Kp/Kd) -> sobressinal acima de 10 %
    th, _ = simula(Kp, Kd, t)
    th_erro = th + (Kd / Kp) * np.gradient(th, t[1] - t[0])
    Mp_e, _, _, _ = indicadores(th_erro, t, janela=4.0)
    print("  derivada sobre o erro (mesmos ganhos): Mp = %.2f %%" % Mp_e)


# ----------------------------------------------------------------------------
# Item 19 - LGR do sistema compensado com PD
# ----------------------------------------------------------------------------
def item19():
    print("== Item 19: LGR do sistema compensado com PD ==")
    Kp, Kd = 0.625, 0.175
    z = Kp / Kd
    k_proj = 40.0 * Kd
    s_enc = -2.0 * z
    print("  z = Kp/Kd = %.4f; ponto de encontro s = %.4f (Kd = %.4f)" % (z, s_enc, 4 * z / 40))
    polos = np.roots([1.0, k_proj, k_proj * z])
    print("  projeto k = %.2f: polos %s; wn = %.3f; zeta = %.3f" %
          (k_proj, np.round(polos, 3), np.sqrt(k_proj * z), k_proj / (2 * np.sqrt(k_proj * z))))
    zeta_min = 0.5912
    k_faixa = max(4.0 * z * zeta_min**2, 4.0)
    print("  faixa de k na regiao desejada: %.3f <= k <= %.3f" % (k_faixa, 4 * z))

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.axhline(0, color="k", lw=1)
    ax.axvline(0, color="k", lw=1)
    ax.axvspan(-10, 0, color="tab:green", alpha=0.04)
    ax.axvspan(0, 1.5, color="tab:red", alpha=0.07)
    beta = np.arccos(zeta_min)
    xr = np.linspace(-10, -2, 100)
    ax.fill_between(xr, -np.abs(xr) * np.tan(beta), np.abs(xr) * np.tan(beta),
                    color="tab:green", alpha=0.25, label="região desejada")
    kc = np.linspace(0.0, 4 * z, 400)
    re = -kc / 2.0
    im = np.sqrt(np.maximum(4.0 * kc * z - kc**2, 0.0)) / 2.0
    ax.plot(re, im, color="tab:blue", lw=2, label="LGR do PD")
    ax.plot(re, -im, color="tab:blue", lw=2)
    kr = np.linspace(4 * z, 400.0, 2000)
    disc = np.sqrt(kr**2 - 4.0 * kr * z)
    ax.plot((-kr + disc) / 2.0, np.zeros_like(kr), color="tab:blue", lw=2)
    ax.plot((-kr - disc) / 2.0, np.zeros_like(kr), color="tab:blue", lw=2)
    ax.plot([0], [0], "x", ms=13, mew=3, color="black", label="polo duplo de MA (s=0)")
    ax.plot([-z], [0], "o", ms=9, mfc="white", mew=2, color="black", label="zero de MA (s=-Kp/Kd)")
    ax.plot([s_enc], [0], "s", ms=7, color="tab:gray", label="encontro dos ramos (s=-2z)")
    ax.plot(polos.real, polos.imag, "D", ms=9, color="tab:red",
            label="projeto (Kp=0,625; Kd=0,175)")
    ax.set_xlim(-10, 1.5)
    ax.set_ylim(-6, 6)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\mathrm{Re}(s)$ = $\sigma$ (s$^{-1}$)")
    ax.set_ylabel(r"$\mathrm{Im}(s)$ (rad/s)")
    ax.set_title(r"LGR do sistema compensado: $1+40K_d\,(s+z)/s^2=0$, $z=K_p/K_d$")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="upper left", fontsize=7.5)
    plt.tight_layout()
    salva(fig, "fig_item19_lgr_pd.png")


# ----------------------------------------------------------------------------
# Item 21 - diagrama de Bode e margens do PD
# ----------------------------------------------------------------------------
def item21():
    print("== Item 21: Bode da malha compensada com PD ==")
    Kp, Kd = 0.625, 0.175
    w = np.logspace(-2, 3, 20000)
    s = 1j * w
    Lw = 40.0 * (Kd * s + Kp) / s**2
    mag_db = 20.0 * np.log10(np.abs(Lw))
    fase_deg = np.degrees(np.unwrap(np.angle(Lw)))
    wc, mf = margem_de_fase_pd(Kp, Kd)
    cruza = np.where(np.diff(np.sign(fase_deg + 180.0)))[0]
    print("  fase de L: de %.2f a %.2f graus; cruzamentos de -180 graus: %d" %
          (fase_deg.min(), fase_deg.max(), len(cruza)))
    print("  margem de ganho: %s" % ("infinita (nao definida)" if len(cruza) == 0 else "definida"))
    print("  wc = %.4f rad/s; margem de fase = %.2f graus (requisito >= 45)" % (wc, mf))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.6), sharex=True)
    ax1.semilogx(w, mag_db, color="tab:blue", lw=2)
    ax1.axhline(0, color="k", lw=1)
    ax1.axvline(wc, color="tab:gray", ls="--", lw=1)
    ax1.plot([wc], [0], "o", color="tab:red", ms=7)
    ax1.annotate(r"$\omega_c=%.2f$ rad/s" % wc, xy=(wc, 0), xytext=(wc * 1.5, 25),
                 arrowprops=dict(arrowstyle="->", color="tab:gray"), fontsize=9)
    ax1.set_ylabel(r"$|L(j\omega)|$ (dB)")
    ax1.set_title(r"Diagrama de Bode de $L(s)=40\,(K_d s+K_p)/s^2$ com PD")
    ax1.grid(True, which="both", alpha=0.4)
    ax2.semilogx(w, fase_deg, color="tab:orange", lw=2)
    ax2.axhline(-180, color="k", lw=1, label=r"$-180^\circ$")
    ax2.axhline(-135, color="tab:green", ls=":", lw=1.5, label=r"$-135^\circ$ (MF = 45°)")
    ax2.axvline(wc, color="tab:gray", ls="--", lw=1)
    ax2.plot([wc], [-180 + mf], "o", color="tab:red", ms=7)
    ax2.annotate("MF = %.1f°" % mf, xy=(wc, -180 + mf), xytext=(wc * 1.6, -180 + mf - 40),
                 arrowprops=dict(arrowstyle="<->", color="tab:red"), fontsize=9, color="tab:red")
    ax2.set_xlabel(r"$\omega$ (rad/s)")
    ax2.set_ylabel("fase (graus)")
    ax2.set_ylim(-200, 0)
    ax2.grid(True, which="both", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    salva(fig, "fig_item21_bode.png")


# ----------------------------------------------------------------------------
# Itens 20, 22, 23 e 24 - PD: degrau, torque, perturbacao e limitacao
# ----------------------------------------------------------------------------
def item20_24():
    print("== Itens 20, 22, 23 e 24: PD (Kp = 0,625; Kd = 0,175) ==")
    Kp, Kd = 0.625, 0.175
    t = np.linspace(0.0, 14.0, 14001)

    # Item 20
    th_step, tau_step = simula(Kp, Kd, t)
    Mp, tr, ts, ess = indicadores(th_step, t, janela=4.0)
    print("  item 20: Mp = %.2f %%, tr = %.3f s, ts = %.3f s, erro = %.4f graus" % (Mp, tr, ts, ess))

    # Item 22
    tau_pico = np.max(np.abs(tau_step))
    f_base = MASSA * G_ACC / 4.0
    print("  item 22: tau inicial = %.4f N.m (limite %.3f N.m)" % (tau_pico, TAU_MAX))
    print("           empuxo por motor: %.3f +/- %.3f N -> [%.3f; %.3f] N (faixa 0 a 8 N)" %
          (f_base, tau_pico / (4 * L), f_base - tau_pico / (4 * L), f_base + tau_pico / (4 * L)))

    # Item 23
    th_d, tau_d_resp = simula(Kp, Kd, t, perturbacao=True)
    erro_pert = TAU_D / Kp
    print("  item 23: erro de regime = tau_d/Kp = %.4f rad = %.2f graus" % (erro_pert, np.degrees(erro_pert)))
    print("           angulo em regime = %.2f graus; pico = %.2f graus" %
          (THETA_REF_DEG + np.degrees(erro_pert), th_d.max()))
    print("           torque em regime com perturbacao = %.4f N.m (= -tau_d)" %
          tau_d_resp[(t > 9.5) & (t <= 10.0)][-1])

    # Item 24
    Kp_min = TAU_D / np.radians(0.5)
    wn_alt = np.sqrt(40.0 * Kp_min)
    Kd_alt = 2 * 0.7 * wn_alt / 40.0
    th_alt, tau_alt = simula(Kp_min, Kd_alt, t, perturbacao=True)
    erro_alt = abs(th_alt[(t > 9.9) & (t <= 10.0)][-1] - THETA_REF_DEG)
    print("  item 24: Kp minimo para erro <= 0,5 graus = %.2f N.m/rad" % Kp_min)
    print("           com Kp = %.2f: wn = %.2f rad/s, Kd = %.3f, torque inicial = %.3f N.m" %
          (Kp_min, wn_alt, Kd_alt, Kp_min * THETA_REF))
    print("           erro na simulacao com perturbacao = %.3f graus" % erro_alt)

    # Figura de tres paineis
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 8.4))
    ax[0].plot(t, th_step, color="tab:blue", lw=2, label="PD, degrau de 10°")
    ax[0].axhline(THETA_REF_DEG, color="k", ls="--", lw=1, label="referência")
    ax[0].axhspan(9.8, 10.2, color="tab:green", alpha=0.2, label="±2%")
    ax[0].set_xlim(0, 4)
    ax[0].set_ylabel(r"$\theta$ (graus)")
    ax[0].set_title("(a) Resposta ao degrau (item 20)")
    ax[0].grid(True, alpha=0.4)
    ax[0].legend(loc="lower right", fontsize=8)
    ax[1].plot(t, tau_step, color="tab:orange", lw=2)
    ax[1].axhline(TAU_MAX, color="tab:red", ls=":", lw=1.2, label="limite do item 3")
    ax[1].set_xlim(0, 4)
    ax[1].set_ylabel(r"$\tau_c$ (N$\cdot$m)")
    ax[1].set_title("(b) Torque de controle (item 22)")
    ax[1].grid(True, alpha=0.4)
    ax[1].legend(loc="upper right", fontsize=8)
    ax[2].plot(t, th_d, color="tab:blue", lw=2, label=r"PD, $K_p=0{,}625$")
    ax[2].plot(t, th_alt, color="tab:green", lw=1.5, ls="--",
               label=r"PD alternativo, $K_p=%.2f$" % Kp_min)
    ax[2].axhline(THETA_REF_DEG, color="k", ls="--", lw=1)
    ax[2].axvspan(4, 10, color="tab:red", alpha=0.07, label="perturbação 0,05 N·m")
    ax[2].set_xlabel("t (s)")
    ax[2].set_ylabel(r"$\theta$ (graus)")
    ax[2].set_title("(c) Rejeição da perturbação (itens 23 e 24)")
    ax[2].grid(True, alpha=0.4)
    ax[2].legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    salva(fig, "fig_item20_24_pd.png")


# ----------------------------------------------------------------------------
# Controlador PI: L(s) = (Kp + Ki/s) 40/s^2 = 40 (Kp s + Ki)/s^3
# Simulacao com estados (theta, omega, integral do erro); saturacao opcional do torque.
# ----------------------------------------------------------------------------
def simula_pid(Kp, Ki, Kd, t, perturbacao=False, ref=THETA_REF, sat=None, J_real=None):
    """PI (Kd = 0) ou PID com derivada sobre a medida: tau_c = Kp e + Ki int(e) - Kd dtheta/dt.
    Retorna theta (graus), torque comandado e torque aplicado (N.m).
    sat = limite simetrico do torque aplicado (None = sem limite). Sem anti-windup.
    J_real = inercia verdadeira da planta (para testar sensibilidade); padrao = J do projeto."""
    dt = t[1] - t[0]
    J_sim = J if J_real is None else J_real

    def deriv(tt, x):
        e = ref - x[0]
        cmd = Kp * e + Ki * x[2] - Kd * x[1]
        app = cmd if sat is None else np.clip(cmd, -sat, sat)
        tau_p = TAU_D if (perturbacao and 4.0 <= tt <= 10.0) else 0.0
        return np.array([x[1], (app + tau_p) / J_sim, e]), cmd, app

    x = np.zeros(3)
    th = np.zeros_like(t)
    cmd_h = np.zeros_like(t)
    app_h = np.zeros_like(t)
    for i in range(len(t)):
        th[i] = x[0]
        k1, cmd_h[i], app_h[i] = deriv(t[i], x)
        if i + 1 < len(t):
            k2, _, _ = deriv(t[i] + dt / 2, x + dt / 2 * k1)
            k3, _, _ = deriv(t[i] + dt / 2, x + dt / 2 * k2)
            k4, _, _ = deriv(t[i] + dt, x + dt * k3)
            x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.degrees(th), cmd_h, app_h


def tempo_ate(sinal, t, limite):
    """Primeiro instante em que |sinal| ultrapassa o limite (None se nunca ultrapassa)."""
    idx = np.where(np.abs(sinal) > limite)[0]
    return t[idx[0]] if len(idx) else None


# ----------------------------------------------------------------------------
# Itens 17 e 18 (PI) - funcoes de transferencia, Routh e tentativa de sintonia
# ----------------------------------------------------------------------------
def pi17():
    print("== Itens 17 e 18: PI ==")
    print("  C(s) = Kp + Ki/s = (Kp s + Ki)/s")
    print("  T(s) = 40 (Kp s + Ki) / (s^3 + 40 Kp s + 40 Ki)")
    print("  equacao caracteristica: s^3 + 0 s^2 + 40 Kp s + 40 Ki = 0")
    print("  Routh-Hurwitz (cubica s^3 + a2 s^2 + a1 s + a0):")
    print("    s^3 | 1        40 Kp")
    print("    s^2 | 0        40 Ki      <- a2 = 0")
    print("    s^1 | eps    (eps 40Kp - 40Ki)/eps -> -40Ki/eps (negativo)")
    print("    s^0 | 40 Ki")
    print("  condicao necessaria a2 a1 > a0: 0 > 40 Ki, falsa para todo Ki > 0")
    print("  -> duas trocas de sinal na 1a coluna: 2 polos no semiplano direito")

    # Alocacao de polos: polinomio desejado de 3a ordem com p real e par dominante
    print("  alocacao: (s+p)(s^2 + 2 zeta wn s + wn^2) tem coeficiente de s^2 = p + 2 zeta wn > 0,")
    print("            mas a equacao do PI tem coeficiente de s^2 igual a 0 -> nao ha solucao")

    # Varredura numerica de (Kp, Ki): menor valor da parte real maxima dos polos
    kps = np.logspace(-3, 2, 300)
    kis = np.logspace(-3, 2, 300)
    menor = np.inf
    for kp in kps:
        for ki in kis:
            menor = min(menor, np.max(np.roots([1.0, 0.0, 40 * kp, 40 * ki]).real))
    print("  varredura Kp, Ki em [0,001; 100]: menor parte real maxima = %.2e > 0" % menor)
    print("  (tende a zero apenas quando Ki -> 0, caso limite do P)")

    Kp, Ki = 0.625, 0.625
    print("  exemplo de tentativa (Kp = %.3f, Ki = %.3f, Ti = Kp/Ki = 1 s):" % (Kp, Ki))
    polos = np.roots([1.0, 0.0, 40 * Kp, 40 * Ki])
    for p in polos:
        print("    polo: %.4f %+.4fj" % (p.real, p.imag))
    print("  parte real maxima = %.4f > 0 -> instavel" % np.max(polos.real))


# ----------------------------------------------------------------------------
# Item 19 (PI) - LGR com k = 40 Kp e z = Ki/Kp
# ----------------------------------------------------------------------------
def pi19():
    print("== Item 19: LGR do sistema compensado com PI ==")
    Kp, Ki = 0.625, 0.625
    z = Ki / Kp
    k_proj = 40.0 * Kp
    print("  1 + k (s+z)/s^3 = 0  <=>  s^3 + k s + k z = 0, com k = 40 Kp, z = Ki/Kp = %.2f" % z)
    print("  assintotas: n - m = 2 -> +-90 graus, centroide em sigma = (0 + z)/2 = %.2f (semiplano direito)" % (z / 2))
    print("  trecho do eixo real no LGR: (-z, 0) = (-%.1f, 0); sem ponto de separacao para k > 0" % z)
    polos = np.roots([1.0, 0.0, k_proj, k_proj * z])
    print("  projeto k = %.2f: polos %s" % (k_proj, np.round(polos, 3)))

    ks = np.linspace(1e-3, 60.0, 1500)
    ramos = np.array([np.roots([1.0, 0.0, k, k * z]) for k in ks])
    print("  menor parte real maxima sobre o LGR (k > 0): %.4f > 0" % ramos.real.max(axis=1).min())

    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    ax.axvspan(0, 1.2, color="tab:red", alpha=0.07)
    ax.axvspan(-6, 0, color="tab:green", alpha=0.05)
    ax.axhline(0, color="k", lw=1)
    ax.axvline(0, color="k", lw=1)
    for j in range(3):
        ax.plot(ramos[:, j].real, ramos[:, j].imag, ".", ms=2.5, color="tab:blue")
    ax.plot(np.full(2, z / 2), [0, 6.0], "--", color="tab:gray", lw=1.2)
    ax.plot(np.full(2, z / 2), [0, -6.0], "--", color="tab:gray", lw=1.2, label=r"assíntotas ($\sigma_a=z/2$)")
    ax.plot([0], [0], "x", ms=13, mew=3, color="black", label="polo triplo de MA (s=0)")
    ax.plot([-z], [0], "o", ms=9, mfc="white", mew=2, color="black", label="zero de MA (s=-Ki/Kp)")
    ax.plot(polos.real, polos.imag, "D", ms=9, color="tab:red", label="polos do projeto (k = 25)")
    ax.set_xlim(-3, 2)
    ax.set_ylim(-8, 8)
    ax.set_xlabel(r"$\mathrm{Re}(s)$ = $\sigma$ (s$^{-1}$)")
    ax.set_ylabel(r"$\mathrm{Im}(s)$ (rad/s)")
    ax.set_title(r"LGR do PI: $s^3+40K_p\,s+40K_i=0$ com $K_i/K_p=1$")
    ax.text(-2.9, -7.5, "estável", fontsize=8, color="tab:green")
    ax.text(0.1, -7.5, "instável", fontsize=8, color="tab:red")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="upper left", fontsize=7.5)
    plt.tight_layout()
    salva(fig, "fig_item19_lgr_pi.png")


# ----------------------------------------------------------------------------
# Item 21 (PI) - Bode de malha aberta e margens (nao aplicaveis)
# ----------------------------------------------------------------------------
def pi21():
    print("== Item 21: Bode da malha compensada com PI ==")
    Kp, Ki = 0.625, 0.625
    w = np.logspace(-2, 3, 20000)
    Lw = 40.0 * (Kp * 1j * w + Ki) / (1j * w) ** 3
    mag_db = 20.0 * np.log10(np.abs(Lw))
    fase = np.degrees(np.angle(Lw))
    fase = np.where(fase > 0, fase - 360.0, fase)      # faixa de -270 a -180 graus
    print("  fase de L: de %.2f a %.2f graus (nunca cruza -180 em omega finito)" % (fase.min(), fase.max()))
    idx = np.argmin(np.abs(np.abs(Lw) - 1.0))
    wc = w[idx]
    mf = fase[idx] + 180.0                             # negativa: resultado formal
    print("  cruzamento de ganho: wc = %.3f rad/s; fase em wc = %.2f graus" % (wc, fase[idx]))
    print("  margem de fase formal = %.2f graus (negativa: nao aplicavel, malha instavel)" % mf)
    print("  margem de ganho: nao definida (fase tende a -180 so quando |L| -> 0)")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.6), sharex=True)
    ax1.semilogx(w, mag_db, color="tab:blue", lw=2)
    ax1.axhline(0, color="k", lw=1)
    ax1.axvline(wc, color="tab:gray", ls="--", lw=1)
    ax1.plot([wc], [0], "o", color="tab:red", ms=7)
    ax1.set_ylabel(r"$|L(j\omega)|$ (dB)")
    ax1.set_title(r"Diagrama de Bode de $L(s)=40\,(K_p s+K_i)/s^3$ com PI")
    ax1.grid(True, which="both", alpha=0.4)
    ax2.semilogx(w, fase, color="tab:orange", lw=2)
    ax2.axhline(-180, color="k", lw=1, label=r"$-180^\circ$")
    ax2.axvline(wc, color="tab:gray", ls="--", lw=1)
    ax2.plot([wc], [fase[idx]], "o", color="tab:red", ms=7)
    ax2.set_xlabel(r"$\omega$ (rad/s)")
    ax2.set_ylabel("fase (graus)")
    ax2.set_ylim(-285, -165)
    ax2.grid(True, which="both", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    salva(fig, "fig_item21_bode_pi.png")


# ----------------------------------------------------------------------------
# Itens 20, 22, 23 e 24 (PI) - degrau, torque, perturbacao e limitacao
# ----------------------------------------------------------------------------
def pi20_24():
    print("== Itens 20, 22, 23 e 24: PI (Kp = 0,625; Ki = 0,625) ==")
    Kp, Ki = 0.625, 0.625
    t = np.linspace(0.0, 14.0, 14001)
    th_lin, cmd_lin, _ = simula_pid(Kp, Ki, 0.0, t)
    th_sat, cmd_sat, app_sat = simula_pid(Kp, Ki, 0.0, t, sat=TAU_MAX)
    th_pert, _, _ = simula_pid(Kp, Ki, 0.0, t, perturbacao=True)

    print("  item 20: sem saturacao, |theta| passa de 90 graus em t = %.2f s; theta(14 s) = %.0f graus"
          % (tempo_ate(th_lin, t, 90.0), th_lin[-1]))
    print("           com saturacao (|tau| <= %.3f): |theta| passa de 90 graus em t = %.2f s; theta(14 s) = %.0f graus"
          % (TAU_MAX, tempo_ate(th_sat, t, 90.0), th_sat[-1]))
    print("           Mp, tr, ts e erro de regime: nao aplicaveis (sem regime estacionario)")
    print("  item 22: torque comandado sem limite: maximo %.2f N.m em 0 <= t <= 14 s" % np.max(np.abs(cmd_lin)))
    t_sat = t[np.where(np.abs(app_sat) >= TAU_MAX - 1e-9)[0][0]]
    print("           torque aplicado com saturacao: maximo %.3f N.m (= limite) a partir de t = %.2f s"
          % (np.max(np.abs(app_sat)), t_sat))
    print("  item 23: com perturbacao de 0,05 N.m (4 s a 10 s), |theta| passa de 90 graus em t = %.2f s"
          % tempo_ate(th_pert, t, 90.0))
    print("           erro de regime tau_d/Kp nao se aplica: o sistema nao tem regime estacionario")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True)
    ax1.plot(t, th_lin, color="tab:blue", lw=2, label="PI sem saturação")
    ax1.plot(t, th_sat, color="tab:purple", lw=1.5, ls="--", label=r"PI com saturação ($\pm2{,}943$ N$\cdot$m)")
    ax1.axhline(THETA_REF_DEG, color="k", ls="--", lw=1, label=r"referência $10^\circ$")
    ax1.set_ylim(-400, 400)
    ax1.set_ylabel(r"$\theta$ (graus)")
    ax1.set_title("(a) Resposta ao degrau de 10°: divergência (itens 20 e 24)")
    ax1.grid(True, alpha=0.4)
    ax1.legend(loc="upper left", fontsize=8)
    ax2.plot(t, cmd_lin, color="tab:orange", lw=2, label="torque comandado (sem limite)")
    ax2.plot(t, app_sat, color="tab:red", lw=1.5, ls="--", label="torque aplicado (com saturação)")
    ax2.axhline(TAU_MAX, color="k", ls=":", lw=1.2)
    ax2.axhline(-TAU_MAX, color="k", ls=":", lw=1.2, label=r"limite $\pm2{,}943$ N$\cdot$m")
    ax2.set_ylim(-25, 25)
    ax2.set_xlabel("t (s)")
    ax2.set_ylabel(r"$\tau_c$ (N$\cdot$m)")
    ax2.set_title("(b) Torque de controle (item 22)")
    ax2.grid(True, alpha=0.4)
    ax2.legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    salva(fig, "fig_item20_24_pi.png")


# ----------------------------------------------------------------------------
# Controlador PID (derivada sobre a medida): C(s) = Kp + Ki/s + Kd s
# Malha: 1 + 40 (Kd s^2 + Kp s + Ki)/s^3 = 0  ->  s^3 + 40Kd s^2 + 40Kp s + 40Ki = 0
# ----------------------------------------------------------------------------
PID_POLOS = (1.25, 13.5, 33.75)    # polos desejados (s+p1)(s+p2)(s+p3), item 18 (melhor da busca)
KP_MAX = TAU_MAX / THETA_REF       # maior Kp para o torque inicial Kp*0,1745 caber no limite
TORQUE_MAX_PID = 2.25              # referencia para o texto (valor medido no item 22)


def ganhos_pid(polos):
    """Compara s^3 + 40Kd s^2 + 40Kp s + 40Ki com (s+p1)(s+p2)(s+p3)."""
    p1, p2, p3 = polos
    Kd = (p1 + p2 + p3) / 40.0
    Kp = (p1 * p2 + p1 * p3 + p2 * p3) / 40.0
    Ki = p1 * p2 * p3 / 40.0
    return Kp, Ki, Kd


def margens_pid(Kp, Ki, Kd):
    """Frequencia de cruzamento, margem de fase e margem de ganho (dB, ou None) de
    L(s) = 40 (Kd s^2 + Kp s + Ki)/s^3. A fase comeca em -270 graus (tres integradores)."""
    w = np.logspace(-3, 3, 100000)
    s = 1j * w
    L = 40.0 * (Kd * s**2 + Kp * s + Ki) / s**3
    mag = np.abs(L)
    fase = np.degrees(np.unwrap(np.angle(L)))
    if fase[0] > 0:
        fase = fase - 360.0
    i = np.argmin(np.abs(mag - 1.0))
    mf = 180.0 + fase[i]
    cruz = np.where(np.diff(np.sign(fase + 180.0)) != 0)[0]
    mg_db = -20.0 * np.log10(mag[cruz[0]]) if len(cruz) else None
    return w[i], mf, mg_db


def metricas_pid(Kp, Ki, Kd, J_real=None):
    """Mp, tr, ts, erro e torque maximo do degrau de 10 graus (sem perturbacao)."""
    t = np.linspace(0.0, 6.0, 3001)
    th, tau, _ = simula_pid(Kp, Ki, Kd, t, J_real=J_real)
    Mp, tr, ts, ess = indicadores(th, t)
    return Mp, tr, ts, ess, np.max(np.abs(tau)), th, tau


def pid_busca():
    """Varredura de polos reais (s+a)(s+b)(s+c) que atendem aos requisitos de Mp, tr, ts, MF
    e torque. Retorna as sintonias viaveis ordenadas pela folga minima relativa aos limites."""
    cand = []
    for a in np.arange(0.5, 2.01, 0.25):
        for b in np.arange(10.0, 16.01, 0.5):
            for m in [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0]:
                c = m * b
                Kp, Ki, Kd = ganhos_pid((a, b, c))
                if Kp > KP_MAX:
                    continue
                Mp, tr, ts, ess, tau_max, _, _ = metricas_pid(Kp, Ki, Kd)
                if ts is None or Mp > 10 or tr > 0.8 or ts > 2:
                    continue
                _, mf, _ = margens_pid(Kp, Ki, Kd)
                if mf < 45:
                    continue
                folga = min(1 - Mp / 10, 1 - ts / 2, 1 - tr / 0.8, 1 - tau_max / TAU_MAX)
                cand.append((folga, (a, b, c), Kp, Ki, Kd, Mp, tr, ts, mf, tau_max))
    cand.sort(key=lambda r: -r[0])
    return cand


def pid17():
    print("== Itens 17 e 18: PID ==")
    print("  C(s) = Kp + Ki/s + Kd s ;  T(s) = 40 (Kp s + Ki)/(s^3 + 40 Kd s^2 + 40 Kp s + 40 Ki)")
    print("  Routh: 40Kd > 0, 40Kp > 0, 40Ki > 0 e (40Kd)(40Kp) > 40Ki, ou seja 40 Kd Kp > Ki")
    Kp, Ki, Kd = ganhos_pid(PID_POLOS)
    print("  alocacao (s+%.2f)(s+%.2f)(s+%.2f): Kp = %.4f, Ki = %.4f, Kd = %.4f" %
          (PID_POLOS + (Kp, Ki, Kd)))
    print("  Routh: 40 Kd Kp = %.2f > Ki = %.2f" % (40 * Kd * Kp, Ki))
    print("  polos de malha fechada:", np.round(np.roots([1.0, 40 * Kd, 40 * Kp, 40 * Ki]), 3))
    print("  zero da malha em -Ki/Kp = %.3f (proximo do polo lento -%.2f)" % (-Ki / Kp, PID_POLOS[0]))
    print("  busca de sintonias com polos reais (Kp <= %.2f):" % KP_MAX)
    cand = pid_busca()
    print("    %d sintonias atendem Mp<=10%%, tr<=0,8 s, ts<=2 s, MF>=45 e torque<=2,943 N.m" % len(cand))
    for r in cand[:3]:
        print("    polos %s: Kp=%.3f Ki=%.3f Kd=%.3f | Mp=%.2f%% tr=%.3f ts=%.3f MF=%.1f tau_max=%.3f folga=%.3f" %
              (np.round(r[1], 2), r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[0]))


def pid19():
    print("== Item 19: LGR do sistema compensado com PID ==")
    Kp, Ki, Kd = ganhos_pid(PID_POLOS)
    zeros = np.roots([Kd, Kp, Ki])
    print("  L(s) = 40 (Kd s^2 + Kp s + Ki)/s^3 : polos de MA = 0 (triplo); zeros de MA =", np.round(zeros, 3))
    print("  assintotas: n - m = 1 (180 graus); centroide = -soma dos zeros = %.3f" % (-zeros.sum().real))
    print("  faixa de estabilidade: alpha > Ki/(40 Kd Kp) = %.4f (sem limite superior)" % (Ki / (40 * Kd * Kp)))
    alphas = np.logspace(-3, 2.5, 1500)
    ramos = np.array([np.roots([1.0, 40 * a * Kd, 40 * a * Kp, 40 * a * Ki]) for a in alphas])
    print("  alpha = 1: polos", np.round(np.roots([1.0, 40 * Kd, 40 * Kp, 40 * Ki]), 3))

    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    ax.axhline(0, color="k", lw=1)
    ax.axvline(0, color="k", lw=1)
    ax.axvspan(-40, 0, color="tab:green", alpha=0.04)
    ax.axvspan(0, 3, color="tab:red", alpha=0.07)
    for j in range(3):
        ax.plot(ramos[:, j].real, ramos[:, j].imag, ".", ms=2, color="tab:blue")
    ax.plot([0], [0], "x", ms=13, mew=3, color="black", label="polo triplo de MA (s=0)")
    ax.plot(zeros.real, zeros.imag, "o", ms=9, mfc="white", mew=2, color="black", label="zeros de MA")
    ax.plot(np.roots([1.0, 40 * Kd, 40 * Kp, 40 * Ki]).real,
            np.roots([1.0, 40 * Kd, 40 * Kp, 40 * Ki]).imag,
            "D", ms=9, color="tab:red", label="polos do projeto (alpha = 1)")
    ax.set_xlim(-30, 3)
    ax.set_ylim(-30, 30)
    ax.set_xlabel(r"$\mathrm{Re}(s)$ = $\sigma$ (s$^{-1}$)")
    ax.set_ylabel(r"$\mathrm{Im}(s)$ (rad/s)")
    ax.set_title(r"LGR do PID: $1+\alpha\,40(K_d s^2+K_p s+K_i)/s^3=0$")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    salva(fig, "fig_item19_lgr_pid.png")


def pid21():
    print("== Item 21: Bode da malha compensada com PID ==")
    Kp, Ki, Kd = ganhos_pid(PID_POLOS)
    wc, mf, mg_db = margens_pid(Kp, Ki, Kd)
    w = np.logspace(-2, 3, 20000)
    s = 1j * w
    L = 40.0 * (Kd * s**2 + Kp * s + Ki) / s**3
    mag_db = 20.0 * np.log10(np.abs(L))
    fase = np.degrees(np.unwrap(np.angle(L)))
    if fase[0] > 0:
        fase = fase - 360.0
    print("  fase de L: de %.1f a %.1f graus" % (fase.min(), fase.max()))
    print("  wc = %.3f rad/s; margem de fase = %.2f graus" % (wc, mf))
    print("  margem de ganho:", "nao definida (fase nao cruza -180)" if mg_db is None else "%.2f dB" % mg_db)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.6), sharex=True)
    ax1.semilogx(w, mag_db, color="tab:blue", lw=2)
    ax1.axhline(0, color="k", lw=1)
    ax1.axvline(wc, color="tab:gray", ls="--", lw=1)
    ax1.plot([wc], [0], "o", color="tab:red", ms=7)
    ax1.set_ylabel(r"$|L(j\omega)|$ (dB)")
    ax1.set_title(r"Diagrama de Bode de $L(s)=40\,(K_d s^2+K_p s+K_i)/s^3$ com PID")
    ax1.grid(True, which="both", alpha=0.4)
    ax2.semilogx(w, fase, color="tab:orange", lw=2)
    ax2.axhline(-180, color="k", lw=1, label=r"$-180^\circ$")
    ax2.axvline(wc, color="tab:gray", ls="--", lw=1)
    ax2.plot([wc], [fase[np.argmin(np.abs(w - wc))]], "o", color="tab:red", ms=7)
    # cruzamento de fase de -180 graus (define a margem de ganho)
    cruz = np.where(np.diff(np.sign(fase + 180.0)) != 0)[0]
    if len(cruz):
        wg = w[cruz[0]]
        ax1.plot([wg], [mag_db[cruz[0]]], "s", color="tab:green", ms=7)
        ax2.plot([wg], [-180.0], "s", color="tab:green", ms=7,
                 label="cruzamento de -180 (MG = %.2f dB)" % mg_db)
        ax2.axvline(wg, color="tab:green", ls=":", lw=1)
    ax2.set_xlabel(r"$\omega$ (rad/s)")
    ax2.set_ylabel("fase (graus)")
    ax2.grid(True, which="both", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    salva(fig, "fig_item21_bode_pid.png")


def pid20():
    print("== Itens 20 e 22: PID (degrau de 10 graus) ==")
    Kp, Ki, Kd = ganhos_pid(PID_POLOS)
    Mp, tr, ts, ess, tau_max, th, tau = metricas_pid(Kp, Ki, Kd)
    t = np.linspace(0.0, 6.0, 3001)
    print("  item 20: Mp = %.2f %%, tr = %.3f s, ts = %.3f s, erro de regime = %.4f graus" % (Mp, tr, ts, ess))
    f_base = MASSA * G_ACC / 4.0
    print("  item 22: torque maximo = %.3f N.m em t = %.2f s (limite %.3f N.m; folga %.0f %%)" %
          (tau_max, t[np.argmax(np.abs(tau))], TAU_MAX, 100 * (1 - tau_max / TAU_MAX)))
    print("           empuxo por motor: [%.3f; %.3f] N (faixa 0 a 8 N)" %
          (f_base - tau_max / (4 * L), f_base + tau_max / (4 * L)))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True)
    ax1.plot(t, th, color="tab:blue", lw=2, label="PID")
    ax1.axhline(THETA_REF_DEG, color="k", ls="--", lw=1, label=r"referência $10^\circ$")
    ax1.axhspan(9.8, 10.2, color="tab:green", alpha=0.2, label=r"faixa de $\pm2\%$")
    ax1.set_ylabel(r"$\theta$ (graus)")
    ax1.set_title("(a) Resposta ao degrau de 10° (item 20)")
    ax1.grid(True, alpha=0.4)
    ax1.legend(loc="lower right", fontsize=8)
    ax2.plot(t, tau, color="tab:orange", lw=2, label=r"$\tau_c$ do PID")
    ax2.axhline(TAU_MAX, color="tab:red", ls=":", lw=1.2, label=r"limite $\pm2{,}943$ N$\cdot$m")
    ax2.axhline(-TAU_MAX, color="tab:red", ls=":", lw=1.2)
    ax2.set_xlabel("t (s)")
    ax2.set_ylabel(r"$\tau_c$ (N$\cdot$m)")
    ax2.set_title("(b) Torque de controle (item 22)")
    ax2.grid(True, alpha=0.4)
    ax2.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    salva(fig, "fig_item20_22_pid.png")


def pid23():
    print("== Item 23: PID com perturbacao de 0,05 N.m de t = 4 s a t = 10 s ==")
    Kp, Ki, Kd = ganhos_pid(PID_POLOS)
    print("  Theta/Td = 40 s/(s^3 + 40 Kd s^2 + 40 Kp s + 40 Ki); erro de regime = 0 (integral, malha estavel)")
    t = np.linspace(0.0, 14.0, 14001)
    th, tau, _ = simula_pid(Kp, Ki, Kd, t, perturbacao=True)
    janela = (t >= 4.0) & (t <= 10.0)
    desvio = th[janela].max() - THETA_REF_DEG
    print("  desvio maximo durante a perturbacao: %.3f graus (instante t = %.2f s)" %
          (desvio, t[janela][np.argmax(th[janela])]))
    print("  angulo em t = 9,99 s: %.4f graus; em t = 14 s: %.4f graus" %
          (th[np.argmin(np.abs(t - 9.99))], th[-1]))
    print("  torque em t = 9,99 s: %.4f N.m (deve tender a -tau_d = -0,05)" % tau[np.argmin(np.abs(t - 9.99))])
    apos = (t > 10.0) & (np.abs(th - THETA_REF_DEG) > 0.02 * THETA_REF_DEG)
    if apos.any():
        print("  apos t = 10 s, o angulo sai da faixa de 2 %% ate t = %.2f s" % t[np.where(apos)[0][-1]])
    else:
        print("  apos t = 10 s, o angulo nao sai da faixa de 2 % (0,2 graus)")


def limite_par_dominante():
    """Sintonias com par dominante (s^2 + 2 zeta w s + w^2) e polo real: menor Mp obtido."""
    t = np.linspace(0.0, 6.0, 3001)
    for zeta in [0.7, 0.8, 0.9, 1.0]:
        melhor = None
        for w in np.arange(4.0, 12.01, 1.0):
            for f in np.logspace(-1, 1.5, 15):
                P = f * w
                Kd = (P + 2 * zeta * w) / 40.0
                Kp = (w**2 + 2 * P * zeta * w) / 40.0
                Ki = P * w**2 / 40.0
                th, _, _ = simula_pid(Kp, Ki, Kd, t)
                Mp, tr, ts, _ = indicadores(th, t)
                if melhor is None or Mp < melhor[0]:
                    melhor = (Mp, w, P, ts)
        print("  zeta = %.1f: menor Mp = %.2f %% (w = %.1f, polo real = %.2f, ts = %s)" %
              (zeta, melhor[0], melhor[1], melhor[2], "%.2f s" % melhor[3] if melhor[3] is not None else "n/a"))


def pid24():
    print("== Item 24: limitacoes e robustez do PID ==")
    print("  (a) par dominante com zeta <= 1 e polo real (sem limite de torque):")
    limite_par_dominante()
    Kp, Ki, Kd = ganhos_pid(PID_POLOS)
    print("  (b) sensibilidade a erro na inercia (J real = J (1 + delta)):")
    for delta in [-0.10, -0.05, 0.0, 0.05, 0.10]:
        Mp, tr, ts, ess, tau_max, _, _ = metricas_pid(Kp, Ki, Kd, J_real=J * (1 + delta))
        print("      delta = %+.2f: Mp = %6.2f %%, tr = %.3f s, ts = %s, torque max = %.3f N.m" %
              (delta, Mp, tr, "%.2f s" % ts if ts is not None else "n/a", tau_max))
    print("  (c) saturacao: torque maximo = %.3f N.m < %.3f N.m; a saturacao nao atua na manobra" %
          (metricas_pid(Kp, Ki, Kd)[4], TAU_MAX))


def pid25():
    print("== Item 25: tabela comparativa (P, PD, PI, PID) ==")
    K_P = 5.73
    t = np.linspace(0.0, 14.0, 14001)
    th_p, tau_p = simula(K_P, 0.0, t)
    Mp_p, tr_p, ts_p, _ = indicadores(th_p, t)
    print("  P (K = %.2f): Mp = %.1f %%, tr = %.3f s, ts = %s, erro de regime = nao se aplica, "
          "torque max = %.3f N.m, MF = 0 graus e MG = 0 dB (malha marginal)" %
          (K_P, Mp_p, tr_p, "n/a", np.max(np.abs(tau_p))))
    Kp, Kd = 0.625, 0.175
    th_d, tau_d = simula(Kp, Kd, t)
    Mp_d, tr_d, ts_d, ess_d = indicadores(th_d, t, janela=4.0)
    print("  PD: Mp = %.2f %%, tr = %.3f s, ts = %.3f s, erro = %.4f graus, torque max = %.3f N.m, MF = 65,2 graus" %
          (Mp_d, tr_d, ts_d, ess_d, np.max(np.abs(tau_d))))
    print("  PI: divergente; metricas nao aplicaveis; torque max = limite (saturado)")
    Kp, Ki, Kd = ganhos_pid(PID_POLOS)
    Mp, tr, ts, ess, tau_max, _, _ = metricas_pid(Kp, Ki, Kd)
    wc, mf, mg_db = margens_pid(Kp, Ki, Kd)
    print("  PID: Mp = %.2f %%, tr = %.3f s, ts = %.3f s, erro = %.4f graus, torque max = %.3f N.m, "
          "MF = %.1f graus, MG = %s" % (Mp, tr, ts, ess, tau_max, mf,
                                       "nao definida" if mg_db is None else "%.2f dB" % mg_db))


def pid26():
    print("== Item 26: respostas dos controladores em um mesmo grafico ==")
    t = np.linspace(0.0, 8.0, 8001)
    th_p, _ = simula(5.73, 0.0, t)
    th_d, _ = simula(0.625, 0.175, t)
    th_i, _, _ = simula_pid(0.625, 0.625, 0.0, t)
    Kp, Ki, Kd = ganhos_pid(PID_POLOS)
    th_pid, _, _ = simula_pid(Kp, Ki, Kd, t)
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.axhline(THETA_REF_DEG, color="k", ls="--", lw=1.2, label=r"referência $10^\circ$")
    ax.axhspan(9.8, 10.2, color="tab:green", alpha=0.12, label=r"faixa de $\pm2\%$")
    ax.plot(t, th_p, color="tab:gray", lw=1.8, label=r"P ($K=5{,}73$)")
    ax.plot(t, th_d, color="tab:blue", lw=2, label=r"PD ($K_p=0{,}625$; $K_d=0{,}175$)")
    ax.plot(t, np.clip(th_i, -20, 60), color="tab:purple", lw=1.5, ls="--",
            label="PI (diverge; fora da escala a partir de 4,9 s)")
    ax.plot(t, th_pid, color="tab:red", lw=2, label="PID (alocação de polos)")
    ax.set_xlim(0, 8)
    ax.set_ylim(-20, 60)
    ax.set_xlabel("t (s)")
    ax.set_ylabel(r"$\theta$ (graus)")
    ax.set_title(r"Resposta ao degrau de $10^\circ$: P, PD, PI e PID")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="upper right", fontsize=7.5)
    plt.tight_layout()
    salva(fig, "fig_item26_comparacao.png")


def pid27():
    print("== Item 27: comportamento diante da perturbacao (0,05 N.m de 4 s a 10 s) ==")
    t = np.linspace(0.0, 14.0, 14001)
    th_p, _ = simula(5.73, 0.0, t, perturbacao=True)
    th_d, _ = simula(0.625, 0.175, t, perturbacao=True)
    th_i, _, _ = simula_pid(0.625, 0.625, 0.0, t, perturbacao=True)
    Kp, Ki, Kd = ganhos_pid(PID_POLOS)
    th_pid, _, _ = simula_pid(Kp, Ki, Kd, t, perturbacao=True)
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.axvspan(4, 10, color="tab:red", alpha=0.07, label="perturbação 0,05 N·m")
    ax.axhline(THETA_REF_DEG, color="k", ls="--", lw=1.2, label=r"referência $10^\circ$")
    ax.plot(t, th_p, color="tab:gray", lw=1.8, label=r"P ($K=5{,}73$)")
    ax.plot(t, th_d, color="tab:blue", lw=2, label="PD")
    ax.plot(t, np.clip(th_i, -20, 60), color="tab:purple", lw=1.5, ls="--", label="PI (diverge)")
    ax.plot(t, th_pid, color="tab:red", lw=2, label="PID")
    ax.set_xlim(0, 14)
    ax.set_ylim(-20, 60)
    ax.set_xlabel("t (s)")
    ax.set_ylabel(r"$\theta$ (graus)")
    ax.set_title("Resposta com perturbação de 0,05 N·m entre 4 s e 10 s")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="upper right", fontsize=7.5)
    plt.tight_layout()
    salva(fig, "fig_item27_perturbacao.png")
    janela = (t >= 4) & (t <= 10)
    print("  P    oscila entre %.2f e %.2f graus em 4-10 s (sem regime; erro medio = tau_d/K = 0,5 graus)" %
          (th_p[janela].min(), th_p[janela].max()))
    for nome, th in [("PD", th_d), ("PID", th_pid)]:
        print("  %-4s desvio maximo em 4-10 s = %.3f graus; angulo em 9,99 s = %.3f graus" %
              (nome, th[janela].max() - THETA_REF_DEG, th[np.argmin(np.abs(t - 9.99))]))


# ----------------------------------------------------------------------------
# Execucao
# ----------------------------------------------------------------------------
ITENS = {
    "5": item5,
    "7": item7,
    "9": item9,
    "10": item10,
    "11": item11,
    "13": item13,
    "17": item17,
    "19": item19,
    "20": item20_24,
    "21": item21,
    "pi17": pi17,
    "pi19": pi19,
    "pi20": pi20_24,
    "pi21": pi21,
    "pid17": pid17,
    "pid19": pid19,
    "pid20": pid20,
    "pid21": pid21,
    "pid23": pid23,
    "pid24": pid24,
    "pid25": pid25,
    "pid26": pid26,
    "pid27": pid27,
}

if __name__ == "__main__":
    escolhidos = sys.argv[1:] or list(ITENS)
    for chave in escolhidos:
        ITENS[chave]()
        print()
