"""Cálculo de eixos (DIN 743) e rolamentos (ISO 281 / ISO/TS 16281 simplificada).

Executar:  streamlit run app.py
Dependências: streamlit numpy pandas matplotlib
Unidades: mm, N, N·mm, MPa (exceto onde indicado).
ATENÇÃO: coeficientes escritos de memória; validar contra as normas antes de uso real.
"""
import math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Eixos e Rolamentos", layout="wide")
lg = math.log10


# ======================= VIGA (2 apoios, 2 planos) =======================
def reactions(xa, xb, loads, k):
    """Reações (força do apoio sobre o eixo). k=1 -> Fy, k=2 -> Fz."""
    F = sum(l[k] for l in loads)
    Rb = -sum(l[k] * (l[0] - xa) for l in loads) / (xb - xa)
    return -F - Rb, Rb


def moment(x, xa, xb, Ra, Rb, loads, k):
    pts = [(xa, Ra), (xb, Rb)] + [(l[0], l[k]) for l in loads]
    return sum(F * np.maximum(x - xi, 0.0) for xi, F in pts)


# ============================== DIN 743 ==================================
def din743(d, D, r, sB, sS, ad, deff, Rz, KV, a_s, a_t, Mb, T, Ta, case, K2F, gF):
    K1 = min(1.0, 1 - 0.7686 * ad * lg(deff / 7.5) / lg(20)) if deff > 7.5 else 1.0
    K2 = 1 - 0.2 * lg(d / 7.5) / lg(20) if d > 7.5 else 1.0
    sBe, sSe = K1 * sB, K1 * sS
    sbW, ttW = 0.5 * sBe, 0.3 * sBe                       # limites do material
    if r > 0 and D > d:                                   # ressalto com raio
        t = (D - d) / 2
        phi = 1 / (4 * math.sqrt(t / r) + 2)
        Gs, Gt = 2.3 * (1 + phi) / r, 1.15 * (1 + phi) / r
        sup = lambda G: 1 + math.sqrt(G) * 10 ** (-(0.33 + sSe / 712))
        bs, bt = a_s / sup(Gs), a_t / sup(Gt)
    else:
        bs = bt = 1.0
    KFs = 1 - 0.22 * lg(max(Rz, 1.0)) * (lg(sBe / 20) - 1)
    KFt = 0.575 * KFs + 0.425
    Ks = (bs / K2 + 1 / KFs - 1) / KV
    Kt = (bt / K2 + 1 / KFt - 1) / KV
    sWK, tWK = sbW / Ks, ttW / Kt
    psi_s, psi_t = sWK / (2 * sBe - sWK), tWK / (2 * sBe - tWK)
    W, Wt = math.pi * d ** 3 / 32, math.pi * d ** 3 / 16
    sba = Mb / W                                          # flexão alternada (eixo girante)
    tm, ta = T * 1e3 / Wt, Ta * 1e3 / Wt
    smv = math.sqrt(3) * tm                               # tensão média equivalente
    tmv = smv / math.sqrt(3)

    def adk(WK, psi, mv, av):
        if case == 1 or av < 1e-9:
            return WK - psi * mv
        return WK / (1 + psi * mv / av)                   # caso 2: razão constante

    sADK, tADK = adk(sWK, psi_s, smv, sba), adk(tWK, psi_t, tmv, ta)
    Ss = sADK / sba if sba > 0 else math.inf
    St = tADK / ta if ta > 0 else math.inf
    S = 1 / math.sqrt((1 / Ss) ** 2 + (1 / St) ** 2) if (sba > 0 or ta > 0) else math.inf
    sv_max = math.sqrt(sba ** 2 + 3 * (tm + ta) ** 2)
    SF = K2F * gF * sSe / sv_max if sv_max > 0 else math.inf
    return dict(K1=K1, K2=K2, beta_s=bs, beta_t=bt, K_s=Ks, K_t=Kt, KF_s=KFs,
                sigma_bWK=sWK, tau_tWK=tWK, psi_s=psi_s, psi_t=psi_t,
                sigma_ba=sba, tau_m=tm, tau_a=ta, sigma_ADK=sADK, tau_ADK=tADK,
                S_fadiga=S, S_estatico=SF)


# ===================== ROLAMENTOS: ISO 281 / TS 16281 ====================
def a_iso(kappa, x, roller):
    """a_ISO (ISO 281:2007), x = e_C*Cu/P. Coeficientes: validar na norma."""
    k = min(max(kappa, 0.1), 4.0)
    c0, c1, c2 = (1.5859, 1.2348, 1.3993) if roller else (2.5671, 1.9987, 2.2649)
    if k < 0.4:
        c = c0 - c2 / k ** 0.054381
    elif k < 1:
        c = c0 - c1 / k ** 0.19087
    else:
        c = c0 - c1 / k ** 0.071739
    e1, e2 = (1 / 1.5, 0.4) if roller else (0.83, 1 / 3)
    base = 1 - max(c, 0) ** e1 * x ** e2
    return 50.0 if base <= 0 else min(0.1 * base ** -9.185, 50.0)


def load_dist(Fr, Gr, Z, Dw, Lwe, roller):
    """Distribuição radial de carga (Palmgren p/ rigidez de contato). Gr em mm."""
    Q = (lambda dl: (dl * Lwe ** 0.8 / 7.7e-5) ** (1 / 0.9)) if roller else \
        (lambda dl: (dl / 4.36e-4) ** 1.5 * Dw ** 0.5)
    psi = 2 * np.pi * np.arange(Z) / Z
    q = lambda dr: Q(np.maximum(dr * np.cos(psi) - Gr / 2, 0.0))
    force = lambda dr: float(np.sum(q(dr) * np.cos(psi)))
    lo, hi = max(Gr / 2, 0.0), max(Gr / 2, 0.0) + 1e-3
    while force(hi) < Fr:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if force(mid) < Fr else (lo, mid)
    return psi, q((lo + hi) / 2)


def bearing_block(label, Fr0, Fa0, key):
    st.subheader(label)
    roller = st.selectbox("Tipo", ["Esferas", "Rolos"], key=key + "t") == "Rolos"
    p = 10 / 3 if roller else 3
    c1, c2 = st.columns(2)
    Fr = c1.number_input("Fr [N]", 0.0, value=float(round(Fr0, 1)), key=f"{key}fr{round(Fr0)}")
    Fa = c2.number_input("Fa [N]", 0.0, value=float(Fa0), key=key + "fa")
    X = c1.number_input("X", 0.0, 2.0, 1.0, key=key + "x")
    Y = c2.number_input("Y", 0.0, 5.0, 0.0, key=key + "y")
    C = c1.number_input("C [kN]", 0.1, value=30.0, key=key + "c") * 1e3
    Cu = c2.number_input("Cu [kN]", 0.0, value=1.2, key=key + "cu") * 1e3
    n = c1.number_input("n [rpm]", 1.0, value=1500.0, key=key + "n")
    dm = c2.number_input("dm = (d+D)/2 [mm]", 5.0, value=60.0, key=key + "dm")
    nu = c1.number_input("ν operação [mm²/s]", 1.0, value=40.0, key=key + "nu")
    ec = c2.number_input("e_C (contaminação)", 0.0, 1.0, 0.6, key=key + "ec")
    rel = c1.selectbox("Confiabilidade", ["90%", "95%", "96%", "97%", "98%", "99%"], key=key + "rel")
    a1 = dict(zip(["90%", "95%", "96%", "97%", "98%", "99%"], [1, .64, .55, .47, .37, .25]))[rel]
    with st.expander("Geometria interna (distribuição de carga, TS 16281 simplificada)"):
        Z = int(st.number_input("Nº de elementos Z", 5, 40, 9, key=key + "z"))
        Dw = st.number_input("Dw [mm]", 1.0, value=9.5, key=key + "dw")
        Lwe = st.number_input("Lwe (rolos) [mm]", 1.0, value=9.0, key=key + "lw")
        Gr = st.number_input("Folga radial Gr [µm]", -50.0, 200.0, 15.0, key=key + "gr") / 1000

    P = X * Fr + Y * Fa
    L10 = (C / P) ** p if P > 0 else math.inf
    nu1 = (45000 * n ** -0.83 if n < 1000 else 4500 * n ** -0.5) * dm ** -0.5
    kappa = nu / nu1
    ai = a_iso(kappa, ec * Cu / P, roller) if P > 0 else 50.0
    Lnm = a1 * ai * L10

    corr, Qmax_ratio = 1.0, None
    if Fr > 0:
        psi, Q = load_dist(Fr, Gr, Z, Dw, Lwe, roller)
        _, Q0 = load_dist(Fr, 0.0, Z, Dw, Lwe, roller)
        qe = lambda q: (np.sum(q ** p) / Z) ** (1 / p)
        corr = (qe(Q0) / qe(Q)) ** p                      # vida relativa à folga nula
        Qmax_ratio = Q.max() * Z / Fr
        fig, ax = plt.subplots(figsize=(5, 2.2))
        ax.bar(np.degrees(psi), Q, width=360 / Z * 0.8)
        ax.set_xlabel("Posição angular ψ [°]"); ax.set_ylabel("Q [N]")
        st.pyplot(fig)
    Lh = lambda L: 1e6 * L / (60 * n)
    m = st.columns(3)
    m[0].metric("P [N]", f"{P:,.0f}")
    m[1].metric("L10 [h]", f"{Lh(L10):,.0f}")
    m[2].metric("κ / a_ISO", f"{kappa:.2f} / {ai:.2f}")
    m = st.columns(3)
    m[0].metric("Lnm [h]", f"{Lh(Lnm):,.0f}")
    m[1].metric("Fator de folga (TS 16281)", f"{corr:.2f}")
    m[2].metric("Lnm c/ folga [h]", f"{Lh(Lnm * corr):,.0f}")
    if Qmax_ratio:
        st.caption(f"Q_max·Z/Fr = {Qmax_ratio:.2f}")


# ================================= UI ====================================
st.title("Eixos e Rolamentos — DIN 743 / ISO 281 / ISO/TS 16281")
tab1, tab2, tab3 = st.tabs(["Eixo (DIN 743)", "Rolamentos", "Premissas"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        L = st.number_input("Comprimento L [mm]", 50.0, 5000.0, 400.0)
        xa = st.number_input("Posição do apoio A [mm]", 0.0, L, 50.0)
        xb = st.number_input("Posição do apoio B [mm]", 0.0, L, 350.0)
        T = st.number_input("Torque médio T [N·m]", 0.0, value=200.0)
        Ta = st.number_input("Amplitude de torque Ta [N·m]", 0.0, value=0.0)
    with c2:
        st.caption("Cargas pontuais (Fy, Fz no sistema fixo)")
        df = st.data_editor(pd.DataFrame({"x [mm]": [200.0], "Fy [N]": [3000.0], "Fz [N]": [1000.0]}),
                            num_rows="dynamic", use_container_width=True)
    if xb <= xa:
        st.error("xB deve ser maior que xA."); st.stop()
    loads = df.dropna().values.tolist()
    (Ray, Rby), (Raz, Rbz) = reactions(xa, xb, loads, 1), reactions(xa, xb, loads, 2)
    xs = np.linspace(0, L, 400)
    My = moment(xs, xa, xb, Ray, Rby, loads, 1)
    Mz = moment(xs, xa, xb, Raz, Rbz, loads, 2)
    Mr = np.hypot(My, Mz) / 1e3
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.plot(xs, Mr); ax.fill_between(xs, Mr, alpha=.2)
    ax.set_xlabel("x [mm]"); ax.set_ylabel("M resultante [N·m]"); ax.grid(alpha=.3)
    st.pyplot(fig)
    FrA, FrB = math.hypot(Ray, Raz), math.hypot(Rby, Rbz)
    st.session_state["FrA"], st.session_state["FrB"] = FrA, FrB
    st.info(f"Reações radiais: A = {FrA:,.0f} N | B = {FrB:,.0f} N")

    st.markdown("### Seção crítica (ressalto)")
    c1, c2, c3 = st.columns(3)
    x_s = c1.number_input("Posição x da seção [mm]", 0.0, L, 200.0)
    d = c1.number_input("d (menor) [mm]", 5.0, value=40.0)
    D = c1.number_input("D (maior) [mm]", 5.0, value=48.0)
    r = c1.number_input("Raio r [mm]", 0.0, value=2.0)
    sB = c2.number_input("σB(dB) [MPa]", 200.0, value=800.0)
    sS = c2.number_input("σS(dB) [MPa]", 100.0, value=550.0)
    deff = c2.number_input("d_eff tecnológico [mm]", 1.0, value=40.0)
    ad = c2.number_input("a_d (0,3 aço s/ cementação)", 0.0, 1.0, 0.3)
    a_s = c3.number_input("α_σ flexão (DIN 743-2)", 1.0, 5.0, 1.9)
    a_t = c3.number_input("α_τ torção (DIN 743-2)", 1.0, 5.0, 1.5)
    Rz = c3.number_input("Rz [µm]", 1.0, value=10.0)
    KV = c3.number_input("K_V (trat. superficial)", 1.0, 3.0, 1.0)
    case = st.radio("Caso de carregamento", [1, 2], horizontal=True,
                    format_func=lambda c: "1 – σm constante" if c == 1 else "2 – razão σm/σa constante")
    Smin = st.number_input("S_min requerido", 1.0, 3.0, 1.2)
    Mb = float(np.hypot(moment(x_s, xa, xb, Ray, Rby, loads, 1), moment(x_s, xa, xb, Raz, Rbz, loads, 2)))
    R = din743(d, D, r, sB, sS, ad, deff, Rz, KV, a_s, a_t, Mb, T, Ta, case, 1.2, 1.1)
    m = st.columns(3)
    m[0].metric("Mb na seção [N·m]", f"{Mb / 1e3:,.1f}")
    m[1].metric("S fadiga", f"{R['S_fadiga']:.2f}")
    m[2].metric("S estático", f"{R['S_estatico']:.2f}")
    (st.success if min(R["S_fadiga"], R["S_estatico"]) >= Smin else st.error)(
        "Aprovado" if min(R["S_fadiga"], R["S_estatico"]) >= Smin else "Reprovado")
    with st.expander("Detalhes"):
        st.dataframe(pd.DataFrame(R, index=["valor"]).T)

with tab2:
    cA, cB = st.columns(2)
    with cA:
        bearing_block("Rolamento A", st.session_state.get("FrA", 0.0), 0.0, "A")
    with cB:
        bearing_block("Rolamento B", st.session_state.get("FrB", 0.0), 0.0, "B")

with tab3:
    st.markdown("""
**Limitações desta versão**
- **DIN 743**: só ressalto com raio ou seção lisa; eixo maciço; flexão alternada (eixo girante), torque médio + alternado; sem força axial/cisalhamento. α_σ e α_τ são entradas (usar DIN 743-2 ou Peterson). Casos de carga 1 e 2.
- **ISO/TS 16281**: modelo radial simplificado (rigidez de Palmgren, folga radial, sem momento, sem carga axial, sem deformação de anéis). O fator de folga compara a vida com a distribuição de folga nula. A norma completa exige geometria interna detalhada (perfis, conformidade, ângulo de contato).
- **ISO 281**: a_ISO com coeficientes de memória (confirmar, sobretudo para rolos).
- Fórmulas e constantes **devem ser validadas** contra DIN 743-1/2/3, ISO 281 e ISO/TS 16281 antes de uso em projeto.
""")
