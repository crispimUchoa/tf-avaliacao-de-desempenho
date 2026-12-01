import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import line_solver
from line_solver import (
    Network, Source, Sink, Queue, Delay, OpenClass,
    Exp, SchedStrategy, SolverMVA
)

try:
    from line_solver import GlobalConstants, VerboseLevel
    GlobalConstants.setVerbose(VerboseLevel.SILENT)
except Exception:
    pass


# CONFIGURAÇÕES DO MODELO MULTICLASSE (Q2)
N_FOG = 10
GAMMA_C1_I_VALUES = list(range(1, 11))    # C1: gamma_i de 1 a 10 nos 10 nós Fog
MU_C1_VALUES = [20.0, 25.0, 30.0]         # C1: mu_i de 20 a 30

# Classe C2: 2 fluxos externos com taxa lambda=5 cada e mu=40
C2_ENTRY_NODES = [0, 1]                   # Fog_1 e Fog_2
C2_RATE_PER_FLOW = 5.0
MU_C2 = 40.0

# Classe C3: 2 fluxos externos com taxa lambda=4 cada e mu=50
C3_ENTRY_NODES = [2, 3]                   # Fog_3 e Fog_4
C3_RATE_PER_FLOW = 4.0
MU_C3 = 50.0

# Taxas Cloud e A&F não mudam para C1, C2 e C3
MU_CLOUD = 200.0
MU_AF = 200.0

P_ROUTING = 0.5
Q_IJ = 0.05

# Disciplina das filas Fog (mantida FCFS como em Q1; altere para PS se desejar BCMP exato)
FOG_SCHED = SchedStrategy.FCFS

# Parâmetros da simulação nativa do LINE (sem Java)
SIM_SEED = 23000
SIM_SAMPLES = 100000

LOG_FILE = "logs_q2.txt"


class Logger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def get_avg_table_df(solver, model):
    """Extrai um DataFrame padronizado (Station, JobClass, QLen) compatível com LINE 2.x e 3.x."""
    for method_name in ("avg_qlen", "get_avg_qlen", "getAvgQLen"):
        if hasattr(solver, method_name):
            try:
                qn = getattr(solver, method_name)()
                qn = np.asarray(qn, dtype=float)
                if qn.ndim == 1:
                    qn = qn.reshape(-1, 1)

                stations = (
                    model.get_stations() if hasattr(model, "get_stations")
                    else model.getStations() if hasattr(model, "getStations")
                    else model.stations
                )
                classes = (
                    model.get_classes() if hasattr(model, "get_classes")
                    else model.getClasses() if hasattr(model, "getClasses")
                    else model.classes
                )

                rows = []
                for i, st in enumerate(stations):
                    st_name = (
                        st.get_name() if hasattr(st, "get_name")
                        else st.getName() if hasattr(st, "getName")
                        else str(st.name)
                    )
                    for r, cl in enumerate(classes):
                        cl_name = (
                            cl.get_name() if hasattr(cl, "get_name")
                            else cl.getName() if hasattr(cl, "getName")
                            else str(cl.name)
                        )
                        rows.append({
                            "Station": str(st_name),
                            "JobClass": str(cl_name),
                            "QLen": float(qn[i, r]) if (i < qn.shape[0] and r < qn.shape[1]) else 0.0,
                        })
                if rows:
                    return pd.DataFrame(rows)
            except Exception:
                pass

    raw = None
    for method_name in ("avg_table", "get_avg_table", "getAvgTable"):
        if hasattr(solver, method_name):
            attr = getattr(solver, method_name)
            raw = attr() if callable(attr) else attr
            break

    for attr_name in ("_df", "df", "data"):
        if hasattr(raw, attr_name) and isinstance(getattr(raw, attr_name), pd.DataFrame):
            df = getattr(raw, attr_name).copy()
            break
    else:
        df = raw.to_dataframe().copy() if hasattr(raw, "to_dataframe") else pd.DataFrame(raw).copy()

    if not any(str(c).strip().lower() in ("station", "node") for c in df.columns):
        df = df.reset_index()

    rename_map = {}
    for c in df.columns:
        cl = str(c).strip().lower()
        if cl in ("station", "node", "level_0"):
            rename_map[c] = "Station"
        elif cl in ("jobclass", "class", "level_1"):
            rename_map[c] = "JobClass"
        elif cl in ("qlen", "q", "queue_length"):
            rename_map[c] = "QLen"
    df = df.rename(columns=rename_map)
    return df


def run_sim_solver(model, seed=SIM_SEED, samples=SIM_SAMPLES):
    """Roda simulação nativa do LINE sem depender de Java (SolverDES ou SolverSSA)."""
    last_err = None
    for name in ("SolverDES", "SolverSSA"):
        cls_solver = getattr(line_solver, name, None)
        if cls_solver is None:
            continue
        for kwargs in (
            {"seed": seed, "samples": samples},
            {"seed": seed},
            {},
        ):
            try:
                solver = cls_solver(model, **kwargs)
                df = get_avg_table_df(solver, model)
                if not df["QLen"].isna().any():
                    return df, name
            except Exception as exc:
                last_err = exc
                continue
    raise RuntimeError(f"Não foi possível rodar SolverDES nem SolverSSA. Último erro: {last_err}")


def compute_node_utilizations(gamma_c1_i, mu_c1):
    """
    Resolve as equações de tráfego (I - Q^T) * lambda_c = gamma_c para cada classe
    e retorna as utilizações exatas rho_i em cada nó Fog (independente da disciplina).
    """
    Q = np.full((N_FOG, N_FOG), Q_IJ, dtype=float)
    np.fill_diagonal(Q, 0.0)
    A = np.eye(N_FOG) - Q.T

    g1 = np.full(N_FOG, float(gamma_c1_i))
    g2 = np.zeros(N_FOG)
    for idx in C2_ENTRY_NODES:
        g2[idx] = C2_RATE_PER_FLOW
    g3 = np.zeros(N_FOG)
    for idx in C3_ENTRY_NODES:
        g3[idx] = C3_RATE_PER_FLOW

    lam1 = np.linalg.solve(A, g1)
    lam2 = np.linalg.solve(A, g2)
    lam3 = np.linalg.solve(A, g3)

    rho_nodes = (lam1 / mu_c1) + (lam2 / MU_C2) + (lam3 / MU_C3)
    return rho_nodes, lam1, lam2, lam3


def build_q2_model(gamma_c1_i, mu_c1):
    """Constrói a rede multiclasse (C1, C2, C3) da Q2 no LINE."""
    model = Network(f"FogIoT_Q2_g{gamma_c1_i}_m{int(mu_c1)}")

    source = Source(model, "Source")
    sink = Sink(model, "Sink")
    fog_nodes = [Queue(model, f"Fog_{i+1}", FOG_SCHED) for i in range(N_FOG)]
    cloud = Delay(model, "Cloud")
    af = Delay(model, "AF")

    c1 = OpenClass(model, "C1")
    c2 = OpenClass(model, "C2")
    c3 = OpenClass(model, "C3")

    gamma_c1_total = float(N_FOG * gamma_c1_i)
    gamma_c2_total = float(len(C2_ENTRY_NODES) * C2_RATE_PER_FLOW)
    gamma_c3_total = float(len(C3_ENTRY_NODES) * C3_RATE_PER_FLOW)

    source.setArrival(c1, Exp(gamma_c1_total))
    source.setArrival(c2, Exp(gamma_c2_total))
    source.setArrival(c3, Exp(gamma_c3_total))

    for node in fog_nodes:
        node.setService(c1, Exp(float(mu_c1)))
        node.setService(c2, Exp(float(MU_C2)))
        node.setService(c3, Exp(float(MU_C3)))

    for cls in (c1, c2, c3):
        cloud.setService(cls, Exp(float(MU_CLOUD)))
        af.setService(cls, Exp(float(MU_AF)))

    P = model.initRoutingMatrix()

    # Entradas externas a partir do Source (divisão de Poisson por classe)
    for i in range(N_FOG):
        P.set(c1, c1, source, fog_nodes[i], float(1.0 / N_FOG))
    for idx in C2_ENTRY_NODES:
        P.set(c2, c2, source, fog_nodes[idx], float(1.0 / len(C2_ENTRY_NODES)))
    for idx in C3_ENTRY_NODES:
        P.set(c3, c3, source, fog_nodes[idx], float(1.0 / len(C3_ENTRY_NODES)))

    # Roteamento interno idêntico para as 3 classes
    prob_exit_fog = 1.0 - (N_FOG - 1) * Q_IJ
    prob_cloud = prob_exit_fog * (1.0 - P_ROUTING)
    prob_af = prob_exit_fog * P_ROUTING

    for cls in (c1, c2, c3):
        for i in range(N_FOG):
            for j in range(N_FOG):
                if i != j:
                    P.set(cls, cls, fog_nodes[i], fog_nodes[j], float(Q_IJ))
            P.set(cls, cls, fog_nodes[i], cloud, float(prob_cloud))
            P.set(cls, cls, fog_nodes[i], af, float(prob_af))
        P.set(cls, cls, cloud, sink, 1.0)
        P.set(cls, cls, af, sink, 1.0)

    model.link(P)
    return model


def run_analytical_solver_q2(model):
    """
    Executa SolverMVA com fallback automático caso a versão do LINE exija método
    aproximado explícito para filas FCFS multiclasse com taxas heterogêneas.
    """
    candidates = [
        ("SolverMVA(default)", lambda: SolverMVA(model)),
        ("SolverMVA(qd)", lambda: SolverMVA(model, method="qd")),
    ]
    solver_fluid = getattr(line_solver, "SolverFluid", None)
    if solver_fluid is not None:
        candidates.append(("SolverFluid", lambda: solver_fluid(model)))

    for label, fn in candidates:
        try:
            solver = fn()
            df = get_avg_table_df(solver, model)
            if not df["QLen"].isna().any():
                return df, label
        except Exception:
            continue
    raise RuntimeError("Nenhum solver analítico conseguiu resolver o modelo Q2.")


def extract_metrics_q2(df, gamma_map):
    """Extrai métricas globais e por classe (C1, C2, C3)."""
    fog_mask = df["Station"].astype(str).str.startswith("Fog_")
    cloud_mask = df["Station"].astype(str) == "Cloud"
    af_mask = df["Station"].astype(str) == "AF"

    out = {}
    L_fog_all = 0.0
    L_all = 0.0

    for cls_name, g_c in gamma_map.items():
        c_mask = df["JobClass"].astype(str) == cls_name
        Lf_c = float(df.loc[fog_mask & c_mask, "QLen"].sum())
        Lc_c = float(df.loc[cloud_mask & c_mask, "QLen"].sum())
        Laf_c = float(df.loc[af_mask & c_mask, "QLen"].sum())
        L_c = Lf_c + Lc_c + Laf_c
        T_c = L_c / g_c

        out[f"Lfog_{cls_name}"] = Lf_c
        out[f"L_{cls_name}"] = L_c
        out[f"T_{cls_name}"] = T_c

        L_fog_all += Lf_c
        L_all += L_c

    gamma_total = sum(gamma_map.values())
    out["Lfog"] = L_fog_all
    out["L"] = L_all
    out["T"] = L_all / gamma_total
    return out


def rel_err(sim_val, ana_val):
    return abs(sim_val - ana_val) / abs(ana_val) * 100.0 if ana_val != 0 else 0.0


def main():
    logger = Logger(LOG_FILE)
    sys.stdout = logger
    t0 = time.time()

    gamma_c2 = len(C2_ENTRY_NODES) * C2_RATE_PER_FLOW   # 10.0
    gamma_c3 = len(C3_ENTRY_NODES) * C3_RATE_PER_FLOW   # 8.0

    print("=" * 125)
    print("AVALIAÇÃO DE DESEMPENHO - TRABALHO FINAL 2026.2 | QUESTÃO 2 (3 CLASSES: C1, C2, C3)")
    print("=" * 125)
    print(f"Nós Fog (n): {N_FOG} (disciplina: {FOG_SCHED}) | mu_cloud = mu_AF: {MU_CLOUD}")
    print(f"C1: 10 fluxos (gamma_i=1..10), mu_1={MU_C1_VALUES}")
    print(f"C2: 2 fluxos nos nós {[i+1 for i in C2_ENTRY_NODES]} (taxa={C2_RATE_PER_FLOW} cada, total={gamma_c2}), mu_2={MU_C2}")
    print(f"C3: 2 fluxos nos nós {[i+1 for i in C3_ENTRY_NODES]} (taxa={C3_RATE_PER_FLOW} cada, total={gamma_c3}), mu_3={MU_C3}")
    print(f"Roteamento: p_i={P_ROUTING}, q_ij={Q_IJ} | Simulação nativa DES/SSA: seed={SIM_SEED}, samples={SIM_SAMPLES}")
    print("=" * 125)

    results = []
    sim_solver_used = "DES"

    for mu_c1 in MU_C1_VALUES:
        print(f"\n>>> PARÂMETRO: mu_1 = {mu_c1:.1f} req/u.t. (mu_2 = {MU_C2:.1f}, mu_3 = {MU_C3:.1f})")
        header = (
            f"{'g_C1':>5} {'g_tot':>6} | {'rho_max':>7} | "
            f"{'Lfog(MVA)':>9} {'Lfog(SIM)':>9} {'Err%':>5} | "
            f"{'L(MVA)':>8} {'L(SIM)':>8} {'Err%':>5} | "
            f"{'T(MVA)':>7} {'T(SIM)':>7} {'Err%':>5} | "
            f"{'T_C1(M/S)':>13} {'T_C2(M/S)':>13} {'T_C3(M/S)':>13}"
        )
        print("-" * len(header))
        print(header)
        print("-" * len(header))

        for gamma_c1_i in GAMMA_C1_I_VALUES:
            gamma_c1 = float(N_FOG * gamma_c1_i)
            gamma_total = gamma_c1 + gamma_c2 + gamma_c3
            gamma_map = {"C1": gamma_c1, "C2": gamma_c2, "C3": gamma_c3}

            rho_nodes, _, _, _ = compute_node_utilizations(gamma_c1_i, mu_c1)
            rho_max = float(np.max(rho_nodes))

            if rho_max >= 0.999:
                print(
                    f"{gamma_c1:5.1f} {gamma_total:6.1f} | {rho_max:7.4f} | "
                    f"*** INSTÁVEL (rho_max >= 1 nos nós Fog {[i+1 for i, r in enumerate(rho_nodes) if r >= 1.0]}) - PONTO OMITIDO ***"
                )
                continue

            model = build_q2_model(gamma_c1_i, mu_c1)

            # 1) Solver analítico
            t_mva = time.time()
            df_mva, ana_name = run_analytical_solver_q2(model)
            dt_mva = time.time() - t_mva
            m_mva = extract_metrics_q2(df_mva, gamma_map)

            # 2) Simulação nativa (DES/SSA - sem Java)
            t_sim = time.time()
            df_sim, sim_solver_used = run_sim_solver(model, seed=SIM_SEED, samples=SIM_SAMPLES)
            dt_sim = time.time() - t_sim
            m_sim = extract_metrics_q2(df_sim, gamma_map)

            err_Lf = rel_err(m_sim["Lfog"], m_mva["Lfog"])
            err_L = rel_err(m_sim["L"], m_mva["L"])
            err_T = rel_err(m_sim["T"], m_mva["T"])

            print(
                f"{gamma_c1:5.1f} {gamma_total:6.1f} | {rho_max:7.4f} | "
                f"{m_mva['Lfog']:9.4f} {m_sim['Lfog']:9.4f} {err_Lf:5.2f} | "
                f"{m_mva['L']:8.4f} {m_sim['L']:8.4f} {err_L:5.2f} | "
                f"{m_mva['T']:7.4f} {m_sim['T']:7.4f} {err_T:5.2f} | "
                f"{m_mva['T_C1']:6.3f}/{m_sim['T_C1']:6.3f} "
                f"{m_mva['T_C2']:6.3f}/{m_sim['T_C2']:6.3f} "
                f"{m_mva['T_C3']:6.3f}/{m_sim['T_C3']:6.3f}"
            )

            row = {
                "mu_c1": mu_c1,
                "gamma_c1_i": gamma_c1_i,
                "gamma_c1": gamma_c1,
                "gamma_total": gamma_total,
                "rho_max": rho_max,
                "rho_C2_nodes": float(rho_nodes[C2_ENTRY_NODES[0]]),
                "rho_C3_nodes": float(rho_nodes[C3_ENTRY_NODES[0]]),
                "rho_other_nodes": float(rho_nodes[-1]),
                "analytical_solver": ana_name,
                "sim_solver": sim_solver_used,
                "err_Lfog": err_Lf, "err_L": err_L, "err_T": err_T,
                "dt_mva": dt_mva, "dt_sim": dt_sim,
            }
            for k, v in m_mva.items():
                row[f"{k}_mva"] = v
            for k, v in m_sim.items():
                row[f"{k}_sim"] = v
            results.append(row)

    res_df = pd.DataFrame(results)
    res_df.to_csv("resultados_q2.csv", index=False)

    print("\n" + "=" * 125)
    print("DETALHAMENTO POR CLASSE (L_c e L_fog_c) - ÚLTIMO PONTO ESTÁVEL DE CADA mu_1")
    print("=" * 125)
    for mu_c1 in MU_C1_VALUES:
        sub = res_df[res_df["mu_c1"] == mu_c1]
        last = sub.iloc[-1]
        print(
            f"mu_1={mu_c1:4.1f} (g_tot={last['gamma_total']:.0f}, rho_max={last['rho_max']:.4f}, "
            f"analítico={last['analytical_solver']}, sim={last['sim_solver']}):"
        )
        for c in ("C1", "C2", "C3"):
            print(
                f"   Classe {c}: "
                f"Lfog(MVA)={last[f'Lfog_{c}_mva']:8.4f}, Lfog(SIM)={last[f'Lfog_{c}_sim']:8.4f} | "
                f"L(MVA)={last[f'L_{c}_mva']:8.4f}, L(SIM)={last[f'L_{c}_sim']:8.4f} | "
                f"T(MVA)={last[f'T_{c}_mva']:7.4f}, T(SIM)={last[f'T_{c}_sim']:7.4f}"
            )

    print("\n" + "=" * 125)
    print(f"RESUMO ESTATÍSTICO DOS ERROS RELATIVOS ({sim_solver_used} vs Analítico) - Q2")
    print("=" * 125)
    for mu_c1 in MU_C1_VALUES:
        sub = res_df[res_df["mu_c1"] == mu_c1]
        print(
            f"mu_1 = {mu_c1:4.1f} ({len(sub)} pontos estáveis) | "
            f"Erro médio L_fog: {sub['err_Lfog'].mean():.2f}% (máx: {sub['err_Lfog'].max():.2f}%) | "
            f"Erro médio L: {sub['err_L'].mean():.2f}% (máx: {sub['err_L'].max():.2f}%) | "
            f"Erro médio T: {sub['err_T'].mean():.2f}% (máx: {sub['err_T'].max():.2f}%) | "
            f"Tempo MVA: {sub['dt_mva'].sum():.2f}s | Tempo {sim_solver_used}: {sub['dt_sim'].sum():.2f}s"
        )
    print(f"Tempo total de execução Q2: {time.time() - t0:.2f}s")
    print(f"Arquivos salvos: {LOG_FILE}, resultados_q2.csv, q2_curvas_globais.png, q2_curvas_por_classe.png")

    # GRÁFICO 1: Métricas Globais (L, L_fog, T vs gamma_total)
    sim_short = sim_solver_used.replace("Solver", "")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    colors = {20.0: "#d62728", 25.0: "#1f77b4", 30.0: "#2ca02c"}
    markers = {20.0: "o", 25.0: "s", 30.0: "^"}

    metrics_cfg = [
        ("L_mva", "L_sim", "Número médio total no sistema (L)"),
        ("Lfog_mva", "Lfog_sim", r"Número médio total nas filas Fog ($L_{fog}$)"),
        ("T_mva", "T_sim", "Tempo médio global no sistema (T)")
    ]

    for ax, (col_mva, col_sim, ylabel) in zip(axes, metrics_cfg):
        for mu_c1 in MU_C1_VALUES:
            sub = res_df[res_df["mu_c1"] == mu_c1]
            c = colors[mu_c1]
            m = markers[mu_c1]
            ax.plot(
                sub["gamma_total"], sub[col_mva],
                color=c, linestyle="-", linewidth=2.0,
                label=rf"MVA ($\mu_1={int(mu_c1)}$)"
            )
            ax.plot(
                sub["gamma_total"], sub[col_sim],
                color=c, linestyle="None", marker=m, markersize=6,
                markerfacecolor="none", markeredgewidth=1.5,
                label=rf"{sim_short} ($\mu_1={int(mu_c1)}$)"
            )
        ax.set_xlabel(r"Taxa total de chegadas externas ($\gamma_{total} = \gamma_{C1} + 18$)", fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(ylabel, fontsize=12)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8.5, ncol=2)

    plt.suptitle(f"Q2 - Modelo Multiclasse (C1, C2, C3): Métricas Globais (MVA vs {sim_solver_used})", fontsize=14)
    plt.tight_layout()
    plt.savefig("q2_curvas_globais.png", dpi=300)

    # GRÁFICO 2: Desempenho por Classe (para mu_1 = 25.0, estável em toda a faixa)
    sub_25 = res_df[res_df["mu_c1"] == 25.0]
    fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5.5))
    cls_colors = {"C1": "#1f77b4", "C2": "#ff7f0e", "C3": "#2ca02c"}
    cls_markers = {"C1": "o", "C2": "s", "C3": "^"}

    cls_metrics = [
        ("L", "Número no sistema por classe ($L_c$)"),
        ("Lfog", "Número nas filas Fog por classe ($L_{fog,c}$)"),
        ("T", "Tempo no sistema por classe ($T_c$)")
    ]

    for ax, (prefix, title) in zip(axes2, cls_metrics):
        for cls_name in ("C1", "C2", "C3"):
            c = cls_colors[cls_name]
            m = cls_markers[cls_name]
            ax.plot(
                sub_25["gamma_total"], sub_25[f"{prefix}_{cls_name}_mva"],
                color=c, linestyle="-", linewidth=2.0,
                label=f"{cls_name} (MVA)"
            )
            ax.plot(
                sub_25["gamma_total"], sub_25[f"{prefix}_{cls_name}_sim"],
                color=c, linestyle="None", marker=m, markersize=6,
                markerfacecolor="none", markeredgewidth=1.5,
                label=f"{cls_name} ({sim_short})"
            )
        ax.set_xlabel(r"Taxa total de chegadas externas ($\gamma_{total}$)", fontsize=10.5)
        ax.set_ylabel(title, fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=9, ncol=2)

    plt.suptitle(rf"Q2 - Métricas por Classe para $\mu_1 = 25$ (C1 vs C2 vs C3 | MVA vs {sim_solver_used})", fontsize=14)
    plt.tight_layout()
    plt.savefig("q2_curvas_por_classe.png", dpi=300)
    plt.show()

    sys.stdout = logger.terminal
    logger.close()


if __name__ == "__main__":
    main()
