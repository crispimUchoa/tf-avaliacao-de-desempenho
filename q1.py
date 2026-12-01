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

# Silencia banners verbosos do LINE (compatível com versões 2.x e 3.x)
try:
    from line_solver import GlobalConstants, VerboseLevel
    GlobalConstants.setVerbose(VerboseLevel.SILENT)
except Exception:
    pass


# CONFIGURAÇÕES DO MODELO (Tabela 1 - Tang 2023)
N_FOG = 10
GAMMA_I_VALUES = list(range(1, 11))       # gamma_i: 1 a 10 -> gamma total: 10 a 100
MU_FOG_VALUES = [20.0, 25.0, 30.0]        # faixa mu_i: 20 a 30
MU_CLOUD = 200.0                          # mu_{n+1}
MU_AF = 200.0                             # mu_{n+2}
P_ROUTING = 0.5                           # p_i = 0.5 (A&F) e 1-p_i = 0.5 (Cloud)
Q_IJ = 0.05                               # q_{i,j} = 0.05 para cada j != i

# Parâmetros da simulação nativa do LINE (sem Java)
SIM_SEED = 23000
SIM_SAMPLES = 100000

LOG_FILE = "logs_q1.txt"


class Logger:
    """Imprime no terminal e grava simultaneamente no arquivo de log."""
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
    # 1) Método preferencial (imune a nomes de colunas): matriz QN via avg_qlen()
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

    # 2) Fallback via avg_table() preservando IndexedTable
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


def build_q1_model(gamma_i, mu_fog):
    """Constrói a rede de filas aberta da Plataforma IoT baseada em Fog (Q1)."""
    model = Network(f"FogIoT_Q1_g{gamma_i}_m{int(mu_fog)}")

    source = Source(model, "Source")
    sink = Sink(model, "Sink")
    fog_nodes = [Queue(model, f"Fog_{i+1}", SchedStrategy.FCFS) for i in range(N_FOG)]
    cloud = Delay(model, "Cloud")
    af = Delay(model, "AF")

    c1 = OpenClass(model, "C1")

    gamma_total = float(N_FOG * gamma_i)
    source.setArrival(c1, Exp(gamma_total))

    for node in fog_nodes:
        node.setService(c1, Exp(float(mu_fog)))
    cloud.setService(c1, Exp(float(MU_CLOUD)))
    af.setService(c1, Exp(float(MU_AF)))

    # Matriz de roteamento
    P = model.initRoutingMatrix()

    # Source -> Fog_i (divisão de Poisson uniforme: taxa gamma_i em cada nó)
    for i in range(N_FOG):
        P.set(c1, c1, source, fog_nodes[i], float(1.0 / N_FOG))

    # Fog_i -> Fog_j (j != i), Cloud e A&F
    prob_fog_to_fog_total = (N_FOG - 1) * Q_IJ
    prob_exit_fog = 1.0 - prob_fog_to_fog_total
    prob_cloud = prob_exit_fog * (1.0 - P_ROUTING)
    prob_af = prob_exit_fog * P_ROUTING

    for i in range(N_FOG):
        for j in range(N_FOG):
            if i != j:
                P.set(c1, c1, fog_nodes[i], fog_nodes[j], float(Q_IJ))
        P.set(c1, c1, fog_nodes[i], cloud, float(prob_cloud))
        P.set(c1, c1, fog_nodes[i], af, float(prob_af))

    # Cloud -> Sink e A&F -> Sink
    P.set(c1, c1, cloud, sink, 1.0)
    P.set(c1, c1, af, sink, 1.0)

    model.link(P)
    return model


def extract_metrics_q1(df, gamma_total):
    """Extrai L_fog, L_cloud, L_af, L e T (via Lei de Little) da tabela do LINE."""
    fog_mask = df["Station"].astype(str).str.startswith("Fog_")
    cloud_mask = df["Station"].astype(str) == "Cloud"
    af_mask = df["Station"].astype(str) == "AF"

    L_fog = float(df.loc[fog_mask, "QLen"].sum())
    L_cloud = float(df.loc[cloud_mask, "QLen"].sum())
    L_af = float(df.loc[af_mask, "QLen"].sum())
    L_total = L_fog + L_cloud + L_af
    T_total = L_total / gamma_total
    return L_fog, L_cloud, L_af, L_total, T_total


def theoretical_jackson_q1(gamma_i, mu_fog):
    """Solução analítica exata pelo Teorema de Jackson para conferência."""
    gamma_total = N_FOG * gamma_i
    q_total = (N_FOG - 1) * Q_IJ
    lam_i = gamma_i / (1.0 - q_total)
    rho_i = lam_i / mu_fog
    L_fog = N_FOG * (rho_i / (1.0 - rho_i))
    L_cloud = (gamma_total * (1.0 - P_ROUTING)) / MU_CLOUD
    L_af = (gamma_total * P_ROUTING) / MU_AF
    L_total = L_fog + L_cloud + L_af
    T_total = L_total / gamma_total
    return lam_i, rho_i, L_fog, L_total, T_total


def rel_err(sim_val, ana_val):
    return abs(sim_val - ana_val) / abs(ana_val) * 100.0 if ana_val != 0 else 0.0


def main():
    logger = Logger(LOG_FILE)
    sys.stdout = logger
    t0 = time.time()

    print("=" * 115)
    print("AVALIAÇÃO DE DESEMPENHO - TRABALHO FINAL 2026.2 | QUESTÃO 1 (MONOCLASSE)")
    print("=" * 115)
    print(f"Nós Fog (n): {N_FOG} | mu_fog: {MU_FOG_VALUES} | mu_cloud = mu_AF: {MU_CLOUD}")
    print(f"p_i = {P_ROUTING} | q_ij = {Q_IJ} (soma fog->fog = {(N_FOG-1)*Q_IJ:.2f})")
    print(f"Métodos LINE: SolverMVA (analítico) vs Simulação nativa DES/SSA (seed={SIM_SEED}, samples={SIM_SAMPLES})")
    print("=" * 115)

    results = []
    sim_solver_used = "DES"

    for mu_fog in MU_FOG_VALUES:
        print(f"\n>>> PARÂMETRO: mu_i = {mu_fog:.1f} req/u.t.")
        header = (
            f"{'gamma':>6} | {'lam_i':>6} | {'rho':>5} | "
            f"{'Lfog(Teo)':>9} {'Lfog(MVA)':>9} {'Lfog(SIM)':>9} {'Err%':>5} | "
            f"{'L(MVA)':>8} {'L(SIM)':>8} {'Err%':>5} | "
            f"{'T(MVA)':>7} {'T(SIM)':>7} {'Err%':>5}"
        )
        print("-" * len(header))
        print(header)
        print("-" * len(header))

        for gamma_i in GAMMA_I_VALUES:
            gamma_total = float(N_FOG * gamma_i)
            lam_i, rho_i, Lf_teo, L_teo, T_teo = theoretical_jackson_q1(gamma_i, mu_fog)

            model = build_q1_model(gamma_i, mu_fog)

            # 1) Solver analítico (MVA)
            t_mva = time.time()
            solver_mva = SolverMVA(model)
            df_mva = get_avg_table_df(solver_mva, model)
            dt_mva = time.time() - t_mva
            Lf_mva, Lc_mva, Laf_mva, L_mva, T_mva = extract_metrics_q1(df_mva, gamma_total)

            # 2) Simulação nativa (DES/SSA - sem Java)
            t_sim = time.time()
            df_sim, sim_solver_used = run_sim_solver(model, seed=SIM_SEED, samples=SIM_SAMPLES)
            dt_sim = time.time() - t_sim
            Lf_sim, Lc_sim, Laf_sim, L_sim, T_sim = extract_metrics_q1(df_sim, gamma_total)

            err_Lf = rel_err(Lf_sim, Lf_mva)
            err_L = rel_err(L_sim, L_mva)
            err_T = rel_err(T_sim, T_mva)

            print(
                f"{gamma_total:6.1f} | {lam_i:6.2f} | {rho_i:5.3f} | "
                f"{Lf_teo:9.4f} {Lf_mva:9.4f} {Lf_sim:9.4f} {err_Lf:5.2f} | "
                f"{L_mva:8.4f} {L_sim:8.4f} {err_L:5.2f} | "
                f"{T_mva:7.4f} {T_sim:7.4f} {err_T:5.2f}"
            )

            results.append({
                "mu_fog": mu_fog,
                "gamma_i": gamma_i,
                "gamma": gamma_total,
                "lam_i": lam_i,
                "rho": rho_i,
                "sim_solver": sim_solver_used,
                "Lfog_teo": Lf_teo, "L_teo": L_teo, "T_teo": T_teo,
                "Lfog_mva": Lf_mva, "L_mva": L_mva, "T_mva": T_mva,
                "Lfog_sim": Lf_sim, "L_sim": L_sim, "T_sim": T_sim,
                "err_Lfog": err_Lf, "err_L": err_L, "err_T": err_T,
                "dt_mva": dt_mva, "dt_sim": dt_sim
            })

    res_df = pd.DataFrame(results)
    res_df.to_csv("resultados_q1.csv", index=False)

    print("\n" + "=" * 115)
    print(f"RESUMO ESTATÍSTICO DOS ERROS RELATIVOS ({sim_solver_used} vs SolverMVA) - Q1")
    print("=" * 115)
    for mu_fog in MU_FOG_VALUES:
        sub = res_df[res_df["mu_fog"] == mu_fog]
        print(
            f"mu_i = {mu_fog:4.1f} | "
            f"Erro médio L_fog: {sub['err_Lfog'].mean():.2f}% (máx: {sub['err_Lfog'].max():.2f}%) | "
            f"Erro médio L: {sub['err_L'].mean():.2f}% (máx: {sub['err_L'].max():.2f}%) | "
            f"Erro médio T: {sub['err_T'].mean():.2f}% (máx: {sub['err_T'].max():.2f}%) | "
            f"Tempo MVA: {sub['dt_mva'].sum():.2f}s | Tempo {sim_solver_used}: {sub['dt_sim'].sum():.2f}s"
        )
    print(f"Tempo total de execução Q1: {time.time() - t0:.2f}s")
    print(f"Arquivos salvos: {LOG_FILE}, resultados_q1.csv, q1_curvas_L_Lfog_T.png")

    # GRÁFICOS: L, L_fog e T versus gamma (MVA vs Simulação)
    sim_short = sim_solver_used.replace("Solver", "")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    colors = {20.0: "#d62728", 25.0: "#1f77b4", 30.0: "#2ca02c"}
    markers = {20.0: "o", 25.0: "s", 30.0: "^"}

    metrics_cfg = [
        ("L", "L_mva", "L_sim", "Número médio no sistema (L)"),
        ("Lfog", "Lfog_mva", "Lfog_sim", r"Número médio nas filas Fog ($L_{fog}$)"),
        ("T", "T_mva", "T_sim", "Tempo médio no sistema (T)")
    ]

    for ax, (_, col_mva, col_sim, ylabel) in zip(axes, metrics_cfg):
        for mu_fog in MU_FOG_VALUES:
            sub = res_df[res_df["mu_fog"] == mu_fog]
            c = colors[mu_fog]
            m = markers[mu_fog]
            ax.plot(
                sub["gamma"], sub[col_mva],
                color=c, linestyle="-", linewidth=2.0,
                label=rf"MVA ($\mu_i={int(mu_fog)}$)"
            )
            ax.plot(
                sub["gamma"], sub[col_sim],
                color=c, linestyle="None", marker=m, markersize=6,
                markerfacecolor="none", markeredgewidth=1.5,
                label=rf"{sim_short} ($\mu_i={int(mu_fog)}$)"
            )
        ax.set_xlabel(r"Taxa total de chegadas externas ($\gamma$)", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(ylabel, fontsize=12)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8.5, ncol=2)

    plt.suptitle(f"Q1 - Plataforma IoT Fog-Based: Comparação LINE SolverMVA vs {sim_solver_used}", fontsize=14)
    plt.tight_layout()
    plt.savefig("q1_curvas_L_Lfog_T.png", dpi=300)
    plt.show()

    sys.stdout = logger.terminal
    logger.close()


if __name__ == "__main__":
    main()
