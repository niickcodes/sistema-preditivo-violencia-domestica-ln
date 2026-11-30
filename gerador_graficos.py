import os
import re
import unicodedata
from datetime import datetime

import matplotlib
matplotlib.use("Agg")  # Evita travar o terminal esperando fechar janela
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.patches import Patch

MESES_COMPLETOS = {
    1: "Janeiro", 2: "Fevereiro", 3: "Março", 4: "Abril",
    5: "Maio", 6: "Junho", 7: "Julho", 8: "Agosto",
    9: "Setembro", 10: "Outubro", 11: "Novembro", 12: "Dezembro"
}

PASTA_GRAFICOS = "graficos"
TURNOS = ["Manhã", "Tarde", "Noite", "Madrugada"]
DIAS_CURTOS = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]
MESES_NOME = {
    1: "Jan", 2: "Fev", 3: "Mar", 4: "Abr", 5: "Mai", 6: "Jun",
    7: "Jul", 8: "Ago", 9: "Set", 10: "Out", 11: "Nov", 12: "Dez"
}


def _normalizar(texto: str) -> str:
    sem_acento = unicodedata.normalize("NFD", str(texto).lower())
    sem_acento = "".join(c for c in sem_acento if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", sem_acento).strip()


def normalizar_cidade(cidade: str):
    """Converte variações de nome para o padrão do CSV ou retorna None (Litoral Norte)."""
    if not cidade:
        return None
    norm = _normalizar(cidade)
    if norm in ["litoral norte", "geral", "todas", "todos", "regiao", ""]:
        return None
    mapa = {
        "caraguatatuba": "CARAGUATATUBA",
        "caragua": "CARAGUATATUBA",
        "ubatuba": "UBATUBA",
        "sao sebastiao": "S.SEBASTIAO",
        "s.sebastiao": "S.SEBASTIAO",
        "s sebastiao": "S.SEBASTIAO",
        "ilhabela": "ILHABELA",
    }
    return mapa.get(norm, "INVALIDA")


def _nome_bonito_cidade(cidade_cod):
    nomes = {
        "CARAGUATATUBA": "Caraguatatuba",
        "UBATUBA": "Ubatuba",
        "S.SEBASTIAO": "São Sebastião",
        "ILHABELA": "Ilhabela",
    }
    return nomes.get(cidade_cod, "Litoral Norte")


def _salvar_e_abrir(fig, nome_arquivo: str):
    os.makedirs(PASTA_GRAFICOS, exist_ok=True)
    caminho = os.path.join(PASTA_GRAFICOS, nome_arquivo)
    fig.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if not os.path.exists(caminho):
        return {"sucesso": False, "erro": "Falha ao gravar o arquivo de imagem no disco."}

    try:
        if os.name == "nt":
            os.startfile(os.path.abspath(caminho))
    except Exception:
        pass  # Mesmo se não abrir automaticamente, o arquivo foi salvo com sucesso

    return {"sucesso": True, "arquivo": caminho}


def gerar_painel_mensal(df, bairros, cidade: str = "", mes: int = 0, ano: int = 0):
    try:
        cidade_cod = normalizar_cidade(cidade)
        if cidade_cod == "INVALIDA":
            return {
                "sucesso": False,
                "erro": f"Cidade '{cidade}' não encontrada na base. Use Caraguatatuba, Ubatuba, São Sebastião, Ilhabela ou Litoral Norte."
            }

        df_sub = df[df["CIDADE"] == cidade_cod] if cidade_cod else df
        bairros_sub = bairros[bairros["CIDADE"] == cidade_cod] if cidade_cod else bairros
        if df_sub.empty:
            return {"sucesso": False, "erro": "Não há dados suficientes para gerar o painel mensal."}

        titulo_local = _nome_bonito_cidade(cidade_cod)

        # Monta título dinâmico conforme mês/ano solicitados
        if 1 <= mes <= 12 and ano > 0:
            periodo_str = f" de {MESES_COMPLETOS[mes]} de {ano}"
        elif 1 <= mes <= 12:
            periodo_str = f" de {MESES_COMPLETOS[mes]}"
        elif ano > 0:
            periodo_str = f" de {ano}"
        else:
            periodo_str = ""

        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        fig.suptitle(
            f"Painel Mensal de Patrulhamento Preventivo{periodo_str} — {titulo_local}",
            fontsize=15, fontweight="bold", y=0.98
        )

        # 1) Sazonalidade mensal (2023-2025)
        ax1 = axes[0, 0]
        df_comp = df_sub[df_sub["ANO_BO"].isin([2023, 2024, 2025])]
        mensal = df_comp.groupby("MES").size().reindex(range(1, 13), fill_value=0)
        cores_mes = []
        for m in range(1, 13):
            if mes == m:
                cores_mes.append("#f59e0b")  # Mês consultado
            elif m in [12, 1, 2]:
                cores_mes.append("#dc2626")  # Alta temporada
            else:
                cores_mes.append("#2563eb")  # Demais meses
        ax1.bar([MESES_NOME[m] for m in range(1, 13)], mensal.values, color=cores_mes)
        ax1.set_title("Sazonalidade Mensal (2023–2025)")
        ax1.set_ylabel("BOs Únicos")
        ax1.grid(axis="y", linestyle="--", alpha=0.4)

        legenda_itens = [
            Patch(facecolor="#dc2626", label="Alta Temporada"),
            Patch(facecolor="#2563eb", label="Demais Meses"),
        ]
        if 1 <= mes <= 12:
            legenda_itens.insert(0, Patch(facecolor="#f59e0b", label=f"Mês consultado ({MESES_NOME[mes]})"))
        ax1.legend(handles=legenda_itens, fontsize=8, loc="upper center", ncol=len(legenda_itens))
        ax1.set_ylim(0, max(mensal.values) * 1.18 if len(mensal) else 1)

        # 2) Turnos: Dias Úteis vs. Fins de Semana
        ax2 = axes[0, 1]
        util = df_sub[df_sub["FIM_DE_SEMANA"] == 0]["TURNO"].value_counts().reindex(TURNOS, fill_value=0)
        fds = df_sub[df_sub["FIM_DE_SEMANA"] == 1]["TURNO"].value_counts().reindex(TURNOS, fill_value=0)
        x = np.arange(len(TURNOS))
        w = 0.36
        ax2.bar(x - w / 2, util.values, width=w, label="Dias Úteis", color="#2563eb")
        ax2.bar(x + w / 2, fds.values, width=w, label="Fins de Semana", color="#dc2626")
        ax2.set_xticks(x)
        ax2.set_xticklabels(TURNOS)
        ax2.set_title("Ocorrências por Turno")
        ax2.legend()
        ax2.grid(axis="y", linestyle="--", alpha=0.4)

        # 3) Top 5 Bairros Prioritários (mostra cidade quando for Litoral Norte)
        ax3 = axes[1, 0]
        top_b = bairros_sub.sort_values("total_casos", ascending=False).head(5).iloc[::-1]
        if cidade_cod:
            labels_bairros = top_b["BAIRRO"]
        else:
            labels_bairros = top_b["BAIRRO"] + " (" + top_b["CIDADE"].map(_nome_bonito_cidade) + ")"
        ax3.barh(labels_bairros, top_b["total_casos"], color="#dc2626")
        ax3.set_title(f"Top 5 Bairros Prioritários ({titulo_local})")
        ax3.set_xlabel("Casos Registrados")
        ax3.grid(axis="x", linestyle="--", alpha=0.4)

        # 4) Perfil Criminal (Top 5)
        ax4 = axes[1, 1]
        crimes = df_sub["RUBRICA"].dropna().astype(str).str.strip().value_counts().head(5).iloc[::-1]
        total_c = len(df_sub["RUBRICA"].dropna())
        barras = ax4.barh(crimes.index, crimes.values, color="#475569")
        for b, qtd in zip(barras, crimes.values):
            pct = (qtd / total_c) * 100 if total_c else 0
            ax4.text(qtd + max(crimes.values) * 0.01, b.get_y() + b.get_height() / 2,
                     f"{pct:.1f}%", va="center", fontsize=9)
        ax4.set_title("Perfil Criminal (Principais Rubricas)")
        ax4.set_xlabel("Casos")
        ax4.set_xlim(0, max(crimes.values) * 1.18 if len(crimes) else 1)
        ax4.grid(axis="x", linestyle="--", alpha=0.4)

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        slug = _normalizar(titulo_local).replace(" ", "_")
        sufixo_mes = f"_mes_{mes:02d}" if 1 <= mes <= 12 else ""
        sufixo_ano = f"_{ano}" if ano > 0 else ""
        return _salvar_e_abrir(fig, f"painel_mensal_{slug}{sufixo_mes}{sufixo_ano}.png")
    except Exception as e:
        return {"sucesso": False, "erro": f"Erro ao gerar painel mensal: {e}"}


def gerar_painel_semanal(df, cidade: str = ""):
    try:
        cidade_cod = normalizar_cidade(cidade)
        if cidade_cod == "INVALIDA":
            return {
                "sucesso": False,
                "erro": f"Cidade '{cidade}' não encontrada na base. Use Caraguatatuba, Ubatuba, São Sebastião, Ilhabela ou Litoral Norte."
            }

        df_sub = df[df["CIDADE"] == cidade_cod] if cidade_cod else df
        if df_sub.empty:
            return {"sucesso": False, "erro": "Não há dados suficientes para gerar o painel semanal."}

        titulo_local = _nome_bonito_cidade(cidade_cod)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        fig.suptitle(
            f"Painel Semanal e Horários de Pico — {titulo_local}",
            fontsize=14, fontweight="bold"
        )

        # 1) Ocorrências por Dia da Semana
        por_dia = df_sub.groupby("DIA_SEMANA").size().reindex(range(7), fill_value=0)
        cores_dia = ["#dc2626" if d in [5, 6] else "#2563eb" for d in range(7)]
        ax1.bar(DIAS_CURTOS, por_dia.values, color=cores_dia)
        ax1.set_title("Volume por Dia da Semana (Vermelho = Fim de Semana)")
        ax1.set_ylabel("BOs Únicos")
        ax1.grid(axis="y", linestyle="--", alpha=0.4)

        # 2) Distribuição por Hora Exata (0h a 23h)
        por_hora = df_sub["HORA_EXATA"].dropna().astype(int).value_counts().reindex(range(24), fill_value=0)
        ax2.plot(range(24), por_hora.values, marker="o", color="#dc2626", linewidth=2)
        ax2.fill_between(range(24), por_hora.values, alpha=0.15, color="#dc2626")
        ax2.set_xticks(range(0, 24, 2))
        ax2.set_xticklabels([f"{h:02d}h" for h in range(0, 24, 2)])
        ax2.set_title("Curva de Ocorrências por Horário (00h–23h)")
        ax2.set_ylabel("BOs Únicos")
        ax2.grid(True, linestyle="--", alpha=0.4)

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        slug = _normalizar(titulo_local).replace(" ", "_")
        return _salvar_e_abrir(fig, f"painel_semanal_{slug}.png")
    except Exception as e:
        return {"sucesso": False, "erro": f"Erro ao gerar painel semanal: {e}"}


def gerar_grafico_bairros(bairros, cidade: str = "", top_n: int = 10):
    try:
        cidade_cod = normalizar_cidade(cidade)
        if cidade_cod == "INVALIDA":
            return {
                "sucesso": False,
                "erro": f"Cidade '{cidade}' não encontrada na base. Use Caraguatatuba, Ubatuba, São Sebastião, Ilhabela ou Litoral Norte."
            }

        sub = bairros[bairros["CIDADE"] == cidade_cod] if cidade_cod else bairros
        if sub.empty:
            return {"sucesso": False, "erro": "Não há bairros disponíveis para esse recorte."}

        top_n = max(3, min(int(top_n), 15))
        top_b = sub.sort_values("total_casos", ascending=False).head(top_n).iloc[::-1]
        titulo_local = _nome_bonito_cidade(cidade_cod)

        cores_map = {
            "Alta Prioridade": "#dc2626",
            "Média Prioridade": "#f59e0b",
            "Baixa Prioridade": "#2563eb",
        }
        cores = [cores_map.get(str(n), "#64748b") for n in top_b["NIVEL_CRITICIDADE"]]

        fig, ax = plt.subplots(figsize=(10, 6))
        labels = (
            top_b["BAIRRO"]
            if cidade_cod
            else top_b["BAIRRO"] + " (" + top_b["CIDADE"] + ")"
        )
        barras = ax.barh(labels, top_b["total_casos"], color=cores)
        max_val = max(top_b["total_casos"]) if len(top_b) else 1

        for b, (_, row) in zip(barras, top_b.iterrows()):
            tf = float(row["taxa_fisica"])
            tf_pct = tf * 100 if tf <= 1 else tf
            ax.text(
                row["total_casos"] + max_val * 0.015,
                b.get_y() + b.get_height() / 2,
                f"{int(row['total_casos'])} casos ({tf_pct:.1f}% física)",
                va="center", fontsize=9
            )

        ax.set_title(f"Top {len(top_b)} Bairros por Criticidade — {titulo_local}", fontweight="bold")
        ax.set_xlabel("Total de Ocorrências (Vermelho = Alta | Amarelo = Média | Azul = Baixa)")
        ax.set_xlim(0, max_val * 1.32)
        ax.grid(axis="x", linestyle="--", alpha=0.4)

        plt.tight_layout()
        slug = _normalizar(titulo_local).replace(" ", "_")
        return _salvar_e_abrir(fig, f"bairros_criticos_{slug}.png")
    except Exception as e:
        return {"sucesso": False, "erro": f"Erro ao gerar gráfico de bairros: {e}"}


def gerar_grafico_previsao_data(prever_fn, data_ddmmaaaa: str, cidade: str = "CARAGUATATUBA"):
    try:
        cidade_cod = normalizar_cidade(cidade) or "CARAGUATATUBA"
        if cidade_cod == "INVALIDA":
            return {
                "sucesso": False,
                "erro": f"Cidade '{cidade}' não encontrada na base. Use Caraguatatuba, Ubatuba, São Sebastião ou Ilhabela."
            }

        try:
            dt = datetime.strptime(data_ddmmaaaa.strip(), "%d/%m/%Y")
        except ValueError:
            return {
                "sucesso": False,
                "erro": f"Data '{data_ddmmaaaa}' inválida. Use o formato DD/MM/AAAA."
            }

        prev = prever_fn(dt.month, dt.weekday())[cidade_cod]
        fisica = [float(prev[t]["violencia_fisica"].replace("%", "")) for t in TURNOS]
        ameaca = [float(prev[t]["ameaca"].replace("%", "")) for t in TURNOS]

        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(TURNOS))
        w = 0.36
        b1 = ax.bar(x - w / 2, fisica, width=w, label="Violência Física (Prev.)", color="#dc2626")
        b2 = ax.bar(x + w / 2, ameaca, width=w, label="Ameaça (Prev.)", color="#2563eb")

        for b in list(b1) + list(b2):
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=9)

        titulo_local = _nome_bonito_cidade(cidade_cod)
        ax.set_xticks(x)
        ax.set_xticklabels(TURNOS)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Probabilidade Prevista (%)")
        ax.set_title(f"Previsão por Turno — {titulo_local} ({dt.strftime('%d/%m/%Y')})", fontweight="bold")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        plt.tight_layout()
        slug = _normalizar(titulo_local).replace(" ", "_")
        data_slug = dt.strftime("%Y_%m_%d")
        return _salvar_e_abrir(fig, f"previsao_{slug}_{data_slug}.png")
    except Exception as e:
        return {"sucesso": False, "erro": f"Erro ao gerar gráfico de previsão: {e}"}