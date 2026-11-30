import os
import re
import json
import unicodedata
from datetime import datetime, timedelta
import joblib
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rich.console import Console
from rich.markdown import Markdown

import gerador_graficos as gg

console = Console()

# ==========================================
# 1. CONFIGURAÇÃO DA API (VIA .env)
# ==========================================
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"), override=True)
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Chave GEMINI_API_KEY não encontrada. Configure o arquivo .env.")

client = genai.Client(api_key=API_KEY)

MODELOS_FALLBACK = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
]

DIAS_SEMANA_NOME = {
    0: "Segunda-feira",
    1: "Terça-feira",
    2: "Quarta-feira",
    3: "Quinta-feira",
    4: "Sexta-feira",
    5: "Sábado",
    6: "Domingo",
}

MESES_NOME = {
    1: "Janeiro", 2: "Fevereiro", 3: "Março", 4: "Abril",
    5: "Maio", 6: "Junho", 7: "Julho", 8: "Agosto",
    9: "Setembro", 10: "Outubro", 11: "Novembro", 12: "Dezembro"
}

MESES_EXTENSO = {
    "janeiro": 1, "jan": 1, "fevereiro": 2, "fev": 2, "marco": 3, "mar": 3,
    "abril": 4, "abr": 4, "maio": 5, "mai": 5, "junho": 6, "jun": 6,
    "julho": 7, "jul": 7, "agosto": 8, "ago": 8, "setembro": 9, "set": 9,
    "outubro": 10, "out": 10, "novembro": 11, "nov": 11, "dezembro": 12, "dez": 12,
}

DIAS_EXTENSO = {
    "primeiro": 1, "um": 1, "dois": 2, "tres": 3, "quatro": 4, "cinco": 5,
    "seis": 6, "sete": 7, "oito": 8, "nove": 9, "dez": 10, "onze": 11,
    "doze": 12, "treze": 13, "catorze": 14, "quatorze": 14, "quinze": 15,
    "dezesseis": 16, "dezessete": 17, "dezoito": 18, "dezenove": 19, "vinte": 20,
    "vinte e um": 21, "vinte e dois": 22, "vinte e tres": 23, "vinte e quatro": 24,
    "vinte e cinco": 25, "vinte e seis": 26, "vinte e sete": 27, "vinte e oito": 28,
    "vinte e nove": 29, "trinta": 30, "trinta e um": 31,
}

CIDADES = ["CARAGUATATUBA", "UBATUBA", "S.SEBASTIAO", "ILHABELA"]
TURNOS = ["Manhã", "Tarde", "Noite", "Madrugada"]

# ==========================================
# 2. CARREGA DADOS E MODELO TREINADO
# ==========================================
print("Carregando modelo de ML e base de dados...")
modelo = joblib.load("melhor_modelo_ml.joblib")
bairros = pd.read_csv("bairros_criticidade.csv")
df = pd.read_csv("litoral_norte_tratado.csv", low_memory=False)
IDADE_MEDIANA = float(df["IDADE_PESSOA"].median())

df["HORA_EXATA"] = pd.to_datetime(
    df["HORA_OCORRENCIA_BO"].astype(str).str.slice(0, 8),
    format="%H:%M:%S",
    errors="coerce"
).dt.hour


def _normalizar_texto(texto: str) -> str:
    sem_acento = unicodedata.normalize("NFD", texto.lower())
    sem_acento = "".join(c for c in sem_acento if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", sem_acento).strip()


def top_horarios(sub_df, n=5):
    cont = sub_df["HORA_EXATA"].dropna().astype(int).value_counts().head(n)
    return {f"{h:02d}h": int(qtd) for h, qtd in cont.items()}


def top_crimes(sub_df, n=5):
    serie = sub_df["RUBRICA"].dropna().astype(str).str.strip()
    total = len(serie)
    if total == 0:
        return {}
    cont = serie.value_counts()
    top = cont.head(n)
    resultado = {
        crime: f"{(qtd / total) * 100:.1f}% ({int(qtd)} casos)"
        for crime, qtd in top.items()
    }
    outros = int(cont.iloc[n:].sum())
    if outros > 0:
        resultado["Outros"] = f"{(outros / total) * 100:.1f}% ({outros} casos)"
    return resultado


def prever_ml_para_cenario(mes: int, dia_semana: int):
    fim_de_semana = 1 if dia_semana in [5, 6] else 0
    alta_temporada = 1 if mes in [12, 1, 2] else 0
    previsoes = {}

    for c in CIDADES:
        previsoes[c] = {}
        for t in TURNOS:
            cenario = pd.DataFrame([{
                "CIDADE": c,
                "TURNO": t,
                "DESCR_TIPOLOCAL": "Residência",
                "DESCR_RELACIONAMENTO": "Uniao estavel",
                "COR_CUTIS": "Não Informado",
                "MES": mes,
                "DIA_SEMANA": dia_semana,
                "FIM_DE_SEMANA": fim_de_semana,
                "ALTA_TEMPORADA": alta_temporada,
                "IDADE_PESSOA": IDADE_MEDIANA
            }])
            probs = modelo.predict_proba(cenario)[0]
            previsoes[c][t] = {
                "violencia_fisica": f"{float(probs[1]) * 100:.1f}%",
                "ameaca": f"{float(probs[0]) * 100:.1f}%",
            }

    return previsoes


def extrair_data_da_pergunta(pergunta: str):
    texto = _normalizar_texto(pergunta)
    dia = mes = ano = None

    if re.search(r"\bamanha\b", texto):
        dt_rel = datetime.now() + timedelta(days=1)
        dia, mes, ano = dt_rel.day, dt_rel.month, dt_rel.year
    elif re.search(r"\bhoje\b", texto):
        dt_rel = datetime.now()
        dia, mes, ano = dt_rel.day, dt_rel.month, dt_rel.year

    m_num = re.search(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})\b", texto)
    if m_num:
        dia, mes, ano = map(int, m_num.groups())
        if ano < 100:
            ano += 2000

    if dia is None:
        meses_pat = "|".join(MESES_EXTENSO.keys())
        m_ext = re.search(
            rf"\b(\d{{1,2}})\s+de\s+({meses_pat})(?:\s+de\s+(\d{{2,4}}))?\b", texto
        )
        if m_ext:
            dia = int(m_ext.group(1))
            mes = MESES_EXTENSO[m_ext.group(2)]
            ano = int(m_ext.group(3)) if m_ext.group(3) else datetime.now().year
            if ano < 100:
                ano += 2000

    if dia is None:
        dias_pat = "|".join(sorted(DIAS_EXTENSO.keys(), key=len, reverse=True))
        meses_pat = "|".join(MESES_EXTENSO.keys())
        m_full = re.search(
            rf"\b({dias_pat})\s+de\s+({meses_pat})(?:\s+de\s+(\d{{2,4}}))?\b", texto
        )
        if m_full:
            dia = DIAS_EXTENSO[m_full.group(1)]
            mes = MESES_EXTENSO[m_full.group(2)]
            ano = int(m_full.group(3)) if m_full.group(3) else datetime.now().year
            if ano < 100:
                ano += 2000

    if dia is None:
        return None

    try:
        dt = datetime(ano, mes, dia)
        dia_sem = dt.weekday()
        return {
            "data_detectada": dt.strftime("%d/%m/%Y"),
            "dia_semana_real": DIAS_SEMANA_NOME[dia_sem],
            "tipo_dia": "Fim de Semana" if dia_sem in [5, 6] else "Dia Útil",
            "mes": MESES_NOME[mes],
            "sazonalidade": "Alta Temporada (Verão)" if mes in [12, 1, 2] else "Baixa/Média Temporada",
            "previsao_ml_para_esta_data": prever_ml_para_cenario(mes, dia_sem),
        }
    except ValueError:
        return {
            "erro_data_invalida": True,
            "data_informada": f"{dia:02d}/{mes:02d}/{ano}",
            "motivo": (
                f"A data {dia:02d}/{mes:02d}/{ano} não existe no calendário "
                f"(verifique se {ano} é ano bissexto ou se o mês possui {dia} dias)."
            )
        }


def montar_contexto_ml():
    total_base = len(df)

    top_bairros_por_cidade = {}
    for c in CIDADES:
        sub = bairros[bairros["CIDADE"] == c].sort_values("total_casos", ascending=False).head(5)
        top_bairros_por_cidade[c] = sub[
            ["BAIRRO", "total_casos", "taxa_fisica", "taxa_noite", "NIVEL_CRITICIDADE"]
        ].to_dict(orient="records")

    por_dia_semana = {}
    for cod, nome_dia in DIAS_SEMANA_NOME.items():
        sub = df[df["DIA_SEMANA"] == cod]
        qtd = len(sub)
        por_dia_semana[nome_dia] = {
            "total_ocorrencias": int(qtd),
            "percentual_do_total_ocorrencias": f"{(qtd / total_base) * 100:.1f}%",
            "taxa_violencia_fisica_pct": f"{sub['VIOLENCIA_FISICA'].mean() * 100:.1f}%",
            "incidencia_por_turno": sub[sub["TURNO"].isin(TURNOS)]["TURNO"].value_counts().to_dict(),
            "top_3_horarios_pico": top_horarios(sub, n=3),
        }

    df_completos = df[df["ANO_BO"].isin([2023, 2024, 2025])]
    mensal = df_completos.groupby("MES").size()
    media_mensal = float(mensal.mean())
    sazonalidade_mensal = {}
    for m in range(1, 13):
        qtd_m = int(mensal.get(m, 0))
        variacao = ((qtd_m - media_mensal) / media_mensal) * 100
        sazonalidade_mensal[MESES_NOME[m]] = {
            "total_2023_2025": qtd_m,
            "media_por_ano": round(qtd_m / 3, 1),
            "variacao_vs_media_anual": f"{variacao:+.1f}%",
            "classificacao": "Alta Temporada" if m in [12, 1, 2] else "Baixa/Média Temporada"
        }

    vol_turno_fds = df[(df["FIM_DE_SEMANA"] == 1) & (df["TURNO"].isin(TURNOS))]["TURNO"].value_counts().to_dict()
    vol_turno_util = df[(df["FIM_DE_SEMANA"] == 0) & (df["TURNO"].isin(TURNOS))]["TURNO"].value_counts().to_dict()

    crimes_por_cidade = {
        c: top_crimes(df[df["CIDADE"] == c], n=5) for c in CIDADES
    }

    df_fisica = df[df["VIOLENCIA_FISICA"] == 1]
    df_ameaca = df[df["VIOLENCIA_FISICA"] == 0]
    horarios_por_perfil_crime = {
        "violencia_fisica": {
            "total_casos": int(len(df_fisica)),
            "turnos": df_fisica[df_fisica["TURNO"].isin(TURNOS)]["TURNO"].value_counts().to_dict(),
            "top_5_horarios_pico": top_horarios(df_fisica, n=5),
        },
        "ameaca_e_nao_fisicos": {
            "total_casos": int(len(df_ameaca)),
            "turnos": df_ameaca[df_ameaca["TURNO"].isin(TURNOS)]["TURNO"].value_counts().to_dict(),
            "top_5_horarios_pico": top_horarios(df_ameaca, n=5),
        },
    }

    return {
        "total_bos_unicos_base": int(total_base),
        "periodo_base": "Janeiro/2023 a Julho/2026",
        "estatisticas_por_dia_da_semana": por_dia_semana,
        "sazonalidade_mensal_2023_2025": sazonalidade_mensal,
        "incidencia_por_turno_fim_de_semana": vol_turno_fds,
        "incidencia_por_turno_dia_util": vol_turno_util,
        "horarios_exatos_de_pico": {
            "fim_de_semana_top_5": top_horarios(df[df["FIM_DE_SEMANA"] == 1]),
            "dia_util_top_5": top_horarios(df[df["FIM_DE_SEMANA"] == 0]),
        },
        "top_5_bairros_criticos_por_cidade_kmeans": top_bairros_por_cidade,
        "tipos_de_crime_top_5_geral": top_crimes(df, n=5),
        "tipos_de_crime_top_5_por_cidade": crimes_por_cidade,
        "horarios_e_turnos_por_perfil_crime": horarios_por_perfil_crime,
    }


contexto_base = montar_contexto_ml()

# ==========================================
# 3. FERRAMENTAS DE GRÁFICOS (FUNCTION CALLING)
# ==========================================
graficos_gerados_rodada = []


def _registrar_resultado(res: dict) -> dict:
    if res.get("sucesso") and res.get("arquivo"):
        graficos_gerados_rodada.append(res["arquivo"])
    return res


def tool_gerar_painel_mensal(cidade: str = "", mes: int = 0, ano: int = 0) -> dict:
    """Gera e salva um painel visual 2x2 (.png) do relatório mensal ou geral (sazonalidade mensal, turnos, top 5 bairros e perfil criminal).
    Args:
        cidade: Nome da cidade (Caraguatatuba, Ubatuba, São Sebastião, Ilhabela) ou vazio para todo o Litoral Norte.
        mes: Número do mês de 1 a 12 para destacar na sazonalidade (0 se nenhum mês específico).
        ano: Ano de referência mencionado pelo usuário (ex.: 2026) ou 0 se não informado.
    """
    return _registrar_resultado(gg.gerar_painel_mensal(df, bairros, cidade=cidade, mes=mes, ano=ano))


def tool_gerar_painel_semanal(cidade: str = "") -> dict:
    """Gera e salva um painel visual (.png) do relatório semanal (ocorrências de segunda a domingo e curva de horários 00h-23h).
    Args:
        cidade: Nome da cidade (Caraguatatuba, Ubatuba, São Sebastião, Ilhabela) ou vazio para todo o Litoral Norte.
    """
    return _registrar_resultado(gg.gerar_painel_semanal(df, cidade=cidade))


def tool_gerar_grafico_bairros(cidade: str = "", top_n: int = 10) -> dict:
    """Gera e salva um gráfico de barras (.png) com o ranking dos bairros mais críticos.
    Args:
        cidade: Nome da cidade ou vazio para todo o Litoral Norte.
        top_n: Quantidade de bairros no ranking (entre 3 e 15).
    """
    return _registrar_resultado(gg.gerar_grafico_bairros(bairros, cidade=cidade, top_n=top_n))


def tool_gerar_grafico_previsao_data(data_ddmmaaaa: str, cidade: str = "CARAGUATATUBA") -> dict:
    """Gera e salva um gráfico (.png) com a previsão de Violência Física vs. Ameaça por turno para uma data específica.
    Args:
        data_ddmmaaaa: Data no formato DD/MM/AAAA (ex.: '01/12/2026').
        cidade: Nome da cidade (Caraguatatuba, Ubatuba, São Sebastião ou Ilhabela).
    """
    return _registrar_resultado(
        gg.gerar_grafico_previsao_data(prever_ml_para_cenario, data_ddmmaaaa=data_ddmmaaaa, cidade=cidade)
    )


FERRAMENTAS_GRAFICOS = [
    tool_gerar_painel_mensal,
    tool_gerar_painel_semanal,
    tool_gerar_grafico_bairros,
    tool_gerar_grafico_previsao_data,
]


def perguntar_ao_assistente(pergunta: str):
    graficos_gerados_rodada.clear()
    cenario_data = extrair_data_da_pergunta(pergunta)

    if cenario_data and cenario_data.get("erro_data_invalida"):
        return (
            f"Data inválida detectada: {cenario_data['motivo']} "
            "Por favor, informe uma data válida para consultar o patrulhamento."
        )

    hoje = datetime.now()
    pacote_dados = {
        "data_atual_do_sistema": {
            "data": hoje.strftime("%d/%m/%Y"),
            "dia_semana": DIAS_SEMANA_NOME[hoje.weekday()],
            "mes": MESES_NOME[hoje.month],
            "sazonalidade": "Alta Temporada (Verão)" if hoje.month in [12, 1, 2] else "Baixa/Média Temporada",
        },
        "cenario_especifico_da_data_perguntada": cenario_data,
        "base_historica_e_ml": contexto_base,
    }

    prompt = f"""
Você é um Assistente de Inteligência de Segurança Pública para o Litoral Norte de SP (Caraguatatuba, Ubatuba, São Sebastião e Ilhabela).
Responda à pergunta do gestor usando EXCLUSIVAMENTE os dados reais e previsões de Machine Learning abaixo.
Se a pergunta não tiver relação com segurança pública, violência doméstica ou patrulhamento no Litoral Norte, recuse educadamente.

Regras obrigatórias de clareza, gráficos e rigor técnico:
- Use `data_atual_do_sistema` sempre que o usuário falar "hoje", "esta semana" ou "este mês".
- Em vez de dizer "participação", escreva sempre "X% do total de ocorrências".
- NUNCA misture dados históricos com previsões de Machine Learning:
  - As taxas em `estatisticas_por_dia_da_semana` e `top_5_bairros_criticos_por_cidade_kmeans` são **taxas históricas observadas (2023–2026)** — nunca diga que elas foram "previstas pelo modelo".
  - Só cite **probabilidades previstas** quando existir `previsao_ml_para_esta_data` no JSON (ou seja, quando uma data específica for simulada).
- Nunca cite nomes internos de campos, funções ou variáveis (como `data_atual_do_sistema` ou `tool_gerar_painel_mensal`) na resposta ao gestor.
- Nunca use "variação positiva" ou "variação negativa" para volume de crimes; escreva sempre **"aumento de X% acima da média anual"** ou **"redução de X% abaixo da média anual"**.
- Use linguagem operacional voltada ao gestor: não cite nomes de algoritmos (como "K-Means" ou "Random Forest"); refira-se a eles como "mapeamento de criticidade" e "modelo preditivo".
- Em células de tabelas, escreva apenas o valor curto (ex.: `50.2%`), sem repetir o texto do cabeçalho da coluna.
- Deixe sempre explícito o recorte geográfico nos títulos dos blocos: indique "(Litoral Norte)" nos Blocos 1 e 2 (dados temporais regionais) e nos Blocos 3 e 4 indique o nome da cidade solicitada (ex.: "— São Sebastião", "— Ubatuba") ou "— Litoral Norte" quando o pedido for geral.

Regras obrigatórias sobre GERAÇÃO DE GRÁFICOS (ANTI-ALUCINAÇÃO):
- Só chame as ferramentas de gráficos quando o usuário pedir explicitamente um gráfico, imagem ou painel visual.
- NUNCA diga que um gráfico foi gerado ou salvo se você não recebeu `"sucesso": true` com o caminho do arquivo retornado pela ferramenta.
- Se a ferramenta retornar `"sucesso": false`, informe claramente ao usuário que não foi possível gerar o gráfico e explique o motivo retornado.
- Se o usuário pedir um gráfico que NÃO é coberto pelas 4 ferramentas disponíveis (por exemplo: por faixa etária, cor/etnia, tipo de relacionamento ou rua específica), NÃO tente improvisar nem finja que gerou: diga claramente que não é possível gerar esse tipo específico de gráfico no momento e liste os 4 tipos suportados:
  1. Painel mensal / sazonalidade (por cidade ou Litoral Norte)
  2. Painel semanal e curva de horários de pico (por cidade ou Litoral Norte)
  3. Ranking de bairros prioritários (por cidade ou Litoral Norte)
  4. Previsão por turno para uma data específica (por cidade)
- Quando recusar um gráfico não suportado, NÃO afirme que o dado não existe na base; apenas informe que essa visualização específica não está disponível no momento e liste os 4 tipos suportados.

Adapte o formato da resposta ao tipo de pergunta:

- **SE A PERGUNTA FOR PONTUAL OU ESPECÍFICA** (ex.: dúvida sobre um único bairro, um dia da semana específico ou uma probabilidade isolada):
  - Responda de forma **curta e direta** (1 a 2 parágrafos), trazendo apenas os dados daquele recorte — sem listar outras cidades, outros bairros ou blocos desnecessários.
  - Se o usuário perguntar a *probabilidade individual* de uma pessoa específica sofrer violência, esclareça brevemente que a base contém apenas ocorrências registradas (BOs) e não a população total (IBGE); por isso, o sistema informa o **volume/concentração de ocorrências e a taxa de violência física** naquele recorte, e não o risco populacional individual.

- **SE A PERGUNTA PEDIR UM RELATÓRIO, PANORAMA OU PLANEJAMENTO DE PATRULHAMENTO/VIATURAS**, estruture a resposta em 4 blocos bem organizados, usando **tabelas Markdown** nos blocos numéricos:

  ### 1. Panorama do Dia e Sazonalidade (Litoral Norte)
  - Em 1 parágrafo curto e direto, informe a data, o dia da semana real, o percentual do total de ocorrências daquele dia, a taxa histórica de violência física e a sazonalidade do mês (aumento/redução em relação à média anual).
  - Se o pedido for **semanal, mensal ou geral** (sem um dia específico), NÃO cite a data de hoje nem um único dia da semana; use o título `### 1. Panorama do Período e Sazonalidade (Litoral Norte)`, foque na sazonalidade do mês solicitado (ou do mês atual, se for "esta semana") e destaque quais dias da semana concentram mais ocorrências (ex.: fins de semana vs. dias úteis).

  ### 2. Incidência por Turno e Horários de Pico (Litoral Norte)
  - Se houver uma data específica consultada, use o mesmo recorte (**Dias Úteis** ou **Fins de Semana**) tanto na tabela de turnos quanto nos horários de pico, indicando o recorte no cabeçalho da coluna (ex.: `Ocorrências (Dias Úteis)`).
  - Se o pedido for **semanal, mensal ou geral** (sem dia específico), apresente uma tabela comparando **Dias Úteis** e **Fins de Semana** lado a lado (`Turno | Dias Úteis | Fins de Semana`) e liste os 5 horários exatos de pico de ambos logo abaixo.
  - Em todos os casos, liste os **5 horários exatos de pico** em formato compacto (ex.: `19h (174) | 20h (143) | ...`).

  ### 3. Bairros Prioritários (ou "3. Bairros Prioritários e Previsão por Turno" somente quando houver previsão calculada para uma data específica)
  - Use o título `3. Bairros Prioritários e Previsão por Turno` **apenas** quando existir previsão do modelo para a data consultada; caso contrário (como em relatórios semanais, mensais ou gerais), use apenas `3. Bairros Prioritários`.
  - Se o pedido for de uma cidade específica, inclua o nome no título (ex.: `### 3. Bairros Prioritários — São Sebastião`).
  - Se o pedido for geral (todas as cidades), use um único título `### 3. Bairros Prioritários — Litoral Norte` e coloque o nome de cada cidade como subtítulo (ex.: `#### Caraguatatuba`) antes de cada tabela, sem repetir o número "3.".
  - Monte uma **tabela** com os bairros prioritários:
    | Bairro | Casos | Violência Física (Hist.) | Taxa Noturna | Prioridade |
  - Se houver previsão do modelo para a data consultada, monte logo abaixo uma **segunda tabela** com as probabilidades por turno:
    | Turno | Violência Física (Prev.) | Ameaça (Prev.) |

  ### 4. Perfil Criminal e Diretriz Tática de Policiamento
  - Inclua o recorte geográfico no título (ex.: `— Caraguatatuba` ou `— Litoral Norte`).
  - Monte uma **tabela** com os principais tipos de crime (`Tipo de Crime | % do Total | Casos`), usando apenas o percentual curto nas células (ex.: `50.2%`) e omitindo "Outros" se for 0%.
  - Feche com 2 tópicos objetivos:
    - **Viaturas convencionais 24h:** direcionadas aos horários de pico de violência física e ao período noturno/madrugada nos bairros críticos.
    - **Patrulha Maria da Penha:** atuação preventiva nos turnos **Manhã e Tarde** (visitas de acompanhamento e fiscalização de medidas protetivas), com reforço no início da noite antes da escalada física, considerando os horários de pico de ameaça.

DADOS DO ML E HISTÓRICO (JSON):
{json.dumps(pacote_dados, ensure_ascii=False, indent=2)}

PERGUNTA DO GESTOR:
{pergunta}
"""

    for nome_modelo in MODELOS_FALLBACK:
        try:
            resposta = client.models.generate_content(
                model=nome_modelo,
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=FERRAMENTAS_GRAFICOS,
                )
            )
            return resposta.text or "Não houve resposta textual do modelo."
        except Exception as e:
            print(f"[Fallback] {nome_modelo} indisponível ({e}), tentando próximo...")

    return "Não foi possível conectar à API no momento. Tente novamente em alguns segundos."


if __name__ == "__main__":
    print("\n" + "=" * 68)
    print("ASSISTENTE DE PATRULHAMENTO PREVENTIVO")
    print("Combate à Violência contra a Mulher — Litoral Norte SP")
    print("Digite sua pergunta (ou 'sair' para encerrar)")
    print("=" * 68)

    while True:
        pergunta = input("\nPergunte ao Assistente: ").strip()
        if not pergunta:
            continue
        if pergunta.lower() in ["sair", "exit", "quit"]:
            print("Encerrando assistente.")
            break

        print("\nAnalisando dados de ML...")
        resposta = perguntar_ao_assistente(pergunta)
        console.print("\n[bold cyan]Assistente:[/bold cyan]")
        console.print(Markdown(resposta))
        for arq in graficos_gerados_rodada:
            console.print(f"[bold green]✔ Gráfico salvo e aberto:[/bold green] {arq}")
        console.print("-" * 65)