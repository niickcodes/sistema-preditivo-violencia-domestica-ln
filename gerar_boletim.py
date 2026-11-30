import os
import json
import joblib
import pandas as pd
from dotenv import load_dotenv
from google import genai

# ==========================================
# 1. CONFIGURAÇÃO DA API DO GEMINI (VIA .env)
# ==========================================
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"), override=True)
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Chave GEMINI_API_KEY não encontrada. Configure o arquivo .env.")

client = genai.Client(api_key=API_KEY)

# Rede de apoio real de cada município (grounding para o LLM não inventar órgãos)
REDE_APOIO = {
    "CARAGUATATUBA": "DDM Caraguatatuba, CREAS, Centro de Referência da Mulher e Patrulha Maria da Penha (GCM/PM)",
    "UBATUBA": "DDM Ubatuba, CREAS e rede municipal de acolhimento à mulher",
    "S.SEBASTIAO": "DDM São Sebastião, CREAS e Patrulha Maria da Penha",
    "ILHABELA": "Delegacia de Polícia de Ilhabela, CREAS e Secretaria de Desenvolvimento e Inclusão Social"
}

MESES_NOME = {
    1: "Janeiro", 2: "Fevereiro", 3: "Março", 4: "Abril",
    5: "Maio", 6: "Junho", 7: "Julho", 8: "Agosto",
    9: "Setembro", 10: "Outubro", 11: "Novembro", 12: "Dezembro"
}

# ==========================================
# 2. CARREGA O MODELO TREINADO E OS DADOS
# ==========================================
modelo = joblib.load("melhor_modelo_ml.joblib")
bairros = pd.read_csv("bairros_criticidade.csv")
df = pd.read_csv("litoral_norte_tratado.csv", low_memory=False)


def gerar_boletim(cidade: str, mes: int, turno: str, fim_de_semana: int):
    # Filtra bairros críticos da cidade escolhida
    bairros_cidade = bairros[bairros["CIDADE"] == cidade].sort_values("total_casos", ascending=False)
    top_bairros = bairros_cidade.head(5)[
        ["BAIRRO", "total_casos", "taxa_fisica", "NIVEL_CRITICIDADE"]
    ].to_dict(orient="records")

    # Histórico real no recorte (cidade + turno)
    recorte = df[(df["CIDADE"] == cidade) & (df["TURNO"] == turno)]
    vinculo_top = recorte["DESCR_RELACIONAMENTO"].value_counts().idxmax() if len(recorte) > 0 else "Uniao estavel"
    local_top = recorte["DESCR_TIPOLOCAL"].value_counts().idxmax() if len(recorte) > 0 else "Residência"

    # Monta cenário para o Random Forest prever o risco de Violência Física
    cenario = pd.DataFrame([{
        "CIDADE": cidade,
        "TURNO": turno,
        "DESCR_TIPOLOCAL": local_top,
        "DESCR_RELACIONAMENTO": vinculo_top,
        "COR_CUTIS": "Não Informado",
        "MES": mes,
        "DIA_SEMANA": 5 if fim_de_semana else 2,
        "FIM_DE_SEMANA": fim_de_semana,
        "ALTA_TEMPORADA": 1 if mes in [12, 1, 2] else 0,
        "IDADE_PESSOA": float(df["IDADE_PESSOA"].median())
    }])

    prob_fisica = float(modelo.predict_proba(cenario)[0][1]) * 100

    resumo_ml = {
        "cidade": cidade,
        "mes": MESES_NOME.get(mes, str(mes)),
        "alta_temporada": mes in [12, 1, 2],
        "turno": turno,
        "fim_de_semana": bool(fim_de_semana),
        "probabilidade_violencia_fisica_ml": f"{prob_fisica:.1f}%",
        "principal_vinculo_agressor": vinculo_top,
        "principal_tipo_local": local_top,
        "top_5_bairros_criticos": top_bairros,
        "rede_apoio_local": REDE_APOIO.get(cidade, "DDM e CREAS local")
    }

    prompt = f"""
Você é um analista de inteligência de segurança pública e políticas sociais para o Litoral Norte de SP.
Com base EXCLUSIVAMENTE nos dados abaixo (gerados por modelos de Machine Learning sobre BOs reais da SSP/SP),
redija um **Boletim Operacional de Patrulhamento Preventivo e Apoio à Mulher** objetivo e profissional.

Dados do ML (JSON):
{json.dumps(resumo_ml, ensure_ascii=False, indent=2)}

Estruture o boletim em 3 blocos curtos:
1. **Diagnóstico do Cenário** (risco previsto pelo ML, sazonalidade e perfil predominante).
2. **Alocação Recomendada de Viaturas** (quais bairros priorizar no patrulhamento preventivo e por quê).
3. **Ações Integradas com a Rede de Apoio** (recomendações práticas para {resumo_ml['rede_apoio_local']}).
"""

    modelos_teste = [
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
    ]

    resposta = None
    for nome_modelo in modelos_teste:
        try:
            print(f"Tentando gerar boletim com: {nome_modelo}...")
            resposta = client.models.generate_content(
                model=nome_modelo,
                contents=prompt
            )
            break
        except Exception as e:
            print(f"Falha em {nome_modelo}: {e}")

    if resposta is None:
        raise RuntimeError("Nenhum modelo respondeu no momento.")

    print("\n" + "=" * 60)
    print(f"BOLETIM GERADO — {cidade} | {MESES_NOME[mes]} | {turno}")
    print("=" * 60)
    print(resposta.text)

    # Salva o boletim em arquivo para usar como exemplo no artigo e no pitch
    nome_arquivo = f"boletim_{cidade.lower()}_{MESES_NOME[mes].lower()}.md"
    with open(nome_arquivo, "w", encoding="utf-8") as f:
        f.write(resposta.text)
    print(f"\nBoletim salvo em: {nome_arquivo}")


if __name__ == "__main__":
    # Exemplo de teste: Caraguatatuba, Janeiro (Alta Temporada), Noite de Fim de Semana
    gerar_boletim(cidade="CARAGUATATUBA", mes=1, turno="Noite", fim_de_semana=1)