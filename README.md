# Assistente Inteligente de Patrulhamento Preventivo — Litoral Norte de SP

Sistema de apoio à decisão para **patrulhamento preventivo no combate à violência contra a mulher** nos municípios do **Litoral Norte de São Paulo** (**Caraguatatuba, Ubatuba, São Sebastião e Ilhabela**), construído com base nos registros oficiais da **Secretaria da Segurança Pública do Estado de São Paulo (SSP-SP)** referentes ao período de **2023 a 2026**.

O projeto combina higienização estatística de Boletins de Ocorrência, modelos de Aprendizado de Máquina (supervisionado e não supervisionado) e um assistente conversacional baseado na **Google Gemini API** capaz de responder em linguagem natural com base estrita nos dados reais e gerar painéis gráficos sob demanda.

---

## Arquitetura e Tecnologias

A solução está estruturada em **3 camadas integradas**:

1. **Pré-processamento e Higienização de Dados (`openpyxl`, `Pandas`)**
   - Filtragem dos registros do Litoral Norte pelos códigos IBGE oficiais e nomes normalizados dos 4 municípios (`filtrar_litoral.py`).
   - Deduplicação de Boletins de Ocorrência seguindo a metodologia da SSP-SP (`NOME_DELEGACIA`, `ANO_BO`, `NUM_BO`), priorizando ocorrências de maior gravidade (`VIOLENCIA_FISICA`: Lesão corporal / Vias de fato vs. Ameaça).
   - Extração de atributos temporais (`MES`, `DIA_SEMANA`, `FIM_DE_SEMANA`, `ALTA_TEMPORADA` e turnos).

2. **Machine Learning (`scikit-learn`, `LightGBM`, `joblib`)**
   - **Classificação Supervisionada (Random Forest):** avaliada em conjunto com Regressão Logística e LightGBM (`treinar_modelos.py`), sendo o melhor pipeline serializado em `melhor_modelo_ml.joblib` para **previsão probabilística de risco por turno, cidade, mês e dia/fim de semana**.
   - **Clusterização Não Supervisionada (K-Means):** agrupamento dos bairros segundo criticidade e volume de ocorrências (`bairros_criticidade.csv`), permitindo priorização territorial do patrulhamento.

3. **Camada Conversacional e Visualização (`Google Gemini API`, `Matplotlib`, `Rich`)**
   - **Grounding em Dados Reais:** todas as consultas do gestor são respondidas exclusivamente a partir das estatísticas calculadas sobre `litoral_norte_tratado.csv`, `bairros_criticidade.csv`, `melhor_modelo_ml.joblib` e da rede de apoio oficial de cada município.
   - **Function Calling para Gráficos Dinâmicos:** o assistente aciona automaticamente funções do módulo `gerador_graficos.py` (`Matplotlib` / `NumPy`) para gerar painéis mensais, semanais e de previsão salvos na pasta `graficos/`.
   - **Model Fallback e Guardrails Anti-Alucinação:** alternância automática entre modelos Gemini em caso de indisponibilidade/cota e travas de prompt para impedir invenção de números, bairros ou órgãos públicos.

---

## Estrutura do Repositório

```text
Dataset_Mulheres_Litoral/
├── assistente_patrulhamento.py   # Assistente interativo principal (CLI com Gemini, Function Calling e ML)
├── gerador_graficos.py           # Módulo de geração dinâmica de painéis gráficos (Matplotlib)
├── treinar_modelos.py            # Limpeza SSP-SP, clusterização K-Means e treino/avaliação (LogReg, RF, LGBM)
├── filtrar_litoral.py            # Extrai os municípios do Litoral Norte a partir da planilha bruta
├── gerar_boletim.py              # Script auxiliar para geração de boletim tático em Markdown
├── ver_colunas.py                # Utilitário para inspecionar abas e colunas da planilha bruta
├── melhor_modelo_ml.joblib       # Pipeline de ML treinado e serializado
├── litoral_norte_limpo.csv       # Base filtrada para os 4 municípios do Litoral Norte
├── litoral_norte_tratado.csv     # Base deduplicada e enriquecida usada pelo assistente e ML
├── bairros_criticidade.csv       # Bairros classificados por nível de criticidade (K-Means)
├── metricas_modelos.csv          # Tabela comparativa de métricas dos modelos treinados
├── boletim_caraguatatuba_janeiro.md # Exemplo de boletim tático gerado
├── graficos/                     # Gráficos de avaliação e painéis gerados pelo assistente
├── requirements.txt              # Dependências Python do projeto
├── .env.example                  # Modelo de configuração da variável GEMINI_API_KEY
└── .gitignore                    # Regras de exclusão (inclui .env, integrantes.txt e DatasetLitoral.xlsx)
```

> **Nota sobre o arquivo bruto:** `DatasetLitoral.xlsx` (244,64 MB) excede o limite de 100 MB do GitHub e está listado no `.gitignore`. Os arquivos processados (`litoral_norte_limpo.csv` e `litoral_norte_tratado.csv`) já estão incluídos no repositório para execução imediata.

---

## Como Configurar e Executar

### 1. Clonar o repositório
```bash
git clone https://github.com/niickcodes/sistema-preditivo-violencia-domestica-ln.git
cd sistema-preditivo-violencia-domestica-ln
```

### 2. Criar e ativar o ambiente virtual
```bash
python -m venv .venv
```
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

### 3. Instalar as dependências
```bash
pip install -r requirements.txt
```

### 4. Configurar a chave da API do Gemini
Copie o arquivo `.env.example` para `.env` e preencha com sua chave obtida no Google AI Studio:
```bash
# Windows (PowerShell)
Copy-Item .env.example .env

# Linux / macOS
cp .env.example .env
```
Edite o arquivo `.env`:
```env
GEMINI_API_KEY=sua_chave_real_aqui
```

### 5. Executar o assistente
```bash
python assistente_patrulhamento.py
```

*(Opcional)* Para re-treinar os modelos de Machine Learning a partir de `litoral_norte_limpo.csv`:
```bash
python treinar_modelos.py
```

---

## Exemplos de Uso

Ao iniciar `python assistente_patrulhamento.py`, o gestor pode fazer perguntas em linguagem natural diretamente no terminal:

1. **Relatório textual tático por município e período:**
   > `Gere um boletim de patrulhamento preventivo para Caraguatatuba em janeiro no turno da noite, considerando fim de semana.`

2. **Análise de bairros críticos:**
   > `Quais são os bairros de maior criticidade em Ubatuba e quais órgãos da rede de apoio devo acionar?`

3. **Geração de gráfico mensal/sazonal:**
   > `Gere um painel gráfico mensal de dezembro para São Sebastião.`

4. **Geração de gráfico semanal e previsão por turno:**
   > `Mostre um gráfico da distribuição semanal e previsão de risco por turno para Ilhabela.`

Os gráficos solicitados são gerados dinamicamente e salvos na pasta `graficos/`.

---

## Dataset e Autoras

- **Fonte dos Dados:** Secretaria da Segurança Pública do Estado de São Paulo (SSP-SP) — Ocorrências de violência contra a mulher (janeiro de 2023 a 31 de julho de 2026).
  - **Dataset bruto (`DatasetLitoral.xlsx`):** 244,64 MB, com mais de 687 mil registros da SSP-SP, disponível no Google Drive: https://drive.google.com/drive/folders/1MrDPBL4o2rAvL-P-lF6UniGpAZT27rA6?usp=sharing
  - **Execução imediata:** os arquivos já processados e o modelo treinado (`litoral_norte_limpo.csv`, `litoral_norte_tratado.csv` e `melhor_modelo_ml.joblib`, totalizando **5.758 ocorrências únicas** no Litoral Norte após deduplicação) já estão incluídos neste repositório.

- **Autoras (Disciplina CARCDSI):**
  - **Nicoli dos Santos**
  - **Raissa Pereira Patricio**
