# Classificação: predição de contratação de depósito bancário a prazo

Projeto da disciplina de Aprendizagem de Máquina (DSM, 2026), grupo 03.

> Status: em andamento. Este README será completado ao longo do projeto.

## Problema

A partir de dados de campanhas telefônicas de um banco português, prever se um cliente vai contratar um depósito bancário a prazo (`y`: `yes` ou `no`).

- **Variável alvo:** `y`
- **Classes:** `yes` (contratou) e `no` (não contratou)
- **Desbalanceamento:** cerca de 11% de classe `yes`

## Dados

- **Fonte:** Predicting Bank Telemarketing (Kaggle), baseado no dataset Bank Additional.
- **Arquivos originais:** `data/raw/bank-train.csv` (32.950 linhas, com `y`) e `data/raw/bank-test.csv` (8.238 linhas, sem `y`). Os arquivos brutos não são versionados.
- **Amostra usada no projeto:** `data/amostra_treino_10000.csv`, com 10.000 linhas do treino, estratificada por `y` (`random_state=42`).

Colunas removidas:
- `id`: identificador, sem poder preditivo.
- `duration`: duração da ligação, só conhecida após o contato. Usá-la vazaria o resultado.

## Como executar

Requer Python 3.11 ou mais recente.

```bash
# 1. Ambiente virtual
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Dependências
pip install -r requirements.txt

# 3. Notebook principal
jupyter notebook notebooks/

# 4. Dashboard (a partir da raiz do projeto)
streamlit run app/dashboard.py
```

## Estrutura

```
classificacao-bancaria/
├── app/                        dashboard Streamlit
├── data/
│   ├── raw/                    dados brutos (não versionados)
│   └── amostra_treino_10000.csv amostra usada no projeto
├── notebooks/                  análise e modelagem
├── .gitignore
├── README.md
└── requirements.txt
```

## Equipe

- Erika
- Felipe
- Matheus
- Ruylis
- Reinaldo
