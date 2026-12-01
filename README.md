# 🏦 Predição de Contratação de Depósito Bancário

> Classificação binária com **sete algoritmos** de Aprendizagem de Máquina para prever se um cliente vai contratar um depósito a prazo em uma campanha de telemarketing de banco, com dashboard interativo em **Streamlit**.

![Python](https://img.shields.io/badge/Python-3.10.8-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)

---

## 📑 Sumário

1. [Sobre o projeto](#-sobre-o-projeto)
2. [Os dados](#-os-dados)
3. [Fluxo do projeto](#-fluxo-do-projeto)
4. [Estrutura do repositório](#-estrutura-do-repositório)
5. [Como executar](#-como-executar)
6. [Dashboard](#-dashboard)
7. [Modelos e métricas](#-modelos-e-métricas)
8. [Decisões técnicas](#-decisões-técnicas)
9. [Tecnologias](#-tecnologias)

---

## 🎯 Sobre o projeto

Uma campanha de telemarketing custa tempo e dinheiro para cada ligação feita. O objetivo deste trabalho é **treinar modelos que estimem a chance de um cliente contratar o depósito**, para que a equipe priorize quem tem mais probabilidade de aceitar.

A pergunta central é:

> Dado o perfil do cliente e o histórico da campanha, este cliente vai contratar o depósito? (`sim` ou `não`)

Como apenas cerca de **11%** dos clientes contratam, a base é **desbalanceada**. Por isso, a acurácia sozinha não basta para avaliar os modelos, e o projeto usa também precisão, recall, F1 e ROC-AUC.

---

## 📊 Os dados

| Item | Detalhe |
|---|---|
| Origem | *Predicting Bank Telemarketing* (Kaggle), conjunto de treino |
| Amostra usada | **10.000 registros** |
| Variável alvo | `y`: `yes` (contratou) ou `no` (não contratou) |
| Distribuição do alvo | 8.876 não · 1.124 sim (**11,24%**) |
| Variáveis originais | 20 atributos (demográficos, de contato, de campanha e econômicos) |

### Variáveis removidas e por quê

| Variável | Motivo da remoção |
|---|---|
| `id` | Apenas identificador, sem poder preditivo |
| `duration` | Duração da ligação só é conhecida **depois** da chamada. Usá-la causaria *vazamento de dados* e um resultado irreal |
| `emp.var.rate` e `euribor3m` | Correlação de 0,97 entre elas. Mantive `nr.employed`, que descreve o mesmo cenário econômico |

---

## 🔄 Fluxo do projeto

```mermaid
flowchart LR
    A[📂 Dados brutos<br/>10.000 linhas] --> B[🧹 Limpeza<br/>remove id e duration]
    B --> C[🛠️ Engenharia de variáveis<br/>contatado_antes, pdays]
    C --> D[🔢 One-Hot Encoding<br/>49 variáveis]
    D --> E[✂️ Divisão 70/30<br/>estratificada]
    E --> F[📏 Padronização<br/>StandardScaler]
    F --> G[🤖 Sete modelos]
    G --> H[📈 Métricas e matriz<br/>de confusão]
    H --> I[🖥️ Dashboard Streamlit]
```

| Etapa | O que acontece | Onde está |
|---|---|---|
| 1. Limpeza | Remove colunas que vazam informação ou não ajudam | `notebooks/01_eda.ipynb` |
| 2. Engenharia | Cria `contatado_antes` e troca `pdays = 999` por `0` | `notebooks/01_eda.ipynb` |
| 3. Codificação | Transforma categorias em colunas 0/1 | `notebooks/01_eda.ipynb` |
| 4. Divisão | 70% treino e 30% teste, mantendo a proporção do alvo | `notebooks/01_eda.ipynb` |
| 5. Treino | Ajusta os sete modelos no conjunto de treino | `notebooks/01_eda.ipynb` |
| 6. Avaliação | Calcula métricas e matriz de confusão no conjunto de teste | `notebooks/01_eda.ipynb` |
| 7. Visualização | Mostra os resultados e um simulador interativo | `app/dashboard.py` |

---

## 🗂️ Estrutura do repositório

```text
projeto-ml-classificacao-bancaria/
│
├── 📁 app/
│   └── dashboard.py                  # Dashboard Streamlit
│
├── 📁 data/
│   └── amostra_treino_10000.csv      # Amostra de 10.000 registros
│
├── 📁 notebooks/
│   └── 01_eda.ipynb                  # EDA, pré-processamento e modelos
│
├── 📁 relatorio/
│   └── Relatorio_Classificacao_Bancaria_Grupo03.pdf
│
├── 📁 .streamlit/
│   └── config.toml                   # Tema escuro do Streamlit
│
├── .gitignore                        # Arquivos que o Git ignora (ex.: .venv/)
├── requirements.txt                  # Dependências do projeto
└── README.md                         # Este arquivo
```

| Caminho | Função |
|---|---|
| `app/` | Código da interface web |
| `data/` | Base usada em todo o projeto |
| `notebooks/` | Análise exploratória e modelagem, em ordem de execução |
| `relatorio/` | Relatório final em PDF |
| `.streamlit/` | Configurações visuais do Streamlit |

---

## ▶️ Como executar

### Pré-requisitos

- **Python 3.10.8**
- **VS Code** com a extensão Python instalada
- **Git**

### Passo a passo (PowerShell, na pasta raiz do projeto)

```powershell
# 1. Criar o ambiente virtual
python -m venv .venv

# 2. Ativar o ambiente virtual
.\.venv\Scripts\Activate.ps1

# 3. Instalar as dependências
python -m pip install -r requirements.txt

# 4. Rodar o dashboard
python -m streamlit run app/dashboard.py
```

Depois do passo 4, o navegador abre em `http://localhost:8501`.

### Para reproduzir a análise

1. Abra `notebooks/01_eda.ipynb` no VS Code.
2. Selecione o kernel do `.venv`.
3. Execute as células de cima para baixo (**Run All**).

> ⚠️ Se o comando `streamlit` não for reconhecido, confirme que o `.venv` está ativado, com `(.venv)` no início da linha do terminal.

---

## 🖥️ Dashboard

O dashboard tem quatro páginas, acessadas pela barra lateral:

```mermaid
flowchart TD
    M[🖥️ Dashboard] --> V[📊 Visão geral]
    M --> C[⚖️ Comparação]
    M --> P[🧩 Matriz de confusão]
    M --> S[🎯 Simulador]
    V --> V1[Distribuição do alvo<br/>e principais padrões]
    C --> C1[Tabela de métricas<br/>F1 por modelo<br/>escolha do k no KNN]
    P --> P1[Matriz de confusão<br/>de cada modelo]
    S --> S1[Probabilidade de contratação<br/>para um cliente informado]
```

| Página | O que mostra |
|---|---|
| **Visão geral** | Total de clientes, taxa de contratação e os principais padrões dos dados |
| **Comparação** | Métricas dos sete modelos no conjunto de teste e a escolha do `k` no KNN |
| **Matriz de confusão** | Acertos e erros de cada modelo, com leitura dos falsos positivos e falsos negativos |
| **Simulador** | Você informa o perfil de um cliente e vê a probabilidade de contratação em cada modelo |

---

## 🧠 Modelos e métricas

### Modelos avaliados

| Modelo | Configuração | Padronização |
|---|---|:---:|
| KNN | `k = 13` (escolhido na análise) | ✅ |
| Regressão Logística | Modelo de referência (*baseline*) | ✅ |
| Árvore de Decisão | `max_depth = 5` | ❌ |
| Random Forest | `n_estimators = 200` | ❌ |
| SVM Linear | `LinearSVC` | ✅ |
| SVM RBF | `kernel = rbf` | ✅ |
| Naive Bayes | `GaussianNB` | ❌ |

### Métricas usadas

| Métrica | Pergunta que responde |
|---|---|
| **Acurácia** | Qual a fração de previsões certas no total? |
| **Precisão** | Dos clientes indicados, quantos realmente contrataram? |
| **Recall** | Dos clientes que contrataram, quantos o modelo encontrou? |
| **F1** | Equilíbrio entre precisão e recall |
| **ROC-AUC** | Capacidade de separar os dois grupos, independente do limiar |

> 💡 Um modelo que sempre responde "não" acerta **88,8%** dos casos. Por isso, a acurácia é comparada com essa linha de base antes de qualquer conclusão.

Os valores de cada modelo estão na página **Comparação** do dashboard e no relatório em PDF.

---

## 🧭 Decisões técnicas

| Decisão | Motivo |
|---|---|
| Remover `duration` | Só é conhecida após a ligação. Mantê-la daria um resultado otimista e sem uso real |
| Criar `contatado_antes` | O valor `999` em `pdays` significa "nunca contatado". Transformar isso em uma variável binária deixa o sinal mais claro |
| Divisão estratificada | Garante que o teste tenha a mesma proporção de contratações do treino |
| Padronização só nos modelos sensíveis à escala | KNN, SVM e regressão logística dependem da escala das variáveis. Árvores e Naive Bayes não |
| `k = 13` no KNN | Escolhido pelo maior F1 no teste. Com `k = 1`, o modelo decora o treino |
| Ajustar o `StandardScaler` só no treino | Evita que informações do teste "vazem" para o treino |

---

## 🛠️ Tecnologias

| Ferramenta | Uso |
|---|---|
| **Python 3.10.8** | Linguagem principal |
| **pandas** e **NumPy** | Manipulação de dados |
| **scikit-learn** | Modelos, métricas e pré-processamento |
| **matplotlib** e **seaborn** | Gráficos da análise |
| **Streamlit** | Dashboard interativo |
| **Jupyter** | Notebook de análise |
| **Git** e **GitHub** | Versionamento do código |