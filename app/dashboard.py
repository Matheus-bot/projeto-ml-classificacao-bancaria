import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score)

st.set_page_config(page_title='Predição de Contratação', page_icon='🏦', layout='wide')

FUNDO = '#0F1E33'
CARTAO = '#16294A'
TEXTO = "#FFFFFF"
MUTED = "#70FFF3"
AZUL = '#5DB0FF'
AZUL_ESC = '#3A5A84'

st.markdown(f"""
<style>
    .stApp {{
        background: radial-gradient(1200px 600px at 10% -10%, #15406B 0%, {FUNDO} 45%, #07121F 100%);
    }}
    header[data-testid="stHeader"] {{
        background: transparent !important;
    }}
    header[data-testid="stHeader"] * {{
        color: {TEXTO} !important;
        fill: {TEXTO} !important;
    }}
    [data-testid="stAppDeployButton"], [data-testid="stMainMenu"] {{
        display: none !important;
    }}
    .stApp, .stApp p, .stApp li, .stApp label, .stApp span {{
        color: {TEXTO};
    }}
    section[data-testid="stSidebar"] {{
        background: #0A1628;
        border-right: 1px solid rgba(127, 184, 255, 0.12);
    }}
    section[data-testid="stSidebar"] * {{
        color: {TEXTO};
    }}
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{
        color: {MUTED} !important;
    }}
    div[role="radiogroup"] label {{
        padding: 6px 10px;
        border-radius: 10px;
    }}
    div[role="radiogroup"] label:hover {{
        background: rgba(93, 176, 255, 0.10);
    }}
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label p {{
        font-size: 1.08rem !important;
    }}

    [data-testid="stWidgetLabel"] p {{
        color: {TEXTO} !important;
        font-weight: 600;
    }}
    div[data-baseweb="select"] div,
    div[data-baseweb="select"] span,
    div[data-baseweb="input"],
    div[data-baseweb="base-input"],
    div[data-baseweb="input"] > div,
    input[type="number"] {{
        background-color: #1B3556 !important;
        color: {TEXTO} !important;
        border-color: rgba(127, 184, 255, 0.25) !important;
    }}
    div[data-baseweb="select"] svg,
    div[data-baseweb="input"] svg {{
        fill: {TEXTO} !important;
    }}
    [data-baseweb="popover"] li, [data-baseweb="menu"] {{
        background: {CARTAO} !important;
        color: {TEXTO} !important;
    }}
    [data-baseweb="slider"] div[role="slider"] {{
        background-color: {AZUL} !important;
    }}
    .block-container {{ padding-top: 2rem; max-width: 1180px; }}
    h1 {{
        font-weight: 800; letter-spacing: -0.02em;
        background: linear-gradient(90deg, #FFFFFF, #7FB8FF);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }}
    h2, h3 {{ color: {TEXTO}; font-weight: 700; }}
    .marca {{ color: {TEXTO}; font-size: 1.1rem; font-weight: 700; margin-bottom: 0.75rem; }}
    .card {{
        background: {CARTAO}; border: 1px solid rgba(127, 184, 255, 0.14);
        border-radius: 14px; padding: 16px 18px;
    }}
    .card .rotulo {{ color: {MUTED}; font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.1em; }}
    .card .valor {{ color: #FFFFFF; font-size: 1.6rem; font-weight: 700; margin-top: 4px; }}
    .destaque {{
        background: linear-gradient(135deg, #2F6FB3 0%, #4DA3FF 55%, #1B4F86 100%);
        color: #FFFFFF; border-radius: 16px; padding: 24px 26px;
        box-shadow: 0 14px 40px rgba(77, 163, 255, 0.25);
    }}
    .destaque .rotulo {{ opacity: 0.85; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.1em; }}
    .destaque .valor {{ font-size: 3rem; font-weight: 800; line-height: 1.1; margin-top: 6px; }}
    .destaque .obs {{ opacity: 0.92; margin-top: 8px; font-size: 0.95rem; }}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="marca">Predição de contratação</div>', unsafe_allow_html=True)
    pagina = st.radio('Navegação', ['Visão geral', 'Comparação', 'Matriz de confusão', 'Simulador'],
                      label_visibility='collapsed')

CAMINHO = Path(__file__).resolve().parent.parent / 'data' / 'amostra_treino_10000.csv'
CATEGORICAS = ['job', 'marital', 'education', 'default', 'housing', 'loan',
               'contact', 'month', 'day_of_week', 'poutcome']
OPCOES = {
    'job': ['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management', 'retired',
            'self-employed', 'services', 'student', 'technician', 'unemployed', 'unknown'],
    'marital': ['divorced', 'married', 'single', 'unknown'],
    'education': ['basic.4y', 'basic.6y', 'basic.9y', 'high.school', 'professional.course',
                  'university.degree', 'unknown'],
    'default': ['no', 'unknown'],
    'housing': ['no', 'yes', 'unknown'],
    'loan': ['no', 'yes', 'unknown'],
    'contact': ['cellular', 'telephone'],
    'month': ['mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'],
    'day_of_week': ['mon', 'tue', 'wed', 'thu', 'fri'],
    'poutcome': ['nonexistent', 'failure', 'success'],
}
NOMES_PT = {
    'job': 'Profissão', 'marital': 'Estado civil', 'education': 'Escolaridade',
    'default': 'Inadimplência', 'housing': 'Financiamento imobiliário', 'loan': 'Empréstimo pessoal',
    'contact': 'Tipo de contato', 'month': 'Mês do contato', 'day_of_week': 'Dia da semana',
    'poutcome': 'Resultado da campanha anterior',
}


def fmt(v, casas=3):
    return f'{v:.{casas}f}'.replace('.', ',')


def card(rotulo, valor):
    return f'<div class="card"><div class="rotulo">{rotulo}</div><div class="valor">{valor}</div></div>'


@st.cache_data
def carregar_dados():
    df = pd.read_csv(CAMINHO)
    df = df.drop(columns=['id', 'duration', 'emp.var.rate', 'euribor3m'], errors='ignore')
    df['contatado_antes'] = (df['pdays'] != 999).astype(int)
    df['pdays'] = df['pdays'].replace(999, 0)
    df['default'] = df['default'].replace('yes', 'unknown')
    df['education'] = df['education'].replace('illiterate', 'basic.4y')
    df_model = pd.get_dummies(df, columns=CATEGORICAS, drop_first=True, dtype=int)
    X = df_model.drop(columns=['y'])
    y = df_model['y']
    return df, X, y


@st.cache_data
def dividir():
    _, X, y = carregar_dados()
    return train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)


def get_modelos():
    return {
        'KNN (k=13)': (KNeighborsClassifier(n_neighbors=13), True),
        'Regressão Logística': (LogisticRegression(max_iter=1000), True),
        'Árvore de Decisão': (DecisionTreeClassifier(max_depth=5, random_state=42), False),
        'Random Forest': (RandomForestClassifier(n_estimators=200, random_state=42), False),
        'SVM Linear': (LinearSVC(max_iter=5000), True),
        'SVM RBF': (SVC(kernel='rbf'), True),
        'Naive Bayes': (GaussianNB(), False),
    }


@st.cache_resource
def treinar(nome):
    X_tr, _, y_tr, _ = dividir()
    scaler = StandardScaler().fit(X_tr)
    modelo, padronizado = get_modelos()[nome]
    Xtr = scaler.transform(X_tr) if padronizado else X_tr
    modelo.fit(Xtr, y_tr)
    return modelo, scaler, padronizado


@st.cache_data
def avaliar(nome):
    _, X_te, _, y_te = dividir()
    modelo, scaler, padronizado = treinar(nome)
    Xte = scaler.transform(X_te) if padronizado else X_te
    pred = modelo.predict(Xte)
    if hasattr(modelo, 'predict_proba'):
        score = modelo.predict_proba(Xte)[:, 1]
    else:
        score = modelo.decision_function(Xte)
    metricas = {
        'acurácia': accuracy_score(y_te, pred),
        'precisão': precision_score(y_te, pred),
        'recall': recall_score(y_te, pred),
        'f1': f1_score(y_te, pred),
        'roc_auc': roc_auc_score(y_te, score),
    }
    return metricas, confusion_matrix(y_te, pred)


@st.cache_data
def curva_knn():
    X_tr, X_te, y_tr, y_te = dividir()
    scaler = StandardScaler().fit(X_tr)
    a = scaler.transform(X_tr)
    b = scaler.transform(X_te)
    linhas = []
    for k in range(1, 26, 2):
        m = KNeighborsClassifier(n_neighbors=k).fit(a, y_tr)
        linhas.append({'k': k,
                       'treino': f1_score(y_tr, m.predict(a)),
                       'teste': f1_score(y_te, m.predict(b))})
    return pd.DataFrame(linhas)


def _estilo(fig, ax):
    fig.patch.set_facecolor(CARTAO)
    ax.set_facecolor(CARTAO)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)


def grafico_alvo(df):
    contagem = (df['y'].map({0: 'Não contratou', 1: 'Contratou'})
                .value_counts().reindex(['Não contratou', 'Contratou']))
    fig, ax = plt.subplots(figsize=(5, 3.2))
    barras = ax.bar(contagem.index, contagem.values, color=[AZUL_ESC, AZUL], width=0.55)
    for b, v in zip(barras, contagem.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 150, f'{v:,}'.replace(',', '.'),
                ha='center', color=TEXTO, fontsize=10)
    ax.set_yticks([])
    _estilo(fig, ax)
    fig.tight_layout()
    return fig


def grafico_f1(tabela):
    dados = tabela.sort_values('f1').reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    cores = [AZUL if i == len(dados) - 1 else AZUL_ESC for i in range(len(dados))]
    ax.barh(dados['modelo'], dados['f1'], color=cores, height=0.6)
    for i, v in enumerate(dados['f1']):
        ax.text(v + 0.005, i, fmt(v), va='center', color=TEXTO, fontsize=9)
    ax.set_xlim(0, dados['f1'].max() + 0.08)
    ax.set_xticks([])
    _estilo(fig, ax)
    fig.tight_layout()
    return fig


def grafico_knn(dk):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(dk['k'], dk['treino'], color=MUTED, lw=2, label='Treino')
    ax.plot(dk['k'], dk['teste'], color=AZUL, lw=2.5, label='Teste')
    ax.axvline(13, color=AZUL, ls='--', lw=1)
    ax.text(13.4, dk['treino'].max() * 0.92, 'k = 13', color=AZUL, fontsize=9)
    ax.set_xlabel('Número de vizinhos (k)', color=MUTED, fontsize=9)
    ax.set_ylabel('F1', color=MUTED, fontsize=9)
    ax.legend(frameon=False, labelcolor=TEXTO, fontsize=9, loc='upper right')
    _estilo(fig, ax)
    fig.tight_layout()
    return fig


def grafico_matriz(cm):
    fig, ax = plt.subplots(figsize=(4.8, 4))
    cores = [['#1B3F6B', '#3A7BC8'], ['#3A7BC8', AZUL]]
    rotulos = [['Verdadeiro não', 'Falso sim'], ['Falso não', 'Verdadeiro sim']]
    for i in range(2):
        for j in range(2):
            ax.add_patch(plt.Rectangle((j, 1 - i), 0.96, 0.96, color=cores[i][j]))
            cor_texto = FUNDO if (i == 1 and j == 1) else '#FFFFFF'
            ax.text(j + 0.48, 1 - i + 0.6, f'{cm[i, j]:,}'.replace(',', '.'),
                    ha='center', va='center', color=cor_texto, fontsize=18, fontweight='bold')
            ax.text(j + 0.48, 1 - i + 0.25, rotulos[i][j],
                    ha='center', va='center', color=cor_texto, fontsize=8)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.48, 1.48])
    ax.set_xticklabels(['Previsto não', 'Previsto sim'])
    ax.set_yticks([0.48, 1.48])
    ax.set_yticklabels(['Real sim', 'Real não'])
    ax.set_aspect('equal')
    _estilo(fig, ax)
    fig.tight_layout()
    return fig


def grafico_probs(probs, escolha):
    serie = pd.Series(probs).sort_values()
    fig, ax = plt.subplots(figsize=(5.5, 3))
    cores = [AZUL if n == escolha else AZUL_ESC for n in serie.index]
    ax.barh(serie.index, serie.values, color=cores, height=0.6)
    for i, v in enumerate(serie.values):
        ax.text(v + 0.01, i, f'{v:.1%}'.replace('.', ','), va='center', color=TEXTO, fontsize=9)
    ax.set_xlim(0, 1.15)
    ax.set_xticks([])
    _estilo(fig, ax)
    fig.tight_layout()
    return fig


df, X, y = carregar_dados()
X_treino_cols = list(X.columns)

if pagina == 'Visão geral':
    st.title('Visão geral')
    st.caption('Amostra de 10.000 registros do conjunto de treino do Bank Telemarketing')
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(card('Clientes', f"{len(df):,}".replace(',', '.')), unsafe_allow_html=True)
    c2.markdown(card('Contrataram', f"{int(df['y'].sum()):,}".replace(',', '.')), unsafe_allow_html=True)
    c3.markdown(card('Taxa de contratação', f"{df['y'].mean():.1%}".replace('.', ',')), unsafe_allow_html=True)
    c4.markdown(card('Variáveis usadas', str(X.shape[1])), unsafe_allow_html=True)
    st.write('')
    esquerda, direita = st.columns([1, 1.1])
    with esquerda:
        st.subheader('Variável alvo')
        st.pyplot(grafico_alvo(df), use_container_width=True)
    with direita:
        st.subheader('O que os dados mostram')
        st.markdown(
            '- A base é **desbalanceada**: só cerca de 11% dos clientes contrataram.\n'
            '- Clientes que já contrataram em campanhas anteriores (**success**) têm taxa de 71%.\n'
            '- O contato por celular tem taxa de 14,7%, contra 5,3% do telefone fixo.\n'
            '- Por isso, a **acurácia sozinha** não mostra a qualidade dos modelos. Use recall e F1.'
        )

elif pagina == 'Comparação':
    st.title('Comparação de modelos')
    st.caption('Métricas no conjunto de teste, com 3.000 clientes nunca vistos pelo modelo')
    linhas = []
    for nome in get_modelos():
        metricas, _ = avaliar(nome)
        linhas.append({'modelo': nome, **metricas})
    tabela = pd.DataFrame(linhas)
    st.dataframe(tabela.set_index('modelo').round(3).style.highlight_max(
        subset=['f1', 'roc_auc'], color='#1F4976'), use_container_width=True)
    esquerda, direita = st.columns(2)
    with esquerda:
        st.subheader('F1 por modelo')
        st.pyplot(grafico_f1(tabela[['modelo', 'f1']]), use_container_width=True)
    with direita:
        st.subheader('Escolha do k no KNN')
        st.pyplot(grafico_knn(curva_knn()), use_container_width=True)
    st.caption('O maior F1 de teste aparece com k = 13. Com k = 1, o modelo decora o treino.')

elif pagina == 'Matriz de confusão':
    st.title('Matriz de confusão')
    nome = st.selectbox('Modelo', list(get_modelos().keys()), key='modelo_matriz')
    metricas, cm = avaliar(nome)
    c1, c2, c3 = st.columns(3)
    c1.markdown(card('Precisão', fmt(metricas['precisão'])), unsafe_allow_html=True)
    c2.markdown(card('Recall', fmt(metricas['recall'])), unsafe_allow_html=True)
    c3.markdown(card('F1', fmt(metricas['f1'])), unsafe_allow_html=True)
    st.write('')
    esquerda, direita = st.columns([1, 1])
    with esquerda:
        st.pyplot(grafico_matriz(cm), use_container_width=True)
    with direita:
        st.subheader('Como ler')
        st.markdown(
            f'- **Falsos negativos:** {cm[1, 0]} clientes que contrataram e não foram identificados. É a venda perdida.\n'
            f'- **Falsos positivos:** {cm[0, 1]} clientes que não contrataram e foram indicados. É a ligação desnecessária.\n'
            '- A escolha do modelo depende de qual erro custa mais para a campanha.'
        )

else:
    st.title('Simulador')
    st.caption('Escolha as características do cliente e veja a probabilidade de contratação em cada modelo.')

    c1, c2, c3 = st.columns(3)
    idade = c1.slider('Idade', 18, 95, 40)
    campanha = c2.slider('Contatos nesta campanha', 1, 30, 2)
    limiar = c3.slider('Limiar de decisão', 0.05, 0.95, 0.50, 0.05,
                       help='Probabilidade a partir da qual o cliente é indicado para contato.')

    entradas_cat = {}
    c1, c2, c3 = st.columns(3)
    for col, cat in zip([c1, c2, c3], ['job', 'marital', 'education']):
        entradas_cat[cat] = col.selectbox(NOMES_PT[cat], OPCOES[cat], key=f'sim_{cat}')
    c1, c2, c3 = st.columns(3)
    for col, cat in zip([c1, c2, c3], ['default', 'housing', 'loan']):
        entradas_cat[cat] = col.selectbox(NOMES_PT[cat], OPCOES[cat], key=f'sim_{cat}')
    c1, c2, c3 = st.columns(3)
    for col, cat in zip([c1, c2, c3], ['contact', 'month', 'day_of_week']):
        entradas_cat[cat] = col.selectbox(NOMES_PT[cat], OPCOES[cat], key=f'sim_{cat}')

    st.markdown('**Histórico de contatos**')
    c1, c2, c3 = st.columns(3)
    nunca = c1.checkbox('Cliente nunca foi contatado antes', value=True)
    dias = c2.slider('Dias desde o último contato', 0, 30, 5, disabled=nunca)
    anterior = c3.slider('Contatos em campanhas anteriores', 0, 7, 0)
    entradas_cat['poutcome'] = st.selectbox(NOMES_PT['poutcome'], OPCOES['poutcome'], key='sim_poutcome')

    st.markdown('**Cenário econômico**')
    c1, c2, c3 = st.columns(3)
    nr_emp = c1.number_input('Número de empregados (nr.employed)', 4900.0, 5250.0, 5100.0, 10.0)
    preco = c2.number_input('Índice de preços (cons.price.idx)', 92.0, 95.0, 93.2, 0.1)
    confianca = c3.number_input('Índice de confiança (cons.conf.idx)', -52.0, -26.0, -40.0, 0.5)

    valores = {
        'age': idade,
        'campaign': campanha,
        'pdays': 0 if nunca else dias,
        'contatado_antes': 0 if nunca else 1,
        'previous': anterior,
        'nr.employed': nr_emp,
        'cons.price.idx': preco,
        'cons.conf.idx': confianca,
    }
    for cat, valor in entradas_cat.items():
        coluna = f'{cat}_{valor}'
        if coluna in X_treino_cols:
            valores[coluna] = 1

    linha = pd.DataFrame(0, index=[0], columns=X_treino_cols, dtype=float)
    for k, v in valores.items():
        if k in linha.columns:
            linha.loc[0, k] = v

    modelos_prob = ['KNN (k=13)', 'Regressão Logística', 'Árvore de Decisão',
                    'Random Forest', 'Naive Bayes']
    probs = {}
    for nome in modelos_prob:
        modelo, scaler, padronizado = treinar(nome)
        entrada = scaler.transform(linha) if padronizado else linha
        probs[nome] = modelo.predict_proba(entrada)[0, 1]

    st.write('')
    escolha = st.selectbox('Modelo para a recomendação', modelos_prob, index=1, key='modelo_sim')
    p = probs[escolha]
    texto = 'Indicado para contato' if p >= limiar else 'Não prioritário'
    esquerda, direita = st.columns([1, 1.1])
    with esquerda:
        st.markdown(f"""
        <div class="destaque">
            <div class="rotulo">Probabilidade de contratar · {escolha}</div>
            <div class="valor">{p:.1%}</div>
            <div class="obs">{texto} (limiar de {limiar:.0%})</div>
        </div>
        """.replace('.', ','), unsafe_allow_html=True)
    with direita:
        st.markdown('**Comparação entre os modelos**')
        st.pyplot(grafico_probs(probs, escolha), use_container_width=True)
    st.caption('Os SVMs não aparecem aqui porque não calculam probabilidade diretamente.')
