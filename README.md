# Detecção de Anomalias em Transações em Python

Projeto finalizado para o laboratório **Detecção de Anomalias em Transações em Python** da trilha *Santander - Dados com Python e IA* (DIO).

## 1. O Problema e o Desbalanceamento
A base de dados de transações reais de cartão de crédito (`creditcard.csv`) possui **forte desbalanceamento de classes**:
- **Transações normais (`Class = 0`):** ~99,83%
- **Fraudes (`Class = 1`):** ~0,17%

Em um cenário assim, a **acurácia engana**: um modelo ingênuo que prevê `0` para tudo alcança ~99,83% de acurácia e não captura nenhuma fraude. Por isso, a avaliação prioriza a classe `1`:
- **Recall (Revocação):** proporção de fraudes reais detectadas.
- **Precisão (Precision):** proporção de alertas de fraude que realmente são fraude.
- **F1-Score:** equilíbrio entre precisão e recall na classe `1`.

> **Dataset:** O arquivo `creditcard.csv` ultrapassa 100 MB e **não** é versionado no GitHub. O notebook lê diretamente da URL oficial:
> `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`

## 2. Preparação dos Dados
- Carregamento via `pandas.read_csv()` e inspeção de proporções com `value_counts(normalize=True)`.
- Engenharia de atributos em `src/pipeline.py`:
  - `Amount_log = np.log1p(Amount)` para reduzir assimetria.
  - Variáveis temporais derivadas de `Time`: `hour_of_day` e `time_diff` (intervalo entre transações).
- Padronização de `Time`, `Amount_log`, `hour_of_day` e `time_diff` com `StandardScaler` dentro de `Pipeline` / `ColumnTransformer` (sem *data leakage*).
- Divisão treino/teste estratificada (`stratify=y`, `random_state=42`).

## 3. Modelos, Balanceamento e Limiar
O notebook executa e salva automaticamente em `outputs/metricas_modelos.csv` e `outputs/curvas_avaliacao.png`:
- **Regressão Logística** (`baseline` e `class_weight='balanced'`).
- **Random Forest** (`class_weight='balanced'`, avaliado em `0,50` e `0,30`).
- **XGBoost** (`scale_pos_weight`, avaliado em `0,50` e `0,30`).
- **Comparação de balanceamento** (*undersampling* vs. *oversampling* / SMOTE quando `imbalanced-learn` estiver disponível).
- **GridSearchCV** com `StratifiedKFold` otimizando `recall`.

| Modelo | Estratégia / Ajuste | Limiar | Recall (Fraude) | Precisão (Fraude) | F1 (Fraude) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Regressão Logística | Baseline (`max_iter=1000`) | 0,50 | *gerado ao rodar* | *gerado ao rodar* | *gerado ao rodar* |
| Random Forest | `class_weight='balanced'` | 0,50 / 0,30 | *gerado ao rodar* | *gerado ao rodar* | *gerado ao rodar* |
| XGBoost | `scale_pos_weight` | 0,50 / 0,30 | *gerado ao rodar* | *gerado ao rodar* | *gerado ao rodar* |
| Modelo Ajustado | `Pipeline` + `GridSearchCV` (recall) | 0,30 | *gerado ao rodar* | *gerado ao rodar* | *gerado ao rodar* |

## 4. Limiar de Decisão e Explicabilidade (SHAP)
- Redução do limiar de `0,50` para `0,30` para ampliar a detecção de fraudes, acompanhada de curva **Precision-Recall** e **ROC**.
- Importância de variáveis e **SHAP** (`TreeExplainer` / `LinearExplainer`) salvando `outputs/shap_summary.png` e explicação de uma transação individual (`outputs/shap_waterfall_fraude.png`).

## 5. O que foi alterado em relação à aula da Expert
- Código modularizado em `src/pipeline.py` com features temporais (`hour_of_day`, `time_diff`).
- Exportação automática de tabelas e gráficos em `outputs/` para evidência no portfólio.
- Inclusão de experimento comparativo de balanceamento (*RandomUnderSampler* / *SMOTE*) e avaliação explícita de Random Forest em `Pipeline` com limiar `0,30`.

## Como Executar
```bash
pip install -r requirements.txt
jupyter notebook notebooks/deteccao_anomalias_transacoes.ipynb
```
