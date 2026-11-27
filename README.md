# Previsão de Risco de Diabetes com Aprendizado de Máquina

Artigo no formato IEEE para a disciplina de Inteligência Artificial.

Comparação entre Regressão Logística, Árvore de Decisão e Random Forest no dataset Pima Indians Diabetes.

## Estrutura

- `paper/artigo.tex`: artigo em LaTeX (template IEEE conference)
- Para gerar o PDF: abra `paper/artigo.tex` no Overleaf com o template IEEE Conference
- `src/experimentos.py`: código dos experimentos
- `data/diabetes.csv`: dataset Pima Indians Diabetes
- `results/resultados.json`: métricas geradas

## Como rodar

```bash
pip install pandas numpy scikit-learn
python src/experimentos.py
```

## Resultados (conjunto de teste)

| Modelo | Acurácia | Sensibilidade | F1 | AUC |
|---|---|---|---|---|
| Regressão Logística | 0,734 | 0,704 | 0,650 | 0,813 |
| Árvore de Decisão | 0,708 | 0,833 | 0,667 | 0,767 |
| Random Forest | 0,740 | 0,759 | 0,672 | 0,821 |
