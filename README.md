# T2: Previsão de intenção de compra em e-commerce

INF01017 Aprendizado de Máquina, UFRGS. Dataset: Online Shoppers Purchasing Intention (UCI ID 468).

## Como executar

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name t2-venv --display-name "T2 (.venv)"
python -m jupyterlab
```

Com o ambiente ativado, abra o Jupyter com `python -m jupyterlab`, para garantir o uso do Jupyter do `.venv`. No notebook, escolha o kernel **T2 (.venv)** e use *Restart & Run All*.

- O dataset é baixado pela biblioteca `ucimlrepo`, então é preciso ter internet.
- Com `RUN_OPTUNA = False` (padrão), a busca de hiperparâmetros não é refeita e a execução leva alguns minutos. Com `True`, a busca leva mais de uma hora.
- Testado com Python 3.14.10. Outras versões de Python e das bibliotecas podem alterar os números na terceira ou quarta casa decimal.

## Resultados

Tabelas e figuras estão em `t2_outputs/`:

- `t2_outputs/figures/`: as figuras do Model Card (ROC/PR, matrizes de confusão, calibração, varredura de limiar, avaliação desagregada e SHAP).
- `t2_outputs/*.csv`: resultados no teste, avaliação desagregada e interseccional, permutation importance e trials do Optuna.
- `t2_outputs/best_hyperparameters.json` e `best_cv_scores.json`: hiperparâmetros encontrados e ROC-AUC de CV.
