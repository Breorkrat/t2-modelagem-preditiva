## Como executar
```
```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name t2-venv --display-name "T2 (.venv)"
python -m jupyterlab
```
```

Para abrir o Jupyter, execute `jupyter lab` em um ambiente em que o comando `source ...` tenha sido executado
Testado com Python 3.14.10
