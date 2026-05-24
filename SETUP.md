# Setup inicial — Fintech MLOps

Este arquivo é um guia passo a passo para você inicializar o projeto **na sua máquina Windows**. Execute na ordem.

## 1. Pré-requisitos

- **Python 3.11** instalado ([download](https://www.python.org/downloads/release/python-3119/))
- **Git** instalado ([download](https://git-scm.com/download/win))
- Conta no **GitHub** (você vai precisar para a Fase 4 — CI/CD)

## 2. Criar o ambiente virtual e instalar dependências

Abra o PowerShell na pasta `Fintech_MLOps` e rode:

```powershell
# Criar venv
python -m venv venv

# Ativar o venv
.\venv\Scripts\Activate.ps1

# Se der erro de execução de scripts, rode antes (uma vez):
# Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned

# Atualizar pip
python -m pip install --upgrade pip

# Instalar tudo
pip install -r requirements.txt
```

> 💡 **Por que venv?** Isola as dependências do projeto do Python do sistema. Se você quebrar alguma coisa, é só apagar a pasta `venv/` e recriar.

## 3. Inicializar o Git

**Antes**: se existir uma pasta `.git/` no projeto (foi criada por engano pelo sandbox), apague:

```powershell
Remove-Item -Recurse -Force .git -ErrorAction SilentlyContinue
```

Agora inicialize:

```powershell
git init -b main
git config user.email "jvbelletati@gmail.com"
git config user.name "João Belletati"
```

## 4. Inicializar o DVC (Data Version Control)

> 💡 **O que é DVC?** É como o "Git para dados". Ele guarda os arquivos pesados (CSVs, modelos) em um storage à parte e coloca no Git apenas um ponteiro pequeno. Assim você consegue versionar dados sem inflar o repositório.

```powershell
# Inicializar DVC (cria a pasta .dvc/)
dvc init

# Adicionar o dataset ao controle do DVC
dvc add data/raw/dados_clientes.csv

# Configurar um storage local (para começar — depois pode trocar por S3, GDrive, etc.)
# Crie uma pasta fora do projeto para servir como "remote":
mkdir C:\dvc-storage-fintech
dvc remote add -d localremote C:\dvc-storage-fintech

# Enviar os dados pro storage
dvc push
```

Isso vai criar:
- `data/raw/dados_clientes.csv.dvc` — o ponteiro (vai pro Git)
- `data/raw/.gitignore` — atualizado pelo DVC para ignorar o CSV original

## 5. Primeiro commit

```powershell
git add .
git commit -m "feat(phase-1): estrutura inicial do projeto + DVC"
```

## 6. Criar repositório no GitHub

1. Vá em https://github.com/new
2. Nome: `fintech-mlops` (ou outro à sua escolha)
3. **Não** marque "Initialize with README" (você já tem um)
4. Crie e copie a URL

```powershell
git remote add origin https://github.com/<seu-usuario>/fintech-mlops.git
git branch -M main
git push -u origin main
```

## 7. Verificar a instalação

```powershell
# Deve listar todas as bibliotecas instaladas sem erro
pip list | Select-String -Pattern "mlflow|dvc|fairlearn|fastapi"

# Versão do MLflow
mlflow --version

# Versão do DVC
dvc --version
```

Se tudo funcionou, você está pronto para a Fase 2! 🚀

---

## Comandos úteis para o dia a dia

| Comando | O que faz |
|---------|-----------|
| `dvc pull` | Baixa a versão dos dados associada ao commit atual |
| `dvc push` | Envia novos dados pro storage remoto |
| `dvc status` | Mostra se os dados estão sincronizados |
| `git log --oneline` | Histórico de commits |
| `mlflow ui` | Abre a UI do MLflow em http://localhost:5000 |
| `pytest` | Roda os testes unitários |
| `ruff check .` | Roda o linter |
