# Extrator de tabelas de PDF com OCR + GPT-4o

App em Streamlit que lê PDFs (inclusive escaneados), detecta e corrige a orientação de cada página e usa o GPT-4o com visão para transformar a tabela da página em dados estruturados. O resultado sai como planilha Excel.

Caso de uso original: relatórios de contas a receber em PDF, dos quais o app extrai as colunas **Cliente, Emissão, Vencimento, Valor e Saldo**.

## Como funciona

```
PDF ──► PyMuPDF / pdf2image ──► imagem por página (300 dpi)
        │
        ├─► Tesseract OSD: detecta rotação e endireita a página
        │
        └─► GPT-4o (visão) + prompt com esquema JSON ──► pandas ──► Excel
```

1. **Conversão**: cada página vira uma imagem de 300 dpi (PyMuPDF, com pdf2image como alternativa).
2. **Orientação**: o Tesseract OSD estima o ângulo, depois de um realce de contraste, e a página é rotacionada.
3. **Extração**: a imagem vai para o GPT-4o com um prompt que exige **somente JSON** com as colunas desejadas, com `temperature=0.1`.
4. **Validação**: o JSON é limpo (remove blocos de markdown), convertido em DataFrame e filtrado pelas colunas esperadas.
5. **Saída**: tabela na tela, total de registros, páginas e soma de valores, e download em `.xlsx`.

## Stack

Python · Streamlit · PyMuPDF · pdf2image · Tesseract (pytesseract) · Pillow · OpenAI API (GPT-4o) · pandas · openpyxl

## Rodando localmente

Pré-requisitos: Python 3.11+, [Tesseract](https://github.com/tesseract-ocr/tesseract) e Poppler instalados (no Linux: `sudo apt install tesseract-ocr tesseract-ocr-por poppler-utils`).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # preencha OPENAI_API_KEY
export $(grep -v '^#' .env | xargs)
streamlit run pdf-gpt.py
```

No Streamlit Cloud, use `.streamlit/secrets.toml` (modelo em `.streamlit/secrets.toml.example`). O `packages.txt` instala o Tesseract e o Poppler. O projeto também abre direto no GitHub Codespaces pelo `.devcontainer`.

> 🔒 A chave da API nunca deve ir para o repositório: `.env` e `.streamlit/secrets.toml` estão no `.gitignore`.

## Adaptando para outros documentos

As colunas extraídas estão em `GPTImageTableExtractor.get_extraction_prompt()` e na lista `colunas_desejadas`. Para outro tipo de tabela, basta trocar as duas.

## Limitações e próximos passos

- Cada página gera uma chamada ao GPT-4o, o que tem custo por página.
- O código ainda está em um único arquivo (`pdf-gpt.py`). Próximo passo: separar em módulos (`ocr.py`, `llm.py`, `app.py`) e adicionar testes com PDFs de exemplo.
- Validar tipos (datas e valores) com Pydantic antes de gerar o Excel.
