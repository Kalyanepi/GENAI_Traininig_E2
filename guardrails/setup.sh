#!/bin/bash

# =========================================================
# LLM Security Lab Environment Setup
# Ubuntu EC2 Setup Script
# Installs Python 3.10 alongside existing Python 3.12
# Creates isolated virtual environment
# Installs Guardrails + LangChain + FastAPI stack
# =========================================================

set -e

sudo apt update -y

sudo apt install software-properties-common -y

sudo add-apt-repository ppa:deadsnakes/ppa -y

sudo apt update -y

sudo apt install -y \
python3.10 \
python3.10-dev \
python3.10-venv \
python3.10-distutils


echo "System Python:"
python3 --version

echo "Python 3.10:"
python3.10 --version


mkdir -p ~/insurance-ai-app

cd ~/insurance-ai-app


rm -rf venv


python3.10 -m venv venv


source venv/bin/activate


pip install --upgrade pip setuptools wheel


pip install openai==1.30.1

pip install langchain==0.2.1

pip install langchain-openai==0.1.8


pip install guardrails==2.0.0 --no-deps


pip install \
pydantic \
typer \
rich \
lxml \
eliot \
eliot-tree \
faker \
rstr \
jsonref \
tiktoken

pip install \
llm-guard \
presidio-analyzer \
presidio-anonymizer \
spacy \
fastapi \
uvicorn[standard] \
python-jose[cryptography] \
python-dotenv \
passlib[bcrypt] \
bcrypt \
transformers \
torch \
sentencepiece \
requests


python -m spacy download en_core_web_lg


python -m guardrails hub install hub://guardrails/detect_prompt_injection


python -c "
from guardrails import Guard
from openai import OpenAI

print('==================================================')
print('INSTALLATION SUCCESSFUL')
print('Guardrails Imported Successfully')
print('OpenAI Imported Successfully')
print('==================================================')
"

echo ""
echo ""
echo "To activate later:"
echo ""
echo "cd ~/insurance-ai-app"
echo "source venv/bin/activate"
echo ""
echo "Python Version:"
python --version
echo ""
echo "Pip Version:"
pip --version
echo ""