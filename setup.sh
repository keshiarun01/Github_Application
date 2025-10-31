#!/bin/bash
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
touch .env
echo "GITHUB_TOKEN=your_token_here" >> .env
