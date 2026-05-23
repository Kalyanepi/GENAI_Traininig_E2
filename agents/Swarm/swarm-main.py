# module2_swarm/main.py

import os
import json

from dotenv import load_dotenv
from swarm import Swarm

from agents import transaction_receiver

load_dotenv()

client = Swarm()

transactions = [
    {
        "amount": 12500,
        "currency": "USD",
        "merchant": "CryptoExchange Ltd",
        "country": "NG",
        "timestamp": "2025-04-15T02:34:00",
        "card_type": "DEBIT",
        "user_id": "USR-9923",
    },
    {
        "amount": 45,
        "currency": "USD",
        "merchant": "Starbucks #1204",
        "country": "US",
        "timestamp": "2025-04-15T09:10:00",
        "card_type": "CREDIT",
        "user_id": "USR-4401",
    },
]

for txn in transactions:
    print('\n' + '=' * 55)
    print(f' Processing: {txn["merchant"]} — ${txn["amount"]}')
    print('=' * 55)

    response = client.run(
        agent=transaction_receiver,
        messages=[{
            "role": "user",
            "content": f"Process this transaction: {json.dumps(txn)}"
        }],
    )

    print('\nFINAL RESPONSE:')
    print(response.messages[-1]['content'])