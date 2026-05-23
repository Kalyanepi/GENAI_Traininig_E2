# module2_swarm/main.py

import os
import json

from dotenv import load_dotenv
from swarm import Swarm

from Agent import Security_Triage_Agent

load_dotenv()

client = Swarm()

transactions = [
  {
    "alert_id": "ALT-9001",
    "ip": "185.220.101.45",
    "failed_logins": 37,
    "country": "RU",
    "db_access": true,
    "downloaded_file": "invoice.exe"
  },
  {
    "alert_id": "ALT-9002",
    "ip": "10.0.4.22",
    "failed_logins": 2,
    "country": "US",
    "db_access": false,
    "downloaded_file": "report.pdf"
  },
  {
    "alert_id": "ALT-9003",
    "ip": "103.77.192.88",
    "failed_logins": 12,
    "country": "CN",
    "db_access": true,
    "downloaded_file": "patch_update.scr"
  }
]

for txn in transactions:
    print('\n' + '=' * 55)
    print(f' Processing: {txn["merchant"]} — ${txn["amount"]}')
    print('=' * 55)

    response = client.run(
        agent=Security_Triage_Agent,
        messages=[{
            "role": "user",
            "content": f"Process this transaction: {json.dumps(txn)}"
        }],
    )

    print('\nFINAL RESPONSE:')
    print(response.messages[-1]['content'])