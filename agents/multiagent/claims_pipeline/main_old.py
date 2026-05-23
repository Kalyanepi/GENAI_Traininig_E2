from agents.intake_agent import run_intake
from agents.fraud_agent import run_fraud_check
from agents.settlement_agent import run_settlement

import json
import re


RAW_CLAIM = '''
Claimant: Sarah Mitchell
Date of Incident: 2024-11-20
Description: My car was rear-ended on the highway.
Estimated Repair Cost: $18,500
Policy Number: POL-774422
'''


def extract_amount(text: str) -> float:

    match = re.search(
        r'amount_requested.*?([0-9]+(?:\.[0-9]+)?)',
        text
    )

    return float(match.group(1)) if match else 18500.0


def extract_risk(text: str) -> float:

    match = re.search(
        r'risk_score.*?([0-9]\.[0-9]+)',
        text
    )

    return float(match.group(1)) if match else 0.3


def run_claims_pipeline(raw_claim: str):

    print('\n' + '=' * 60)
    print(' STEP 1: Document Intake Agent')
    print('=' * 60)

    intake_result = run_intake(raw_claim)

    print(f'Intake Result:\n{intake_result}')

    amount = extract_amount(intake_result)

    print('\n' + '=' * 60)
    print(' STEP 2: Fraud Detection Agent')
    print('=' * 60)

    fraud_result = run_fraud_check('CLM-AUTO', amount)

    print(f'Fraud Result:\n{fraud_result}')

    risk_score = extract_risk(fraud_result)

    print('\n' + '=' * 60)
    print(' STEP 3: Settlement Calculation Agent')
    print('=' * 60)

    settlement_result = run_settlement(amount, risk_score)

    print(f'Settlement Result:\n{settlement_result}')


if __name__ == '__main__':
    run_claims_pipeline(RAW_CLAIM)