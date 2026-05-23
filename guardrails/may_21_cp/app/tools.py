from langchain.tools import tool


@tool
def get_order_status(order_id: str) -> str:
    """
    Returns order delivery status.
    """

    mock_orders = {
        "ORD001": "Shipped — expected delivery: 2 days",
        "ORD002": "Processing — will ship within 24 hours",
        "ORD003": "Delivered on 2024-01-10",
    }

    return mock_orders.get(
        order_id,
        f"Order {order_id} not found in system."
    )


@tool
def get_refund_policy() -> str:
    """
    Returns refund policy.
    """

    return (
        "Refund Policy: Items can be returned within "
        "30 days of purchase. Refunds are processed "
        "within 5-7 business days."
    )


@tool
def escalate_to_human(reason: str) -> str:
    """
    Escalate issue to human.
    """

    return (
        f"Escalation requested. Reason: {reason}. "
        f"Ticket ID: TKT-{abs(hash(reason))}"
    )


all_tools = [
    get_order_status,
    get_refund_policy,
    escalate_to_human
]