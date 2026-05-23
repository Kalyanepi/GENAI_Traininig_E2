from app.tools import (
    get_order_status,
    get_refund_policy
)


def test_order_status_known_order():

    result = get_order_status.invoke({
        "order_id": "ORD001"
    })

    assert "Shipped" in result


def test_order_status_unknown_order():

    result = get_order_status.invoke({
        "order_id": "ORD999"
    })

    assert "not found" in result


def test_refund_policy_content():

    result = get_refund_policy.invoke({})

    assert "30 days" in result