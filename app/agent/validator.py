def is_answer_sufficient(answer: dict) -> bool:
    if answer["answer"] == "Insufficient information":
        return False
    if answer["confidence"] < 0.25:
        return False
    return bool(answer["citations"])
