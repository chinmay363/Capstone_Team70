from evaluation.enron import scoring


def test_short_correct_answer_passes_key_fact_rule() -> None:
    question = "What is the phone number that Mike Bridges provides as a contact number in his email to Stephanie Panus?"
    gold = "Mike Bridges provides the phone number 5-4079 as a contact number in his email to Stephanie Panus."
    assert not scoring.is_correct("5-4079", gold)
    assert scoring.is_correct_key_fact("5-4079", gold, question)


def test_reordered_answer_passes_and_wrong_or_refused_answers_fail() -> None:
    question = "What two cities does Aunt Mary Lou mention as being relevant to Andy and Dick's job situation?"
    gold = "The two cities mentioned are Houston and Omaha."
    assert scoring.is_correct_key_fact("Aunt Mary Lou mentions Omaha and Houston.", gold, question)
    assert not scoring.is_correct_key_fact("Aunt Mary Lou mentions Dallas and Austin.", gold, question)
    assert not scoring.is_correct_key_fact("I don't know.", gold, question)
    directory_q = "What is the name of the new directory mentioned in the email that allows users to search for friends?"
    assert not scoring.is_correct_key_fact("The email does not name a new directory.", "The new directory mentioned in the email is the College directory.", directory_q)


def test_key_fact_rule_never_rejects_what_is_correct_accepts() -> None:
    assert scoring.is_correct_key_fact("Houston and Omaha", "Houston and Omaha", "Which cities?")
