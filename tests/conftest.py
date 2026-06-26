import pytest

AI_TEXT = (
    "The proliferation of large language models represents a paradigm shift "
    "in computational linguistics, necessitating robust methodological "
    "frameworks for authenticating textual provenance across academic and "
    "professional domains. Furthermore, the aforementioned developments "
    "underscore the critical importance of interdisciplinary collaboration."
)

HUMAN_TEXT = (
    "Honestly I don't know why I stayed up until 3am reading about this. "
    "My roommate thinks I'm obsessed but like, it's actually kind of scary "
    "how good these models are getting? Anyway I spilled coffee on my notes "
    "so that's fun. Starting over I guess lol."
)

SHORT_TEXT = "Too short."


@pytest.fixture
def ai_text():
    return AI_TEXT


@pytest.fixture
def human_text():
    return HUMAN_TEXT


@pytest.fixture
def short_text():
    return SHORT_TEXT
