import pytest

from app.config import Settings
from app.runtime import Runtime


@pytest.fixture(scope="session")
def rt(tmp_path_factory):
    s = Settings(_env_file=None, database_url="sqlite://", llm_backend="mock", embedding_backend="hash",
                 model_dir=str(tmp_path_factory.mktemp("models")))
    return Runtime(s)


@pytest.fixture()
def session(rt):
    with rt.sessions() as s:
        yield s
