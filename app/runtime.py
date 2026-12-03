from sqlalchemy.orm import sessionmaker

from app.agent.agent import Agent
from app.agent.llm import get_llm
from app.config import Settings
from app.db import make_session_factory
from app.ml.categorizer import Categorizer
from app.rag.embeddings import get_embedder
from app.rag.ingest import ingest
from app.rag.retriever import Retriever
from app.rag.store import VectorStore
from app.seed import seed_demo


class Runtime:
    """Wires every component together once (used by the API, tests and the eval harness)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = s = settings or Settings()
        self.sessions: sessionmaker = make_session_factory(s.database_url)
        self.store = VectorStore(s, get_embedder(s))
        self.n_chunks = ingest(self.store, s.kb_dir)
        self.retriever = Retriever(self.store, s.score_threshold, s.retrieval_k)
        self.categorizer = Categorizer.load_or_train(s.model_dir)
        self.llm = get_llm(s)
        self.agent = Agent(self.llm, self.retriever, self.categorizer, s)
        if s.seed_demo_data:
            with self.sessions() as session:
                seed_demo(session, self.categorizer)
