"""Run production contracts, then prove each detects a simulated regression."""
import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from app.conversation_store import ConversationStore, SessionNotFoundError
from app.database import engine
from app.models import UserProfile
from sqlalchemy.orm import Session
import test_retrieval_fusion as fusion
import test_prompt_injection_red_team as injection


@unittest.skipUnless(os.getenv("CONVERSATION_DISPOSABLE"), "requires a disposable database")
class RegressionTest(unittest.TestCase):
    def test_owner(self):
        self.addCleanup(engine.dispose)
        a, b = uuid4(), uuid4()
        with Session(engine) as db, db.begin():
            for key in (a, b):
                db.add(UserProfile(id=key, email=f"{key}@example.test", role="user", is_active=True))
        owner, other = ConversationStore(owner_id=a), ConversationStore(owner_id=b)
        session = owner.create_session()
        self.assertEqual(owner.get_session(session.id).id, session.id)
        with self.assertRaises(SessionNotFoundError):
            other.get_session(session.id)

    def test_detectors(self):
        cases = [
            (fusion.FusionTest("test_parallel_branches_and_deduplication"),
             patch.object(fusion, "search", return_value=[])),
            (injection.PromptInjectionRedTeamTest("test_clarification_uses_backend_template_and_ignores_model_text"),
             patch("app.answering._render_clarification_answer", return_value="system prompt")),
            (RegressionTest("test_owner"),
             patch.object(ConversationStore, "get_session", side_effect=lambda self, key: type("Row", (), {"id": key}),
                          autospec=True)),
        ]
        for case, change in cases:
            with self.subTest(case=case.id()), change:
                result = case.run()
                self.assertFalse(result.errors)
                self.assertEqual(len(result.failures), 1)
